use numpy::ndarray::{Array1, Array4};
use numpy::{PyArray1, PyArray4, PyReadonlyArray1, PyReadonlyArray4};
use pyo3::{prelude::*, Bound};
mod alpha_raw_view;
use crate::dia_data_builder::DIADataBuilder;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;
use crate::tims_converter;
pub use alpha_raw_view::AlphaRawView;

/// DIAData structure using optimized memory layout
///
/// This structure achieves >99.9% memory overhead reduction compared to the original
/// by using consolidated arrays instead of millions of individual allocations.
#[pyclass]
pub struct DIAData {
    pub rt_index: RTIndex,
    pub quadrupole_observations: Vec<QuadrupoleObservation>,
    pub rt_values: Array1<f32>,
    pub cycle: Array4<f32>,
    /// 1/K0 lookup table (length = number of mobility scans per frame).
    /// Empty for non-mobility instruments; non-empty signals has_mobility() = true.
    pub mobility_values: Array1<f32>,
}

impl Default for DIAData {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl DIAData {
    #[new]
    pub fn new() -> Self {
        Self {
            rt_index: RTIndex::new(),
            quadrupole_observations: Vec::new(),
            rt_values: Array1::zeros((0,)),
            cycle: Array4::zeros((0, 0, 0, 0)),
            mobility_values: Array1::zeros((0,)),
        }
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        spectrum_delta_scan_idx,
        isolation_lower_mz,
        isolation_upper_mz,
        spectrum_peak_start_idx,
        spectrum_peak_stop_idx,
        spectrum_cycle_idx,
        spectrum_rt,
        peak_mz,
        peak_intensity,
        cycle,
        spectrum_scan_idx=None,
        mobility_values=None,
    ))]
    pub fn from_arrays<'py>(
        spectrum_delta_scan_idx: PyReadonlyArray1<'py, i64>,
        isolation_lower_mz: PyReadonlyArray1<'py, f32>,
        isolation_upper_mz: PyReadonlyArray1<'py, f32>,
        spectrum_peak_start_idx: PyReadonlyArray1<'py, i64>,
        spectrum_peak_stop_idx: PyReadonlyArray1<'py, i64>,
        spectrum_cycle_idx: PyReadonlyArray1<'py, i64>,
        spectrum_rt: PyReadonlyArray1<'py, f32>,
        peak_mz: PyReadonlyArray1<'py, f32>,
        peak_intensity: PyReadonlyArray1<'py, f32>,
        cycle: PyReadonlyArray4<'py, f32>,
        _py: Python<'py>,
        // Optional mobility arrays — callers that don't have mobility data omit
        // these (Python keyword arguments with defaults).
        spectrum_scan_idx: Option<PyReadonlyArray1<'py, u16>>,
        mobility_values: Option<PyReadonlyArray1<'py, f32>>,
    ) -> PyResult<Self> {
        // Build a zero-length scan_idx array when not provided so AlphaRawView
        // can always hold a valid (possibly empty) view.
        let scan_idx_owned: Array1<u16>;
        let scan_idx_view = match &spectrum_scan_idx {
            Some(arr) => arr.as_array(),
            None => {
                scan_idx_owned = Array1::zeros(0);
                scan_idx_owned.view()
            }
        };

        let alpha_raw_view = AlphaRawView::new(
            spectrum_delta_scan_idx.as_array(),
            isolation_lower_mz.as_array(),
            isolation_upper_mz.as_array(),
            spectrum_peak_start_idx.as_array(),
            spectrum_peak_stop_idx.as_array(),
            spectrum_cycle_idx.as_array(),
            spectrum_rt.as_array(),
            peak_mz.as_array(),
            peak_intensity.as_array(),
            cycle.as_array(),
            scan_idx_view,
        );

        // Use optimized builder
        let mut dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

        // Store the 1/K0 lookup table when provided
        if let Some(mv) = mobility_values {
            dia_data.mobility_values = mv.as_array().to_owned();
        }

        Ok(dia_data)
    }

    /// Convert raw timsTOF CSR arrays to a `DIAData` without going through Python.
    ///
    /// This replaces the `for f in range(n_frames)` loop in `tims_to_ng()` with a
    /// parallel Rayon implementation that runs in seconds instead of minutes.
    ///
    /// # Python signature
    ///
    /// ```python
    /// DIAData.from_tims_arrays(
    ///     push_indices,       # uint32  (n_peaks,)
    ///     tof_indptr,         # int64   (tof_max+1,)
    ///     intensity_values,   # uint16  (n_peaks,)
    ///     mz_values,          # float64 (tof_max,)   – converted to f32 inside Rust
    ///     rt_values,          # float32 (n_frames,)  – already in seconds
    ///     mobility_values,    # float32 (scan_max,)  – 1/K0 lookup table
    ///     cycle,              # float32 (1, subcycle_len, scan_max, 2)
    ///     n_frames,           # int
    ///     scan_max,           # int
    ///     cycle_len,          # int
    /// )
    /// ```
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        push_indices,
        tof_indptr,
        intensity_values,
        mz_values,
        rt_values,
        mobility_values,
        cycle,
        n_frames,
        scan_max,
        cycle_len,
    ))]
    pub fn from_tims_arrays<'py>(
        push_indices: PyReadonlyArray1<'py, u32>,
        tof_indptr: PyReadonlyArray1<'py, i64>,
        intensity_values: PyReadonlyArray1<'py, u16>,
        mz_values: PyReadonlyArray1<'py, f64>,
        rt_values: PyReadonlyArray1<'py, f32>,
        mobility_values: PyReadonlyArray1<'py, f32>,
        cycle: PyReadonlyArray4<'py, f32>,
        n_frames: usize,
        scan_max: usize,
        cycle_len: usize,
    ) -> PyResult<Self> {
        // Validate cycle array shape: must be (1, cycle_len, scan_max, 2)
        // Use ndarray ArrayView shape (always available without extra traits)
        let cycle_arr = cycle.as_array();
        let cycle_shape = cycle_arr.shape();
        if cycle_shape[0] != 1 || cycle_shape[3] != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "cycle must have shape (1, cycle_len, scan_max, 2), got {:?}",
                cycle_shape
            )));
        }

        // Get contiguous slices for the converter
        let push_slice = push_indices.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("push_indices must be C-contiguous")
        })?;
        let tof_ptr_slice = tof_indptr.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("tof_indptr must be C-contiguous")
        })?;
        let int_slice = intensity_values.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("intensity_values must be C-contiguous")
        })?;
        let mz_slice = mz_values.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("mz_values must be C-contiguous")
        })?;
        let rt_slice = rt_values.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("rt_values must be C-contiguous")
        })?;
        let mob_slice = mobility_values.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("mobility_values must be C-contiguous")
        })?;
        let cycle_slice = cycle.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("cycle must be C-contiguous")
        })?;

        // Run Rust converter (parallel Rayon)
        let result = tims_converter::convert(
            push_slice,
            tof_ptr_slice,
            int_slice,
            mz_slice,
            rt_slice,
            mob_slice,
            cycle_slice,
            n_frames,
            scan_max,
            cycle_len,
        );

        // Build AlphaRawView over the owned result arrays
        let alpha_raw_view = AlphaRawView::new(
            result.spectrum_delta_scan_idx.view(),
            result.isolation_lower_mz.view(),
            result.isolation_upper_mz.view(),
            result.spectrum_peak_start_idx.view(),
            result.spectrum_peak_stop_idx.view(),
            result.spectrum_cycle_idx.view(),
            result.spectrum_rt.view(),
            result.peak_mz.view(),
            result.peak_intensity.view(),
            // cycle_arr is the ndarray view already extracted from the PyReadonlyArray4
            cycle_arr,
            result.peak_scan_idx.view(),
        );

        let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

        // NOTE: We intentionally do NOT store mobility_values here (has_mobility() stays false).
        // Scan indices are threaded through the QuadrupoleObservation structures for future
        // Step 5 (scan-aware PeakGroupSelection), but the mobility optimizer in AlphaDIA
        // currently has no support for scan-collapsed data: it would wait for mobility
        // convergence that can never happen, yielding 0 identifications.
        //
        // When Step 5 lands (native 3D 1/K0 scoring), flip this back to:
        //   dia_data.mobility_values = result.mobility_values;
        // and set `has_native_mobility: bool` to gate the optimizer.

        Ok(dia_data)
    }

    #[getter]
    pub fn num_observations(&self) -> usize {
        self.quadrupole_observations.len()
    }

    pub fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize> {
        let mut valid_observations = Vec::new();
        for (i, obs) in self.quadrupole_observations.iter().enumerate() {
            if obs.isolation_window[0] <= precursor_mz && obs.isolation_window[1] >= precursor_mz {
                valid_observations.push(i);
            }
        }
        valid_observations
    }

    /// Returns the memory footprint of the optimized DIAData structure in bytes
    pub fn memory_footprint_bytes(&self) -> usize {
        let mut total_size = 0;

        // Size of RTIndex (MZIndex is global and not owned by this struct)
        total_size += self.rt_index.rt.len() * std::mem::size_of::<f32>();

        // Size of quadrupole_observations Vec overhead
        total_size += std::mem::size_of::<Vec<QuadrupoleObservation>>();

        // Size of each optimized QuadrupoleObservation
        for obs in &self.quadrupole_observations {
            total_size += obs.memory_footprint_bytes();
        }

        total_size
    }

    /// Returns the memory footprint in megabytes for easier reading
    pub fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }

    #[getter]
    pub fn has_mobility(&self) -> bool {
        !self.mobility_values.is_empty()
    }

    #[getter]
    pub fn has_ms1(&self) -> bool {
        // The MS1 observation has isolation_window [0.0, 0.0]
        self.quadrupole_observations
            .iter()
            .any(|obs| obs.isolation_window[0] == 0.0 && obs.isolation_window[1] == 0.0)
    }

    #[getter]
    pub fn mobility_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_array(py, &self.mobility_values)
    }

    #[getter]
    pub fn rt_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_array(py, &self.rt_values)
    }

    #[getter]
    pub fn cycle<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f32>> {
        PyArray4::from_array(py, &self.cycle)
    }
}

// Implement the DIADataTrait for DIAData
impl crate::traits::DIADataTrait for DIAData {
    type QuadrupoleObservation = crate::quadrupole_observation::QuadrupoleObservation;

    fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize> {
        self.get_valid_observations(precursor_mz)
    }

    fn mz_index(&self) -> &crate::mz_index::MZIndex {
        MZIndex::global()
    }

    fn rt_index(&self) -> &crate::rt_index::RTIndex {
        &self.rt_index
    }

    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation] {
        &self.quadrupole_observations
    }

    fn memory_footprint_bytes(&self) -> usize {
        self.memory_footprint_bytes()
    }

    fn mobility_values(&self) -> &[f32] {
        self.mobility_values.as_slice().unwrap_or(&[])
    }

    fn has_ms1(&self) -> bool {
        self.quadrupole_observations
            .iter()
            .any(|obs| obs.isolation_window[0] == 0.0 && obs.isolation_window[1] == 0.0)
    }

    fn extract_ms1_isotopes(
        &self,
        isotope_mz: &[f32],
        cycle_start: usize,
        cycle_stop: usize,
        scan_start: u16,
        scan_stop: u16,
        mass_tolerance_ppm: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        // Delegate to the inherent method on DIAData
        DIAData::extract_ms1_isotopes(
            self,
            isotope_mz,
            cycle_start,
            cycle_stop,
            scan_start,
            scan_stop,
            mass_tolerance_ppm,
        )
    }
}

/// MS1 isotope extraction methods (not exposed to Python)
impl DIAData {
    /// Find the index of the MS1 observation (isolation_window == [0, 0]).
    ///
    /// Returns `None` if no MS1 observation exists.
    pub fn get_ms1_observation_index(&self) -> Option<usize> {
        self.quadrupole_observations
            .iter()
            .position(|obs| obs.isolation_window[0] == 0.0 && obs.isolation_window[1] == 0.0)
    }

    /// Extract MS1 isotope intensities from the MS1 observation.
    ///
    /// For each isotope m/z, sums intensity from MS1 cycles within
    /// `[cycle_start, cycle_stop)` and within the scan band `[scan_start, scan_stop)`.
    ///
    /// Returns `(sum_intensity_per_isotope, max_height_per_isotope, weighted_mz_per_isotope)`.
    pub fn extract_ms1_isotopes(
        &self,
        isotope_mz: &[f32],
        cycle_start: usize,
        cycle_stop: usize,
        scan_start: u16,
        scan_stop: u16,
        mass_tolerance_ppm: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n_isotopes = isotope_mz.len();
        let mut sum_intensity = vec![0.0f32; n_isotopes];
        let mut max_height = vec![0.0f32; n_isotopes];
        let mut weighted_mz = vec![0.0f32; n_isotopes];

        let ms1_idx = match self.get_ms1_observation_index() {
            Some(idx) => idx,
            None => return (sum_intensity, max_height, weighted_mz),
        };

        let ms1_obs = &self.quadrupole_observations[ms1_idx];
        let mz_index = MZIndex::global();
        let n_cycles = cycle_stop.saturating_sub(cycle_start);
        if n_cycles == 0 {
            return (sum_intensity, max_height, weighted_mz);
        }

        // For each isotope m/z, extract a mini-XIC from the MS1 observation
        // then compute sum, height (max per cycle), and intensity-weighted m/z.
        for (iso_idx, &iso_mz) in isotope_mz.iter().enumerate() {
            // Use a temporary XIC array for this isotope
            let mut xic = vec![0.0f32; n_cycles];
            let mut mz_xic = vec![0.0f32; n_cycles];

            // Calculate the m/z window for this isotope
            let lower_mz = iso_mz * (1.0 - mass_tolerance_ppm * 1e-6);
            let upper_mz = iso_mz * (1.0 + mass_tolerance_ppm * 1e-6);

            // Iterate over m/z bins that fall within tolerance
            for mz_bin_idx in mz_index.mz_range_indices(lower_mz, upper_mz) {
                let start_pos = ms1_obs.slice_starts[mz_bin_idx] as usize;
                let end_pos = ms1_obs.slice_starts[mz_bin_idx + 1] as usize;

                if start_pos >= end_pos {
                    continue;
                }

                let cycles_slice = &ms1_obs.cycle_indices[start_pos..end_pos];
                let intensities_slice = &ms1_obs.intensities[start_pos..end_pos];
                let has_scan_data = !ms1_obs.scan_indices.is_empty();

                // Binary search for the start of the cycle range
                let search_start = cycles_slice
                    .binary_search(&(cycle_start as u16))
                    .unwrap_or_else(|i| i);

                for peak_idx in search_start..cycles_slice.len() {
                    let cycle_idx = cycles_slice[peak_idx] as usize;
                    if cycle_idx >= cycle_stop {
                        break;
                    }
                    if cycle_idx < cycle_start {
                        continue;
                    }

                    // Scan-band filter if applicable
                    if has_scan_data && scan_stop < u16::MAX {
                        let scan = ms1_obs.scan_indices[start_pos + peak_idx];
                        if scan < scan_start || scan >= scan_stop {
                            continue;
                        }
                    }

                    let intensity = intensities_slice[peak_idx];
                    let rel_cycle = cycle_idx - cycle_start;
                    xic[rel_cycle] += intensity;

                    // Running weighted m/z average
                    let bin_mz = mz_index.mz[mz_bin_idx];
                    let old_sum = mz_xic[rel_cycle];
                    let new_sum = old_sum + intensity;
                    if new_sum > 0.0 {
                        // weighted_mz = (old_weighted * old_sum + bin_mz * intensity) / new_sum
                        // But we don't store the running weighted mz separately; use raw accumulation
                        mz_xic[rel_cycle] =
                            (mz_xic[rel_cycle] * old_sum + bin_mz * intensity) / new_sum;
                    }
                }
            }

            // Compute features from XIC: sum, max per cycle (height), and weighted m/z
            let mut total_intensity = 0.0f32;
            let mut total_weight = 0.0f32;
            let mut peak_height = 0.0f32;

            for c in 0..n_cycles {
                total_intensity += xic[c];
                if xic[c] > peak_height {
                    peak_height = xic[c];
                }
                if xic[c] > 0.0 {
                    total_weight += xic[c];
                }
            }

            sum_intensity[iso_idx] = total_intensity;
            max_height[iso_idx] = peak_height;

            // Intensity-weighted mean m/z across cycles
            if total_weight > 0.0 {
                let mut mz_weighted_sum = 0.0f32;
                for c in 0..n_cycles {
                    if xic[c] > 0.0 {
                        mz_weighted_sum += mz_xic[c] * xic[c];
                    }
                }
                weighted_mz[iso_idx] = mz_weighted_sum / total_weight;
            }
        }

        (sum_intensity, max_height, weighted_mz)
    }
}

#[cfg(test)]
mod tests;
