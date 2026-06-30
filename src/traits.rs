use crate::mz_index::MZIndex;
use crate::rt_index::RTIndex;
use numpy::ndarray::ArrayViewMut1;

/// Trait for DIA data structures that support peak group scoring
pub trait DIADataTrait {
    type QuadrupoleObservation: QuadrupoleObservationTrait;

    fn get_valid_observations(&self, precursor_mz: f32) -> Vec<usize>;
    fn mz_index(&self) -> &MZIndex;
    fn rt_index(&self) -> &RTIndex;
    fn quadrupole_observations(&self) -> &[Self::QuadrupoleObservation];

    // Common functionality that both implementations have
    fn num_observations(&self) -> usize {
        self.quadrupole_observations().len()
    }

    fn memory_footprint_bytes(&self) -> usize;

    fn memory_footprint_mb(&self) -> f64 {
        self.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// Return the mobility values (1/K0 lookup table).  Empty for non-mobility
    /// instruments.  Used by scan-band selection to convert predicted 1/K0 to
    /// scan index.
    fn mobility_values(&self) -> &[f32] {
        &[]
    }

    /// Whether MS1 data is available for isotope envelope extraction.
    fn has_ms1(&self) -> bool {
        false
    }

    /// Extract MS1 isotope intensities from the MS1 observation.
    ///
    /// For each isotope m/z, sums intensity from MS1 cycles within
    /// `[cycle_start, cycle_stop)` and within the scan band `[scan_start, scan_stop)`.
    ///
    /// Returns `(sum_intensity_per_isotope, max_height_per_isotope, weighted_mz_per_isotope)`.
    ///
    /// Default implementation returns zeros (override in concrete types with MS1 data).
    fn extract_ms1_isotopes(
        &self,
        isotope_mz: &[f32],
        _cycle_start: usize,
        _cycle_stop: usize,
        _scan_start: u16,
        _scan_stop: u16,
        _mass_tolerance_ppm: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = isotope_mz.len();
        (vec![0.0; n], vec![0.0; n], vec![0.0; n])
    }
}

/// Trait for quadrupole observation types that support XIC slice filling
pub trait QuadrupoleObservationTrait {
    fn fill_xic_slice(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    );

    fn fill_xic_and_mz_slice(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        dense_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        mz: f32,
    );

    /// Scan-band-filtered XIC fill.  Falls back to full-scan behaviour when
    /// scan data is unavailable (non-mobility instrument: `scan_start=0,
    /// scan_stop=u16::MAX`).
    fn fill_xic_slice_for_scan_band(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        scan_start: u16,
        scan_stop: u16,
        mass_tolerance: f32,
        mz: f32,
    );

    /// Scan-band-filtered combined XIC + m/z fill.
    fn fill_xic_and_mz_slice_for_scan_band(
        &self,
        mz_index: &MZIndex,
        dense_xic: &mut ArrayViewMut1<f32>,
        dense_mz: &mut ArrayViewMut1<f32>,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        scan_start: u16,
        scan_stop: u16,
        mass_tolerance: f32,
        mz: f32,
    );
}
