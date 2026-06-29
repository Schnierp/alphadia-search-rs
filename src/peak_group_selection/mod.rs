use numpy::ndarray::Array1;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::{max, min};
use std::time::Instant;

use crate::candidate::{Candidate, CandidateCollection};
use crate::convolution::convolution;
use crate::dense_xic_observation::DenseXICObservation;
use crate::dia_data::DIAData;
use crate::kernel::GaussianKernel;
use crate::precursor::Precursor;
use crate::score::axis_log_dot_product;
use crate::traits::DIADataTrait;
use crate::SpecLibFlat;

pub mod parameters;
pub use parameters::SelectionParameters;

/// Finds local maxima in a 1D array.
/// A local maximum is defined as a point that is higher than the 2 points to its left and right. NOT COMPLETELY
/// Returns a tuple of two vectors: (indices, values) sorted by value in descending order.
fn find_local_maxima(array: &Array1<f32>, offset: usize) -> (Vec<usize>, Vec<f32>) {
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let len = array.len();

    // Need at least 5 points to find a local maximum with 2 points on each side
    if len < 5 {
        return (indices, values);
    }

    // Check each point (except the first and last 2) for local maxima
    for i in 2..len - 2 {
        if array[i - 2] < array[i - 1]
            && array[i - 1] < array[i]
            && array[i] > array[i + 1]
            && array[i + 1] > array[i + 2]
        {
            indices.push(i + offset);
            values.push(array[i]);
        }
    }

    // Sort by value in descending order
    if !values.is_empty() {
        // Create index mapping for sorting
        let mut idx_map: Vec<usize> = (0..values.len()).collect();
        idx_map.sort_by(|&a, &b| {
            values[b]
                .partial_cmp(&values[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Reorder both vectors using the sorted mapping
        let sorted_indices: Vec<usize> = idx_map.iter().map(|&i| indices[i]).collect();
        let sorted_values: Vec<f32> = idx_map.iter().map(|&i| values[i]).collect();

        indices = sorted_indices;
        values = sorted_values;
    }

    (indices, values)
}

/// Compute `(scan_start, scan_stop)` indices into the mobility lookup table for
/// a predicted 1/K0 value and a tolerance (both in 1/K0 units).
///
/// Returns `(0, u16::MAX)` (= accept all scans) when:
/// - `scan_tolerance == 0.0` (disabled), or
/// - `mobility_values` is empty (non-timsTOF instrument), or
/// - `predicted_1k0 == 0.0` (mobility not set for this precursor).
///
/// The timsTOF `mobility_values` array is ordered from **high to low** 1/K0
/// (i.e. `mobility_values[0]` is the highest mobility).  To find the scan
/// range `[predicted_1k0 - tol, predicted_1k0 + tol]` we search for the
/// upper bound of the range in the descending array, then the lower bound.
fn compute_scan_band(
    mobility_values: &[f32],
    predicted_1k0: f32,
    scan_tolerance: f32,
) -> (u16, u16) {
    // Return "all scans" sentinel when filtering is disabled or data absent
    if scan_tolerance == 0.0
        || mobility_values.is_empty()
        || predicted_1k0 == 0.0
    {
        return (0, u16::MAX);
    }

    let lo_1k0 = predicted_1k0 - scan_tolerance;
    let hi_1k0 = predicted_1k0 + scan_tolerance;

    // mobility_values is in DESCENDING order (high mobility first).
    // We want all indices i where lo_1k0 <= mobility_values[i] <= hi_1k0.
    //
    // scan_start = first index where mobility_values[i] <= hi_1k0
    //            = partition point of (x > hi_1k0) from the left
    let scan_start = mobility_values.partition_point(|&x| x > hi_1k0);

    // scan_stop = first index where mobility_values[i] < lo_1k0
    //           = partition point of (x >= lo_1k0) from the left
    let scan_stop = mobility_values.partition_point(|&x| x >= lo_1k0);

    if scan_stop <= scan_start {
        // No scans in range — return empty band but avoid panic; scorer will
        // see zero XIC and produce low scores.
        let mid = (scan_start as u16).saturating_add(1);
        return (mid.saturating_sub(1), mid);
    }

    (scan_start as u16, scan_stop as u16)
}

#[pyclass]
pub struct PeakGroupSelection {
    kernel: GaussianKernel,
    params: SelectionParameters,
}

#[pymethods]
impl PeakGroupSelection {
    #[new]
    pub fn new(params: SelectionParameters) -> Self {
        Self {
            kernel: GaussianKernel::new(
                params.fwhm_rt,
                1.0, // sigma_scale_rt
                params.kernel_size,
                1.0, // rt_resolution
            ),
            params,
        }
    }

    pub fn search(&self, dia_data: &DIAData, lib: &SpecLibFlat) -> CandidateCollection {
        self.search_generic(dia_data, lib)
    }
}

impl PeakGroupSelection {
    /// Generic search function that works with any type implementing DIADataTrait
    fn search_generic<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
    ) -> CandidateCollection {
        let start_time = Instant::now();
        // Parallel iteration over precursor indices with filter_map to collect candidates
        let candidates: Vec<Candidate> = (0..lib.num_precursors())
            .into_par_iter()
            .filter_map(|i| {
                let precursor = lib.get_precursor_filtered(
                    i,
                    true, // Always filter non-zero intensities for scoring
                    true, // Filter Y1 ions by default
                    self.params.top_k_fragments,
                );
                self.search_precursor_generic(
                    dia_data,
                    &precursor,
                    self.params.mass_tolerance,
                    self.params.rt_tolerance,
                    self.params.candidate_count,
                )
            })
            .flatten()
            .collect();
        let end_time = Instant::now();
        let duration = end_time.duration_since(start_time);

        let precursors_per_second = lib.num_precursors() as f32 / duration.as_secs_f32();
        println!("Precursors per second: {precursors_per_second:?}");
        println!("Found {} candidates", candidates.len());

        CandidateCollection::from_vec(candidates)
    }

    /// Generic precursor search function that works with any type implementing DIADataTrait
    fn search_precursor_generic<T: DIADataTrait>(
        &self,
        dia_data: &T,
        precursor: &Precursor,
        mass_tolerance: f32,
        rt_tolerance: f32,
        candidate_count: usize,
    ) -> Option<Vec<Candidate>> {
        let (cycle_start_idx, cycle_stop_idx) = dia_data.rt_index().get_cycle_idx_limits(
            precursor.rt,
            rt_tolerance,
            self.params.kernel_size,
        );

        // Validate cycle range
        if cycle_stop_idx <= cycle_start_idx {
            return None;
        }

        // Compute scan band from predicted mobility + tolerance.
        // Returns (0, u16::MAX) when scan filtering is disabled or unavailable.
        let (scan_start, scan_stop) = compute_scan_band(
            dia_data.mobility_values(),
            precursor.mobility,
            self.params.scan_tolerance,
        );

        // Create dense XIC observation using the filtered precursor fragments,
        // restricted to the mobility band if scan data is available.
        let dense_xic_obs = DenseXICObservation::new_with_scan_band(
            dia_data,
            precursor.mz,
            cycle_start_idx,
            cycle_stop_idx,
            scan_start,
            scan_stop,
            mass_tolerance,
            &precursor.fragment_mz,
        );

        let convolved_xic = convolution(&self.kernel, &dense_xic_obs.dense_xic);

        let score = axis_log_dot_product(&convolved_xic, &precursor.fragment_intensity);

        let (local_maxima_indices, local_maxima_values) =
            find_local_maxima(&score, cycle_start_idx);

        // Take top maxima (they're already sorted by value in descending order)
        let max_count = std::cmp::min(candidate_count, local_maxima_indices.len());

        let mut candidates = Vec::new();

        for i in 0..max_count {
            let cycle_center_idx = local_maxima_indices[i];
            let score = local_maxima_values[i];

            let cand_cycle_start = max(0, cycle_center_idx - self.params.peak_length);
            let cand_cycle_stop = min(
                cycle_center_idx + self.params.peak_length + 1,
                dia_data.rt_index().len(),
            );

            // Propagate sentinel (0, u16::MAX) unchanged so the scorer can detect
            // "no mobility filtering" and fall back to accepting all scans.
            // DO NOT zero out scan_stop when the sentinel fires — scan_stop=0
            // would cause fill_xic_slice_for_scan_band to reject every peak
            // (condition: scan >= scan_stop=0 is always true for u16 values).
            let scan_start_cand = scan_start as usize;
            let scan_stop_cand = scan_stop as usize;
            let scan_center = if scan_stop == u16::MAX {
                0usize  // placeholder; scorer re-detects sentinel
            } else {
                (scan_start_cand + scan_stop_cand) / 2
            };

            let mut candidate = Candidate::new(
                precursor.precursor_idx,
                i,
                score,
                cand_cycle_start,
                cycle_center_idx,
                cand_cycle_stop,
            );
            candidate.scan_center = scan_center;
            candidate.scan_start = scan_start_cand;
            candidate.scan_stop = scan_stop_cand;

            candidates.push(candidate);
        }

        Some(candidates)
    }
}

#[cfg(test)]
mod tests;
