use crate::traits::{DIADataTrait, QuadrupoleObservationTrait};
use numpy::ndarray::Array2;

/// Encapsulates a dense XIC matrix with metadata about its construction
pub struct DenseXICObservation {
    /// Dense XIC matrix: [fragment_index, cycle_index] -> intensity
    pub dense_xic: Array2<f32>,

    /// Indices of observations that contributed to this dense XIC
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub contributing_obs_indices: Vec<usize>,

    /// Cycle range metadata
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_start_idx: usize,
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_stop_idx: usize,

    /// Mass tolerance used for extraction
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub mass_tolerance: f32,
}

impl DenseXICObservation {
    /// Create a new DenseXICObservation from DIA data and parameters.
    ///
    /// Accumulates intensity across ALL scans (no mobility filtering).
    #[inline]
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        fragment_mz: &[f32], // Use slice for better performance
    ) -> Self {
        Self::new_with_scan_band(
            dia_data,
            precursor_mz,
            cycle_start_idx,
            cycle_stop_idx,
            0,
            u16::MAX,
            mass_tolerance,
            fragment_mz,
        )
    }

    /// Create a new DenseXICObservation restricted to a mobility scan band.
    ///
    /// Only peaks with `scan_index ∈ [scan_start, scan_stop)` are accumulated.
    /// Pass `scan_start=0, scan_stop=u16::MAX` to accept all scans (equivalent
    /// to [`DenseXICObservation::new`]).
    #[inline]
    pub fn new_with_scan_band<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        scan_start: u16,
        scan_stop: u16,
        mass_tolerance: f32,
        fragment_mz: &[f32],
    ) -> Self {
        let mut dense_xic = Array2::zeros((fragment_mz.len(), cycle_stop_idx - cycle_start_idx));

        let valid_obs_idxs = dia_data.get_valid_observations(precursor_mz);

        for &obs_idx in &valid_obs_idxs {
            let obs = &dia_data.quadrupole_observations()[obs_idx];

            for (f_idx, &f_mz) in fragment_mz.iter().enumerate() {
                obs.fill_xic_slice_for_scan_band(
                    dia_data.mz_index(),
                    &mut dense_xic.row_mut(f_idx),
                    cycle_start_idx,
                    cycle_stop_idx,
                    scan_start,
                    scan_stop,
                    mass_tolerance,
                    f_mz,
                );
            }
        }

        Self {
            dense_xic,
            contributing_obs_indices: valid_obs_idxs,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }
}

/// Encapsulates dense XIC and m/z matrices with metadata about their construction
#[allow(dead_code)]
pub struct DenseXICMZObservation {
    /// Dense XIC matrix: [fragment_index, cycle_index] -> intensity
    pub dense_xic: Array2<f32>,

    /// Dense m/z matrix: [fragment_index, cycle_index] -> m/z
    pub dense_mz: Array2<f32>,

    /// Indices of observations that contributed to this dense XIC
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub contributing_obs_indices: Vec<usize>,

    /// Cycle range metadata
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_start_idx: usize,
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub cycle_stop_idx: usize,

    /// Mass tolerance used for extraction
    #[allow(dead_code)] // Metadata for debugging/analysis
    pub mass_tolerance: f32,
}

impl DenseXICMZObservation {
    /// Create a new DenseXICMZObservation accumulating all scans.
    #[inline]
    #[allow(dead_code)]
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        mass_tolerance: f32,
        fragment_mz: &[f32],
    ) -> Self {
        Self::new_with_scan_band(
            dia_data,
            precursor_mz,
            cycle_start_idx,
            cycle_stop_idx,
            0,
            u16::MAX,
            mass_tolerance,
            fragment_mz,
        )
    }

    /// Create a new DenseXICMZObservation restricted to a mobility scan band.
    ///
    /// Only peaks with `scan_index ∈ [scan_start, scan_stop)` are accumulated.
    #[inline]
    pub fn new_with_scan_band<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        scan_start: u16,
        scan_stop: u16,
        mass_tolerance: f32,
        fragment_mz: &[f32],
    ) -> Self {
        let n_fragments = fragment_mz.len();
        let n_cycles = cycle_stop_idx - cycle_start_idx;
        let mut dense_xic = Array2::zeros((n_fragments, n_cycles));
        let mut dense_mz = Array2::zeros((n_fragments, n_cycles));

        let valid_obs_idxs = dia_data.get_valid_observations(precursor_mz);

        for &obs_idx in &valid_obs_idxs {
            let obs = &dia_data.quadrupole_observations()[obs_idx];

            for (f_idx, &f_mz) in fragment_mz.iter().enumerate() {
                obs.fill_xic_and_mz_slice_for_scan_band(
                    dia_data.mz_index(),
                    &mut dense_xic.row_mut(f_idx),
                    &mut dense_mz.row_mut(f_idx),
                    cycle_start_idx,
                    cycle_stop_idx,
                    scan_start,
                    scan_stop,
                    mass_tolerance,
                    f_mz,
                );
            }
        }

        Self {
            dense_xic,
            dense_mz,
            contributing_obs_indices: valid_obs_idxs,
            cycle_start_idx,
            cycle_stop_idx,
            mass_tolerance,
        }
    }
}

/// Dense per-scan profiles for computing scan (mobility) correlation features.
///
/// Shape: `(n_fragments, scan_stop - scan_start)` — intensity summed across all
/// RT cycles for each fragment at each scan index.  This is the orthogonal view
/// to the standard dense XIC (which sums across scans to give per-cycle profiles).
pub struct DenseScanProfileObservation {
    /// Dense scan profile matrix: [fragment_index, scan_offset] -> intensity
    pub scan_profile: Array2<f32>,
}

impl DenseScanProfileObservation {
    /// Build per-scan intensity profiles from the raw DIA data.
    ///
    /// Returns `None` when:
    /// - `scan_start >= scan_stop` (no valid mobility range)
    /// - `scan_indices` are empty (non-mobility instrument)
    /// - `scan_stop == u16::MAX` (all-scans sentinel, no meaningful scan profile)
    ///
    /// Otherwise returns shape `(n_fragments, scan_stop - scan_start)`.
    pub fn new<T: DIADataTrait>(
        dia_data: &T,
        precursor_mz: f32,
        cycle_start_idx: usize,
        cycle_stop_idx: usize,
        scan_start: u16,
        scan_stop: u16,
        mass_tolerance: f32,
        fragment_mz: &[f32],
    ) -> Option<Self> {
        // Guard: no valid mobility range
        if scan_start >= scan_stop || scan_stop == u16::MAX {
            return None;
        }

        let n_scans = (scan_stop - scan_start) as usize;
        let n_fragments = fragment_mz.len();

        if n_scans < 2 || n_fragments == 0 {
            return None;
        }

        let mut scan_profile = Array2::zeros((n_fragments, n_scans));

        let valid_obs_idxs = dia_data.get_valid_observations(precursor_mz);

        // Check if the first observation has scan data; if not, bail out early
        if let Some(&first_obs_idx) = valid_obs_idxs.first() {
            let obs = &dia_data.quadrupole_observations()[first_obs_idx];
            if !obs.has_scan_data() {
                return None;
            }
        } else {
            return None;
        }

        for &obs_idx in &valid_obs_idxs {
            let obs = &dia_data.quadrupole_observations()[obs_idx];

            for (f_idx, &f_mz) in fragment_mz.iter().enumerate() {
                obs.fill_scan_profile_slice(
                    dia_data.mz_index(),
                    &mut scan_profile.row_mut(f_idx),
                    cycle_start_idx,
                    cycle_stop_idx,
                    scan_start,
                    scan_stop,
                    mass_tolerance,
                    f_mz,
                );
            }
        }

        Some(Self { scan_profile })
    }
}

#[cfg(test)]
mod tests;
