//! AlphaRawView: zero-copy view over AlphaRaw spectrum and peak arrays
//!
//! This module provides the `AlphaRawView` struct, a lightweight view over
//! NumPy-backed arrays passed from Python via PyO3 and the `numpy` crate.
//! It is designed to interoperate with Python code and provides a zero-copy view over the data.

use numpy::ndarray::{ArrayBase, Dim, ViewRepr};

/// Zero-copy view over AlphaRaw arrays borrowed from Python
pub struct AlphaRawView<'py> {
    pub spectrum_delta_scan_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
    pub isolation_lower_mz: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
    pub isolation_upper_mz: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
    pub spectrum_peak_start_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
    pub spectrum_peak_stop_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
    pub spectrum_cycle_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
    pub spectrum_rt: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
    pub peak_mz: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
    pub peak_intensity: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
    pub cycle: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 4]>>,
    /// Per-peak ion-mobility scan index (timsTOF: scan within the TIMS push).
    /// Length equals the total number of peaks (same as peak_mz / peak_intensity).
    /// For non-mobility instruments supply a zero-length array; the builder
    /// treats an absent scan index as scan 0 and has_mobility() returns false.
    pub spectrum_scan_idx: ArrayBase<ViewRepr<&'py u16>, Dim<[usize; 1]>>,
}

impl<'py> AlphaRawView<'py> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spectrum_delta_scan_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
        isolation_lower_mz: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
        isolation_upper_mz: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
        spectrum_peak_start_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
        spectrum_peak_stop_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
        spectrum_cycle_idx: ArrayBase<ViewRepr<&'py i64>, Dim<[usize; 1]>>,
        spectrum_rt: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
        peak_mz: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
        peak_intensity: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 1]>>,
        cycle: ArrayBase<ViewRepr<&'py f32>, Dim<[usize; 4]>>,
        spectrum_scan_idx: ArrayBase<ViewRepr<&'py u16>, Dim<[usize; 1]>>,
    ) -> Self {
        Self {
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
            spectrum_scan_idx,
        }
    }

    /// Returns true when per-peak scan indices were provided (i.e. this is a
    /// mobility-enabled acquisition such as timsTOF diaPASEF).
    pub fn has_mobility(&self) -> bool {
        !self.spectrum_scan_idx.is_empty()
    }
}
