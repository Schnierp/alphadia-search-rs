use crate::dia_data::AlphaRawView;
use crate::dia_data::DIAData;
use crate::mz_index::MZIndex;
use crate::quadrupole_observation::QuadrupoleObservation;
use crate::rt_index::RTIndex;

/// DIAData builder with single-pass binning and full parallelization
pub struct DIADataBuilder;

impl DIADataBuilder {
    pub fn from_alpha_raw(alpha_raw_view: &AlphaRawView) -> DIAData {
        let rt_index = RTIndex::from_alpha_raw(alpha_raw_view);

        // Single-phase parallel observation building
        let quadrupole_observations = Self::build_observations_rayon_parallel(alpha_raw_view);

        DIAData {
            rt_index,
            quadrupole_observations,
            rt_values: alpha_raw_view.spectrum_rt.to_owned(),
            cycle: alpha_raw_view.cycle.to_owned(),
            mobility_values: if alpha_raw_view.has_mobility() {
                // Stored as a contiguous owned array; Python passes mobility_values
                // (the 1/K0 lookup table) via from_arrays() and it is kept here
                // for has_mobility() / mobility_values() queries from Python.
                // At this point we don't have direct access to the lookup table
                // (it comes in via from_arrays, not AlphaRawView) — the field
                // will be populated by from_arrays() after builder returns.
                numpy::ndarray::Array1::zeros(0)
            } else {
                numpy::ndarray::Array1::zeros(0)
            },
        }
    }

    /// Single-phase parallel observation building using rayon
    /// Iterates over all delta_scan_idx values and builds each observation in parallel
    ///
    /// # Diagonal PASEF support
    ///
    /// A single `delta_scan_idx` (DIA subcycle position) can carry MORE THAN
    /// ONE isolation window when the acquisition is diagonal PASEF: the
    /// window itself varies with ion-mobility scan index within one
    /// subcycle. `AlphaRawView.isolation_lower_mz`/`isolation_upper_mz` are
    /// per-SPECTRUM (per-frame) values, one row per real acquisition frame
    /// -- taking the first matching spectrum's window and assuming it holds
    /// for the WHOLE subcycle (the previous behavior) silently discards
    /// every OTHER window that also occurs at that subcycle position,
    /// across every frame that shares it. Confirmed on a real diagonal-PASEF
    /// file: this destroyed the lower-m/z window at every one of 24 diagonal
    /// subcycles, producing a hard floor at 572.83 m/z below which NO
    /// precursor could ever be found (see PHASE6E_ISOLATION_WINDOW_COLLAPSE.md).
    ///
    /// Fix: for each `delta_scan_idx`, resolve the TRUE per-peak window
    /// using `alpha_raw_view.cycle[0, delta_scan_idx, scan_idx, :]` (the
    /// full (subcycle, scan) -> [lower, upper] acquisition map, passed
    /// through unchanged from Python) rather than trusting any single
    /// per-spectrum value, then build ONE `QuadrupoleObservation` per
    /// DISTINCT window actually present at that subcycle position. A
    /// non-diagonal subcycle (the common case, exactly one window across
    /// all scans) still yields exactly one observation, byte-for-byte
    /// equivalent to the old behavior.
    fn build_observations_rayon_parallel(
        alpha_raw_view: &AlphaRawView,
    ) -> Vec<QuadrupoleObservation> {
        use rayon::prelude::*;

        let has_mobility = alpha_raw_view.has_mobility();

        // Find the maximum delta_scan_idx (around 300)
        let max_delta_scan_idx = alpha_raw_view
            .spectrum_delta_scan_idx
            .iter()
            .max()
            .copied()
            .unwrap_or(0);

        // Build observations in parallel for each delta_scan_idx. Each call
        // returns a Vec (usually len 1, >1 only for a diagonal subcycle) --
        // flatten into the final observation list.
        let observations: Vec<QuadrupoleObservation> = (0..=max_delta_scan_idx)
            .into_par_iter()
            .flat_map(|delta_scan_idx| {
                Self::build_observations_for_subcycle(alpha_raw_view, delta_scan_idx, has_mobility)
            })
            .collect();

        observations
    }

    /// Resolve the true per-scan isolation window for one subcycle position
    /// from the full acquisition map (`cycle[0, delta_scan_idx, :, :]`),
    /// returning every DISTINCT nonzero `[lower, upper]` window present and,
    /// for each, the set of scan indices where it is active. A scan with no
    /// active window at all (`lower == upper == 0` after clamping negative
    /// sentinels to 0) is a genuine acquisition gap and is excluded from
    /// every segment -- never merged into one, never invented as a union.
    ///
    /// Returns an empty Vec when the subcycle has NO nonzero window
    /// anywhere (the MS1 slot, or an all-gap subcycle), OR when `cycle`
    /// doesn't actually carry real per-scan isolation data for this
    /// acquisition (shape `[.., .., .., 2]` is required; test fixtures and
    /// any other caller that never populates a real cycle array pass a
    /// degenerate placeholder, e.g. shape `(1,1,1,1)`) -- callers must
    /// handle an empty Vec by falling back to the `[0.0, 0.0]` MS1 sentinel
    /// or the legacy per-spectrum isolation_lower_mz/isolation_upper_mz
    /// values, exactly as the pre-existing "no matching spectra" path
    /// already does.
    fn resolve_subcycle_segments(
        alpha_raw_view: &AlphaRawView,
        delta_scan_idx: i64,
    ) -> Vec<([f32; 2], Vec<u16>)> {
        let cycle = &alpha_raw_view.cycle;
        let shape = cycle.shape();

        // Degenerate/placeholder cycle array (e.g. test fixtures that never
        // populate real per-scan isolation data) -- cannot resolve anything,
        // fall back to the legacy per-spectrum path.
        if shape[3] < 2 {
            return Vec::new();
        }

        let scan_max = shape[2];

        if delta_scan_idx < 0 || delta_scan_idx as usize >= shape[1] {
            return Vec::new();
        }
        let sub = delta_scan_idx as usize;

        // window_of_scan[scan] = Some([lower, upper]) if nonzero, else None (gap).
        let mut segments: Vec<([f32; 2], Vec<u16>)> = Vec::new();
        for scan in 0..scan_max {
            let lower = cycle[[0, sub, scan, 0]].max(0.0);
            let upper = cycle[[0, sub, scan, 1]].max(0.0);
            if lower == 0.0 && upper == 0.0 {
                continue; // genuine gap -- no window active at this scan
            }
            let window = [lower, upper];
            // Find (or create) the segment for this exact window. Linear
            // scan is fine -- confirmed at most 2 distinct windows per
            // subcycle on real diagonal-PASEF data, and scan_max itself is
            // only ~1000, so this never approaches a hot path.
            match segments.iter_mut().find(|(w, _)| *w == window) {
                Some((_, scans)) => scans.push(scan as u16),
                None => segments.push((window, vec![scan as u16])),
            }
        }
        segments
    }

    /// Build every `QuadrupoleObservation` for one subcycle position --
    /// usually one, more than one only for a diagonal subcycle.
    fn build_observations_for_subcycle(
        alpha_raw_view: &AlphaRawView,
        target_delta_scan_idx: i64,
        has_mobility: bool,
    ) -> Vec<QuadrupoleObservation> {
        let segments = Self::resolve_subcycle_segments(alpha_raw_view, target_delta_scan_idx);

        if segments.is_empty() {
            // MS1 subcycle (or an all-gap subcycle) -- preserve the
            // pre-existing [0.0, 0.0] MS1-sentinel behavior exactly.
            return vec![Self::build_single_observation_rayon(
                alpha_raw_view,
                target_delta_scan_idx,
                has_mobility,
                None,
            )];
        }

        segments
            .into_iter()
            .map(|(window, active_scans)| {
                let active_scan_set: std::collections::HashSet<u16> =
                    active_scans.into_iter().collect();
                Self::build_single_observation_rayon(
                    alpha_raw_view,
                    target_delta_scan_idx,
                    has_mobility,
                    Some((window, active_scan_set)),
                )
            })
            .collect()
    }

    /// Build a single observation for a given delta_scan_idx using rayon for internal parallelization
    ///
    /// `segment` is `None` for the legacy "one window for the whole
    /// subcycle" path (used when `resolve_subcycle_segments` found no
    /// nonzero window at all, i.e. MS1). When `Some((window, active_scans))`,
    /// ONLY peaks whose own scan index is in `active_scans` are included --
    /// this is what correctly splits a diagonal subcycle's peaks between
    /// its distinct windows instead of assigning every peak in the subcycle
    /// to whichever window happened to be read from the first spectrum.
    fn build_single_observation_rayon(
        alpha_raw_view: &AlphaRawView,
        target_delta_scan_idx: i64,
        has_mobility: bool,
        segment: Option<([f32; 2], std::collections::HashSet<u16>)>,
    ) -> QuadrupoleObservation {
        let mz_index = MZIndex::global();
        // 2.1: Get all spectra with this delta_scan_idx and build list with spectra_idx
        let matching_spectra: Vec<usize> = alpha_raw_view
            .spectrum_delta_scan_idx
            .iter()
            .enumerate()
            .filter_map(|(spectrum_idx, &delta_scan_idx)| {
                if delta_scan_idx == target_delta_scan_idx {
                    Some(spectrum_idx)
                } else {
                    None
                }
            })
            .collect();

        if matching_spectra.is_empty() {
            // Return empty observation for missing delta_scan_idx
            let mut empty_obs = QuadrupoleObservation::new_with_capacity(
                [0.0, 0.0],
                0,
                mz_index.len(),
                0,
                has_mobility,
            );
            // Finalize all slices to ensure slice_starts has correct length
            for _ in 0..mz_index.len() {
                empty_obs.finalize_slice();
            }
            return empty_obs;
        }

        // Resolve this observation's isolation window: either the caller's
        // resolved segment (diagonal-aware path), or the legacy
        // first-spectrum value (MS1 / no-nonzero-window fallback only).
        let (isolation_lower, isolation_upper) = match &segment {
            Some((window, _)) => (window[0], window[1]),
            None => {
                let first_spectrum_idx = matching_spectra[0];
                (
                    alpha_raw_view.isolation_lower_mz[first_spectrum_idx],
                    alpha_raw_view.isolation_upper_mz[first_spectrum_idx],
                )
            }
        };

        let unique_cycles: std::collections::HashSet<_> = matching_spectra
            .iter()
            .map(|&spectrum_idx| alpha_raw_view.spectrum_cycle_idx[spectrum_idx])
            .collect();
        let num_cycles = unique_cycles.len();

        // 2.2: Sort peaks and accumulate QuadrupoleObservationNextGen in parallel
        // Tuple: (mz_idx, cycle_idx, scan_idx, intensity)
        let mut all_peaks: Vec<(usize, u16, u16, f32)> = Vec::new();

        // Collect all peaks from matching spectra, filtering to this
        // segment's active scans when a segment was resolved (diagonal
        // subcycle) -- a peak whose scan belongs to a DIFFERENT window at
        // this subcycle position is correctly excluded here, and picked up
        // instead by the sibling observation built for that other window.
        for &spectrum_idx in &matching_spectra {
            let cycle_idx = alpha_raw_view.spectrum_cycle_idx[spectrum_idx] as u16;
            let peak_start = alpha_raw_view.spectrum_peak_start_idx[spectrum_idx] as usize;
            let peak_stop = alpha_raw_view.spectrum_peak_stop_idx[spectrum_idx] as usize;

            for peak_idx in peak_start..peak_stop {
                let scan_idx = if has_mobility {
                    alpha_raw_view.spectrum_scan_idx[peak_idx]
                } else {
                    0u16
                };

                if let Some((_, active_scans)) = &segment {
                    if !active_scans.contains(&scan_idx) {
                        continue;
                    }
                }

                let mz = alpha_raw_view.peak_mz[peak_idx];
                let intensity = alpha_raw_view.peak_intensity[peak_idx];
                let mz_idx = mz_index.find_closest_index(mz);

                all_peaks.push((mz_idx, cycle_idx, scan_idx, intensity));
            }
        }

        // Sort peaks by (mz_idx, cycle_idx) to preserve temporal order within each mz_idx
        // This is critical for binary search correctness in fill_xic_slice
        all_peaks.sort_by_key(|(mz_idx, cycle_idx, _, _)| (*mz_idx, *cycle_idx));

        // Build observation with sorted peaks
        let mut obs = QuadrupoleObservation::new_with_capacity(
            [isolation_lower, isolation_upper],
            num_cycles,
            mz_index.len(),
            all_peaks.len(),
            has_mobility,
        );

        let mut current_mz_idx = 0;
        let mut peak_idx = 0;

        while current_mz_idx < mz_index.len() {
            // Add all peaks for current mz_idx
            while peak_idx < all_peaks.len() && all_peaks[peak_idx].0 == current_mz_idx {
                let (_, cycle_idx, scan_idx, intensity) = all_peaks[peak_idx];
                obs.add_peak_data(cycle_idx, scan_idx, intensity);
                peak_idx += 1;
            }

            obs.finalize_slice();
            current_mz_idx += 1;
        }

        obs
    }
}

#[cfg(test)]
mod tests;
