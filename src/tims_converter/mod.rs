//! TimsTOF → AlphaRawView conversion
//!
//! Converts raw timsTOF CSR arrays (as loaded by alpharaw's `TimsTOFTranspose`)
//! into the flat per-spectrum arrays consumed by [`crate::dia_data_builder::DIADataBuilder`].
//!
//! This replaces the Python `for f in range(n_frames)` loop in `tims_to_ng()`.
//! On a full-run timsTOF file (~50k frames × ~150 scans) the Python loop takes
//! several minutes; the Rayon-parallel Rust version runs in seconds.
//!
//! ## CSR layout (alpharaw TimsTOFTranspose)
//!
//! After `transpose()`:
//! ```text
//! _tof_indptr      int64   (tof_max+1,)   CSR row pointers indexed by tof_index
//! _push_indices    uint32  (n_peaks,)      push = frame*scan_max + scan
//! _intensity_values uint16 (n_peaks,)      intensities in tof-sorted order
//! mz_values        float64 (tof_max,)      m/z lookup table
//! rt_values        float64 (n_frames,)     already in seconds
//! mobility_values  float32 (scan_max,)     1/K0 lookup table
//! cycle            float64 (1,subcycle,scan_max,2)  isolation windows
//! ```
//!
//! ## What this module computes
//!
//! 1. `frame_of_peak = push / scan_max` and `scan_of_peak = push % scan_max`
//! 2. Invert `tof_indptr` → `tof_of_peak` (parallel np.repeat equivalent)
//! 3. Sort peaks by `(frame, tof)` — rayon par_sort
//! 4. Frame boundaries via binary search on the sorted frame array
//! 5. Per-frame peak arrays (mz, intensity, scan_idx) — parallel gather
//! 6. Build flat contiguous peak arrays with `peak_start_idx` / `peak_stop_idx`
//! 7. Compute `delta_scan_idx`, `cycle_idx`, isolation windows from `cycle`
//! 8. Assemble into an owned [`TimsConvertResult`] ready for `from_alpha_raw()`

use numpy::ndarray::Array1;
use rayon::prelude::*;

/// All per-spectrum / per-peak arrays needed to construct a [`crate::dia_data::DIAData`]
/// via [`crate::dia_data_builder::DIADataBuilder::from_alpha_raw`].
pub struct TimsConvertResult {
    // Per-spectrum (length = n_frames)
    pub spectrum_delta_scan_idx: Array1<i64>,
    pub isolation_lower_mz: Array1<f32>,
    pub isolation_upper_mz: Array1<f32>,
    pub spectrum_peak_start_idx: Array1<i64>,
    pub spectrum_peak_stop_idx: Array1<i64>,
    pub spectrum_cycle_idx: Array1<i64>,
    pub spectrum_rt: Array1<f32>,
    // Per-peak (length = total peaks after frame decomposition)
    pub peak_mz: Array1<f32>,
    pub peak_intensity: Array1<f32>,
    pub peak_scan_idx: Array1<u16>,
    /// 1/K0 lookup table (length = scan_max)
    pub mobility_values: Array1<f32>,
}

/// Convert raw timsTOF CSR arrays to flat AlphaRaw-style arrays.
///
/// # Arguments
///
/// * `push_indices`    — uint32 (n_peaks,):  push = frame*scan_max + scan
/// * `tof_indptr`      — int64  (tof_max+1,): CSR row pointers (tof-sorted)
/// * `intensity_values`— uint16 (n_peaks,):  intensities in tof-sorted order
/// * `mz_values`       — float64 (tof_max,): m/z lookup table
/// * `rt_values`       — float32 (n_frames,): RT in seconds
/// * `mobility_values` — float32 (scan_max,): 1/K0 lookup table
/// * `cycle`           — float32 (1,cycle_len,scan_max,2): isolation windows (flat, row-major)
/// * `n_frames`        — number of frames
/// * `scan_max`        — number of scans per frame
/// * `cycle_len`       — length of the DIA cycle (= cycle.shape[1])
pub fn convert(
    push_indices: &[u32],
    tof_indptr: &[i64],
    intensity_values: &[u16],
    mz_values: &[f64],
    rt_values: &[f32],
    mobility_values_in: &[f32],
    // cycle is passed as a flat slice; caller provides shape info
    cycle_flat: &[f32],     // length = 1 * cycle_len * scan_max * 2
    n_frames: usize,
    scan_max: usize,
    cycle_len: usize,
) -> TimsConvertResult {
    let n_peaks = push_indices.len();

    // ── Step 1: decode frame and scan per peak ───────────────────────────────
    // push = frame * scan_max + scan  →  frame = push / scan_max, scan = push % scan_max
    let scan_max_u32 = scan_max as u32;
    let frame_of_peak: Vec<u32> = push_indices.par_iter().map(|&p| p / scan_max_u32).collect();
    let scan_of_peak: Vec<u16> = push_indices.par_iter().map(|&p| (p % scan_max_u32) as u16).collect();

    // ── Step 2: invert CSR to get tof_of_peak ───────────────────────────────
    // tof_indptr[i]..tof_indptr[i+1] contains indices of peaks with tof_index=i.
    // This is the equivalent of numpy's np.repeat(arange(tof_max), np.diff(tof_indptr)).
    // We iterate over tof rows sequentially — it's O(tof_max) ≈ 400k iterations, fast.
    // The parallelism payoff comes in the sort (Step 3) and per-frame gather (Step 5).
    let tof_max = tof_indptr.len().saturating_sub(1);
    let mut tof_of_peak: Vec<u32> = vec![0u32; n_peaks];
    for tof_idx in 0..tof_max {
        let start = tof_indptr[tof_idx] as usize;
        let stop = tof_indptr[tof_idx + 1] as usize;
        for j in start..stop {
            tof_of_peak[j] = tof_idx as u32;
        }
    }

    // ── Step 3: sort peaks by (frame, tof) ──────────────────────────────────
    let mut order: Vec<usize> = (0..n_peaks).collect();
    order.par_sort_unstable_by_key(|&i| (frame_of_peak[i], tof_of_peak[i]));

    // Gather sorted arrays (parallel — each iter independent)
    let sorted_frame: Vec<u32> = order.par_iter().map(|&i| frame_of_peak[i]).collect();
    let sorted_tof: Vec<u32> = order.par_iter().map(|&i| tof_of_peak[i]).collect();
    let sorted_int: Vec<f32> = order.par_iter().map(|&i| intensity_values[i] as f32).collect();
    let sorted_scan: Vec<u16> = order.par_iter().map(|&i| scan_of_peak[i]).collect();

    // ── Step 4: frame boundaries via binary search ──────────────────────────
    // frame_boundaries[f] = first index in sorted arrays belonging to frame f
    // frame_boundaries[n_frames] = n_peaks
    let frame_boundaries: Vec<usize> = (0..=n_frames)
        .into_par_iter()
        .map(|f| {
            let target = f as u32;
            sorted_frame.partition_point(|&x| x < target)
        })
        .collect();

    // ── Step 5: per-frame peak arrays ───────────────────────────────────────
    // Each frame produces its own mz/intensity/scan_idx arrays.
    // Intensities at the same tof index are SUMMED across all scans (mobility
    // collapse).  This mirrors the old Python `np.unique + np.add.at` approach
    // and keeps output n_peaks at ~100 M rather than ~1.9 B, which is
    // critical for memory and extraction performance.
    //
    // The representative scan index stored is the scan of the FIRST (lowest-scan)
    // entry for each tof in the frame — scan information is not used downstream
    // until native 3D 1/K0 scoring lands.
    let per_frame: Vec<(Vec<f32>, Vec<f32>, Vec<u16>)> = (0..n_frames)
        .into_par_iter()
        .map(|f| {
            let start = frame_boundaries[f];
            let stop = frame_boundaries[f + 1];
            if stop == start {
                return (Vec::new(), Vec::new(), Vec::new());
            }

            // sorted_tof within [start, stop] is already sorted (from Step 3),
            // so we do a single linear scan to group by tof and sum intensities.
            let mut mzs: Vec<f32> = Vec::new();
            let mut ints: Vec<f32> = Vec::new();
            let mut scans: Vec<u16> = Vec::new();

            let mut i = start;
            while i < stop {
                let tof = sorted_tof[i];
                let mut sum_int = 0.0f32;
                let first_scan = sorted_scan[i];
                // consume all consecutive entries with the same tof
                while i < stop && sorted_tof[i] == tof {
                    sum_int += sorted_int[i];
                    i += 1;
                }
                mzs.push(mz_values[tof as usize] as f32);
                ints.push(sum_int);
                scans.push(first_scan);
            }
            (mzs, ints, scans)
        })
        .collect();

    // ── Step 6: flatten per-frame arrays ────────────────────────────────────
    let peak_counts: Vec<usize> = per_frame.iter().map(|(m, _, _)| m.len()).collect();
    let mut peak_start_idx_vec = vec![0i64; n_frames];
    let mut peak_stop_idx_vec = vec![0i64; n_frames];
    let mut cumsum: i64 = 0;
    for f in 0..n_frames {
        peak_start_idx_vec[f] = cumsum;
        cumsum += peak_counts[f] as i64;
        peak_stop_idx_vec[f] = cumsum;
    }
    let total_peaks = cumsum as usize;

    let mut all_mz = Vec::with_capacity(total_peaks);
    let mut all_int = Vec::with_capacity(total_peaks);
    let mut all_scan = Vec::with_capacity(total_peaks);

    // Sequential flatten: each frame's three vecs are extended in order.
    // This is cache-friendly (sequential writes) and avoids unsafe scatter.
    // The bottleneck is the parallel per-frame gather above, not this flatten.
    for (mzs, ints, scans) in per_frame {
        all_mz.extend_from_slice(&mzs);
        all_int.extend_from_slice(&ints);
        all_scan.extend_from_slice(&scans);
    }

    // ── Step 7: isolation windows and cycle indices ──────────────────────────
    // cycle_flat has shape (1, subcycle_len, scan_max, 2) in row-major order.
    // Element [0, sc, s, k] is at index sc * scan_max * 2 + s * 2 + k
    // where sc = frame % subcycle_len (= frame % cycle_len since cycle_len == subcycle_len).
    //
    // isolation_lower/upper per frame: max over scan dimension of cycle[:, :, k],
    // but zeroing out MS1 sentinel (-1) first (identical logic to Python code).
    //
    // We pre-compute cycle_lower/upper per subcycle position first (length = cycle_len),
    // then broadcast to frames.
    //
    // cycle_flat has shape (1, cycle_len, cycle_scan_max, 2).  cycle_scan_max may differ
    // from scan_max (the timsTOF push scan count) — derive it from the flat array length
    // so we never index out of bounds regardless of how the caller sized cycle.
    let cycle_scan_max = if cycle_len > 0 {
        cycle_flat.len() / (cycle_len * 2)
    } else {
        0
    };
    let stride_sc = cycle_scan_max * 2; // elements per subcycle position
    let cycle_lower_per_sc: Vec<f32> = (0..cycle_len)
        .map(|sc| {
            let base = sc * stride_sc;
            let mut max_val: f32 = 0.0;
            for s in 0..cycle_scan_max {
                let v = cycle_flat[base + s * 2]; // lower_mz channel
                let v_clamped = v.max(0.0); // zero out -1 sentinel
                if v_clamped > max_val {
                    max_val = v_clamped;
                }
            }
            max_val
        })
        .collect();
    let cycle_upper_per_sc: Vec<f32> = (0..cycle_len)
        .map(|sc| {
            let base = sc * stride_sc;
            let mut max_val: f32 = 0.0;
            for s in 0..cycle_scan_max {
                let v = cycle_flat[base + s * 2 + 1]; // upper_mz channel
                let v_clamped = v.max(0.0);
                if v_clamped > max_val {
                    max_val = v_clamped;
                }
            }
            max_val
        })
        .collect();

    // Per-frame isolation windows and cycle indices
    let isolation_lower_vec: Vec<f32> = (0..n_frames)
        .map(|f| cycle_lower_per_sc[f % cycle_len])
        .collect();
    let isolation_upper_vec: Vec<f32> = (0..n_frames)
        .map(|f| cycle_upper_per_sc[f % cycle_len])
        .collect();
    let delta_scan_idx_vec: Vec<i64> = (0..n_frames).map(|f| (f % cycle_len) as i64).collect();
    let cycle_idx_vec: Vec<i64> = (0..n_frames).map(|f| (f / cycle_len) as i64).collect();

    // ── Assemble result ──────────────────────────────────────────────────────
    TimsConvertResult {
        spectrum_delta_scan_idx: Array1::from_vec(delta_scan_idx_vec),
        isolation_lower_mz: Array1::from_vec(isolation_lower_vec),
        isolation_upper_mz: Array1::from_vec(isolation_upper_vec),
        spectrum_peak_start_idx: Array1::from_vec(peak_start_idx_vec),
        spectrum_peak_stop_idx: Array1::from_vec(peak_stop_idx_vec),
        spectrum_cycle_idx: Array1::from_vec(cycle_idx_vec),
        spectrum_rt: Array1::from_iter(rt_values.iter().copied()),
        peak_mz: Array1::from_vec(all_mz),
        peak_intensity: Array1::from_vec(all_int),
        peak_scan_idx: Array1::from_vec(all_scan),
        mobility_values: Array1::from_iter(mobility_values_in.iter().copied()),
    }
}

#[cfg(test)]
mod tests;
