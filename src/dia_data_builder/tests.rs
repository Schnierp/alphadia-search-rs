use super::*;
use crate::dia_data::AlphaRawView;
use numpy::ndarray::{ArrayView1, ArrayView4};

fn create_mock_alpha_raw_view<'a>(
    spectrum_delta_scan_idx: &'a [i64],
    isolation_lower_mz: &'a [f32],
    isolation_upper_mz: &'a [f32],
    spectrum_peak_start_idx: &'a [i64],
    spectrum_peak_stop_idx: &'a [i64],
    spectrum_cycle_idx: &'a [i64],
    spectrum_rt: &'a [f32],
    peak_mz: &'a [f32],
    peak_intensity: &'a [f32],
    cycle: &'a [f32],
) -> AlphaRawView<'a> {
    static EMPTY_SCAN: &[u16] = &[];
    AlphaRawView {
        spectrum_delta_scan_idx: ArrayView1::from(spectrum_delta_scan_idx),
        isolation_lower_mz: ArrayView1::from(isolation_lower_mz),
        isolation_upper_mz: ArrayView1::from(isolation_upper_mz),
        spectrum_peak_start_idx: ArrayView1::from(spectrum_peak_start_idx),
        spectrum_peak_stop_idx: ArrayView1::from(spectrum_peak_stop_idx),
        spectrum_cycle_idx: ArrayView1::from(spectrum_cycle_idx),
        spectrum_rt: ArrayView1::from(spectrum_rt),
        peak_mz: ArrayView1::from(peak_mz),
        peak_intensity: ArrayView1::from(peak_intensity),
        cycle: ArrayView4::from_shape([1, 1, 1, 1], cycle).unwrap(),
        spectrum_scan_idx: ArrayView1::from(EMPTY_SCAN),
    }
}

#[test]
fn test_optimized_builder_basic_functionality() {
    // Test data with 3 observations
    let spectrum_delta_scan_idx = [0i64, 0, 1, 1, 2, 2];
    let isolation_lower_mz = [100.0f32, 100.0, 200.0, 200.0, 300.0, 300.0];
    let isolation_upper_mz = [125.0f32, 125.0, 225.0, 225.0, 325.0, 325.0];
    let spectrum_peak_start_idx = [0i64, 2, 4, 6, 8, 10];
    let spectrum_peak_stop_idx = [2i64, 4, 6, 8, 10, 12];
    let spectrum_cycle_idx = [0i64, 1, 0, 1, 0, 1];
    let spectrum_rt = [1.0f32, 1.1, 2.0, 2.1, 3.0, 3.1];

    // Peak data - 2 peaks per spectrum
    let peak_mz = [
        110.0f32, 115.0, // spectrum 0
        111.0, 116.0, // spectrum 1
        210.0, 215.0, // spectrum 2
        211.0, 216.0, // spectrum 3
        310.0, 315.0, // spectrum 4
        311.0, 316.0, // spectrum 5
    ];
    let peak_intensity = [
        1000.0f32, 1100.0, // spectrum 0
        1200.0, 1300.0, // spectrum 1
        2000.0, 2100.0, // spectrum 2
        2200.0, 2300.0, // spectrum 3
        3000.0, 3100.0, // spectrum 4
        3200.0, 3300.0, // spectrum 5
    ];

    let cycle_data = [8.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Should have 3 observations (delta_scan_idx 0, 1, 2)
    assert_eq!(dia_data.num_observations(), 3);

    // Check that indices were built
    assert!(MZIndex::global().len() > 0);
    assert!(dia_data.rt_index.rt.len() > 0);
}

#[test]
fn test_observation_isolation_windows() {
    let spectrum_delta_scan_idx = [0i64, 0, 1, 1, 2, 2];
    let isolation_lower_mz = [100.0f32, 100.0, 200.0, 200.0, 300.0, 300.0];
    let isolation_upper_mz = [125.0f32, 125.0, 225.0, 225.0, 325.0, 325.0];
    let spectrum_peak_start_idx = [0i64, 2, 4, 6, 8, 10];
    let spectrum_peak_stop_idx = [2i64, 4, 6, 8, 10, 12];
    let spectrum_cycle_idx = [0i64, 1, 0, 1, 0, 1];
    let spectrum_rt = [1.0f32, 1.1, 2.0, 2.1, 3.0, 3.1];
    let peak_mz = [
        110.0f32, 115.0, 111.0, 116.0, 210.0, 215.0, 211.0, 216.0, 310.0, 315.0, 311.0, 316.0,
    ];
    let peak_intensity = [
        1000.0f32, 1100.0, 1200.0, 1300.0, 2000.0, 2100.0, 2200.0, 2300.0, 3000.0, 3100.0, 3200.0,
        3300.0,
    ];

    let cycle_data = [8.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Test isolation windows for each observation
    let obs0 = &dia_data.quadrupole_observations[0];
    assert_eq!(obs0.isolation_window[0], 100.0);
    assert_eq!(obs0.isolation_window[1], 125.0);

    let obs1 = &dia_data.quadrupole_observations[1];
    assert_eq!(obs1.isolation_window[0], 200.0);
    assert_eq!(obs1.isolation_window[1], 225.0);

    let obs2 = &dia_data.quadrupole_observations[2];
    assert_eq!(obs2.isolation_window[0], 300.0);
    assert_eq!(obs2.isolation_window[1], 325.0);
}

#[test]
fn test_valid_observations() {
    let spectrum_delta_scan_idx = [0i64, 0, 1, 1, 2, 2];
    let isolation_lower_mz = [100.0f32, 100.0, 200.0, 200.0, 300.0, 300.0];
    let isolation_upper_mz = [125.0f32, 125.0, 225.0, 225.0, 325.0, 325.0];
    let spectrum_peak_start_idx = [0i64, 2, 4, 6, 8, 10];
    let spectrum_peak_stop_idx = [2i64, 4, 6, 8, 10, 12];
    let spectrum_cycle_idx = [0i64, 1, 0, 1, 0, 1];
    let spectrum_rt = [1.0f32, 1.1, 2.0, 2.1, 3.0, 3.1];
    let peak_mz = [
        110.0f32, 115.0, 111.0, 116.0, 210.0, 215.0, 211.0, 216.0, 310.0, 315.0, 311.0, 316.0,
    ];
    let peak_intensity = [
        1000.0f32, 1100.0, 1200.0, 1300.0, 2000.0, 2100.0, 2200.0, 2300.0, 3000.0, 3100.0, 3200.0,
        3300.0,
    ];

    let cycle_data = [8.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Test precursor matching
    let valid_for_112 = dia_data.get_valid_observations(112.0);
    assert_eq!(valid_for_112, vec![0]); // Should match observation 0 (100-125)

    let valid_for_212 = dia_data.get_valid_observations(212.0);
    assert_eq!(valid_for_212, vec![1]); // Should match observation 1 (200-225)

    let valid_for_312 = dia_data.get_valid_observations(312.0);
    assert_eq!(valid_for_312, vec![2]); // Should match observation 2 (300-325)

    let valid_for_50 = dia_data.get_valid_observations(50.0);
    assert_eq!(valid_for_50, Vec::<usize>::new()); // Should match no observations
}

#[test]
fn test_parallel_building_deterministic() {
    let spectrum_delta_scan_idx = [0i64, 0, 1, 1];
    let isolation_lower_mz = [100.0f32, 100.0, 200.0, 200.0];
    let isolation_upper_mz = [125.0f32, 125.0, 225.0, 225.0];
    let spectrum_peak_start_idx = [0i64, 2, 4, 6];
    let spectrum_peak_stop_idx = [2i64, 4, 6, 8];
    let spectrum_cycle_idx = [0i64, 1, 0, 1];
    let spectrum_rt = [1.0f32, 1.1, 2.0, 2.1];
    let peak_mz = [110.0f32, 115.0, 111.0, 116.0, 210.0, 215.0, 211.0, 216.0];
    let peak_intensity = [
        1000.0f32, 1100.0, 1200.0, 1300.0, 2000.0, 2100.0, 2200.0, 2300.0,
    ];

    let cycle_data = [8.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    // Build multiple times to ensure deterministic results
    let dia_data1 = DIADataBuilder::from_alpha_raw(&alpha_raw_view);
    let dia_data2 = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Results should be identical
    assert_eq!(dia_data1.num_observations(), dia_data2.num_observations());

    for i in 0..dia_data1.num_observations() {
        let obs1 = &dia_data1.quadrupole_observations[i];
        let obs2 = &dia_data2.quadrupole_observations[i];

        assert_eq!(obs1.isolation_window, obs2.isolation_window);
    }
}

#[test]
fn test_cycle_ordering_preservation() {
    // Test data specifically designed to test cycle ordering within mz_idx
    // Uses non-sequential cycles to ensure ordering is preserved
    let spectrum_delta_scan_idx = [0i64, 0, 0];
    let isolation_lower_mz = [100.0f32, 100.0, 100.0];
    let isolation_upper_mz = [150.0f32, 150.0, 150.0];
    let spectrum_peak_start_idx = [0i64, 1, 2];
    let spectrum_peak_stop_idx = [1i64, 2, 3];
    let spectrum_cycle_idx = [2i64, 0, 1]; // Non-sequential: 2, 0, 1
    let spectrum_rt = [1.0f32, 1.1, 1.2];

    // All peaks have same m/z to test ordering within same mz_idx
    let peak_mz = [120.0f32, 120.0, 120.0];
    let peak_intensity = [1000.0f32, 2000.0, 3000.0];

    let cycle_data = [8.0f32];
    let alpha_raw_view = create_mock_alpha_raw_view(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &cycle_data,
    );

    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Find the mz_idx for our test m/z
    let mz_idx = MZIndex::global().find_closest_index(120.0);
    let obs = &dia_data.quadrupole_observations[0];
    let (cycles, intensities) = obs.get_slice_data(mz_idx);

    // Cycles should be in temporal order: [0, 1, 2] not [2, 0, 1]
    // This verifies the sort_by_key fix is working
    assert_eq!(cycles.len(), 3);
    assert_eq!(cycles[0], 0); // First cycle chronologically
    assert_eq!(cycles[1], 1); // Second cycle chronologically
    assert_eq!(cycles[2], 2); // Third cycle chronologically

    // Intensities should follow the cycle ordering
    assert_eq!(intensities[0], 2000.0); // Intensity from cycle 0
    assert_eq!(intensities[1], 3000.0); // Intensity from cycle 1
    assert_eq!(intensities[2], 1000.0); // Intensity from cycle 2
}

// ---------------------------------------------------------------------
// Diagonal PASEF regression tests (PHASE6E_ISOLATION_WINDOW_COLLAPSE.md /
// PHASE6F_ISOLATION_WINDOW_FIX.md).
//
// A real diaPASEF acquisition can have a SINGLE subcycle (delta_scan_idx)
// carry TWO DISTINCT isolation windows, active over disjoint ion-mobility
// scan ranges within that same subcycle. The old builder took the window
// from the first matching spectrum and assumed it held for the whole
// subcycle -- silently destroying whichever window wasn't first. These
// tests build a mock AlphaRawView with a REAL, correctly-shaped `cycle`
// array carrying two disjoint windows in one subcycle, and confirm the
// fixed builder resolves both correctly.
// ---------------------------------------------------------------------

/// Build a mock AlphaRawView with a real per-scan `cycle` array (not the
/// degenerate [1,1,1,1] placeholder `create_mock_alpha_raw_view` uses) and
/// real per-peak scan indices, for exercising diagonal-window resolution.
#[allow(clippy::too_many_arguments)]
fn create_mock_alpha_raw_view_with_scans<'a>(
    spectrum_delta_scan_idx: &'a [i64],
    isolation_lower_mz: &'a [f32],
    isolation_upper_mz: &'a [f32],
    spectrum_peak_start_idx: &'a [i64],
    spectrum_peak_stop_idx: &'a [i64],
    spectrum_cycle_idx: &'a [i64],
    spectrum_rt: &'a [f32],
    peak_mz: &'a [f32],
    peak_intensity: &'a [f32],
    spectrum_scan_idx: &'a [u16],
    cycle: &'a [f32],
    cycle_shape: [usize; 4],
) -> AlphaRawView<'a> {
    AlphaRawView {
        spectrum_delta_scan_idx: ArrayView1::from(spectrum_delta_scan_idx),
        isolation_lower_mz: ArrayView1::from(isolation_lower_mz),
        isolation_upper_mz: ArrayView1::from(isolation_upper_mz),
        spectrum_peak_start_idx: ArrayView1::from(spectrum_peak_start_idx),
        spectrum_peak_stop_idx: ArrayView1::from(spectrum_peak_stop_idx),
        spectrum_cycle_idx: ArrayView1::from(spectrum_cycle_idx),
        spectrum_rt: ArrayView1::from(spectrum_rt),
        peak_mz: ArrayView1::from(peak_mz),
        peak_intensity: ArrayView1::from(peak_intensity),
        cycle: ArrayView4::from_shape(cycle_shape, cycle).unwrap(),
        spectrum_scan_idx: ArrayView1::from(spectrum_scan_idx),
    }
}

#[test]
fn test_diagonal_subcycle_splits_into_two_observations() {
    // One subcycle (delta_scan_idx=1) with TWO distinct isolation windows:
    // scans 0..5 isolate [100.0, 125.0] (low-mz), scans 5..10 isolate
    // [500.0, 525.0] (high-mz) -- mirrors the real file's structure where
    // the numerically-larger window would previously win a max() collapse
    // and silently discard the lower one.
    let scan_max = 10;
    let subcycle_len = 2; // 0 = MS1, 1 = MS2 (diagonal)

    let mut cycle_data = vec![0.0f32; subcycle_len * scan_max * 2];
    // Subcycle 0 (MS1): all [0,0] -- already the default from vec![0.0; ..].
    // Subcycle 1 (MS2): scans 0..5 -> [100,125], scans 5..10 -> [500,525].
    for scan in 0..scan_max {
        let base = (1 * scan_max + scan) * 2;
        if scan < 5 {
            cycle_data[base] = 100.0;
            cycle_data[base + 1] = 125.0;
        } else {
            cycle_data[base] = 500.0;
            cycle_data[base + 1] = 525.0;
        }
    }

    // Two peaks in the MS2 subcycle: one at scan 2 (low-mz window), one at
    // scan 7 (high-mz window). Both peaks share delta_scan_idx=1 and the
    // SAME (legacy, now-fallback-only) per-spectrum isolation_lower/upper_mz
    // taken from whichever "spectrum" the test wires up as first -- the
    // fix must resolve their TRUE windows from `cycle`, not from this
    // legacy per-spectrum value, so deliberately set the legacy value to
    // the WRONG (high-mz) window to prove the fix doesn't fall back to it.
    let spectrum_delta_scan_idx = [1i64];
    let isolation_lower_mz = [500.0f32]; // deliberately wrong for the low-mz peak
    let isolation_upper_mz = [525.0f32];
    let spectrum_peak_start_idx = [0i64];
    let spectrum_peak_stop_idx = [2i64];
    let spectrum_cycle_idx = [0i64];
    let spectrum_rt = [1.0f32];
    let peak_mz = [110.0f32, 510.0f32];
    let peak_intensity = [1000.0f32, 2000.0f32];
    let spectrum_scan_idx = [2u16, 7u16];

    let alpha_raw_view = create_mock_alpha_raw_view_with_scans(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &spectrum_scan_idx,
        &cycle_data,
        [1, subcycle_len, scan_max, 2],
    );

    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Must produce: 1 MS1 observation ([0,0]) + 2 MS2 observations (one per
    // distinct window) = 3 total -- NOT 2 (the old delta_scan_idx-only count).
    assert_eq!(
        dia_data.quadrupole_observations.len(),
        3,
        "expected 1 MS1 + 2 diagonal MS2 observations, got {}",
        dia_data.quadrupole_observations.len()
    );

    let low_mz_obs = dia_data
        .quadrupole_observations
        .iter()
        .find(|obs| (obs.isolation_window[0] - 100.0).abs() < 1e-3)
        .expect("a [100,125] observation must exist -- the low-mz diagonal window must not be lost");
    let high_mz_obs = dia_data
        .quadrupole_observations
        .iter()
        .find(|obs| (obs.isolation_window[0] - 500.0).abs() < 1e-3)
        .expect("a [500,525] observation must exist");

    assert_eq!(low_mz_obs.isolation_window, [100.0, 125.0]);
    assert_eq!(high_mz_obs.isolation_window, [500.0, 525.0]);

    // The low-mz peak (scan 2, mz 110.0) must land in the low-mz
    // observation, NOT the high-mz one -- confirms peaks are routed by
    // their OWN scan index to the correct segment, not merged together.
    let mz_idx_low = MZIndex::global().find_closest_index(110.0);
    let (cycles_low, intensities_low) = low_mz_obs.get_slice_data(mz_idx_low);
    assert_eq!(cycles_low.len(), 1, "the low-mz peak must be in the low-mz observation");
    assert_eq!(intensities_low[0], 1000.0);

    let (cycles_low_in_high, _) = high_mz_obs.get_slice_data(mz_idx_low);
    assert_eq!(
        cycles_low_in_high.len(),
        0,
        "the low-mz peak must NOT also appear in the high-mz observation"
    );

    // The high-mz peak (scan 7, mz 510.0) must land in the high-mz
    // observation only.
    let mz_idx_high = MZIndex::global().find_closest_index(510.0);
    let (cycles_high, intensities_high) = high_mz_obs.get_slice_data(mz_idx_high);
    assert_eq!(cycles_high.len(), 1, "the high-mz peak must be in the high-mz observation");
    assert_eq!(intensities_high[0], 2000.0);

    let (cycles_high_in_low, _) = low_mz_obs.get_slice_data(mz_idx_high);
    assert_eq!(
        cycles_high_in_low.len(),
        0,
        "the high-mz peak must NOT also appear in the low-mz observation"
    );
}

#[test]
fn test_non_diagonal_subcycle_unchanged_single_observation() {
    // Regression guard: a NORMAL (non-diagonal) subcycle -- exactly one
    // isolation window across all scans -- must still produce exactly ONE
    // observation, byte-for-byte equivalent to pre-fix behavior. This is
    // the existing/common case and must not regress.
    let scan_max = 10;
    let subcycle_len = 2;

    let mut cycle_data = vec![0.0f32; subcycle_len * scan_max * 2];
    for scan in 0..scan_max {
        let base = (1 * scan_max + scan) * 2;
        cycle_data[base] = 200.0;
        cycle_data[base + 1] = 225.0;
    }

    let spectrum_delta_scan_idx = [1i64];
    let isolation_lower_mz = [200.0f32];
    let isolation_upper_mz = [225.0f32];
    let spectrum_peak_start_idx = [0i64];
    let spectrum_peak_stop_idx = [1i64];
    let spectrum_cycle_idx = [0i64];
    let spectrum_rt = [1.0f32];
    let peak_mz = [210.0f32];
    let peak_intensity = [1500.0f32];
    let spectrum_scan_idx = [3u16];

    let alpha_raw_view = create_mock_alpha_raw_view_with_scans(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &spectrum_scan_idx,
        &cycle_data,
        [1, subcycle_len, scan_max, 2],
    );

    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // 1 MS1 + 1 MS2 (single window) = 2 total, matching pre-fix behavior
    // exactly for a non-diagonal acquisition.
    assert_eq!(dia_data.quadrupole_observations.len(), 2);

    let ms2_obs = dia_data
        .quadrupole_observations
        .iter()
        .find(|obs| (obs.isolation_window[0] - 200.0).abs() < 1e-3)
        .expect("the single MS2 window must be resolved correctly");
    assert_eq!(ms2_obs.isolation_window, [200.0, 225.0]);

    let mz_idx = MZIndex::global().find_closest_index(210.0);
    let (cycles, intensities) = ms2_obs.get_slice_data(mz_idx);
    assert_eq!(cycles.len(), 1);
    assert_eq!(intensities[0], 1500.0);
}

#[test]
fn test_diagonal_gap_scans_are_dropped_not_merged_into_either_window() {
    // A scan with NO active window at all (a genuine acquisition gap --
    // confirmed present on the real file: ~222/919 scans per diagonal
    // subcycle) must contribute to NEITHER segment -- not merged into
    // whichever window is "closest," not invented as a third window.
    let scan_max = 10;
    let subcycle_len = 2;

    let mut cycle_data = vec![0.0f32; subcycle_len * scan_max * 2];
    for scan in 0..scan_max {
        let base = (1 * scan_max + scan) * 2;
        if scan < 3 {
            cycle_data[base] = 100.0;
            cycle_data[base + 1] = 125.0;
        } else if scan < 6 {
            // scans 3..6 are a genuine gap -- left at [0,0] (the vec! default).
        } else {
            cycle_data[base] = 500.0;
            cycle_data[base + 1] = 525.0;
        }
    }

    let spectrum_delta_scan_idx = [1i64];
    let isolation_lower_mz = [100.0f32];
    let isolation_upper_mz = [125.0f32];
    let spectrum_peak_start_idx = [0i64];
    let spectrum_peak_stop_idx = [1i64];
    let spectrum_cycle_idx = [0i64];
    let spectrum_rt = [1.0f32];
    let peak_mz = [300.0f32]; // a peak that happens to land in the gap scan
    let peak_intensity = [9999.0f32];
    let spectrum_scan_idx = [4u16]; // scan 4 is in the gap (3..6)

    let alpha_raw_view = create_mock_alpha_raw_view_with_scans(
        &spectrum_delta_scan_idx,
        &isolation_lower_mz,
        &isolation_upper_mz,
        &spectrum_peak_start_idx,
        &spectrum_peak_stop_idx,
        &spectrum_cycle_idx,
        &spectrum_rt,
        &peak_mz,
        &peak_intensity,
        &spectrum_scan_idx,
        &cycle_data,
        [1, subcycle_len, scan_max, 2],
    );

    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Still exactly 1 MS1 + 2 MS2 segments (gap scans don't create a 3rd
    // segment) = 3 total.
    assert_eq!(dia_data.quadrupole_observations.len(), 3);

    // The gap-scan peak must appear in NEITHER MS2 observation.
    let mz_idx = MZIndex::global().find_closest_index(300.0);
    for obs in dia_data.quadrupole_observations.iter() {
        if obs.isolation_window == [0.0, 0.0] {
            continue; // MS1, not relevant here
        }
        let (cycles, _) = obs.get_slice_data(mz_idx);
        assert_eq!(
            cycles.len(),
            0,
            "a peak in a genuine acquisition gap scan must not be assigned to any window, \
             got it in observation with window {:?}",
            obs.isolation_window
        );
    }
}
