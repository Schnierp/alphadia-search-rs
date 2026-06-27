use super::*;

/// Build a minimal two-frame timsTOF dataset and verify frame decomposition.
///
/// Layout:
///   scan_max = 4, cycle_len = 2
///   Frame 0 (MS1-like, isolation 0/0 after clamping): 2 peaks at tof 0 and tof 1
///   Frame 1 (MS2, isolation 400–450): 3 peaks at tof 0, tof 2, tof 3
///
/// CSR (tof-sorted):
///   tof 0: push=1 (frame=0, scan=1) and push=5 (frame=1, scan=1)
///   tof 1: push=3 (frame=0, scan=3)
///   tof 2: push=6 (frame=1, scan=2)
///   tof 3: push=7 (frame=1, scan=3)
///
/// push_indices (tof-sorted): [1, 5, 3, 6, 7]   ← sorted by tof, NOT by push
///                              tof0,tof0, tof1,tof2,tof3
/// tof_indptr:                [0, 2, 3, 4, 5]   (4 tof rows)
/// intensity_values:          [100, 300, 200, 400, 500]   (parallel to push_indices)
/// mz_values (4 tofs):        [150.0, 200.0, 500.0, 1000.0]
/// rt_values (2 frames, secs):[10.0, 11.0]
/// mobility_values (4 scans): [0.6, 0.7, 0.8, 0.9]
///
/// cycle flat (1 * cycle_len=2 * scan_max=4 * 2 = 16 elements):
///   position 0 (frame 0): all -1  → MS1 sentinel → isolation 0/0
///   position 1 (frame 1): scan 1 has [400, 450], others 0 → isolation 400/450
fn make_two_frame_input() -> (
    Vec<u32>,  // push_indices
    Vec<i64>,  // tof_indptr
    Vec<u16>,  // intensity_values
    Vec<f64>,  // mz_values
    Vec<f32>,  // rt_values
    Vec<f32>,  // mobility_values
    Vec<f32>,  // cycle_flat  (1 * 2 * 4 * 2 = 16 elements)
    usize,     // n_frames
    usize,     // scan_max
    usize,     // cycle_len
) {
    // CSR-sorted by tof: tof=0 has peaks at push=1(frame0,scan1) and push=5(frame1,scan1);
    //                    tof=1 has push=3(frame0,scan3); tof=2: push=6(frame1,scan2);
    //                    tof=3: push=7(frame1,scan3)
    let push_indices = vec![1u32, 5, 3, 6, 7]; // tof-sorted
    let tof_indptr = vec![0i64, 2, 3, 4, 5]; // 4 tof rows → 5 pointers
    let intensity_values = vec![100u16, 300, 200, 400, 500]; // parallel to push_indices
    let mz_values = vec![150.0f64, 200.0, 500.0, 1000.0];
    let rt_values = vec![10.0f32, 11.0];
    let mobility_values = vec![0.6f32, 0.7, 0.8, 0.9];

    // cycle shape: (1, cycle_len=2, scan_max=4, 2)  →  16 elements
    let mut cycle_flat = vec![0.0f32; 16];
    // sc=0: positions 0..7 → -1 (MS1 sentinel)
    for i in 0..8 {
        cycle_flat[i] = -1.0;
    }
    // sc=1: scan 1 → lower=400, upper=450 (offset = 8 + 1*2 = 10)
    cycle_flat[10] = 400.0;
    cycle_flat[11] = 450.0;

    (push_indices, tof_indptr, intensity_values, mz_values, rt_values, mobility_values,
     cycle_flat, 2, 4, 2)
}

#[test]
fn test_convert_basic_frame_decomposition() {
    let (push_indices, tof_indptr, intensity_values, mz_values, rt_values,
         mobility_values, cycle_flat, n_frames, scan_max, cycle_len) =
        make_two_frame_input();

    let result = convert(
        &push_indices,
        &tof_indptr,
        &intensity_values,
        &mz_values,
        &rt_values,
        &mobility_values,
        &cycle_flat,
        n_frames,
        scan_max,
        cycle_len,
    );

    // n_frames spectra
    assert_eq!(result.spectrum_rt.len(), 2);
    assert_eq!(result.spectrum_rt[0], 10.0);
    assert_eq!(result.spectrum_rt[1], 11.0);

    // Frame 0: 2 peaks (tof 0 and tof 1)
    let f0_start = result.spectrum_peak_start_idx[0] as usize;
    let f0_stop = result.spectrum_peak_stop_idx[0] as usize;
    assert_eq!(f0_stop - f0_start, 2, "frame 0 should have 2 peaks");

    // Frame 1: 3 peaks (tof 0, 2, 3)
    let f1_start = result.spectrum_peak_start_idx[1] as usize;
    let f1_stop = result.spectrum_peak_stop_idx[1] as usize;
    assert_eq!(f1_stop - f1_start, 3, "frame 1 should have 3 peaks");

    // Total peaks = 5
    assert_eq!(result.peak_mz.len(), 5);
    assert_eq!(result.peak_intensity.len(), 5);
    assert_eq!(result.peak_scan_idx.len(), 5);
}

#[test]
fn test_convert_mz_lookup() {
    let (push_indices, tof_indptr, intensity_values, mz_values, rt_values,
         mobility_values, cycle_flat, n_frames, scan_max, cycle_len) =
        make_two_frame_input();

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    // Frame 0 peaks (sorted by tof within frame): tof=0 → 150.0, tof=1 → 200.0
    let f0_start = result.spectrum_peak_start_idx[0] as usize;
    assert!((result.peak_mz[f0_start] - 150.0f32).abs() < 1e-3, "frame0 peak0 mz");
    assert!((result.peak_mz[f0_start + 1] - 200.0f32).abs() < 1e-3, "frame0 peak1 mz");

    // Frame 1 peaks: tof=0 → 150.0, tof=2 → 500.0, tof=3 → 1000.0
    let f1_start = result.spectrum_peak_start_idx[1] as usize;
    assert!((result.peak_mz[f1_start] - 150.0f32).abs() < 1e-3, "frame1 peak0 mz");
    assert!((result.peak_mz[f1_start + 1] - 500.0f32).abs() < 1e-3, "frame1 peak1 mz");
    assert!((result.peak_mz[f1_start + 2] - 1000.0f32).abs() < 1e-3, "frame1 peak2 mz");
}

#[test]
fn test_convert_scan_indices() {
    let (push_indices, tof_indptr, intensity_values, mz_values, rt_values,
         mobility_values, cycle_flat, n_frames, scan_max, cycle_len) =
        make_two_frame_input();

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    // Frame 0: peak 0 (push=1 → scan=1), peak 1 (push=3 → scan=3)
    let f0 = result.spectrum_peak_start_idx[0] as usize;
    assert_eq!(result.peak_scan_idx[f0], 1, "frame0 peak0 scan");
    assert_eq!(result.peak_scan_idx[f0 + 1], 3, "frame0 peak1 scan");

    // Frame 1: sorted by tof → push 5 (scan=1), push 6 (scan=2), push 7 (scan=3)
    let f1 = result.spectrum_peak_start_idx[1] as usize;
    assert_eq!(result.peak_scan_idx[f1], 1, "frame1 peak0 scan");
    assert_eq!(result.peak_scan_idx[f1 + 1], 2, "frame1 peak1 scan");
    assert_eq!(result.peak_scan_idx[f1 + 2], 3, "frame1 peak2 scan");
}

#[test]
fn test_convert_isolation_windows() {
    let (push_indices, tof_indptr, intensity_values, mz_values, rt_values,
         mobility_values, cycle_flat, n_frames, scan_max, cycle_len) =
        make_two_frame_input();

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    // Frame 0 (sc=0, MS1 sentinel → 0/0 after clamping)
    assert_eq!(result.isolation_lower_mz[0], 0.0);
    assert_eq!(result.isolation_upper_mz[0], 0.0);

    // Frame 1 (sc=1, MS2 → 400/450)
    assert_eq!(result.isolation_lower_mz[1], 400.0);
    assert_eq!(result.isolation_upper_mz[1], 450.0);
}

#[test]
fn test_convert_cycle_indices() {
    let (push_indices, tof_indptr, intensity_values, mz_values, rt_values,
         mobility_values, cycle_flat, n_frames, scan_max, cycle_len) =
        make_two_frame_input();

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    // delta_scan_idx = f % cycle_len: frame 0 → 0, frame 1 → 1
    assert_eq!(result.spectrum_delta_scan_idx[0], 0);
    assert_eq!(result.spectrum_delta_scan_idx[1], 1);

    // cycle_idx = f / cycle_len: both frames are in cycle 0
    assert_eq!(result.spectrum_cycle_idx[0], 0);
    assert_eq!(result.spectrum_cycle_idx[1], 0);
}

#[test]
fn test_convert_mobility_values_passed_through() {
    let (push_indices, tof_indptr, intensity_values, mz_values, rt_values,
         mobility_values, cycle_flat, n_frames, scan_max, cycle_len) =
        make_two_frame_input();

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    assert_eq!(result.mobility_values.len(), scan_max);
    assert!((result.mobility_values[0] - 0.6f32).abs() < 1e-5);
    assert!((result.mobility_values[3] - 0.9f32).abs() < 1e-5);
}

#[test]
fn test_convert_empty_frame() {
    // Frame 2 has no peaks — verify it produces empty start==stop
    let scan_max: usize = 4;
    let n_frames: usize = 3;
    let cycle_len: usize = 3;

    // Only frame 0 has a peak (push=1 → frame=0, scan=1, tof=0)
    let push_indices = vec![1u32];
    let tof_indptr = vec![0i64, 1, 1]; // tof 0: 1 peak; tof 1: 0 peaks
    let intensity_values = vec![500u16];
    let mz_values = vec![300.0f64, 400.0];
    let rt_values = vec![1.0f32, 2.0, 3.0];
    let mobility_values = vec![0.5f32, 0.6, 0.7, 0.8];

    // cycle: (1, cycle_len=3, scan_max=4, 2) — all zeros (no isolation) for simplicity
    let cycle_flat = vec![0.0f32; 1 * cycle_len * scan_max * 2];

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    // Frames 1 and 2 should be empty
    assert_eq!(
        result.spectrum_peak_start_idx[1], result.spectrum_peak_stop_idx[1],
        "frame 1 should be empty"
    );
    assert_eq!(
        result.spectrum_peak_start_idx[2], result.spectrum_peak_stop_idx[2],
        "frame 2 should be empty"
    );

    // Frame 0 should have exactly 1 peak
    assert_eq!(
        result.spectrum_peak_stop_idx[0] - result.spectrum_peak_start_idx[0],
        1
    );
}

#[test]
fn test_convert_intensity_values() {
    let (push_indices, tof_indptr, intensity_values, mz_values, rt_values,
         mobility_values, cycle_flat, n_frames, scan_max, cycle_len) =
        make_two_frame_input();

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    // Verify all intensities are positive and within the input range [100, 500]
    let f0 = result.spectrum_peak_start_idx[0] as usize;
    let f0_stop = result.spectrum_peak_stop_idx[0] as usize;
    for i in f0..f0_stop {
        assert!(result.peak_intensity[i] > 0.0, "intensity should be positive");
        assert!(result.peak_intensity[i] <= 500.0, "intensity out of range");
    }
}

#[test]
fn test_convert_multi_cycle() {
    // 4 frames, cycle_len=2 → 2 complete cycles
    // Frame 0,1 in cycle 0; frame 2,3 in cycle 1
    let scan_max: usize = 2;
    let n_frames: usize = 4;
    let cycle_len: usize = 2;

    // One peak per frame: push = frame * scan_max + 0
    let push_indices = vec![0u32, 2, 4, 6];
    let tof_indptr = vec![0i64, 4]; // one tof row containing all 4 peaks
    let intensity_values = vec![10u16, 20, 30, 40];
    let mz_values = vec![300.0f64];
    let rt_values = vec![1.0f32, 2.0, 3.0, 4.0];
    let mobility_values = vec![0.6f32, 0.7];

    // cycle: (1, 2, 2, 2) = 8 elements, all zeros
    let cycle_flat = vec![0.0f32; 8];

    let result = convert(
        &push_indices, &tof_indptr, &intensity_values, &mz_values, &rt_values,
        &mobility_values, &cycle_flat, n_frames, scan_max, cycle_len,
    );

    // cycle_idx = f / 2: frames 0,1 → cycle 0; frames 2,3 → cycle 1
    assert_eq!(result.spectrum_cycle_idx[0], 0);
    assert_eq!(result.spectrum_cycle_idx[1], 0);
    assert_eq!(result.spectrum_cycle_idx[2], 1);
    assert_eq!(result.spectrum_cycle_idx[3], 1);

    // delta_scan_idx = f % 2: 0,1,0,1
    assert_eq!(result.spectrum_delta_scan_idx[0], 0);
    assert_eq!(result.spectrum_delta_scan_idx[1], 1);
    assert_eq!(result.spectrum_delta_scan_idx[2], 0);
    assert_eq!(result.spectrum_delta_scan_idx[3], 1);
}
