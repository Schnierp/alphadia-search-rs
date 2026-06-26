use super::*;
use crate::dia_data::AlphaRawView;
use numpy::ndarray::{ArrayView1, ArrayView4};
use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::Python;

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
    // Empty scan_idx — non-mobility path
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

fn create_mock_alpha_raw_view_with_mobility<'a>(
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
    spectrum_scan_idx: &'a [u16],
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
        cycle: ArrayView4::from_shape([1, 1, 1, 1], cycle).unwrap(),
        spectrum_scan_idx: ArrayView1::from(spectrum_scan_idx),
    }
}

#[test]
fn test_dia_data_creation() {
    let dia_data = DIAData::new();
    assert_eq!(dia_data.num_observations(), 0);
    assert!(MZIndex::global().len() > 0); // Should have some default mz index
}

#[test]
fn test_default_implementation() {
    let dia_data = DIAData::default();
    assert_eq!(dia_data.num_observations(), 0);
    assert!(MZIndex::global().len() > 0);
    assert!(dia_data.rt_index.rt.len() == 0); // RT index should be empty for new instance
}

#[test]
fn test_from_alpha_raw_view() {
    // Test data with 2 observations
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

    let cycle_data = [1.0f32];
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

    // Test that we can build DIAData from AlphaRawView directly
    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    assert_eq!(dia_data.num_observations(), 2);
    assert!(MZIndex::global().len() > 0);
    assert!(dia_data.rt_index.rt.len() > 0);
}

#[test]
fn test_get_valid_observations() {
    // Test data with 3 observations with different isolation windows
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

    let cycle_data = [2.0f32];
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

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Test valid observations for different m/z values
    let valid_for_112 = dia_data.get_valid_observations(112.0);
    assert_eq!(valid_for_112, vec![0]); // Should match observation 0 (100-125)

    let valid_for_212 = dia_data.get_valid_observations(212.0);
    assert_eq!(valid_for_212, vec![1]); // Should match observation 1 (200-225)

    let valid_for_312 = dia_data.get_valid_observations(312.0);
    assert_eq!(valid_for_312, vec![2]); // Should match observation 2 (300-325)

    // Test edge cases
    let valid_for_100 = dia_data.get_valid_observations(100.0);
    assert_eq!(valid_for_100, vec![0]); // Lower boundary inclusive

    let valid_for_125 = dia_data.get_valid_observations(125.0);
    assert_eq!(valid_for_125, vec![0]); // Upper boundary inclusive

    // Test no matches
    let valid_for_50 = dia_data.get_valid_observations(50.0);
    assert_eq!(valid_for_50, Vec::<usize>::new()); // Should match no observations

    let valid_for_175 = dia_data.get_valid_observations(175.0);
    assert_eq!(valid_for_175, Vec::<usize>::new()); // Between windows
}

#[test]
fn test_observation_consistency() {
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

    let cycle_data = [3.0f32];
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

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    // Verify the number of observations matches expected
    assert_eq!(dia_data.num_observations(), 3);

    // Verify isolation windows are correctly set
    assert_eq!(
        dia_data.quadrupole_observations[0].isolation_window[0],
        100.0
    );
    assert_eq!(
        dia_data.quadrupole_observations[0].isolation_window[1],
        125.0
    );

    assert_eq!(
        dia_data.quadrupole_observations[1].isolation_window[0],
        200.0
    );
    assert_eq!(
        dia_data.quadrupole_observations[1].isolation_window[1],
        225.0
    );

    assert_eq!(
        dia_data.quadrupole_observations[2].isolation_window[0],
        300.0
    );
    assert_eq!(
        dia_data.quadrupole_observations[2].isolation_window[1],
        325.0
    );
}

#[test]
fn test_empty_data_handling() {
    let dia_data = DIAData::new();

    // Test empty data behavior
    assert_eq!(dia_data.num_observations(), 0);
    assert_eq!(dia_data.get_valid_observations(100.0), Vec::<usize>::new());
}

#[test]
fn test_has_mobility_false_without_mobility_values() {
    // has_mobility() is driven by the mobility_values array, not scan_idx in AlphaRawView
    let dia_data = DIAData::new();
    assert_eq!(dia_data.has_mobility(), false);
}

#[test]
fn test_has_mobility_true_when_mobility_values_populated() {
    let mut dia_data = DIAData::new();
    dia_data.mobility_values = numpy::ndarray::Array1::from_vec(vec![0.6, 0.7, 0.8, 0.9, 1.0]);
    assert_eq!(dia_data.has_mobility(), true);
}

#[test]
fn test_has_ms1() {
    let dia_data = DIAData::new();
    assert_eq!(dia_data.has_ms1(), false);
}

#[test]
fn test_mobility_values_empty_by_default() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let dia_data = DIAData::new();
        let mv = dia_data.mobility_values(py);
        assert_eq!(mv.len(), 0);
    });
}

#[test]
fn test_mobility_values_roundtrip() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let mut dia_data = DIAData::new();
        dia_data.mobility_values =
            numpy::ndarray::Array1::from_vec(vec![0.60f32, 0.70, 0.80, 0.90, 1.00]);
        let mv = dia_data.mobility_values(py);
        let mv_vec: Vec<f32> = mv.to_vec().unwrap();
        assert_eq!(mv_vec, vec![0.60f32, 0.70, 0.80, 0.90, 1.00]);
    });
}

#[test]
fn test_scan_indices_stored_for_mobility_data() {
    // Build a two-spectrum dataset with distinct scan indices per peak
    let spectrum_delta_scan_idx = [0i64, 0];
    let isolation_lower_mz = [100.0f32, 100.0];
    let isolation_upper_mz = [125.0f32, 125.0];
    let spectrum_peak_start_idx = [0i64, 2];
    let spectrum_peak_stop_idx = [2i64, 4];
    let spectrum_cycle_idx = [0i64, 1];
    let spectrum_rt = [1.0f32, 1.1];
    // Two peaks per spectrum, all at the same m/z so they land in the same mz_idx slice
    let peak_mz = [110.0f32, 110.0, 110.0, 110.0];
    let peak_intensity = [100.0f32, 200.0, 300.0, 400.0];
    // Per-peak scan indices: peaks 0,1 from spectrum 0 have scans 5,6;
    //                        peaks 2,3 from spectrum 1 have scans 7,8
    let spectrum_scan_idx = [5u16, 6, 7, 8];
    let cycle_data = [1.0f32];

    let alpha_raw_view = create_mock_alpha_raw_view_with_mobility(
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
        &spectrum_scan_idx,
    );

    assert!(alpha_raw_view.has_mobility());

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    let obs = &dia_data.quadrupole_observations[0];
    // scan_indices should be non-empty and the same length as cycle_indices
    assert_eq!(obs.scan_indices.len(), obs.cycle_indices.len());
    assert!(!obs.scan_indices.is_empty());
    // All stored scan values should be within our input range [5, 8]
    for &s in &obs.scan_indices {
        assert!(s >= 5 && s <= 8, "unexpected scan index {s}");
    }
}

#[test]
fn test_scan_indices_empty_for_non_mobility_data() {
    let spectrum_delta_scan_idx = [0i64, 0];
    let isolation_lower_mz = [100.0f32, 100.0];
    let isolation_upper_mz = [125.0f32, 125.0];
    let spectrum_peak_start_idx = [0i64, 2];
    let spectrum_peak_stop_idx = [2i64, 4];
    let spectrum_cycle_idx = [0i64, 1];
    let spectrum_rt = [1.0f32, 1.1];
    let peak_mz = [110.0f32, 115.0, 111.0, 116.0];
    let peak_intensity = [1000.0f32, 1100.0, 1200.0, 1300.0];
    let cycle_data = [1.0f32];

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

    assert!(!alpha_raw_view.has_mobility());

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    for obs in &dia_data.quadrupole_observations {
        assert!(
            obs.scan_indices.is_empty(),
            "scan_indices should be empty for non-mobility data"
        );
    }
}

#[test]
fn test_rt_values() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let dia_data = DIAData::new();
        let rt_values = dia_data.rt_values(py);
        // New DIAData should have empty RT values
        assert_eq!(rt_values.len(), 0);
    });
}

#[test]
fn test_rt_values_with_data() {
    // Create DIAData with some data to test RT values extraction
    let spectrum_delta_scan_idx = [0i64, 0];
    let isolation_lower_mz = [100.0f32, 100.0];
    let isolation_upper_mz = [125.0f32, 125.0];
    let spectrum_peak_start_idx = [0i64, 2];
    let spectrum_peak_stop_idx = [2i64, 4];
    let spectrum_cycle_idx = [0i64, 1];
    let spectrum_rt = [1.0f32, 1.1];
    let peak_mz = [110.0f32, 115.0, 111.0, 116.0];
    let peak_intensity = [1000.0f32, 1100.0, 1200.0, 1300.0];

    let cycle_data = [4.0f32];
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

    use crate::dia_data_builder::DIADataBuilder;
    let dia_data = DIADataBuilder::from_alpha_raw(&alpha_raw_view);

    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let rt_values = dia_data.rt_values(py);
        let rt_vec: Vec<f32> = rt_values.to_vec().unwrap();
        assert_eq!(rt_vec, vec![1.0f32, 1.1]);
    });
}

#[test]
fn test_cycle() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let dia_data = DIAData::new();
        let cycle_array = dia_data.cycle(py);
        // Should return a PyArray4 with shape (0, 0, 0, 0)
        assert_eq!(cycle_array.shape(), [0, 0, 0, 0]);
    });
}
