use numpy::{ndarray::Array1, IntoPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods};

// Single source of truth for feature names (f32 features)
pub const FEATURE_NAMES: &[&str] = &[
    "score",
    "mean_correlation",
    "median_correlation",
    "correlation_std",
    "intensity_correlation",
    "num_fragments",
    "num_scans",
    "num_over_95",
    "num_over_90",
    "num_over_80",
    "num_over_50",
    "num_over_0",
    "num_over_0_rank_0_5",
    "num_over_0_rank_6_11",
    "num_over_0_rank_12_17",
    "num_over_0_rank_18_23",
    "num_over_50_rank_0_5",
    "num_over_50_rank_6_11",
    "num_over_50_rank_12_17",
    "num_over_50_rank_18_23",
    "hyperscore_intensity_observation",
    "hyperscore_intensity_library",
    "hyperscore_inverse_mass_error",
    "rt_observed",
    "delta_rt",
    "longest_b_series",
    "longest_y_series",
    "naa",
    "weighted_mass_error",
    "log10_b_ion_intensity",
    "log10_y_ion_intensity",
    "fwhm_rt",
    "idf_hyperscore",
    "idf_xic_dot_product",
    "idf_intensity_dot_product",
    "median_profile_sum",
    "median_profile_sum_filtered",
    "num_profiles",
    "num_profiles_filtered",
    "num_over_0_top6_idf",
    "num_over_50_top6_idf",
    // Reference-spectrum features (ported from Python scorer 2026-06-28)
    // These are the highest-discriminating features in the Python path.
    "reference_intensity_correlation",  // Pearson r: observed fragment intensities vs library
    "mean_reference_frame_cosine",      // mean cosine(XIC profile, library scalar) across fragments
    "top3_reference_frame_cosine",      // mean cosine of the 3 highest-library-intensity fragments
    "library_intensity_dot_product",    // dot(observed_sum, library_intensity) normalised
    // Mobility (scan-band) features — added with Step 5 scan-aware extraction (2026-06-29)
    "mobility_observed",        // predicted 1/K0 of the search window centre (proxy for observed)
    "mobility_fwhm",            // 1/K0 width of the scan band (scan_stop - scan_start in 1/K0)
    "base_width_mobility",      // same as mobility_fwhm (window width, for Python feature parity)
    // Frame correlation features — per-fragment XIC vs median profile, by ion type
    "top3_frame_correlation",   // mean correlation of 3 highest-library-intensity fragments
    "top3_b_ion_correlation",   // mean correlation of top-3 b-ions
    "top3_y_ion_correlation",   // mean correlation of top-3 y-ions
    "n_b_ions",                 // count of b-ions with correlation > 0
    "n_y_ions",                 // count of y-ions with correlation > 0
    "delta_frame_peak",         // argmax offset from center of median XIC profile (cycles)
    "base_width_rt",            // FWHM of median XIC profile in RT units
    // MS1 isotope envelope features (Phase 2)
    "mono_ms1_intensity",           // summed MS1 intensity of monoisotopic peak
    "top_ms1_intensity",            // summed MS1 intensity of most-intense isotope (by library)
    "sum_ms1_intensity",            // total MS1 intensity across all isotopes
    "weighted_ms1_intensity",       // library-intensity-weighted sum of MS1 isotopes
    "mono_ms1_height",              // max per-cycle MS1 height of monoisotopic peak
    "top_ms1_height",               // max per-cycle MS1 height of top isotope
    "sum_ms1_height",               // sum of per-isotope max heights
    "weighted_ms1_height",          // library-intensity-weighted sum of heights
    "isotope_intensity_correlation", // Pearson r: observed vs library isotope pattern (by sum)
    "isotope_height_correlation",   // Pearson r: observed vs library isotope pattern (by height)
    "weighted_mass_deviation",      // library-weighted mean mass deviation (ppm) across isotopes
    // Scan (mobility) correlation features — Phase 3 (2026-06-29)
    "fragment_scan_correlation",     // mean Pearson r of fragment scan profiles vs median template
    "template_scan_correlation",     // same as fragment for timsTOF (all scans see all fragments)
    // Height, intensity fraction, mass error, and observation features (Python parity)
    "height_correlation",            // Pearson r: library intensities vs observed peak heights
    "height_fraction",               // max(heights) / sum(heights)
    "height_fraction_weighted",      // dot(heights, lib_int) / sum(heights)
    "intensity_fraction",            // max(sum_int) / total_intensity
    "intensity_fraction_weighted",   // dot(sum_int, lib_int) / total_intensity
    "mean_ms2_mass_error",           // mean ppm mass error across all fragments
    "top_3_ms2_mass_error",          // mean ppm mass error of top-3 intensity fragments
    "cycle_fwhm",                    // FWHM of median XIC profile in cycles
    "n_observations",                // count of fragments with sum(XIC) > 0
    "mean_observation_score",        // mean(correlation * library_intensity) across fragments
];

#[derive(Debug, Clone)]
pub struct CandidateFeature {
    pub precursor_idx: usize,
    pub rank: usize,
    pub score: f32,
    pub mean_correlation: f32,
    pub median_correlation: f32,
    pub correlation_std: f32,
    pub intensity_correlation: f32,
    pub num_fragments: f32,
    pub num_scans: f32,
    pub num_over_95: f32,
    pub num_over_90: f32,
    pub num_over_80: f32,
    pub num_over_50: f32,
    pub num_over_0: f32,
    pub num_over_0_rank_0_5: f32,
    pub num_over_0_rank_6_11: f32,
    pub num_over_0_rank_12_17: f32,
    pub num_over_0_rank_18_23: f32,
    pub num_over_50_rank_0_5: f32,
    pub num_over_50_rank_6_11: f32,
    pub num_over_50_rank_12_17: f32,
    pub num_over_50_rank_18_23: f32,
    pub hyperscore_intensity_observation: f32,
    pub hyperscore_intensity_library: f32,
    pub hyperscore_inverse_mass_error: f32,
    pub rt_observed: f32,
    pub delta_rt: f32,
    pub longest_b_series: f32,
    pub longest_y_series: f32,
    pub naa: f32,
    pub weighted_mass_error: f32,
    pub log10_b_ion_intensity: f32,
    pub log10_y_ion_intensity: f32,
    pub fwhm_rt: f32,
    pub idf_hyperscore: f32,
    pub idf_xic_dot_product: f32,
    pub idf_intensity_dot_product: f32,
    pub median_profile_sum: f32,
    pub median_profile_sum_filtered: f32,
    pub num_profiles: f32,
    pub num_profiles_filtered: f32,
    pub num_over_0_top6_idf: f32,
    pub num_over_50_top6_idf: f32,
    // Reference-spectrum features
    pub reference_intensity_correlation: f32,
    pub mean_reference_frame_cosine: f32,
    pub top3_reference_frame_cosine: f32,
    pub library_intensity_dot_product: f32,
    // Mobility (scan-band) features
    pub mobility_observed: f32,
    pub mobility_fwhm: f32,
    pub base_width_mobility: f32,
    // Frame correlation features
    pub top3_frame_correlation: f32,
    pub top3_b_ion_correlation: f32,
    pub top3_y_ion_correlation: f32,
    pub n_b_ions: f32,
    pub n_y_ions: f32,
    pub delta_frame_peak: f32,
    pub base_width_rt: f32,
    // MS1 isotope envelope features
    pub mono_ms1_intensity: f32,
    pub top_ms1_intensity: f32,
    pub sum_ms1_intensity: f32,
    pub weighted_ms1_intensity: f32,
    pub mono_ms1_height: f32,
    pub top_ms1_height: f32,
    pub sum_ms1_height: f32,
    pub weighted_ms1_height: f32,
    pub isotope_intensity_correlation: f32,
    pub isotope_height_correlation: f32,
    pub weighted_mass_deviation: f32,
    // Scan (mobility) correlation features
    pub fragment_scan_correlation: f32,
    pub template_scan_correlation: f32,
    // Height, intensity fraction, mass error, and observation features
    pub height_correlation: f32,
    pub height_fraction: f32,
    pub height_fraction_weighted: f32,
    pub intensity_fraction: f32,
    pub intensity_fraction_weighted: f32,
    pub mean_ms2_mass_error: f32,
    pub top_3_ms2_mass_error: f32,
    pub cycle_fwhm: f32,
    pub n_observations: f32,
    pub mean_observation_score: f32,
}

impl CandidateFeature {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        precursor_idx: usize,
        rank: usize,
        score: f32,
        mean_correlation: f32,
        median_correlation: f32,
        correlation_std: f32,
        intensity_correlation: f32,
        num_fragments: f32,
        num_scans: f32,
        num_over_95: f32,
        num_over_90: f32,
        num_over_80: f32,
        num_over_50: f32,
        num_over_0: f32,
        num_over_0_rank_0_5: f32,
        num_over_0_rank_6_11: f32,
        num_over_0_rank_12_17: f32,
        num_over_0_rank_18_23: f32,
        num_over_50_rank_0_5: f32,
        num_over_50_rank_6_11: f32,
        num_over_50_rank_12_17: f32,
        num_over_50_rank_18_23: f32,
        hyperscore_intensity_observation: f32,
        hyperscore_intensity_library: f32,
        hyperscore_inverse_mass_error: f32,
        rt_observed: f32,
        delta_rt: f32,
        longest_b_series: f32,
        longest_y_series: f32,
        naa: f32,
        weighted_mass_error: f32,
        log10_b_ion_intensity: f32,
        log10_y_ion_intensity: f32,
        fwhm_rt: f32,
        idf_hyperscore: f32,
        idf_xic_dot_product: f32,
        idf_intensity_dot_product: f32,
        median_profile_sum: f32,
        median_profile_sum_filtered: f32,
        num_profiles: f32,
        num_profiles_filtered: f32,
        num_over_0_top6_idf: f32,
        num_over_50_top6_idf: f32,
        reference_intensity_correlation: f32,
        mean_reference_frame_cosine: f32,
        top3_reference_frame_cosine: f32,
        library_intensity_dot_product: f32,
        mobility_observed: f32,
        mobility_fwhm: f32,
        base_width_mobility: f32,
        top3_frame_correlation: f32,
        top3_b_ion_correlation: f32,
        top3_y_ion_correlation: f32,
        n_b_ions: f32,
        n_y_ions: f32,
        delta_frame_peak: f32,
        base_width_rt: f32,
        mono_ms1_intensity: f32,
        top_ms1_intensity: f32,
        sum_ms1_intensity: f32,
        weighted_ms1_intensity: f32,
        mono_ms1_height: f32,
        top_ms1_height: f32,
        sum_ms1_height: f32,
        weighted_ms1_height: f32,
        isotope_intensity_correlation: f32,
        isotope_height_correlation: f32,
        weighted_mass_deviation: f32,
        fragment_scan_correlation: f32,
        template_scan_correlation: f32,
        height_correlation: f32,
        height_fraction: f32,
        height_fraction_weighted: f32,
        intensity_fraction: f32,
        intensity_fraction_weighted: f32,
        mean_ms2_mass_error: f32,
        top_3_ms2_mass_error: f32,
        cycle_fwhm: f32,
        n_observations: f32,
        mean_observation_score: f32,
    ) -> Self {
        Self {
            precursor_idx,
            rank,
            score,
            mean_correlation,
            median_correlation,
            correlation_std,
            intensity_correlation,
            num_fragments,
            num_scans,
            num_over_95,
            num_over_90,
            num_over_80,
            num_over_50,
            num_over_0,
            num_over_0_rank_0_5,
            num_over_0_rank_6_11,
            num_over_0_rank_12_17,
            num_over_0_rank_18_23,
            num_over_50_rank_0_5,
            num_over_50_rank_6_11,
            num_over_50_rank_12_17,
            num_over_50_rank_18_23,
            hyperscore_intensity_observation,
            hyperscore_intensity_library,
            hyperscore_inverse_mass_error,
            rt_observed,
            delta_rt,
            longest_b_series,
            longest_y_series,
            naa,
            weighted_mass_error,
            log10_b_ion_intensity,
            log10_y_ion_intensity,
            fwhm_rt,
            idf_hyperscore,
            idf_xic_dot_product,
            idf_intensity_dot_product,
            median_profile_sum,
            median_profile_sum_filtered,
            num_profiles,
            num_profiles_filtered,
            num_over_0_top6_idf,
            num_over_50_top6_idf,
            reference_intensity_correlation,
            mean_reference_frame_cosine,
            top3_reference_frame_cosine,
            library_intensity_dot_product,
            mobility_observed,
            mobility_fwhm,
            base_width_mobility,
            top3_frame_correlation,
            top3_b_ion_correlation,
            top3_y_ion_correlation,
            n_b_ions,
            n_y_ions,
            delta_frame_peak,
            base_width_rt,
            mono_ms1_intensity,
            top_ms1_intensity,
            sum_ms1_intensity,
            weighted_ms1_intensity,
            mono_ms1_height,
            top_ms1_height,
            sum_ms1_height,
            weighted_ms1_height,
            isotope_intensity_correlation,
            isotope_height_correlation,
            weighted_mass_deviation,
            fragment_scan_correlation,
            template_scan_correlation,
            height_correlation,
            height_fraction,
            height_fraction_weighted,
            intensity_fraction,
            intensity_fraction_weighted,
            mean_ms2_mass_error,
            top_3_ms2_mass_error,
            cycle_fwhm,
            n_observations,
            mean_observation_score,
        }
    }
}

#[pyclass]
pub struct CandidateFeatureCollection {
    features: Vec<CandidateFeature>,
}

impl Default for CandidateFeatureCollection {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl CandidateFeatureCollection {
    #[new]
    pub fn new() -> Self {
        Self {
            features: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.features.len()
    }

    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    pub fn to_dict_arrays(&self, py: Python) -> PyResult<PyObject> {
        let n = self.features.len();

        let mut precursor_idxs = Array1::<u64>::zeros(n);
        let mut ranks = Array1::<u64>::zeros(n);
        let mut scores = Array1::<f32>::zeros(n);
        let mut mean_correlations = Array1::<f32>::zeros(n);
        let mut median_correlations = Array1::<f32>::zeros(n);
        let mut correlation_stds = Array1::<f32>::zeros(n);
        let mut intensity_correlations = Array1::<f32>::zeros(n);
        let mut num_fragments = Array1::<f32>::zeros(n);
        let mut num_scans = Array1::<f32>::zeros(n);
        let mut num_over_95 = Array1::<f32>::zeros(n);
        let mut num_over_90 = Array1::<f32>::zeros(n);
        let mut num_over_80 = Array1::<f32>::zeros(n);
        let mut num_over_50 = Array1::<f32>::zeros(n);
        let mut num_over_0 = Array1::<f32>::zeros(n);
        let mut num_over_0_rank_0_5 = Array1::<f32>::zeros(n);
        let mut num_over_0_rank_6_11 = Array1::<f32>::zeros(n);
        let mut num_over_0_rank_12_17 = Array1::<f32>::zeros(n);
        let mut num_over_0_rank_18_23 = Array1::<f32>::zeros(n);
        let mut num_over_50_rank_0_5 = Array1::<f32>::zeros(n);
        let mut num_over_50_rank_6_11 = Array1::<f32>::zeros(n);
        let mut num_over_50_rank_12_17 = Array1::<f32>::zeros(n);
        let mut num_over_50_rank_18_23 = Array1::<f32>::zeros(n);
        let mut hyperscore_intensity_observations = Array1::<f32>::zeros(n);
        let mut hyperscore_intensity_libraries = Array1::<f32>::zeros(n);
        let mut hyperscore_inverse_mass_errors = Array1::<f32>::zeros(n);
        let mut rt_observeds = Array1::<f32>::zeros(n);
        let mut delta_rts = Array1::<f32>::zeros(n);
        let mut longest_b_series = Array1::<f32>::zeros(n);
        let mut longest_y_series = Array1::<f32>::zeros(n);
        let mut naa = Array1::<f32>::zeros(n);
        let mut weighted_mass_errors = Array1::<f32>::zeros(n);
        let mut log10_b_ion_intensity = Array1::<f32>::zeros(n);
        let mut log10_y_ion_intensity = Array1::<f32>::zeros(n);
        let mut fwhm_rt = Array1::<f32>::zeros(n);
        let mut idf_hyperscore = Array1::<f32>::zeros(n);
        let mut idf_xic_dot_product = Array1::<f32>::zeros(n);
        let mut idf_intensity_dot_product = Array1::<f32>::zeros(n);
        let mut median_profile_sum = Array1::<f32>::zeros(n);
        let mut median_profile_sum_filtered = Array1::<f32>::zeros(n);
        let mut num_profiles = Array1::<f32>::zeros(n);
        let mut num_profiles_filtered = Array1::<f32>::zeros(n);
        let mut num_over_0_top6_idf = Array1::<f32>::zeros(n);
        let mut num_over_50_top6_idf = Array1::<f32>::zeros(n);
        let mut reference_intensity_correlation = Array1::<f32>::zeros(n);
        let mut mean_reference_frame_cosine = Array1::<f32>::zeros(n);
        let mut top3_reference_frame_cosine = Array1::<f32>::zeros(n);
        let mut library_intensity_dot_product = Array1::<f32>::zeros(n);
        let mut mobility_observed = Array1::<f32>::zeros(n);
        let mut mobility_fwhm = Array1::<f32>::zeros(n);
        let mut base_width_mobility = Array1::<f32>::zeros(n);
        let mut top3_frame_correlation = Array1::<f32>::zeros(n);
        let mut top3_b_ion_correlation = Array1::<f32>::zeros(n);
        let mut top3_y_ion_correlation = Array1::<f32>::zeros(n);
        let mut n_b_ions = Array1::<f32>::zeros(n);
        let mut n_y_ions = Array1::<f32>::zeros(n);
        let mut delta_frame_peak = Array1::<f32>::zeros(n);
        let mut base_width_rt = Array1::<f32>::zeros(n);
        let mut mono_ms1_intensity = Array1::<f32>::zeros(n);
        let mut top_ms1_intensity = Array1::<f32>::zeros(n);
        let mut sum_ms1_intensity = Array1::<f32>::zeros(n);
        let mut weighted_ms1_intensity = Array1::<f32>::zeros(n);
        let mut mono_ms1_height = Array1::<f32>::zeros(n);
        let mut top_ms1_height = Array1::<f32>::zeros(n);
        let mut sum_ms1_height = Array1::<f32>::zeros(n);
        let mut weighted_ms1_height = Array1::<f32>::zeros(n);
        let mut isotope_intensity_correlation = Array1::<f32>::zeros(n);
        let mut isotope_height_correlation = Array1::<f32>::zeros(n);
        let mut weighted_mass_deviation = Array1::<f32>::zeros(n);
        let mut fragment_scan_correlation = Array1::<f32>::zeros(n);
        let mut template_scan_correlation = Array1::<f32>::zeros(n);
        let mut height_correlation = Array1::<f32>::zeros(n);
        let mut height_fraction = Array1::<f32>::zeros(n);
        let mut height_fraction_weighted = Array1::<f32>::zeros(n);
        let mut intensity_fraction = Array1::<f32>::zeros(n);
        let mut intensity_fraction_weighted = Array1::<f32>::zeros(n);
        let mut mean_ms2_mass_error = Array1::<f32>::zeros(n);
        let mut top_3_ms2_mass_error = Array1::<f32>::zeros(n);
        let mut cycle_fwhm = Array1::<f32>::zeros(n);
        let mut n_observations = Array1::<f32>::zeros(n);
        let mut mean_observation_score = Array1::<f32>::zeros(n);

        for (i, feature) in self.features.iter().enumerate() {
            precursor_idxs[i] = feature.precursor_idx as u64;
            ranks[i] = feature.rank as u64;
            scores[i] = feature.score;
            mean_correlations[i] = feature.mean_correlation;
            median_correlations[i] = feature.median_correlation;
            correlation_stds[i] = feature.correlation_std;
            intensity_correlations[i] = feature.intensity_correlation;
            num_fragments[i] = feature.num_fragments;
            num_scans[i] = feature.num_scans;
            num_over_95[i] = feature.num_over_95;
            num_over_90[i] = feature.num_over_90;
            num_over_80[i] = feature.num_over_80;
            num_over_50[i] = feature.num_over_50;
            num_over_0[i] = feature.num_over_0;
            num_over_0_rank_0_5[i] = feature.num_over_0_rank_0_5;
            num_over_0_rank_6_11[i] = feature.num_over_0_rank_6_11;
            num_over_0_rank_12_17[i] = feature.num_over_0_rank_12_17;
            num_over_0_rank_18_23[i] = feature.num_over_0_rank_18_23;
            num_over_50_rank_0_5[i] = feature.num_over_50_rank_0_5;
            num_over_50_rank_6_11[i] = feature.num_over_50_rank_6_11;
            num_over_50_rank_12_17[i] = feature.num_over_50_rank_12_17;
            num_over_50_rank_18_23[i] = feature.num_over_50_rank_18_23;
            hyperscore_intensity_observations[i] = feature.hyperscore_intensity_observation;
            hyperscore_intensity_libraries[i] = feature.hyperscore_intensity_library;
            hyperscore_inverse_mass_errors[i] = feature.hyperscore_inverse_mass_error;
            rt_observeds[i] = feature.rt_observed;
            delta_rts[i] = feature.delta_rt;
            longest_b_series[i] = feature.longest_b_series;
            longest_y_series[i] = feature.longest_y_series;
            naa[i] = feature.naa;
            weighted_mass_errors[i] = feature.weighted_mass_error;
            log10_b_ion_intensity[i] = feature.log10_b_ion_intensity;
            log10_y_ion_intensity[i] = feature.log10_y_ion_intensity;
            fwhm_rt[i] = feature.fwhm_rt;
            idf_hyperscore[i] = feature.idf_hyperscore;
            idf_xic_dot_product[i] = feature.idf_xic_dot_product;
            idf_intensity_dot_product[i] = feature.idf_intensity_dot_product;
            median_profile_sum[i] = feature.median_profile_sum;
            median_profile_sum_filtered[i] = feature.median_profile_sum_filtered;
            num_profiles[i] = feature.num_profiles;
            num_profiles_filtered[i] = feature.num_profiles_filtered;
            num_over_0_top6_idf[i] = feature.num_over_0_top6_idf;
            num_over_50_top6_idf[i] = feature.num_over_50_top6_idf;
            reference_intensity_correlation[i] = feature.reference_intensity_correlation;
            mean_reference_frame_cosine[i] = feature.mean_reference_frame_cosine;
            top3_reference_frame_cosine[i] = feature.top3_reference_frame_cosine;
            library_intensity_dot_product[i] = feature.library_intensity_dot_product;
            mobility_observed[i] = feature.mobility_observed;
            mobility_fwhm[i] = feature.mobility_fwhm;
            base_width_mobility[i] = feature.base_width_mobility;
            top3_frame_correlation[i] = feature.top3_frame_correlation;
            top3_b_ion_correlation[i] = feature.top3_b_ion_correlation;
            top3_y_ion_correlation[i] = feature.top3_y_ion_correlation;
            n_b_ions[i] = feature.n_b_ions;
            n_y_ions[i] = feature.n_y_ions;
            delta_frame_peak[i] = feature.delta_frame_peak;
            base_width_rt[i] = feature.base_width_rt;
            mono_ms1_intensity[i] = feature.mono_ms1_intensity;
            top_ms1_intensity[i] = feature.top_ms1_intensity;
            sum_ms1_intensity[i] = feature.sum_ms1_intensity;
            weighted_ms1_intensity[i] = feature.weighted_ms1_intensity;
            mono_ms1_height[i] = feature.mono_ms1_height;
            top_ms1_height[i] = feature.top_ms1_height;
            sum_ms1_height[i] = feature.sum_ms1_height;
            weighted_ms1_height[i] = feature.weighted_ms1_height;
            isotope_intensity_correlation[i] = feature.isotope_intensity_correlation;
            isotope_height_correlation[i] = feature.isotope_height_correlation;
            weighted_mass_deviation[i] = feature.weighted_mass_deviation;
            fragment_scan_correlation[i] = feature.fragment_scan_correlation;
            template_scan_correlation[i] = feature.template_scan_correlation;
            height_correlation[i] = feature.height_correlation;
            height_fraction[i] = feature.height_fraction;
            height_fraction_weighted[i] = feature.height_fraction_weighted;
            intensity_fraction[i] = feature.intensity_fraction;
            intensity_fraction_weighted[i] = feature.intensity_fraction_weighted;
            mean_ms2_mass_error[i] = feature.mean_ms2_mass_error;
            top_3_ms2_mass_error[i] = feature.top_3_ms2_mass_error;
            cycle_fwhm[i] = feature.cycle_fwhm;
            n_observations[i] = feature.n_observations;
            mean_observation_score[i] = feature.mean_observation_score;
        }

        let dict = PyDict::new(py);
        dict.set_item("precursor_idx", precursor_idxs.into_pyarray(py))?;
        dict.set_item("rank", ranks.into_pyarray(py))?;
        dict.set_item("score", scores.into_pyarray(py))?;
        dict.set_item("mean_correlation", mean_correlations.into_pyarray(py))?;
        dict.set_item("median_correlation", median_correlations.into_pyarray(py))?;
        dict.set_item("correlation_std", correlation_stds.into_pyarray(py))?;
        dict.set_item(
            "intensity_correlation",
            intensity_correlations.into_pyarray(py),
        )?;
        dict.set_item("num_fragments", num_fragments.into_pyarray(py))?;
        dict.set_item("num_scans", num_scans.into_pyarray(py))?;
        dict.set_item("num_over_95", num_over_95.into_pyarray(py))?;
        dict.set_item("num_over_90", num_over_90.into_pyarray(py))?;
        dict.set_item("num_over_80", num_over_80.into_pyarray(py))?;
        dict.set_item("num_over_50", num_over_50.into_pyarray(py))?;
        dict.set_item("num_over_0", num_over_0.into_pyarray(py))?;
        dict.set_item("num_over_0_rank_0_5", num_over_0_rank_0_5.into_pyarray(py))?;
        dict.set_item(
            "num_over_0_rank_6_11",
            num_over_0_rank_6_11.into_pyarray(py),
        )?;
        dict.set_item(
            "num_over_0_rank_12_17",
            num_over_0_rank_12_17.into_pyarray(py),
        )?;
        dict.set_item(
            "num_over_0_rank_18_23",
            num_over_0_rank_18_23.into_pyarray(py),
        )?;
        dict.set_item(
            "num_over_50_rank_0_5",
            num_over_50_rank_0_5.into_pyarray(py),
        )?;
        dict.set_item(
            "num_over_50_rank_6_11",
            num_over_50_rank_6_11.into_pyarray(py),
        )?;
        dict.set_item(
            "num_over_50_rank_12_17",
            num_over_50_rank_12_17.into_pyarray(py),
        )?;
        dict.set_item(
            "num_over_50_rank_18_23",
            num_over_50_rank_18_23.into_pyarray(py),
        )?;
        dict.set_item(
            "hyperscore_intensity_observation",
            hyperscore_intensity_observations.into_pyarray(py),
        )?;
        dict.set_item(
            "hyperscore_intensity_library",
            hyperscore_intensity_libraries.into_pyarray(py),
        )?;
        dict.set_item(
            "hyperscore_inverse_mass_error",
            hyperscore_inverse_mass_errors.into_pyarray(py),
        )?;
        dict.set_item("rt_observed", rt_observeds.into_pyarray(py))?;
        dict.set_item("delta_rt", delta_rts.into_pyarray(py))?;
        dict.set_item("longest_b_series", longest_b_series.into_pyarray(py))?;
        dict.set_item("longest_y_series", longest_y_series.into_pyarray(py))?;
        dict.set_item("naa", naa.into_pyarray(py))?;
        dict.set_item("weighted_mass_error", weighted_mass_errors.into_pyarray(py))?;
        dict.set_item(
            "log10_b_ion_intensity",
            log10_b_ion_intensity.into_pyarray(py),
        )?;
        dict.set_item(
            "log10_y_ion_intensity",
            log10_y_ion_intensity.into_pyarray(py),
        )?;
        dict.set_item("fwhm_rt", fwhm_rt.into_pyarray(py))?;
        dict.set_item("idf_hyperscore", idf_hyperscore.into_pyarray(py))?;
        dict.set_item("idf_xic_dot_product", idf_xic_dot_product.into_pyarray(py))?;
        dict.set_item(
            "idf_intensity_dot_product",
            idf_intensity_dot_product.into_pyarray(py),
        )?;
        dict.set_item("median_profile_sum", median_profile_sum.into_pyarray(py))?;
        dict.set_item(
            "median_profile_sum_filtered",
            median_profile_sum_filtered.into_pyarray(py),
        )?;
        dict.set_item("num_profiles", num_profiles.into_pyarray(py))?;
        dict.set_item(
            "num_profiles_filtered",
            num_profiles_filtered.into_pyarray(py),
        )?;
        dict.set_item("num_over_0_top6_idf", num_over_0_top6_idf.into_pyarray(py))?;
        dict.set_item(
            "num_over_50_top6_idf",
            num_over_50_top6_idf.into_pyarray(py),
        )?;
        dict.set_item(
            "reference_intensity_correlation",
            reference_intensity_correlation.into_pyarray(py),
        )?;
        dict.set_item(
            "mean_reference_frame_cosine",
            mean_reference_frame_cosine.into_pyarray(py),
        )?;
        dict.set_item(
            "top3_reference_frame_cosine",
            top3_reference_frame_cosine.into_pyarray(py),
        )?;
        dict.set_item(
            "library_intensity_dot_product",
            library_intensity_dot_product.into_pyarray(py),
        )?;
        dict.set_item("mobility_observed", mobility_observed.into_pyarray(py))?;
        dict.set_item("mobility_fwhm", mobility_fwhm.into_pyarray(py))?;
        dict.set_item("base_width_mobility", base_width_mobility.into_pyarray(py))?;
        dict.set_item(
            "top3_frame_correlation",
            top3_frame_correlation.into_pyarray(py),
        )?;
        dict.set_item(
            "top3_b_ion_correlation",
            top3_b_ion_correlation.into_pyarray(py),
        )?;
        dict.set_item(
            "top3_y_ion_correlation",
            top3_y_ion_correlation.into_pyarray(py),
        )?;
        dict.set_item("n_b_ions", n_b_ions.into_pyarray(py))?;
        dict.set_item("n_y_ions", n_y_ions.into_pyarray(py))?;
        dict.set_item("delta_frame_peak", delta_frame_peak.into_pyarray(py))?;
        dict.set_item("base_width_rt", base_width_rt.into_pyarray(py))?;
        dict.set_item("mono_ms1_intensity", mono_ms1_intensity.into_pyarray(py))?;
        dict.set_item("top_ms1_intensity", top_ms1_intensity.into_pyarray(py))?;
        dict.set_item("sum_ms1_intensity", sum_ms1_intensity.into_pyarray(py))?;
        dict.set_item(
            "weighted_ms1_intensity",
            weighted_ms1_intensity.into_pyarray(py),
        )?;
        dict.set_item("mono_ms1_height", mono_ms1_height.into_pyarray(py))?;
        dict.set_item("top_ms1_height", top_ms1_height.into_pyarray(py))?;
        dict.set_item("sum_ms1_height", sum_ms1_height.into_pyarray(py))?;
        dict.set_item("weighted_ms1_height", weighted_ms1_height.into_pyarray(py))?;
        dict.set_item(
            "isotope_intensity_correlation",
            isotope_intensity_correlation.into_pyarray(py),
        )?;
        dict.set_item(
            "isotope_height_correlation",
            isotope_height_correlation.into_pyarray(py),
        )?;
        dict.set_item(
            "weighted_mass_deviation",
            weighted_mass_deviation.into_pyarray(py),
        )?;
        dict.set_item(
            "fragment_scan_correlation",
            fragment_scan_correlation.into_pyarray(py),
        )?;
        dict.set_item(
            "template_scan_correlation",
            template_scan_correlation.into_pyarray(py),
        )?;
        dict.set_item(
            "height_correlation",
            height_correlation.into_pyarray(py),
        )?;
        dict.set_item("height_fraction", height_fraction.into_pyarray(py))?;
        dict.set_item(
            "height_fraction_weighted",
            height_fraction_weighted.into_pyarray(py),
        )?;
        dict.set_item("intensity_fraction", intensity_fraction.into_pyarray(py))?;
        dict.set_item(
            "intensity_fraction_weighted",
            intensity_fraction_weighted.into_pyarray(py),
        )?;
        dict.set_item("mean_ms2_mass_error", mean_ms2_mass_error.into_pyarray(py))?;
        dict.set_item(
            "top_3_ms2_mass_error",
            top_3_ms2_mass_error.into_pyarray(py),
        )?;
        dict.set_item("cycle_fwhm", cycle_fwhm.into_pyarray(py))?;
        dict.set_item("n_observations", n_observations.into_pyarray(py))?;
        dict.set_item(
            "mean_observation_score",
            mean_observation_score.into_pyarray(py),
        )?;

        Ok(dict.into())
    }

    #[staticmethod]
    pub fn get_feature_names() -> Vec<String> {
        FEATURE_NAMES.iter().map(|s| s.to_string()).collect()
    }
}

impl CandidateFeatureCollection {
    pub fn from_vec(features: Vec<CandidateFeature>) -> Self {
        Self { features }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, CandidateFeature> {
        self.features.iter()
    }

    pub fn add_feature_internal(&mut self, feature: &CandidateFeature) {
        self.features.push(feature.clone());
    }
}
