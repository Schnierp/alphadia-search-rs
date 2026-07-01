use pyo3::prelude::*;
use rayon::prelude::*;
use std::time::Instant;

use crate::candidate::{
    Candidate, CandidateCollection, CandidateFeature, CandidateFeatureCollection,
};
use crate::constants::FragmentType;
use crate::dense_xic_observation::DenseXICMZObservation;
use crate::dense_xic_observation::DenseScanProfileObservation;
use crate::dia_data::DIAData;
use crate::peak_group_scoring::utils::{
    calculate_correlation_safe, calculate_cycle_fwhm, calculate_delta_frame_peak,
    calculate_dot_product, calculate_fwhm_rt, calculate_hyperscore,
    calculate_hyperscore_inverse_mass_error, calculate_longest_ion_series,
    calculate_mean_mass_error, calculate_mobility_fwhm, calculate_mobility_observed,
    calculate_reference_frame_cosines, calculate_scan_correlation, calculate_top_k_correlation,
    calculate_top_k_ion_type_correlation, compute_isotope_mz, compute_ms1_features,
    correlation_axis_0, filter_non_zero, intensity_ion_series, median_axis_0, normalize_profiles,
    pearson_r,
};
use crate::precursor::Precursor;
use crate::traits::DIADataTrait;
use crate::utils::{
    calculate_fragment_mz_and_errors, calculate_median, calculate_std,
    calculate_weighted_mean_absolute_error, count_values_above, create_ranked_mask,
};
use crate::SpecLibFlat;
use numpy::ndarray::Axis;

pub mod parameters;
pub mod tests;
pub mod utils;
pub use parameters::ScoringParameters;

#[pyclass]
#[allow(dead_code)]
pub struct PeakGroupScoring {
    params: ScoringParameters,
}

#[pymethods]
impl PeakGroupScoring {
    #[new]
    pub fn new(params: ScoringParameters) -> Self {
        Self { params }
    }

    pub fn score(
        &self,
        dia_data: &DIAData,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> CandidateFeatureCollection {
        self.score_generic(dia_data, lib, candidates)
    }
}

impl PeakGroupScoring {
    /// Generic scoring function that works with any type implementing DIADataTrait
    fn score_generic<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        candidates: &CandidateCollection,
    ) -> CandidateFeatureCollection {
        let start_time = Instant::now();

        // Parallel iteration over candidates to score each one
        let scored_candidates: Vec<CandidateFeature> = candidates
            .par_iter()
            .filter_map(|candidate| {
                // Find precursor by idx (not array position)
                match lib.get_precursor_by_idx_filtered(
                    candidate.precursor_idx,
                    true, // Always filter non-zero intensities for scoring
                    true, // Filter Y1 ions by default
                    self.params.top_k_fragments,
                ) {
                    Some(precursor) => {
                        self.score_candidate_generic(dia_data, lib, &precursor, candidate)
                    }
                    None => {
                        eprintln!(
                            "Warning: Candidate precursor_idx {} not found in library. Skipping.",
                            candidate.precursor_idx
                        );
                        None
                    }
                }
            })
            .collect();

        // Create collection from Vec
        let feature_collection = CandidateFeatureCollection::from_vec(scored_candidates);

        let end_time = Instant::now();
        let duration = end_time.duration_since(start_time);

        let candidates_per_second = candidates.len() as f32 / duration.as_secs_f32();
        println!(
            "Scored {} candidates at {:.2} candidates/second",
            candidates.len(),
            candidates_per_second
        );

        feature_collection
    }

    /// Generic candidate scoring function that works with any type implementing DIADataTrait
    fn score_candidate_generic<T: DIADataTrait + Sync>(
        &self,
        dia_data: &T,
        lib: &SpecLibFlat,
        precursor: &Precursor,
        candidate: &Candidate,
    ) -> Option<CandidateFeature> {
        // Scoring implementation for individual candidate will be added here
        // For now, return the original score

        let cycle_start_idx = candidate.cycle_start;
        let cycle_stop_idx = candidate.cycle_stop;
        let mass_tolerance = self.params.mass_tolerance;

        // Create dense XIC and m/z observation using the filtered precursor fragments,
        // restricted to the mobility band stored in the candidate (from PeakGroupSelection).
        // scan_stop == 0 means the candidate was created without scan-band info
        // (e.g. non-timsTOF data or legacy code paths) — fall back to all scans.
        let (scan_start, scan_stop) = if candidate.scan_stop == 0 {
            (0u16, u16::MAX)
        } else {
            (candidate.scan_start as u16, candidate.scan_stop as u16)
        };

        let dense_xic_mz_obs = DenseXICMZObservation::new_with_scan_band(
            dia_data,
            precursor.mz,
            cycle_start_idx,
            cycle_stop_idx,
            scan_start,
            scan_stop,
            mass_tolerance,
            &precursor.fragment_mz,
        );

        // Normalize the profiles before calculating median
        let normalized_xic = normalize_profiles(&dense_xic_mz_obs.dense_xic, 1);

        // Filter to only non-zero profiles for median calculation
        let filtered_xic = filter_non_zero(&normalized_xic);

        let median_profile = median_axis_0(&normalized_xic);
        let median_profile_filtered = median_axis_0(&filtered_xic);

        let num_profiles = normalized_xic.shape()[0];
        let num_profiles_filtered = filtered_xic.shape()[0];

        // Calculate sum of median profile
        let median_profile_sum = median_profile.iter().sum::<f32>();
        let median_profile_sum_filtered = median_profile_filtered.iter().sum::<f32>();

        let fwhm_rt = calculate_fwhm_rt(
            &median_profile_filtered,
            cycle_start_idx,
            &dia_data.rt_index().rt,
        );

        // Calculate correlations of each profile with the median profile
        let correlations: Vec<f32> = correlation_axis_0(&median_profile_filtered, &normalized_xic);

        let observation_intensities = dense_xic_mz_obs.dense_xic.sum_axis(Axis(1));

        let intensity_correlations = calculate_correlation_safe(
            observation_intensities.as_slice().unwrap(),
            &precursor.fragment_intensity,
        );

        // all of this part is highly experimental and needs to be refined

        // Calculate feature values (using score as proxy for now)
        let mean_correlation = if !correlations.is_empty() {
            correlations.iter().sum::<f32>() / correlations.len() as f32
        } else {
            0.0
        };

        let median_correlation = calculate_median(&correlations);

        let correlation_std = calculate_std(&correlations);

        let num_over_95 = count_values_above(&correlations, 0.95, None);
        let num_over_90 = count_values_above(&correlations, 0.90, None);
        let num_over_80 = count_values_above(&correlations, 0.80, None);
        let num_over_50 = count_values_above(&correlations, 0.50, None);
        let num_over_0 = count_values_above(&correlations, 0.0, None);

        // Calculate ranked features using masks based on library intensities
        // Create masks selecting specific rank ranges
        let mask_0_5 = create_ranked_mask(&precursor.fragment_intensity, 0, 6); // ranks 0-5 (top 6)
        let mask_6_11 = create_ranked_mask(&precursor.fragment_intensity, 6, 12); // ranks 6-11 (next 6)
        let mask_12_17 = create_ranked_mask(&precursor.fragment_intensity, 12, 18); // ranks 12-17 (next 6)
        let mask_18_23 = create_ranked_mask(&precursor.fragment_intensity, 18, 24); // ranks 18-23 (next 6)

        // Calculate num_over_0 for each rank range
        let num_over_0_rank_0_5 = count_values_above(&correlations, 0.0, Some(&mask_0_5));
        let num_over_0_rank_6_11 = count_values_above(&correlations, 0.0, Some(&mask_6_11));
        let num_over_0_rank_12_17 = count_values_above(&correlations, 0.0, Some(&mask_12_17));
        let num_over_0_rank_18_23 = count_values_above(&correlations, 0.0, Some(&mask_18_23));

        // Calculate num_over_50 for each rank range
        let num_over_50_rank_0_5 = count_values_above(&correlations, 0.50, Some(&mask_0_5));
        let num_over_50_rank_6_11 = count_values_above(&correlations, 0.50, Some(&mask_6_11));
        let num_over_50_rank_12_17 = count_values_above(&correlations, 0.50, Some(&mask_12_17));
        let num_over_50_rank_18_23 = count_values_above(&correlations, 0.50, Some(&mask_18_23));

        let intensity_correlation = intensity_correlations;
        let num_fragments = precursor.fragment_mz.len();
        let num_scans = cycle_stop_idx - cycle_start_idx;

        let matched_mask_intensity: Vec<bool> =
            observation_intensities.iter().map(|&x| x > 0.0).collect();
        let observation_intensities_slice = observation_intensities.as_slice().unwrap();

        let hyperscore_intensity_observation = calculate_hyperscore(
            &precursor.fragment_type,
            observation_intensities_slice,
            &matched_mask_intensity,
        );

        let hyperscore_intensity_library = calculate_hyperscore(
            &precursor.fragment_type,
            &precursor.fragment_intensity,
            &matched_mask_intensity,
        );

        // Calculate longest continuous ion series
        let (longest_b_series, longest_y_series) = calculate_longest_ion_series(
            &precursor.fragment_type,
            &precursor.fragment_number,
            &matched_mask_intensity,
        );

        // Calculate fragment m/z and mass errors
        let (_fragment_mz_observed, fragment_mass_errors) = calculate_fragment_mz_and_errors(
            &dense_xic_mz_obs.dense_mz,
            &dense_xic_mz_obs.dense_xic,
            &precursor.fragment_mz,
        );

        // Calculate weighted mean absolute mass error using library intensities
        let weighted_mass_error = calculate_weighted_mean_absolute_error(
            &fragment_mass_errors,
            &precursor.fragment_intensity,
        );

        // Calculate hyperscore with inverse mass error weighting
        // Use observed intensities (sum across cycles) and exclude zero intensity fragments
        let hyperscore_inverse_mass_error = calculate_hyperscore_inverse_mass_error(
            &precursor.fragment_type,
            observation_intensities.as_slice().unwrap(),
            &matched_mask_intensity,
            &fragment_mass_errors,
        );

        // Calculate retention time features
        let rt_observed = dia_data.rt_index().rt[candidate.cycle_center];
        let delta_rt = rt_observed - precursor.rt;

        // Calculate intensity scores for b and y series
        let intensity_b_raw = intensity_ion_series(
            &precursor.fragment_type,
            observation_intensities.as_slice().unwrap(),
            &matched_mask_intensity,
            FragmentType::B,
        );

        let intensity_y_raw = intensity_ion_series(
            &precursor.fragment_type,
            observation_intensities.as_slice().unwrap(),
            &matched_mask_intensity,
            FragmentType::Y,
        );

        // Apply log10 transformation (add epsilon to avoid log(0))
        const EPSILON: f32 = 1e-8;
        let log10_b_ion_intensity = (intensity_b_raw + EPSILON).log10();
        let log10_y_ion_intensity = (intensity_y_raw + EPSILON).log10();

        // Calculate IDF values for this precursor's fragments
        let idf_values = lib.idf.get_idf(&precursor.fragment_mz_library);

        // Calculate IDF-based scores
        let idf_hyperscore = calculate_hyperscore(
            &precursor.fragment_type,
            &idf_values,
            &matched_mask_intensity,
        );

        let idf_xic_dot_product = calculate_dot_product(&idf_values, &correlations);
        let idf_intensity_dot_product =
            calculate_dot_product(&idf_values, observation_intensities.as_slice().unwrap());

        let log_idf_intensity_dot_product = (idf_intensity_dot_product + EPSILON).log10();

        // Create mask for top 6 IDF values
        let mask_top6_idf = create_ranked_mask(&idf_values, 0, 6); // ranks 0-5 (top 6 by IDF)

        // Calculate IDF-based correlation features
        let num_over_0_top6_idf = count_values_above(&correlations, 0.0, Some(&mask_top6_idf));
        let num_over_50_top6_idf = count_values_above(&correlations, 0.50, Some(&mask_top6_idf));

        // ── Reference-spectrum features ──────────────────────────────────────
        // Port of Python's reference_features(): compare each fragment's observed
        // XIC profile against the library intensity, and compute overall
        // observed-vs-library intensity correlation.
        //
        // reference_intensity_correlation: Pearson r between per-fragment summed
        //   observed intensities and library intensities.
        // mean/top3_reference_frame_cosine: cosine similarity between each
        //   fragment's XIC profile and its library-intensity reference broadcast.
        let reference_intensity_correlation = {
            let obs_sums: Vec<f32> = (0..dense_xic_mz_obs.dense_xic.nrows())
                .map(|f| dense_xic_mz_obs.dense_xic.row(f).sum())
                .collect();
            calculate_correlation_safe(&obs_sums, &precursor.fragment_intensity)
        };

        let (mean_reference_frame_cosine, top3_reference_frame_cosine) =
            calculate_reference_frame_cosines(
                &dense_xic_mz_obs.dense_xic,
                &precursor.fragment_intensity,
            );

        // Normalised dot product: dot(obs_sum, lib_intensity) / (norm(lib) * norm(obs) + 1e-4)
        let library_intensity_dot_product = {
            let obs_sums: Vec<f32> = (0..dense_xic_mz_obs.dense_xic.nrows())
                .map(|f| dense_xic_mz_obs.dense_xic.row(f).sum())
                .collect();
            let dot: f32 = obs_sums
                .iter()
                .zip(precursor.fragment_intensity.iter())
                .map(|(&o, &l)| o * l)
                .sum();
            let norm_obs: f32 = obs_sums.iter().map(|&x| x * x).sum::<f32>().sqrt();
            let norm_lib: f32 = precursor
                .fragment_intensity
                .iter()
                .map(|&x| x * x)
                .sum::<f32>()
                .sqrt();
            dot / (norm_obs * norm_lib + 1e-4)
        };

        // ── Mobility (scan-band) features ────────────────────────────────────
        // Computed from the scan window stored in the candidate.
        // scan_stop == 0 means no scan-band filtering (non-timsTOF or legacy).
        let mob_values = dia_data.mobility_values();
        let mobility_observed = calculate_mobility_observed(
            mob_values,
            candidate.scan_start,
            candidate.scan_stop,
        );
        let mobility_fwhm = calculate_mobility_fwhm(
            mob_values,
            candidate.scan_start,
            candidate.scan_stop,
        );
        let base_width_mobility = mobility_fwhm; // same value for single-band implementation

        // ── Frame correlation features ───────────────────────────────────────
        // Per-fragment XIC correlations broken down by ion type and intensity rank.
        let top3_frame_correlation = calculate_top_k_correlation(
            &correlations,
            &precursor.fragment_intensity,
            3,
        );

        let (top3_b_ion_correlation, n_b_ions) = calculate_top_k_ion_type_correlation(
            &correlations,
            &precursor.fragment_intensity,
            &precursor.fragment_type,
            FragmentType::B,
            3,
        );

        let (top3_y_ion_correlation, n_y_ions) = calculate_top_k_ion_type_correlation(
            &correlations,
            &precursor.fragment_intensity,
            &precursor.fragment_type,
            FragmentType::Y,
            3,
        );

        let delta_frame_peak = calculate_delta_frame_peak(&median_profile_filtered);

        let base_width_rt = calculate_fwhm_rt(
            &median_profile_filtered,
            cycle_start_idx,
            &dia_data.rt_index().rt,
        );

        // ── Height, intensity fraction, mass error, and observation features ─
        // Peak heights: max intensity per fragment across cycles
        let heights: Vec<f32> = (0..num_fragments)
            .map(|i| {
                dense_xic_mz_obs
                    .dense_xic
                    .row(i)
                    .iter()
                    .copied()
                    .fold(0.0f32, f32::max)
            })
            .collect();
        let sum_heights: f32 = heights.iter().sum();

        // height_correlation = pearson_r(library_intensity, heights)
        let height_correlation = pearson_r(&precursor.fragment_intensity, &heights);

        // height_fraction = max(heights) / sum(heights)
        let height_fraction = if sum_heights > 0.0 {
            heights.iter().copied().fold(0.0f32, f32::max) / sum_heights
        } else {
            0.0
        };

        // height_fraction_weighted = dot(heights, lib_int) / sum(heights)
        let height_fraction_weighted = if sum_heights > 0.0 {
            heights
                .iter()
                .zip(&precursor.fragment_intensity)
                .map(|(h, l)| h * l)
                .sum::<f32>()
                / sum_heights
        } else {
            0.0
        };

        // Summed intensities per fragment (reuse observation_intensities from earlier)
        let sum_intensities: Vec<f32> = (0..num_fragments)
            .map(|i| dense_xic_mz_obs.dense_xic.row(i).sum())
            .collect();
        let total_intensity: f32 = sum_intensities.iter().sum();

        // intensity_fraction = max(sum_int) / total
        let intensity_fraction = if total_intensity > 0.0 {
            sum_intensities.iter().copied().fold(0.0f32, f32::max) / total_intensity
        } else {
            0.0
        };

        // intensity_fraction_weighted = dot(sum_int, lib_int) / total
        let intensity_fraction_weighted = if total_intensity > 0.0 {
            sum_intensities
                .iter()
                .zip(&precursor.fragment_intensity)
                .map(|(s, l)| s * l)
                .sum::<f32>()
                / total_intensity
        } else {
            0.0
        };

        // Mass errors (all fragments and top-3)
        let mean_ms2_mass_error = calculate_mean_mass_error(
            &dense_xic_mz_obs.dense_mz,
            &precursor.fragment_mz,
            None,
            &precursor.fragment_intensity,
        );
        let top_3_ms2_mass_error = calculate_mean_mass_error(
            &dense_xic_mz_obs.dense_mz,
            &precursor.fragment_mz,
            Some(3),
            &precursor.fragment_intensity,
        );

        // cycle_fwhm: FWHM of median XIC profile measured in cycles
        let cycle_fwhm = calculate_cycle_fwhm(&median_profile_filtered);

        // n_observations: count of fragments with sum(XIC) > 0
        let n_observations = sum_intensities.iter().filter(|&&x| x > 0.0).count() as f32;

        // mean_observation_score = fraction of fragments that are observed (have signal).
        // Must match Python definition: np.mean(fragment_mask_1d) where mask = sum > 0.
        let mean_observation_score = if !sum_intensities.is_empty() {
            n_observations / sum_intensities.len() as f32
        } else {
            0.0
        };

        // ── MS1 Envelope Features ────────────────────────────────────────────
        let n_isotopes = precursor.isotope_intensity.len();
        let (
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
            weighted_mass_deviation_ms1,
        ) = if n_isotopes > 0 && dia_data.has_ms1() {
            let isotope_mz = compute_isotope_mz(precursor.mz, precursor.charge, n_isotopes);
            // MS1 extraction uses a wider cycle window than DIA fragments:
            // extend by 2 cycles on each side to capture the full elution peak.
            // Python uses the same frame_limit for both but its candidate window
            // is typically wider (~9 frames vs Rust's optimized ~7 cycles).
            // Also uses ALL scans (no scan-band filter) since MS1 has no DIA window.
            let ms1_cycle_start = cycle_start_idx.saturating_sub(2);
            let ms1_cycle_stop = (cycle_stop_idx + 2).min(dia_data.rt_index().len());
            let (sum_int, height, obs_mz) = dia_data.extract_ms1_isotopes(
                &isotope_mz,
                ms1_cycle_start,
                ms1_cycle_stop,
                0,
                u16::MAX,
                self.params.mass_tolerance,
            );
            compute_ms1_features(
                &sum_int,
                &height,
                &obs_mz,
                &isotope_mz,
                &precursor.isotope_intensity,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        // ── Scan correlation features ────────────────────────────────────────
        // Build per-scan intensity profiles and compute mean fragment-vs-median
        // correlation in the mobility (scan) dimension.
        // Use a NARROW scan window (±20 scans around the candidate center) to ensure
        // dense profiles — the full candidate band (~116 scans) is too wide, producing
        // sparse profiles where only 14% of precursors get nonzero correlation.
        // Python uses a similarly narrow predicted mobility window.
        let (fragment_scan_correlation, template_scan_correlation) = {
            let mob_vals = dia_data.mobility_values();
            let (scan_start_corr, scan_stop_corr) = if scan_stop == u16::MAX && !mob_vals.is_empty()
            {
                (0u16, mob_vals.len() as u16)
            } else {
                // Narrow to ±20 scans around center for dense profiles
                let scan_center = (scan_start + scan_stop) / 2;
                let narrow_half = 20u16;
                let narrow_start = scan_center.saturating_sub(narrow_half);
                let narrow_stop = (scan_center + narrow_half).min(scan_stop);
                (narrow_start, narrow_stop)
            };
            let scan_profile_obs = DenseScanProfileObservation::new(
                dia_data,
                precursor.mz,
                cycle_start_idx,
                cycle_stop_idx,
                scan_start_corr,
                scan_stop_corr,
                mass_tolerance,
                &precursor.fragment_mz,
            );
            if let Some(obs) = scan_profile_obs {
                let corr = calculate_scan_correlation(&obs.scan_profile);
                (corr, corr) // template = fragment for timsTOF (all scans see all fragments)
            } else {
                (0.0, 0.0)
            }
        };

        // Create and return candidate feature
        Some(CandidateFeature::new(
            candidate.precursor_idx,
            candidate.rank,
            candidate.score,
            mean_correlation,
            median_correlation,
            correlation_std,
            intensity_correlation,
            num_fragments as f32,
            num_scans as f32,
            num_over_95 as f32,
            num_over_90 as f32,
            num_over_80 as f32,
            num_over_50 as f32,
            num_over_0 as f32,
            num_over_0_rank_0_5 as f32,
            num_over_0_rank_6_11 as f32,
            num_over_0_rank_12_17 as f32,
            num_over_0_rank_18_23 as f32,
            num_over_50_rank_0_5 as f32,
            num_over_50_rank_6_11 as f32,
            num_over_50_rank_12_17 as f32,
            num_over_50_rank_18_23 as f32,
            hyperscore_intensity_observation,
            hyperscore_intensity_library,
            hyperscore_inverse_mass_error,
            rt_observed,
            delta_rt,
            longest_b_series as f32,
            longest_y_series as f32,
            precursor.naa as f32,
            weighted_mass_error,
            log10_b_ion_intensity,
            log10_y_ion_intensity,
            fwhm_rt,
            idf_hyperscore,
            idf_xic_dot_product,
            log_idf_intensity_dot_product,
            median_profile_sum,
            median_profile_sum_filtered,
            num_profiles as f32,
            num_profiles_filtered as f32,
            num_over_0_top6_idf as f32,
            num_over_50_top6_idf as f32,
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
            weighted_mass_deviation_ms1,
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
        ))
    }
}
