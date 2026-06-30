use crate::constants::FragmentType;
use numpy::ndarray::{Array1, Array2};
use std::f32;

/// Filter out rows that contain only zeros
/// Returns a new Array2 with only non-zero rows
pub fn filter_non_zero(array: &Array2<f32>) -> Array2<f32> {
    let (rows, cols) = array.dim();

    // Find indices of rows that have at least one non-zero value
    let non_zero_rows: Vec<usize> = (0..rows)
        .filter(|&i| {
            let row = array.row(i);
            row.iter().any(|&val| val != 0.0)
        })
        .collect();

    if non_zero_rows.is_empty() {
        // Return empty array with same number of columns if all rows are zero
        Array2::zeros((0, cols))
    } else {
        // Create new array with only non-zero rows
        let mut filtered = Array2::zeros((non_zero_rows.len(), cols));
        for (new_idx, &old_idx) in non_zero_rows.iter().enumerate() {
            filtered.row_mut(new_idx).assign(&array.row(old_idx));
        }
        filtered
    }
}

/// Calculate the median along axis 0 (first axis) of a 2D array
/// Works with any input array - caller can filter using filter_non_zero if needed
/// Returns zeros for all columns if array has no rows
/// Similar to np.median(array, axis=0) in NumPy
pub fn median_axis_0(array: &Array2<f32>) -> Vec<f32> {
    let (rows, cols) = array.dim();

    // If no rows exist, return zeros
    if rows == 0 {
        return vec![0.0; cols];
    }

    let mut result = Vec::with_capacity(cols);

    for col in 0..cols {
        let mut column_values: Vec<f32> = Vec::with_capacity(rows);
        for row in 0..rows {
            column_values.push(array[[row, col]]);
        }

        // Sort the column values to find median
        column_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let median = if rows % 2 == 0 {
            // Even number of elements: average of two middle values
            let mid = rows / 2;
            (column_values[mid - 1] + column_values[mid]) / 2.0
        } else {
            // Odd number of elements: middle value
            column_values[rows / 2]
        };

        result.push(median);
    }

    result
}

/// Calculate normalized intensity profiles from dense array.
/// Similar to normalize_profiles in Python
pub fn normalize_profiles(intensity_slice: &Array2<f32>, center_dilations: usize) -> Array2<f32> {
    let (rows, cols) = intensity_slice.dim();
    let center_idx = cols / 2;

    // Calculate mean center intensity for each row
    let mut center_intensity = Vec::with_capacity(rows);

    for i in 0..rows {
        let start_idx = center_idx.saturating_sub(center_dilations);
        let end_idx = std::cmp::min(center_idx + center_dilations + 1, cols);

        let mut sum = 0.0;
        let mut count = 0;

        for j in start_idx..end_idx {
            sum += intensity_slice[[i, j]];
            count += 1;
        }

        let mean_intensity = if count > 0 { sum / count as f32 } else { 0.0 };
        center_intensity.push(mean_intensity);
    }

    // Create normalized output array, initialized to zeros
    let mut normalized = Array2::zeros((rows, cols));

    // Only normalize profiles where center intensity > 0
    for i in 0..rows {
        if center_intensity[i] > 0.0 {
            for j in 0..cols {
                normalized[[i, j]] = intensity_slice[[i, j]] / center_intensity[i];
            }
        }
    }

    normalized
}

/// Calculate correlation between median profile and each row of dense_xic
/// Returns zero where no safe correlation can be calculated
pub fn correlation_axis_0(median_profile: &[f32], dense_xic: &Array2<f32>) -> Vec<f32> {
    let (rows, _cols) = dense_xic.dim();
    let mut correlations = Vec::with_capacity(rows);

    for row in 0..rows {
        let row_data: Vec<f32> = dense_xic.row(row).to_vec();
        let correlation = calculate_correlation_safe(median_profile, &row_data);
        correlations.push(correlation);
    }

    correlations
}

/// Calculate correlation between two arrays safely
/// Returns 0.0 if correlation cannot be calculated safely
pub fn calculate_correlation_safe(x: &[f32], y: &[f32]) -> f32 {
    if x.len() != y.len() || x.is_empty() {
        return 0.0;
    }

    // Check for all zeros or constant values
    let x_sum: f32 = x.iter().sum();
    let y_sum: f32 = y.iter().sum();

    if x_sum == 0.0 || y_sum == 0.0 {
        return 0.0;
    }

    // Check for constant values (zero variance)
    let x_mean = x_sum / x.len() as f32;
    let y_mean = y_sum / y.len() as f32;

    let mut x_variance = 0.0;
    let mut y_variance = 0.0;
    let mut covariance = 0.0;

    for i in 0..x.len() {
        let x_diff = x[i] - x_mean;
        let y_diff = y[i] - y_mean;

        x_variance += x_diff * x_diff;
        y_variance += y_diff * y_diff;
        covariance += x_diff * y_diff;
    }

    // Check for zero variance (constant values)
    if x_variance == 0.0 || y_variance == 0.0 {
        return 0.0;
    }

    // Calculate correlation coefficient
    let correlation = covariance / (f32::sqrt(x_variance) * f32::sqrt(y_variance));

    // Check for NaN or infinite values
    if correlation.is_nan() || correlation.is_infinite() {
        panic!("correlation.is_nan() || correlation.is_infinite()");
    }

    // Clamp to valid range [-1, 1]
    correlation.clamp(-1.0, 1.0)
}

/// Calculate correlation between two f32 slices
/// Returns 0.0 if correlation cannot be calculated safely
pub fn correlation(x: &[f32], y: &[f32]) -> f32 {
    calculate_correlation_safe(x, y)
}

/// Calculate hyperscore with optional per-fragment weights
///
/// hyperscore = log(Nb! * Ny! * sum(Ib,i * w_i) * sum(Iy,i * w_i))
/// where:
/// - Nb = number of matched b-ions
/// - Ny = number of matched y-ions
/// - Ib,i = intensities of matched b-ions
/// - Iy,i = intensities of matched y-ions
/// - w_i = optional weight for each fragment (if None, uses 1.0)
///
/// Fragment types are encoded as ASCII values:
/// - b-ion = 98 (ASCII 'b')
/// - y-ion = 121 (ASCII 'y')
///   (other fragment types exist but are not used in hyperscore)
pub fn calculate_hyperscore_weighted(
    fragment_types: &[u8],
    fragment_intensities: &[f32],
    matched_mask: &[bool],
    weights: Option<&[f32]>,
) -> f32 {
    if fragment_types.len() != fragment_intensities.len()
        || fragment_types.len() != matched_mask.len()
    {
        return 0.0;
    }

    if let Some(w) = weights {
        if w.len() != fragment_types.len() {
            return 0.0;
        }
    }

    let mut n_b = 0u32;
    let mut n_y = 0u32;
    let mut weighted_sum_b = 0.0f32;
    let mut weighted_sum_y = 0.0f32;

    for i in 0..fragment_types.len() {
        if !matched_mask[i] || fragment_intensities[i] == 0.0 {
            continue;
        }

        let weight = weights.map(|w| w[i]).unwrap_or(1.0);
        let weighted_intensity = fragment_intensities[i] * weight;

        match fragment_types[i] {
            FragmentType::B => {
                // b-ion
                n_b += 1;
                weighted_sum_b += weighted_intensity;
            }
            FragmentType::Y => {
                // y-ion
                n_y += 1;
                weighted_sum_y += weighted_intensity;
            }
            _ => {
                // Other fragment types not used in hyperscore
            }
        }
    }

    if n_b == 0 && n_y == 0 {
        return 0.0;
    }

    // Calculate factorial using gamma function: n! = Γ(n+1)
    let factorial_b = if n_b > 0 {
        gamma_ln(n_b as f32 + 1.0)
    } else {
        0.0
    };
    let factorial_y = if n_y > 0 {
        gamma_ln(n_y as f32 + 1.0)
    } else {
        0.0
    };

    // Calculate hyperscore: log(Nb! * Ny! * weighted_sum_b * weighted_sum_y)
    // Don't use .max(0.0) on ln() as it can make valid small values become 0
    let ln_sum_b = if weighted_sum_b > 0.0 {
        weighted_sum_b.ln()
    } else {
        0.0
    };
    let ln_sum_y = if weighted_sum_y > 0.0 {
        weighted_sum_y.ln()
    } else {
        0.0
    };

    let hyperscore = factorial_b + factorial_y + ln_sum_b + ln_sum_y;

    if hyperscore.is_finite() {
        hyperscore
    } else {
        0.0
    }
}

/// Calculate standard hyperscore similar to X! Tandem and MSFragger
///
/// This is a wrapper around calculate_hyperscore_weighted with no weights
pub fn calculate_hyperscore(
    fragment_types: &[u8],
    fragment_intensities: &[f32],
    matched_mask: &[bool],
) -> f32 {
    calculate_hyperscore_weighted(fragment_types, fragment_intensities, matched_mask, None)
}

/// Natural logarithm of gamma function using Stirling's approximation
/// For factorial calculation: ln(n!) = ln(Γ(n+1))
/// Always uses approximation as requested, except for special cases
fn gamma_ln(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }

    if (x - 1.0).abs() < 1e-6 {
        return 0.0; // ln(Γ(1)) = ln(0!) = ln(1) = 0
    }

    if (x - 2.0).abs() < 1e-6 {
        return 0.0; // ln(Γ(2)) = ln(1!) = ln(1) = 0
    }

    // Stirling's approximation: ln(Γ(x)) ≈ (x-0.5)*ln(x) - x + 0.5*ln(2π)
    let ln_2pi = 1.837_877_f32;
    (x - 0.5) * x.ln() - x + 0.5 * ln_2pi
}

/// Calculate longest continuous b and y ion series scores
/// Returns (longest_b_series, longest_y_series) based on fragment_number values
/// Handles fragment numbers in any order by sorting internally
pub fn calculate_longest_ion_series(
    fragment_types: &[u8],
    fragment_numbers: &[u8],
    matched_mask: &[bool],
) -> (u8, u8) {
    if fragment_types.len() != matched_mask.len() || fragment_types.len() != fragment_numbers.len()
    {
        return (0, 0);
    }

    // Collect matched b and y ions with their fragment numbers
    let mut b_ions: Vec<u8> = Vec::new();
    let mut y_ions: Vec<u8> = Vec::new();

    for i in 0..fragment_types.len() {
        if matched_mask[i] {
            match fragment_types[i] {
                FragmentType::B => b_ions.push(fragment_numbers[i]),
                FragmentType::Y => y_ions.push(fragment_numbers[i]),
                _ => {}
            }
        }
    }

    // Helper function to find longest continuous sequence
    let find_longest_sequence = |mut ions: Vec<u8>| -> u8 {
        if ions.is_empty() {
            return 0;
        }

        ions.sort_unstable();

        let mut max_length = 1u8;
        let mut current_length = 1u8;

        for i in 1..ions.len() {
            if ions[i] == ions[i - 1] + 1 {
                current_length += 1;
                max_length = max_length.max(current_length);
            } else {
                current_length = 1;
            }
        }

        max_length
    };

    let longest_b = find_longest_sequence(b_ions);
    let longest_y = find_longest_sequence(y_ions);

    (longest_b, longest_y)
}

/// Calculate hyperscore with inverse mass error weighting
///
/// Similar to standard hyperscore but weights each matched fragment by 1/(|mass_error| + 0.1)
/// Excludes fragments with zero observed intensity (sum across all cycles)
///
/// hyperscore = log(Nb! * Ny! * sum(Ib,i * w_i) * sum(Iy,i * w_i))
/// where w_i = 1/(|mass_error_i| + 0.1)
pub fn calculate_hyperscore_inverse_mass_error(
    fragment_types: &[u8],
    fragment_intensities: &[f32], // Observed intensities (sum across cycles)
    matched_mask: &[bool],
    mass_errors: &[f32], // Mass errors in ppm
) -> f32 {
    if fragment_types.len() != mass_errors.len() {
        return 0.0;
    }

    // Calculate inverse mass error weights: 1/(|mass_error| + 0.1)
    let weights: Vec<f32> = mass_errors
        .iter()
        .map(|&error| 1.0 / (error.abs() + 0.1))
        .collect();

    calculate_hyperscore_weighted(
        fragment_types,
        fragment_intensities,
        matched_mask,
        Some(&weights),
    )
}

/// Calculate total intensity for a specific ion series
///
/// Sums all observed intensities for fragments of the specified type
/// that have a matched intensity (intensity > 0 and matched_mask = true)
pub fn intensity_ion_series(
    fragment_types: &[u8],
    fragment_intensities: &[f32],
    matched_mask: &[bool],
    target_fragment_type: u8,
) -> f32 {
    let n_fragments = fragment_types.len();
    if n_fragments != fragment_intensities.len() || n_fragments != matched_mask.len() {
        return 0.0;
    }

    let mut total_intensity = 0.0;

    for i in 0..n_fragments {
        if matched_mask[i]
            && fragment_intensities[i] > 0.0
            && fragment_types[i] == target_fragment_type
        {
            total_intensity += fragment_intensities[i];
        }
    }

    total_intensity
}

/// Calculate dot product between two slices of equal length
///
/// Returns the sum of element-wise products: sum(a_i * b_i)
/// Returns 0.0 if slices have different lengths or are empty
pub fn calculate_dot_product(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Cosine similarity between two equal-length slices.
///
/// Equivalent to Python's `cosine_similarity_a1` in `features_utils.py`:
///   dot(a, b) / (norm(a) * norm(b) + 1e-4)
///
/// Returns 0.0 for zero-length inputs or zero-norm vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|&x| x * x).sum::<f32>().sqrt();
    dot / (norm_a * norm_b + 1e-4)
}

/// Calculate reference-spectrum cosine features from the dense XIC.
///
/// For each fragment, the "reference" is the library intensity scalar —
/// a flat profile of height `lib_intensity[i]` across all cycles.  The
/// cosine between this reference and the observed XIC profile of the same
/// fragment reduces to:
///
///   cosine_i = lib_intensity[i] * xic_sum_i /
///              (lib_intensity[i] * norm(xic_row_i) + 1e-4)
///            = xic_sum_i / (norm(xic_row_i) + 1e-4 / lib_intensity[i])
///
/// In practice we just use the per-fragment `cosine_similarity(repeated_lib, xic_row)`
/// which is equivalent and matches the Python implementation.
///
/// Returns `(mean_cosine, top3_cosine)` where `top3_cosine` is the average
/// cosine of the 3 fragments with the highest library intensity.
pub fn calculate_reference_frame_cosines(
    dense_xic: &Array2<f32>,
    lib_intensity: &[f32],
) -> (f32, f32) {
    let n_frags = dense_xic.nrows();
    if n_frags == 0 || lib_intensity.len() != n_frags {
        return (0.0, 0.0);
    }

    let n_cycles = dense_xic.ncols();

    let mut cosines = Vec::with_capacity(n_frags);
    for f in 0..n_frags {
        let xic_row: Vec<f32> = dense_xic.row(f).to_vec();
        // Reference = library intensity broadcast as a flat profile
        let reference: Vec<f32> = vec![lib_intensity[f]; n_cycles];
        cosines.push(cosine_similarity(&reference, &xic_row));
    }

    let mean_cosine = if !cosines.is_empty() {
        cosines.iter().sum::<f32>() / cosines.len() as f32
    } else {
        0.0
    };

    // top-3 by library intensity
    let mut ranked: Vec<usize> = (0..n_frags).collect();
    ranked.sort_unstable_by(|&a, &b| {
        lib_intensity[b]
            .partial_cmp(&lib_intensity[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top3: Vec<f32> = ranked.iter().take(3).map(|&i| cosines[i]).collect();
    let top3_cosine = if !top3.is_empty() {
        top3.iter().sum::<f32>() / top3.len() as f32
    } else {
        0.0
    };

    (mean_cosine, top3_cosine)
}

/// Calculate the observed mobility (1/K0) from a scan window.
///
/// Returns the midpoint of the search window in 1/K0 units as a proxy for
/// the observed mobility.  For the single-scan-band implementation the
/// intensity-weighted centroid is not available (intensities are summed across
/// scans), so we use the band centre.
///
/// `scan_start` and `scan_stop` are indices into `mobility_values`.
/// Returns `0.0` when `mobility_values` is empty or the scan window is the
/// "all scans" sentinel (`scan_stop == 0`).
pub fn calculate_mobility_observed(
    mobility_values: &[f32],
    scan_start: usize,
    scan_stop: usize,
) -> f32 {
    if mobility_values.is_empty() || scan_stop == 0 || scan_start >= mobility_values.len() {
        return 0.0;
    }
    // mobility_values is in descending order; midpoint scan index:
    let mid = (scan_start + scan_stop.min(mobility_values.len()).saturating_sub(1)) / 2;
    mobility_values.get(mid).copied().unwrap_or(0.0)
}

/// Calculate the width of the scan band in 1/K0 units.
///
/// `mobility_values` is in **descending** order so `[scan_start]` is the
/// **higher** mobility and `[scan_stop-1]` is the **lower** mobility.
/// The width is therefore `mobility_values[scan_start] - mobility_values[scan_stop-1]`.
///
/// Returns `0.0` for non-mobility instruments or when the window is empty.
pub fn calculate_mobility_fwhm(
    mobility_values: &[f32],
    scan_start: usize,
    scan_stop: usize,
) -> f32 {
    if mobility_values.is_empty() || scan_stop == 0 || scan_start >= scan_stop {
        return 0.0;
    }
    let hi_idx = scan_start.min(mobility_values.len().saturating_sub(1));
    let lo_idx = scan_stop.saturating_sub(1).min(mobility_values.len().saturating_sub(1));
    // mobility_values is DESCENDING: [hi_idx] is the high-mobility end (large 1/K0),
    // [lo_idx] is the low-mobility end (small 1/K0).  hi_idx <= lo_idx is the normal
    // case for a valid band (scan_start < scan_stop).
    if hi_idx <= lo_idx {
        (mobility_values[hi_idx] - mobility_values[lo_idx]).abs()
    } else {
        0.0
    }
}
///
/// Finds the maximum peak in the XIC slice and calculates the FWHM by finding points
/// where the intensity is half of the maximum. The slice should be centered at the maximum
/// and have an odd number of elements.
///
/// Parameters:
/// - xic_profile: Intensity profile (median profile across fragments)
/// - cycle_start_idx: Starting cycle index in the RT array
/// - cycle_stop_idx: Ending cycle index in the RT array (exclusive)
/// - rt_values: Array of retention time values
///
/// Returns:
/// - FWHM in retention time units, or 0.0 if cannot be calculated
pub fn calculate_fwhm_rt(
    xic_profile: &[f32],
    cycle_start_idx: usize,
    rt_values: &Array1<f32>,
) -> f32 {
    if xic_profile.is_empty() {
        return 0.0;
    }

    let half_size = xic_profile.len() / 2;
    let center_intensity = xic_profile[half_size];

    for i in 0..half_size {
        let mean_intensity = (xic_profile[half_size - i] + xic_profile[half_size + i]) / 2.0;

        if mean_intensity <= center_intensity / 2.0 {
            let left_rt = rt_values[cycle_start_idx + half_size - i];
            let right_rt = rt_values[cycle_start_idx + half_size + i];
            return right_rt - left_rt;
        }
    }

    0.0
}

/// Mean correlation of the top-K fragments by library intensity.
///
/// Sorts fragment indices by descending library intensity, takes the top-K,
/// and returns the mean of their correlations.
/// Returns 0.0 when inputs are empty or mismatched.
pub fn calculate_top_k_correlation(
    correlations: &[f32],
    fragment_intensity: &[f32],
    k: usize,
) -> f32 {
    if correlations.is_empty()
        || fragment_intensity.is_empty()
        || correlations.len() != fragment_intensity.len()
    {
        return 0.0;
    }

    // Sort indices by descending library intensity
    let mut indices: Vec<usize> = (0..fragment_intensity.len()).collect();
    indices.sort_unstable_by(|&a, &b| {
        fragment_intensity[b]
            .partial_cmp(&fragment_intensity[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let top_k: Vec<f32> = indices.iter().take(k).map(|&i| correlations[i]).collect();

    if top_k.is_empty() {
        0.0
    } else {
        top_k.iter().sum::<f32>() / top_k.len() as f32
    }
}

/// Mean correlation of the top-K fragments of a given type, plus count of
/// fragments of that type with correlation > 0.
///
/// Filters fragments to those matching `target_type`, sorts by descending
/// library intensity, takes the top-K correlations, and returns:
///   (mean_top_k_correlation, count_with_positive_correlation)
///
/// Returns (0.0, 0.0) when no fragments of the target type exist.
pub fn calculate_top_k_ion_type_correlation(
    correlations: &[f32],
    fragment_intensity: &[f32],
    fragment_type: &[u8],
    target_type: u8,
    k: usize,
) -> (f32, f32) {
    let n = correlations.len();
    if n == 0 || fragment_intensity.len() != n || fragment_type.len() != n {
        return (0.0, 0.0);
    }

    // Collect indices that match the target fragment type
    let mut type_indices: Vec<usize> = (0..n)
        .filter(|&i| fragment_type[i] == target_type)
        .collect();

    if type_indices.is_empty() {
        return (0.0, 0.0);
    }

    // Count fragments of this type with correlation > 0
    let n_positive = type_indices
        .iter()
        .filter(|&&i| correlations[i] > 0.0)
        .count() as f32;

    // Sort by descending library intensity
    type_indices.sort_unstable_by(|&a, &b| {
        fragment_intensity[b]
            .partial_cmp(&fragment_intensity[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Take top-K and compute mean correlation
    let top_k: Vec<f32> = type_indices
        .iter()
        .take(k)
        .map(|&i| correlations[i])
        .collect();

    let mean_corr = if top_k.is_empty() {
        0.0
    } else {
        top_k.iter().sum::<f32>() / top_k.len() as f32
    };

    (mean_corr, n_positive)
}

/// Offset of the argmax from the center of the median XIC profile.
///
/// Returns `argmax(profile) - len(profile) / 2` as a float.
/// This captures whether the peak is shifted left or right from the
/// expected centre of the extraction window (in cycle units).
/// Returns 0.0 for empty profiles.
pub fn calculate_delta_frame_peak(median_profile: &[f32]) -> f32 {
    if median_profile.is_empty() {
        return 0.0;
    }

    let argmax = median_profile
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    let center = median_profile.len() / 2;
    argmax as f32 - center as f32
}

// ── Scan Correlation Helpers ─────────────────────────────────────────────────

/// Mean Pearson correlation of fragment scan profiles with the median profile.
///
/// For each fragment:
///   1. Normalize the scan profile (divide by row sum) so all fragments are on
///      the same scale.
///   2. Compute the element-wise median across fragments to produce a "template"
///      scan profile.
///   3. Compute Pearson r of each fragment vs the template.
///   4. Return the mean correlation across fragments.
///
/// Returns 0.0 when n_frags < 2 or n_scans < 2 or all profiles are zero.
pub fn calculate_scan_correlation(scan_profile: &Array2<f32>) -> f32 {
    let (n_frags, n_scans) = scan_profile.dim();
    if n_frags < 2 || n_scans < 2 {
        return 0.0;
    }

    // Normalize each row by its sum (skip zero-sum rows)
    let mut normalized = Array2::<f32>::zeros((n_frags, n_scans));
    let mut active_rows: Vec<usize> = Vec::with_capacity(n_frags);

    for f in 0..n_frags {
        let row_sum: f32 = scan_profile.row(f).sum();
        if row_sum > 0.0 {
            for s in 0..n_scans {
                normalized[[f, s]] = scan_profile[[f, s]] / row_sum;
            }
            active_rows.push(f);
        }
    }

    if active_rows.len() < 2 {
        return 0.0;
    }

    // Compute median scan profile across active fragments
    let mut template = vec![0.0f32; n_scans];
    let mut col_buf = Vec::with_capacity(active_rows.len());

    for s in 0..n_scans {
        col_buf.clear();
        for &f in &active_rows {
            col_buf.push(normalized[[f, s]]);
        }
        col_buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = col_buf.len() / 2;
        template[s] = if col_buf.len() % 2 == 0 {
            (col_buf[mid - 1] + col_buf[mid]) / 2.0
        } else {
            col_buf[mid]
        };
    }

    // Compute per-fragment Pearson r with template, return mean
    let mut sum_corr = 0.0f32;
    let mut count = 0u32;

    for &f in &active_rows {
        let row: Vec<f32> = normalized.row(f).to_vec();
        let r = calculate_correlation_safe(&template, &row);
        sum_corr += r;
        count += 1;
    }

    if count == 0 {
        0.0
    } else {
        sum_corr / count as f32
    }
}

// ── MS1 Isotope Envelope Helpers ─────────────────────────────────────────────

/// Compute isotope m/z values: mono + i * 1.0033548 / charge
pub fn compute_isotope_mz(precursor_mz: f32, charge: u8, n_isotopes: usize) -> Vec<f32> {
    let spacing = 1.003_354_8_f32 / charge.max(1) as f32;
    (0..n_isotopes)
        .map(|i| precursor_mz + i as f32 * spacing)
        .collect()
}

/// Pearson correlation coefficient between two f32 slices.
///
/// Returns 0.0 for slices shorter than 2 elements or with zero variance.
pub fn pearson_r(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    if n < 2 || y.len() != n {
        return 0.0;
    }
    let mx: f32 = x.iter().sum::<f32>() / n as f32;
    let my: f32 = y.iter().sum::<f32>() / n as f32;
    let mut cov = 0.0f32;
    let mut var_x = 0.0f32;
    let mut var_y = 0.0f32;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    let denom = (var_x * var_y).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}

/// Compute all 11 MS1 envelope features from extracted isotope data.
///
/// Returns a tuple of:
/// (mono_intensity, top_intensity, sum_intensity, weighted_intensity,
///  mono_height, top_height, sum_height, weighted_height,
///  isotope_intensity_correlation, isotope_height_correlation,
///  weighted_mass_deviation)
#[allow(clippy::type_complexity)]
pub fn compute_ms1_features(
    sum_intensity: &[f32],
    height: &[f32],
    observed_mz: &[f32],
    isotope_mz: &[f32],
    library_isotope_intensity: &[f32],
) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    let n = sum_intensity.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    // Find the top (most intense) isotope index by library intensity
    let top_idx = library_isotope_intensity
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Intensity features (from summed XIC)
    let mono = sum_intensity[0];
    let top = sum_intensity.get(top_idx).copied().unwrap_or(0.0);
    let sum: f32 = sum_intensity.iter().sum();
    let weighted: f32 = sum_intensity
        .iter()
        .zip(library_isotope_intensity)
        .map(|(s, l)| s * l)
        .sum();

    // Height features (max per-cycle)
    let mono_h = height[0];
    let top_h = height.get(top_idx).copied().unwrap_or(0.0);
    let sum_h: f32 = height.iter().sum();
    let weighted_h: f32 = height
        .iter()
        .zip(library_isotope_intensity)
        .map(|(h, l)| h * l)
        .sum();

    // Isotope correlations (Pearson r between library pattern and observed)
    let iso_int_corr = pearson_r(library_isotope_intensity, sum_intensity);
    let iso_height_corr = pearson_r(library_isotope_intensity, height);

    // Weighted mass deviation (ppm) — library-intensity-weighted mean of per-isotope ppm errors
    let lib_sum: f32 = library_isotope_intensity.iter().sum();
    let mass_dev: f32 = if lib_sum > 0.0 {
        let weighted_sum: f32 = observed_mz
            .iter()
            .zip(isotope_mz)
            .zip(library_isotope_intensity)
            .filter(|((obs, _), _)| **obs > 0.0)
            .map(|((obs, theo), lib_int)| ((obs - theo) / theo * 1e6) * lib_int)
            .sum();
        weighted_sum / lib_sum
    } else {
        0.0
    };

    (
        mono,
        top,
        sum,
        weighted,
        mono_h,
        top_h,
        sum_h,
        weighted_h,
        iso_int_corr,
        iso_height_corr,
        mass_dev,
    )
}

/// FWHM in cycles: count cycles where median_profile > 0.5 * max.
///
/// Returns the count as f32 (integer-like). Returns 0.0 for empty or all-zero profiles.
pub fn calculate_cycle_fwhm(median_profile: &[f32]) -> f32 {
    if median_profile.is_empty() {
        return 0.0;
    }
    let max_val = median_profile.iter().copied().fold(0.0f32, f32::max);
    if max_val <= 0.0 {
        return 0.0;
    }
    let threshold = 0.5 * max_val;
    median_profile.iter().filter(|&&v| v > threshold).count() as f32
}

/// Mean ppm mass error across fragments (or top-k subset by library intensity).
///
/// For each fragment, computes the mean ppm error across cycles where observed_mz > 0,
/// then averages across fragments. When `top_k` is Some(k), only the top-k fragments
/// by library intensity are considered.
///
/// Returns 0.0 when no valid observations exist.
pub fn calculate_mean_mass_error(
    dense_mz: &numpy::ndarray::Array2<f32>,
    fragment_mz_library: &[f32],
    top_k: Option<usize>,
    fragment_intensity: &[f32],
) -> f32 {
    let n_fragments = dense_mz.nrows();
    if n_fragments == 0 || fragment_mz_library.is_empty() {
        return 0.0;
    }

    // Determine which fragment indices to use
    let indices: Vec<usize> = if let Some(k) = top_k {
        // Sort fragment indices by library intensity descending, take top k
        let mut ranked: Vec<(usize, f32)> = fragment_intensity
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.iter().take(k).map(|(i, _)| *i).collect()
    } else {
        (0..n_fragments).collect()
    };

    let mut total_error = 0.0f32;
    let mut n_valid_fragments = 0u32;

    for &frag_idx in &indices {
        if frag_idx >= n_fragments || frag_idx >= fragment_mz_library.len() {
            continue;
        }
        let lib_mz = fragment_mz_library[frag_idx];
        if lib_mz <= 0.0 {
            continue;
        }
        let row = dense_mz.row(frag_idx);
        let mut frag_error_sum = 0.0f32;
        let mut n_cycles = 0u32;
        for &obs_mz in row.iter() {
            if obs_mz > 0.0 {
                let ppm = (obs_mz - lib_mz) / lib_mz * 1e6;
                frag_error_sum += ppm;
                n_cycles += 1;
            }
        }
        if n_cycles > 0 {
            total_error += frag_error_sum / n_cycles as f32;
            n_valid_fragments += 1;
        }
    }

    if n_valid_fragments > 0 {
        total_error / n_valid_fragments as f32
    } else {
        0.0
    }
}
