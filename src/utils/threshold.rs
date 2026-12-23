//! Automatic thresholding algorithms
//!
//! Provides Otsu's method for computing optimal thresholds on bimodal histograms, MATLAB's
//! `graythresh`, STI Suite's GUI threshold, and the percentile threshold of the masking stage's
//! [`MaskThresholdMethod::Percentile`](crate::pipeline::MaskThresholdMethod::Percentile) step.

/// Otsu's method for automatic threshold selection
///
/// Finds the threshold that maximizes inter-class variance over a histogram spanning the data's
/// own range (all values, zeros included), and returns the upper edge of the last background bin,
/// so keeping the values above it keeps the foreground class Otsu's method chose. For MATLAB's
/// `graythresh` on double data, which does not rescale, see [`graythresh`].
///
/// # Arguments
/// * `data` - Input data (e.g. flattened 3D image)
/// * `num_bins` - Number of histogram bins (typically 256)
///
/// # Returns
/// The optimal threshold value
pub fn otsu_threshold(data: &[f64], num_bins: usize) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let min_val = data.iter().fold(f64::MAX, |a, &b| a.min(b));
    let max_val = data.iter().fold(f64::MIN, |a, &b| a.max(b));

    if (max_val - min_val).abs() < 1e-10 {
        return min_val;
    }

    // Build histogram over full range including zeros
    let bin_width = (max_val - min_val) / num_bins as f64;
    let mut histogram = vec![0usize; num_bins];

    for &v in data {
        let bin = ((v - min_val) / bin_width).floor() as usize;
        let bin = bin.min(num_bins - 1);
        histogram[bin] += 1;
    }

    let total_pixels = data.len() as f64;

    // Compute cumulative sums
    let mut sum_total = 0.0;
    for (i, &count) in histogram.iter().enumerate() {
        sum_total += i as f64 * count as f64;
    }

    let mut sum_background = 0.0;
    let mut weight_background = 0.0;
    let mut max_variance = 0.0;
    let mut optimal_threshold_bin = 0;

    for (t, &count) in histogram.iter().enumerate() {
        weight_background += count as f64;
        if weight_background == 0.0 {
            continue;
        }

        let weight_foreground = total_pixels - weight_background;
        if weight_foreground == 0.0 {
            break;
        }

        sum_background += t as f64 * count as f64;

        let mean_background = sum_background / weight_background;
        let mean_foreground = (sum_total - sum_background) / weight_foreground;

        // Inter-class variance
        let variance = weight_background * weight_foreground
            * (mean_background - mean_foreground).powi(2);

        if variance > max_variance {
            max_variance = variance;
            optimal_threshold_bin = t;
        }
    }

    // Bins 0..=t are the background class, so the threshold is the upper edge of bin t: callers
    // keep values above it, and the background bin's voxels must not be among them.
    min_val + (optimal_threshold_bin + 1) as f64 * bin_width
}

/// MATLAB's `graythresh` on double data: Otsu's threshold, in [0, 1].
///
/// As `graythresh` does, the data are converted with `im2uint8` (clipped to [0, 1], scaled by
/// 255 and rounded; NaN becomes 0), not rescaled to their own range, and Otsu's method runs on
/// the 256-bin histogram of every value (`otsuthresh`: ties take the mean of the maximising bins;
/// a non-finite maximum gives 0).
pub fn graythresh(data: &[f64]) -> f64 {
    let mut counts = [0f64; 256];
    for &v in data {
        let q = if v.is_nan() { 0.0 } else { (v.clamp(0.0, 1.0) * 255.0).round() };
        counts[q as usize] += 1.0;
    }
    let total: f64 = counts.iter().sum();
    if total == 0.0 {
        return 0.0;
    }
    let (mut omega, mut mu) = ([0f64; 256], [0f64; 256]);
    let (mut o, mut m) = (0.0, 0.0);
    for i in 0..256 {
        let p = counts[i] / total;
        o += p;
        m += p * (i + 1) as f64;
        omega[i] = o;
        mu[i] = m;
    }
    let mu_t = mu[255];
    let sigma: Vec<f64> = (0..256)
        .map(|i| (mu_t * omega[i] - mu[i]).powi(2) / (omega[i] * (1.0 - omega[i])))
        .collect();
    let max = sigma.iter().copied().filter(|v| !v.is_nan()).fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return 0.0;
    }
    let idx: Vec<f64> = (0..256).filter(|&i| sigma[i] == max).map(|i| (i + 1) as f64).collect();
    let idx = idx.iter().sum::<f64>() / idx.len() as f64;
    (idx - 1.0) / 255.0
}

/// The masking stage's percentile threshold: the value at rank `⌊n · percent / 100⌋` (0-based)
/// among the `n` positive finite values of `data`, sorted ascending, with no interpolation.
///
/// This is the threshold of [`MaskThresholdMethod::Percentile`](crate::pipeline::MaskThresholdMethod::Percentile),
/// which keeps voxels strictly above it. Zero, negative and non-finite values are left out, so
/// the background of a magnitude or quality image does not pull the percentile down. A
/// `percent` at or above 100 gives the largest positive value, one at or below 0 (or NaN) the
/// smallest; with no positive values the threshold is 0.
pub fn percentile_threshold(data: &[f64], percent: f64) -> f64 {
    percentile_thresholds(data, &[percent])[0]
}

/// [`percentile_threshold`] at each of `percents`, sorting `data` once.
pub fn percentile_thresholds(data: &[f64], percents: &[f64]) -> Vec<f64> {
    let mut sorted: Vec<f64> = data.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    sorted.sort_by(f64::total_cmp);
    percents
        .iter()
        .map(|&percent| match sorted.len() {
            0 => 0.0,
            // `as usize` saturates: a negative or NaN rank is 0.
            n => sorted[((n as f64 * (percent / 100.0)) as usize).min(n - 1)],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_threshold_takes_the_positive_value_at_the_floor_rank() {
        // Positive finite values 1..=9 (zero, negatives, NaN and infinity left out).
        let mut data: Vec<f64> = (1..=9).rev().map(f64::from).collect();
        data.extend([0.0, -5.0, f64::NAN, f64::INFINITY]);
        // ⌊9 · 0.5⌋ = 4 → 5; ⌊9 · 0.75⌋ = 6 → 7; the ends clamp.
        assert_eq!(percentile_thresholds(&data, &[50.0, 75.0, 0.0, 100.0, 150.0, -1.0]),
                   vec![5.0, 7.0, 1.0, 9.0, 9.0, 1.0]);
        assert_eq!(percentile_threshold(&data, 50.0), 5.0);
        assert_eq!(percentile_threshold(&[0.0, -1.0], 50.0), 0.0);
    }

    #[test]
    fn graythresh_matches_matlab() {
        // MATLAB R2023b graythresh on the same vectors.
        let a = [0.0, 0.0, 0.0, 0.1, 0.2, 0.8, 0.9, 0.95, 1.2, -0.1, f64::NAN, 0.5, 0.51];
        assert!((graythresh(&a) - 0.349019607843137).abs() < 1e-14);
        let b: Vec<f64> = std::iter::repeat_n(0.0, 1000)
            .chain((1..=50).map(|i| 0.02 * i as f64))
            .chain((1..=30).map(|i| 0.6 + 0.003 * i as f64))
            .collect();
        assert!((graythresh(&b) - 0.329411764705882).abs() < 1e-14);
        assert_eq!(graythresh(&[0.3; 10]), 0.0);
        // A tie across bins 1..254 takes their mean.
        assert!((graythresh(&[0.004, 0.005, 0.006, 0.996]) - 0.5).abs() < 1e-14);
    }

    #[test]
    fn test_otsu_threshold_bimodal() {
        // Bimodal distribution with spread around two clusters
        let mut data = Vec::new();
        for i in 0..100 {
            data.push(0.1 + 0.2 * (i as f64 / 100.0)); // 0.1 to 0.3
        }
        for i in 0..100 {
            data.push(0.7 + 0.2 * (i as f64 / 100.0)); // 0.7 to 0.9
        }

        let threshold = otsu_threshold(&data, 256);
        assert!(threshold > 0.2 && threshold < 0.8,
            "Threshold {} should be between the two clusters", threshold);
    }

    /// Otsu's background class is bins 0..=t, so every value in bin t must be at or below the
    /// threshold. Bins are 0.25 wide here; 0.1 shares bin 0 with the minimum.
    #[test]
    fn otsu_threshold_puts_the_whole_background_bin_below_it() {
        let mut data = vec![0.0, 1.0];
        data.extend([0.1; 10]);
        data.extend([0.9; 10]);
        let t = otsu_threshold(&data, 4);
        assert_eq!(t, 0.25);
        assert_eq!(data.iter().filter(|&&v| v > t).count(), 11);
    }

    #[test]
    fn test_otsu_threshold_empty() {
        assert_eq!(otsu_threshold(&[], 256), 0.0);
    }

    #[test]
    fn test_otsu_threshold_constant() {
        let data = vec![5.0; 100];
        assert_eq!(otsu_threshold(&data, 256), 5.0);
    }
}

/// STI Suite 3.0 QSM_GUI's "Thresholding" mask, before its component and hole steps: the
/// magnitude above the level its `thresh_tool` starts at, which the GUI keeps unless the user
/// drags it. `None` when the middle slice is all zero (no level).
///
/// Read off in licensed MATLAB R2023b (2026-11-11) by driving the GUI headless with every call
/// logged (QSM-CI#421 STI probe; `thresh_tool.m` is source, the GUI's `mythresh` is P-code). On
/// the QSM-CI in-vivo s005001 Prisma scan the level (40.156864) and the mask (1,569,188 voxels)
/// are reproduced exactly:
/// 1. The GUI hands `thresh_tool` the middle axial slice of `input` (the last echo's magnitude:
///    the GUI's `Mag` is the last volume loaded), scaled so its maximum is 256, in single
///    precision. The middle slice was z = 64 (1-based) of 128; for an odd slice count the GUI's
///    choice was not probed and `ceil(nz/2)` (MATLAB `round(nz/2)`) is assumed.
/// 2. `thresh_tool` (lines 15-36, 84-89, 143): `im = round(S/max(S)*512)`, `lo`/`hi` its limits,
///    [`graythresh`]`((im - lo)/(hi - lo))`, `my_level = level·(hi-lo) + lo`, returned as
///    `my_level/512·max(S)`.
/// 3. The mask is `input/max(slice)·256 > level` over the whole volume, in single precision.
pub fn sti_gui_threshold(input: &[f64], dims: (usize, usize, usize)) -> Option<Vec<u8>> {
    let (nx, ny, nz) = dims;
    if nz == 0 || input.len() != nx * ny * nz {
        return None;
    }
    let z = nz.div_ceil(2) - 1;
    let slice = &input[z * nx * ny..(z + 1) * nx * ny];
    let slice_max = slice.iter().map(|&v| v as f32).fold(f32::NEG_INFINITY, f32::max);
    if slice_max.is_nan() || slice_max <= 0.0 {
        return None;
    }
    let scaled = |v: f64| (v as f32) / slice_max * 256.0;
    // thresh_tool: max_colors = max(S) = 256; im = round(S/max_colors*512).
    let max_colors = slice.iter().map(|&v| scaled(v)).fold(f32::NEG_INFINITY, f32::max);
    let im: Vec<f32> = slice.iter().map(|&v| (scaled(v) / max_colors * 512.0).round()).collect();
    let lo = im.iter().copied().fold(f32::INFINITY, f32::min) as f64;
    let hi = im.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    // graythresh (im2uint8, 256-bin Otsu) on the image normalised to its limits.
    let norm: Vec<f64> = im.iter().map(|&v| if hi > lo { (v as f64 - lo) / (hi - lo) } else { 0.0 }).collect();
    let level = graythresh(&norm);
    let my_level = level * (hi - lo) + lo;
    // levelUpdated = level/512*max_colors: a double times a single is single in MATLAB.
    let level_256 = ((my_level / 512.0) as f32) * max_colors;
    Some(input.iter().map(|&v| u8::from(scaled(v) > level_256)).collect())
}

#[cfg(test)]
mod sti_gui_tests {
    use super::sti_gui_threshold;

    /// The level is Otsu's on the middle slice, scaled to that slice's maximum, and applies to the
    /// whole volume: a two-level slice splits between its levels, and a voxel elsewhere is in
    /// the mask exactly when it is above the same level.
    #[test]
    fn thresholds_the_volume_at_the_middle_slices_level() {
        let (nx, ny, nz) = (4, 4, 3);
        let mut v = vec![0.0; nx * ny * nz];
        // Middle slice (z = 1): half at 10, half at 100.
        for i in 0..nx * ny {
            v[nx * ny + i] = if i < 8 { 10.0 } else { 100.0 };
        }
        // Other slices: values either side of the level, and above the slice's maximum. Otsu's
        // maxima span every bin between the two levels, so the level is their mean bin, 54.8 here.
        v[0] = 60.0;
        v[1] = 5.0;
        v[2 * nx * ny] = 300.0;
        let m = sti_gui_threshold(&v, (nx, ny, nz)).unwrap();
        assert_eq!(&m[nx * ny..2 * nx * ny], &[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1][..]);
        assert_eq!((m[0], m[1], m[2 * nx * ny]), (1, 0, 1));
        assert!(sti_gui_threshold(&vec![0.0; nx * ny * nz], (nx, ny, nz)).is_none());
    }
}
