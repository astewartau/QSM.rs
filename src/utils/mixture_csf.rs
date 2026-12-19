//! UK Biobank's CSF reference value: a three-component mixture model of the susceptibility in the
//! ventricles.
//!
//! A port of `Mix_Mod_IDPs_CSF.py` l. 20-48 and the method-of-moments fit it calls
//! (`Python_Scripts/One_Dim_Mix_Mod/alb_MM_functions.py` l. 10-135 and 154-197, through
//! `Mixture_Model_1Dim.py` l. 11-15), UK Biobank pipeline v1.5
//! (<https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5> at 0e39a7f,
//! `bb_QSM_pipeline/`). UK Biobank's released susceptibility map (`QSM_CSFref`) is its map minus
//! this value (`bb_QSM_IDPs` l. 74-88). The mixture-model code is Alberto Llera's.
//!
//! QSM.rs's own referencing ([`apply_reference`](crate::pipeline::apply_reference)) is over the
//! whole mask. Referencing to a region (a segmentation's ventricles) is the host's: QSMxT measures
//! the reference value on the region and subtracts it (`qsmxt-engine` `referencing.rs`), and this
//! is the statistic it measures there for UK Biobank's reference, beside the region's mean and
//! median.
//!
//! # The algorithm
//!
//! On the region's values (UK Biobank: χ in ppb, warped to its T1 space, inside its ventricle mask
//! eroded by a 1 mm sphere, `bb_QSM_IDPs` l. 53-57):
//!
//! 1. The values that are not exactly 0 (`data = CSF[CSF != 0]`, l. 24-25), z-scored with their
//!    mean and population standard deviation (l. 27).
//! 2. A mixture of a Gaussian, an inverse gamma on the positive values and a mirrored inverse gamma
//!    on the negative ones (l. 31-32), fitted by EM with method-of-moments updates
//!    (`Mix_Mod_MethodOfMoments`), from means 0, 5, −5, variances 1, 2, 2 and weights ⅓ each
//!    (l. 33-35), for at most 300 iterations past the first, until the expected log-likelihood
//!    changes by less than 1e-8 relative (l. 37-38; `alb_MM_functions.py` l. 23-32).
//!    - E-step (l. 81-129): each component's density at each value (the inverse gammas' shape
//!      `a = μ²/σ² + 2` and scale `b = μ(μ²/σ² + 1)`, with σ² raised by 0.001 until `a ≤ 160`,
//!      l. 177-197; an inverse gamma is 0 at values below 1e-14, its mirror at values above
//!      −1e-14; non-finite densities 0), responsibilities, new weights, and the expected
//!      log-likelihood with infinite logarithms counted as 0.
//!    - M-step (l. 131-135): each component's mean and variance, weighted by its responsibilities.
//! 3. The CSF value is the Gaussian's mean, back in the input's units (l. 48).
//!
//! The value scales with the input, so it is in the units it is given (ppm or ppb).
//!
//! # Agreement with the reference
//!
//! Every step follows the reference line by line, sums included: numpy's `sum` is pairwise
//! ([`np_sum`]), and the elementary functions are [`portable_math`](super::portable_math) and
//! `libm`'s `tgamma` (CPython's `math.gamma` in the reference), so native and WASM agree to the
//! bit. Against `Mix_Mod_IDPs_CSF.py` itself, run on three synthetic float64 ROIs (a peak with heavy
//! tails, ppm-like values with zeros, a single Gaussian), the CSF value agrees to 1 ulp
//! (`tests/mixture_csf_ukb_parity.rs`, measured 2026-12-19); `tests` also checks the fit on data with
//! a known Gaussian part, its units and its handling of zeros.
//!
//! # Deviations
//!
//! - UK Biobank reads float32 χ from NIfTI, and numpy 1.x then computes the z-scoring and the
//!   M-step's squared deviations in single precision; here everything is double. Not copied, as
//!   rounding of the toolbox's own arithmetic is not.
//! - Where the reference would raise (`math.gamma` of a shape above 171 or at a non-positive
//!   integer, which its overflow guard keeps out in practice), the density here is not finite and
//!   counts as 0, as the reference counts its other non-finite densities.
//!
//! Reference: Wang C, et al. Phenotypic and genetic associations of quantitative magnetic
//! susceptibility in UK Biobank brain imaging. Nat Neurosci 2022;25:818-831,
//! doi:10.1038/s41593-022-01074-w.

use super::portable_math as pm;
use crate::error::InputError;

/// Starting means and variances of the three components, on the z-scored values
/// (`Mix_Mod_IDPs_CSF.py` l. 33: `init_params=[0,1,5,2,-5,2]`).
const INIT_MEANS: [f64; 3] = [0.0, 5.0, -5.0];
const INIT_VARIANCES: [f64; 3] = [1.0, 2.0, 2.0];
/// `maxits=300` (l. 37).
const MAX_ITERATIONS: usize = 300;
/// `tol=0.00000001` (l. 38), on the relative change of the expected log-likelihood.
const TOLERANCE: f64 = 1e-8;
/// Values below this have no density under the inverse gamma, above its negative none under the
/// mirrored one (`alb_MM_functions.py` l. 17-18).
const SIGN_EPS: f64 = 1e-14;
/// The inverse gammas' largest shape (`alb_MM_functions.py` l. 180), and the step their variance
/// is raised by to keep it (l. 181).
const MAX_SHAPE: f64 = 160.0;
const SHAPE_VAR_STEP: f64 = 0.001;

/// The fitted mixture and the CSF value it gives ([`mixture_csf`]).
#[derive(Clone, Debug, PartialEq)]
pub struct MixtureCsf {
    /// The CSF reference value, in the units of the values given: the Gaussian component's mean
    /// (`Model['mu1'][0]·std + mean`, `Mix_Mod_IDPs_CSF.py` l. 48).
    pub csf: f64,
    /// Means of the Gaussian, inverse-gamma and mirrored inverse-gamma components, on the
    /// z-scored values (`Model['mu1']`).
    pub means: [f64; 3],
    /// Their variances, on the z-scored values.
    pub variances: [f64; 3],
    /// Their weights, from the last E-step.
    pub weights: [f64; 3],
    /// E-steps run (`Model['its']`), at most 301.
    pub iterations: usize,
    /// How many values were fitted: those not exactly 0.
    pub n_values: usize,
}

/// UK Biobank's CSF value of a region's susceptibility values (`Mix_Mod_IDPs_CSF.py`; the
/// module docs give the steps). `values` are the region's voxels, in any units; exact zeros are
/// left out, as UK Biobank's masked ROI image has them outside the region.
///
/// # Errors
/// If a value is not finite, or fewer than two values are not 0, or they are all equal.
pub fn mixture_csf(values: &[f64]) -> Result<MixtureCsf, InputError> {
    if let Some(v) = values.iter().find(|v| !v.is_finite()) {
        return Err(InputError(format!("mixture_csf: values must be finite, got {v}")));
    }
    let data: Vec<f64> = values.iter().copied().filter(|&v| v != 0.0).collect();
    let n = data.len();
    if n < 2 {
        return Err(InputError(format!("mixture_csf: needs at least two values that are not 0, got {n}")));
    }
    // l. 27: np.mean, np.std (population).
    let mean = np_sum(&data) / n as f64;
    let dev2: Vec<f64> = data.iter().map(|&v| (v - mean) * (v - mean)).collect();
    let std = (np_sum(&dev2) / n as f64).sqrt();
    if std.is_nan() || std <= 0.0 {
        return Err(InputError("mixture_csf: the values are all equal".into()));
    }
    let x: Vec<f64> = data.iter().map(|&v| (v - mean) / std).collect();
    let fit = method_of_moments(&x);
    Ok(MixtureCsf {
        csf: fit.means[0] * std + mean,
        means: fit.means,
        variances: fit.variances,
        weights: fit.weights,
        iterations: fit.iterations,
        n_values: n,
    })
}

struct Fit {
    means: [f64; 3],
    variances: [f64; 3],
    weights: [f64; 3],
    iterations: usize,
}

/// `Mix_Mod_MethodOfMoments` with `Components_Model = ['Gauss', 'InvGamma', '-InvGamma']`
/// (`alb_MM_functions.py` l. 10-32).
fn method_of_moments(x: &[f64]) -> Fit {
    let n = x.len();
    let mut mu = INIT_MEANS;
    let mut var = INIT_VARIANCES;
    let mut pi = [1.0 / 3.0; 3];
    let mut ps = vec![vec![0.0f64; n]; 3];
    let mut resp = vec![0.0f64; 3 * n];
    let mut prev_lik = f64::NAN;
    let mut it = 0;
    loop {
        // E-step (l. 81-129).
        for k in 0..3 {
            let row = &mut ps[k];
            match k {
                0 => gauss_pdf(x, mu[0], var[0], row),
                1 => inv_gamma_pdf(x, mu[1], var[1], 1.0, row),
                _ => inv_gamma_pdf(x, mu[2], var[2], -1.0, row),
            }
            // l. 119: PS[isnan] = 0; PS[isinf] = 0
            for p in row.iter_mut() {
                if !p.is_finite() {
                    *p = 0.0;
                }
            }
        }
        // l. 120-121: D = PS·π, resp = D / Σ_k D (np.sum over axis 0: in component order).
        for i in 0..n {
            let d = [ps[0][i] * pi[0], ps[1][i] * pi[1], ps[2][i] * pi[2]];
            let s = d[0] + d[1] + d[2];
            for k in 0..3 {
                resp[k * n + i] = d[k] / s;
            }
        }
        // l. 122-123
        let nk = [np_sum(&resp[..n]), np_sum(&resp[n..2 * n]), np_sum(&resp[2 * n..])];
        let total = np_sum(&resp);
        pi = [nk[0] / total, nk[1] / total, nk[2] / total];
        // l. 124-127: dum = log(PS) + log(π), infinite → 0; Exp_lik = Σ resp·dum.
        let terms: Vec<f64> = (0..3 * n)
            .map(|j| {
                let k = j / n;
                let mut dum = pm::ln(ps[k][j % n]) + pm::ln(pi[k]);
                if dum.is_infinite() {
                    dum = 0.0;
                }
                resp[j] * dum
            })
            .collect();
        let lik = np_sum(&terms);
        // M-step (l. 131-135), the variance about the new mean.
        for k in 0..3 {
            let r = &resp[k * n..(k + 1) * n];
            let rx: Vec<f64> = r.iter().zip(x).map(|(a, b)| a * b).collect();
            mu[k] = np_sum(&rx) / nk[k];
            let rd: Vec<f64> = r.iter().zip(x).map(|(a, b)| a * ((b - mu[k]) * (b - mu[k]))).collect();
            var[k] = np_sum(&rd) / nk[k];
        }
        // l. 29-32: from the second iteration, stop on a small relative change or after maxits.
        let stop = it > 0 && (((lik - prev_lik) / prev_lik).abs() < TOLERANCE || it > MAX_ITERATIONS - 1);
        prev_lik = lik;
        it += 1;
        if stop {
            break;
        }
    }
    Fit { means: mu, variances: var, weights: pi, iterations: it }
}

/// `scipy.stats.norm(mu, var**0.5).pdf(x)`: `exp(−y²/2)/√(2π)/σ`, `y = (x − μ)/σ`; NaN when σ is
/// not positive, as scipy gives for an invalid scale.
fn gauss_pdf(x: &[f64], mu: f64, var: f64, out: &mut [f64]) {
    let s = var.sqrt();
    let c = (2.0 * std::f64::consts::PI).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = if s > 0.0 {
            let y = (v - mu) / s;
            pm::exp(-(y * y) / 2.0) / c / s
        } else {
            f64::NAN
        };
    }
}

/// The inverse gamma (`sign` 1, `'InvGamma'`) or its mirror (`sign` −1, `'-InvGamma'`) of mean
/// `sign·μ'`, `μ' = sign·mu`, and variance `var`, at `sign·x` (`alb_MM_functions.py` l. 103-112,
/// 154-157, 177-197); 0 at values on the wrong side of ±1e-14.
fn inv_gamma_pdf(x: &[f64], mu: f64, var: f64, sign: f64, out: &mut [f64]) {
    let m = sign * mu;
    // alphaIG and betaIG: the same guard on the shape, so the same variance.
    let mut v = var;
    let mut a = m * m / v + 2.0;
    while a > MAX_SHAPE {
        v += SHAPE_VAR_STEP;
        a = m * m / v + 2.0;
    }
    let b = m * (m * m / v + 1.0);
    let front = pm::pow(b, a) / libm::tgamma(a);
    for (o, &xi) in out.iter_mut().zip(x) {
        let t = sign * xi;
        let outside = if sign > 0.0 { xi < SIGN_EPS } else { xi > -SIGN_EPS };
        *o = if outside { 0.0 } else { front * (pm::pow(1.0 / t, a + 1.0) * pm::exp(-b / t)) };
    }
}

/// numpy's `sum` of a contiguous float64 array: pairwise summation in blocks of 128 with eight
/// accumulators (numpy `loops_utils.h.src`, `pairwise_sum`), so the sums here are the
/// reference's.
pub(crate) fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values: a Gaussian of mean `centre` and SD `sd` (Box-Muller on two
    /// low-discrepancy sequences) in 17 voxels of 20, a positive tail in 2 and a negative one in 1.
    fn ventricle_like(n: usize, centre: f64, sd: f64) -> Vec<f64> {
        (0..n).map(|i| {
            let u = ((i + 1) as f64 * 0.6180339887498949).rem_euclid(1.0);
            let v = ((i + 1) as f64 * 0.4142135623730951).rem_euclid(1.0);
            let g = (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos();
            match i % 20 {
                0..=16 => centre + sd * g,
                17 | 18 => centre + 18.0 * sd + 30.0 * sd * u * u * u,
                _ => centre - 17.0 * sd - 20.0 * sd * v * v,
            }
        }).collect()
    }

    /// The Gaussian component finds the CSF peak under the tails, where the mean is pulled
    /// towards the larger (paramagnetic) tail; the fit converges well before its cap.
    #[test]
    fn the_csf_value_is_the_gaussian_peak_under_the_tails() {
        let values = ventricle_like(4000, -8.0, 4.0);
        let fit = mixture_csf(&values).unwrap();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        assert!((fit.csf - -8.0).abs() < 0.5, "{fit:?}");
        assert!((mean - -8.0).abs() > 1.0, "the tails move the mean: {mean}");
        assert!(fit.iterations > 1 && fit.iterations < 301, "{fit:?}");
        assert!((fit.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{fit:?}");
        assert_eq!(fit.n_values, 4000);
    }

    /// The value is in the input's units: ppm in gives ppm out, the same fit as in ppb.
    #[test]
    fn the_csf_value_scales_with_the_input() {
        let ppb = ventricle_like(2000, -8.0, 4.0);
        let ppm: Vec<f64> = ppb.iter().map(|v| v / 1000.0).collect();
        let (a, b) = (mixture_csf(&ppb).unwrap(), mixture_csf(&ppm).unwrap());
        assert!((a.csf / 1000.0 - b.csf).abs() < 1e-9, "{} vs {}", a.csf, b.csf);
        assert_eq!(a.iterations, b.iterations);
    }

    /// Exact zeros are outside the region in UK Biobank's ROI image, and are left out.
    #[test]
    fn exact_zeros_are_left_out() {
        let values = ventricle_like(2000, -8.0, 4.0);
        let mut padded = values.clone();
        padded.extend(std::iter::repeat_n(0.0, 500));
        assert_eq!(mixture_csf(&padded).unwrap(), mixture_csf(&values).unwrap());
    }

    #[test]
    fn bad_values_are_errors() {
        assert!(mixture_csf(&[1.0, f64::NAN]).unwrap_err().0.contains("finite"));
        assert!(mixture_csf(&[0.0, 0.0, 3.0]).unwrap_err().0.contains("at least two"));
        assert!(mixture_csf(&[2.0, 2.0, 0.0]).unwrap_err().0.contains("all equal"));
    }

    /// numpy's pairwise sum: equal to a plain sum on short arrays, and split at 128 values.
    #[test]
    fn np_sum_is_numpys_pairwise_sum() {
        let a: Vec<f64> = (0..1000).map(|i| 1.0 / (i as f64 + 1.0)).collect();
        assert_eq!(np_sum(&a[..5]), a[..5].iter().fold(0.0, |s, v| s + v));
        let (h, _) = a.split_at(496);
        assert_eq!(np_sum(&a), np_sum(h) + np_sum(&a[496..]));
        assert!((np_sum(&a) - a.iter().sum::<f64>()).abs() < 1e-13);
    }
}
