//! MEDI's complex field fit for **unevenly spaced** echoes, a port of `Fit_ppm_complex_TE.m`
//! (MEDI toolbox 2024.11.26, `functions/Fit_ppm_complex_TE.m`, "Last modified by Tian Liu on
//! 2013.07.23"; added to the toolbox on 2015-12-16, `UPDATES.m:113`), and the choice between it
//! and [`fit_ppm_complex`] that MEDI's own code makes.
//!
//! # What is implemented
//! [`fit_ppm_complex_te`] fits `Sₑ = |Sₑ| exp(i(p0 + p1·TEₑ))` to the complex echoes by
//! magnitude-weighted Gauss-Newton, as [`fit_ppm_complex`] does, with the echo **time** in place of
//! the echo index, so any increasing echo times can be fitted. Line by line against the reference:
//! - temporal unwrapping of the first three echoes (lines 45-62): `c`, the wrapped difference of
//!   echoes 1 and 2, is taken to the nearest of `c − 2π, c, c + 2π`; echo 2 is unwrapped against
//!   echo 1 by `c`; echo 3 against echo 2 by `c` scaled by `(TE₃ − TE₂)/(TE₂ − TE₁)`, by as many
//!   multiples of 2π as `fix` gives (lines 58-62). [`fit_ppm_complex`] instead shifts echoes 2 and
//!   3 together by at most one 2π each;
//! - initial guess `ip = [1 TE₁; 1 TE₂; 1 TE₃] \ Y'` (lines 67-70), the least-squares line through
//!   those three phases in seconds (here in closed form; MATLAB's QR solve can differ in the last
//!   bits);
//! - the weighted normal matrix `aⱼₖ = Σₑ |Sₑ|² TEₑ^(j+k−2)` and its inverse (lines 79-88), the
//!   Gauss-Newton loop with the global stopping test `‖Δp1‖ > 1e-4·‖p1₀‖` and at most 30 iterations
//!   (lines 73-108; `Fit_ppm_complex.m`'s `opts` defaults, so the same [`FitPpmComplexParams`]
//!   apply), and `dp1 = sqrt(ai22)`, NaN and Inf set to 0 (lines 111-113);
//! - the scaling of the slope and its error from rad/s to radians per `TE₂ − TE₁` (lines 121-123),
//!   then wrapping the field to `[-π, π]` (lines 125-126).
//!
//! As in [`fit_ppm_complex`], the conjugate MATLAB takes first (`M = conj(M)`) is undone last, so
//! the field has the sign of the input phase; a zero magnitude has phase 0 (MATLAB's `angle(0)`).
//! Not ported, as there: the coil combination of a 5th (channel) dimension.
//!
//! # Units
//! The field and the noise map are in **radians per `TE₂ − TE₁`**, the units [`fit_ppm_complex`]
//! returns, and [`FitPpmComplexResult::echo_spacing`] is `TE₂ − TE₁`. That is what MEDI's
//! downstream steps expect: every MEDI DICOM reader sets `delta_TE = TE(2) − TE(1)`
//! (`Read_DICOM.m:148`, `Read_Siemens_DICOM.m:178`, `Read_GE_DICOM.m:259`, ...), whatever the
//! spacing of the later echoes, and `MEDI_L1.m` converts the result back with
//! `x/(2*pi*delta_TE*CF)*1e6` (line 159). `PDF.m` uses `N_std` only as a relative weight and
//! `iFreq` in the same radians. So on uneven echoes "the echo spacing" downstream (MEDI's and
//! TFI's conversion at [`EchoTime::Spacing`](crate::EchoTime::Spacing), PDF's noise map in ppm)
//! means `TE₂ − TE₁`, as in MEDI's pipeline; nothing downstream of the fit assumes even spacing.
//!
//! # Deviations
//! - `phase0` and `relres`: lines 121 and 124 multiply `p0` (a phase, radians) and `relres` (a
//!   ratio) by `TE₂ − TE₁` as well, a unit slip; neither feeds anything in MEDI. Here
//!   [`FitPpmComplexResult::phase0`] is the fitted phase at the first echo, `p0 + p1·TE₁`, and
//!   `relres` the unscaled ratio, the meanings those fields have from [`fit_ppm_complex`].
//!   MATLAB's values are `−(phase0 − p1·TE₁)·(TE₂ − TE₁)` and `relres·(TE₂ − TE₁)`.
//! - The reference fails (index out of range) with fewer than three echoes; here that is an
//!   [`InputError`]. Echo times that are not finite and increasing are refused too; the reference
//!   does not check them.
//!
//! # Agreement with the reference
//! `tests/fit_ppm_complex_te_medi_parity.rs` compares [`fit_ppm_complex_te`] with
//! `Fit_ppm_complex_TE.m` run in MATLAB R2023b on the 2024.11.26 toolbox, on a small synthetic
//! multi-echo phantom (`scripts/fit_ppm_complex_te_medi_fixture.py`) with uneven echo times
//! (3.0, 7.5, 15.0, 19.5 ms and 4, 11, 13, 22, 30 ms) and an even train (4, 9, 14, 19 ms), with
//! fields that wrap within the first spacing and noise down to an SNR of about 2. The iteration
//! counts are MATLAB's (7, 30 and 8), and the largest differences over all voxels are 3.0e-14 rad
//! in the field, 1.1e-15 rad in the noise map (which reaches 1.5-2.1 rad) and 7.1e-15 in the
//! relative residual (measured 2026-12-14). On the even train [`fit_ppm_complex_te`] and
//! [`fit_ppm_complex`] agree to 1.8e-15 rad in the field and 1.3e-15 rad in the noise map, as
//! MATLAB's two functions do (1.8e-15 rad): the model is the same, reparametrised, and
//! Gauss-Newton is invariant to an affine change of the time axis. The unit tests below check
//! that too, on noise-free and noisy echoes.
//!
//! # Fields over π per first echo spacing
//! The start is the temporal unwrapping above, which takes the step between echoes 1 and 2 to be
//! under π. Where the field is larger (over `1/(2·(TE₂ − TE₁))` Hz: 88 Hz, 0.69 ppm at 3 T, with
//! a 5.67 ms first spacing), the start is aliased by `2π/(TE₂ − TE₁)` rad/s. With even echoes
//! that alias fits every echo exactly, so the wrapped field is still right and spatial
//! unwrapping restores it. With uneven echoes it does not, and Gauss-Newton settles near the
//! alias: noise-free, at the echo times of the Shi et al. 2022 scan (7.70, 13.37, 18.79, 25.25,
//! 31.71, 38.17 ms), the field is exact up to 88 Hz and off by a constant 0.363 rad per
//! `TE₂ − TE₁` (10 Hz, 0.08 ppm at 3 T) from 95 Hz to at least 160 Hz (both signs). On that scan
//! the complex-fit total field differed from a ROMEO field map by a median of 0.065 ppm where
//! |field| > 0.69 ppm and 0.002 ppm where it is under 0.2 ppm (measured 2026-12-14, QSMxT
//! smoke test). This is the reference's behaviour, ported as it is. It affects the field only:
//! the noise map (`dp1`) depends on the magnitudes and echo times alone. So the complex fit stays
//! available on uneven echoes and is discouraged there (rule `complex-fit.uneven-echoes`, decided
//! 2026-12-15), in favour of unwrapping the echoes and combining them.
//!
//! # Reference pipeline
//! MEDI's pipeline script runs `[iFreq_raw, N_std] = Fit_ppm_complex(iField)` for even spacing and
//! has `% [iFreq_raw N_std] = Fit_ppm_complex_TE(iField,TE);` commented out under "uneven echo
//! spacing" (`README.m:85-89`); the MEDI GUI always runs `Fit_ppm_complex_TE(iField,TE)`
//! (`MEDI_GUI/MEDI_GUI.m:186`), and `spurs_gc.m:36-40` picks between them by whether the first two
//! spacings differ by under 0.2 ms. [`fit_ppm_complex_any_spacing`] makes the same choice with
//! QSM.rs's stricter evenness test ([`echo_spacing_problem`], every spacing within 0.02 ms of the
//! first), so evenly spaced echoes keep exactly [`fit_ppm_complex`]'s result and anything else gets
//! the TE fit. The field is then unwrapped spatially (`unwrapPhase`) and goes to PDF and
//! `MEDI_L1` with `N_std`, as after [`fit_ppm_complex`].
//!
//! # Pipeline rules
//! [`crate::pipeline::rules::RULES`]: `complex-fit.uneven-echoes` (Discouraged, measured).
//!
//! Reference: Liu T, Wisnieff C, Lou M, Chen W, Spincemaille P, Wang Y. Nonlinear formulation of
//! the magnetic field to source relationship for robust quantitative susceptibility mapping. MRM
//! 2013;69(2):467-476, <https://doi.org/10.1002/mrm.24272>. Kressler B, de Rochefort L, Liu T,
//! Spincemaille P, Jiang Q, Wang Y. Nonlinear regularization for per voxel estimation of magnetic
//! susceptibility distributions from MRI field maps. IEEE TMI 2010;29(2):273-281,
//! <https://doi.org/10.1109/TMI.2009.2023787>. de Rochefort L, Brown R, Prince MR, Wang Y.
//! Quantitative MR susceptibility mapping using piece-wise constant regularized inversion of the
//! magnetic field. MRM 2008;60(4):1003-1009, <https://doi.org/10.1002/mrm.21710>.

use std::f64::consts::PI;

use crate::error::{check_len, InputError};
use super::multi_echo::{
    echo_spacing_problem, fit_ppm_complex, fit_ppm_complex_noise, fit_ppm_complex_std, FitPpmComplexParams,
    FitPpmComplexResult,
};

const TWO_PI: f64 = 2.0 * PI;

/// Why [`fit_ppm_complex_te`] cannot use these echo times, or `None`: at least three, finite and
/// strictly increasing.
fn te_fit_problem(echo_times: &[f64]) -> Option<String> {
    if echo_times.len() < 3 {
        return Some(format!("needs at least three echoes for uneven echo times; got {echo_times:?} s"));
    }
    if echo_times.iter().any(|t| !t.is_finite()) || echo_times.windows(2).any(|w| w[1] <= w[0]) {
        return Some(format!("needs finite, increasing echo times; got {echo_times:?} s"));
    }
    None
}

/// Why [`fit_ppm_complex_any_spacing`] (and so MEDI's and TFI's data weight, PDF's noise map and
/// the complex-fit field map, whose pipeline entry points check this) cannot use these echo times,
/// or `None` if it can: evenly spaced echoes as [`echo_spacing_problem`] accepts them (one echo
/// included), or at least three finite, strictly increasing echo times. A host can call this to
/// refuse a run before any work starts.
pub fn fit_ppm_complex_any_spacing_problem(echo_times: &[f64]) -> Option<String> {
    let even = echo_spacing_problem(echo_times)?;
    if echo_times.len() < 3 {
        return Some(even);
    }
    te_fit_problem(echo_times)
}

/// The inverse of the magnitude-weighted normal matrix of the fit of phase to echo time,
/// `(ai11, ai12, ai22)`, from `(|Sₑ|, TEₑ)` (`Fit_ppm_complex_TE.m:79-88`, operation for operation).
fn normal_inverse_te(abs_m_te: impl Iterator<Item = (f64, f64)>) -> (f64, f64, f64) {
    let (mut a11, mut a12, mut a22) = (0.0f64, 0.0f64, 0.0f64);
    for (s, t) in abs_m_te {
        let w = s * s;
        a11 += w;
        a12 += w * t;
        a22 += w * (t * t);
    }
    let d = a11 * a22 - a12 * a12;
    (a22 / d, -a12 / d, a11 / d)
}

/// The noise standard deviation of [`fit_ppm_complex_te`]'s field (`dp1`, MEDI's `N_std`), in
/// radians per `TE₂ − TE₁`: `sqrt(a11 / (a11·a22 − a12²))·(TE₂ − TE₁)` with
/// `aⱼₖ = Σₑ |Sₑ|² TEₑ^(j+k−2)` (`Fit_ppm_complex_TE.m:79-88, 111-113, 123`). It depends only on
/// the echo magnitudes and times. Voxels where the fit is undefined get 0.
///
/// `magnitude` holds one volume per echo time, echo slowest.
pub fn fit_ppm_complex_te_noise(magnitude: &[f64], echo_times: &[f64]) -> Result<Vec<f64>, InputError> {
    if let Some(problem) = te_fit_problem(echo_times) {
        return Err(InputError(format!("fit_ppm_complex_te_noise {problem}")));
    }
    let ne = echo_times.len();
    if !magnitude.len().is_multiple_of(ne) {
        return Err(InputError(format!(
            "fit_ppm_complex_te_noise: {} magnitude values are not {ne} volumes", magnitude.len()
        )));
    }
    let n = magnitude.len() / ne;
    let spacing = echo_times[1] - echo_times[0];
    Ok((0..n)
        .map(|i| {
            let (_, _, ai22) = normal_inverse_te((0..ne).map(|e| (magnitude[i + n * e].abs(), echo_times[e])));
            fit_ppm_complex_std(ai22) * spacing
        })
        .collect())
}

/// MEDI's noise map for these echo times: [`fit_ppm_complex_noise`] for evenly spaced echoes (or
/// one), [`fit_ppm_complex_te_noise`] otherwise, as [`fit_ppm_complex_any_spacing`] chooses. In
/// radians per `TE₂ − TE₁` (`TE₁` for one echo).
pub fn fit_ppm_complex_noise_any_spacing(magnitude: &[f64], echo_times: &[f64]) -> Result<Vec<f64>, InputError> {
    if let Some(problem) = fit_ppm_complex_any_spacing_problem(echo_times) {
        return Err(InputError(format!("MEDI's noise map {problem}")));
    }
    if !magnitude.len().is_multiple_of(echo_times.len()) {
        return Err(InputError(format!(
            "MEDI's noise map: {} magnitude values are not {} volumes", magnitude.len(), echo_times.len()
        )));
    }
    if echo_spacing_problem(echo_times).is_none() {
        Ok(fit_ppm_complex_noise(magnitude, echo_times.len()))
    } else {
        fit_ppm_complex_te_noise(magnitude, echo_times)
    }
}

/// MEDI's complex fit for these echo times: [`fit_ppm_complex`] when they are evenly spaced
/// ([`echo_spacing_problem`]; also one echo), [`fit_ppm_complex_te`] otherwise. This is the choice
/// `spurs_gc.m:36-40` in the MEDI toolbox makes, with QSM.rs's tolerance (see the module docs).
/// Both return the field and noise in radians per `TE₂ − TE₁`.
pub fn fit_ppm_complex_any_spacing(
    magnitudes: &[&[f64]],
    phases: &[&[f64]],
    echo_times: &[f64],
    params: &FitPpmComplexParams,
) -> Result<FitPpmComplexResult, InputError> {
    if echo_spacing_problem(echo_times).is_none() {
        return fit_ppm_complex(magnitudes, phases, echo_times, params);
    }
    if let Some(problem) = fit_ppm_complex_any_spacing_problem(echo_times) {
        return Err(InputError(format!("the complex fit {problem}")));
    }
    fit_ppm_complex_te(magnitudes, phases, echo_times, params)
}

/// Complex multi-echo field fit for any increasing echo times, a port of `Fit_ppm_complex_TE.m`
/// (MEDI toolbox 2024.11.26; Liu et al., MRM 2013;69:467; Kressler et al., IEEE TMI 2010;29:273;
/// de Rochefort et al., MRM 2008;60:1003). See the module docs for the algorithm, units and
/// deviations.
///
/// Returns the field as phase per `TE₂ − TE₁` (radians, wrapped to `[-π, π]`, sign of the input
/// phase), its noise in the same unit, the phase at the first echo and the relative residual.
/// Needs at least three echoes, with finite, strictly increasing echo times (seconds).
/// `params` are the stopping test and iteration cap, whose defaults are the reference's
/// hard-coded `1e-4` and `30`.
///
/// `magnitudes[e]` and `phases[e]` are echo `e` (phase in radians, wrapped or not).
pub fn fit_ppm_complex_te(
    magnitudes: &[&[f64]],
    phases: &[&[f64]],
    echo_times: &[f64],
    params: &FitPpmComplexParams,
) -> Result<FitPpmComplexResult, InputError> {
    use num_complex::Complex64;
    let ne = phases.len();
    if magnitudes.len() != ne || echo_times.len() != ne {
        return Err(InputError(format!(
            "fit_ppm_complex_te: {} phase echoes, {} magnitude echoes and {} echo times",
            ne, magnitudes.len(), echo_times.len()
        )));
    }
    if let Some(problem) = te_fit_problem(echo_times) {
        return Err(InputError(format!("fit_ppm_complex_te {problem}")));
    }
    let n = phases[0].len();
    for e in 0..ne {
        check_len(&format!("fit_ppm_complex_te: phase of echo {}", e + 1), phases[e].len(), n)?;
        check_len(&format!("fit_ppm_complex_te: magnitude of echo {}", e + 1), magnitudes[e].len(), n)?;
    }
    if !(params.reltol.is_finite() && params.reltol >= 0.0) {
        return Err(InputError(format!("fit_ppm_complex_te: reltol must be >= 0, got {}", params.reltol)));
    }
    let te = echo_times;
    let spacing = te[1] - te[0];

    // M = conj(mag .* exp(1i*phase))
    let m: Vec<Vec<Complex64>> = (0..ne)
        .map(|e| (0..n).map(|i| Complex64::from_polar(magnitudes[e][i], phases[e][i]).conj()).collect())
        .collect();
    let abs_m: Vec<Vec<f64>> = m.iter().map(|me| me.iter().map(|z| z.norm()).collect()).collect();
    // MATLAB's angle of a zero is 0 whatever the signs of its zero parts (see fit_ppm_complex).
    let angle = |z: Complex64| if z.re == 0.0 && z.im == 0.0 { 0.0 } else { z.arg() };

    // Initial guess (lines 45-70).
    let ratio = (te[2] - te[1]) / (te[1] - te[0]);
    let tbar = (te[0] + te[1] + te[2]) / 3.0;
    let (d0, d1, d2) = (te[0] - tbar, te[1] - tbar, te[2] - tbar);
    let sxx = d0 * d0 + d1 * d1 + d2 * d2;
    let mut p0 = vec![0.0f64; n];
    let mut p1 = vec![0.0f64; n];
    for i in 0..n {
        let (y1, mut y2, mut y3) = (angle(m[0][i]), angle(m[1][i]), angle(m[2][i]));
        // [m ind] = min([abs(c-2*pi), abs(c), abs(c+2*pi)], [], 2): the first minimum wins
        let mut c = y2 - y1;
        let cands = [(c - TWO_PI).abs(), c.abs(), (c + TWO_PI).abs()];
        let mut ind = 0;
        for j in 1..3 {
            if cands[j] < cands[ind] {
                ind = j;
            }
        }
        if ind == 0 {
            c -= TWO_PI;
        } else if ind == 2 {
            c += TWO_PI;
        }
        // unwrap the second echo (lines 53-55)
        let cd = y2 - y1 - c;
        if cd < -PI {
            y2 += TWO_PI;
        }
        if cd > PI {
            y2 -= TWO_PI;
        }
        // unwrap the third echo by the predicted step (lines 58-62); a NaN cd gives NaN, as there
        let cd = (y3 - y2) - ratio * c;
        let minus = if cd < -PI { 1.0 } else { 0.0 };
        y3 += minus * ((cd - PI) / TWO_PI).trunc().abs() * 2.0 * PI;
        let plus = if cd > PI { 1.0 } else { 0.0 };
        y3 -= plus * ((cd + PI) / TWO_PI).trunc() * 2.0 * PI;
        // ip = [1 TE1; 1 TE2; 1 TE3] \ Y(:,1:3)'
        let ybar = (y1 + y2 + y3) / 3.0;
        p1[i] = (d0 * (y1 - ybar) + d1 * (y2 - ybar) + d2 * (y3 - ybar)) / sxx;
        p0[i] = ybar - p1[i] * tbar;
    }

    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let tol = norm(&p1) * params.reltol;
    let mut dp1 = p1.clone();
    let mut dp0 = vec![0.0f64; n];
    let ai: Vec<(f64, f64, f64)> =
        (0..n).map(|i| normal_inverse_te((0..ne).map(|e| (abs_m[e][i], te[e])))).collect();

    // Weighted Gauss-Newton in rad/s, globally stopped (lines 90-108).
    let mut iter = 0;
    while norm(&dp1) > tol && iter < params.max_iter {
        iter += 1;
        for i in 0..n {
            let (mut pr1, mut pr2) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
            for e in 0..ne {
                let t = te[e];
                let w = abs_m[e][i] * Complex64::new(0.0, p0[i] + p1[i] * t).exp();
                let g = (Complex64::i() * w).conj();
                let r = m[e][i] - w;
                pr1 += g * r;
                pr2 += (g * t) * r;
            }
            let (ai11, ai12, ai22) = ai[i];
            let d0 = ai11 * pr1.re + ai12 * pr2.re;
            let d1 = ai12 * pr1.re + ai22 * pr2.re;
            dp1[i] = if d1.is_nan() { 0.0 } else { d1 };
            dp0[i] = if d0.is_nan() { 0.0 } else { d0 };
            p1[i] += dp1[i];
            p0[i] += dp0[i];
        }
    }

    // dp1 = sqrt(ai22), NaN/Inf to 0, times (TE(2)-TE(1)) (lines 111-113, 123)
    let noise: Vec<f64> = ai.iter().map(|&(_, _, ai22)| fit_ppm_complex_std(ai22) * spacing).collect();
    let relres: Vec<f64> = (0..n)
        .map(|i| {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for e in 0..ne {
                let fit = abs_m[e][i] * Complex64::new(0.0, p0[i] + p1[i] * te[e]).exp();
                num += (m[e][i] - fit).norm().powi(2);
                den += abs_m[e][i].powi(2);
            }
            let r = num / den;
            if r.is_nan() { 0.0 } else { r }
        })
        .collect();
    // p1 = p1*(TE(2)-TE(1)); wrap to [-pi, pi] (lines 122, 125-126); then undo the conjugate
    let field = p1.iter()
        .map(|&p| {
            let p = p * spacing;
            -(if (-PI..=PI).contains(&p) { p } else { (p + PI).rem_euclid(TWO_PI) - PI })
        })
        .collect();
    // Deviation (module docs): the phase at the first echo, unscaled.
    let phase0 = (0..n).map(|i| -(p0[i] + p1[i] * te[0])).collect();
    Ok(FitPpmComplexResult {
        field, noise, phase0, relres, echo_spacing: spacing, iterations: iter, odd_even_offset: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Noise-free echoes of a field `w` (rad/s) and initial phase `phi`, with decaying magnitude.
    fn echoes(tes: &[f64], w: &[f64], phi: f64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let m = tes.iter().map(|&t| w.iter().enumerate().map(|(i, _)| (1.0 + i as f64 * 0.1) * (-t * 30.0).exp()).collect()).collect();
        let p = tes.iter().map(|&t| w.iter().map(|&wi| phi + wi * t).collect()).collect();
        (m, p)
    }

    fn refs(v: &[Vec<f64>]) -> Vec<&[f64]> {
        v.iter().map(|x| x.as_slice()).collect()
    }

    #[test]
    fn te_fit_recovers_the_field_on_uneven_echoes_per_first_spacing() {
        let tes = [0.003, 0.0075, 0.015, 0.0195];
        // fields that wrap within an echo spacing, both signs
        let w: Vec<f64> = (-6..=6).map(|k| k as f64 * 90.0).collect();
        let (m, p) = echoes(&tes, &w, 0.4);
        let r = fit_ppm_complex_te(&refs(&m), &refs(&p), &tes, &FitPpmComplexParams::default()).unwrap();
        let spacing = tes[1] - tes[0];
        assert_eq!(r.echo_spacing, spacing);
        for (i, &wi) in w.iter().enumerate() {
            let want = (wi * spacing + PI).rem_euclid(TWO_PI) - PI;
            assert!((r.field[i] - want).abs() < 1e-9, "voxel {i}: {} vs {want}", r.field[i]);
            let ph = r.phase0[i] - (0.4 + wi * tes[0]);
            assert!((ph + PI).rem_euclid(TWO_PI) - PI < 1e-9, "phase0 {i}");
            assert!(r.relres[i] < 1e-20);
        }
        let noise = fit_ppm_complex_te_noise(&m.concat(), &tes).unwrap();
        for (a, b) in r.noise.iter().zip(&noise) {
            assert!((a - b).abs() <= 1e-14 * b.abs(), "{a} vs {b}");
        }
    }

    #[test]
    fn te_fit_equals_the_index_fit_on_even_echoes() {
        // The same model in another time axis: the field and noise agree to rounding.
        let tes = [0.004, 0.009, 0.014, 0.019];
        let w: Vec<f64> = (-5..=5).map(|k| k as f64 * 97.0 + 3.0).collect();
        let (m, mut p) = echoes(&tes, &w, -1.1);
        // a little deterministic phase noise, so the fit has a residual to iterate on
        for (e, pe) in p.iter_mut().enumerate() {
            for (i, v) in pe.iter_mut().enumerate() {
                *v += 0.05 * (((i * 7 + e * 3) % 5) as f64 - 2.0);
            }
        }
        let params = FitPpmComplexParams::default();
        let a = fit_ppm_complex(&refs(&m), &refs(&p), &tes, &params).unwrap();
        let b = fit_ppm_complex_te(&refs(&m), &refs(&p), &tes, &params).unwrap();
        for i in 0..w.len() {
            assert!((a.field[i] - b.field[i]).abs() < 1e-9, "field {i}: {} vs {}", a.field[i], b.field[i]);
            assert!((a.noise[i] - b.noise[i]).abs() < 1e-9 * a.noise[i], "noise {i}");
            assert!((a.relres[i] - b.relres[i]).abs() < 1e-9, "relres {i}");
            let d = a.phase0[i] - b.phase0[i];
            assert!(((d + PI).rem_euclid(TWO_PI) - PI).abs() < 1e-9, "phase0 {i}");
        }
        let n_even = fit_ppm_complex_noise(&m.concat(), tes.len());
        let n_te = fit_ppm_complex_te_noise(&m.concat(), &tes).unwrap();
        for (x, y) in n_even.iter().zip(&n_te) {
            assert!((x - y).abs() < 1e-9 * x, "{x} vs {y}");
        }
    }

    #[test]
    fn third_echo_is_unwrapped_by_several_turns_at_a_long_third_spacing() {
        // TE₃ − TE₂ is 5× TE₂ − TE₁, so the third echo is several turns from echo 2: the fix-based
        // unwrap (lines 58-62) takes it, where a single 2π step would not.
        let tes = [0.002, 0.004, 0.014, 0.016];
        let w = [250.0 * TWO_PI / 1.0 * 0.5, -300.0];
        let (m, p) = echoes(&tes, &w, 0.0);
        let r = fit_ppm_complex_te(&refs(&m), &refs(&p), &tes, &FitPpmComplexParams::default()).unwrap();
        for (i, &wi) in w.iter().enumerate() {
            let want = (wi * 0.002 + PI).rem_euclid(TWO_PI) - PI;
            assert!((r.field[i] - want).abs() < 1e-9, "voxel {i}: {} vs {want}", r.field[i]);
        }
    }

    #[test]
    fn dispatch_keeps_the_index_fit_on_even_echoes_and_uses_the_te_fit_otherwise() {
        let w = [120.0, -40.0, 0.0];
        let params = FitPpmComplexParams::default();
        // even, within the sidecar-rounding tolerance: bit-identical to fit_ppm_complex
        let even = [4.92e-3, 9.84e-3, 14.77e-3, 19.68e-3];
        let (m, p) = echoes(&even, &w, 0.2);
        let a = fit_ppm_complex(&refs(&m), &refs(&p), &even, &params).unwrap();
        let b = fit_ppm_complex_any_spacing(&refs(&m), &refs(&p), &even, &params).unwrap();
        assert_eq!((a.field, a.noise, a.phase0), (b.field, b.noise, b.phase0));
        assert_eq!(fit_ppm_complex_noise_any_spacing(&m.concat(), &even).unwrap(), fit_ppm_complex_noise(&m.concat(), 4));
        // uneven: the TE fit
        let uneven = [0.005, 0.010, 0.020];
        let (m, p) = echoes(&uneven, &w, 0.2);
        let a = fit_ppm_complex_te(&refs(&m), &refs(&p), &uneven, &params).unwrap();
        let b = fit_ppm_complex_any_spacing(&refs(&m), &refs(&p), &uneven, &params).unwrap();
        assert_eq!((a.field, a.noise), (b.field, b.noise));
        assert_eq!(fit_ppm_complex_noise_any_spacing(&m.concat(), &uneven).unwrap(), fit_ppm_complex_te_noise(&m.concat(), &uneven).unwrap());
        // one echo is the index fit's
        assert!(fit_ppm_complex_any_spacing(&[&[1.0]], &[&[0.3]], &[0.01], &params).is_ok());
    }

    #[test]
    fn any_spacing_problem_refuses_only_unusable_echo_times() {
        for ok in [&[0.005][..], &[0.005, 0.010], &[0.005, 0.010, 0.020], &[0.003, 0.0075, 0.015, 0.0195]] {
            assert_eq!(fit_ppm_complex_any_spacing_problem(ok), None, "{ok:?}");
        }
        for bad in [&[][..], &[0.0], &[0.010, 0.005], &[0.005, 0.010, 0.010], &[0.005, 0.02, 0.015],
            &[0.005, f64::NAN, 0.02], &[0.005, 0.010, f64::INFINITY]] {
            let why = fit_ppm_complex_any_spacing_problem(bad);
            assert!(why.as_deref().is_some_and(|w| w.contains("increasing") || w.contains("at least one")), "{bad:?}: {why:?}");
        }
    }

    #[test]
    fn te_fit_input_errors_name_the_problem() {
        let v: &[f64] = &[1.0];
        let p = FitPpmComplexParams::default();
        let e = |r: Result<FitPpmComplexResult, InputError>| r.unwrap_err().0;
        assert!(e(fit_ppm_complex_te(&[v, v], &[v, v], &[0.005, 0.01], &p)).contains("at least three echoes"));
        assert!(e(fit_ppm_complex_te(&[v, v, v], &[v, v, v], &[0.005, 0.02, 0.01], &p)).contains("increasing"));
        assert!(e(fit_ppm_complex_te(&[v, v], &[v, v, v], &[0.005, 0.01, 0.02], &p)).contains("2 magnitude echoes"));
        assert!(e(fit_ppm_complex_te(&[v, v, &[1.0, 2.0]], &[v, v, v], &[0.005, 0.01, 0.02], &p)).contains("magnitude of echo 3"));
        let bad = FitPpmComplexParams { reltol: -1.0, ..p };
        assert!(e(fit_ppm_complex_te(&[v, v, v], &[v, v, v], &[0.005, 0.01, 0.02], &bad)).contains("reltol"));
        assert!(fit_ppm_complex_te_noise(&[1.0, 1.0], &[0.005, 0.01, 0.02]).unwrap_err().0.contains("3 volumes"));
        assert!(fit_ppm_complex_te_noise(&[1.0; 3], &[0.005, 0.01]).is_err());
        assert!(fit_ppm_complex_noise_any_spacing(&[1.0; 3], &[0.01, 0.005]).unwrap_err().0.contains("increasing"));
        assert!(fit_ppm_complex_noise_any_spacing(&[1.0; 4], &[0.005, 0.01, 0.02]).unwrap_err().0.contains("3 volumes"));
        assert!(fit_ppm_complex_any_spacing(&[v, v, v], &[v, v, v], &[0.02, 0.01, 0.005], &p).unwrap_err().0.contains("increasing"));
    }

    #[test]
    fn zero_magnitude_voxels_have_no_noise_estimate() {
        let tes = [0.005, 0.010, 0.020];
        let z: &[f64] = &[0.0];
        let r = fit_ppm_complex_te(&[z, z, z], &[z, z, z], &tes, &FitPpmComplexParams::default()).unwrap();
        assert_eq!((r.field[0], r.noise[0], r.relres[0]), (0.0, 0.0, 0.0));
    }
}
