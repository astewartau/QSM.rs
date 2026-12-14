//! `fieldmap::fit_ppm_complex_te` against the MEDI toolbox 2024.11.26's `Fit_ppm_complex_TE.m`,
//! run in licensed MATLAB R2023b, and on evenly spaced echoes against `Fit_ppm_complex.m` and
//! QSM.rs's `fit_ppm_complex`.
//!
//! `tests/data/fit_ppm_complex_te_medi.bin` is made by `scripts/fit_ppm_complex_te_medi_fixture.py`
//! with `tests/data/fit_ppm_complex_te_medi.m`, which builds `iField = mag .* exp(1i*phase)` and
//! runs `[p1, dp1, relres, p0, iter] = Fit_ppm_complex_TE(iField, TE)` (and, on the even case,
//! `Fit_ppm_complex(iField)`): three small noisy multi-echo phantoms, two with uneven echo times
//! (3.0, 7.5, 15.0, 19.5 ms; 4, 11, 13, 22, 30 ms) and one even (4, 9, 14, 19 ms), with fields
//! that wrap within the first spacing, noise rising to an SNR of about 2, and zero-magnitude
//! voxels.
//!
//! MATLAB fits `conj(iField)`, so its `p1` is minus QSM.rs's field; it scales `p0` and `relres` by
//! `TE₂ − TE₁` as well, which QSM.rs does not (see the `fit_ppm_complex_te` module docs), so they
//! are compared after undoing that.

use qsm_core::fieldmap::{fit_ppm_complex, fit_ppm_complex_te, FitPpmComplexParams, FitPpmComplexResult};
use std::f64::consts::PI;

struct Matlab {
    p1: Vec<f64>,
    dp1: Vec<f64>,
    relres: Vec<f64>,
    p0: Vec<f64>,
}

struct Case {
    tes: Vec<f64>,
    mags: Vec<Vec<f64>>,
    phases: Vec<Vec<f64>>,
    te_fit: Matlab,
    iter: usize,
    /// `Fit_ppm_complex`'s outputs, on the evenly spaced case
    index_fit: Option<Matlab>,
}

fn cases() -> Vec<Case> {
    let raw = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/fit_ppm_complex_te_medi.bin")).expect("fixture");
    let mut o = 0;
    let u32_at = |o: &mut usize| -> usize {
        let v = u32::from_le_bytes(raw[*o..*o + 4].try_into().unwrap()) as usize;
        *o += 4;
        v
    };
    let f64s = |o: &mut usize, k: usize| -> Vec<f64> {
        let v = raw[*o..*o + 8 * k].chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        *o += 8 * k;
        v
    };
    let ncases = u32_at(&mut o);
    let mut out = Vec::new();
    for _ in 0..ncases {
        let (nx, ny, nz, ne) = (u32_at(&mut o), u32_at(&mut o), u32_at(&mut o), u32_at(&mut o));
        let n = nx * ny * nz;
        let tes = f64s(&mut o, ne);
        let (mut mags, mut phases) = (Vec::new(), Vec::new());
        for _ in 0..ne {
            mags.push(f64s(&mut o, n));
            phases.push(f64s(&mut o, n));
        }
        let matlab = |o: &mut usize| Matlab { p1: f64s(o, n), dp1: f64s(o, n), relres: f64s(o, n), p0: f64s(o, n) };
        let te_fit = matlab(&mut o);
        let iter = u32_at(&mut o);
        let index_fit = (u32_at(&mut o) == 1).then(|| matlab(&mut o));
        out.push(Case { tes, mags, phases, te_fit, iter, index_fit });
    }
    out
}

fn wrapped_diff(a: f64, b: f64) -> f64 {
    ((a - b + PI).rem_euclid(2.0 * PI) - PI).abs()
}

/// `fit_ppm_complex` or `fit_ppm_complex_te`
type Fit = fn(&[&[f64]], &[&[f64]], &[f64], &FitPpmComplexParams) -> Result<FitPpmComplexResult, qsm_core::error::InputError>;

fn run(c: &Case, f: Fit) -> FitPpmComplexResult {
    let m: Vec<&[f64]> = c.mags.iter().map(|v| v.as_slice()).collect();
    let p: Vec<&[f64]> = c.phases.iter().map(|v| v.as_slice()).collect();
    f(&m, &p, &c.tes, &FitPpmComplexParams::default()).unwrap()
}

/// Largest differences of the field (wrapped), the noise and the relative residual.
fn max_diffs(r: &FitPpmComplexResult, m: &Matlab, relres_scale: f64) -> (f64, f64, f64) {
    let mut d = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..r.field.len() {
        d.0 = d.0.max(wrapped_diff(r.field[i], -m.p1[i]));
        d.1 = d.1.max((r.noise[i] - m.dp1[i]).abs());
        d.2 = d.2.max((r.relres[i] - m.relres[i] / relres_scale).abs());
    }
    d
}

#[test]
fn fit_ppm_complex_te_matches_medi() {
    for (k, c) in cases().iter().enumerate() {
        let r = run(c, fit_ppm_complex_te);
        let spacing = c.tes[1] - c.tes[0];
        let (field, noise, relres) = max_diffs(&r, &c.te_fit, spacing);
        // phase0 is the phase at TE₁ here and p0·(TE₂ − TE₁) at TE = 0 in MATLAB: the slope between
        // them, in rad/s, must be the fitted field.
        let mut phase0 = 0.0f64;
        for i in 0..r.field.len() {
            let slope = (-r.phase0[i] - c.te_fit.p0[i] / spacing) / c.tes[0];
            phase0 = phase0.max(wrapped_diff(slope * spacing, -r.field[i]));
        }
        let noise_max = c.te_fit.dp1.iter().cloned().fold(0.0, f64::max);
        eprintln!(
            "case {k} TE {:?}: iterations {} (MATLAB {}), max |Δfield| {field:.2e} rad, max |Δnoise| {noise:.2e} rad \
             (max noise {noise_max:.2e}), max |Δrelres| {relres:.2e}, phase0 slope {phase0:.2e} rad",
            c.tes, r.iterations, c.iter,
        );
        assert_eq!(r.iterations, c.iter, "case {k}: iteration count");
        assert!(field < 1e-9, "case {k}: field {field:e}");
        assert!(noise < 1e-12 * noise_max.max(1.0), "case {k}: noise {noise:e}");
        assert!(relres < 1e-9, "case {k}: relres {relres:e}");
        assert!(phase0 < 1e-6, "case {k}: phase0 {phase0:e}");
    }
}

#[test]
fn on_even_echoes_the_te_fit_matches_the_index_fit() {
    let mut seen = false;
    for (k, c) in cases().iter().enumerate() {
        let Some(q) = &c.index_fit else { continue };
        seen = true;
        let a = run(c, fit_ppm_complex);
        let b = run(c, fit_ppm_complex_te);
        // QSM.rs's index fit against MATLAB's (the existing port, on this phantom)
        let (field, noise, relres) = max_diffs(&a, q, 1.0);
        eprintln!("case {k}: fit_ppm_complex vs Fit_ppm_complex: field {field:.2e}, noise {noise:.2e}, relres {relres:.2e}");
        assert!(field < 1e-9 && noise < 1e-12 && relres < 1e-9);
        // MATLAB's two fits, and QSM.rs's two fits, on the same even echoes
        let (mut mm, mut rr, mut nn) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..a.field.len() {
            mm = mm.max(wrapped_diff(q.p1[i], c.te_fit.p1[i]));
            rr = rr.max(wrapped_diff(a.field[i], b.field[i]));
            nn = nn.max((a.noise[i] - b.noise[i]).abs());
        }
        eprintln!("case {k}: Fit_ppm_complex vs Fit_ppm_complex_TE (MATLAB) field {mm:.2e}; \
                   fit_ppm_complex vs fit_ppm_complex_te field {rr:.2e}, noise {nn:.2e}");
        assert!(rr < 1e-8 && nn < 1e-12, "case {k}");
    }
    assert!(seen, "the fixture has an evenly spaced case");
}
