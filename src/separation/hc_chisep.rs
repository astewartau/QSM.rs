//! HC-ChiSep: hollow-cylinder χ-separation with signal-derived fiber orientation.
//!
//! HC-ChiSep separates paramagnetic (χ+, iron) and diamagnetic (χ−, myelin)
//! susceptibility from a conventional QSM (χ_total), an R2' map, and multi-echo
//! GRE magnitude — deriving white-matter fibre orientation from the magnitude's
//! multi-compartment interference pattern (Wharton & Bowtell hollow-cylinder
//! model) rather than requiring DTI.
//!
//! The port follows QSM-CI's `algorithms/hc-chisep-qsmci/recon.py` at `db79def` (2026-09-14,
//! "declare Dr+/Dr- and gate the WM branch on protocol adequacy"; unchanged to 1330f51), in its
//! default `HCCHISEP_MODE=headline`. The pipeline is:
//! 1. **Relaxivities** (`recon.py:467-492`). Dr+ is the field-scaled empirical
//!    `137·B0/3` Hz/ppm (Shin et al. 2021) unless self-calibration is asked for
//!    ([`HcChisepParams::self_calibrate_dr_pos`], the reference's `HCCHISEP_DRP=auto`): the 5th
//!    percentile of `R2'/χ_total` over mask voxels with `χ_total > 0.02` ppm, used only when more
//!    than 5000 voxels qualify and the result lies within 0.3–3× the published value. Dr− is
//!    Dr+ (the co-located Shin convention) or 0 (the Ridani convention,
//!    [`HcChisepDrNeg::Zero`], the reference's `HCCHISEP_DRN=0`).
//! 2. **Closed-form two-source solve** (`recon.py:494-498, 553-557`). From
//!    `R2' = Dr+·χ+ + Dr−·|χ−|` and `χ_total = χ+ − |χ−|`:
//!    `χ+ = max((R2' + Dr−·χ_total)/(Dr+ + Dr−), 0)`, `|χ−| = χ+ − χ_total`; where that gives
//!    |χ−| < 0, χ+ = max(χ_total, 0). Dr− = 0 gives χ+ = R2'/Dr+; Dr− = Dr+ gives the mean of
//!    R2'/Dr+ and χ_total. This is the non-WM branch.
//! 3. **Protocol gate** (`recon.py:273-299, 570-579`). The WM branch runs only if the echo train
//!    can resolve the myelin-water pool: `TE_max − TE_min ≥ 3·T2_M` and `TE_max ≥ 3.5·T2_M`
//!    (30 and 35 ms for `T2_M` = 10 ms). Otherwise the closed form is the result everywhere. The
//!    reference measured this on its chisep-mc phantom (a simulated beat), decimating the echo
//!    train: WM-vs-single-compartment separability AUC 0.57 at an 18 ms span, 0.58 at 24, 0.63
//!    at 30 and 0.72–0.77 at 36 (`recon.py:273-279`). The reference's diagnostic `HCCHISEP_FORCE_WM=1`
//!    (`recon.py:67-68, 572`) skips the gate; here it is [`HcChisepParams::force_wm_branch`].
//! 4. **WM-likeness (beat) weighting** — a soft weight `w` from a hollow-cylinder
//!    vs mono-exponential model-selection test on the magnitude decay, gated by
//!    χ_total sign. Voxels whose magnitude shows the multi-compartment "beat" and
//!    are diamagnetic-leaning get `w → 1`. If fewer than 1 % of mask voxels have `w > 0.5`,
//!    the closed form is the result everywhere.
//! 5. **θ + MWF grid fit** — for supported voxels, fibre angle θ and myelin-water
//!    fraction (MWF) are found by an R2'-anchored grid search over the hollow-
//!    cylinder magnitude library, then spatially regularised.
//! 6. **Separation** — in WM, |χ−| = K_χ·MWF (myelin-content ↔ MWF anchor,
//!    0.038 ppm ↔ MWF 0.12), χ+ = χ_total + |χ−| shrunk toward a self-calibrated
//!    median; the two branches are blended by `w`.
//!
//! All the reference's env-gated optional regularisers (TV/guided joint inversion,
//! R2' denoise, hard constraint) are **off** in headline mode and are omitted here.
//!
//! Inputs are in the project's standard units — χ_total in ppm, R2' in Hz, TE in
//! seconds, B0 in Tesla — and outputs follow the χ-separation sign convention
//! (χ+ ≥ 0, χ− ≤ 0, χ_total = χ+ + χ−).
//!
//! # Defaults
//!
//! The defaults are the reference's: fixed Dr+ = 137·B0/3, Dr− = Dr+, and the protocol gate.
//! `recon.py`'s header (lines 19-23) and `algorithm.yml` (`drp`, `drn`) give the reasons.
//! Self-calibration recovers the generator's constant on a noiseless phantom whose R2' is exact,
//! but with an estimated R2' it spans 241–755 Hz/ppm on one dataset. With Dr− = 0, χ+ is read
//! from R2' alone; with Dr− = Dr+ it averages R2'/Dr+ and χ_total, which the reference measured
//! on its chisep-mc phantom as worse with the true R2' (mean MSPE 2.69 vs 0.78 for Dr− = 0) but
//! better once R2' is estimated (1.94 vs 8.54) and when Dr+ is mis-specified. Self-calibration,
//! Dr− = 0 and skipping the gate are options, as in the reference; all three together
//! (`self_calibrate_dr_pos`, [`HcChisepDrNeg::Zero`], `force_wm_branch`) are the reference before
//! `db79def`.
//!
//! # Agreement with the reference
//!
//! `tests/hc_chisep_qsmci_parity.rs` compares this port with the reference container's own
//! output (`tests/data/hc_chisep_qsmci_small.py`) on a 24×24×12 synthetic case at 7 T with a
//! white-matter slab, at the defaults, `HCCHISEP_DRN=0`, `HCCHISEP_DRP=auto`, both, an echo
//! train below the gate, and that echo train with all three options of the reference before
//! `db79def` (`DRP=auto DRN=0 FORCE_WM=1`). The closed form agrees to float32 rounding (NRMSE 4e-8 χ+, 1e-7 |χ−|).
//! With the white-matter branch, NRMSE is 4–7e-4 (χ+) and 0.8–1.5e-3 (|χ−|), at most 2.2e-4
//! ppm in a voxel: the reference works in float32 (inputs, filters and the grid search's matrix
//! product) and this port in f64. The same `recon.py` switched to float64 agrees with this port
//! to NRMSE 3e-8.
//!
//! # Reference pipeline
//!
//! There is no published paper. The reference is the QSM-CI submission
//! (`algorithms/hc-chisep-qsmci/recon.py` and `algorithm.yml` in QSMxT/QSM-CI), which runs in
//! QSM-CI's isolated χ-separation stage on a provided χ_total, R2' and multi-echo magnitude.
//! That stage prescribes no masking, unwrapping, background removal or QSM method.
//!
//! Reference:
//! Wharton, S. & Bowtell, R. (2012). "Fiber orientation-dependent white matter
//! contrast in gradient echo MRI." PNAS 109(45):18559-18564. HC-ChiSep is the
//! QSM-CI submission building on this biophysical model.

use super::DR_SHIN_2021;
use crate::Grid;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use std::f64::consts::PI;

/// Reduced gyromagnetic ratio (Hz/T) used by the hollow-cylinder model: the reference
/// implementation's value (qsm-forward's `GAMMA_BAR`), not `crate::constants`. Keep it.
const GAMMA_BAR: f64 = 42.577e6;

// --- Hollow-cylinder white-matter model constants (Wharton & Bowtell Table 3) ---
const CHI_I: f64 = -0.06e-6; // isotropic susceptibility
const CHI_A: f64 = -0.10e-6; // anisotropic susceptibility
const E_EXCH: f64 = 0.02e-6; // isotropic exchange offset
const G_RATIO: f64 = 0.7;
const T2_M: f64 = 10e-3; // myelin-water T2 (s)
const T2_A: f64 = 64e-3; // axonal-water T2 (s)
const T2_E: f64 = 48e-3; // extra-axonal-water T2 (s)
const F_AXON: f64 = 0.55; // axonal fraction of non-myelin water

// --- Myelin-content anchor & MWF bounds ---
const CHI_NEG_REF: f64 = 0.038; // ppm |χ−| at reference MWF
const MWF_REF: f64 = 0.12;
const MWF_MIN: f64 = 0.03;
const MWF_MAX: f64 = 0.25;

// --- Locked hyperparameters (headline mode) ---
const SMOOTH_CLS: [f64; 2] = [0.75, 1.0]; // classification smoothing sigmas
const SMOOTH_FIT: f64 = 1.0;
const W_CENTER: f64 = 1.5;
const W_SCALE: f64 = 0.3;
const CHI_GATE_C: f64 = 0.01;
const CHI_GATE_S: f64 = 0.01;
const LAM: f64 = 0.7;
const NCONV_SIGMA: f64 = 1.5;
const W_SUPPORT: f64 = 0.02;
const NO_BEAT_FRAC: f64 = 0.01;
/// Required `TE_max − TE_min` for the WM branch, in myelin-water T2 units (30 ms);
/// `recon.py:280` `SPAN_MIN_T2M`.
const SPAN_MIN_T2M: f64 = 3.0;
/// Required `TE_max` for the WM branch, in myelin-water T2 units (35 ms); `recon.py:281`
/// `TEMAX_MIN_T2M`.
const TEMAX_MIN_T2M: f64 = 3.5;

/// `K_χ`: ppm of |χ−| per unit MWF (= CHI_NEG_REF / MWF_REF).
const K_CHI: f64 = CHI_NEG_REF / MWF_REF;

// θ and MWF grids.
const NT: usize = 61; // 0 .. 90 step 1.5
const NM: usize = 45; // 0.03 .. 0.25 step 0.005

/// Dr−, the diamagnetic relaxivity of the closed-form branch (module docs, stage 1).
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcChisepDrNeg {
    /// Dr− = Dr+, the co-located convention of Shin et al. 2021: the closed form averages
    /// R2'/Dr+ and χ_total. The reference's default (`HCCHISEP_DRN=drp`, `recon.py:490-491`).
    SameAsDrPos,
    /// Dr− = 0, the Ridani convention: all R2' outside white matter is paramagnetic, so
    /// χ+ = R2'/Dr+. The reference's `HCCHISEP_DRN=0`.
    Zero,
}

/// Parameters for [`hc_chisep`].
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Debug)]
pub struct HcChisepParams {
    /// Main field strength in tesla. Default 7.0, the reference's fallback when `params.json`
    /// has no `B0` (`recon.py:450`); the pipeline sets it from the scan.
    pub b0: f64,
    /// Spin-echo echo times in seconds (empty = no SE evidence used). Default empty; the
    /// reference reads `se_TE` from `params.json` and uses it only with `se_magnitude.nii.gz`
    /// (`recon.py:452, 580-581`).
    pub se_echo_times: Vec<f64>,
    /// Paramagnetic relaxivity Dr+ at 3 T in Hz/ppm, scaled by `b0/3`. Default
    /// [`DR_SHIN_2021`] (137), the reference's `137.0 * B0 / 3.0` (`recon.py:468`). With
    /// [`self_calibrate_dr_pos`](Self::self_calibrate_dr_pos) it is the fallback and the centre
    /// of the plausibility range.
    pub dr_pos_3t: f64,
    /// Estimate Dr+ from the data instead of using `dr_pos_3t·b0/3`: the 5th percentile of
    /// `R2'/χ_total` over mask voxels with `χ_total > 0.02` ppm, if more than 5000 qualify and it
    /// lies within 0.3–3× `dr_pos_3t·b0/3`, else `dr_pos_3t·b0/3`. Default `false`, the
    /// reference's default; `true` is its `HCCHISEP_DRP=auto` (`recon.py:469-481`).
    pub self_calibrate_dr_pos: bool,
    /// Diamagnetic relaxivity Dr− of the closed form. Default
    /// [`HcChisepDrNeg::SameAsDrPos`], the reference's `HCCHISEP_DRN` default `drp`
    /// (`recon.py:490-491`).
    pub dr_neg: HcChisepDrNeg,
    /// R2' bin width in Hz for the anchored grid search. Default 0.25, the reference's
    /// `AnchoredFitter.fit` default `bin_hz=0.25` (`recon.py:209`).
    pub bin_hz: f64,
    /// Run the white-matter branch even when the echo train is below the protocol gate
    /// (module docs, stage 3). Default `false`, the reference's default; `true` is its
    /// `HCCHISEP_FORCE_WM=1` (`recon.py:67-68, 572`), which it calls diagnostic only, because on
    /// a short echo train the model-selection statistic cannot tell a myelin beat from static
    /// dephasing.
    pub force_wm_branch: bool,
}

impl Default for HcChisepParams {
    fn default() -> Self {
        Self {
            b0: 7.0,
            se_echo_times: Vec::new(),
            dr_pos_3t: DR_SHIN_2021,
            self_calibrate_dr_pos: false,
            dr_neg: HcChisepDrNeg::SameAsDrPos,
            bin_hz: 0.25,
            force_wm_branch: false,
        }
    }
}

/// HC-ChiSep source separation from a QSM, an R2' map and multi-echo magnitude.
///
/// # Arguments
/// * `chi_total` — Conventional QSM χ_total in **ppm** (`nx·ny·nz`, column-major).
/// * `r2prime` — R2' map in **Hz** (`nx·ny·nz`).
/// * `magnitude` — Multi-echo GRE magnitude, flattened as `(n_voxels, n_echoes)`
///   in row-major order (echo fastest per voxel). Normalised per voxel internally.
/// * `echo_times` — GRE echo times in **seconds** (`n_echoes`).
/// * `se_magnitude` — Optional multi-echo spin-echo magnitude, `(n_voxels,
///   n_se_echoes)`; used as soft MWF/pool-T2 evidence when present (with
///   `params.se_echo_times`).
/// * `mask` — Binary brain mask (`nx·ny·nz`, 1 = inside).
/// * `grid` — Volume dimensions and voxel sizes.
/// * `params` — See [`HcChisepParams`].
/// * `progress` — Progress callback `(stage_done, stage_total)`.
///
/// # Returns
/// `(chi_pos, chi_neg, chi_total)` in ppm, restricted to `mask` — matching the
/// χ-separation convention: `chi_pos` ≥ 0 (paramagnetic), `chi_neg` ≤ 0
/// (diamagnetic, signed), and `chi_total = chi_pos + chi_neg`.
#[allow(clippy::too_many_arguments)]
pub fn hc_chisep(
    chi_total: &[f64],
    r2prime: &[f64],
    magnitude: &[f64],
    echo_times: &[f64],
    se_magnitude: Option<&[f64]>,
    mask: &[u8],
    grid: &Grid,
    params: &HcChisepParams,
    mut progress: impl FnMut(usize, usize),
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let dims = grid.dims;
    let n = dims.0 * dims.1 * dims.2;
    let ne = echo_times.len();
    assert_eq!(chi_total.len(), n, "chi_total length must match grid");
    assert_eq!(r2prime.len(), n, "r2prime length must match grid");
    assert_eq!(
        magnitude.len(),
        n * ne,
        "magnitude must be n_voxels * n_echoes"
    );
    assert_eq!(mask.len(), n, "mask length must match grid");

    let b0 = params.b0;

    // Convert the voxel-major public inputs (i*ne + e) to echo-major contiguous
    // per-echo volumes (e*n + i) so the spatial filters and gathers are simple.
    let mag_em = to_echo_major(magnitude, n, ne);
    let se_e_len = params.se_echo_times.len();
    let se_em: Option<Vec<f64>> = match se_magnitude {
        Some(s) if se_e_len >= 2 && s.len() == n * se_e_len => Some(to_echo_major(s, n, se_e_len)),
        _ => None,
    };

    let n_stages = 5;
    let mut stage = 0usize;
    let tick = |s: &mut usize, p: &mut dyn FnMut(usize, usize)| {
        *s += 1;
        p(*s, n_stages);
    };

    // --- Stage 1: relaxivities (recon.py:467-492) -----------------------------
    let dr_default = params.dr_pos_3t * b0 / 3.0;
    let dr_pos = if params.self_calibrate_dr_pos {
        let ratios: Vec<f64> = (0..n)
            .filter(|&i| mask[i] != 0 && chi_total[i] > 0.02)
            .map(|i| r2prime[i] / chi_total[i])
            .collect();
        if ratios.len() > 5000 {
            let p5 = percentile(&ratios, 5.0);
            if (0.3 * dr_default..=3.0 * dr_default).contains(&p5) {
                p5
            } else {
                dr_default
            }
        } else {
            dr_default
        }
    } else {
        dr_default
    };
    let dr_neg = match params.dr_neg {
        HcChisepDrNeg::SameAsDrPos => dr_pos,
        HcChisepDrNeg::Zero => 0.0,
    };
    tick(&mut stage, &mut progress);

    // --- Stage 2: closed-form two-source solve (non-WM branch) ---------------
    // recon.py:498 and 553-557: cf_pos = clip((R2' + Dr-·χ_total)/(Dr+ + Dr-), 0),
    // cf_neg = clip(cf_pos - χ_total, 0) with the χ_total-consistency fix where the pair is
    // inconsistent. cf_neg is a positive magnitude here.
    let mut cf_pos = vec![0.0_f64; n];
    let mut cf_neg = vec![0.0_f64; n];
    for i in 0..n {
        let p = ((r2prime[i] + dr_neg * chi_total[i]) / (dr_pos + dr_neg)).max(0.0);
        let neg = p - chi_total[i];
        if neg < 0.0 {
            cf_pos[i] = chi_total[i].max(0.0);
        } else {
            cf_pos[i] = p;
        }
        cf_neg[i] = (cf_pos[i] - chi_total[i]).max(0.0);
    }
    tick(&mut stage, &mut progress);

    // --- Stage 3: protocol gate (recon.py:570-579) --------------------------
    // An echo train that cannot resolve the myelin-water pool gets the closed form everywhere.
    if !params.force_wm_branch && !protocol_supports_beat(echo_times) {
        return finish(&cf_pos, &cf_neg, mask, n);
    }

    // Build the anchored fitter (hollow-cylinder magnitude library).
    let fitter = AnchoredFitter::new(echo_times, b0, &params.se_echo_times);
    let have_se = se_em.is_some() && fitter.seml.is_some();
    let se_e = params.se_echo_times.len();

    // Brain voxel indices.
    let bii: Vec<usize> = (0..n).filter(|&i| mask[i] != 0).collect();
    if bii.is_empty() {
        return finish(&cf_pos, &cf_neg, mask, n);
    }
    let rho_b: Vec<f64> = bii.iter().map(|&i| r2prime[i]).collect();

    // --- Stage 4: WM-likeness (beat) weighting -------------------------------
    // For each classification smoothing scale, fit the HC library and compare its
    // SSE to a mono-exponential fit; take the elementwise-best log-ratio.
    let maskf: Vec<f64> = mask.iter().map(|&m| m as f64).collect();
    let mut lr_best: Option<Vec<f64>> = None;
    for &s in &SMOOTH_CLS {
        let m_s = smooth_stack(&mag_em, dims, ne, s);
        let sn = gather_normalised(&m_s, &bii, ne);
        let (_t, _m, sse_hc) = fitter.fit(&sn, &rho_b, None, None, params.bin_hz);
        let mut num = sse_hc;
        let mut den: Vec<f64> = (0..bii.len())
            .map(|v| mono_sse(&sn[v * ne..v * ne + ne], echo_times))
            .collect();
        if have_se {
            let se_s = smooth_stack(se_em.as_ref().unwrap(), dims, se_e, s);
            let sen = gather_normalised(&se_s, &bii, se_e);
            let seml = fitter.seml.as_ref().unwrap();
            for v in 0..bii.len() {
                // min over MWF of SE pool SSE
                let mut best = f64::INFINITY;
                for mi in 0..NM {
                    let mut acc = 0.0;
                    for e in 0..se_e {
                        let d = sen[v * se_e + e] - seml[mi * se_e + e];
                        acc += d * d;
                    }
                    best = best.min(acc);
                }
                num[v] += best;
                den[v] += mono_sse(&sen[v * se_e..v * se_e + se_e], &params.se_echo_times);
            }
        }
        let lr: Vec<f64> = (0..bii.len())
            .map(|v| (num[v] / den[v].max(1e-12)).max(1e-6).log10())
            .collect();
        lr_best = Some(match lr_best {
            None => lr,
            Some(prev) => (0..bii.len()).map(|v| prev[v].min(lr[v])).collect(),
        });
    }
    let lr_best = lr_best.unwrap();

    // lr_med = median_filter(volmap(lr_best, fill=10.0), 3)
    let lr_vol = volmap(&lr_best, &bii, n, 10.0);
    let lr_med = median_filter_3(&lr_vol, dims);

    // chs = NC-smoothed χ_total (gaussian(χ·mask,1)/gaussian(mask,1)).
    let chi_masked: Vec<f64> = (0..n).map(|i| chi_total[i] * maskf[i]).collect();
    let chs_num = gaussian_filter_3d(&chi_masked, dims, 1.0);
    let chs_den = gaussian_filter_3d(&maskf, dims, 1.0);
    let chs: Vec<f64> = (0..n).map(|i| chs_num[i] / chs_den[i].max(1e-6)).collect();

    // w = sigmoid(lr) * sigmoid(chi), masked.
    let mut w = vec![0.0_f64; n];
    for i in 0..n {
        let s1 = 1.0 / (1.0 + ((lr_med[i] - W_CENTER) / W_SCALE).exp());
        let s2 = 1.0 / (1.0 + ((chs[i] - CHI_GATE_C) / CHI_GATE_S).exp());
        w[i] = s1 * s2 * maskf[i];
    }
    let beat_frac = {
        let cnt = bii.iter().filter(|&&i| w[i] > 0.5).count();
        cnt as f64 / bii.len() as f64
    };
    tick(&mut stage, &mut progress);
    if beat_frac < NO_BEAT_FRAC {
        // No detectable beat anywhere → closed-form everywhere.
        return finish(&cf_pos, &cf_neg, mask, n);
    }

    // --- Stage 5: θ + MWF grid fit on supported voxels -----------------------
    let sii: Vec<usize> = bii.iter().cloned().filter(|&i| w[i] > W_SUPPORT).collect();
    let rho_s: Vec<f64> = sii.iter().map(|&i| r2prime[i]).collect();

    let m_fit = smooth_stack(&mag_em, dims, ne, SMOOTH_FIT);
    let sn_sm = gather_normalised(&m_fit, &sii, ne);
    let sn_raw = gather_normalised(&mag_em, &sii, ne);
    let (sen_sm, sen_raw) = if have_se {
        let se = se_em.as_ref().unwrap();
        let se_fit = smooth_stack(se, dims, se_e, SMOOTH_FIT);
        (
            Some(gather_normalised(&se_fit, &sii, se_e)),
            Some(gather_normalised(se, &sii, se_e)),
        )
    } else {
        (None, None)
    };

    // θ from the smoothed magnitude, spatially regularised (median, fill 45°).
    let (th_sm, _m_sm, _s_sm) = fitter.fit(&sn_sm, &rho_s, sen_sm.as_deref(), None, params.bin_hz);
    // Non-supported voxels filled with 45° before the median (matches the ref).
    let th_fill = volmap(&th_sm, &sii, n, 45.0);
    let th_reg = median_filter_3(&th_fill, dims);
    let th_pin: Vec<f64> = sii.iter().map(|&i| th_reg[i]).collect();

    // MWF from raw and smoothed magnitude, θ pinned; average with the physics bound.
    let (_t1, mw_raw, _s1) = fitter.fit(
        &sn_raw,
        &rho_s,
        sen_raw.as_deref(),
        Some(&th_pin),
        params.bin_hz,
    );
    let (_t2, mw_sm, _s2) = fitter.fit(
        &sn_sm,
        &rho_s,
        sen_sm.as_deref(),
        Some(&th_pin),
        params.bin_hz,
    );
    let mw_est: Vec<f64> = (0..sii.len())
        .map(|v| {
            let bnd = (-chi_total[sii[v]] / K_CHI).clamp(MWF_MIN, MWF_MAX);
            0.5 * (mw_raw[v].max(bnd) + mw_sm[v].max(bnd))
        })
        .collect();
    let mw_vol = volmap(&mw_est, &sii, n, 0.0);

    // Confidence-weighted normalised convolution of MWF.
    let wv: Vec<f64> = w.iter().map(|&x| x.clamp(0.0, 1.0)).collect();
    let mw_w: Vec<f64> = (0..n).map(|i| mw_vol[i] * wv[i]).collect();
    let mw_num = gaussian_filter_3d(&mw_w, dims, NCONV_SIGMA);
    let mw_den = gaussian_filter_3d(&wv, dims, NCONV_SIGMA);
    let mw_reg: Vec<f64> = (0..n).map(|i| mw_num[i] / mw_den[i].max(1e-3)).collect();
    tick(&mut stage, &mut progress);

    // --- Stage 6: separation + blend -----------------------------------------
    let route: Vec<f64> = (0..n).map(|i| chi_total[i] + K_CHI * mw_reg[i]).collect();
    let conf: Vec<usize> = (0..n).filter(|&i| w[i] > 0.5).collect();
    let c0 = if conf.len() > 100 {
        let vals: Vec<f64> = conf.iter().map(|&i| route[i].max(0.0)).collect();
        median(&vals)
    } else {
        0.005
    };
    let mut chi_pos = vec![0.0_f64; n];
    let mut chi_neg = vec![0.0_f64; n];
    let mut chi_out = vec![0.0_f64; n];
    for i in 0..n {
        if mask[i] == 0 {
            continue;
        }
        let wm_pos = (LAM * route[i] + (1.0 - LAM) * c0).max(0.0);
        let wm_neg = (wm_pos - chi_total[i]).max(0.0);
        let pos = w[i] * wm_pos + (1.0 - w[i]) * cf_pos[i];
        let neg = w[i] * wm_neg + (1.0 - w[i]) * cf_neg[i];
        chi_pos[i] = pos;
        chi_neg[i] = -neg; // signed χ− ≤ 0
        chi_out[i] = pos - neg;
    }
    tick(&mut stage, &mut progress);
    (chi_pos, chi_neg, chi_out)
}

/// Whether the echo train (seconds) can resolve the multi-compartment signature the WM branch
/// reads (`recon.py:284-299`, `protocol_supports_beat`): `TE_max − TE_min ≥ 3·T2_M` and
/// `TE_max ≥ 3.5·T2_M`. See the module docs, stage 3.
fn protocol_supports_beat(echo_times: &[f64]) -> bool {
    let te_max = echo_times.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let te_min = echo_times.iter().cloned().fold(f64::INFINITY, f64::min);
    !(te_max - te_min < SPAN_MIN_T2M * T2_M || te_max < TEMAX_MIN_T2M * T2_M)
}

/// Emit the closed-form branch as the final result (χ+ ≥ 0, χ− ≤ 0 signed).
fn finish(cf_pos: &[f64], cf_neg: &[f64], mask: &[u8], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut chi_pos = vec![0.0_f64; n];
    let mut chi_neg = vec![0.0_f64; n];
    let mut chi_out = vec![0.0_f64; n];
    for i in 0..n {
        if mask[i] != 0 {
            chi_pos[i] = cf_pos[i];
            chi_neg[i] = -cf_neg[i];
            chi_out[i] = cf_pos[i] - cf_neg[i];
        }
    }
    (chi_pos, chi_neg, chi_out)
}

// ---------------------------------------------------------------------------
// Hollow-cylinder model + anchored grid-search fitter.
// ---------------------------------------------------------------------------

/// Compartment frequencies (Hz) for fibre-to-B0 angle `theta` (radians).
/// Returns `(Δf_myelin, Δf_axon, Δf_extra)`; extra-axonal is exactly 0.
fn hc_compartment_freqs(theta: f64, b0: f64) -> (f64, f64) {
    let s2 = theta.sin() * theta.sin();
    let w0 = GAMMA_BAR * b0;
    let ln_term = 0.75 * CHI_A * (1.0 / G_RATIO).ln() * s2;
    let f_my = w0
        * (CHI_I * (2.0 / 3.0 - s2) / 2.0
            + CHI_A * (1.0 / 12.0 - 5.0 / 12.0 * s2)
            + ln_term
            + E_EXCH);
    let f_ax = w0 * ln_term;
    (f_my, f_ax)
}

/// |complex hollow-cylinder GRE magnitude| at echo time `te` (s), angle `theta`
/// (rad), myelin-water fraction `mwf`, and mesoscopic reversible rate `r2p_meso`.
fn hc_wm_signal_mag(te: f64, theta: f64, b0: f64, mwf: f64, r2p_meso: f64) -> f64 {
    let f_m = mwf;
    let rest = 1.0 - f_m;
    let f_a = rest * F_AXON;
    let f_e = rest * (1.0 - F_AXON);
    let (dfm, dfa) = hc_compartment_freqs(theta, b0);
    let (mut re, mut im) = (0.0, 0.0);
    let terms = [(f_m, T2_M, dfm), (f_a, T2_A, dfa), (f_e, T2_E, 0.0)];
    for (f, t2, df) in terms {
        let amp = f * (-te / t2).exp();
        let ph = 2.0 * PI * df * te;
        re += amp * ph.cos();
        im += amp * ph.sin();
    }
    let mag = (re * re + im * im).sqrt();
    mag * (-r2p_meso * te).exp()
}

/// Spin-echo WM magnitude factor (offsets refocused → real pool-T2 mixture).
fn hc_wm_se_signal(te: f64, mwf: f64) -> f64 {
    let rest = 1.0 - mwf;
    mwf * (-te / T2_M).exp()
        + rest * F_AXON * (-te / T2_A).exp()
        + rest * (1.0 - F_AXON) * (-te / T2_E).exp()
}

/// Mono-exp-equivalent reversible rate the beat itself contributes (Hz):
/// weighted-LS slope of `log(|GRE|/SE)` vs centred TE, negated and clamped ≥ 0.
fn hc_wm_r2prime(theta: f64, mwf: f64, tes: &[f64], b0: f64) -> f64 {
    let tbar = tes.iter().sum::<f64>() / tes.len() as f64;
    let denom: f64 = tes.iter().map(|&t| (t - tbar) * (t - tbar)).sum();
    let mut acc = 0.0;
    for &te in tes {
        let gre = hc_wm_signal_mag(te, theta, b0, mwf, 0.0);
        let se = hc_wm_se_signal(te, mwf).max(1e-12);
        let ratio = (gre / se).max(1e-12);
        acc += ratio.ln() * (te - tbar);
    }
    (-acc / denom).max(0.0)
}

/// Precomputed hollow-cylinder magnitude library over the (θ, MWF) grid.
struct AnchoredFitter {
    e: usize,
    /// `Pn[ (ti*NM + mi)*E + e ]` — first-echo-normalised magnitude library.
    pn: Vec<f64>,
    /// `H[ ti*NM + mi ]` — R2'_hc per grid point (Hz).
    h: Vec<f64>,
    /// `dte[e] = TE[e] - TE[0]`.
    dte: Vec<f64>,
    /// Optional SE library `SEml[ mi*se_e + e ]` (first-SE-normalised).
    seml: Option<Vec<f64>>,
}

impl AnchoredFitter {
    fn new(tes: &[f64], b0: f64, se_tes: &[f64]) -> Self {
        let e = tes.len();
        let mut pn = vec![0.0_f64; NT * NM * e];
        let mut h = vec![0.0_f64; NT * NM];
        for ti in 0..NT {
            let theta = (ti as f64 * 1.5).to_radians();
            for mi in 0..NM {
                let mwf = MWF_MIN + mi as f64 * 0.005;
                let base = (ti * NM + mi) * e;
                let first = hc_wm_signal_mag(tes[0], theta, b0, mwf, 0.0).max(1e-30);
                for (k, &te) in tes.iter().enumerate() {
                    pn[base + k] = hc_wm_signal_mag(te, theta, b0, mwf, 0.0) / first;
                }
                h[ti * NM + mi] = hc_wm_r2prime(theta, mwf, tes, b0);
            }
        }
        let dte: Vec<f64> = tes.iter().map(|&t| t - tes[0]).collect();
        let seml = if se_tes.len() >= 2 {
            let se_e = se_tes.len();
            let mut m = vec![0.0_f64; NM * se_e];
            for mi in 0..NM {
                let mwf = MWF_MIN + mi as f64 * 0.005;
                let first = hc_wm_se_signal(se_tes[0], mwf).max(1e-30);
                for (k, &te) in se_tes.iter().enumerate() {
                    m[mi * se_e + k] = hc_wm_se_signal(te, mwf) / first;
                }
            }
            Some(m)
        } else {
            None
        };
        Self {
            e,
            pn,
            h,
            dte,
            seml,
        }
    }

    /// Anchored grid search. `sig_n` is `(N, E)` first-echo-normalised; `rho` is
    /// R2' per voxel (Hz). Returns `(theta_deg, mwf, sse)` per voxel.
    fn fit(
        &self,
        sig_n: &[f64],
        rho: &[f64],
        se_n: Option<&[f64]>,
        theta_pin: Option<&[f64]>,
        bin_hz: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let e = self.e;
        let n = rho.len();
        let l = NT * NM;

        // Per-voxel SE SSE (N, NM), if SE evidence is present.
        let se_e = se_n.map(|s| s.len() / n).unwrap_or(0);
        let sse_se: Option<Vec<f64>> = match (se_n, &self.seml) {
            (Some(sn), Some(seml)) => {
                let mut out = vec![0.0_f64; n * NM];
                for v in 0..n {
                    for mi in 0..NM {
                        let mut acc = 0.0;
                        for k in 0..se_e {
                            let d = sn[v * se_e + k] - seml[mi * se_e + k];
                            acc += d * d;
                        }
                        out[v * NM + mi] = acc;
                    }
                }
                Some(out)
            }
            _ => None,
        };

        // Group voxel indices by rho bin.
        use std::collections::HashMap;
        let mut groups: HashMap<i64, Vec<usize>> = HashMap::new();
        for (v, &r) in rho.iter().enumerate() {
            // recon.py:216 uses np.round, which rounds halves to even.
            let b = (r.clamp(0.0, 200.0) / bin_hz).round_ties_even() as i64;
            groups.entry(b).or_default().push(v);
        }

        let group_vec: Vec<(i64, Vec<usize>)> = groups.into_iter().collect();
        // Solve each bin (parallel), scatter results back.
        let per_bin: Vec<Vec<(usize, f64, f64, f64)>> = maybe_par_iter!(group_vec)
            .map(|(b, vs)| {
                // Candidate curves for this bin: Pn · exp(-max(b·bin_hz - H, 0)·dte).
                let mut flat = vec![0.0_f64; l * e];
                let mut m2 = vec![0.0_f64; l];
                let mut bad = vec![false; l];
                let rho_bin = *b as f64 * bin_hz;
                for li in 0..l {
                    let meso = rho_bin - self.h[li];
                    bad[li] = meso < -1.0;
                    let decay = meso.max(0.0);
                    let mut acc = 0.0;
                    for k in 0..e {
                        let val = self.pn[li * e + k] * (-decay * self.dte[k]).exp();
                        flat[li * e + k] = val;
                        acc += val * val;
                    }
                    m2[li] = 0.5 * acc;
                }
                let all_bad = bad.iter().all(|&x| x);

                let mut out = Vec::with_capacity(vs.len());
                for &v in vs {
                    let sig = &sig_n[v * e..v * e + e];
                    let se_row = sse_se.as_ref().map(|s| &s[v * NM..v * NM + NM]);
                    let pin_row = theta_pin.map(|tp| {
                        // recon.py:237: np.round (halves to even).
                        ((tp[v] / 1.5).round_ties_even() as isize).clamp(0, NT as isize - 1) as usize
                    });

                    let (mut best_score, mut best_l) = (f64::NEG_INFINITY, 0usize);
                    let (lo, hi) = match pin_row {
                        Some(r) => (r * NM, r * NM + NM),
                        None => (0, l),
                    };
                    for li in lo..hi {
                        if bad[li] && !all_bad {
                            continue;
                        }
                        let mut s = -m2[li];
                        for k in 0..e {
                            s += sig[k] * flat[li * e + k];
                        }
                        if let Some(se_row) = se_row {
                            s -= 0.5 * se_row[li % NM];
                        }
                        if s > best_score {
                            best_score = s;
                            best_l = li;
                        }
                    }
                    // True SSE at the winner.
                    let mut sse = 0.0;
                    for k in 0..e {
                        let d = sig[k] - flat[best_l * e + k];
                        sse += d * d;
                    }
                    let theta_deg = (best_l / NM) as f64 * 1.5;
                    let mwf = MWF_MIN + (best_l % NM) as f64 * 0.005;
                    out.push((v, theta_deg, mwf, sse));
                }
                out
            })
            .collect();

        let mut out_t = vec![0.0_f64; n];
        let mut out_m = vec![MWF_REF; n];
        let mut out_s = vec![f64::INFINITY; n];
        for bin in per_bin {
            for (v, t, m, s) in bin {
                out_t[v] = t;
                out_m[v] = m;
                out_s[v] = s;
            }
        }
        (out_t, out_m, out_s)
    }
}

/// Mono-exponential fit SSE for one voxel's first-echo-normalised signal.
fn mono_sse(sig: &[f64], tes: &[f64]) -> f64 {
    let e = tes.len();
    let tbar = tes.iter().sum::<f64>() / e as f64;
    let logs: Vec<f64> = sig.iter().map(|&s| s.max(1e-9).ln()).collect();
    let den: f64 = tes.iter().map(|&t| (t - tbar) * (t - tbar)).sum();
    let b: f64 = (0..e).map(|k| logs[k] * (tes[k] - tbar)).sum::<f64>() / den;
    let a: f64 = logs.iter().sum::<f64>() / e as f64;
    (0..e)
        .map(|k| {
            let pred = (a + b * (tes[k] - tbar)).exp();
            let d = sig[k] - pred;
            d * d
        })
        .sum()
}

/// Convert a voxel-major multi-echo stack `vm[i*ne + e]` to echo-major
/// (contiguous per-echo volumes) `em[e*n + i]`.
fn to_echo_major(vm: &[f64], n: usize, ne: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * ne];
    for i in 0..n {
        for e in 0..ne {
            out[e * n + i] = vm[i * ne + e];
        }
    }
    out
}

/// Gather `(len, E)` first-echo-normalised signals for the given voxel indices
/// from an echo-major volume stack `stack[e*n + i]`.
fn gather_normalised(stack: &[f64], idx: &[usize], ne: usize) -> Vec<f64> {
    let n = stack.len() / ne;
    let mut out = vec![0.0_f64; idx.len() * ne];
    for (k, &i) in idx.iter().enumerate() {
        let first = stack[i].max(1e-9); // e = 0
        for e in 0..ne {
            out[k * ne + e] = stack[e * n + i] / first;
        }
    }
    out
}

/// Scatter per-voxel values back into a full volume, filling the rest with `fill`.
fn volmap(vals: &[f64], idx: &[usize], n: usize, fill: f64) -> Vec<f64> {
    let mut out = vec![fill; n];
    for (k, &i) in idx.iter().enumerate() {
        out[i] = vals[k];
    }
    out
}

// ---------------------------------------------------------------------------
// Spatial filters (scipy-matching: reflect boundary).
// ---------------------------------------------------------------------------

/// Reflect an index into `[0, len)` using scipy's `reflect` mode (edge repeated).
#[inline]
fn reflect_index(mut p: isize, len: usize) -> usize {
    let l = len as isize;
    loop {
        if p < 0 {
            p = -p - 1;
        } else if p >= l {
            p = 2 * l - p - 1;
        } else {
            return p as usize;
        }
    }
}

/// Smooth each echo of an echo-major stack `stack[e*n + i]` by a 3D Gaussian.
fn smooth_stack(stack: &[f64], dims: (usize, usize, usize), ne: usize, sigma: f64) -> Vec<f64> {
    let n = dims.0 * dims.1 * dims.2;
    let mut out = vec![0.0_f64; n * ne];
    for e in 0..ne {
        let sm = gaussian_filter_3d(&stack[e * n..e * n + n], dims, sigma);
        out[e * n..e * n + n].copy_from_slice(&sm);
    }
    out
}

/// 3D separable Gaussian filter, scipy `gaussian_filter` semantics: `reflect`
/// boundary, `truncate = 4.0`.
fn gaussian_filter_3d(data: &[f64], dims: (usize, usize, usize), sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        return data.to_vec();
    }
    let (nx, ny, nz) = dims;
    let radius = (4.0 * sigma + 0.5) as usize;
    let mut kernel = vec![0.0_f64; 2 * radius + 1];
    let mut ksum = 0.0;
    for (k, w) in kernel.iter_mut().enumerate() {
        let x = k as f64 - radius as f64;
        *w = (-0.5 * (x / sigma) * (x / sigma)).exp();
        ksum += *w;
    }
    for w in kernel.iter_mut() {
        *w /= ksum;
    }

    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut a = data.to_vec();
    let mut b = vec![0.0_f64; a.len()];

    // X axis.
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut s = 0.0;
                for (kk, &w) in kernel.iter().enumerate() {
                    let xi = reflect_index(x as isize + kk as isize - radius as isize, nx);
                    s += w * a[idx(xi, y, z)];
                }
                b[idx(x, y, z)] = s;
            }
        }
    }
    std::mem::swap(&mut a, &mut b);
    // Y axis.
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut s = 0.0;
                for (kk, &w) in kernel.iter().enumerate() {
                    let yi = reflect_index(y as isize + kk as isize - radius as isize, ny);
                    s += w * a[idx(x, yi, z)];
                }
                b[idx(x, y, z)] = s;
            }
        }
    }
    std::mem::swap(&mut a, &mut b);
    // Z axis.
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut s = 0.0;
                for (kk, &w) in kernel.iter().enumerate() {
                    let zi = reflect_index(z as isize + kk as isize - radius as isize, nz);
                    s += w * a[idx(x, y, zi)];
                }
                b[idx(x, y, z)] = s;
            }
        }
    }
    b
}

/// 3D median filter with a 3×3×3 window (scipy `median_filter` size 3, `reflect`).
fn median_filter_3(data: &[f64], dims: (usize, usize, usize)) -> Vec<f64> {
    let (nx, ny, nz) = dims;
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut out = vec![0.0_f64; data.len()];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut win = [0.0_f64; 27];
                let mut c = 0;
                for dz in -1..=1_isize {
                    let zi = reflect_index(z as isize + dz, nz);
                    for dy in -1..=1_isize {
                        let yi = reflect_index(y as isize + dy, ny);
                        for dx in -1..=1_isize {
                            let xi = reflect_index(x as isize + dx, nx);
                            win[c] = data[idx(xi, yi, zi)];
                            c += 1;
                        }
                    }
                }
                win.sort_by(|a, b| a.partial_cmp(b).unwrap());
                out[idx(x, y, z)] = win[13];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Small statistics helpers.
// ---------------------------------------------------------------------------

/// numpy-style linear-interpolation percentile (`q` in [0, 100]).
fn percentile(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = q / 100.0 * (v.len() as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        v[lo]
    } else {
        let frac = rank - lo as f64;
        v[lo] * (1.0 - frac) + v[hi] * frac
    }
}

fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        0.5 * (v[m - 1] + v[m])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_index_matches_scipy() {
        // scipy 'reflect' (edge repeated): [-2,-1,0,1,2,3,4,5] over len=4
        // -> [1,0,0,1,2,3,3,2]
        let len = 4;
        let got: Vec<usize> = (-2..6).map(|p| reflect_index(p, len)).collect();
        assert_eq!(got, vec![1, 0, 0, 1, 2, 3, 3, 2]);
    }

    #[test]
    fn gaussian_preserves_constant() {
        let dims = (8, 8, 8);
        let n = 8 * 8 * 8;
        let data = vec![3.0_f64; n];
        let out = gaussian_filter_3d(&data, dims, 1.0);
        for &v in &out {
            assert!((v - 3.0).abs() < 1e-9, "constant not preserved: {v}");
        }
    }

    #[test]
    fn median_removes_impulse() {
        let dims = (5, 5, 5);
        let n = 125;
        let mut data = vec![1.0_f64; n];
        let idx = |x: usize, y: usize, z: usize| (z * 5 + y) * 5 + x;
        data[idx(2, 2, 2)] = 100.0; // single impulse
        let out = median_filter_3(&data, dims);
        assert!(
            (out[idx(2, 2, 2)] - 1.0).abs() < 1e-9,
            "impulse survived median"
        );
    }

    #[test]
    fn percentile_and_median_basic() {
        let v = [1.0, 2.0, 3.0, 4.0];
        assert!((percentile(&v, 0.0) - 1.0).abs() < 1e-12);
        assert!((percentile(&v, 100.0) - 4.0).abs() < 1e-12);
        assert!((median(&v) - 2.5).abs() < 1e-12);
        let v2 = [1.0, 2.0, 3.0];
        assert!((median(&v2) - 2.0).abs() < 1e-12);
    }

    /// The R2'-anchored fitter should recover a planted (θ, MWF) from a synthetic
    /// hollow-cylinder magnitude, given the matching R2'.
    #[test]
    fn fitter_recovers_planted_theta_mwf() {
        let tes = [0.004, 0.012, 0.020, 0.028];
        let b0 = 7.0;
        let fitter = AnchoredFitter::new(&tes, b0, &[]);

        let theta_deg = 30.0_f64;
        let mwf = 0.10_f64;
        let theta = theta_deg.to_radians();
        // R2' = H(θ,mwf) + a chosen mesoscopic rate.
        let meso = 8.0;
        let h = hc_wm_r2prime(theta, mwf, &tes, b0);
        let rho = h + meso;
        // Build the first-echo-normalised magnitude with that meso decay.
        let first = hc_wm_signal_mag(tes[0], theta, b0, mwf, meso);
        let sig: Vec<f64> = tes
            .iter()
            .map(|&t| hc_wm_signal_mag(t, theta, b0, mwf, meso) / first)
            .collect();

        let (t, m, _s) = fitter.fit(&sig, &[rho], None, None, 0.25);
        // MWF is well-determined; θ is only weakly identifiable from magnitude at a
        // few echoes (near-ties across neighbouring angles), which is why the full
        // algorithm heavily regularises and pins θ — so tolerate a loose θ here.
        assert!((m[0] - mwf).abs() <= 0.02, "mwf {} vs {}", m[0], mwf);
        assert!(
            (t[0] - theta_deg).abs() <= 12.0,
            "theta {} vs {}",
            t[0],
            theta_deg
        );
    }
    /// `(chi_total, r2prime, mag_vm, se_mag_vm, mask)`, magnitudes voxel-major `(n, ne)`.
    type SynthPhantom = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u8>);


    /// Build a synthetic phantom: voxels with `x < wm_x_max` are WM-like (hollow-
    /// cylinder beat magnitude, diamagnetic χ_total, R2' = H+meso so the anchored
    /// fit matches), the rest GM-like (mono-exponential magnitude, paramagnetic
    /// χ_total, R2' = Dr+·χ). Returns `(chi_total, r2prime, mag_vm, se_mag_vm, mask)`
    /// with magnitudes in voxel-major `(n, ne)` layout.
    fn synth_phantom(
        dims: (usize, usize, usize),
        wm_x_max: usize,
        b0: f64,
        tes: &[f64],
        se_tes: &[f64],
    ) -> SynthPhantom {
        let (nx, ny, nz) = dims;
        let n = nx * ny * nz;
        let ne = tes.len();
        let se_e = se_tes.len();
        let dr = 137.0 * b0 / 3.0;
        let theta = 40.0_f64.to_radians();
        let mwf = 0.12;
        let meso = 6.0;
        let h = hc_wm_r2prime(theta, mwf, tes, b0);
        let r2star = 25.0;

        let mut chi = vec![0.0_f64; n];
        let mut r2p = vec![0.0_f64; n];
        let mut mag = vec![0.0_f64; n * ne];
        let mut se = vec![0.0_f64; n * se_e];
        let mask = vec![1u8; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = (k * ny + j) * nx + i;
                    if i < wm_x_max {
                        chi[idx] = -0.03;
                        r2p[idx] = h + meso;
                        for (e, &t) in tes.iter().enumerate() {
                            mag[idx * ne + e] = hc_wm_signal_mag(t, theta, b0, mwf, meso);
                        }
                        for (e, &t) in se_tes.iter().enumerate() {
                            se[idx * se_e + e] = hc_wm_se_signal(t, mwf);
                        }
                    } else {
                        chi[idx] = 0.05;
                        r2p[idx] = dr * 0.05;
                        for (e, &t) in tes.iter().enumerate() {
                            mag[idx * ne + e] = (-r2star * t).exp();
                        }
                        for (e, &t) in se_tes.iter().enumerate() {
                            se[idx * se_e + e] = (-r2star * t).exp();
                        }
                    }
                }
            }
        }
        (chi, r2p, mag, se, mask)
    }

    /// Echo times spanning 32 ms up to 36 ms: the protocol gate lets the WM branch run.
    const LONG_TES: [f64; 5] = [0.004, 0.012, 0.020, 0.028, 0.036];

    /// Full pipeline (with SE evidence, Dr+ self-calibrated on a >5000 paramagnetic-voxel
    /// pool): WM slab triggers the beat branch, GM uses the closed form.
    #[test]
    fn hc_chisep_end_to_end_wm_and_gm() {
        let tes = LONG_TES;
        let se_tes = [0.01, 0.03, 0.05, 0.07];
        let dims = (20, 20, 20);
        let n = dims.0 * dims.1 * dims.2;
        let (chi, r2p, mag, se, mask) = synth_phantom(dims, 6, 7.0, &tes, &se_tes);
        let grid = Grid::new(dims.0, dims.1, dims.2, 1.0, 1.0, 1.0);
        let params = HcChisepParams {
            b0: 7.0,
            se_echo_times: se_tes.to_vec(),
            self_calibrate_dr_pos: true,
            ..Default::default()
        };

        let mut stages = 0;
        let (pos, neg, tot) = hc_chisep(
            &chi, &r2p, &mag, &tes, Some(&se), &mask, &grid, &params, |i, _| stages = i,
        );
        assert_eq!(stages, 5, "all pipeline stages ran (beat detected)");

        // Sign convention + invariant everywhere.
        for i in 0..n {
            assert!(pos[i] >= 0.0 && neg[i] <= 0.0, "signs at {i}");
            assert!((tot[i] - (pos[i] + neg[i])).abs() < 1e-9, "invariant at {i}");
        }
        // Separation happened: paramagnetic in GM, diamagnetic in WM.
        assert!(pos.iter().any(|&v| v > 1e-3), "some χ+ present");
        assert!(neg.iter().any(|&v| v < -1e-3), "some χ− present (WM)");
    }

    /// All-GM phantom: no magnitude beat → `beat_frac` below threshold → the
    /// closed-form branch is returned for every voxel.
    #[test]
    fn hc_chisep_no_beat_falls_back_to_closed_form() {
        let tes = LONG_TES;
        let dims = (10, 10, 10);
        let n = dims.0 * dims.1 * dims.2;
        let (chi, r2p, mag, _se, mask) = synth_phantom(dims, 0, 7.0, &tes, &[]);
        let grid = Grid::new(dims.0, dims.1, dims.2, 1.0, 1.0, 1.0);
        let params = HcChisepParams { b0: 7.0, ..Default::default() };

        let (pos, neg, _tot) =
            hc_chisep(&chi, &r2p, &mag, &tes, None, &mask, &grid, &params, |_, _| {});
        // Closed form on this phantom (R2' = Dr+·χ_total): χ+ = (R2' + Dr+·χ)/(2·Dr+) = 0.05,
        // χ− = 0.
        for i in 0..n {
            assert!((pos[i] - 0.05).abs() < 1e-6, "closed-form χ+ at {i}: {}", pos[i]);
            assert!(neg[i].abs() < 1e-9, "closed-form χ− at {i}: {}", neg[i]);
        }
    }

    /// A WM slab whose echo train is too short for the gate (24 ms span, 28 ms max) gets the
    /// closed form everywhere: the run stops after stage 2, and the WM voxels hold the closed
    /// form's values.
    #[test]
    fn short_echo_train_skips_the_wm_branch() {
        let tes = [0.004, 0.012, 0.020, 0.028];
        let dims = (12, 12, 12);
        let (chi, r2p, mag, _se, mask) = synth_phantom(dims, 6, 7.0, &tes, &[]);
        let grid = Grid::new(dims.0, dims.1, dims.2, 1.0, 1.0, 1.0);
        let params = HcChisepParams { b0: 7.0, ..Default::default() };
        let mut stages = 0;
        let (pos, neg, _tot) =
            hc_chisep(&chi, &r2p, &mag, &tes, None, &mask, &grid, &params, |i, _| stages = i);
        assert_eq!(stages, 2, "stopped after the closed form");
        let dr = 137.0 * 7.0 / 3.0;
        for i in 0..chi.len() {
            let p = ((r2p[i] + dr * chi[i]) / (2.0 * dr)).max(0.0);
            let p = if p < chi[i] { chi[i].max(0.0) } else { p };
            assert!((pos[i] - p).abs() < 1e-12, "χ+ at {i}: {} vs {p}", pos[i]);
            assert!((neg[i] + (p - chi[i]).max(0.0)).abs() < 1e-12, "χ− at {i}");
        }
    }

    /// `force_wm_branch` skips the gate: the same short echo train runs every stage.
    #[test]
    fn force_wm_branch_skips_the_gate() {
        let tes = [0.004, 0.012, 0.020, 0.028];
        let dims = (12, 12, 12);
        let (chi, r2p, mag, _se, mask) = synth_phantom(dims, 6, 7.0, &tes, &[]);
        let grid = Grid::new(dims.0, dims.1, dims.2, 1.0, 1.0, 1.0);
        let params = HcChisepParams { b0: 7.0, force_wm_branch: true, ..Default::default() };
        let mut stages = 0;
        hc_chisep(&chi, &r2p, &mag, &tes, None, &mask, &grid, &params, |i, _| stages = i);
        assert_eq!(stages, 5, "the white-matter branch ran");
    }

    #[test]
    fn protocol_gate_needs_a_30_ms_span_and_a_35_ms_last_echo() {
        assert!(protocol_supports_beat(&[0.004, 0.020, 0.036]));
        // 29 ms span, 36 ms last echo.
        assert!(!protocol_supports_beat(&[0.007, 0.020, 0.036]));
        // 31 ms span, 34 ms last echo.
        assert!(!protocol_supports_beat(&[0.003, 0.020, 0.034]));
        assert!(!protocol_supports_beat(&[0.040]));
    }

    /// The closed form at both Dr− choices on one voxel with χ+ = 0.06, |χ−| = 0.02 and
    /// R2' = Dr·(χ+ + |χ−|): Dr− = Dr+ recovers the sources; Dr− = 0 reads χ+ = R2'/Dr+ = 0.08.
    #[test]
    fn closed_form_follows_the_dr_neg_choice() {
        let tes = [0.004, 0.012];
        let dr = 137.0 * 3.0 / 3.0;
        let chi = vec![0.04; 8];
        let r2p = vec![dr * 0.08; 8];
        let mag = vec![1.0; 16];
        let mask = vec![1u8; 8];
        let grid = Grid::new(2, 2, 2, 1.0, 1.0, 1.0);
        for (dr_neg, want_pos) in [(HcChisepDrNeg::SameAsDrPos, 0.06), (HcChisepDrNeg::Zero, 0.08)] {
            let params = HcChisepParams { b0: 3.0, dr_neg, ..Default::default() };
            let (pos, neg, _) = hc_chisep(&chi, &r2p, &mag, &tes, None, &mask, &grid, &params, |_, _| {});
            assert!((pos[0] - want_pos).abs() < 1e-12, "{dr_neg:?}: χ+ {}", pos[0]);
            assert!((neg[0] + want_pos - 0.04).abs() < 1e-12, "{dr_neg:?}: χ− {}", neg[0]);
        }
    }

    /// Self-calibration takes the 5th percentile of R2'/χ_total when more than 5000 voxels
    /// have χ_total > 0.02 ppm and it is plausible; without the option Dr+ is 137·B0/3.
    #[test]
    fn self_calibration_reads_dr_pos_from_the_data() {
        let tes = [0.004, 0.012];
        let dims = (18, 18, 18);
        let n = dims.0 * dims.1 * dims.2;
        let dr_true = 200.0;
        // χ+ only (|χ−| = 0), so the Dr− = Dr+ closed form gives R2'/(2·Dr+) + χ/2.
        let chi = vec![0.05; n];
        let r2p = vec![dr_true * 0.05; n];
        let mag = vec![1.0; 2 * n];
        let mask = vec![1u8; n];
        let grid = Grid::new(dims.0, dims.1, dims.2, 1.0, 1.0, 1.0);
        let run = |self_calibrate_dr_pos| {
            let params = HcChisepParams { b0: 3.0, self_calibrate_dr_pos, ..Default::default() };
            hc_chisep(&chi, &r2p, &mag, &tes, None, &mask, &grid, &params, |_, _| {}).0[0]
        };
        assert!((run(true) - 0.05).abs() < 1e-12, "self-calibrated: χ+ {}", run(true));
        let fixed = (dr_true * 0.05 / 137.0 + 0.05) / 2.0;
        assert!((run(false) - fixed).abs() < 1e-12, "fixed: χ+ {} vs {fixed}", run(false));
    }

    /// Empty mask returns all zeros via the early exit.
    #[test]
    fn hc_chisep_empty_mask_returns_zero() {
        let tes = [0.004, 0.012, 0.020, 0.028];
        let dims = (6, 6, 6);
        let n = dims.0 * dims.1 * dims.2;
        let (chi, r2p, mag, _se, _m) = synth_phantom(dims, 0, 7.0, &tes, &[]);
        let mask = vec![0u8; n];
        let grid = Grid::new(dims.0, dims.1, dims.2, 1.0, 1.0, 1.0);
        let params = HcChisepParams { b0: 7.0, ..Default::default() };

        let (pos, neg, tot) =
            hc_chisep(&chi, &r2p, &mag, &tes, None, &mask, &grid, &params, |_, _| {});
        assert!(pos.iter().all(|&v| v == 0.0), "χ+ all zero");
        assert!(neg.iter().all(|&v| v == 0.0), "χ− all zero");
        assert!(tot.iter().all(|&v| v == 0.0), "χ_total all zero");
    }
}
