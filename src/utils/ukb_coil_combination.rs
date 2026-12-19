//! UK Biobank's coil combination: its own MCPC-3D-S, with the brain mask it is given.
//!
//! A port of `UKBiobank_QSM.m` l. 44-131 (UK Biobank pipeline v1.5,
//! <https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5> at 0e39a7f,
//! `bb_QSM_pipeline/to_compile/UKBiobank_QSM.m`, with `Matlab_Scripts/weightedCombination.m`; the
//! same lines as `cwang/uk_biobank_qsm_pipeline` at 71cc425). UK Biobank combines its 32 receive
//! channels this way before anything else, so its phase differs from what MriResearchTools'
//! `mcpc3ds` ([`mcpc3ds_combine`](super::mcpc3ds_combine)) gives on the same channels. A host
//! chooses between the two with
//! [`FieldMappingConfig::coil_combination`](crate::pipeline::FieldMappingConfig::coil_combination).
//!
//! # The algorithm
//!
//! For each channel `c` and echo `e`, `S_ec = M_ec·exp(i·φ_ec)` (l. 20-21, 39-40). Then, line by
//! line:
//!
//! 1. The Hermitian inner product over channels, `hip = Σ_c S_2c·conj(S_1c)` (l. 45-49).
//! 2. FSL `prelude -a |hip| -p angle(hip) -m mask` (l. 67-72): PRELUDE on the HIP's phase inside
//!    the mask it is given. Here QSM.rs's port ([`unwrap_prelude`], FSL's defaults, which gives
//!    FSL's output; see its module docs), and 0 outside the mask, as FSL writes it. FSL reads
//!    `-a` only to make a mask when it has none, so with the mask given it does not change the
//!    output, and QSM.rs's port does not take it.
//! 3. `uw = uw·TE₁/(TE₂ − TE₁)`: the HIP's phase brought to the first echo (l. 81-85).
//! 4. Per channel, `po_c = |S_1c|·exp(i·angle(exp(i·(angle(S_1c) − uw))))` everywhere, not only
//!    in the mask (l. 91-96): outside the mask `uw` is 0, so `po_c` is the channel's own first
//!    echo there.
//! 5. `imgaussfilt3(·, 4, 'FilterDomain', 'spatial')` of its real and imaginary parts (l. 100-108):
//!    a Gaussian of σ = 4 voxels along every axis, 17 taps (`2·ceil(2σ) + 1`), replicate padding,
//!    over the whole volume; then divided by its modulus (l. 112).
//! 6. Per echo, `S'_ec = S_ec·conj(po_c)` and `weightedCombination(S', |S'|)`:
//!    `comb_e = Σ_c S'_ec·|S'_ec| / sqrt(|Σ_c S'_ec·|S'_ec||)`, non-finite values set to 0
//!    (l. 118-130; `weightedCombination.m` l. 9-12).
//!
//! The output is `angle(comb_e)` and `|comb_e|` per echo, over the whole volume. UK Biobank writes
//! the phase multiplied by its mask (l. 121, 128, 136-137); the pipeline does the same before
//! unwrapping (rule `ukb.unwrap-masked`), so the phase here is not masked. UK Biobank never writes
//! the magnitude; `|comb_e|` is the magnitude of the same combination.
//!
//! # Inputs
//!
//! The mask is required and comes from the caller, as in UK Biobank, which takes its T1 brain mask
//! warped to the SWI (`bb_QSM_main` l. 106-155), cut at 0.6 ([`ukb_mask`]; UK Biobank releases it
//! as `QSM_mask`). It enters through PRELUDE only, and so changes the whole combined phase: on UK
//! Biobank data, the same channels combined with the T1 mask registered without UK Biobank's
//! distortion correction gave a phase 0.013 rad RMS (0.021 rad at most) from the one combined with
//! `QSM_mask` (ukb-qsmxt docs/22, section 2). There is no fallback mask: MCPC-3D-S's robust mask of
//! the HIP is [`mcpc3ds_combine`](super::mcpc3ds_combine)'s, not UK Biobank's.
//!
//! The phase is in radians. UK Biobank scales its 12-bit phase with the fixed range
//! `(raw − 2048)/2048·π` (l. 20, 39), which
//! [`scale_phases_from_range`](crate::pipeline::scale_phases_from_range) does. Echo times may be
//! in any unit; only `TE₁/(TE₂ − TE₁)` is used. UK Biobank has two echoes; with more, every echo
//! is combined by step 6 with the same offsets, as UK Biobank combines each of its two, and the
//! HIP is always the first two echoes'.
//!
//! # Agreement with the reference
//!
//! `tests` checks steps 3-6 against a Python port of the same lines (ukb-qsmxt
//! `experiments/v9_upstream/ukb_coilcomb.py`, which reproduces UK Biobank's released combined
//! phase to 0 rad on UK Biobank data, docs/22 ladder B = C) given the same unwrapped HIP: to
//! 1e-12 on a 5×4×3, three-channel fixture (its smoothing kernel reaches past every edge). Steps 1
//! and 2 are QSM.rs's HIP and its PRELUDE port, whose agreement with FSL is on [`unwrap_prelude`].
//!
//! # Deviations
//!
//! - FSL writes PRELUDE's output in single precision; the unwrapped HIP here is double. Not
//!   copied, as rounding of the toolbox's own arithmetic is not.
//! - PRELUDE's global constant: QSM.rs's port gives each connected part of the mask the wrap count
//!   FSL gave on the in-vivo volumes measured, but on small noisy volumes FSL's constant was up to
//!   two turns off it (see [`unwrap_prelude`], *The global constant*). A whole turn of the HIP
//!   moves every channel's offset by `2π·TE₁/(TE₂ − TE₁)`, the same for all channels, which adds
//!   one constant to the combined phase of every echo in that part.
//!
//! Reference: Wang C, et al. Phenotypic and genetic associations of quantitative magnetic
//! susceptibility in UK Biobank brain imaging. Nat Neurosci 2022;25:818-831,
//! doi:10.1038/s41593-022-01074-w. Eckstein K, et al. Computationally efficient combination of
//! multi-channel phase data from multi-echo acquisitions (ASPIRE). Magn Reson Med
//! 2018;79:2996-3006, doi:10.1002/mrm.26963.
//!
//! # Pipeline rules
//!
//! `ukb.coil-combination`; `ukb-coil.mask-supplied` (required: the mask is supplied).

use super::fibermetric::imgaussfilt3;
use super::multi_echo::CoilCombinationResult;
use crate::error::{check_len, InputError};
use crate::unwrap::{unwrap_prelude, PreludeParams};
use crate::Grid;

/// UK Biobank's cut of its fractional T1 brain mask: `fslmaths mask -thr 0.6 -bin`
/// (`UKBiobank_QSM.m` l. 67-69), which keeps the voxels of at least 0.6.
pub const UKB_MASK_THRESHOLD: f64 = 0.6;

/// UK Biobank's binary mask from its fractional T1 brain mask on the SWI grid:
/// `fslmaths mask -thr 0.6 -bin` (`UKBiobank_QSM.m` l. 67-69), 1 where the value is at least
/// [`UKB_MASK_THRESHOLD`] and 0 elsewhere (NaN included). UK Biobank uses this mask for the coil
/// combination ([`ukb_coil_combine`]) and as the brain mask of the rest of the pipeline (l. 114);
/// it releases it as `QSM_mask`, which is already binary, so this leaves that one as it is.
pub fn ukb_mask(fractional: &[f64]) -> Vec<u8> {
    fractional.iter().map(|&v| u8::from(v >= UKB_MASK_THRESHOLD)).collect()
}

/// The smoothing of the channel offsets: `imgaussfilt3(·, 4)`, σ in voxels (`UKBiobank_QSM.m`
/// l. 104-107).
const SIGMA_VOXELS: f64 = 4.0;

/// `imgaussfilt3`'s default filter size, `2·ceil(2σ) + 1` (17 taps at σ = 4).
const FILTER_SIZE: usize = 2 * (2.0 * SIGMA_VOXELS) as usize + 1;

/// UK Biobank's coil combination (`UKBiobank_QSM.m` l. 44-131; the module docs give each step).
///
/// # Arguments
/// * `phases` - Wrapped phase in radians, channel-major: `phases[channel][echo]` (each
///   `nx*ny*nz`)
/// * `mags` - Magnitude, the same layout
/// * `tes` - Echo times, one per echo (any consistent unit; only `TE₁/(TE₂ − TE₁)` is used)
/// * `mask` - The brain mask PRELUDE unwraps the HIP in: UK Biobank's T1 brain mask on the SWI
///   grid, binarised with [`ukb_mask`]
/// * `grid` - Volume grid
///
/// Returns the combined phase (wrapped, not masked) and magnitude per echo, and `mask` as the
/// mask the HIP was unwrapped in.
///
/// # Errors
/// If there are no channels, fewer than two echoes, the channels do not all have the same number
/// of echoes, magnitude and phase layouts differ, `tes` does not have one finite time per echo or
/// its first two are equal, the mask has no voxel, or a volume does not match `grid`.
pub fn ukb_coil_combine<P: AsRef<[f64]>, M: AsRef<[f64]>>(
    phases: &[Vec<P>],
    mags: &[Vec<M>],
    tes: &[f64],
    mask: &[u8],
    grid: &Grid,
) -> Result<CoilCombinationResult, InputError> {
    let (nx, ny, nz) = grid.dims;
    let n = nx * ny * nz;
    check_inputs(phases, mags, tes, n)?;
    check_len("ukb_coil_combine: mask", mask.len(), n)?;
    if !mask.iter().any(|&m| m != 0) {
        return Err(InputError("ukb_coil_combine: the mask has no voxel to unwrap the HIP in".into()));
    }

    // l. 45-49: hip = Σ_c S2·conj(S1), with S = M·exp(iφ) (l. 21, 40).
    let mut hip_re = vec![0.0f64; n];
    let mut hip_im = vec![0.0f64; n];
    for c in 0..phases.len() {
        let (p1, p2) = (phases[c][0].as_ref(), phases[c][1].as_ref());
        let (m1, m2) = (mags[c][0].as_ref(), mags[c][1].as_ref());
        for i in 0..n {
            let (a_re, a_im) = (m1[i] * p1[i].cos(), m1[i] * p1[i].sin());
            let (b_re, b_im) = (m2[i] * p2[i].cos(), m2[i] * p2[i].sin());
            hip_re[i] += b_re * a_re + b_im * a_im;
            hip_im[i] += b_im * a_re - b_re * a_im;
        }
    }
    let hip_angle: Vec<f64> = (0..n).map(|i| hip_im[i].atan2(hip_re[i])).collect();
    drop((hip_re, hip_im));

    // l. 67-72: prelude inside the mask; FSL writes 0 outside it, which step 4 reads.
    let mut unwrapped_hip = unwrap_prelude(&hip_angle, mask, grid, &PreludeParams::default());
    for (u, &m) in unwrapped_hip.iter_mut().zip(mask) {
        if m == 0 {
            *u = 0.0;
        }
    }
    let (phases_out, magnitudes) = combine_with_unwrapped_hip(phases, mags, tes, &unwrapped_hip, grid);
    Ok(CoilCombinationResult { phases: phases_out, magnitudes, mask: mask.to_vec() })
}

fn check_inputs<P: AsRef<[f64]>, M: AsRef<[f64]>>(
    phases: &[Vec<P>],
    mags: &[Vec<M>],
    tes: &[f64],
    n: usize,
) -> Result<(), InputError> {
    let fail = |msg: String| Err(InputError(format!("ukb_coil_combine: {msg}")));
    let n_coils = phases.len();
    if n_coils == 0 {
        return fail("no channels".into());
    }
    if mags.len() != n_coils {
        return fail(format!("{} magnitude channels but {n_coils} phase channels", mags.len()));
    }
    let n_echoes = phases[0].len();
    if n_echoes < 2 {
        return fail(format!(
            "at least two echoes are required (the channel offsets come from the phase difference of \
             the first two), got {n_echoes}"
        ));
    }
    if tes.len() != n_echoes {
        return fail(format!("{} echo times for {n_echoes} echoes", tes.len()));
    }
    if !tes.iter().all(|t| t.is_finite()) || tes[0] == tes[1] {
        return fail(format!("echo times must be finite and the first two different, got {tes:?}"));
    }
    for c in 0..n_coils {
        if phases[c].len() != n_echoes || mags[c].len() != n_echoes {
            return fail(format!(
                "channel {c} has {} phase and {} magnitude echoes, channel 0 has {n_echoes}",
                phases[c].len(),
                mags[c].len()
            ));
        }
        for e in 0..n_echoes {
            check_len(&format!("ukb_coil_combine: channel {c} echo {e} phase"), phases[c][e].as_ref().len(), n)?;
            check_len(&format!("ukb_coil_combine: channel {c} echo {e} magnitude"), mags[c][e].as_ref().len(), n)?;
        }
    }
    Ok(())
}

/// Steps 3-6 of the module docs (`UKBiobank_QSM.m` l. 84-131), given the unwrapped HIP over the
/// whole volume (0 outside the mask, as FSL writes it). Inputs already checked.
fn combine_with_unwrapped_hip<P: AsRef<[f64]>, M: AsRef<[f64]>>(
    phases: &[Vec<P>],
    mags: &[Vec<M>],
    tes: &[f64],
    unwrapped_hip: &[f64],
    grid: &Grid,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = unwrapped_hip.len();
    let n_echoes = tes.len();
    // l. 84-85
    let scale = tes[0] / (tes[1] - tes[0]);
    let uw: Vec<f64> = unwrapped_hip.iter().map(|&u| u * scale).collect();

    let mut acc_re: Vec<Vec<f64>> = (0..n_echoes).map(|_| vec![0.0f64; n]).collect();
    let mut acc_im: Vec<Vec<f64>> = (0..n_echoes).map(|_| vec![0.0f64; n]).collect();
    let mut po_re = vec![0.0f64; n];
    let mut po_im = vec![0.0f64; n];
    for c in 0..phases.len() {
        let (p1, m1) = (phases[c][0].as_ref(), mags[c][0].as_ref());
        // l. 93-95: po = |S1|·exp(i·angle(exp(i·(angle(S1) − uw)))), everywhere.
        for i in 0..n {
            let (s_re, s_im) = (m1[i] * p1[i].cos(), m1[i] * p1[i].sin());
            let d = s_im.atan2(s_re) - uw[i];
            let po_ang = d.sin().atan2(d.cos());
            let a = s_re.hypot(s_im);
            po_re[i] = a * po_ang.cos();
            po_im[i] = a * po_ang.sin();
        }
        // l. 103-112: smooth the real and imaginary parts, then unit modulus.
        let sm_re = imgaussfilt3(&po_re, grid.dims, SIGMA_VOXELS, FILTER_SIZE);
        let sm_im = imgaussfilt3(&po_im, grid.dims, SIGMA_VOXELS, FILTER_SIZE);
        // l. 118-119, 125-126: S' = S·conj(po_c); Σ S'·|S'| (weightedCombination.m l. 9-11).
        for e in 0..n_echoes {
            let (p, m) = (phases[c][e].as_ref(), mags[c][e].as_ref());
            let (re, im) = (&mut acc_re[e], &mut acc_im[e]);
            for i in 0..n {
                let r = sm_re[i].hypot(sm_im[i]);
                let (o_re, o_im) = (sm_re[i] / r, sm_im[i] / r);
                let (s_re, s_im) = (m[i] * p[i].cos(), m[i] * p[i].sin());
                let (c_re, c_im) = (s_re * o_re + s_im * o_im, s_im * o_re - s_re * o_im);
                let w = c_re.hypot(c_im);
                re[i] += c_re * w;
                im[i] += c_im * w;
            }
        }
    }

    // weightedCombination.m l. 12, then UKBiobank_QSM.m l. 120, 127: non-finite → 0.
    let mut phases_out = Vec::with_capacity(n_echoes);
    let mut mags_out = Vec::with_capacity(n_echoes);
    for e in 0..n_echoes {
        let (re, im) = (&acc_re[e], &acc_im[e]);
        let mut ph = vec![0.0f64; n];
        let mut mg = vec![0.0f64; n];
        for i in 0..n {
            let d = re[i].hypot(im[i]).sqrt();
            let (c_re, c_im) = (re[i] / d, im[i] / d);
            if c_re.is_finite() && c_im.is_finite() {
                ph[i] = c_im.atan2(c_re);
                mg[i] = c_re.hypot(c_im);
            }
        }
        phases_out.push(ph);
        mags_out.push(mg);
    }
    (phases_out, mags_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: (usize, usize, usize) = (5, 4, 3);
    const N: usize = 60;
    const TES: [f64; 2] = [9.42, 20.0];

    fn grid() -> Grid {
        Grid { dims: DIMS, voxel_size: (0.8, 0.8, 3.0) }
    }

    fn xyz(p: usize) -> (f64, f64, f64) {
        ((p % DIMS.0) as f64, ((p / DIMS.0) % DIMS.1) as f64, (p / (DIMS.0 * DIMS.1)) as f64)
    }

    /// Per channel, per echo.
    type Channels = Vec<Vec<Vec<f64>>>;

    /// The fixture's channels: three, two echoes, with no signal at voxel 7 (`coilcomb_fixture.py`).
    fn channels() -> (Channels, Channels) {
        let mag = |c: usize, e: usize| -> Vec<f64> {
            (0..N).map(|p| if p == 7 { 0.0 } else { 1.0 + 0.5 * (0.7 * p as f64 + 1.3 * c as f64 + 0.4 * e as f64).sin() }).collect()
        };
        let pha = |c: usize, e: usize| -> Vec<f64> {
            (0..N).map(|p| {
                let (x, y, z) = xyz(p);
                let t = 0.3 * x - 0.2 * y + 0.5 * z + 1.1 * c as f64 + (e + 1) as f64 * (0.8 + 0.05 * p as f64);
                t.sin().atan2(t.cos())
            }).collect()
        };
        ((0..3).map(|c| (0..2).map(|e| pha(c, e)).collect()).collect(), (0..3).map(|c| (0..2).map(|e| mag(c, e)).collect()).collect())
    }

    /// Steps 3-6 against `ukb_coilcomb.py`'s formulas (numpy, scipy `gaussian_filter(sigma=4,
    /// truncate=2, mode='nearest')`, imgaussfilt3's kernel) given the same unwrapped HIP:
    /// `3 + 2·sin(0.3·p)` inside the mask (x > 0 and y > 0), 0 outside. Fixture computed by
    /// `coilcomb_fixture.py` (numpy 1.23.5, scipy 1.10.1); a voxel with no signal in any channel
    /// gives 0, as UK Biobank's non-finite values do.
    #[test]
    fn combination_matches_ukb_coilcomb_given_the_same_unwrapped_hip() {
        let (phases, mags) = channels();
        let uw: Vec<f64> = (0..N).map(|p| {
            let (x, y, _) = xyz(p);
            if x > 0.0 && y > 0.0 { 3.0 + 2.0 * (0.3 * p as f64).sin() } else { 0.0 }
        }).collect();
        let (ph, mg) = combine_with_unwrapped_hip(&phases, &mags, &TES, &uw, &grid());
        for (e, (want_ph, want_mg)) in [(&PHASE_E1, &MAG_E1), (&PHASE_E2, &MAG_E2)].into_iter().enumerate() {
            for i in 0..N {
                assert!((ph[e][i] - want_ph[i]).abs() < 1e-12, "echo {e} voxel {i}: phase {} vs {}", ph[e][i], want_ph[i]);
                assert!((mg[e][i] - want_mg[i]).abs() < 1e-12, "echo {e} voxel {i}: magnitude {} vs {}", mg[e][i], want_mg[i]);
            }
        }
        assert_eq!((ph[0][7], mg[0][7], ph[1][7], mg[1][7]), (0.0, 0.0, 0.0, 0.0));
    }

    /// The HIP over channels is unwrapped with PRELUDE at FSL's defaults inside the given mask,
    /// and is 0 outside it (as FSL writes it), before steps 3-6.
    #[test]
    fn the_hip_is_unwrapped_by_prelude_inside_the_given_mask() {
        let (phases, mags) = channels();
        let mask: Vec<u8> = (0..N).map(|p| u8::from(xyz(p).0 > 0.0)).collect();
        let hip: Vec<f64> = (0..N).map(|i| {
            let (mut re, mut im) = (0.0, 0.0);
            for c in 0..3 {
                let a = num_complex::Complex64::from_polar(mags[c][0][i], phases[c][0][i]);
                let b = num_complex::Complex64::from_polar(mags[c][1][i], phases[c][1][i]);
                let h = b * a.conj();
                re += h.re;
                im += h.im;
            }
            im.atan2(re)
        }).collect();
        // The fixture's HIP wraps, so the unwrapper matters.
        assert!(hip.windows(2).any(|w| (w[1] - w[0]).abs() > std::f64::consts::PI), "{hip:?}");
        let mut uw = unwrap_prelude(&hip, &mask, &grid(), &PreludeParams::default());
        for (u, &m) in uw.iter_mut().zip(&mask) {
            if m == 0 { *u = 0.0; }
        }
        let want = combine_with_unwrapped_hip(&phases, &mags, &TES, &uw, &grid());
        let got = ukb_coil_combine(&phases, &mags, &TES, &mask, &grid()).unwrap();
        for e in 0..2 {
            for i in 0..N {
                assert!((got.phases[e][i] - want.0[e][i]).abs() < 1e-12, "echo {e} voxel {i}");
                assert!((got.magnitudes[e][i] - want.1[e][i]).abs() < 1e-12, "echo {e} voxel {i}");
            }
        }
        assert_eq!(got.mask, mask);
        // A different mask is a different combination: the mask is an input, not decoration.
        let other: Vec<u8> = (0..N).map(|p| u8::from(xyz(p).1 > 0.0)).collect();
        let moved = ukb_coil_combine(&phases, &mags, &TES, &other, &grid()).unwrap();
        assert!((0..N).any(|i| (moved.phases[0][i] - got.phases[0][i]).abs() > 1e-6));
    }

    /// `fslmaths -thr 0.6 -bin`: at least 0.6 is in, NaN is out.
    #[test]
    fn ukb_mask_keeps_voxels_of_at_least_0_6() {
        assert_eq!(ukb_mask(&[0.0, 0.59, 0.6, 0.61, 1.0, f64::NAN]), vec![0, 0, 1, 1, 1, 0]);
    }

    #[test]
    fn bad_inputs_are_errors_naming_the_problem() {
        let (phases, mags) = channels();
        let mask = vec![1u8; N];
        let g = grid();
        let err = |r: Result<CoilCombinationResult, InputError>| r.unwrap_err().0;
        let none: Channels = vec![];
        assert!(err(ukb_coil_combine(&none, &none, &TES, &mask, &g)).contains("no channels"));
        assert!(err(ukb_coil_combine(&phases, &mags[..2], &TES, &mask, &g)).contains("2 magnitude channels"));
        let one: Channels = phases.iter().map(|c| c[..1].to_vec()).collect();
        assert!(err(ukb_coil_combine(&one, &one, &TES[..1], &mask, &g)).contains("at least two echoes"));
        assert!(err(ukb_coil_combine(&phases, &mags, &[1.0], &mask, &g)).contains("1 echo times for 2 echoes"));
        assert!(err(ukb_coil_combine(&phases, &mags, &[5.0, 5.0], &mask, &g)).contains("first two different"));
        assert!(err(ukb_coil_combine(&phases, &mags, &[5.0, f64::NAN], &mask, &g)).contains("finite"));
        let mut ragged = mags.clone();
        ragged[1].pop();
        assert!(err(ukb_coil_combine(&phases, &ragged, &TES, &mask, &g)).contains("channel 1 has 2 phase and 1 magnitude"));
        let mut short = phases.clone();
        short[2][1].pop();
        assert!(err(ukb_coil_combine(&short, &mags, &TES, &mask, &g)).contains("channel 2 echo 1 phase"));
        assert!(err(ukb_coil_combine(&phases, &mags, &TES, &mask[1..], &g)).contains("mask"));
        assert!(err(ukb_coil_combine(&phases, &mags, &TES, &[0u8; N], &g)).contains("no voxel"));
    }

    // `coilcomb_fixture.py`: steps 3-6 of `ukb_coilcomb.py` on the fixture above.
    include!("ukb_coil_combination_fixture.rs");
}
