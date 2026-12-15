//! QSMART two-stage reconstruction
//!
//! Two-stage SDF + iLSQR pipeline with vasculature detection, after Yaghmaie et al. (2021)
//! and their MATLAB toolbox (<https://github.com/wtsyeda/QSMART>), which inverts each stage
//! with STI Suite's `QSM_iLSQR`.
//! Stage 1: whole-ROI reconstruction. Stage 2: tissue-only reconstruction
//! with vasculature excluded. Final offset adjustment combines both.
//!
//! # Structure
//!
//! QSMART runs inside the regular pipeline. Only the parts that cannot be replaced by a regular
//! step without losing parity with the authors' code are QSMART's own: the echo fit and its
//! reliability map `R_0` (a B0 estimation method,
//! [`B0EstimationMethod::QsmartEchofit`]), both SDF stages, the Frangi vessel magnitude and vessel
//! detection, the tissue-only second stage and the offset adjustment. Masking, unwrapping and the
//! other steps are the regular ones, set to QSMART's choices by its rules (below). A regular step
//! gains an option for QSMART only when the option is well reasoned for other pipelines too (e.g.
//! [`FieldMappingConfig::laplacian_unmasked`]). `R_0` weights the two inversions; it is not a
//! masking input.
//!
//! # Reference pipeline
//!
//! What the authors' toolbox (`QSMART_toolbox_v1.0`, wtsyeda/QSMART; "toolbox" below) and paper
//! (Yaghmaie et al. 2021, NeuroImage 231:117701) run before and around the two stages:
//!
//! - **Brain mask: FSL BET**, not HD-BET. Paper §3.1: "a brain mask … is constructed using FSL's
//!   Brain Extraction Tool". Toolbox `brainmask.m` l. 7–33: root-sum-of-squares over coils of
//!   the **first echo** magnitude, ANTs `N4BiasFieldCorrection` (defaults), `bet2 … -f 0.2 -m`;
//!   then voxels whose BET-extracted magnitude is below `mag_threshold` are removed (100 in
//!   `Demo_QSMART.m`; the authors' October 2020 human demo uses the adaptive 2nd percentile),
//!   `bwmorph3(mask, 'majority')`, and `imclose` with `strel('sphere', 2)` (`sph_radius1`,
//!   voxels). No erosion: avoiding it is the point of SDF (paper §1, §5). Rodent masks were
//!   made by non-linear registration to the Waxholm atlases plus manual correction (paper §3.4).
//! - **Coil combination**: POEM (`coil_comb.m`, `'smooth3'`), before anything QSM.rs takes.
//! - **Unwrapping**: Laplacian (`Demo_QSMART.m` l. 32), Hongfu Sun's `lapunwrap.m` per echo on
//!   the unmasked phase (`unwrap_phase.m` l. 5–10):
//!   [`LaplacianSolver::Mirror`](crate::unwrap::LaplacianSolver::Mirror) with
//!   [`FieldMappingConfig::laplacian_unmasked`]. These are the field mapping's own settings, not
//!   QSMART's: the global default stays ROMEO, and the rules below recommend Laplacian unwrapping
//!   with QSMART (*Recommended with QSMART*) and give the solver and unmasked phase as the
//!   authors' settings.
//! - **Total field**: `echofit.m`, magnitude-weighted zero-intercept fit of phase against TE,
//!   divided by `γ·B0/1e6` with γ = 2.675e8 rad/s/T and B0 = `qsm_params.field` (7 in the demo);
//!   the reliability map `R_0` from the box-blurred residual (`fit_threshold` 40 in
//!   `QSMART_toolbox_v1.0`'s `Demo_QSMART.m` with `adaptive_threshold` 0, the default; the 99th
//!   percentile in the October 2020 demo and the authors' 7T run): [`B0EstimationMethod::QsmartEchofit`].
//!   QSM.rs follows v1.0's thresholds (decided 2026-11-10), here and for the mask's magnitude
//!   threshold (100).
//! - **Vessel magnitude**: mean over echoes of the coil-combined magnitude, then N4
//!   (`vasculature_mask.m` l. 8–14): [`qsmart_vessel_magnitude`](crate::utils::qsmart_vessel_magnitude).
//! - **Vessel detection's Frangi c**: v1.0's c = 500, in magnitude intensity units, by default.
//!   Scanners scale magnitude differently enough that the same c labels 3 % of one scan's brain
//!   as vessel and 58 % of another's; [`FrangiC::RelativeToMedian`](crate::utils::FrangiC) (QSM.rs's
//!   option) sets c from the vessel magnitude's brain median instead. See
//!   [`crate::utils::vasculature`] for the measurements.
//! - **Inversion**: STI Suite **v2.2**'s `QSM_iLSQR` (paper §3.4, "number of iterations = 50"),
//!   called on `mask·R_0` (stage 1) and `mask·vessels·R_0` (stage 2); see the comment in
//!   [`run_qsmart`] for the call.
//! - **Data and field strength**: tuned on 7T Siemens human 3D unipolar multi-echo GRE, 0.6 mm
//!   isotropic, TE 4.80/8.35/11.90/15.45 ms (paper §3.3; README: "parameter settings have been
//!   optimized for multiecho gradient echo data from Siemens 7T"). Also run on 9.4T ex vivo
//!   mouse (125 µm) and 4.7T rat (150 µm) with other settings: Frangi scales 0.01–0.5 in steps
//!   of 0.1, c = 50, σ_C = σ_V = 5 (paper §3.4). No 3T settings are published. The radii of
//!   the morphology (mask closing 2, bottom-hat 8, indent closing 8) are in voxels.
//! - **SDF widths, code vs paper**: the paper gives σ_C = 10, σ_V = 2, σ_I = 10, σ = 10, C_s = 500
//!   (§3.4). The toolbox passes `s1.sdf_sigma1` (10) for both widths in stage 1, so stage 1's σ
//!   is √(10² + 10²) ≈ 14.1, and stage 2 uses σ1 = 8, σ2 = 2 (σ = √68 ≈ 8.2)
//!   (`QSMART_SDF.m` l. 12–13, 20–21; `sdf_curvature.m` l. 8). QSM.rs follows the toolbox.
//!
//! # Agreement with the original
//!
//! `tests/qsmart_qsmci_parity.rs` (measured 2026-11-02) runs each stage on the inputs the verified
//! QSM-CI `qsmart-matlab` v4 container (QSMxT/QSM-CI#296, #355, bit-identical to licensed MATLAB)
//! gave its own, on a 36×36×28 vessel phantom at 3 T; the fixture is regenerated in Actions by
//! `tests/data/qsmart_qsmci_small.py`. Against the toolbox's intermediates: the vessel mask is
//! identical; the total field (Laplacian unwrapping and the echo fit) differs by a constant 4.3e-3
//! ppm, the Laplacian's free constant, and by NRMSE 0.024 % without it. That constant is per echo:
//! `lapunwrap.m` divides by `(k2 + eps)`, so its DC bin is FFT rounding over eps, an arbitrary
//! offset in each echo's unwrapped phase that this port sets to 0. After the magnitude-weighted
//! fit the offsets are no longer one constant, and where the fit residual sits at the threshold they
//! flip `R_0` (in vivo, s005001 Prisma: −0.0018 to −0.0090 rad, total field 0.24 % NRMSE, 596 `R_0`
//! voxels, 7 in the mask; adding the offsets reproduces the toolbox's total field to 1.6e-15;
//! QSMxT/QSM-CI#421). They depend on FFTW's rounding and cannot be reproduced; SDF stage 1 by 3.8e-5 %
//! and stage 2 by 1.6e-5 % (float32 rounding of the fixture; the 10.9 % / 2.1 % before
//! astewartau/QSM.rs#370 were the curvature step, #320); iLSQR stage 1 by 1.0e-4 % and stage 2 by
//! 1.0e-3 %, STI's single-precision floor (0.15 % / 0.094 % before astewartau/QSM.rs#396, the
//! dipole kernel's rounding on the magic angle; see [`ilsqr`](fn@crate::inversion::ilsqr)); and
//! the offset adjustment is identical (2e-7 %, float32 rounding of the fixture). End to end from
//! the container's total field and `R_0`, [`run_qsmart`] is **1.0e-3 %** from the toolbox's χ
//! (14.7 % before #370, 0.094 % before #396). These iLSQR numbers apply the original's γ
//! mismatch: QSMART turns ppm into rad/s with its γ = 2.675e8 rad/s/T, and STI's `QSM_iLSQR`
//! turns rad/s back with 2π·42.575 MHz/T, so the original's χ is 2.2e-5 (relative) below the χ
//! its field implies. QSM.rs uses one γ throughout and does not reproduce that (2.5e-3 %
//! without it). On QSM-CI's full-size data, the
//! `qsmart` parity pair (QSMxT/QSM-CI#355, total field and `R_0` fed, `qsmart-reference` offset
//! grid on the odd-sized sim) is 0.359 % on the sim and 0.779 % on the KKI travelling head.
//!
//! **The whole pipeline is sensitive to rounding in N4.** QSMART's mask is BET on the N4-corrected
//! first echo, and BET moves its edge on differences far below N4's accuracy. Every later stage
//! (vessel detection, both SDF stages, both inversions) follows the mask. The QSM-CI reference of
//! QSMART v1.0's own pipeline (`toolbox-pipeline-qsmart`, verified bit-identical to licensed
//! MATLAB) was run on the in-vivo s005001 Prisma scan twice: once with ANTs' N4 at 32+ threads, once
//! at 1 thread, everything else identical. The masks differ in 3,131 of 1.59 M voxels (Dice
//! 0.9990). χ differs by 15.1 % NRMSE over the mask, and by 9.1 % and 6.0 % inside it eroded by 3
//! and 6 voxels (QSMxT/QSM-CI#421, 2026-11-10). QSMxT's `qsmart` pipeline, whose N4 is this
//! crate's port ([`crate::utils::n4`], 0.0003 % from ANTs on QSMART's file), is 14.6 % from the
//! single-threaded reference (9.2 % and 6.6 % eroded): within the reference's own spread. A
//! comparison of QSMART's χ maps from different N4 builds or thread counts should expect that much.
//!
//! # Recommended with QSMART
//!
//! Three of the settings above are recommended (preselected) as one group whenever QSMART is the
//! inversion, rather than offered only as the authors' settings (orchestrator decision 142,
//! 2026-11-13; rules `qsmart.unwrap-laplacian`, `qsmart.field-echofit`, `qsmart.mask-no-erosion`,
//! one shared reason): **Laplacian unwrapping, QSMART's echo fit and no mask erosion**. QSMART
//! keeps the brain's edge, where the phase is least reliable. Laplacian unwrapping is not thrown
//! off by that phase, and the echo fit's reliability map `R_0` keeps it out of the inversions;
//! with a path-based unwrapper (ROMEO), errors at the edge become artefacts across the cortex.
//! The three hold together: the unreduced mask is what makes ROMEO's edge errors reach the
//! cortex, so recommending one without the others would not help.
//!
//! Measured on Bunya (2026-11-13, QSMxT main 22e9351; `/scratch/user/uqaste15/qsmart-refs`, scores
//! and figures in the project's `2026-11-13-qsmart-refs` folder): QSMxT's `qsmart` pipeline with
//! one setting changed at a time, on QSM-CI's simulated head (magnitude ×10, see below) and on
//! the EMTP travelling head s003001 (Siemens Prisma, GE MR750w, Philips Achieva). χ against the
//! pipeline's own result (NRMSE over its mask), against the ground truth on the simulation (XSIM),
//! and the RMS of χ in the mask's outer band:
//!
//! - **ROMEO instead of Laplacian unwrapping**, with QSMART's mask: χ NRMSE 128-141 % (Prisma),
//!   583 % (Achieva), 651 % (MR750w), and the 99.5th percentile of |χ| 1.0-1.4 ppm on GE and
//!   Philips against 0.14-0.16 ppm: a ring of artefact along the cortex. With QSMxT's own eroded
//!   phase-quality mask, ROMEO and QSMART together do not show it (NRMSE 80-108 %, |χ| p99.5
//!   0.15-0.18 ppm, the spread of a different mask).
//! - **A weighted echo average instead of the echo fit**: the outer band's χ RMS rose 24-54 % in
//!   vivo (31.5 → 39.0 ppb Prisma, 53.7 → 82.5 MR750w, 36.4 → 53.3 Achieva), and XSIM fell on the
//!   simulation (0.150 → 0.140; 0.223 → 0.214 with Frangi's c at 0.25 × the brain's median, which
//!   keeps the vessel mask from taking over half the brain).
//! - **Eroding the mask by one voxel**: XSIM fell on the simulation (0.150 → 0.144; 0.223 → 0.214
//!   with the scaled c). Its authors' reason is the stronger one: avoiding erosion is what QSMART's
//!   spatially dependent filtering is for (paper §1, §5), so this rule's basis is Stated.
//!
//! The other reference settings stay the authors' settings (`reference`): the parity settings
//! (precision, grid, N4 geometry, referencing) changed χ by at most 2.4 %, and the mask recipe's
//! steps by amounts that read as a different mask rather than a better one.
//!
//! **The mask's intensity threshold of 100** (`qsmart.mask-threshold`) is a fixed value on the
//! N4-corrected first echo, so the rule applies only once N4 and a magnitude input are chosen: on
//! the makehomogeneous-corrected magnitude or the phase-quality map it removed every voxel and the
//! run stopped. It still removes every voxel of a magnitude whose values are all below 100, such as
//! QSM-CI's simulated head (maximum ~60; hence the ×10 above); QSMxT stops on an empty mask with a
//! plain message.
//!
//! # Pipeline rules
//!
//! The facts above that a configuration can depart from are published as rules in
//! [`crate::pipeline::rules::RULES`] (each with its strength, basis, reason and source): `qsmart.mask-bet`, `qsmart.unwrap-laplacian`, `qsmart.laplacian-solver`, `qsmart.unwrap-unmasked`, `qsmart.field-echofit`, `qsmart.inner-inversion`, `qsmart.ilsqr-iterations`, `qsmart.ilsqr-pad`, `qsmart.ilsqr-single` (STI's single-precision iLSQR), `qsmart.fit-threshold` (v1.0's fixed 40), `qsmart.offset-grid` (`adjust_offset.m`'s grid), `qsmart.mask-input`, `qsmart.mask-n4`, `qsmart.mask-n4-make-nii` (N4 on make_nii's axis-aligned header, [`N4Geometry::MakeNii`](crate::pipeline::config::N4Geometry::MakeNii)), `qsmart.bet-f`, `qsmart.mask-threshold`, `qsmart.mask-majority`, `qsmart.mask-close`, `qsmart.mask-no-erosion` (brainmask.m's recipe: [`MaskOp::MinIntensity`], [`MaskOp::Majority`], [`MaskOp::Close`]), `qsmart.reference-none` (`QSMART.m` l. 43-45 ends
//! with `adjust_offset`'s combined χ; nothing references it afterwards).

use super::config::*;
use super::observer::{Observer, VolumeRef};

/// Names of the intermediates [`run_qsmart`] reports through [`Observer::output`], in the order
/// they are produced. Each is reported once per run, [`VESSEL_PROXIMITY_STAGE2`] only when stage
/// 2's σ2 is above 0. All are in the field's grid; the maps the authors' toolbox saves are named
/// with its file name (`QSMART_toolbox_v1.0`, written to its output folder as it runs).
///
/// [`VESSEL_PROXIMITY_STAGE2`]: outputs::VESSEL_PROXIMITY_STAGE2
pub mod outputs {
    /// The vessel magnitude's morphological bottom-hat, the input to Frangi's filter, over the
    /// whole volume (`test.nii`; [`VesselMap::BottomHat`](crate::utils::VesselMap::BottomHat)).
    pub const VESSEL_BOTTOM_HAT: &str = "vessel_bottom_hat";
    /// Frangi's vesselness of the bottom-hat inside the brain mask (`enhanced.nii`); voxels above
    /// its Otsu threshold are vessel
    /// ([`VesselMap::Vesselness`](crate::utils::VesselMap::Vesselness)).
    pub const VESSELNESS: &str = "vesselness";
    /// Vessels found by vasculature detection ([`VolumeRef::Mask`](super::VolumeRef::Mask),
    /// 1 = vessel, always inside the brain mask; the complement of the toolbox's `vasc_only.nii`
    /// inside the mask). Stage 2 runs on the brain mask minus these.
    pub const VESSEL_MASK: &str = "vessel_mask";
    /// Stage 1's initial proximity map `prox1`
    /// ([`SdfMap::InitialProximity`](crate::bgremove::SdfMap::InitialProximity)).
    pub const INITIAL_PROXIMITY_STAGE1: &str = "initial_proximity_stage1";
    /// The scaled Gaussian curvature of the mask's surface, `curvI` (`curvature.nii`;
    /// [`SdfMap::Curvature`](crate::bgremove::SdfMap::Curvature)). Both stages compute it from the
    /// same mask (brain mask × `R_0`), so it is reported once, from stage 1.
    pub const CURVATURE: &str = "curvature";
    /// Stage 1's proximity map `prox` (`prox.nii` after stage 1;
    /// [`SdfMap::Proximity`](crate::bgremove::SdfMap::Proximity)).
    pub const PROXIMITY_STAGE1: &str = "proximity_stage1";
    /// Stage 1's smoothing widths `alpha` in voxels (`alpha.nii` after stage 1;
    /// [`SdfMap::Alpha`](crate::bgremove::SdfMap::Alpha)).
    pub const ALPHA_STAGE1: &str = "alpha_stage1";
    /// Stage-1 local field: SDF over the whole brain mask, vessels included (ppm;
    /// `lfs_sdf_1.nii`, which the toolbox writes before converting to ppm).
    pub const LOCAL_FIELD_STAGE1: &str = "local_field_stage1";
    /// Stage-1 susceptibility: inner inversion of the stage-1 local field over the brain mask
    /// (ppm, unreferenced; `QSM_1.nii`).
    pub const CHI_STAGE1: &str = "chi_stage1";
    /// Stage 2's initial proximity map `prox1` (σ1 of stage 2).
    pub const INITIAL_PROXIMITY_STAGE2: &str = "initial_proximity_stage2";
    /// Stage 2's vessel proximity map `prox2`
    /// ([`SdfMap::VesselProximity`](crate::bgremove::SdfMap::VesselProximity)).
    pub const VESSEL_PROXIMITY_STAGE2: &str = "vessel_proximity_stage2";
    /// Stage 2's proximity map `prox`, including `prox2` (`prox.nii` as the toolbox leaves it).
    pub const PROXIMITY_STAGE2: &str = "proximity_stage2";
    /// Stage 2's smoothing widths `alpha` in voxels, 1 in vessels (`alpha.nii` as the toolbox
    /// leaves it).
    pub const ALPHA_STAGE2: &str = "alpha_stage2";
    /// Stage-2 local field: vessel-aware SDF on the tissue-only field (ppm; `lfs_sdf_2.nii`).
    pub const LOCAL_FIELD_STAGE2: &str = "local_field_stage2";
    /// Stage-2 susceptibility: inner inversion of the stage-2 local field over tissue only
    /// (ppm, unreferenced, zero in vessels; `QSM_2.nii`).
    pub const CHI_STAGE2: &str = "chi_stage2";
    /// The two stages combined before the offset adjustment: stage-1 χ in the vessels, stage-2 χ
    /// elsewhere (ppm, unreferenced; `combined_chi.nii`). The result is this plus one offset in
    /// the vessels ([`adjust_offset`](crate::utils::adjust_offset)).
    pub const CHI_COMBINED: &str = "chi_combined";
}

/// The name stage `stage` (1 or 2) of [`run_qsmart`] reports an SDF map under, if it reports it.
fn sdf_output(stage: u8, map: crate::bgremove::SdfMap) -> Option<&'static str> {
    use crate::bgremove::SdfMap as M;
    Some(match (stage, map) {
        (1, M::InitialProximity) => outputs::INITIAL_PROXIMITY_STAGE1,
        (1, M::Curvature) => outputs::CURVATURE,
        (1, M::Proximity) => outputs::PROXIMITY_STAGE1,
        (1, M::Alpha) => outputs::ALPHA_STAGE1,
        (2, M::InitialProximity) => outputs::INITIAL_PROXIMITY_STAGE2,
        (2, M::VesselProximity) => outputs::VESSEL_PROXIMITY_STAGE2,
        (2, M::Proximity) => outputs::PROXIMITY_STAGE2,
        (2, M::Alpha) => outputs::ALPHA_STAGE2,
        // Stage 1 has no vessel proximity; stage 2's curvature is stage 1's (same mask).
        _ => return None,
    })
}

/// Run QSMART two-stage QSM reconstruction.
///
/// # Arguments
/// * `field_ppm` - Total field in ppm (after field mapping)
/// * `mask` - Binary brain mask
/// * `reliability` - QSMART's reliability map `R_0` (1 = reliable), from its echo fit
///   ([`qsmart_echofit`](crate::utils::qsmart_echofit)). Both stages run on `mask` × `R_0`, as
///   `QSMART.m` does; vasculature detection uses `mask` alone. `None` means every voxel is
///   reliable.
/// * `magnitude` - Combined magnitude (for vasculature detection and, when the inner
///   inversion is MEDI, edge weighting; uniform if None)
/// * `metadata` - Scan metadata
/// * `inversion_config` - Inversion configuration. QSMART-specific settings (SDF,
///   vasculature, iLSQR iteration cap and padding) come from `inversion_config.qsmart`; the
///   inner dipole inversion algorithm is selected by `inversion_config.qsmart.inversion` and
///   tuned via the matching per-algorithm field on this config. With the default iLSQR, the
///   inversion is STI Suite's [`ilsqr`](fn@crate::inversion::ilsqr) with QSMART's arguments
///   (`qsmart.ilsqr_max_iter`, `qsmart.ilsqr_pad_mm`; the artefact tolerance comes from
///   `inversion_config.ilsqr`).
/// * `reference` - QSM referencing method
/// * `observer` - Receives progress (step of 6) and the intermediates named in [`outputs`] as
///   they are produced, as borrowed slices. A plain `FnMut(usize, usize)` progress closure works
///   here too and ignores the intermediates.
///
/// # Returns
/// Susceptibility map in ppm (referenced): the stage-1 and stage-2 χ combined by offset
/// adjustment, zero outside the brain mask.
pub fn run_qsmart(
    field_ppm: &[f64],
    mask: &[u8],
    reliability: Option<&[u8]>,
    magnitude: Option<&[f64]>,
    metadata: &ScanMetadata,
    inversion_config: &InversionConfig,
    reference: QsmReference,
    observer: &mut dyn Observer,
) -> Result<Vec<f64>, PipelineError> {
    // Refused up front rather than part-way through the two inversions below.
    metadata.require_contiguous_slices()?;
    let (nx, ny, nz) = metadata.dims;
    let bdir = metadata.b0_direction;
    let n_voxels = nx * ny * nz;
    let grid = metadata.grid();
    let qsmart_params = &inversion_config.qsmart;

    // QSMART runs a standard dipole inversion per stage; the two pipeline-level
    // algorithms can't be nested here.
    if matches!(
        qsmart_params.inversion,
        InversionAlgorithm::Qsmart | InversionAlgorithm::Tgv
    ) {
        return Err(PipelineError::InvalidConfig(
            "QSMART inversion cannot be Qsmart or Tgv".into(),
        ));
    }

    // Inner inversion config: same per-algorithm params as the caller, with the
    // QSMART-selected algorithm.
    let mut inner_config = inversion_config.clone();
    inner_config.algorithm = qsmart_params.inversion;
    // QSMART's two stages are its own recipe: HEIDI's cone fill is not part of it.
    inner_config.apply_heidi = false;
    // The original QSMART (QSMART_toolbox_v1.0/QSMART.m) calls STI Suite's QSM_iLSQR for both
    // stages as `QSM_iLSQR(lfs, mask, 'H', z_prjs, 'voxelsize', res, 'niter', 50, 'TE', 1000,
    // 'B0', B0)`: no `'padsize'` (STI's default, 6 mm) and both LSQR solves capped at 50
    // iterations. TE/B0 only convert units (the field here is already in ppm).
    let ilsqr_params = crate::inversion::IlsqrParams {
        max_iter: qsmart_params.ilsqr_max_iter,
        pad_mm: qsmart_params.ilsqr_pad_mm,
        ..inversion_config.ilsqr.clone()
    };
    if matches!(inner_config.algorithm, InversionAlgorithm::Ilsqr) {
        ilsqr_params.validate().map_err(|e| PipelineError::InvalidConfig(format!("QSMART: {e}")))?;
    }
    let invert = |lfs: &[f64], m: &[u8]| -> Result<Vec<f64>, PipelineError> {
        if matches!(inner_config.algorithm, InversionAlgorithm::Ilsqr) {
            let (chi, _, _, _) = crate::inversion::ilsqr(lfs, m, &grid, bdir, &ilsqr_params, |_, _| {});
            Ok(chi)
        } else {
            super::inversion::run_dipole_inversion(lfs, m, metadata, &inner_config, magnitude, &mut |_, _| {})
        }
    };

    // Step 1: Vasculature detection (vasc_mask: 1 = tissue, 0 = vessel)
    observer.progress(1, 6);
    let uniform_mag = vec![1.0f64; n_voxels];
    let mag = magnitude.unwrap_or(&uniform_mag);
    let vasc_params = crate::utils::VasculatureParams {
        sphere_radius: qsmart_params.vasc_sphere_radius,
        frangi_scale_range: qsmart_params.frangi_scale_range,
        frangi_scale_ratio: qsmart_params.frangi_scale_ratio,
        frangi_c: qsmart_params.frangi_c,
    };
    let vasc_mask = crate::utils::generate_vasculature_mask_with_maps(
        mag, mask, &grid, &vasc_params, |_, _| {},
        &mut |map, v| observer.output(match map {
            crate::utils::VesselMap::BottomHat => outputs::VESSEL_BOTTOM_HAT,
            crate::utils::VesselMap::Vesselness => outputs::VESSELNESS,
        }, VolumeRef::Real(v)),
    )
    .map_err(|e| PipelineError::InvalidConfig(format!("QSMART: {e}")))?;
    {
        let vessel_mask: Vec<u8> = vasc_mask.iter().map(|&v| u8::from(v < 0.5)).collect();
        observer.output(outputs::VESSEL_MASK, VolumeRef::Mask(&vessel_mask));
    }

    // QSMART.m's `mask.*R_0`: the region both stages reconstruct.
    if reliability.is_some_and(|r| r.len() != n_voxels) {
        return Err(PipelineError::InvalidConfig("QSMART: reliability map does not match the grid".into()));
    }
    let weighted_mask: Vec<f64> = (0..n_voxels)
        .map(|i| if mask[i] != 0 && reliability.is_none_or(|r| r[i] != 0) { 1.0 } else { 0.0 })
        .collect();
    let ones_vasc = vec![1.0f64; n_voxels];

    // Step 2: SDF stage 1 — background removal over the whole ROI (vessels included).
    observer.progress(2, 6);
    let sdf_params1 = crate::bgremove::SdfParams {
        sigma1: qsmart_params.sdf_sigma1_stage1,
        sigma2: qsmart_params.sdf_sigma2_stage1,
        lower_lim: qsmart_params.sdf_lower_lim,
        curv_constant: qsmart_params.sdf_curv_constant,
        use_curvature: true,
        vessel_proximity: false,
    };
    let lfs1 = crate::bgremove::sdf_with_maps(
        field_ppm, &weighted_mask, &ones_vasc, &grid, &sdf_params1, |_, _| {},
        &mut |map, v| if let Some(name) = sdf_output(1, map) { observer.output(name, VolumeRef::Real(v)) },
    );
    observer.output(outputs::LOCAL_FIELD_STAGE1, VolumeRef::Real(&lfs1));

    // Step 3: dipole inversion stage 1 over the whole ROI.
    observer.progress(3, 6);
    let mask_stage1: Vec<u8> = weighted_mask.iter().map(|&v| if v > 0.1 { 1 } else { 0 }).collect();
    let chi1 = invert(&lfs1, &mask_stage1)?;
    observer.output(outputs::CHI_STAGE1, VolumeRef::Real(&chi1));

    // Step 4: SDF stage 2 — tissue-only, vessel-aware (mask-zeroed field input).
    observer.progress(4, 6);
    let sdf_params2 = crate::bgremove::SdfParams {
        sigma1: qsmart_params.sdf_sigma1_stage2,
        sigma2: qsmart_params.sdf_sigma2_stage2,
        lower_lim: qsmart_params.sdf_lower_lim,
        curv_constant: qsmart_params.sdf_curv_constant,
        use_curvature: true,
        vessel_proximity: true,
    };
    let field_weighted: Vec<f64> = field_ppm.iter()
        .zip(weighted_mask.iter())
        .map(|(&f, &m)| f * m)
        .collect();
    let lfs2 = crate::bgremove::sdf_with_maps(
        &field_weighted, &weighted_mask, &vasc_mask, &grid, &sdf_params2, |_, _| {},
        &mut |map, v| if let Some(name) = sdf_output(2, map) { observer.output(name, VolumeRef::Real(v)) },
    );
    observer.output(outputs::LOCAL_FIELD_STAGE2, VolumeRef::Real(&lfs2));

    // Step 5: dipole inversion stage 2 over tissue only (in-mask AND not vessel).
    observer.progress(5, 6);
    let mask_stage2: Vec<u8> = weighted_mask.iter()
        .zip(vasc_mask.iter())
        .map(|(&m, &v)| if m > 0.1 && v > 0.5 { 1 } else { 0 })
        .collect();
    let chi2 = invert(&lfs2, &mask_stage2)?;
    observer.output(outputs::CHI_STAGE2, VolumeRef::Real(&chi2));

    // Step 6: offset adjustment (combine stages) and reference.
    // removed_voxels = vessel regions (in mask but excluded from stage 2).
    // Everything is in ppm here, so adjust_offset's lfs rescale is the identity (ppm = 1.0).
    observer.progress(6, 6);
    let removed_voxels: Vec<f64> = weighted_mask.iter()
        .zip(vasc_mask.iter())
        .map(|(&m, &v)| m - v)
        .collect();
    let crate::utils::QsmartOffset { mut chi, combined, .. } = crate::utils::adjust_offset(
        &removed_voxels, &lfs1, &chi1, &chi2, &grid, bdir, 1.0, qsmart_params.adjust_offset_grid,
    );
    observer.output(outputs::CHI_COMBINED, VolumeRef::Real(&combined));
    drop(combined);
    // QSMART susceptibility is only defined inside the brain mask.
    for (c, &m) in chi.iter_mut().zip(mask.iter()) {
        if m == 0 {
            *c = 0.0;
        }
    }

    Ok(super::referencing::apply_reference(&chi, mask, reference))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_run_qsmart_basic() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let field = vec![0.01; n];
        let mask = vec![1u8; n];
        let meta = ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig {
            algorithm: InversionAlgorithm::Qsmart,
            qsmart: crate::utils::QsmartParams::for_field_strength(3.0),
            ..Default::default()
        };

        let result = run_qsmart(
            &field, &mask, None, None, &meta, &config, QsmReference::Mean,
            &mut (),
        );
        assert!(result.is_ok());
        let chi = result.unwrap();
        assert_eq!(chi.len(), n);
        for &v in &chi {
            assert!(v.is_finite(), "QSMART output must be finite");
        }
    }

    #[test]
    fn test_run_qsmart_swappable_inversion() {
        // QSMART with a non-default inner inversion (TKD) should run end to end.
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let field = vec![0.01; n];
        let mask = vec![1u8; n];
        let meta = ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let mut qsmart = crate::utils::QsmartParams::for_field_strength(3.0);
        qsmart.inversion = InversionAlgorithm::Tkd;
        let config = InversionConfig {
            algorithm: InversionAlgorithm::Qsmart,
            qsmart,
            ..Default::default()
        };

        let chi = run_qsmart(
            &field, &mask, None, None, &meta, &config, QsmReference::Mean,
            &mut (),
        )
        .unwrap();
        assert_eq!(chi.len(), n);
        for &v in &chi {
            assert!(v.is_finite(), "QSMART output must be finite");
        }
    }

    #[test]
    fn test_run_qsmart_reports_intermediates() {
        #[derive(Default)]
        struct Recorder {
            steps: Vec<(usize, usize)>,
            outputs: Vec<(&'static str, Vec<f64>)>,
        }
        impl Observer for Recorder {
            fn progress(&mut self, done: usize, total: usize) {
                self.steps.push((done, total));
            }
            fn output(&mut self, name: &'static str, volume: VolumeRef<'_>) {
                let data = match volume {
                    VolumeRef::Real(v) => v.to_vec(),
                    VolumeRef::Mask(m) => m.iter().map(|&b| b as f64).collect(),
                };
                self.outputs.push((name, data));
            }
        }

        let (nx, ny, nz) = (12, 12, 12);
        let n = nx * ny * nz;
        let field: Vec<f64> = (0..n).map(|i| 0.01 * ((i % 7) as f64 - 3.0)).collect();
        let magnitude: Vec<f64> = (0..n).map(|i| if i % 11 == 0 { 0.2 } else { 1.0 }).collect();
        let mask = vec![1u8; n];
        let meta = ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let mut qsmart = crate::utils::QsmartParams::for_field_strength(3.0);
        qsmart.inversion = InversionAlgorithm::Tkd;
        let config = InversionConfig { algorithm: InversionAlgorithm::Qsmart, qsmart, ..Default::default() };

        let mut rec = Recorder::default();
        let chi = run_qsmart(
            &field, &mask, None, Some(&magnitude), &meta, &config, QsmReference::None, &mut rec,
        )
        .unwrap();
        // Reporting intermediates does not change the result.
        let plain = run_qsmart(
            &field, &mask, None, Some(&magnitude), &meta, &config, QsmReference::None, &mut (),
        )
        .unwrap();
        assert_eq!(chi, plain);

        assert_eq!(rec.steps, (1..=6).map(|i| (i, 6)).collect::<Vec<_>>());
        let names: Vec<_> = rec.outputs.iter().map(|(name, _)| *name).collect();
        assert_eq!(
            names,
            [
                outputs::VESSEL_BOTTOM_HAT,
                outputs::VESSELNESS,
                outputs::VESSEL_MASK,
                outputs::INITIAL_PROXIMITY_STAGE1,
                outputs::CURVATURE,
                outputs::PROXIMITY_STAGE1,
                outputs::ALPHA_STAGE1,
                outputs::LOCAL_FIELD_STAGE1,
                outputs::CHI_STAGE1,
                outputs::INITIAL_PROXIMITY_STAGE2,
                outputs::VESSEL_PROXIMITY_STAGE2,
                outputs::PROXIMITY_STAGE2,
                outputs::ALPHA_STAGE2,
                outputs::LOCAL_FIELD_STAGE2,
                outputs::CHI_STAGE2,
                outputs::CHI_COMBINED,
            ]
        );
        let output = |name: &str| &rec.outputs.iter().find(|(n, _)| *n == name).unwrap().1;
        for (name, data) in &rec.outputs {
            assert_eq!(data.len(), n, "{name}");
            assert!(data.iter().all(|v| v.is_finite()), "{name}");
        }
        // Stage 2 inverts tissue only, so its χ is zero in vessels, where its smoothing width is 1.
        let vessels = output(outputs::VESSEL_MASK);
        let chi2 = output(outputs::CHI_STAGE2);
        let alpha2 = output(outputs::ALPHA_STAGE2);
        for ((&v, &c), &a) in vessels.iter().zip(chi2).zip(alpha2) {
            assert!(v == 0.0 || v == 1.0);
            if v == 1.0 {
                assert_eq!((c, a), (0.0, 1.0));
            }
        }
        // Unreferenced, the result is the combined map plus one offset in the vessels.
        let combined = output(outputs::CHI_COMBINED);
        let offset: Vec<f64> = chi.iter().zip(combined).map(|(a, b)| a - b).collect();
        assert!(vessels.contains(&1.0), "the phantom has vessels");
        let in_vessels = offset.iter().zip(vessels).find(|(_, &v)| v == 1.0).map(|(o, _)| *o).unwrap();
        for (&o, &v) in offset.iter().zip(vessels) {
            assert!((o - if v == 1.0 { in_vessels } else { 0.0 }).abs() < 1e-12);
        }

        // A progress closure is an observer too.
        let mut steps = 0;
        run_qsmart(
            &field, &mask, None, Some(&magnitude), &meta, &config, QsmReference::None,
            &mut |_: usize, _: usize| steps += 1,
        )
        .unwrap();
        assert_eq!(steps, 6);
    }

    #[test]
    fn unreliable_voxels_are_left_out_of_both_stages() {
        // R_0 = 0 takes a voxel out of both stages' region (QSMART.m's `mask.*R_0`), as an
        // unmasked voxel would be, but not out of the vessel search or the brain mask.
        #[derive(Default)]
        struct Chis(Vec<(&'static str, Vec<f64>)>);
        impl Observer for Chis {
            fn progress(&mut self, _: usize, _: usize) {}
            fn output(&mut self, name: &'static str, volume: VolumeRef<'_>) {
                if let VolumeRef::Real(v) = volume { self.0.push((name, v.to_vec())); }
            }
        }
        let (nx, ny, nz) = (12, 12, 12);
        let n = nx * ny * nz;
        let field: Vec<f64> = (0..n).map(|i| 0.01 * ((i % 7) as f64 - 3.0)).collect();
        let mask = vec![1u8; n];
        let reliability: Vec<u8> = (0..n).map(|i| u8::from(i % 5 != 0)).collect();
        let meta = ScanMetadata {
            dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0), echo_times: vec![0.005],
            field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0), slice_geometry: None, affine: None,
        };
        let mut qsmart = crate::utils::QsmartParams::for_field_strength(3.0);
        qsmart.inversion = InversionAlgorithm::Tkd;
        let config = InversionConfig { algorithm: InversionAlgorithm::Qsmart, qsmart, ..Default::default() };
        let mut rec = Chis::default();
        run_qsmart(&field, &mask, Some(&reliability), None, &meta, &config, QsmReference::None, &mut rec).unwrap();
        // Vessel detection runs on the brain mask, not mask × R_0, and the curvature map is 1 off
        // the surface of mask × R_0 (inside it or not).
        let on_mask = [outputs::VESSEL_BOTTOM_HAT, outputs::VESSELNESS, outputs::CURVATURE];
        for (name, v) in rec.0.iter().filter(|(name, _)| !on_mask.contains(name)) {
            for i in (0..n).filter(|&i| reliability[i] == 0) {
                assert_eq!(v[i], 0.0, "{name} at unreliable voxel {i}");
            }
        }
        let short = vec![1u8; n - 1];
        assert!(run_qsmart(&field, &mask, Some(&short), None, &meta, &config, QsmReference::None, &mut ()).is_err());
    }

    #[test]
    fn test_run_qsmart_rejects_nested_pipeline_inversion() {
        let (nx, ny, nz) = (4, 4, 4);
        let n = nx * ny * nz;
        let meta = ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let mut qsmart = crate::utils::QsmartParams::for_field_strength(3.0);
        qsmart.inversion = InversionAlgorithm::Qsmart;
        let config = InversionConfig {
            algorithm: InversionAlgorithm::Qsmart,
            qsmart,
            ..Default::default()
        };

        let result = run_qsmart(
            &vec![0.0; n], &vec![1u8; n], None, None, &meta, &config,
            QsmReference::Mean, &mut (),
        );
        assert!(result.is_err());
    }
}
