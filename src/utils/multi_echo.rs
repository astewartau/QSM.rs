//! Multi-echo field mapping utilities
//!
//! Provides phase offset removal, weighted B0 estimation, bipolar correction,
//! and multi-echo linear fit for multi-echo GRE data.
//!
//! Phase offset removal is based on the HIP (Hermitian Inner Product) technique
//! from ASPIRE/MCPC-3D-S:
//! Eckstein, K., et al. (2018). "Computationally Efficient Combination of
//! Multi-channel Phase Data From Multi-echo Acquisitions (ASPIRE)."
//! Magnetic Resonance in Medicine, 79:2996-3006. https://doi.org/10.1002/mrm.26963
//!
//! # Reference pipeline
//!
//! The reference implementations are the authors' MriResearchTools.jl (korbinian90, commit
//! 771eadf) and the `romeo` CLI in ROMEO.jl (08776d4); file:line refer to those trees.
//!
//! - **MCPC-3D-S** ([`phase_offset_removal`]): `mcpc3ds` uses echoes 1 and 2 for the HIP
//!   (`echoes=[1,2]`), unwraps the HIP with ROMEO weighted by `sqrt(|HIP|)` inside its own
//!   `robustmask` of that weight, scales by `TE₁/ΔTE`, smooths the offset with
//!   `gaussiansmooth3d_phase` at `sigma=[10,10,5]` *voxels*, and removes it from every echo
//!   (`src/mcpc3ds.jl:16-17,39-52`). [`phase_offset_removal`] makes the same `robustmask` and,
//!   as `mcpc3ds`, leaves the offset and the corrected phase NaN where the masked smoothing
//!   cannot reach; it returns those voxels as invalid ([`PhaseOffsetRemoval::valid`]; until
//!   2026-11 they kept their raw phase, which caused ring artefacts on GE and Philips data, see
//!   [`phase_offset_removal`]). The pipeline's default sigma (`field_mapping.phase_offset_sigma_mm`)
//!   is the ROMEO CLI's 7 mm per axis divided by the voxel size (not `mcpc3ds`'s `[10, 10, 5]`
//!   voxels); the CLI says to reduce it "to a few voxels" on a small field of view and 0 along a
//!   single-slice axis (ROMEO.jl `ext/RomeoApp/argparse.jl:79-91`, `caller.jl:137-141`).
//!   [`PhaseOffsetParams::default`]'s `[4, 4, 4]` matches neither and is not used by the
//!   pipeline. TE₁ must differ from TE₂ (`caller.jl:118-120`).
//! - **Bipolar correction** ([`bipolar_correction`]): MriResearchTools' `bipolar_correction!`,
//!   after Eckstein's thesis §3.1.3 (`src/mcpc3ds.jl:97-129`): needs ≥ 3 echoes, uses echoes
//!   1–3, smooths the artefact with the MCPC-3D-S sigma and unwraps it with ROMEO
//!   (`correctglobal=true`). Off by default in `mcpc3ds` and the CLI. Agrees with
//!   `bipolar_correction!` to 8.9e-16 rad on the 4-echo phantom of `tests/mritools_parity.rs`
//!   (it was up to 0.48 rad off before its smoothing was MriResearchTools'; astewartau/QSM.rs#319,
//!   see [`bipolar_correction`]).
//! - **Weighted average** ([`calculate_b0_weighted`]): `calculateB0_unwrapped` with
//!   `:phase_snr` (`mag·TE`) by default (`src/romeofunctions.jl:13-24`; CLI
//!   `--B0-phase-weighting`, `argparse.jl:67-70`); "the phase offsets have to be removed prior"
//!   (`romeofunctions.jl:3-7`). MriResearchTools' `:simulated_mag` (`exp(−TE/20)·TE`,
//!   `romeofunctions.jl:33-35`) is not ported; [`B0WeightType::AssumedDecay`] is UK Biobank's.
//!   Every ported weighting matches `calculateB0_unwrapped` to 3e-16 relative
//!   (`tests/mritools_parity.rs`, measured 2026-10-30).
//! - **Linear fit** ([`multi_echo_linear_fit`]): after QSM.jl's `multi_echo_linear_fit`
//!   (kamesy/QSM.jl fde4b92, `src/utils/multi_echo.jl:209-260`; phase offset modelled by
//!   default, `W` the square root of the weights, e.g. `mag/σ`) and QSMART's `echofit.m`. Each
//!   echo is weighted by its magnitude, which is QSM.jl's fit with `W = sqrt(mag)`; with that,
//!   `tests/linearfit_qsmjl_parity.rs` matches QSM.jl (in the verified QSM-CI `julia-qsm` image,
//!   QSMxT/QSM-CI#299) to 5e-16 relative in the slope and 4e-15 rad in the offset, with and
//!   without the offset (measured 2026-10-30).
//! - **Robust fit** ([`multi_echo_robust_fit`]) is QSM.rs's own (IRLS with Tukey/Huber loss);
//!   it has no external reference, and its defaults rest on the measurements recorded on
//!   [`RobustLoss`] and [`RobustFitParams`].
//!
//! None of these assumes a field strength, resolution or B0 direction; the smoothing sigmas are
//! in voxels.

/// Parameters for phase offset removal.
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Debug)]
pub struct PhaseOffsetParams {
    /// Gaussian smoothing sigma in voxels [x, y, z] for phase offset estimation
    pub sigma: [f64; 3],
}

impl Default for PhaseOffsetParams {
    fn default() -> Self {
        Self {
            sigma: [4.0, 4.0, 4.0],
        }
    }
}

/// Parameters for multi-echo linear fit.
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct LinearFitParams {
    /// Estimate and remove constant phase offset
    pub estimate_offset: bool,
}

impl Default for LinearFitParams {
    fn default() -> Self {
        Self {
            estimate_offset: true,
        }
    }
}

use std::f64::consts::PI;
use crate::Grid;
use crate::error::{check_len, InputError};
use crate::unwrap::romeo::{unwrap_romeo, RomeoParams};
use crate::unwrap::laplacian::{laplacian_unwrap, LaplacianSolver};
use crate::unwrap::bestpath::{unwrap_bestpath, BestPathParams};
use crate::unwrap::prelude::unwrap_prelude;
use crate::unwrap::UnwrapMethod;

const TWO_PI: f64 = 2.0 * PI;

/// Wrap angle to [-π, π]
#[inline]
fn wrap_to_pi(angle: f64) -> f64 {
    let mut a = angle % TWO_PI;
    if a > PI {
        a -= TWO_PI;
    } else if a < -PI {
        a += TWO_PI;
    }
    a
}

/// Index into 3D array (Fortran/column-major order)
#[cfg(test)]
#[inline(always)]
fn idx3d(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + j * nx + k * nx * ny
}

/// B0 weighting types. All but [`B0WeightType::AssumedDecay`] match MriResearchTools.jl.
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum B0WeightType {
    /// mag * TE - optimal for phase SNR (default)
    PhaseSNR,
    /// mag² * TE² - based on phase variance
    PhaseVar,
    /// Uniform weights
    Average,
    /// TE only
    TEs,
    /// Magnitude only
    Mag,
    /// Fixed per-echo weights computed from the echo times and an *assumed* T2*:
    /// UK Biobank's echo-combination weighting.
    ///
    /// The UK Biobank QSM pipeline (Wang et al. 2022, "Phenotypic and genetic associations of
    /// quantitative magnetic susceptibility in UK Biobank brain imaging", *Nat. Neurosci.*
    /// 25:818-831, doi:10.1038/s41593-022-01074-w) averages the unwrapped *phases* with
    /// `Wₑ = TEₑ·exp(−TEₑ/T2*)`, T2* = 40 ms for every participant, and divides by the
    /// equally weighted mean echo time: `f = Σ Wₑ φₑ / Σ Wₑ TEₑ`. In the `φ/TE` form used for
    /// every weight type here (`f = Σ wₑ (φₑ/TEₑ) / Σ wₑ`) that is `wₑ = TEₑ²·exp(−TEₑ/T2*)`.
    ///
    /// No T2* map and no magnitude enter it: the T2* is a single assumed constant, so every
    /// voxel gets the same echo weights. It is a heuristic, not the inverse-variance weighting
    /// for that decay. When magnitude images are available, [`Self::PhaseSNR`], which uses the
    /// measured magnitude in each voxel, is generally preferable.
    AssumedDecay {
        /// Assumed T2* in seconds (same unit as the echo times); must be positive.
        t2star_s: f64,
    },
}

impl B0WeightType {
    /// T2* assumed by [`B0WeightType::AssumedDecay`] when none is given: 40 ms, UK Biobank's value.
    pub const DEFAULT_ASSUMED_T2STAR_S: f64 = 0.040;

    /// [`B0WeightType::AssumedDecay`] with [`Self::DEFAULT_ASSUMED_T2STAR_S`].
    pub fn assumed_decay_default() -> Self {
        B0WeightType::AssumedDecay { t2star_s: Self::DEFAULT_ASSUMED_T2STAR_S }
    }

    /// Per-echo weight in the `φ/TE` form, `B0 = Σ w (φ/TE) / Σ w`.
    #[inline]
    pub fn weight(self, te: f64, mag: f64) -> f64 {
        match self {
            B0WeightType::PhaseSNR => mag * te,
            B0WeightType::PhaseVar => mag * mag * te * te,
            B0WeightType::Average => 1.0,
            B0WeightType::TEs => te,
            B0WeightType::Mag => mag,
            B0WeightType::AssumedDecay { t2star_s } => te * te * (-te / t2star_s).exp(),
        }
    }

    // Not `FromStr`: that trait returns `Result`, and this is deliberately infallible --
    // an unrecognised name falls back to `PhaseSNR` so a stale config string degrades to the
    // default weighting instead of failing the run. Renaming it would be a breaking change
    // for the downstream config layers that call it.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "phase_snr" | "phasesnr" => B0WeightType::PhaseSNR,
            "phase_var" | "phasevar" => B0WeightType::PhaseVar,
            "average" | "uniform" => B0WeightType::Average,
            "tes" | "te" => B0WeightType::TEs,
            "mag" | "magnitude" => B0WeightType::Mag,
            "assumed-decay" => B0WeightType::assumed_decay_default(),
            _ => B0WeightType::PhaseSNR, // default
        }
    }
}

/// Compute Hermitian Inner Product (HIP) between two echoes
///
/// HIP = conj(echo1) * echo2 = mag1 * mag2 * exp(i * (phase2 - phase1))
///
/// Returns (hip_phase, hip_mag) where:
/// - hip_phase = phase2 - phase1 (wrapped to [-π, π])
/// - hip_mag = mag1 * mag2
pub fn hermitian_inner_product(
    phase1: &[f64], mag1: &[f64],
    phase2: &[f64], mag2: &[f64],
    mask: &[u8],
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut hip_phase = vec![0.0; n];
    let mut hip_mag = vec![0.0; n];

    for i in 0..n {
        if mask[i] > 0 {
            hip_phase[i] = wrap_to_pi(phase2[i] - phase1[i]);
            hip_mag[i] = mag1[i] * mag2[i];
        }
    }

    (hip_phase, hip_mag)
}

/// `mcpc3ds`'s HIP over the whole volume: `hip = conj(echo₁)·echo₂` as `(angle(hip),
/// sqrt(|hip|))`, the phase and the weight (`src/mcpc3ds.jl:42-44`, 771eadf).
fn hip_weight(
    phases: &[impl AsRef<[f64]>],
    mags: &[impl AsRef<[f64]>],
    echoes: [usize; 2],
    n_total: usize,
) -> (Vec<f64>, Vec<f64>) {
    let [e1, e2] = echoes;
    let all = vec![1u8; n_total];
    let (hip_phase, hip_mag) = hermitian_inner_product(
        phases[e1].as_ref(), mags[e1].as_ref(),
        phases[e2].as_ref(), mags[e2].as_ref(),
        &all, n_total
    );
    (hip_phase, hip_mag.into_iter().map(f64::sqrt).collect())
}

/// MCPC-3D-S's own mask, `robustmask(sqrt(|hip|))` of the HIP of `echoes`, as MriResearchTools'
/// `mcpc3ds` makes it (`src/mcpc3ds.jl:44-46`, 771eadf). It is the mask [`phase_offset_removal`]
/// unwraps and smooths the offset in, and the one `mcpc3ds` hands to `bipolar_correction!`
/// (`mcpc3ds.jl:55`), so a caller that pairs the two with [`bipolar_correction`] passes this mask
/// to match the reference.
pub fn mcpc3ds_mask(
    phases: &[impl AsRef<[f64]>],
    mags: &[impl AsRef<[f64]>],
    echoes: [usize; 2],
    grid: &Grid,
) -> Vec<u8> {
    let (nx, ny, nz) = grid.dims;
    let (_, weight) = hip_weight(phases, mags, echoes, nx * ny * nz);
    crate::utils::robust_mask(&weight, grid)
}

/// Result of [`phase_offset_removal`] (MCPC-3D-S on coil-combined echoes).
#[derive(Clone, Debug)]
pub struct PhaseOffsetRemoval {
    /// The offset-corrected phase per echo, wrapped to [-π, π]; **NaN** wherever the offset is
    /// undefined (`valid == 0`), as in MriResearchTools' `mcpc3ds`.
    pub phases: Vec<Vec<f64>>,
    /// The smoothed phase offset; NaN where it is undefined.
    pub offset: Vec<f64>,
    /// 1 where the smoothed offset is defined: MCPC-3D-S's own `robustmask` of `sqrt(|HIP|)`
    /// plus the margin the masked smoothing extrapolates into. Only these voxels carry a phase
    /// the field can be estimated from; restrict every later step to them (the pipeline returns
    /// `brain mask ∩ valid` as [`FieldMappingResult::valid_mask`](crate::pipeline::FieldMappingResult::valid_mask)).
    pub valid: Vec<u8>,
}

impl PhaseOffsetRemoval {
    /// Number of voxels of `mask` outside [`valid`](Self::valid).
    pub fn excluded_from(&self, mask: &[u8]) -> usize {
        mask.iter().zip(&self.valid).filter(|(&m, &v)| m != 0 && v == 0).count()
    }
}

/// Remove phase offset from multi-echo phase data using HIP (Hermitian Inner Product):
/// MCPC-3D-S, as MriResearchTools.jl's `mcpc3ds` does it for one channel (`src/mcpc3ds.jl:38-57`,
/// 771eadf; v3.8.0).
///
/// 1. `hip = conj(echo₁)·echo₂` over the whole volume, `weight = sqrt(|hip|)`.
/// 2. `mask = robustmask(weight)` ([`robust_mask`](crate::utils::robust_mask)); `mcpc3ds` makes
///    its own mask and takes none from the caller.
/// 3. The HIP phase unwrapped inside that mask (ROMEO with the default weights and `weight` as the
///    magnitude, `romeo(angle.(hip); mag=weight, mask)`), scaled by `TE₁/ΔTE` to the phase that
///    evolved by `TE₁`; the offset is `φ₁` minus that, at every voxel.
/// 4. The offset smoothed inside the same mask with MriResearchTools' `gaussiansmooth3d_phase`
///    ([`nan_box_smooth_3d_phase`]), and removed from every echo at every voxel
///    (`combinewithPO`).
///
/// # Where the offset is undefined
///
/// The masked smoothing leaves the offset NaN outside its mask, beyond the margin it
/// extrapolates into, and so the reference's corrected phase is NaN there too. ROMEO.jl then
/// never grows through those voxels: every edge that touches a NaN phase has a NaN weight, which
/// `rescale` makes invalid (ROMEO.jl `src/weights.jl`), so they stay NaN and so does their B0
/// (`calculateB0_unwrapped`). This function returns exactly that: NaN phase and offset there, and
/// [`PhaseOffsetRemoval::valid`] marking the voxels that are defined.
///
/// Until 2026-11 QSM.rs set the offset to 0 there instead and kept the raw phase. That was QSM.rs's
/// own deviation and it was wrong: a brain mask is not inside MCPC-3D-S's mask (scalp, the
/// periphery and, on Philips, the scanner-masked background lie outside it), and the raw phase
/// there carries the full coil-combination offset. On GE (real/imaginary, 7 echoes) and Philips
/// (8 echoes) 3 T data those few voxels (0.6 % and 1.7 % of the brain mask) bridged the ROMEO
/// growth, gave each echo a path-dependent number of turns and left ring artefacts in the field
/// and in χ; given the same NaN→raw semantics, ROMEO.jl reproduces those rings almost voxel for
/// voxel, and with its own NaN semantics it does not (χ correlation with Laplacian-unwrapped χ
/// 0.21 → 0.78 on the GE scan; Q0748 audit, workstream C, ROMEO.jl 1.6.0 / MriResearchTools 3.8.0,
/// 2026-11-04). On Siemens adaptive-combine data, with small offsets, those voxels were harmless.
/// No option keeps the old behaviour.
///
/// # Arguments
/// * `phases` - Wrapped phase per echo (n_echoes arrays of nx*ny*nz)
/// * `mags` - Magnitude per echo
/// * `tes` - Echo times (any consistent unit)
/// * `sigma` - Gaussian smoothing sigma in voxels [x, y, z]
/// * `echoes` - Which two echoes to use for HIP [e1, e2]
/// * `unwrap_method` - Method to unwrap the HIP phase (`mcpc3ds` uses ROMEO; the others are
///   QSM.rs options)
/// * `grid` - Volume grid (dimensions and voxel sizes)
pub fn phase_offset_removal(
    phases: &[impl AsRef<[f64]>],
    mags: &[impl AsRef<[f64]>],
    tes: &[f64],
    sigma: [f64; 3],
    echoes: [usize; 2],
    unwrap_method: UnwrapMethod,
    grid: &Grid,
) -> PhaseOffsetRemoval {
    let (nx, ny, nz) = grid.dims;
    let n_echoes = phases.len();
    let n_total = nx * ny * nz;

    let e1 = echoes[0];
    let e2 = echoes[1];

    // ΔTE = TEs[echo2] - TEs[echo1]
    let delta_te = tes[e2] - tes[e1];

    let (hip_phase, weight) = hip_weight(phases, mags, echoes, n_total);
    // mcpc3ds: mask = robustmask(weight)
    let mask = crate::utils::robust_mask(&weight, grid);

    // Unwrap HIP phase
    let unwrapped_hip = match unwrap_method {
        UnwrapMethod::Romeo => {
            unwrap_romeo(&hip_phase, &weight, None, 0.0, 0.0, &mask, &RomeoParams::default(), grid)
        }
        UnwrapMethod::Laplacian => {
            // The HIP is a phase *difference*; removing its harmonic component would
            // discard part of the offset this function exists to estimate.
            laplacian_unwrap(&hip_phase, &mask, grid, LaplacianSolver::Dct)
        }
        UnwrapMethod::BestPath => {
            unwrap_bestpath(&hip_phase, &mask, &BestPathParams::default(), grid)
        }
        UnwrapMethod::Prelude(params) => unwrap_prelude(&hip_phase, &mask, grid, &params),
        UnwrapMethod::MediRegionGrowing => crate::unwrap::unwrap_medi_region_growing(&hip_phase, &weight, grid),
    };
    drop(hip_phase);
    drop(weight);

    // po = φ₁ − (TE₁/ΔTE)·unwrapped HIP, at every voxel (mcpc3ds.jl:48-49); not wrapped here
    let scale = tes[e1] / delta_te;
    let phase_offset: Vec<f64> = (0..n_total)
        .map(|i| phases[e1].as_ref()[i] - scale * unwrapped_hip[i])
        .collect();
    drop(unwrapped_hip);

    // mcpc3ds.jl:51: po .= gaussiansmooth3d_phase(po, sigma; mask): MriResearchTools' NaN-aware
    // box filter with mask (4 passes, alternating direction), [`nan_box_smooth_3d_phase`]. NaN
    // where it cannot extrapolate, as in the reference (see *Where the offset is undefined*).
    let offset = nan_box_smooth_3d_phase(&phase_offset, sigma, &mask, grid);
    drop(phase_offset);
    let valid: Vec<u8> = offset.iter().map(|v| u8::from(v.is_finite())).collect();

    // combinewithPO for one channel: angle(|c|·c·exp(−i·po)) = wrap(φ − po), at every voxel; NaN
    // where po is NaN
    let corrected_phases = (0..n_echoes)
        .map(|e| {
            let p = phases[e].as_ref();
            (0..n_total).map(|i| wrap_to_pi(p[i] - offset[i])).collect()
        })
        .collect();

    PhaseOffsetRemoval { phases: corrected_phases, offset, valid }
}

/// Box-filter widths approximating a Gaussian of `sigma` (voxels) with `n` passes — the
/// `getboxsizes` of MriResearchTools.jl (Kovesi's "fast almost-Gaussian" construction).
/// Returns all-ones (i.e. no smoothing) when `sigma` is not positive.
pub fn gaussian_box_sizes(sigma: f64, n: usize) -> Vec<usize> {
    fn round_half_even(x: f64) -> f64 {
        let r = x.round();
        if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
    }
    // `!(sigma > 0.0)` rather than `sigma <= 0.0` so that a NaN sigma also takes the early
    // return; the two are not equivalent on NaN, which is the whole point of the spelling.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(sigma > 0.0) || n == 0 {
        return vec![1; n];
    }
    let nf = n as f64;
    let w_ideal = (12.0 * sigma * sigma / nf + 1.0).sqrt();
    let wl = round_half_even(w_ideal - (w_ideal + 1.0) % 2.0); // next lower odd integer
    let wu = wl + 2.0;
    let m_ideal = (12.0 * sigma * sigma - nf * wl * wl - 4.0 * nf * wl - 3.0 * nf) / (-4.0 * wl - 4.0);
    let m = round_half_even(m_ideal);
    (1..=n).map(|i| if (i as f64) <= m { wl as usize } else { wu as usize }).collect()
}

/// MriResearchTools' `nanboxfilterline!`; lives in [`crate::utils::bias_correction`] (which
/// `makehomogeneous` and CLEAR-SWI also use) so that module stays free of the unwrappers.
pub use crate::utils::bias_correction::nan_box_filter_line;

/// Masked 3D smoothing by repeated NaN-aware box filtering — the `mask` branch of
/// `gaussiansmooth3d!` in MriResearchTools.jl (4 passes per axis, alternating direction on
/// even passes, box widths from [`gaussian_box_sizes`]). Voxels outside `mask` become `NaN`
/// before filtering and are only given values where the filter extrapolates across the
/// boundary; the result is written in place.
pub fn nan_box_smooth_3d(image: &mut [f64], sigma: [f64; 3], mask: &[u8], grid: &Grid) {
    let (nx, ny, nz) = grid.dims;
    let dims = [nx, ny, nz];
    let n_total = nx * ny * nz;
    assert_eq!(image.len(), n_total);
    assert_eq!(mask.len(), n_total);
    const NBOX: usize = 4;
    for i in 0..n_total {
        if mask[i] == 0 {
            image[i] = f64::NAN;
        }
    }
    let mut boxsizes: Vec<Vec<usize>> = sigma.iter().map(|&s| gaussian_box_sizes(s, NBOX)).collect();
    // checkboxsizes!: odd widths, no wider than half the axis
    for d in 0..3 {
        for b in boxsizes[d].iter_mut() {
            if *b % 2 == 0 { *b += 1; }
            if *b as f64 > dims[d] as f64 / 2.0 {
                let mut v = dims[d] / 2;
                if v % 2 == 0 { v += 1; }
                *b = v;
            }
        }
    }
    let mut line: Vec<f64> = Vec::new();
    let mut scratch: Vec<f64> = Vec::new();
    for ibox in 0..NBOX {
        for d in 0..3 {
            let bsize = boxsizes[d][ibox];
            let len = dims[d];
            if len == 1 || bsize < 3 {
                continue;
            }
            let reverse = ibox % 2 == 1;
            let (stride, n_lines_a, stride_a, n_lines_b, stride_b) = match d {
                0 => (1, ny, nx, nz, nx * ny),
                1 => (nx, nx, 1, nz, nx * ny),
                _ => (nx * ny, nx, 1, ny, nx),
            };
            line.resize(len, 0.0);
            for b in 0..n_lines_b {
                for a in 0..n_lines_a {
                    let base = a * stride_a + b * stride_b;
                    for k in 0..len {
                        let kk = if reverse { len - 1 - k } else { k };
                        line[k] = image[base + kk * stride];
                    }
                    nan_box_filter_line(&mut line, bsize, &mut scratch);
                    for k in 0..len {
                        let kk = if reverse { len - 1 - k } else { k };
                        image[base + kk * stride] = line[k];
                    }
                }
            }
        }
    }
}

/// Masked phase smoothing via the complex representation, using [`nan_box_smooth_3d`] —
/// `gaussiansmooth3d_phase(phase, sigma; mask)` of MriResearchTools.jl. Returns `NaN` where
/// the smoothed complex value is undefined (far outside the mask).
pub fn nan_box_smooth_3d_phase(phase: &[f64], sigma: [f64; 3], mask: &[u8], grid: &Grid) -> Vec<f64> {
    let n = phase.len();
    let mut re: Vec<f64> = phase.iter().map(|p| p.cos()).collect();
    let mut im: Vec<f64> = phase.iter().map(|p| p.sin()).collect();
    nan_box_smooth_3d(&mut re, sigma, mask, grid);
    nan_box_smooth_3d(&mut im, sigma, mask, grid);
    (0..n).map(|i| im[i].atan2(re[i])).collect()
}

/// Result of a multi-coil combination: MCPC-3D-S ([`mcpc3ds_combine`]) or UK Biobank's
/// ([`ukb_coil_combine`](super::ukb_coil_combine)).
#[derive(Debug, Clone)]
pub struct CoilCombinationResult {
    /// Combined phase per echo, wrapped to [-π, π]
    pub phases: Vec<Vec<f64>>,
    /// Combined magnitude per echo: `sqrt(|Σ_c |S_c|² · exp(i(φ_c − po_c))|)`
    pub magnitudes: Vec<Vec<f64>>,
    /// The mask the HIP was unwrapped in: MCPC-3D-S's robust threshold on √|HIP|, or the mask
    /// given to UK Biobank's combination
    pub mask: Vec<u8>,
}

/// MCPC-3D-S multi-coil phase combination (Eckstein et al., MRM 2018), as in
/// `MriResearchTools.jl`'s `mcpc3ds` for 5D (multi-echo, uncombined) input.
///
/// Each receive coil carries its own TE-independent phase offset, so uncombined channels
/// cannot simply be summed. The algorithm estimates the offsets from the coil-summed
/// Hermitian inner product (HIP) of two echoes and combines the channels coherently:
///
/// 1. `HIP = Σ_c |S_{1,c}| |S_{2,c}| exp(i(φ_{2,c} − φ_{1,c}))` — the coil offsets cancel in
///    the inter-echo phase difference, so the HIP phase is pure field evolution over ΔTE.
/// 2. The HIP phase is unwrapped once (weighted by √|HIP|, on a robust mask of that weight).
/// 3. Per coil, `po_c = φ_{1,c} − (TE₁/ΔTE)·unwrapped_HIP`, smoothed in the complex domain
///    with the same masked box-filter Gaussian approximation as MriResearchTools
///    ([`nan_box_smooth_3d_phase`]; `sigma` in voxels, `mcpc3ds`'s default is [10, 10, 5]; QSM.rs's pipeline has no coil-combination stage, so the caller chooses it. [`crate::pipeline::FieldMappingConfig::phase_offset_sigma_mm`] is the later single-channel phase offset removal's, not this one's).
/// 4. Per echo, `S_e = Σ_c |S_{e,c}|² exp(i(φ_{e,c} − po_c))`; output phase `arg(S_e)` and
///    magnitude `sqrt(|S_e|)`.
///
/// With a single coil this reduces to [`phase_offset_removal`] (with the robust HIP mask).
///
/// # Arguments
/// * `phases` - Wrapped phase, coil-major: `phases[coil][echo]` (each `nx*ny*nz`)
/// * `mags` - Magnitude, same layout as `phases`
/// * `tes` - Echo times (any consistent unit; only the ratio `TE₁/ΔTE` is used)
/// * `sigma` - Gaussian smoothing sigma in voxels [x, y, z] for the phase offsets
/// * `echoes` - Which two echoes form the HIP, default `[0, 1]`
/// * `unwrap_method` - How to unwrap the HIP phase (ROMEO or Laplacian)
/// * `grid` - Volume grid
///
/// # Errors
/// If there are no coils, fewer than two echoes (the HIP needs two; a single-echo uncombined
/// acquisition cannot be combined this way), the coils do not all have the same number of
/// echoes, magnitude and phase layouts differ, `tes` does not have one time per echo, the two
/// `echoes` are the same or out of range, their echo times are equal, or a volume does not
/// match `grid`.
pub fn mcpc3ds_combine<P: AsRef<[f64]>, M: AsRef<[f64]>>(
    phases: &[Vec<P>],
    mags: &[Vec<M>],
    tes: &[f64],
    sigma: [f64; 3],
    echoes: [usize; 2],
    unwrap_method: UnwrapMethod,
    grid: &Grid,
) -> Result<CoilCombinationResult, InputError> {
    let (nx, ny, nz) = grid.dims;
    let n = nx * ny * nz;
    let n_coils = phases.len();
    let fail = |msg: String| Err(InputError(format!("mcpc3ds_combine: {msg}")));
    if n_coils == 0 {
        return fail("no coils".into());
    }
    if mags.len() != n_coils {
        return fail(format!("{} magnitude coils but {n_coils} phase coils", mags.len()));
    }
    let n_echoes = phases[0].len();
    if n_echoes < 2 {
        return fail(format!(
            "at least two echoes are required (the coil phase offsets come from the phase \
             difference of two echoes), got {n_echoes}"
        ));
    }
    if tes.len() != n_echoes {
        return fail(format!("{} echo times for {n_echoes} echoes", tes.len()));
    }
    let [e1, e2] = echoes;
    if !(e1 < n_echoes && e2 < n_echoes && e1 != e2) {
        return fail(format!("HIP echoes {echoes:?} must be two different echoes of {n_echoes}"));
    }
    if !(tes[e1].is_finite() && tes[e2].is_finite() && tes[e2] != tes[e1]) {
        return fail(format!("HIP echoes need different, finite echo times, got {} and {}", tes[e1], tes[e2]));
    }
    for c in 0..n_coils {
        if phases[c].len() != n_echoes || mags[c].len() != n_echoes {
            return fail(format!(
                "coil {c} has {} phase and {} magnitude echoes, coil 0 has {n_echoes}",
                phases[c].len(), mags[c].len()
            ));
        }
        for e in 0..n_echoes {
            check_len(&format!("mcpc3ds_combine: coil {c} echo {e} phase"), phases[c][e].as_ref().len(), n)?;
            check_len(&format!("mcpc3ds_combine: coil {c} echo {e} magnitude"), mags[c][e].as_ref().len(), n)?;
        }
    }

    // 1. Coil-summed Hermitian inner product between the two HIP echoes.
    let mut hip_re = vec![0.0f64; n];
    let mut hip_im = vec![0.0f64; n];
    for c in 0..n_coils {
        let (p1, p2) = (phases[c][e1].as_ref(), phases[c][e2].as_ref());
        let (m1, m2) = (mags[c][e1].as_ref(), mags[c][e2].as_ref());
        for i in 0..n {
            let a = m1[i] * m2[i];
            let d = p2[i] - p1[i];
            hip_re[i] += a * d.cos();
            hip_im[i] += a * d.sin();
        }
    }
    let hip_phase: Vec<f64> = (0..n).map(|i| hip_im[i].atan2(hip_re[i])).collect();
    // weight = sqrt(|HIP|)
    let weight: Vec<f64> = (0..n).map(|i| (hip_re[i] * hip_re[i] + hip_im[i] * hip_im[i]).sqrt().sqrt()).collect();
    drop(hip_re);
    drop(hip_im);

    // 2. Robust mask on the HIP weight, then unwrap the HIP phase once.
    let mask = crate::utils::bias_correction::robust_mask(&weight, grid);
    let unwrapped_hip = match unwrap_method {
        UnwrapMethod::Romeo => unwrap_romeo(&hip_phase, &weight, None, 0.0, 0.0, &mask, &RomeoParams::default(), grid),
        UnwrapMethod::Laplacian => laplacian_unwrap(&hip_phase, &mask, grid, LaplacianSolver::Dct),
        UnwrapMethod::BestPath => unwrap_bestpath(&hip_phase, &mask, &BestPathParams::default(), grid),
        UnwrapMethod::Prelude(params) => unwrap_prelude(&hip_phase, &mask, grid, &params),
        UnwrapMethod::MediRegionGrowing => crate::unwrap::unwrap_medi_region_growing(&hip_phase, &weight, grid),
    };
    drop(hip_phase);
    drop(weight);

    // 3./4. Per-coil offset → smooth → accumulate the magnitude²-weighted complex sum per echo.
    let scale = tes[e1] / (tes[e2] - tes[e1]);
    let mut acc_re: Vec<Vec<f64>> = (0..n_echoes).map(|_| vec![0.0f64; n]).collect();
    let mut acc_im: Vec<Vec<f64>> = (0..n_echoes).map(|_| vec![0.0f64; n]).collect();
    let mut po = vec![0.0f64; n];
    for c in 0..n_coils {
        let p1 = phases[c][e1].as_ref();
        for i in 0..n {
            po[i] = if mask[i] > 0 { p1[i] - scale * unwrapped_hip[i] } else { 0.0 };
        }
        // Smooth as MriResearchTools does (NaN-aware box passes). Where the smoothed offset is
        // undefined MriResearchTools' `combinewithPO` gives NaN; here those voxels are combined
        // with offset 0 (kept: the combination's magnitude is still wanted for masking there).
        // The field mapping that follows runs its own MCPC-3D-S on the combined echoes and marks
        // its own undefined voxels invalid ([`phase_offset_removal`]).
        let mut po_s = nan_box_smooth_3d_phase(&po, sigma, &mask, grid);
        for v in po_s.iter_mut() {
            if !v.is_finite() { *v = 0.0; }
        }
        for e in 0..n_echoes {
            let (p, m) = (phases[c][e].as_ref(), mags[c][e].as_ref());
            let (re, im) = (&mut acc_re[e], &mut acc_im[e]);
            for i in 0..n {
                let w = m[i] * m[i];
                let ang = p[i] - po_s[i];
                re[i] += w * ang.cos();
                im[i] += w * ang.sin();
            }
        }
    }
    drop(po);
    drop(unwrapped_hip);

    let mut phases_out = Vec::with_capacity(n_echoes);
    let mut mags_out = Vec::with_capacity(n_echoes);
    for e in 0..n_echoes {
        let (re, im) = (&acc_re[e], &acc_im[e]);
        phases_out.push((0..n).map(|i| im[i].atan2(re[i])).collect());
        mags_out.push((0..n).map(|i| (re[i] * re[i] + im[i] * im[i]).sqrt().sqrt()).collect());
    }

    Ok(CoilCombinationResult { phases: phases_out, magnitudes: mags_out, mask })
}

/// Calculate B0 field from unwrapped phase using weighted averaging
///
/// Implements calculateB0_unwrapped from MriResearchTools.jl
///
/// Formula: B0 = (1 / 2π) * Σ(phase / TE * weight) / Σ(weight)
///
/// # Arguments
/// * `unwrapped_phases` - Unwrapped phase for each echo [n_echoes][nx*ny*nz]
/// * `mags` - Magnitude for each echo (used for some weighting types)
/// * `tes` - Echo times in seconds
/// * `mask` - Binary mask
/// * `weight_type` - Type of weighting to use
/// * `grid` - Volume grid (dimensions and voxel sizes)
///
/// # Returns
/// B0 field in Hz
pub fn calculate_b0_weighted(
    unwrapped_phases: &[impl AsRef<[f64]>],
    mags: &[impl AsRef<[f64]>],
    tes: &[f64],
    mask: &[u8],
    weight_type: B0WeightType,
    grid: &Grid,
) -> Vec<f64> {
    let n_total = grid.n_total();
    let n_echoes = unwrapped_phases.len();
    let mut b0 = vec![0.0; n_total];

    // Compute inline to avoid allocating per-echo weight arrays

    // B0 = (1 / 2π) * Σ(phase / TE * weight) / Σ(weight)
    let scale = 1.0 / TWO_PI;

    for i in 0..n_total {
        if mask[i] == 0 {
            continue;
        }

        let mut weighted_sum = 0.0;
        let mut weight_sum = 0.0;

        for e in 0..n_echoes {
            let te = tes[e];
            let mag_val = mags[e].as_ref()[i];
            let phase_over_te = unwrapped_phases[e].as_ref()[i] / te;

            let w = weight_type.weight(te, mag_val);

            weighted_sum += phase_over_te * w;
            weight_sum += w;
        }

        if weight_sum > 1e-10 {
            b0[i] = scale * weighted_sum / weight_sum;
        }
    }

    b0
}

// =========================================================================
// Bipolar Correction
// =========================================================================

/// Bipolar gradient correction for multi-echo phase data.
///
/// Removes linear phase artefact caused by bipolar readout gradients.
/// Requires at least 3 echoes.
///
/// Reference: Eckstein PhD thesis (2021), Section 3.1.3
/// https://doi.org/10.34726/hss.2021.43447
///
/// MriResearchTools' `bipolar_correction!` (`src/mcpc3ds.jl:97-129`, 771eadf), step for step:
/// 1. `artefact`: with `k = (TE₁ + TE₃) / TE₂`, `fG = φ₁ + φ₃ − k·φ₂`, where φ₂ is first unwrapped
///    by `romeo(φ₂; mag = mag₂)` when `k` is within 0.01 of an integer. Over the whole volume: no
///    mask, and `fG` is not rewrapped.
/// 2. `gaussiansmooth3d_phase(fG, sigma; mask)`: MriResearchTools' masked box-filter smoothing of
///    `exp(i·fG)` ([`nan_box_smooth_3d_phase`]), NaN where it cannot extrapolate.
/// 3. `romeo!(fG; mag = mag₁, correctglobal = true)`: ROMEO on the whole volume, again with no mask
///    (edges touching a NaN are invalid there and here), then the global `n·2π` correction over
///    every finite voxel.
/// 4. `remove_artefact!`: echo `e` loses `t·fG` (`t = m/f` for odd, `(m + 1)/f` for even echoes;
///    `m = TE₁/(TE₂ − TE₁)`, `f = (2 − k)m − k`) and is rewrapped (`rem2pi`).
///
/// **Deviation:** MriResearchTools writes NaN wherever `fG` is NaN (far from the mask); here such
/// voxels keep their input phase. Everywhere `fG` is finite the result is the original's.
///
/// **Agreement** (astewartau/QSM.rs#319): until 2026-10-30 this smoothed `fG` with a true
/// Gaussian kernel (radius 3σ) instead of MriResearchTools' 4-pass NaN-aware box filter, unwrapped
/// φ₂ and `fG` inside the mask only, and corrected only inside the mask. On the 4-echo, 20×18×14,
/// 1×1×1.5 mm phantom of `tests/mritools_parity.rs` (verified QSM-CI `julia-qsm` image,
/// QSMxT/QSM-CI#299) the artefact estimate was up to 0.48 rad from the original's (corrected phase
/// 0.24 rad on odd, 0.48 rad on even echoes). Now it agrees to 4.4e-16 / 8.9e-16 rad (measured
/// 2026-10-30). The smoothing was the whole gap there: with the new smoothing but ROMEO still
/// masked, the phantom also agrees to 8.9e-16 rad. The unmasked ROMEO is ported because the
/// original does it; it matters only where the growth inside the mask depends on paths outside it.
///
/// # Arguments
/// * `phases` - Mutable phase data per echo (modified in-place)
/// * `mags` - Magnitude data per echo (echo 1's and echo 2's guide ROMEO; empty for none)
/// * `tes` - Echo times (any consistent unit; only ratios are used)
/// * `mask` - Binary mask: where the artefact is smoothed (MCPC-3D-S's `robustmask` of √|HIP| in
///   MriResearchTools' `mcpc3ds`)
/// * `sigma` - Smoothing sigma in voxels for the artefact estimation
/// * `grid` - Volume grid (dimensions and voxel sizes)
pub fn bipolar_correction<P: AsMut<[f64]> + AsRef<[f64]>>(
    phases: &mut [P],
    mags: &[impl AsRef<[f64]>],
    tes: &[f64],
    mask: &[u8],
    sigma: [f64; 3],
    grid: &Grid,
) {
    let n_echoes = phases.len();
    if n_echoes < 3 {
        return; // Need at least 3 echoes
    }
    let n_total = grid.n_total();
    // `romeo(...)` without a mask: ROMEO.jl's `mask = trues(size(wrapped))`
    let everywhere = vec![1u8; n_total];
    let mag = |e: usize| if mags.is_empty() { &[] as &[f64] } else { mags[e].as_ref() };

    // getm, getk
    let m = tes[0] / (tes[1] - tes[0]);
    let k = (tes[0] + tes[2]) / tes[1];

    // Step 1: artefact(I, TEs) = ϕ1 .+ ϕ3 .- k .* ϕ2, ϕ2 unwrapped when k is near an integer
    let phi2 = if (k - k.round_ties_even()).abs() < 0.01 {
        unwrap_romeo(phases[1].as_ref(), mag(1), None, 0.0, 0.0, &everywhere, &RomeoParams::default(), grid)
    } else {
        phases[1].as_ref().to_vec()
    };
    let (p1, p3) = (phases[0].as_ref(), phases[2].as_ref());
    let artefact: Vec<f64> = (0..n_total).map(|i| p1[i] + p3[i] - k * phi2[i]).collect();

    // Step 2: gaussiansmooth3d_phase(fG, sigma; mask)
    let smoothed = nan_box_smooth_3d_phase(&artefact, sigma, mask, grid);

    // Step 3: romeo!(fG; mag = mag₁, correctglobal = true), no mask
    let romeo_params = RomeoParams { correct_global: true, ..Default::default() };
    let artefact = unwrap_romeo(&smoothed, mag(0), None, 0.0, 0.0, &everywhere, &romeo_params, grid);

    // Step 4: remove_artefact!
    let f = (2.0 - k) * m - k;
    for (ieco, phase) in phases.iter_mut().enumerate() {
        // Julia's echo index is 1-based: `iseven(ieco)` there is an odd index here
        let t = if (ieco + 1) % 2 == 0 { (m + 1.0) / f } else { m / f };
        let phase = phase.as_mut();
        for i in 0..n_total {
            if artefact[i].is_finite() {
                phase[i] = wrap_to_pi(phase[i] - t * artefact[i]);
            }
        }
    }
}


// =========================================================================
// Readout polarity: the bipolar signature of the echoes
// =========================================================================

/// The odd/even pattern a bipolar readout leaves in the echoes' phase ([`bipolar_signature`]).
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BipolarSignature {
    /// Gradient of the phase difference between odd and even echoes along each voxel axis, in
    /// radians per cm: what is left of `φ₁ − 2φ₂ + φ₃`, halved, once the field cancels.
    pub gradient_rad_per_cm: [f64; 3],
    /// How consistent that gradient is over the brain along each axis (0–1: the magnitude of
    /// the mean unit phasor of neighbouring voxels' differences).
    pub coherence: [f64; 3],
    /// Voxels the estimate used.
    pub voxels: usize,
}

impl BipolarSignature {
    /// The largest odd/even gradient over the three axes, rad/cm.
    pub fn max_gradient(&self) -> f64 {
        self.gradient_rad_per_cm.iter().fold(0.0f64, |m, g| m.max(g.abs()))
    }

    /// Whether the echoes show a bipolar readout: [`Self::max_gradient`] of at least
    /// [`BIPOLAR_SIGNATURE_RAD_PER_CM`].
    pub fn looks_bipolar(&self) -> bool {
        self.max_gradient() >= BIPOLAR_SIGNATURE_RAD_PER_CM
    }
}

/// The odd/even phase gradient from which [`BipolarSignature::looks_bipolar`] holds, rad/cm.
/// Set between the monopolar and bipolar scans of a private calibration dataset (see
/// [`bipolar_signature`], *Calibration*).
pub const BIPOLAR_SIGNATURE_RAD_PER_CM: f64 = 0.06;

/// The fewest voxels [`bipolar_signature`] estimates from; with fewer it returns `None`.
pub const BIPOLAR_SIGNATURE_MIN_VOXELS: usize = 1000;

/// Measure the even/odd echo phase pattern of a bipolar (alternating-polarity) readout, for a
/// host that does not know the readout polarity from the scan's metadata.
///
/// A bipolar readout reads odd and even echoes with opposite gradient polarity, so gradient
/// delays and eddy currents give them phase errors of opposite sign: mostly a linear ramp along
/// the readout, plus a constant (Eckstein 2021, PhD thesis, Section 3.1.3; Lu et al., MRM 2008,
/// 60:198). With echoes evenly spaced, `φ₁ − 2φ₂ + φ₃` cancels the field and the
/// echo-independent phase offset exactly, so what is left is four times the alternating error
/// (and noise). This takes `u = exp(i(φ₁ − 2φ₂ + φ₃))` and, along each axis, the mean of
/// `u(x+1)·conj(u(x))` over neighbouring voxels that are both in `mask` and brighter (echo 3's
/// magnitude) than its 30th percentile in the mask; the angle of that mean, over 4 and over the
/// voxel size, is the alternating error's gradient, doubled to give the odd–even difference.
/// Nothing needs unwrapping. Its magnitude is the coherence.
///
/// Returns `None` with fewer than three echoes, echoes that are not evenly spaced
/// ([`echo_spacing_problem`]), or fewer than [`BIPOLAR_SIGNATURE_MIN_VOXELS`] voxels to estimate
/// from. Uses echoes 1–3 only.
///
/// # Calibration
/// Calibrated (QSMxT/QSMxT#564) on a multi-site, multi-vendor travelling-head dataset (private;
/// Siemens, GE and Philips 3 T scanners). The largest odd–even gradient, rad/cm: monopolar scans
/// at most 0.01; bipolar scans before correction about 0.37; the same scans after MCPC-3D-S
/// bipolar correction about 0.05, the correction's residue.
///
/// [`BIPOLAR_SIGNATURE_RAD_PER_CM`] (0.06) is six times the largest monopolar value, well below
/// the bipolar one, and above what a corrected bipolar scan keeps, so corrected data are not
/// flagged again. It is a heuristic on one dataset: hosts offer it as a suggestion
/// (`Suggested`), not a required change.
pub fn bipolar_signature(
    phases: &[&[f64]],
    mags: &[&[f64]],
    echo_times: &[f64],
    mask: &[u8],
    grid: &Grid,
) -> Option<BipolarSignature> {
    if phases.len() < 3 || mags.len() < 3 || echo_times.len() < 3 || echo_spacing_problem(&echo_times[..3]).is_some() {
        return None;
    }
    let n = grid.n_total();
    if phases[..3].iter().chain(&mags[..3]).any(|v| v.len() != n) || mask.len() != n {
        return None;
    }
    let mut bright: Vec<f64> = (0..n).filter(|&i| mask[i] != 0 && mags[2][i].is_finite()).map(|i| mags[2][i]).collect();
    if bright.len() < BIPOLAR_SIGNATURE_MIN_VOXELS {
        return None;
    }
    let cut = bright.len() * 3 / 10;
    let threshold = *bright.select_nth_unstable_by(cut, f64::total_cmp).1;
    let good: Vec<bool> = (0..n)
        .map(|i| mask[i] != 0 && mags[2][i] >= threshold && (0..3).all(|e| phases[e][i].is_finite()))
        .collect();
    let voxels = good.iter().filter(|&&g| g).count();
    if voxels < BIPOLAR_SIGNATURE_MIN_VOXELS {
        return None;
    }
    let u: Vec<num_complex::Complex64> = (0..n)
        .map(|i| num_complex::Complex64::from_polar(1.0, phases[0][i] - 2.0 * phases[1][i] + phases[2][i]))
        .collect();
    let (nx, ny, nz) = grid.dims;
    let vs = [grid.voxel_size.0, grid.voxel_size.1, grid.voxel_size.2];
    let strides = [1, nx, nx * ny];
    let mut gradient_rad_per_cm = [0.0; 3];
    let mut coherence = [0.0; 3];
    for ax in 0..3 {
        let (mut sum, mut count) = (num_complex::Complex64::new(0.0, 0.0), 0usize);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let at = [i, j, k];
                    if at[ax] + 1 >= [nx, ny, nz][ax] {
                        continue;
                    }
                    let a = i + j * nx + k * nx * ny;
                    let b = a + strides[ax];
                    if good[a] && good[b] {
                        sum += u[b] * u[a].conj();
                        count += 1;
                    }
                }
            }
        }
        if count == 0 {
            continue;
        }
        let mean = sum / count as f64;
        // angle per voxel of 4ψ; the odd–even difference is 2ψ; per cm
        gradient_rad_per_cm[ax] = mean.arg() / 2.0 / (vs[ax] / 10.0);
        coherence[ax] = mean.norm();
    }
    Some(BipolarSignature { gradient_rad_per_cm, coherence, voxels })
}

//=============================================================================
// Multi-Echo Linear Fit
//=============================================================================

/// Result of multi-echo linear fit
#[derive(Clone, Debug)]
pub struct LinearFitResult {
    /// Field map (slope) in rad/s (divide by 2π for Hz)
    pub field: Vec<f64>,
    /// Phase offset (intercept) in radians
    pub phase_offset: Vec<f64>,
    /// Fit residual (normalized by magnitude sum)
    pub fit_residual: Vec<f64>,
}

/// Multi-echo linear fit with magnitude weighting
///
/// Fits a linear model: phase = slope * TE + intercept
/// using weighted least squares with magnitude as weights.
///
/// Based on QSM.jl multi_echo_linear_fit and QSMART echofit.m
///
/// # Arguments
/// * `unwrapped_phases` - Unwrapped phase for each echo [n_echoes][nx*ny*nz]
/// * `mags` - Magnitude for each echo [n_echoes][nx*ny*nz]
/// * `tes` - Echo times in seconds
/// * `mask` - Binary mask
/// * `estimate_offset` - If true, estimate phase offset (intercept)
///
/// # Returns
/// LinearFitResult containing field, phase_offset, fit_residual
pub fn multi_echo_linear_fit(
    unwrapped_phases: &[impl AsRef<[f64]>],
    mags: &[impl AsRef<[f64]>],
    tes: &[f64],
    mask: &[u8],
    estimate_offset: bool,
) -> LinearFitResult {
    let n_echoes = unwrapped_phases.len();
    let n_total = unwrapped_phases[0].as_ref().len();

    let mut field = vec![0.0; n_total];
    let mut phase_offset = vec![0.0; n_total];
    let mut fit_residual = vec![0.0; n_total];

    if estimate_offset {
        // Weighted linear fit with intercept: phase = α + β * TE
        // Using centered data approach for numerical stability
        //
        // β = Σ w*(TE - TE_mean)*(phase - phase_mean) / Σ w*(TE - TE_mean)²
        // α = phase_mean - β * TE_mean (weighted means)

        // Precompute weighted TE mean and sum of squared deviations
        // (These are per-voxel because weights vary)
        for v in 0..n_total {
            if mask[v] == 0 {
                continue;
            }

            // Compute weighted means
            let mut sum_w = 0.0;
            let mut sum_w_te = 0.0;
            let mut sum_w_phase = 0.0;

            for e in 0..n_echoes {
                let w = mags[e].as_ref()[v];
                sum_w += w;
                sum_w_te += w * tes[e];
                sum_w_phase += w * unwrapped_phases[e].as_ref()[v];
            }

            if sum_w < 1e-10 {
                continue;
            }

            let te_mean = sum_w_te / sum_w;
            let phase_mean = sum_w_phase / sum_w;

            // Compute slope using centered data
            let mut sum_w_te_centered_sq = 0.0;
            let mut sum_w_te_centered_phase_centered = 0.0;

            for e in 0..n_echoes {
                let w = mags[e].as_ref()[v];
                let te_centered = tes[e] - te_mean;
                let phase_centered = unwrapped_phases[e].as_ref()[v] - phase_mean;
                sum_w_te_centered_sq += w * te_centered * te_centered;
                sum_w_te_centered_phase_centered += w * te_centered * phase_centered;
            }

            if sum_w_te_centered_sq > 1e-10 {
                let slope = sum_w_te_centered_phase_centered / sum_w_te_centered_sq;
                let intercept = phase_mean - slope * te_mean;
                field[v] = slope;
                phase_offset[v] = intercept;

                // Compute weighted residual
                let mut sum_w_resid_sq = 0.0;
                for e in 0..n_echoes {
                    let w = mags[e].as_ref()[v];
                    let predicted = intercept + slope * tes[e];
                    let diff = unwrapped_phases[e].as_ref()[v] - predicted;
                    sum_w_resid_sq += w * diff * diff;
                }
                // Normalize by sum of weights and number of echoes (matching echofit.m)
                fit_residual[v] = sum_w_resid_sq / sum_w * n_echoes as f64;
            }
        }
    } else {
        // Weighted linear fit through origin: phase = β * TE
        // β = Σ w*TE*phase / Σ w*TE²
        // (matching echofit.m line 40)

        for v in 0..n_total {
            if mask[v] == 0 {
                continue;
            }

            let mut sum_w_te_phase = 0.0;
            let mut sum_w_te_sq = 0.0;
            let mut sum_w = 0.0;

            for e in 0..n_echoes {
                let w = mags[e].as_ref()[v];
                let te = tes[e];
                let phase = unwrapped_phases[e].as_ref()[v];
                sum_w_te_phase += w * te * phase;
                sum_w_te_sq += w * te * te;
                sum_w += w;
            }

            if sum_w_te_sq > 1e-10 {
                let slope = sum_w_te_phase / sum_w_te_sq;
                field[v] = slope;

                // Compute weighted residual
                let mut sum_w_resid_sq = 0.0;
                for e in 0..n_echoes {
                    let w = mags[e].as_ref()[v];
                    let predicted = slope * tes[e];
                    let diff = unwrapped_phases[e].as_ref()[v] - predicted;
                    sum_w_resid_sq += w * diff * diff;
                }
                // Normalize by sum of weights and number of echoes
                if sum_w > 1e-10 {
                    fit_residual[v] = sum_w_resid_sq / sum_w * n_echoes as f64;
                }
            }
        }
    }

    LinearFitResult {
        field,
        phase_offset,
        fit_residual,
    }
}

// =========================================================================
// Motion-robust echo combination
// =========================================================================

/// How a standardised residual becomes a weight.
///
/// Measured on the four-echo 7 T phantom, one echo given a slab dropout plus a phase scramble.
/// "Clean-series cost" is how far the robust fit moves the field map when there is *nothing*
/// wrong — the price of insurance; "corrupted-series error" is how far the field map sits from
/// the clean answer when there is. Both are relative errors against the plain magnitude-weighted
/// fit of the clean data.
///
/// | | clean-series cost | corrupted-series error | flagged the right echo |
/// |---|---|---|---|
/// | no robust fit at all | 0 by definition | 0.0424 | — |
/// | [`Huber`](Self::Huber) at `c = 1.345` | 0.0142 | 0.0304 | yes |
/// | [`Tukey`](Self::Tukey) at `c = 4.685` | **0.0059** | **0.0268** | yes |
/// | Tukey with the degeneracy guard removed | — | 0.320 | yes |
///
/// The last row is why [`multi_echo_robust_fit`] has that guard, and the reason the obvious
/// a-priori argument — that a rejecting loss must be wrong for a four-echo train, because
/// throwing an echo away leaves three points to fit two parameters — is only half right. It is
/// exactly right about the danger and wrong about the remedy: the fix is to stop the fit
/// becoming under-determined, not to stop rejecting.
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RobustLoss {
    /// `w = (1 - u²)²` inside the tuning radius and **zero** outside: an outlier past the radius
    /// is discarded entirely. Conventional tuning constant `4.685`.
    ///
    /// The default, on the evidence above — it both protects a corrupted series better *and*
    /// disturbs a clean one less, because it leaves everything inside the radius at full weight
    /// instead of shading the whole distribution the way Huber's tail does.
    #[default]
    Tukey,
    /// `w = 1` inside the tuning radius, `w = c/|u|` outside: an outlier's influence is capped
    /// but never removed. Conventional tuning constant `1.345`.
    ///
    /// Never rejects, so [`EchoQuality::rejected_fraction`] is always zero and the fit can never
    /// become under-determined no matter how the data behaves. Worth choosing when that
    /// guarantee is worth more than the accuracy, or on a series short enough that the guard
    /// would be firing constantly.
    Huber,
}

impl RobustLoss {
    /// The conventional tuning constant for this loss — Tukey `4.685`, Huber `1.345`, both the
    /// values that give 95% efficiency against purely Gaussian noise.
    ///
    /// Used when [`RobustFitParams::tuning`] is `None`. On the phantom above these are also
    /// where the corrupted-series error bottoms out, so there is no tension between the textbook
    /// choice and the measured one: for Tukey the sweep gave 0.0397 / 0.0341 / **0.0268** /
    /// 0.0289 / 0.0361 at `c =` 2.5 / 3.5 / 4.685 / 6 / 8.
    pub fn conventional_tuning(self) -> f64 {
        match self {
            RobustLoss::Tukey => 4.685,
            RobustLoss::Huber => 1.345,
        }
    }

    /// Weight for a residual already divided by `tuning × scale`.
    #[inline]
    fn weight(self, u: f64) -> f64 {
        let a = u.abs();
        match self {
            RobustLoss::Huber => {
                if a <= 1.0 {
                    1.0
                } else {
                    1.0 / a
                }
            }
            RobustLoss::Tukey => {
                if a <= 1.0 {
                    let t = 1.0 - a * a;
                    t * t
                } else {
                    0.0
                }
            }
        }
    }
}

/// Parameters for [`multi_echo_robust_fit`].
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct RobustFitParams {
    /// Which robust loss turns a residual into a weight.
    pub loss: RobustLoss,
    /// Tuning constant, in units of the robust scale; smaller is more aggressive.
    ///
    /// `None` uses [`RobustLoss::conventional_tuning`] for whichever loss is selected, which is
    /// what you want unless you have measured otherwise. It is `Option` rather than a number
    /// because the two losses' natural constants differ by about 3.5x: a fixed default would
    /// silently mean something quite different after changing [`Self::loss`].
    pub tuning: Option<f64>,
    /// IRLS reweighting passes. Three is plenty: the weights are a bounded function of a
    /// residual that is already close after the first pass, and more iterations mostly
    /// re-confirm the same decision.
    ///
    /// `0` is allowed and means *report only*: every robust weight stays at 1, so the field map
    /// is exactly [`multi_echo_linear_fit`]'s, and [`EchoQuality`] (including
    /// [`EchoQuality::flagged`], which reads the final fit's residuals) is still computed.
    pub iterations: usize,
    /// Robust weight below which an echo counts as *downweighted* at a voxel, for
    /// [`EchoQuality::downweighted_fraction`]. Purely a reporting threshold — it changes no
    /// weight and no fit.
    pub downweight_level: f64,
    /// How far the worst [`EchoQuality::outlier_score`] in the series has to sit above the best
    /// before [`EchoQuality::flagged`] names anything. Reporting only; nothing is dropped.
    ///
    /// Relative, not absolute, because an absolute residual has no fixed meaning across field
    /// strengths, echo trains and SNR. Measured on the four-echo 7 T phantom, where the ratio is
    /// `max(outlier_score) / min(outlier_score)`:
    ///
    /// | series | ratio | flagged at `3.0` |
    /// |---|---|---|
    /// | clean | 2.5 | no |
    /// | one echo, 35% slab dropout + phase scramble | 40.1 | yes |
    /// | one echo, +1 rad everywhere | 28.2 | yes |
    /// | one echo, +2.5 rad everywhere | 35.6 | yes |
    /// | one echo, 12% slab dropout | 9.8 | yes |
    ///
    /// `3.0` sits in the gap between the clean series and the smallest true positive.
    pub flag_ratio: f64,

    /// Estimate and remove a constant phase offset, as in [`multi_echo_linear_fit`]. Costs one
    /// degree of freedom, which matters here — see [`multi_echo_robust_fit`].
    pub estimate_offset: bool,
}

impl RobustFitParams {
    /// Fewest echoes [`multi_echo_robust_fit`] can act on: the model's parameter count plus two,
    /// so 4 with [`Self::estimate_offset`] and 3 without. Below this it has no residual degrees
    /// of freedom to judge an echo with and returns the plain fit.
    pub fn min_echoes(&self) -> usize {
        if self.estimate_offset { 4 } else { 3 }
    }

    /// Check every field is in range, naming the first one that is not.
    ///
    /// | field | valid |
    /// |---|---|
    /// | `tuning` | `None`, or finite and `> 0` |
    /// | `iterations` | any (`0` = report only) |
    /// | `downweight_level` | `0 < level ≤ 1` |
    /// | `flag_ratio` | `≥ 1` (`+∞` never flags) |
    pub fn validate(&self) -> Result<(), String> {
        if let Some(t) = self.tuning {
            if !(t.is_finite() && t > 0.0) {
                return Err(format!("robust fit tuning must be finite and positive, got {t}"));
            }
        }
        if self.downweight_level.is_nan() || self.downweight_level <= 0.0 || self.downweight_level > 1.0 {
            return Err(format!(
                "robust fit downweight level must be in (0, 1], got {}", self.downweight_level
            ));
        }
        if self.flag_ratio.is_nan() || self.flag_ratio < 1.0 {
            return Err(format!("robust fit flag ratio must be at least 1, got {}", self.flag_ratio));
        }
        Ok(())
    }
}

impl Default for RobustFitParams {
    fn default() -> Self {
        Self {
            loss: RobustLoss::default(),
            tuning: None,
            iterations: 3,
            downweight_level: 0.75,
            flag_ratio: 3.0,
            estimate_offset: true,
        }
    }
}

/// Per-echo evidence that an echo did not fit the model the others agree on.
///
/// Read [`Self::voxels_examined`] before trusting a clean report: every statistic here is taken
/// over the mask, so a mask that selects nothing yields a perfect bill of health.
///
/// The per-echo fields are one value per echo, in input order. These are **diagnostics**: the robust
/// fit has already acted on the per-voxel weights these summarise, and nothing here drops an
/// echo or changes a field map. Deciding to re-acquire, exclude an echo and refit, or accept
/// the map is the caller's.
#[derive(Clone, Debug)]
pub struct EchoQuality {
    /// Fraction of in-mask voxels where this echo's robust weight fell below
    /// [`RobustFitParams::downweight_level`].
    ///
    /// The headline number. A clean echo sits near the rate the loss produces on pure noise
    /// (a few per cent for Huber at the default tuning); a corrupted one is far above it.
    /// Read it *relative to the other echoes in the same series*, not against an absolute
    /// threshold — the baseline moves with SNR, echo count and how much real signal departs
    /// from a straight line.
    pub downweighted_fraction: Vec<f64>,
    /// Fraction of in-mask voxels where the weight reached exactly zero. Always `0` for
    /// [`RobustLoss::Huber`], which never rejects; the number that matters for
    /// [`RobustLoss::Tukey`], where it is the fraction of the volume that echo contributed
    /// nothing to.
    pub rejected_fraction: Vec<f64>,
    /// Median robust weight over the mask. `1.0` means untouched.
    pub median_weight: Vec<f64>,
    /// Median absolute residual over the mask, in radians, at the final fit. Unlike the
    /// fractions above this is a physical quantity, so it is comparable between runs.
    pub median_abs_residual_rad: Vec<f64>,
    /// The quantity flagging is decided on: this echo's **90th-percentile** magnitude-weighted
    /// absolute residual at the final fit.
    ///
    /// Two choices in that sentence, both of which were measured rather than assumed.
    ///
    /// *At the final fit*, because by then a rejected echo carries almost no weight, so its
    /// residual is close to what it would be had the model been fitted without it. An in-fit
    /// residual shrinks toward zero for whichever echo is pulling the fit hardest, which is
    /// precisely the echo you are trying to catch.
    ///
    /// *90th percentile* rather than the median, because corruption need not cover the volume.
    /// An echo wrong over a third of the brain still has a perfectly ordinary median, since its
    /// median sits in the two thirds that are fine, and the corrupted echo then scores barely
    /// more than its neighbours. A high quantile reaches into the affected part while still
    /// ignoring the handful of voxels any echo has trouble with. Swapping this back to a median
    /// is caught by the tests, which is the cheapest way to see what it is buying.
    pub outlier_score: Vec<f64>,
    /// How many voxels were actually examined — the size of the mask this was run over.
    ///
    /// Present so that "nothing was flagged" can be told apart from "nothing was looked at".
    /// Every other field here is a statistic over the mask, so an empty mask produces a
    /// flawless report: no echo flagged, no voxel downweighted, every score zero. That is the
    /// shape of result a failed brain extraction upstream produces, and it is indistinguishable
    /// from a clean series unless something says how much was weighed. Check this before
    /// believing a clean report; `0` means the report is vacuous, not good.
    pub voxels_examined: usize,
    /// Echoes the series' own spread of [`Self::outlier_score`] says are out of line.
    ///
    /// Empty unless the worst score exceeds the best by [`RobustFitParams::flag_ratio`]; when it
    /// does, this names the worst echo and any other scoring within 80% of it, so a series with
    /// two genuinely bad echoes reports both. Nothing is dropped and no field map changes as a
    /// result — see the type-level note on these being diagnostics.
    pub flagged: Vec<usize>,
}

impl EchoQuality {
    /// Number of echoes described.
    pub fn len(&self) -> usize {
        self.downweighted_fraction.len()
    }

    /// Whether no echoes are described.
    pub fn is_empty(&self) -> bool {
        self.downweighted_fraction.is_empty()
    }

    /// The echo with the largest [`Self::downweighted_fraction`], and that fraction.
    ///
    /// On a clean series this still names an echo — one of them has to be the worst. Compare
    /// it against the rest before reading anything into it.
    pub fn worst(&self) -> Option<(usize, f64)> {
        self.downweighted_fraction
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(e, &f)| (e, f))
    }
}

/// A robust multi-echo fit: the field map, and the evidence about each echo that produced it.
#[derive(Clone, Debug)]
pub struct RobustFitResult {
    /// Same shape as [`multi_echo_linear_fit`]'s output, so this is a drop-in replacement:
    /// `field` is the slope in rad/s ([`field_to_hz`] converts it).
    pub fit: LinearFitResult,
    /// Per-echo diagnostics.
    pub quality: EchoQuality,
    /// Final robust weight per echo per voxel, on `[0, 1]`, **before** magnitude weighting is
    /// multiplied in. `1.0` everywhere means the loss never fired.
    pub robust_weights: Vec<Vec<f64>>,
}

/// Value at `q` (0..1) of `v`, which is reordered. `None` if empty.
fn quantile_in_place(v: &mut [f64], q: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let k = (((v.len() - 1) as f64) * q).round() as usize;
    let (_, m, _) = v.select_nth_unstable_by(k.min(v.len() - 1), f64::total_cmp);
    Some(*m)
}

/// Median of `v`, which is reordered. `None` if empty.
///
/// The true median, averaging the two central values at even length rather than taking the
/// upper one. That matters where this is applied to a handful of per-echo numbers: with four
/// echoes and one of them corrupted, the upper-median is the *largest clean* value, which is
/// the most forgiving possible reference to compare the corrupted one against.
fn median_in_place(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let n = v.len();
    // Linear-time selection, so the per-iteration global scale does not cost a full sort of
    // every echo at every voxel.
    let (lower, m, _) = v.select_nth_unstable_by(n / 2, f64::total_cmp);
    let upper = *m;
    if n % 2 == 1 {
        return Some(upper);
    }
    let lo = lower.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some(0.5 * (lo + upper))
}

/// Multi-echo fit that downweights echoes which disagree with the rest, and reports which.
///
/// Iteratively reweighted least squares around [`multi_echo_linear_fit`]'s model
/// (`phase = intercept + slope·TE`, magnitude-weighted), with a robust loss applied to each
/// echo's residual. An echo that is corrupted — through-plane motion, a spin-history dropout,
/// a shot artefact, anything that is not a straight line in TE — is pulled out of the fit at
/// the voxels where it misbehaves, instead of dragging the slope at every voxel it touches.
///
/// Supported by Biondetti et al., *MRM* 2022, which found weighted and nonlinear-fit echo
/// combination clearly outperforms unweighted averaging or plain linear fitting.
///
/// # The scale is global, and it has to be
///
/// IRLS needs a scale to measure "large" against. The textbook choice is a per-observation-set
/// MAD, which here means the MAD of one voxel's `n_echoes` residuals — and that is unusable on
/// this data. A four-echo fit with an intercept has **two** degrees of freedom, so a per-voxel
/// MAD is the MAD of four numbers of which two are structurally near zero; it collapses toward
/// zero at a large fraction of voxels, and dividing by it rejects healthy echoes essentially at
/// random.
///
/// So the scale is estimated **once per iteration over the whole mask**, from residuals
/// standardised by magnitude. Phase noise goes as `1/SNR`, so `residual × magnitude` is roughly
/// homoscedastic across the volume and a single scale is meaningful for all of it. That is also
/// what makes the per-echo fractions in [`EchoQuality`] comparable between echoes: every echo is
/// being measured against the same ruler.
///
/// # What it does not detect
///
/// **Most of what follows is measured at four echoes, which is this function's own minimum.**
/// With an intercept the model has two parameters, so four is the fewest that leaves anything to
/// detect with, and the tests sit exactly on that boundary. More echoes improve both halves
/// markedly — on the same corruption, going from four to six tightens the clean-series score
/// spread from 1.88 to 1.34 (more headroom under the flagging threshold) and takes the slope
/// correction from 9% to 28% of the plain fit's error. Read the limitations below as the
/// four-echo case, not as the method.
///
/// **It reports more reliably than it repairs.** Detection and correction are separate
/// capabilities with different sensitivities, and the gap is worth knowing about. On the phantom,
/// a dropout over 12% of the volume is flagged (score ratio 9.8) while the field map it produces
/// is neither better nor worse than the plain fit (0.0259 against 0.0246). The same is true of
/// corruption severe enough to pull the per-voxel fit at the voxels it affects: the echo is
/// named every time, but the weighting recovers progressively less of the field as the
/// corruption grows. Treat a flag as "look at this echo", not as "this has been handled".
///
/// **Corruption of the first or last echo, as readily as a middle one.** The endpoints of a
/// linear fit carry the most leverage, so the fit follows them and their residuals shrink. An
/// echo in the middle of the train is the easiest to catch and the first and last the hardest.
///
/// **A series in which an echo carries no signal.** This wants `n_params + 2` echoes *carrying
/// signal*, not merely present, and it cannot tell the difference: a near-dead echo scores ~0
/// because the score is magnitude-weighted, and the remaining three points then put all their
/// leverage on the middle echo, which gets flagged with nothing wrong with it. Drop a dead echo
/// before believing this. `a_dead_echo_causes_a_known_false_positive` pins the behaviour and
/// records the two fixes that do not work.
///
/// **Anything that is still linear in TE.** A per-echo scaling of the whole field, or a
/// corruption that happens to look like a different slope, fits the model perfectly well and
/// leaves no residual to find. What this detects is departure from a straight line, which is
/// what motion, dropout and shot artefacts produce — not every way an echo can be wrong.
///
/// # How many echoes this needs
///
/// Robustness costs degrees of freedom that a short echo train does not have. With
/// `estimate_offset` the model has two parameters, so `n_echoes` must be at least 4 for a
/// corrupted echo to be distinguishable from the fit; without it, at least 3. Below that there
/// is nothing to detect with and this returns the ordinary magnitude-weighted fit unchanged,
/// with every quality figure zeroed and nothing flagged — not an error, because a short series
/// is not a mistake, but the caller should not read a clean report as evidence of a clean series.
/// Check [`EchoQuality::len`] against the echo count if that distinction matters.
///
/// Even at 4 echoes this is working near its limit: one corrupted echo is 25% of the data, and
/// the fit it is being measured against is itself pulled by that echo. Expect it to catch an
/// echo that is badly wrong and to be unreliable about one that is marginally wrong.
///
/// # Arguments
///
/// Identical to [`multi_echo_linear_fit`] except that the two fit options are carried in
/// `params`: unwrapped phase and magnitude per echo, echo times in **seconds**, a mask, and
/// [`RobustFitParams`].
pub fn multi_echo_robust_fit(
    unwrapped_phases: &[impl AsRef<[f64]>],
    mags: &[impl AsRef<[f64]>],
    tes: &[f64],
    mask: &[u8],
    params: &RobustFitParams,
) -> RobustFitResult {
    let n_echoes = unwrapped_phases.len();
    let n_total = if n_echoes > 0 {
        unwrapped_phases[0].as_ref().len()
    } else {
        0
    };
    let n_params = if params.estimate_offset { 2 } else { 1 };

    // Not enough echoes to have an opinion: fall back to the ordinary fit rather than
    // manufacturing weights out of a fit with no residual degrees of freedom to spare.
    if n_echoes < params.min_echoes() {
        let fit = multi_echo_linear_fit(
            unwrapped_phases,
            mags,
            tes,
            mask,
            params.estimate_offset,
        );
        return RobustFitResult {
            fit,
            quality: EchoQuality {
                downweighted_fraction: vec![0.0; n_echoes],
                rejected_fraction: vec![0.0; n_echoes],
                median_weight: vec![1.0; n_echoes],
                median_abs_residual_rad: vec![0.0; n_echoes],
                outlier_score: vec![0.0; n_echoes],
                voxels_examined: mask.iter().filter(|&&m| m != 0).count(),
                flagged: Vec::new(),
            },
            robust_weights: vec![vec![1.0; n_total]; n_echoes],
        };
    }

    // Typical size of a standardised observation, so the scale floor below can be relative.
    let signal_scale = {
        let mut v: Vec<f64> = Vec::new();
        for (i, &m) in mask.iter().enumerate().take(n_total) {
            if m != 0 {
                for e in 0..n_echoes {
                    v.push((unwrapped_phases[e].as_ref()[i] * mags[e].as_ref()[i]).abs());
                }
            }
        }
        median_in_place(&mut v).unwrap_or(1.0).max(f64::MIN_POSITIVE)
    };

    let mut robust = vec![vec![1.0f64; n_total]; n_echoes];
    let mut slope = vec![0.0f64; n_total];
    let mut intercept = vec![0.0f64; n_total];

    // Scratch for the global scale: residual × magnitude at every in-mask (echo, voxel).
    let mut scratch: Vec<f64> = Vec::new();

    for _ in 0..params.iterations {
        // --- weighted least squares with the current robust weights -----------------------
        for v in 0..n_total {
            if mask[v] == 0 {
                continue;
            }
            let w = |e: usize| mags[e].as_ref()[v] * robust[e][v];

            if params.estimate_offset {
                let (mut sw, mut swt, mut swp) = (0.0, 0.0, 0.0);
                for e in 0..n_echoes {
                    let we = w(e);
                    sw += we;
                    swt += we * tes[e];
                    swp += we * unwrapped_phases[e].as_ref()[v];
                }
                if sw < 1e-10 {
                    continue;
                }
                let (te_mean, ph_mean) = (swt / sw, swp / sw);
                let (mut sxx, mut sxy) = (0.0, 0.0);
                for e in 0..n_echoes {
                    let we = w(e);
                    let dt = tes[e] - te_mean;
                    sxx += we * dt * dt;
                    sxy += we * dt * (unwrapped_phases[e].as_ref()[v] - ph_mean);
                }
                if sxx > 1e-10 {
                    slope[v] = sxy / sxx;
                    intercept[v] = ph_mean - slope[v] * te_mean;
                }
            } else {
                let (mut swtp, mut swtt) = (0.0, 0.0);
                for e in 0..n_echoes {
                    let we = w(e);
                    swtp += we * tes[e] * unwrapped_phases[e].as_ref()[v];
                    swtt += we * tes[e] * tes[e];
                }
                if swtt > 1e-10 {
                    slope[v] = swtp / swtt;
                }
                intercept[v] = 0.0;
            }
        }

        // --- one global robust scale, over magnitude-standardised residuals ---------------
        scratch.clear();
        for v in 0..n_total {
            if mask[v] == 0 {
                continue;
            }
            for e in 0..n_echoes {
                let r = unwrapped_phases[e].as_ref()[v] - (intercept[v] + slope[v] * tes[e]);
                scratch.push((r * mags[e].as_ref()[v]).abs());
            }
        }
        // 1.4826 makes the MAD a consistent estimator of sigma for Gaussian data. The
        // residuals are already centred on zero by construction, so this is a median of
        // absolute values rather than of absolute deviations from a median.
        //
        // The floor is relative, not `> 0.0`: data that fits the model exactly leaves residuals
        // of floating-point dust, a strictly positive scale of ~1e-16, and then every genuine
        // value is thousands of "sigma" out and the loss rejects the entire series. Measuring
        // the scale against the signal it came from is what tells "no noise" apart from "very
        // little noise".
        let scale = match median_in_place(&mut scratch) {
            Some(m) if 1.4826 * m > 1e-10 * signal_scale => 1.4826 * m,
            // A perfect fit everywhere: nothing to measure, so leave every weight at 1.
            _ => break,
        };

        // --- reweight ---------------------------------------------------------------------
        let denom = params.tuning.unwrap_or_else(|| params.loss.conventional_tuning()) * scale;
        for v in 0..n_total {
            if mask[v] == 0 {
                continue;
            }
            let mut surviving = 0usize;
            for e in 0..n_echoes {
                let r = unwrapped_phases[e].as_ref()[v] - (intercept[v] + slope[v] * tes[e]);
                let w = params.loss.weight(r * mags[e].as_ref()[v] / denom);
                robust[e][v] = w;
                if w > 1e-3 {
                    surviving += 1;
                }
            }
            // Never leave a voxel worse-determined than the ordinary fit would have left it.
            // A rejecting loss can take away so many echoes that the remaining ones fit the
            // model exactly, and an exact fit through two points has an unconstrained slope —
            // which is how a robust fit produces a *wilder* field map than the one it was meant
            // to protect.
            //
            // Restore the *best-fitting* rejected echoes, in order, until enough survive —
            // rather than resetting the whole voxel to magnitude weighting. Resetting
            // everything looks simpler and quietly destroys the detection it is there to
            // protect: at a corrupted voxel the bad echo is rejected first and a second echo
            // often follows it over the line, and a blanket reset then rescues the bad one too.
            // Measured that way, a four-echo series with 35% of one echo corrupted had only
            // 3.3% of its voxels downweighted instead of 27%, and nothing was flagged at all.
            // Never leave a voxel worse-determined than the ordinary fit would have left it. A
            // rejecting loss can take away so many echoes that the remaining ones fit the model
            // exactly, and an exact fit through two points has an unconstrained slope — which is
            // how a robust fit produces a *wilder* field map than the one it was meant to
            // protect. Without this guard, Tukey on a four-echo series with one corrupted echo
            // landed 0.320 from the clean answer against Huber's 0.030; with it, 0.027.
            //
            // Restoring *every* echo here, rather than only the best-fitting `n_params + 1` of
            // them, is deliberate and was measured both ways. Keeping the worst echo rejected
            // sharpens the per-voxel weight diagnostic, but it also means that at any voxel
            // where the data is noisy enough for half the echoes to look like outliers, one of
            // them stays excluded on no real evidence — and that costs seven times more damage
            // to a *clean* series (0.040 against 0.0059) while making the corrupted case worse
            // than not doing it at all (0.067 against a plain fit's 0.042). When the robust
            // machinery cannot tell which echo is wrong, the honest answer is that it does not
            // know, and the ordinary fit is the right fallback. Detection does not need this
            // voxel anyway: it is decided on `EchoQuality::outlier_score`, which reads the final
            // fit's residuals rather than counting weights.
            if surviving < n_params + 1 {
                for w in robust.iter_mut() {
                    w[v] = 1.0;
                }
            }
        }
    }

    // --- final fit with the converged weights, reusing the ordinary estimator --------------
    // The product magnitude × robust is just another weight, so the established fit function
    // computes the field, the offset and the residual exactly as it
    // would for any other weighting. Nothing about the model changes; only the weights do.
    let weighted_mags: Vec<Vec<f64>> = (0..n_echoes)
        .map(|e| {
            let m = mags[e].as_ref();
            (0..n_total).map(|v| m[v] * robust[e][v]).collect()
        })
        .collect();
    let fit = multi_echo_linear_fit(
        unwrapped_phases,
        &weighted_mags,
        tes,
        mask,
        params.estimate_offset,
    );

    // --- per-echo diagnostics --------------------------------------------------------------
    let n_mask = mask.iter().filter(|&&m| m != 0).count().max(1) as f64;
    let mut downweighted_fraction = Vec::with_capacity(n_echoes);
    let mut rejected_fraction = Vec::with_capacity(n_echoes);
    let mut median_weight = Vec::with_capacity(n_echoes);
    let mut median_abs_residual_rad = Vec::with_capacity(n_echoes);
    let mut outlier_score = Vec::with_capacity(n_echoes);
    for e in 0..n_echoes {
        let mut weights: Vec<f64> = Vec::new();
        let mut resid: Vec<f64> = Vec::new();
        let mut zresid: Vec<f64> = Vec::new();
        let (mut low, mut zero) = (0usize, 0usize);
        for v in 0..n_total {
            if mask[v] == 0 {
                continue;
            }
            let w = robust[e][v];
            if w < params.downweight_level {
                low += 1;
            }
            if w <= 0.0 {
                zero += 1;
            }
            weights.push(w);
            let r = (unwrapped_phases[e].as_ref()[v]
                - (fit.phase_offset[v] + fit.field[v] * tes[e]))
                .abs();
            resid.push(r);
            zresid.push(r * mags[e].as_ref()[v]);
        }
        downweighted_fraction.push(low as f64 / n_mask);
        rejected_fraction.push(zero as f64 / n_mask);
        median_weight.push(median_in_place(&mut weights).unwrap_or(1.0));
        median_abs_residual_rad.push(median_in_place(&mut resid).unwrap_or(0.0));
        outlier_score.push(quantile_in_place(&mut zresid, 0.90).unwrap_or(0.0));
    }
    // Flag relative to the series' own median rather than against an absolute rate — see
    // `RobustFitParams::flag_ratio`. The median over the echoes is itself robust to the one or
    // two corrupted ones it is meant to expose.
    // Compared against the *best-fitting* echo, not the median. The median is contaminated once
    // the corruption covers a decent share of the volume: at a corrupted voxel every echo's
    // residual rises, because the fit is being pulled, so a high quantile of a clean echo reads
    // the corrupted region too. The best echo in the series is the one place that contamination
    // has not reached, which makes "how much worse is this echo than the best one" both the more
    // stable question and the more natural one.
    let reference = outlier_score
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(f64::MIN_POSITIVE);
    // Two steps, because "is anything wrong with this series" and "which echo" are different
    // questions and only the first has a clean threshold. The spread between the worst-scoring
    // echo and the best-scoring one decides the first: measured, a clean series spreads 2.5x and
    // the corrupted ones 9.8x to 40x. Attribution then names the worst echo and any other within
    // `COMPANION` of it, so a series with two genuinely bad echoes reports both.
    //
    // Flagging everything that merely clears the ratio does not work: corruption raises the
    // neighbouring echoes' scores as well, because the fit is pulled, and the same phantom then
    // reports three of four echoes bad when one is.
    const COMPANION: f64 = 0.8;
    let worst_score = outlier_score.iter().copied().fold(0.0f64, f64::max);
    let flagged: Vec<usize> = if worst_score > params.flag_ratio * reference {
        (0..n_echoes)
            .filter(|&e| outlier_score[e] >= COMPANION * worst_score)
            .collect()
    } else {
        Vec::new()
    };

    RobustFitResult {
        fit,
        quality: EchoQuality {
            downweighted_fraction,
            rejected_fraction,
            median_weight,
            median_abs_residual_rad,
            outlier_score,
            voxels_examined: mask.iter().filter(|&&m| m != 0).count(),
            flagged,
        },
        robust_weights: robust,
    }
}

/// Convert field from rad/s to Hz
#[inline]
pub fn field_to_hz(field: &[f64]) -> Vec<f64> {
    field.iter().map(|&f| f / TWO_PI).collect()
}

/// Settings of [`fit_ppm_complex`], the `opts` of `Fit_ppm_complex.m` (defaults as there).
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitPpmComplexParams {
    /// The Gauss-Newton iterations stop once `‖Δp1‖ ≤ reltol · ‖p1₀‖`, both norms taken over the
    /// whole volume (`opts.reltol`, default 1e-4).
    pub reltol: f64,
    /// Iteration cap (`opts.max_iter`, default 30).
    pub max_iter: usize,
}

impl Default for FitPpmComplexParams {
    fn default() -> Self {
        Self { reltol: 1e-4, max_iter: 30 }
    }
}

/// Output of [`fit_ppm_complex`]. Each map has one value per voxel.
#[derive(Clone, Debug)]
pub struct FitPpmComplexResult {
    /// Field as phase accrued per echo spacing (radians), **wrapped** to `[-π, π]`: it still needs
    /// spatial unwrapping. Divide by [`Self::echo_spacing`] for rad/s. Sign: that of the input
    /// phase (it increases with TE for a positive field), the convention of QSM.rs's other field
    /// maps. MATLAB's `p1` is minus this, because `Fit_ppm_complex.m` fits `conj(M)`.
    pub field: Vec<f64>,
    /// A priori standard deviation of [`Self::field`], radians per echo spacing (`dp1`, which
    /// MEDI passes on as `N_std`). Depends only on the echo magnitudes; 0 where the fit is
    /// undefined. Same as [`fit_ppm_complex_noise`].
    pub noise: Vec<f64>,
    /// Fitted phase at the first echo (radians, not wrapped). MATLAB's `p0` is minus this.
    pub phase0: Vec<f64>,
    /// Relative residual `Σₑ|Sₑ − Ŝₑ|² / Σₑ|Sₑ|²` (`relres`); 0 where undefined.
    pub relres: Vec<f64>,
    /// The echo spacing the field is per (s): `TE₂ − TE₁`, or `TE₁` for a single echo, which is
    /// how MEDI's readers set `delta_TE`.
    pub echo_spacing: f64,
    /// Gauss-Newton iterations run (the same for every voxel, as in the reference).
    pub iterations: usize,
    /// The bipolar fit's extra phase of the even echoes over the odd ones (radians;
    /// `Fit_ppm_complex_bipolar.m`'s `p0_o2e`, sign as [`Self::phase0`]); `None` from the
    /// monopolar fit ([`fit_ppm_complex`]).
    pub odd_even_offset: Option<Vec<f64>>,
}

/// The inverse of the magnitude-weighted normal matrix of the fit of phase to echo index,
/// `(ai11, ai12, ai22)`, from `|Sₑ|` for echo indices `e = 0, 1, …` (`Fit_ppm_complex.m`'s
/// `a11 … ai22`, operation for operation, so the results round as MATLAB's do).
fn fit_ppm_complex_normal_inverse(abs_m: impl Iterator<Item = f64>) -> (f64, f64, f64) {
    let (mut a11, mut a12, mut a22) = (0.0f64, 0.0f64, 0.0f64);
    for (e, s) in abs_m.enumerate() {
        let w = s * s;
        let t = e as f64;
        a11 += w;
        a12 += w * t;
        a22 += w * (t * t);
    }
    let d = a11 * a22 - a12 * a12;
    (a22 / d, -a12 / d, a11 / d)
}

/// `sqrt(ai22)` with NaN and ±Inf set to 0, as `dp1` at the end of `Fit_ppm_complex.m` (a
/// negative `ai22` gives a complex root there whose real part is kept, i.e. 0; NaN here).
pub(crate) fn fit_ppm_complex_std(ai22: f64) -> f64 {
    let v = ai22.sqrt();
    if v.is_finite() { v } else { 0.0 }
}

/// Noise standard deviation of the field fit, as `Fit_ppm_complex.m` in the MEDI toolbox returns
/// it (`dp1`, MEDI's `N_std`): the a priori error of the frequency in a magnitude-weighted linear
/// fit of phase to echo index, `sqrt(a11 / (a11·a22 − a12²))` with `a_jk = Σ_e |S_e|² e^(j+k−2)`
/// over echo indices `e = 0, 1, …`. It depends only on the echo magnitudes, so this is
/// [`fit_ppm_complex`]'s `noise` without the phase. A single echo is treated as
/// `Fit_ppm_complex.m` does, as two echoes of the same magnitude. Voxels where the fit is
/// undefined get 0, as there (MEDI's data weight then ignores them).
///
/// `magnitude` holds `n_echoes` volumes of `n` voxels each, echo slowest.
pub fn fit_ppm_complex_noise(magnitude: &[f64], n_echoes: usize) -> Vec<f64> {
    assert!(n_echoes > 0 && magnitude.len().is_multiple_of(n_echoes), "magnitude is not n_echoes volumes");
    let n = magnitude.len() / n_echoes;
    (0..n)
        .map(|i| {
            let echoes = n_echoes.max(2);
            let abs_m = (0..echoes).map(|e| magnitude[i + n * e.min(n_echoes - 1)].abs());
            fit_ppm_complex_std(fit_ppm_complex_normal_inverse(abs_m).2)
        })
        .collect()
}

/// How far, in seconds, each echo spacing may be from the first for [`fit_ppm_complex`] and
/// MEDI's noise map ([`fit_ppm_complex_noise`]) to count the echoes as evenly spaced: 0.02 ms.
/// Trains outside it get the uneven-echo fit, `Fit_ppm_complex_TE.m`
/// ([`fit_ppm_complex_any_spacing`](crate::utils::fit_ppm_complex_any_spacing)).
///
/// `Fit_ppm_complex.m` models the phase in echo index and takes no echo times, so it has no
/// tolerance of its own; the check is QSM.rs's, to refuse trains the model does not describe.
/// The tolerance is absolute and set by how echo times are stored, not by the spacing: BIDS
/// sidecars and DICOM headers round them, typically to 0.01 ms, so each spacing can be off by
/// 0.01 ms and two spacings of an evenly spaced train can differ by 0.02 ms (for example
/// `[4.92, 9.84, 14.77, 19.68]` ms, spacings `[4.92, 4.93, 4.91]` ms). A relative 1e-3 of the
/// spacing, used before, is 0.005 ms on a 5 ms train and refused such sidecars. A train that
/// really is uneven (a different first interval, a missing echo) is off by far more.
pub const FIT_PPM_COMPLEX_SPACING_TOLERANCE_S: f64 = 2e-5;

/// Why [`fit_ppm_complex`] (and [`fit_ppm_complex_bipolar`] and [`bipolar_signature`], which
/// have no uneven-echo version) cannot use these echo times, or `None` if it can: they
/// must be finite, increasing (a single echo after `TE = 0`), and evenly spaced, each spacing
/// within [`FIT_PPM_COMPLEX_SPACING_TOLERANCE_S`] of the first. A host can call this to reject a
/// run before any work starts, and so applies exactly the rule and tolerance QSM.rs does.
pub fn echo_spacing_problem(echo_times: &[f64]) -> Option<String> {
    let first = match echo_times {
        [] => return Some("needs at least one echo time".to_string()),
        [te] => *te,
        [te1, te2, ..] => te2 - te1,
    };
    if echo_times.iter().any(|t| !t.is_finite()) || first <= 0.0 {
        return Some(format!("needs finite, increasing echo times; got {echo_times:?} s"));
    }
    if echo_times.windows(2).any(|w| ((w[1] - w[0]) - first).abs() > FIT_PPM_COMPLEX_SPACING_TOLERANCE_S) {
        return Some(format!(
            "needs evenly spaced echoes (each spacing within {} ms of the first); got {echo_times:?} s",
            FIT_PPM_COMPLEX_SPACING_TOLERANCE_S * 1e3
        ));
    }
    None
}

/// Complex multi-echo field fit, a port of `Fit_ppm_complex.m` (MEDI toolbox 2024.11.26; Liu et
/// al., MRM 2013;69:467; Kressler et al., IEEE TMI 2010;29:273; de Rochefort et al., MRM
/// 2008;60:1003).
///
/// Fits `Sₑ = |Sₑ| exp(i(p0 + e·p1))` over echo indices `e = 0, 1, …` to the complex echoes by
/// magnitude-weighted Gauss-Newton, starting from a linear fit to the temporally unwrapped phase
/// of the first three echoes, and returns `p1`, the phase per echo spacing, wrapped to `[-π, π]`.
/// MEDI then unwraps it spatially (`unwrapPhase`, a region-growing unwrapper) and divides by
/// `delta_TE`; [`run_field_mapping`](crate::pipeline::run_field_mapping) does the same with
/// QSM.rs's own unwrappers when
/// [`B0EstimationMethod::ComplexFit`](crate::pipeline::B0EstimationMethod::ComplexFit) is chosen.
///
/// As in the reference:
/// - the echoes must be evenly spaced (`echo_times` is only used to check that, with
///   [`echo_spacing_problem`], and to report the spacing; the model is in echo index);
/// - the stopping test and the iteration count are global over the volume, not per voxel;
/// - a single echo is fitted as `cat(4, abs(M), M)`, i.e. with zero phase at `TE = 0`, so the
///   field is the echo's phase over `TE₁`;
/// - a zero magnitude has phase 0 (MATLAB's `angle(0)`), and NaN updates are set to 0.
///
/// Not ported, because a QSM.rs caller does not need them: the coil combination of a 5th
/// (channel) dimension (pass coil-combined echoes) and the splitting of inputs over 1e9 bytes
/// into slabs (memory only; the result is the same, apart from the global stopping test being
/// evaluated per slab there).
///
/// Sign: MATLAB fits `conj(M)`, so its `p1` and `p0` are minus [`FitPpmComplexResult::field`] and
/// [`FitPpmComplexResult::phase0`]. Here the conjugate is taken as the first step and undone as
/// the last, so every intermediate is MATLAB's and the outputs follow QSM.rs's convention (the
/// sign of the input phase, as the ROMEO and Laplacian field maps).
///
/// # Reference pipeline
/// MEDI's pipeline script (`README.m:80-103` of the 2024.11.26 release) computes
/// `iMag = sqrt(sum(abs(iField).^2,4))`, then `[iFreq_raw, N_std] = Fit_ppm_complex(iField)` on
/// the complex (coil-combined or per-channel) echoes with the default `opts`, unwraps `iFreq_raw`
/// with `unwrapPhase(iMag, iFreq_raw, matrix_size)` (region-growing), and hands the field and
/// `N_std` (both in radians per `delta_TE`) to `PDF` and `MEDI_L1`. For uneven echo spacing the
/// toolbox has `Fit_ppm_complex_TE(iField, TE)` ([`fit_ppm_complex_te`](crate::utils::fit_ppm_complex_te);
/// [`fit_ppm_complex_any_spacing`](crate::utils::fit_ppm_complex_any_spacing) picks between the
/// two) and for bipolar readouts
/// `Fit_ppm_complex_bipolar` ([`fit_ppm_complex_bipolar`]). Nothing in the fit depends on the
/// field strength.
///
/// `magnitudes[e]` and `phases[e]` are echo `e` (phase in radians, wrapped or not).
pub fn fit_ppm_complex(
    magnitudes: &[&[f64]],
    phases: &[&[f64]],
    echo_times: &[f64],
    params: &FitPpmComplexParams,
) -> Result<FitPpmComplexResult, InputError> {
    use num_complex::Complex64;
    let n_in = phases.len();
    if n_in == 0 {
        return Err(InputError::new("fit_ppm_complex: no echoes"));
    }
    if magnitudes.len() != n_in || echo_times.len() != n_in {
        return Err(InputError(format!(
            "fit_ppm_complex: {} phase echoes, {} magnitude echoes and {} echo times",
            n_in, magnitudes.len(), echo_times.len()
        )));
    }
    let n = phases[0].len();
    for e in 0..n_in {
        check_len(&format!("fit_ppm_complex: phase of echo {}", e + 1), phases[e].len(), n)?;
        check_len(&format!("fit_ppm_complex: magnitude of echo {}", e + 1), magnitudes[e].len(), n)?;
    }
    if let Some(problem) = echo_spacing_problem(echo_times) {
        return Err(InputError(format!("fit_ppm_complex {problem}")));
    }
    let echo_spacing = if n_in == 1 { echo_times[0] } else { echo_times[1] - echo_times[0] };
    if !(params.reltol.is_finite() && params.reltol >= 0.0) {
        return Err(InputError(format!("fit_ppm_complex: reltol must be >= 0, got {}", params.reltol)));
    }

    // M = mag .* exp(1i*phase); one echo: M = cat(4, abs(M), M); M = conj(M)
    let echo = |e: usize, i: usize| Complex64::from_polar(magnitudes[e][i], phases[e][i]);
    let nechos = n_in.max(2);
    let m: Vec<Vec<Complex64>> = if n_in == 1 {
        vec![
            (0..n).map(|i| Complex64::new(echo(0, i).norm(), 0.0)).collect(),
            (0..n).map(|i| echo(0, i).conj()).collect(),
        ]
    } else {
        (0..n_in).map(|e| (0..n).map(|i| echo(e, i).conj()).collect()).collect()
    };
    let abs_m: Vec<Vec<f64>> = m.iter().map(|me| me.iter().map(|z| z.norm()).collect()).collect();

    // Initial guess: temporally unwrap the phase of the first (up to) three echoes against the
    // first difference, then fit p0 + e·p1 to them by least squares.
    let k = nechos.min(3);
    let mut p0 = vec![0.0f64; n];
    let mut p1 = vec![0.0f64; n];
    for i in 0..n {
        let mut y = [0.0f64; 3];
        for (e, ye) in y.iter_mut().enumerate().take(k) {
            // MATLAB's angle of a zero is 0 whatever the signs of its zero parts; atan2 would
            // give ±π for a negative-zero real part, which mag .* exp(1i*phase) produces.
            let z = m[e][i];
            *ye = if z.re == 0.0 && z.im == 0.0 { 0.0 } else { z.arg() };
        }
        // [m ind] = min([abs(c-2*pi), abs(c), abs(c+2*pi)], [], 2): the first minimum wins
        let mut c = y[1] - y[0];
        let cands = [(c - 2.0 * PI).abs(), c.abs(), (c + 2.0 * PI).abs()];
        let mut ind = 0;
        for j in 1..3 {
            if cands[j] < cands[ind] {
                ind = j;
            }
        }
        if ind == 0 {
            c -= 2.0 * PI;
        } else if ind == 2 {
            c += 2.0 * PI;
        }
        for nn in 0..(nechos - 1).min(2) {
            let cd = (y[nn + 1] - y[nn]) - c;
            if cd < -PI {
                for ye in y.iter_mut().take(k).skip(nn + 1) {
                    *ye += 2.0 * PI;
                }
            }
            if cd > PI {
                for ye in y.iter_mut().take(k).skip(nn + 1) {
                    *ye -= 2.0 * PI;
                }
            }
        }
        // ip = A \ Y' with A = [1 0; 1 1; 1 2] (first k rows)
        if k == 2 {
            p0[i] = y[0];
            p1[i] = y[1] - y[0];
        } else {
            p0[i] = (5.0 * y[0] + 2.0 * y[1] - y[2]) / 6.0;
            p1[i] = (y[2] - y[0]) / 2.0;
        }
    }

    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let tol = norm(&p1) * params.reltol;
    let mut dp1 = p1.clone();
    let mut dp0 = vec![0.0f64; n];
    let ai: Vec<(f64, f64, f64)> = (0..n)
        .map(|i| fit_ppm_complex_normal_inverse((0..nechos).map(|e| abs_m[e][i])))
        .collect();

    // Weighted Gauss-Newton, globally stopped as in the reference.
    let mut iter = 0;
    while norm(&dp1) > tol && iter < params.max_iter {
        iter += 1;
        for i in 0..n {
            let (mut pr1, mut pr2) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
            for e in 0..nechos {
                let t = e as f64;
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

    let noise: Vec<f64> = ai.iter().map(|&(_, _, ai22)| fit_ppm_complex_std(ai22)).collect();
    let relres: Vec<f64> = (0..n)
        .map(|i| {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for e in 0..nechos {
                let fit = abs_m[e][i] * Complex64::new(0.0, p0[i] + p1[i] * e as f64).exp();
                num += (m[e][i] - fit).norm().powi(2);
                den += abs_m[e][i].powi(2);
            }
            let r = num / den;
            if r.is_nan() { 0.0 } else { r }
        })
        .collect();
    // p1(p1>pi) = mod(p1+pi, 2*pi) - pi, likewise below -pi; then undo the conjugate
    let field = p1.iter()
        .map(|&p| -(if (-PI..=PI).contains(&p) { p } else { (p + PI).rem_euclid(TWO_PI) - PI }))
        .collect();
    let phase0 = p0.iter().map(|&p| -p).collect();
    Ok(FitPpmComplexResult { field, noise, phase0, relres, echo_spacing, iterations: iter, odd_even_offset: None })
}


/// The complex fit for a **bipolar** readout, a port of `Fit_ppm_complex_bipolar.m` (MEDI toolbox
/// 2024.11.26, by Zhe Liu, 2018; identical in the release QSM-CI's MEDI reference uses): as
/// [`fit_ppm_complex`], with one more unknown per voxel, the phase the even echoes carry over the
/// odd ones (`p0_o2e`). The model is `Sₑ = |Sₑ| exp(i(p0 + [e odd]·p0_o2e + e·p1))` over echo indices
/// `e = 0, 1, …` (so the 2nd, 4th, … echoes get `p0_o2e`). A bipolar readout gives odd and even
/// echoes different phase errors (gradient delays, eddy currents); a monopolar fit then puts the
/// difference into the field. The extra term absorbs it in each voxel, whatever its spatial shape.
/// SEPIA's `Wrapper_EchoCombine_MEDInonlinearfit_bipolar.m` runs it in place of `Fit_ppm_complex`
/// and unwraps its field as the monopolar one's, which [`run_field_mapping`](crate::pipeline::run_field_mapping)
/// does when bipolar correction is on with the complex fit.
///
/// As in the reference:
/// - with fewer than three echoes it is [`fit_ppm_complex`] (`p0_o2e = 0`; the reference warns);
/// - the initial guess solves the 3×3 system exactly on the first three echoes: echoes 1 and 3
///   temporally unwrapped as [`fit_ppm_complex`] does, echo 2 as it is;
/// - **the weighted normal matrix's slope term is `a33 = Σ|Sₑ|²·e³`**, not `e²`. That is the
///   reference's code (line `a33=sum(abs(M).^2.*(ones(s(1),1)*(v3.^3)),2)`); the Gauss-Newton step
///   and the noise estimate (`dp1 = sqrt(ai33)`, MEDI's `N_std`) follow from it. It is ported as
///   written, so the field (to which the iterations converge either way) and `N_std` match MEDI's.
/// - the stopping test (`‖Δp1‖/‖p1₀‖ > reltol`, at most `max_iter` iterations) is global.
///
/// Sign as [`fit_ppm_complex`]: the conjugate is taken first and undone last.
pub fn fit_ppm_complex_bipolar(
    magnitudes: &[&[f64]],
    phases: &[&[f64]],
    echo_times: &[f64],
    params: &FitPpmComplexParams,
) -> Result<FitPpmComplexResult, InputError> {
    use num_complex::Complex64;
    let n_in = phases.len();
    if n_in < 3 {
        // `nechos < 3`: "Number of echoes too low. Running Fit_ppm_complex instead."
        let mut r = fit_ppm_complex(magnitudes, phases, echo_times, params)?;
        r.odd_even_offset = Some(vec![0.0; r.field.len()]);
        return Ok(r);
    }
    if magnitudes.len() != n_in || echo_times.len() != n_in {
        return Err(InputError(format!(
            "fit_ppm_complex_bipolar: {} phase echoes, {} magnitude echoes and {} echo times",
            n_in, magnitudes.len(), echo_times.len()
        )));
    }
    let n = phases[0].len();
    for e in 0..n_in {
        check_len(&format!("fit_ppm_complex_bipolar: phase of echo {}", e + 1), phases[e].len(), n)?;
        check_len(&format!("fit_ppm_complex_bipolar: magnitude of echo {}", e + 1), magnitudes[e].len(), n)?;
    }
    if let Some(problem) = echo_spacing_problem(echo_times) {
        return Err(InputError(format!("fit_ppm_complex_bipolar {problem}")));
    }
    let echo_spacing = echo_times[1] - echo_times[0];
    if !(params.reltol.is_finite() && params.reltol >= 0.0) {
        return Err(InputError(format!("fit_ppm_complex_bipolar: reltol must be >= 0, got {}", params.reltol)));
    }

    // M = conj(mag .* exp(1i*phase))
    let m: Vec<Vec<Complex64>> = (0..n_in)
        .map(|e| (0..n).map(|i| Complex64::from_polar(magnitudes[e][i], phases[e][i]).conj()).collect())
        .collect();
    let abs_m: Vec<Vec<f64>> = m.iter().map(|me| me.iter().map(|z| z.norm()).collect()).collect();
    let angle = |z: Complex64| if z.re == 0.0 && z.im == 0.0 { 0.0 } else { z.arg() };
    // v1 = ones, v2 = [0 1 0 1 …] (even echoes, 1-based), v3 = 0:nechos-1
    let v2 = |e: usize| if e % 2 == 1 { 1.0 } else { 0.0 };

    // Initial guess on the first three echoes: Y_odd = angle(M(:, [1 3])) unwrapped against
    // their wrapped difference, Y_even = angle(M(:, 2)); ip = A \ Y' with
    // A = [1 0 0; 1 1 1; 1 0 2], i.e. p0 = y1, p1 = (y3 − y1)/2, p0_o2e = y2 − p0 − p1.
    let mut p0 = vec![0.0f64; n];
    let mut po = vec![0.0f64; n];
    let mut p1 = vec![0.0f64; n];
    for i in 0..n {
        let (y1, y2, y3) = (angle(m[0][i]), angle(m[1][i]), angle(m[2][i]));
        let mut c = y3 - y1;
        let cands = [(c - 2.0 * PI).abs(), c.abs(), (c + 2.0 * PI).abs()];
        let mut ind = 0;
        for j in 1..3 {
            if cands[j] < cands[ind] {
                ind = j;
            }
        }
        if ind == 0 {
            c -= 2.0 * PI;
        } else if ind == 2 {
            c += 2.0 * PI;
        }
        // the loop's `cd = (Y(:,2) − Y(:,1)) − c` is then 0: Y_odd(:,2) = y1 + c
        let y3u = y1 + c;
        p0[i] = y1;
        p1[i] = (y3u - y1) / 2.0;
        po[i] = y2 - p0[i] - p1[i];
    }

    // Inverse of the weighted normal matrix, by cofactors as in the reference (a33 with e³).
    let ai: Vec<[f64; 6]> = (0..n)
        .map(|i| {
            let (mut a11, mut a12, mut a13, mut a22, mut a23, mut a33) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
            for (e, am) in abs_m.iter().enumerate() {
                let w = am[i] * am[i];
                let (t, o) = (e as f64, v2(e));
                a11 += w;
                a12 += w * o;
                a13 += w * t;
                a22 += w * (o * o);
                a23 += w * (o * t);
                a33 += w * t.powi(3);
            }
            let c11 = a22 * a33 - a23 * a23;
            let c12 = -(a12 * a33 - a23 * a13);
            let c13 = a12 * a23 - a22 * a13;
            let c22 = a11 * a33 - a13 * a13;
            let c23 = -(a11 * a23 - a12 * a13);
            let c33 = a11 * a22 - a12 * a12;
            let d = a11 * c11 + a12 * c12 + a13 * c13;
            [c11 / d, c12 / d, c13 / d, c22 / d, c23 / d, c33 / d]
        })
        .collect();

    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let tol = norm(&p1) * params.reltol;
    let mut dp1 = p1.clone();
    let mut iter = 0;
    let fit = |i: usize, e: usize, p0: f64, po: f64, p1: f64| {
        abs_m[e][i] * Complex64::new(0.0, p0 + po * v2(e) + p1 * e as f64).exp()
    };
    while norm(&dp1) > tol && iter < params.max_iter {
        iter += 1;
        for i in 0..n {
            let (mut pr1, mut pr2, mut pr3) = (0.0f64, 0.0f64, 0.0f64);
            for e in 0..n_in {
                let w = fit(i, e, p0[i], po[i], p1[i]);
                let g = (Complex64::i() * w).conj() * (m[e][i] - w);
                pr1 += g.re;
                pr2 += g.re * v2(e);
                pr3 += g.re * e as f64;
            }
            let [a11, a12, a13, a22, a23, a33] = ai[i];
            let nan0 = |x: f64| if x.is_nan() { 0.0 } else { x };
            let d0 = nan0(a11 * pr1 + a12 * pr2 + a13 * pr3);
            let d_o = nan0(a12 * pr1 + a22 * pr2 + a23 * pr3);
            let d1 = nan0(a13 * pr1 + a23 * pr2 + a33 * pr3);
            p0[i] += d0;
            po[i] += d_o;
            p1[i] += d1;
            dp1[i] = d1;
        }
    }

    let noise: Vec<f64> = ai.iter().map(|a| fit_ppm_complex_std(a[5])).collect();
    let relres: Vec<f64> = (0..n)
        .map(|i| {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for e in 0..n_in {
                num += (m[e][i] - fit(i, e, p0[i], po[i], p1[i])).norm().powi(2);
                den += abs_m[e][i].powi(2);
            }
            let r = num / den;
            if r.is_nan() { 0.0 } else { r }
        })
        .collect();
    let field = p1.iter()
        .map(|&p| -(if (-PI..=PI).contains(&p) { p } else { (p + PI).rem_euclid(TWO_PI) - PI }))
        .collect();
    let phase0 = p0.iter().map(|&p| -p).collect();
    let odd_even_offset = Some(po.iter().map(|&p| -p).collect());
    Ok(FitPpmComplexResult { field, noise, phase0, relres, echo_spacing, iterations: iter, odd_even_offset })
}

#[cfg(test)]
mod tests {
    /// A synthetic bipolar readout (odd and even echoes with opposite linear readout ramps) is
    /// found, with the right gradient, whatever the field; the same echoes without the ramp are
    /// not.
    #[test]
    fn bipolar_signature_finds_an_alternating_ramp() {
        let grid = super::Grid::new(24, 20, 16, 1.0, 1.0, 2.0);
        let n = grid.n_total();
        let tes = [0.004, 0.008, 0.012, 0.016];
        let ramp = 0.05; // odd–even phase difference per voxel along x: 0.5 rad/cm
        let make = |bipolar: bool| -> Vec<Vec<f64>> {
            tes.iter().enumerate().map(|(e, &te)| (0..n).map(|i| {
                let (x, y, z) = (i % 24, (i / 24) % 20, i / 480);
                let field = 300.0 * ((x * y) as f64).sqrt() + 50.0 * z as f64; // rad/s
                let psi = if bipolar { ramp / 2.0 * x as f64 * if e % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 };
                super::wrap_to_pi(0.7 + field * te + psi)
            }).collect()).collect()
        };
        let mag = vec![1.0; n];
        let mags: Vec<&[f64]> = vec![&mag; 4];
        let mask = vec![1u8; n];
        let b = make(true);
        let s = super::bipolar_signature(&b.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), &mags, &tes, &mask, &grid).unwrap();
        assert!((s.gradient_rad_per_cm[0].abs() - 0.5).abs() < 1e-9, "{s:?}");
        assert!(s.gradient_rad_per_cm[1].abs() < 1e-9 && s.gradient_rad_per_cm[2].abs() < 1e-9, "{s:?}");
        assert!(s.looks_bipolar());
        let m = make(false);
        let s = super::bipolar_signature(&m.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), &mags, &tes, &mask, &grid).unwrap();
        assert!(s.max_gradient() < 1e-9 && !s.looks_bipolar(), "{s:?}");
        // uneven echoes or too few: no estimate
        let refs: Vec<&[f64]> = m.iter().map(|v| v.as_slice()).collect();
        assert!(super::bipolar_signature(&refs, &mags, &[0.004, 0.008, 0.013, 0.016], &mask, &grid).is_none());
        assert!(super::bipolar_signature(&refs[..2], &mags[..2], &tes[..2], &mask, &grid).is_none());
    }

    #[test]
    fn fit_ppm_complex_noise_matches_the_closed_form() {
        // two voxels, three echoes: |S| = (2, 1, 1) and a zero voxel
        let mag = [2.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let s = super::fit_ppm_complex_noise(&mag, 3);
        // a11 = 4+1+1 = 6, a12 = 0+1+2 = 3, a22 = 0+1+4 = 5; sqrt(6 / (30 - 9))
        assert!((s[0] - (6.0f64 / 21.0).sqrt()).abs() < 1e-15);
        assert_eq!(s[1], 0.0);
        // one echo is two echoes of the same magnitude: a11 = 2|S|², a12 = a22 = |S|², so 2/|S|²
        let one = super::fit_ppm_complex_noise(&[2.0], 1);
        assert!((one[0] - (2.0f64 / 4.0).sqrt()).abs() < 1e-15);
    }

    /// Noise-free echoes `|S| exp(i(φ₀ + ω·TEₑ))`, wrapped, for a few voxels.
    fn complex_echoes(omegas: &[f64], phi0: f64, tes: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mags = tes.iter().enumerate()
            .map(|(e, _)| omegas.iter().map(|_| 2.0 - 0.2 * e as f64).collect())
            .collect();
        let phases = tes.iter()
            .map(|&te| omegas.iter().map(|&w| wrap_to_pi(phi0 + w * te)).collect())
            .collect();
        (mags, phases)
    }

    #[test]
    fn fit_ppm_complex_recovers_the_wrapped_field_with_the_input_sign() {
        let tes = [0.004, 0.009, 0.014, 0.019];
        // per echo spacing: 0.25, -1.0, 2.5 and 4.0 (which wraps to 4 - 2π) radians
        let omegas = [50.0, -200.0, 500.0, 800.0];
        let (m, p) = complex_echoes(&omegas, 0.7, &tes);
        let (mr, pr): (Vec<&[f64]>, Vec<&[f64]>) =
            (m.iter().map(|v| v.as_slice()).collect(), p.iter().map(|v| v.as_slice()).collect());
        let r = fit_ppm_complex(&mr, &pr, &tes, &FitPpmComplexParams::default()).unwrap();
        assert!((r.echo_spacing - 0.005).abs() < 1e-15);
        for (i, &w) in omegas.iter().enumerate() {
            let want = wrap_to_pi(w * 0.005);
            assert!((r.field[i] - want).abs() < 1e-9, "voxel {i}: {} vs {want}", r.field[i]);
            assert!(wrap_to_pi(r.phase0[i] - (0.7 + w * tes[0])).abs() < 1e-9);
            assert!(r.relres[i] < 1e-20);
        }
        // the same noise map as fit_ppm_complex_noise, to rounding (the two paths can differ in
        // the last bit between builds)
        for (a, b) in r.noise.iter().zip(fit_ppm_complex_noise(&m.concat(), tes.len())) {
            assert!((a - b).abs() <= 1e-14 * b.abs(), "{a} vs {b}");
        }
        // 0.25 rad per spacing over 5 ms: positive phase slope, positive field
        assert!(r.field[0] > 0.0 && r.field[1] < 0.0);
    }

    #[test]
    fn fit_ppm_complex_one_echo_is_its_phase() {
        // cat(4, abs(M), M): zero phase at TE = 0, so the field is the phase over TE₁
        let r = fit_ppm_complex(&[&[1.0, 3.0, 0.0]], &[&[0.3, -2.9, 1.0]], &[0.01], &FitPpmComplexParams::default())
            .unwrap();
        assert_eq!(r.echo_spacing, 0.01);
        assert!((r.field[0] - 0.3).abs() < 1e-12 && (r.field[1] + 2.9).abs() < 1e-12);
        // a zero magnitude has angle 0 and no noise estimate
        assert_eq!((r.field[2], r.noise[2]), (0.0, 0.0));
        // also when the zero's real part is negative (phase near ±π): angle 0, as MATLAB's
        // angle(0), not atan2's π. Echo 1 at -3 rad and two zero echoes: Y = (3, 0, 0) after the
        // conjugate, c = -3 is kept, p1 = (0 - 3) / 2, so the field is +1.5.
        let r = fit_ppm_complex(&[&[1.0], &[0.0], &[0.0]], &[&[-3.0], &[-3.0], &[-3.0]], &[0.01, 0.02, 0.03],
            &FitPpmComplexParams::default()).unwrap();
        assert!((r.field[0] - 1.5).abs() < 1e-12, "{}", r.field[0]);
    }

    #[test]
    fn fit_ppm_complex_refuses_uneven_echoes() {
        let v = [1.0];
        let e = fit_ppm_complex(&[&v, &v, &v], &[&v, &v, &v], &[0.005, 0.010, 0.020], &FitPpmComplexParams::default());
        assert!(e.unwrap_err().0.contains("evenly spaced"));
    }

    #[test]
    fn echo_spacing_accepts_sidecar_rounding() {
        // An evenly spaced train as its sidecars round it: spacings 4.92, 4.93, 4.91 ms.
        let te = [4.92e-3, 9.84e-3, 14.77e-3, 19.68e-3];
        assert_eq!(echo_spacing_problem(&te), None);
        let v = [1.0];
        let r = fit_ppm_complex(&[&v, &v, &v, &v], &[&v, &v, &v, &v], &te, &FitPpmComplexParams::default()).unwrap();
        assert_eq!(r.echo_spacing, te[1] - te[0]);
        // A train that is uneven by more than rounding, decreasing, non-finite or empty is not.
        for bad in [&[4.92e-3, 9.84e-3, 14.80e-3][..], &[0.03, 0.02, 0.01], &[0.005, f64::NAN], &[0.0], &[]] {
            assert!(echo_spacing_problem(bad).is_some(), "{bad:?}");
        }
        assert_eq!(echo_spacing_problem(&[0.005]), None);
    }

    use super::*;

    fn grid(nx: usize, ny: usize, nz: usize) -> Grid {
        Grid::new(nx, ny, nz, 1.0, 1.0, 1.0)
    }

    #[test]
    fn test_wrap_to_pi() {
        assert!((wrap_to_pi(0.0) - 0.0).abs() < 1e-10);
        assert!((wrap_to_pi(PI) - PI).abs() < 1e-10);
        assert!((wrap_to_pi(-PI) - (-PI)).abs() < 1e-10);
        assert!((wrap_to_pi(3.0 * PI) - PI).abs() < 1e-10);
        assert!((wrap_to_pi(-3.0 * PI) - (-PI)).abs() < 1e-10);
    }

    #[test]
    fn test_hip() {
        let n = 8;
        let phase1 = vec![0.1; n];
        let phase2 = vec![0.3; n];
        let mag1 = vec![1.0; n];
        let mag2 = vec![1.0; n];
        let mask = vec![1u8; n];

        let (hip_phase, hip_mag) = hermitian_inner_product(&phase1, &mag1, &phase2, &mag2, &mask, n);

        for i in 0..n {
            assert!((hip_phase[i] - 0.2).abs() < 1e-10);
            assert!((hip_mag[i] - 1.0).abs() < 1e-10);
        }
    }

    // =========================================================================
    // Helper to build synthetic multi-echo data on a small 3D grid
    // =========================================================================

    /// Build synthetic multi-echo phase/magnitude data.
    ///
    /// The phase at each voxel is: phase_offset + slope * TE
    /// where `slope` is a spatially-varying linear ramp along x.
    /// TEs are in seconds. Magnitude is uniform (1.0) inside the mask.
    fn make_synthetic_multi_echo(
        nx: usize, ny: usize, nz: usize,
        tes: &[f64],
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<u8>) {
        let n = nx * ny * nz;
        let n_echoes = tes.len();

        // Constant phase offset (small, well within [-pi, pi])
        let phase_offset_val = 0.3;
        // Slope (rad/s) as a function of x: gentle ramp so phases stay in [-pi, pi]
        // Max slope = 50 rad/s at x=nx-1, so max phase ~ 0.3 + 50*7*0.015 = 5.55
        // which will wrap but that is fine.
        let slope_scale = 50.0;

        let mask = vec![1u8; n];
        let mut phases: Vec<Vec<f64>> = Vec::with_capacity(n_echoes);
        let mut mags: Vec<Vec<f64>> = Vec::with_capacity(n_echoes);

        for e in 0..n_echoes {
            let mut p = vec![0.0; n];
            let m = vec![1.0; n]; // uniform magnitude
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let idx = idx3d(i, j, k, nx, ny);
                        let slope = slope_scale * i as f64;
                        p[idx] = wrap_to_pi(phase_offset_val + slope * tes[e]);
                    }
                }
            }
            phases.push(p);
            mags.push(m);
        }

        (phases, mags, mask)
    }

    // =========================================================================
    // idx3d
    // =========================================================================

    #[test]
    fn test_idx3d_basic() {
        assert_eq!(idx3d(0, 0, 0, 4, 4), 0);
        assert_eq!(idx3d(1, 0, 0, 4, 4), 1);
        assert_eq!(idx3d(0, 1, 0, 4, 4), 4);
        assert_eq!(idx3d(0, 0, 1, 4, 4), 16);
        assert_eq!(idx3d(3, 3, 3, 4, 4), 63);
    }

    // =========================================================================
    // B0WeightType::from_str
    // =========================================================================

    #[test]
    fn test_b0_weight_type_from_str() {
        assert_eq!(B0WeightType::from_str("phase_snr"), B0WeightType::PhaseSNR);
        assert_eq!(B0WeightType::from_str("phasesnr"), B0WeightType::PhaseSNR);
        assert_eq!(B0WeightType::from_str("PhaseSNR"), B0WeightType::PhaseSNR);
        assert_eq!(B0WeightType::from_str("phase_var"), B0WeightType::PhaseVar);
        assert_eq!(B0WeightType::from_str("phasevar"), B0WeightType::PhaseVar);
        assert_eq!(B0WeightType::from_str("average"), B0WeightType::Average);
        assert_eq!(B0WeightType::from_str("uniform"), B0WeightType::Average);
        assert_eq!(B0WeightType::from_str("tes"), B0WeightType::TEs);
        assert_eq!(B0WeightType::from_str("te"), B0WeightType::TEs);
        assert_eq!(B0WeightType::from_str("mag"), B0WeightType::Mag);
        assert_eq!(B0WeightType::from_str("magnitude"), B0WeightType::Mag);
        assert_eq!(B0WeightType::from_str("assumed-decay"), B0WeightType::AssumedDecay { t2star_s: 0.040 });
        assert_eq!(B0WeightType::from_str("Assumed-Decay"), B0WeightType::assumed_decay_default());
        // No "t2star" alias: the weighting does not use a T2* map.
        assert_eq!(B0WeightType::from_str("t2star"), B0WeightType::PhaseSNR);
        // Unknown string should default to PhaseSNR
        assert_eq!(B0WeightType::from_str("unknown"), B0WeightType::PhaseSNR);
    }

    // =========================================================================
    // hermitian_inner_product (additional tests)
    // =========================================================================

    #[test]
    fn test_hip_with_mask() {
        let n = 4;
        let phase1 = vec![0.5; n];
        let phase2 = vec![1.0; n];
        let mag1 = vec![2.0; n];
        let mag2 = vec![3.0; n];
        let mask = vec![1, 0, 1, 0];

        let (hip_phase, hip_mag) = hermitian_inner_product(
            &phase1, &mag1, &phase2, &mag2, &mask, n
        );

        // Masked-in voxels
        assert!((hip_phase[0] - 0.5).abs() < 1e-10);
        assert!((hip_mag[0] - 6.0).abs() < 1e-10);
        assert!((hip_phase[2] - 0.5).abs() < 1e-10);
        assert!((hip_mag[2] - 6.0).abs() < 1e-10);

        // Masked-out voxels
        assert_eq!(hip_phase[1], 0.0);
        assert_eq!(hip_mag[1], 0.0);
        assert_eq!(hip_phase[3], 0.0);
        assert_eq!(hip_mag[3], 0.0);
    }

    #[test]
    fn test_hip_wrapping() {
        // Test that phase difference wraps correctly
        let n = 1;
        let phase1 = vec![PI - 0.1];
        let phase2 = vec![-PI + 0.1];
        let mag1 = vec![1.0];
        let mag2 = vec![1.0];
        let mask = vec![1u8];

        let (hip_phase, _) = hermitian_inner_product(
            &phase1, &mag1, &phase2, &mag2, &mask, n
        );

        // phase2 - phase1 = (-PI + 0.1) - (PI - 0.1) = -2PI + 0.2 -> wraps to 0.2
        assert!((hip_phase[0] - 0.2).abs() < 1e-10,
            "HIP should wrap phase difference, got {}", hip_phase[0]);
    }

    // =========================================================================
    // find_seed_point (now in romeo.rs, tested here for coverage)
    // =========================================================================

    #[test]
    fn test_find_seed_point_full_mask() {
        use crate::unwrap::romeo::find_seed_point;
        let (nx, ny, nz) = (8, 8, 8);
        let mask = vec![1u8; nx * ny * nz];
        let (si, sj, sk) = find_seed_point(&mask, nx, ny, nz);
        // Center of mass of a fully-filled cube should be approximately center
        assert_eq!(si, 3); // mean of 0..7 = 3.5, integer division = 3
        assert_eq!(sj, 3);
        assert_eq!(sk, 3);
    }

    #[test]
    fn test_find_seed_point_empty_mask() {
        use crate::unwrap::romeo::find_seed_point;
        let (nx, ny, nz) = (8, 8, 8);
        let mask = vec![0u8; nx * ny * nz];
        let (si, sj, sk) = find_seed_point(&mask, nx, ny, nz);
        // Fallback: center of volume
        assert_eq!(si, 4);
        assert_eq!(sj, 4);
        assert_eq!(sk, 4);
    }

    #[test]
    fn test_find_seed_point_corner_mask() {
        use crate::unwrap::romeo::find_seed_point;
        let (nx, ny, nz) = (8, 8, 8);
        let mut mask = vec![0u8; nx * ny * nz];
        // Only set voxel (0,0,0)
        mask[idx3d(0, 0, 0, nx, ny)] = 1;
        let (si, sj, sk) = find_seed_point(&mask, nx, ny, nz);
        assert_eq!(si, 0);
        assert_eq!(sj, 0);
        assert_eq!(sk, 0);
    }

    // =========================================================================
    // field_to_hz
    // =========================================================================

    #[test]
    fn test_field_to_hz() {
        let field = vec![TWO_PI, -TWO_PI, 0.0, PI];
        let hz = field_to_hz(&field);
        assert!((hz[0] - 1.0).abs() < 1e-10);
        assert!((hz[1] - (-1.0)).abs() < 1e-10);
        assert!((hz[2] - 0.0).abs() < 1e-10);
        assert!((hz[3] - 0.5).abs() < 1e-10);
    }

    // =========================================================================
    // calculate_b0_weighted
    // =========================================================================

    #[test]
    fn test_calculate_b0_weighted_phase_snr() {
        // For a constant slope (rad/s), all weight types should recover it.
        // phase[e] = slope * TE[e], so phase/TE = slope for each echo.
        // Weighted average of identical values = same value.
        // B0 = (1 / 2pi) * slope (Hz)
        let n = 64;
        let tes = [0.005, 0.010, 0.015]; // seconds
        let slope = 200.0; // rad/s
        let mask = vec![1u8; n];

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![slope * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![1.0; n])
            .collect();

        let b0 = calculate_b0_weighted(&phases, &mags, &tes, &mask, B0WeightType::PhaseSNR, &grid(n, 1, 1));

        let expected_hz = 1.0 / TWO_PI * slope;
        assert_eq!(b0.len(), n);
        for v in &b0 {
            assert!(v.is_finite());
            assert!((v - expected_hz).abs() < 1e-8,
                "expected {} Hz, got {}", expected_hz, v);
        }
    }

    #[test]
    fn test_calculate_b0_weighted_all_weight_types() {
        let n = 16;
        let tes = [0.005, 0.010, 0.015]; // seconds
        let slope = 100.0; // rad/s
        let mask = vec![1u8; n];

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![slope * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![2.0; n])
            .collect();

        let expected_hz = 1.0 / TWO_PI * slope;

        for wt in &[
            B0WeightType::PhaseSNR,
            B0WeightType::PhaseVar,
            B0WeightType::Average,
            B0WeightType::TEs,
            B0WeightType::Mag,
        ] {
            let b0 = calculate_b0_weighted(&phases, &mags, &tes, &mask, *wt, &grid(n, 1, 1));
            assert_eq!(b0.len(), n);
            for v in &b0 {
                assert!(v.is_finite(), "weight type {:?} produced non-finite", wt);
                assert!((v - expected_hz).abs() < 1e-8,
                    "weight type {:?}: expected {} Hz, got {}", wt, expected_hz, v);
            }
        }
    }

    #[test]
    fn test_calculate_b0_weighted_masked_out() {
        let n = 8;
        let tes = [0.005, 0.010]; // seconds
        let mask = vec![0u8; n]; // all masked out

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![500.0 * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![1.0; n])
            .collect();

        let b0 = calculate_b0_weighted(&phases, &mags, &tes, &mask, B0WeightType::PhaseSNR, &grid(n, 1, 1));

        for v in &b0 {
            assert_eq!(*v, 0.0, "masked-out voxels should have B0=0");
        }
    }

    #[test]
    fn test_calculate_b0_weighted_zero_magnitude() {
        // When magnitude is zero, weight is zero; result should be 0
        let n = 4;
        let tes = [0.005, 0.010, 0.015];
        let mask = vec![1u8; n];

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![0.2 * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![0.0; n]) // zero magnitude
            .collect();

        // PhaseSNR weight = mag * te = 0
        let b0 = calculate_b0_weighted(&phases, &mags, &tes, &mask, B0WeightType::PhaseSNR, &grid(n, 1, 1));
        for v in &b0 {
            assert_eq!(*v, 0.0, "zero-magnitude voxels should yield B0=0");
        }

        // Average weight = 1.0, should still work
        let b0_avg = calculate_b0_weighted(&phases, &mags, &tes, &mask, B0WeightType::Average, &grid(n, 1, 1));
        let expected = 1.0 / TWO_PI * 0.2;
        for v in &b0_avg {
            assert!((v - expected).abs() < 1e-8);
        }
    }

    // =========================================================================
    // multi_echo_linear_fit
    // =========================================================================

    #[test]
    fn test_multi_echo_linear_fit_no_offset() {
        // phase = slope * TE (no intercept)
        // Should recover the slope exactly.
        let n = 32;
        let tes = [0.005, 0.010, 0.015]; // in seconds
        let slope = 100.0; // rad/s
        let mask = vec![1u8; n];

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![slope * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![1.0; n])
            .collect();

        let result = multi_echo_linear_fit(
            &phases, &mags, &tes, &mask,
            false, // no offset estimation
        );

        assert_eq!(result.field.len(), n);
        assert_eq!(result.phase_offset.len(), n);
        assert_eq!(result.fit_residual.len(), n);

        for i in 0..n {
            assert!((result.field[i] - slope).abs() < 1e-6,
                "slope: expected {}, got {}", slope, result.field[i]);
            assert_eq!(result.phase_offset[i], 0.0,
                "offset should be 0 when estimate_offset=false");
            assert!(result.fit_residual[i] < 1e-10,
                "residual should be ~0 for perfect linear data");
        }
    }

    #[test]
    fn test_multi_echo_linear_fit_with_offset() {
        // phase = intercept + slope * TE
        let n = 16;
        let tes = [0.005, 0.010, 0.015, 0.020];
        let slope = 200.0;     // rad/s
        let intercept = 0.5;   // rad
        let mask = vec![1u8; n];

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![intercept + slope * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![1.0; n])
            .collect();

        let result = multi_echo_linear_fit(
            &phases, &mags, &tes, &mask,
            true, // estimate offset
        );

        for i in 0..n {
            assert!((result.field[i] - slope).abs() < 1e-4,
                "slope: expected {}, got {}", slope, result.field[i]);
            assert!((result.phase_offset[i] - intercept).abs() < 1e-4,
                "intercept: expected {}, got {}", intercept, result.phase_offset[i]);
            assert!(result.fit_residual[i] < 1e-8,
                "residual should be ~0 for perfect linear data, got {}", result.fit_residual[i]);
        }
    }

    #[test]
    fn test_multi_echo_linear_fit_masked_out() {
        let n = 8;
        let tes = [0.005, 0.010, 0.015];
        let mask = vec![0u8; n];

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![100.0 * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![1.0; n])
            .collect();

        let result = multi_echo_linear_fit(&phases, &mags, &tes, &mask, true);

        for i in 0..n {
            assert_eq!(result.field[i], 0.0);
            assert_eq!(result.phase_offset[i], 0.0);
            assert_eq!(result.fit_residual[i], 0.0);
        }
    }

    #[test]
    fn test_multi_echo_linear_fit_varying_slope() {
        // Each voxel has a different slope
        let n = 8;
        let tes = [0.005, 0.010, 0.015];
        let mask = vec![1u8; n];

        let slopes: Vec<f64> = (0..n).map(|i| 50.0 * (i as f64 + 1.0)).collect();

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| {
                slopes.iter().map(|&s| s * te).collect()
            })
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![1.0; n])
            .collect();

        let result = multi_echo_linear_fit(&phases, &mags, &tes, &mask, false);

        for i in 0..n {
            assert!((result.field[i] - slopes[i]).abs() < 1e-6,
                "voxel {}: expected slope {}, got {}", i, slopes[i], result.field[i]);
        }
    }

    #[test]
    fn test_multi_echo_linear_fit_residual_marks_noisy_voxels() {
        // Create data where some voxels have noisy fits
        let n = 100;
        let tes = [0.005, 0.010, 0.015];
        let mask = vec![1u8; n];
        let slope = 100.0;

        let mut phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![slope * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![1.0; n])
            .collect();

        // Add large noise to last 10 voxels to increase their residuals
        for e in 0..tes.len() {
            for i in 90..100 {
                phases[e][i] += if e % 2 == 0 { 2.0 } else { -2.0 };
            }
        }

        let result = multi_echo_linear_fit(&phases, &mags, &tes, &mask, false);

        // Clean voxels (0..90) fit exactly; the noisy ones (90..100) leave a residual.
        let max_clean_resid = result.fit_residual[0..90].iter()
            .cloned().fold(0.0f64, f64::max);
        let min_noisy_resid = result.fit_residual[90..100].iter()
            .cloned().fold(f64::INFINITY, f64::min);
        assert!(max_clean_resid < min_noisy_resid,
            "clean residuals ({}) should be less than noisy residuals ({})",
            max_clean_resid, min_noisy_resid);

    }

    #[test]
    fn test_multi_echo_linear_fit_zero_magnitude() {
        let n = 4;
        let tes = [0.005, 0.010, 0.015];
        let mask = vec![1u8; n];

        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| vec![100.0 * te; n])
            .collect();
        let mags: Vec<Vec<f64>> = tes.iter()
            .map(|_| vec![0.0; n]) // zero magnitude
            .collect();

        // Should not crash; field should be 0 because sum_w_te_sq ~ 0
        let result = multi_echo_linear_fit(&phases, &mags, &tes, &mask, false);
        for v in &result.field {
            assert!(v.is_finite());
        }

        let result2 = multi_echo_linear_fit(&phases, &mags, &tes, &mask, true);
        for v in &result2.field {
            assert!(v.is_finite());
        }
    }

    // =========================================================================
    // mcpc3ds_single_coil
    // =========================================================================

    /// `UnwrapMethod::Prelude` carries its settings into the HIP unwrap: a single partition
    /// labelled over the volume leaves a wrapping HIP as one region, so the offset it estimates
    /// differs from the defaults', which unwrap it.
    #[test]
    fn phase_offset_removal_runs_prelude_with_the_given_settings() {
        use crate::unwrap::{PreludeLabelling, PreludeParams};
        let (nx, ny, nz) = (16, 8, 8);
        let tes = [0.005, 0.010, 0.015];
        let (_, mags, _) = make_synthetic_multi_echo(nx, ny, nz, &tes);
        let phases: Vec<Vec<f64>> = tes.iter()
            .map(|&te| (0..nx * ny * nz).map(|i| { let t = 300.0 * ((i % nx) as f64 - 7.5) * te; t.sin().atan2(t.cos()) }).collect())
            .collect();
        let run = |p: PreludeParams| {
            phase_offset_removal(&phases, &mags, &tes, [1.0; 3], [0, 1], UnwrapMethod::Prelude(p), &grid(nx, ny, nz)).offset
        };
        let one = PreludeParams { num_phase_partitions: 1, labelling: PreludeLabelling::Volume, correct_global: false };
        assert_eq!(run(PreludeParams::default()), run(PreludeParams::default()));
        assert_ne!(run(PreludeParams::default()), run(one));
    }

    #[test]
    fn test_phase_offset_removal_output_sizes() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, _mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);

        let sigma = [1.0, 1.0, 1.0];
        let crate::utils::PhaseOffsetRemoval { phases: corrected, offset, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1], UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );

        // Check sizes
        assert_eq!(corrected.len(), tes.len(), "should have one corrected phase per echo");
        for (e, cp) in corrected.iter().enumerate() {
            assert_eq!(cp.len(), n, "echo {} corrected phase should have {} voxels", e, n);
        }
        assert_eq!(offset.len(), n, "phase offset should have {} voxels", n);
    }

    #[test]
    fn test_phase_offset_removal_finite_output() {
        let (nx, ny, nz) = (8, 8, 8);
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, _mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);

        let sigma = [1.0, 1.0, 1.0];
        let crate::utils::PhaseOffsetRemoval { phases: corrected, offset, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1], UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );

        for v in &offset {
            assert!(v.is_finite(), "phase offset should be finite");
        }
        for cp in &corrected {
            for v in cp {
                assert!(v.is_finite(), "corrected phase should be finite");
            }
        }
    }

    #[test]
    fn test_phase_offset_removal_corrected_in_range() {
        let (nx, ny, nz) = (8, 8, 8);
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, _mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);

        let sigma = [1.0, 1.0, 1.0];
        let crate::utils::PhaseOffsetRemoval { phases: corrected, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1], UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );

        // Corrected phases should be in [-pi, pi] since wrap_to_pi is applied
        for cp in &corrected {
            for &v in cp {
                let (lo, hi) = (-PI - 1e-10, PI + 1e-10);
                assert!((lo..=hi).contains(&v),
                    "corrected phase should be in [-pi, pi], got {}", v);
            }
        }
    }

    #[test]
    fn test_phase_offset_removal_uniform_phase() {
        // Uniform phase across all echoes => offset should be approximately that phase
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let tes = [0.005, 0.010, 0.015];

        // All echoes have constant phase 0.5 (no TE dependence)
        let phases: Vec<Vec<f64>> = (0..3).map(|_| vec![0.5; n]).collect();
        let mags: Vec<Vec<f64>> = (0..3).map(|_| vec![1.0; n]).collect();

        let sigma = [1.0, 1.0, 1.0];
        let crate::utils::PhaseOffsetRemoval { phases: corrected, offset: _offset, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1], UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );

        // After removing offset, corrected phases should be close to 0
        for cp in &corrected {
            for &v in cp {
                assert!(v.abs() < 1.0,
                    "after offset removal of uniform phase, corrected should be ~0, got {}", v);
            }
        }
    }

    // =========================================================================
    // Composed field mapping pipeline (offset removal → unwrap → B0)
    // =========================================================================

    #[test]
    fn test_field_mapping_composed() {
        use crate::unwrap::romeo::{unwrap_romeo_multi_echo, RomeoParams};
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);
        let sigma = [1.0, 1.0, 1.0];

        // Step 1: Phase offset removal
        let crate::utils::PhaseOffsetRemoval { phases: corrected, offset, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1],
            UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );
        assert_eq!(corrected.len(), tes.len());
        assert_eq!(offset.len(), n);

        // Step 2: Multi-echo unwrapping
        let mag_refs: Vec<&[f64]> = mags.iter().map(|m| m.as_slice()).collect();
        let unwrapped = unwrap_romeo_multi_echo(
            &corrected, &mag_refs, &tes, &mask,
            &RomeoParams::default(), &grid(nx, ny, nz),
        );
        assert_eq!(unwrapped.len(), tes.len());

        // Step 3: Weighted B0
        let b0 = calculate_b0_weighted(
            &unwrapped, &mags, &tes, &mask, B0WeightType::PhaseSNR, &grid(nx, ny, nz),
        );
        assert_eq!(b0.len(), n);
        for v in &b0 {
            assert!(v.is_finite(), "B0 should be finite");
        }
    }

    #[test]
    fn test_field_mapping_different_weight_types() {
        use crate::unwrap::romeo::{unwrap_romeo_multi_echo, RomeoParams};
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);
        let sigma = [1.0, 1.0, 1.0];

        let crate::utils::PhaseOffsetRemoval { phases: corrected, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1],
            UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );
        let mag_refs: Vec<&[f64]> = mags.iter().map(|m| m.as_slice()).collect();
        let unwrapped = unwrap_romeo_multi_echo(
            &corrected, &mag_refs, &tes, &mask,
            &RomeoParams::default(), &grid(nx, ny, nz),
        );

        for wt in &[
            B0WeightType::PhaseSNR,
            B0WeightType::Average,
            B0WeightType::TEs,
            B0WeightType::Mag,
            B0WeightType::PhaseVar,
        ] {
            let b0 = calculate_b0_weighted(&unwrapped, &mags, &tes, &mask, *wt, &grid(n, 1, 1));
            for v in &b0 {
                assert!(v.is_finite(), "B0 with {:?} should be finite", wt);
            }
        }
    }

    // =========================================================================
    // wrap_to_pi edge cases
    // =========================================================================

    #[test]
    fn test_wrap_to_pi_near_boundaries() {
        // Values just beyond PI and -PI
        let v1 = wrap_to_pi(PI + 0.001);
        assert!(v1 < PI && v1 > -PI, "should wrap back into range");

        let v2 = wrap_to_pi(-PI - 0.001);
        assert!(v2 > -PI && v2 < PI, "should wrap back into range");

        // Large positive and negative values
        let v3 = wrap_to_pi(100.0 * PI);
        assert!((-PI..=PI).contains(&v3), "should be in [-pi, pi], got {}", v3);

        let v4 = wrap_to_pi(-100.0 * PI);
        assert!((-PI..=PI).contains(&v4), "should be in [-pi, pi], got {}", v4);
    }

    // =========================================================================
    // unwrap_romeo (tested indirectly through phase_offset_removal
    // but let's also test directly via the public API)
    // =========================================================================

    #[test]
    fn test_unwrap_romeo_smooth_data() {
        use crate::unwrap::romeo::{unwrap_romeo, RomeoParams};
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        // Smooth phase that doesn't need unwrapping
        let phase: Vec<f64> = (0..n).map(|i| {
            let x = (i % nx) as f64 / nx as f64;
            0.5 * x // small smooth phase
        }).collect();
        let mag = vec![1.0; n];
        let mask = vec![1u8; n];

        let unwrapped = unwrap_romeo(
            &phase, &mag, None, 0.0, 0.0,
            &mask, &RomeoParams::default(), &grid(nx, ny, nz),
        );

        assert_eq!(unwrapped.len(), n);
        for (i, &v) in unwrapped.iter().enumerate() {
            assert!(v.is_finite(), "unwrapped voxel {} should be finite", i);
        }
    }

    // =========================================================================
    // Integration: linear fit on mcpc3ds output
    // =========================================================================

    #[test]
    fn test_linear_fit_on_mcpc3ds_output() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);

        let sigma = [1.0, 1.0, 1.0];
        let crate::utils::PhaseOffsetRemoval { phases: corrected, offset: _offset, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1], UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );

        // Run linear fit on corrected phases. `tes` is already in seconds; the
        // /1000 that used to be here was a leftover from the millisecond era and
        // fed the fit 5-15 microsecond echo times.
        let result = multi_echo_linear_fit(
            &corrected, &mags, &tes, &mask, true,
        );

        assert_eq!(result.field.len(), n);
        assert_eq!(result.phase_offset.len(), n);
        assert_eq!(result.fit_residual.len(), n);

        for v in &result.field {
            assert!(v.is_finite(), "field should be finite");
        }
        for v in &result.phase_offset {
            assert!(v.is_finite(), "phase_offset should be finite");
        }
    }

    // =========================================================================
    // bipolar_correction
    // =========================================================================

    #[test]
    fn test_bipolar_correction_3_echoes() {
        let (nx, ny, nz) = (8, 8, 8);
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);

        let mut phases_mut = phases;
        let sigma = [1.0, 1.0, 1.0];
        bipolar_correction(
            &mut phases_mut, &mags, &tes, &mask,
            sigma, &grid(nx, ny, nz),
        );

        // All values should remain finite
        for echo in &phases_mut {
            for &v in echo {
                assert!(v.is_finite(), "bipolar-corrected phase should be finite");
            }
        }
    }

    #[test]
    fn test_bipolar_correction_2_echoes_noop() {
        // With only 2 echoes, bipolar correction should be a no-op
        let (nx, ny, nz) = (8, 8, 8);
        let tes = [0.005, 0.010];
        let (phases, mags, mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);

        let original: Vec<Vec<f64>> = phases.clone();
        let mut phases_mut = phases;
        bipolar_correction(
            &mut phases_mut, &mags, &tes, &mask,
            [1.0, 1.0, 1.0], &grid(nx, ny, nz),
        );

        // Should be unchanged (2 echoes = noop)
        for (e, echo) in phases_mut.iter().enumerate() {
            for (i, &v) in echo.iter().enumerate() {
                assert_eq!(v, original[e][i],
                    "2-echo bipolar correction should be no-op");
            }
        }
    }

    #[test]
    fn test_field_mapping_with_bipolar() {
        use crate::unwrap::romeo::{unwrap_romeo_multi_echo, RomeoParams};
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let tes = [0.005, 0.010, 0.015];
        let (phases, mags, mask) = make_synthetic_multi_echo(nx, ny, nz, &tes);
        let sigma = [1.0, 1.0, 1.0];

        let crate::utils::PhaseOffsetRemoval { phases: mut corrected, .. } = phase_offset_removal(
            &phases, &mags, &tes, sigma, [0, 1],
            UnwrapMethod::Romeo, &grid(nx, ny, nz),
        );
        let mag_refs: Vec<&[f64]> = mags.iter().map(|m| m.as_slice()).collect();
        bipolar_correction(&mut corrected, &mag_refs, &tes, &mask, sigma, &grid(nx, ny, nz));
        let unwrapped = unwrap_romeo_multi_echo(
            &corrected, &mag_refs, &tes, &mask,
            &RomeoParams::default(), &grid(nx, ny, nz),
        );
        let b0 = calculate_b0_weighted(&unwrapped, &mags, &tes, &mask, B0WeightType::PhaseSNR, &grid(n, 1, 1));

        assert_eq!(b0.len(), n);
        for v in &b0 {
            assert!(v.is_finite(), "B0 with bipolar correction should be finite");
        }
    }

    // --- mcpc3ds_combine ---
    /// `(phases, magnitudes, echo_times)`, each coil a `Vec` of per-echo volumes.
    type SyntheticCoils = (Vec<Vec<Vec<f64>>>, Vec<Vec<Vec<f64>>>, Vec<f64>);

    /// A per-coil phase offset as a function of voxel coordinates.
    type OffsetFn = Box<dyn Fn(usize, usize, usize) -> f64>;


    /// Two coils with distinct smooth phase offsets over a linear field: the combined phase
    /// must be the pure field evolution 2π·f·TE_e, offsets gone.
    fn synthetic_coils(nx: usize, ny: usize, nz: usize, tes: &[f64]) -> SyntheticCoils {
        let n = nx * ny * nz;
        let offsets: Vec<OffsetFn> = vec![
            Box::new(|x, _, _| 0.3 + 0.01 * x as f64),
            Box::new(|_, y, _| -1.0 + 0.02 * y as f64),
        ];
        let mut field = vec![0.0; n]; // Hz
        let mut phases = Vec::new();
        let mut mags = Vec::new();
        for (c, po) in offsets.iter().enumerate() {
            let mut cp = Vec::new();
            let mut cm = Vec::new();
            for &te in tes {
                let mut p = vec![0.0; n];
                let mut m = vec![0.0; n];
                for z in 0..nz { for y in 0..ny { for x in 0..nx {
                    let i = x + y * nx + z * nx * ny;
                    let f = 2.0 + 1.5 * (x as f64 / nx as f64) - 1.0 * (z as f64 / nz as f64);
                    field[i] = f;
                    p[i] = wrap_to_pi(2.0 * PI * f * te + po(x, y, z));
                    m[i] = 100.0 * (1.0 + 0.3 * (if c == 0 { x as f64 / nx as f64 } else { y as f64 / ny as f64 }));
                }}}
                cp.push(p);
                cm.push(m);
            }
            phases.push(cp);
            mags.push(cm);
        }
        (phases, mags, field)
    }

    /// A single-echo uncombined acquisition, and other unusable inputs, are errors rather
    /// than panics (QSMxT #273).
    #[test]
    fn mcpc3ds_combine_refuses_input_it_cannot_combine() {
        let (nx, ny, nz) = (6, 6, 4);
        let g = grid(nx, ny, nz);
        let tes = [0.005, 0.010];
        let (phases, mags, _) = synthetic_coils(nx, ny, nz, &tes);
        let run = |p: &[Vec<Vec<f64>>], m: &[Vec<Vec<f64>>], tes: &[f64], echoes: [usize; 2]| {
            mcpc3ds_combine(p, m, tes, [2.0, 2.0, 2.0], echoes, UnwrapMethod::Romeo, &g)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        assert!(run(&phases, &mags, &tes, [0, 1]).is_ok());
        let one_echo: Vec<Vec<Vec<f64>>> = phases.iter().map(|c| c[..1].to_vec()).collect();
        let one_echo_m: Vec<Vec<Vec<f64>>> = mags.iter().map(|c| c[..1].to_vec()).collect();
        let err = run(&one_echo, &one_echo_m, &tes[..1], [0, 1]).unwrap_err();
        assert!(err.contains("at least two echoes"), "{err}");
        assert!(run(&[], &[], &tes, [0, 1]).unwrap_err().contains("no coils"));
        assert!(run(&phases, &mags[..1], &tes, [0, 1]).is_err());
        assert!(run(&phases, &mags, &tes[..1], [0, 1]).is_err());
        assert!(run(&phases, &mags, &tes, [0, 0]).is_err());
        assert!(run(&phases, &mags, &tes, [0, 2]).is_err());
        assert!(run(&phases, &mags, &[0.005, 0.005], [0, 1]).is_err());
        let mut short = phases.clone();
        short[1][0].pop();
        assert!(run(&short, &mags, &tes, [0, 1]).unwrap_err().contains("coil 1 echo 0 phase"));
    }

    #[test]
    fn test_mcpc3ds_combine_removes_coil_offsets() {
        let (nx, ny, nz) = (20, 20, 10);
        let tes = [0.005, 0.010];
        let g = grid(nx, ny, nz);
        let (phases, mags, field) = synthetic_coils(nx, ny, nz, &tes);
        let res = mcpc3ds_combine(&phases, &mags, &tes, [2.0, 2.0, 2.0], [0, 1], UnwrapMethod::Romeo, &g).unwrap();
        assert_eq!(res.phases.len(), 2);
        assert_eq!(res.magnitudes.len(), 2);
        let n_mask = res.mask.iter().filter(|&&m| m > 0).count();
        assert!(n_mask > n_mask_min(nx, ny, nz), "robust mask should cover the object: {}", n_mask);
        // Interior voxels (away from the smoothing boundary): combined phase == field evolution.
        let mut checked = 0;
        for z in 3..nz - 3 { for y in 4..ny - 4 { for x in 4..nx - 4 {
            let i = x + y * nx + z * nx * ny;
            if res.mask[i] == 0 { continue; }
            for (e, &te) in tes.iter().enumerate() {
                let expected = wrap_to_pi(2.0 * PI * field[i] * te);
                let err = wrap_to_pi(res.phases[e][i] - expected).abs();
                assert!(err < 0.05, "echo {} voxel ({},{},{}): got {:.4}, expected {:.4}", e, x, y, z, res.phases[e][i], expected);
            }
            checked += 1;
        }}}
        assert!(checked > 100, "too few interior voxels checked: {}", checked);
        // Magnitude: sqrt(|Σ m_c² e^{iθ}|) with aligned phases = sqrt(m0² + m1²) ≥ each coil.
        for i in 0..nx * ny * nz {
            let m0 = mags[0][0][i];
            let m1 = mags[1][0][i];
            let expected = (m0 * m0 + m1 * m1).sqrt();
            assert!((res.magnitudes[0][i] - expected).abs() / expected < 0.02, "magnitude at {}: {} vs {}", i, res.magnitudes[0][i], expected);
        }
    }

    fn n_mask_min(nx: usize, ny: usize, nz: usize) -> usize { nx * ny * nz / 2 }

    #[test]
    fn test_mcpc3ds_combine_single_coil_removes_offset_keeps_magnitude() {
        let (nx, ny, nz) = (24, 24, 12);
        let tes = [0.005, 0.010];
        let g = grid(nx, ny, nz);
        let (mut phases, mut mags, field) = synthetic_coils(nx, ny, nz, &tes);
        phases.truncate(1);
        mags.truncate(1);
        let res = mcpc3ds_combine(&phases, &mags, &tes, [2.0, 2.0, 2.0], [0, 1], UnwrapMethod::Romeo, &g).unwrap();
        let n = nx * ny * nz;
        for e in 0..2 {
            for i in 0..n {
                // one coil: |S| is untouched, and the inter-echo phase difference is preserved
                // exactly (a TE-independent offset cancels in it)
                assert!((res.magnitudes[e][i] - mags[0][e][i]).abs() < 1e-9);
            }
        }
        for i in 0..n {
            let d_in = wrap_to_pi(phases[0][1][i] - phases[0][0][i]);
            let d_out = wrap_to_pi(res.phases[1][i] - res.phases[0][i]);
            assert!(wrap_to_pi(d_out - d_in).abs() < 1e-9, "voxel {}: {} vs {}", i, d_out, d_in);
        }
        // and the offset itself is gone: interior phase == field evolution
        let mut checked = 0;
        for z in 3..nz - 3 { for y in 5..ny - 5 { for x in 5..nx - 5 {
            let i = x + y * nx + z * nx * ny;
            if res.mask[i] == 0 { continue; }
            let err = wrap_to_pi(res.phases[0][i] - 2.0 * PI * field[i] * tes[0]).abs();
            assert!(err < 0.05, "voxel ({},{},{}): {}", x, y, z, err);
            checked += 1;
        }}}
        assert!(checked > 100);
    }

    #[test]
    fn test_mcpc3ds_combine_identical_coils_scale_magnitude() {
        let (nx, ny, nz) = (12, 12, 6);
        let tes = [0.004, 0.009];
        let g = grid(nx, ny, nz);
        let (mut phases, mut mags, _) = synthetic_coils(nx, ny, nz, &tes);
        phases.truncate(1);
        mags.truncate(1);
        let (p, m) = (phases[0].clone(), mags[0].clone());
        phases.push(p);
        mags.push(m);
        let res = mcpc3ds_combine(&phases, &mags, &tes, [2.0, 2.0, 2.0], [0, 1], UnwrapMethod::Laplacian, &g).unwrap();
        for i in 0..nx * ny * nz {
            let expected = (2.0f64).sqrt() * mags[0][1][i];
            assert!((res.magnitudes[1][i] - expected).abs() < 1e-6);
        }
    }

    // --- nan-box smoothing (MriResearchTools port) ---

    #[test]
    fn test_gaussian_box_sizes_match_reference() {
        // values computed from getboxsizes(sigma, 4) in MriResearchTools.jl
        assert_eq!(gaussian_box_sizes(10.0, 4), vec![17, 17, 17, 19]);
        assert_eq!(gaussian_box_sizes(5.0, 4), vec![7, 9, 9, 9]);
        assert_eq!(gaussian_box_sizes(4.0, 4), vec![7, 7, 7, 7]);
        assert_eq!(gaussian_box_sizes(0.0, 4), vec![1, 1, 1, 1]);
        assert_eq!(gaussian_box_sizes(5.0, 3), vec![9, 9, 11]); // Julia round() ties to even: m = round(1.5) = 2
        assert_eq!(gaussian_box_sizes(2.0, 4), vec![3, 3, 3, 5]);
    }

    #[test]
    fn test_nan_box_filter_line_constant_with_gap() {
        // constant segments stay constant, and the NaN gap is filled by extrapolation
        let mut line = vec![3.0; 30];
        for v in line.iter_mut().take(20).skip(12) { *v = f64::NAN; }
        let mut scratch = Vec::new();
        nan_box_filter_line(&mut line, 5, &mut scratch);
        for (i, v) in line.iter().enumerate() {
            if v.is_finite() {
                assert!((v - 3.0).abs() < 1e-12, "position {} = {}", i, v);
            }
        }
        // filled up to r=2 samples into the gap from the left
        assert!(line[12].is_finite() && line[13].is_finite(), "{:?}", &line[10..16]);
        assert!(line[16].is_nan());
    }

    #[test]
    fn test_nan_box_filter_line_linear_ramp_interior() {
        let n = 40;
        let mut line: Vec<f64> = (0..n).map(|i| 0.5 * i as f64).collect();
        let mut scratch = Vec::new();
        nan_box_filter_line(&mut line, 7, &mut scratch);
        // box mean of a linear ramp is the ramp itself where the box is fully inside
        for i in 7..n - 3 {
            assert!((line[i] - 0.5 * i as f64).abs() < 1e-9, "position {} = {}", i, line[i]);
        }
    }

    #[test]
    fn test_nan_box_smooth_3d_phase_constant_inside_mask() {
        let (nx, ny, nz) = (48, 48, 24);
        let g = grid(nx, ny, nz);
        let n = nx * ny * nz;
        let mut mask = vec![0u8; n];
        for z in 8..nz - 8 { for y in 16..ny - 16 { for x in 16..nx - 16 {
            mask[x + y * nx + z * nx * ny] = 1;
        }}}
        let phase = vec![1.2f64; n];
        let out = nan_box_smooth_3d_phase(&phase, [3.0, 3.0, 2.0], &mask, &g);
        let mut checked = 0;
        for i in 0..n {
            if mask[i] > 0 && out[i].is_finite() {
                assert!((out[i] - 1.2).abs() < 1e-9, "voxel {}: {}", i, out[i]);
                checked += 1;
            }
        }
        let n_mask = mask.iter().filter(|&&m| m > 0).count();
        assert_eq!(checked, n_mask, "every mask voxel must be defined and unchanged");
        // fills extend at most a few box radii past the mask: the corner stays undefined
        assert!(out[0].is_nan());
        let outside_defined = (0..n).filter(|&i| mask[i] == 0 && out[i].is_finite()).count();
        let outside = (0..n).filter(|&i| mask[i] == 0).count();
        assert!(outside_defined < outside / 2, "{} of {}", outside_defined, outside);
    }
    // ---------------------------------------------------------------- robust echo combination
    //
    // These were developed against a mutation sweep — perturb the implementation, check a test
    // fails — which lives in a scratchpad and not in the repository, so the two things it has to
    // guarantee are written down here for whoever rebuilds it. Both apply to any *scripted* edit
    // of this file, not only to a mutation harness: the first of them bit a one-off insertion
    // script two commits after it was documented here.
    //
    // 1. **Every needle must match exactly once.** Two of the call sites below differ only in
    //    indentation, so one pattern is a substring of the other and a `replace(.., 1)` patches
    //    the same site twice while reporting two. It cost me a sweep that said "caught" and then
    //    "not caught" for the same mutation after an unrelated test got *stronger*, which is the
    //    only reason it was noticed.
    // 2. **Every replacement must differ from its needle.** A no-op patches cleanly, passes the
    //    uniqueness check, and is reported as a surviving mutation — a false alarm rather than
    //    false reassurance, so the safe direction, but the same class of defect.
    //
    // Both audited over the 27 perturbations these tests were built against: 26 needles unique,
    // one since deleted along with the code it targeted, no no-ops. The point generalises past
    // this module — the instrument you check your instruments with has no instrument of its own,
    // and a pass is what you were hoping for, so nobody looks at it.

    /// Deterministic multi-echo phantom: `phase = intercept + slope·TE` exactly, with
    /// magnitudes decaying over TE the way a real T2* does and varying over the volume.
    ///
    /// Phase noise is scaled as `1/magnitude`, because that is what it physically is — phase SNR
    /// is amplitude SNR — and because it is the assumption [`multi_echo_robust_fit`] standardises
    /// on. A phantom with constant-amplitude phase noise over a magnitude profile spanning 10x
    /// is not a harder test, it is a different model: it makes `residual × magnitude`
    /// heteroscedastic by construction, so a *clean* series looks like it has outlier echoes and
    /// the detector flags two of four.
    ///
    /// Where this phantom is *easier* than real data, and why that is left alone: the phase here
    /// is exactly linear in TE, which is precisely the model being fitted, so a clean series'
    /// residuals are pure noise. Real phase is not — there is genuine curvature from
    /// intra-voxel dephasing, flow and chemical shift — and the robust loss sees that mismatch
    /// as outliers, which is why the clean *phantom* downweights 6-24% of voxels where this
    /// downweights far fewer. The margin that buys is not large: injecting 0.1 rad of TE
    /// curvature here breaks three of these tests. The realistic case is covered by
    /// `test_robust_echo_combination` on the real phantom, and the clean-series numbers quoted
    /// throughout these docs are that phantom's, not this one's.
    ///
    /// Returns `(phases, mags, tes, true_slope, mask)`.
    #[allow(clippy::type_complexity)]
    fn echo_series(
        n: usize,
        noise: f64,
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>, Vec<u8>) {
        let tes: Vec<f64> = vec![0.004, 0.012, 0.020, 0.028];
        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f64 / ((1u32 << 24) as f64) - 0.5
        };
        let slope: Vec<f64> = (0..n).map(|v| 60.0 + 40.0 * ((v as f64) * 0.013).sin()).collect();
        let intercept: Vec<f64> = (0..n).map(|v| 0.3 * ((v as f64) * 0.07).cos()).collect();
        // Magnitude varies over the volume as well as over TE: real data spans an order of
        // magnitude across a slice, and that spread is what the global robust scale is measured
        // against.
        const REF_MAG: f64 = 100.0;
        let profile: Vec<f64> =
            (0..n).map(|v| 20.0 + 180.0 * (0.5 + 0.5 * ((v as f64) * 0.0031).sin())).collect();

        let mut phases = Vec::new();
        let mut mags = Vec::new();
        for &te in &tes {
            // T2* = 30 ms, so the last echo is a good deal dimmer than the first — which is what
            // makes the magnitude weighting do any work.
            let decay = (-te / 0.030_f64).exp();
            let m: Vec<f64> = (0..n).map(|v| decay * profile[v]).collect();
            phases.push(
                (0..n)
                    .map(|v| {
                        intercept[v] + slope[v] * te + noise * rnd() * REF_MAG / m[v].max(1e-6)
                    })
                    .collect::<Vec<f64>>(),
            );
            mags.push(m);
        }
        (phases, mags, tes, slope, vec![1u8; n])
    }

    /// Mean absolute slope error over the mask, in rad/s.
    fn slope_err(got: &[f64], want: &[f64], mask: &[u8]) -> f64 {
        let (mut s, mut c) = (0.0, 0usize);
        for v in 0..got.len() {
            if mask[v] != 0 {
                s += (got[v] - want[v]).abs();
                c += 1;
            }
        }
        s / c.max(1) as f64
    }

    /// The two losses, against values worked out by hand.
    #[test]
    fn robust_losses_have_the_shapes_they_claim() {
        // Huber: flat inside the radius, c/|u| outside.
        assert_eq!(RobustLoss::Huber.weight(0.0), 1.0);
        assert_eq!(RobustLoss::Huber.weight(1.0), 1.0);
        assert!((RobustLoss::Huber.weight(2.0) - 0.5).abs() < 1e-12);
        assert!((RobustLoss::Huber.weight(-4.0) - 0.25).abs() < 1e-12);
        assert!(RobustLoss::Huber.weight(1e9) > 0.0, "Huber must never reject outright");

        // Tukey: (1 - u²)² inside, exactly zero outside. At u = 0.5 that is (1-0.25)² = 0.5625.
        assert_eq!(RobustLoss::Tukey.weight(0.0), 1.0);
        assert!((RobustLoss::Tukey.weight(0.5) - 0.5625).abs() < 1e-12);
        assert_eq!(RobustLoss::Tukey.weight(1.0), 0.0);
        assert_eq!(RobustLoss::Tukey.weight(1.0001), 0.0);
        assert_eq!(RobustLoss::Tukey.weight(-3.0), 0.0);

        assert_eq!(RobustLoss::default(), RobustLoss::Tukey);
        assert_eq!(RobustLoss::Tukey.conventional_tuning(), 4.685);
        assert_eq!(RobustLoss::Huber.conventional_tuning(), 1.345);
        assert!(RobustFitParams::default().tuning.is_none(), "the default defers to the loss");
    }

    /// A clean series must come back clean: nothing flagged, and the field essentially unmoved
    /// from the ordinary weighted fit.
    #[test]
    fn a_clean_series_is_not_flagged_and_is_barely_touched() {
        let (phases, mags, tes, truth, mask) = echo_series(4000, 0.02);
        let p = RobustFitParams::default();
        let lin = multi_echo_linear_fit(&phases, &mags, &tes, &mask, true);
        let rob = multi_echo_robust_fit(&phases, &mags, &tes, &mask, &p);

        println!(
            "clean: downweighted {:?} flagged {:?}",
            rob.quality
                .downweighted_fraction
                .iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>(),
            rob.quality.flagged
        );
        assert!(
            rob.quality.flagged.is_empty(),
            "a clean series must not flag anything, got {:?}",
            rob.quality.flagged
        );
        let (e_lin, e_rob) = (
            slope_err(&lin.field, &truth, &mask),
            slope_err(&rob.fit.field, &truth, &mask),
        );
        println!("clean slope error: linear {e_lin:.4} robust {e_rob:.4} rad/s");
        assert!(
            e_rob < 2.0 * e_lin.max(1e-6),
            "robust fit should not materially damage a clean series: {e_rob} vs {e_lin}"
        );
        assert_eq!(rob.quality.len(), 4);
        assert!(!rob.quality.is_empty());
    }

    /// Corrupt one echo over part of the volume, the way motion or a spin-history dropout
    /// does: a contiguous block of voxels gets a large phase error and a loss of signal.
    fn corrupt_block(
        phases: &mut [Vec<f64>],
        mags: &mut [Vec<f64>],
        echo: usize,
        frac: f64,
        mag_scale: f64,
        amplitude: f64,
    ) {
        let n = phases[echo].len();
        let hi = ((n as f64) * frac) as usize;
        let mut seed = 0x9E37_79B9u32;
        for v in 0..hi {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (seed >> 8) as f64 / ((1u32 << 24) as f64) - 0.5;
            phases[echo][v] += amplitude * r;
            mags[echo][v] *= mag_scale;
        }
    }

    /// One echo corrupted over part of the volume: the detector names it, and the fit stops it
    /// dragging the slope.
    ///
    /// The corruption is deliberately *spatially structured* rather than a uniform offset,
    /// because that is what motion produces and what this is for — see
    /// `a_spatially_uniform_offset_is_not_what_this_detects` for the other case and why it is
    /// out of scope.
    #[test]
    fn a_corrupted_echo_is_flagged_and_its_influence_removed() {
        let (mut phases, mut mags, tes, truth, mask) = echo_series(4000, 0.02);
        const BAD: usize = 2;
        const AMP: f64 = 0.8;
        corrupt_block(&mut phases, &mut mags, BAD, 0.35, 0.8, AMP);

        let lin = multi_echo_linear_fit(&phases, &mags, &tes, &mask, true);
        let rob = multi_echo_robust_fit(&phases, &mags, &tes, &mask, &RobustFitParams::default());

        println!(
            "corrupted: outlier score {:?} downweighted {:?} flagged {:?}",
            rob.quality.outlier_score.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>(),
            rob.quality
                .downweighted_fraction
                .iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>(),
            rob.quality.flagged
        );
        assert_eq!(rob.quality.flagged, vec![BAD], "exactly the corrupted echo");
        assert_eq!(rob.quality.worst().map(|(e, _)| e), Some(BAD));

        // The score separates it from the best-fitting echo by a wide margin, which is the
        // quantity flagging is decided on.
        let best = rob.quality.outlier_score.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            rob.quality.outlier_score[BAD] > 5.0 * best,
            "the corrupted echo's score {} should tower over the best echo's {best}",
            rob.quality.outlier_score[BAD]
        );

        let (e_lin, e_rob) = (
            slope_err(&lin.field, &truth, &mask),
            slope_err(&rob.fit.field, &truth, &mask),
        );
        println!("corrupted slope error: linear {e_lin:.4} robust {e_rob:.4} rad/s");
        // A real improvement, but a modest one, and deliberately asserted as such. How much the
        // weighting can recover depends on the regime: here the corrupted echo keeps most of its
        // magnitude, so it still pulls the per-voxel fit and the degeneracy guard often restores
        // it. Swept over corruption amplitude on this phantom the gain runs 10% / 9% / 6% / 0.7%
        // at 0.5 / 0.8 / 1.5 / 4.0 rad — *detection* holds at every one of those, correction
        // fades as the corruption gets extreme enough to pull the fit at the same voxel. On real
        // data, where a dropout costs magnitude as well as phase and the bad echo therefore
        // carries little weight to begin with, the same code takes the field error from 0.042 to
        // 0.027. The integration test measures that; this one pins the direction and the
        // detection.
        assert!(
            e_rob < 0.95 * e_lin,
            "the robust fit has to improve the slope: {e_rob} vs linear {e_lin}"
        );
    }

    /// Too few echoes to have an opinion: pass the ordinary fit straight through rather than
    /// inventing weights from a fit with no spare degrees of freedom.
    #[test]
    fn a_short_series_falls_back_instead_of_guessing() {
        let (phases, mags, tes, _, mask) = echo_series(500, 0.02);
        // Three echoes with an intercept is two parameters and one spare degree of freedom —
        // below the four this needs.
        let (p3, m3, t3) = (&phases[..3], &mags[..3], &tes[..3]);
        let lin = multi_echo_linear_fit(p3, m3, t3, &mask, true);
        let rob = multi_echo_robust_fit(p3, m3, t3, &mask, &RobustFitParams::default());

        assert_eq!(rob.fit.field, lin.field, "field must be the ordinary fit, untouched");
        assert!(rob.quality.flagged.is_empty());
        assert!(rob.quality.downweighted_fraction.iter().all(|&f| f == 0.0));
        assert!(rob.quality.median_weight.iter().all(|&w| w == 1.0));
        assert!(rob.robust_weights.iter().all(|w| w.iter().all(|&x| x == 1.0)));
        assert_eq!(rob.quality.len(), 3);

        // Without an intercept the model is one parameter, so three echoes *is* enough and the
        // same data now gets the full treatment.
        let rob_no_offset = multi_echo_robust_fit(
            p3,
            m3,
            t3,
            &mask,
            &RobustFitParams { estimate_offset: false, ..Default::default() },
        );
        assert!(
            rob_no_offset.robust_weights.iter().any(|w| w.iter().any(|&x| x != 1.0)),
            "three echoes and one parameter is enough to reweight"
        );
    }

    /// The degeneracy guard: a rejecting loss must never leave a voxel with fewer surviving
    /// echoes than the model has parameters plus one.
    ///
    /// Two echoes of four are corrupted in opposite directions, which is the case that tempts
    /// Tukey to throw both away and fit a slope through the remaining two points — an exact fit
    /// with an unconstrained slope. The guard restores plain magnitude weighting there instead.
    #[test]
    fn the_degeneracy_guard_keeps_the_fit_determined() {
        let (mut phases, mags, tes, truth, mask) = echo_series(4000, 0.02);
        for v in 0..phases[0].len() {
            phases[1][v] += 6.0;
            phases[2][v] -= 6.0;
        }
        let rob = multi_echo_robust_fit(
            &phases,
            &mags,
            &tes,
            &mask,
            &RobustFitParams { loss: RobustLoss::Tukey, ..Default::default() },
        );

        // At every voxel, at least three echoes must still carry weight (two parameters + 1).
        let mut worst_surviving = usize::MAX;
        for v in 0..mask.len() {
            let surviving = (0..4).filter(|&e| rob.robust_weights[e][v] > 1e-3).count();
            worst_surviving = worst_surviving.min(surviving);
        }
        println!("fewest surviving echoes at any voxel: {worst_surviving}");
        assert!(
            worst_surviving >= 3,
            "the guard must keep at least n_params+1 echoes everywhere, found {worst_surviving}"
        );

        // And the slope stays finite and sane rather than exploding through two points.
        let e_rob = slope_err(&rob.fit.field, &truth, &mask);
        println!("slope error with two echoes corrupted: {e_rob:.4} rad/s");
        assert!(
            rob.fit.field.iter().all(|f| f.is_finite()),
            "an under-determined fit would produce non-finite slopes"
        );
        assert!(e_rob < 200.0, "slope error {e_rob} rad/s suggests the fit went unconstrained");
    }

    /// A perfect fit has no scale to measure against; the weights must stay at 1 rather than
    /// dividing by zero and rejecting everything.
    #[test]
    fn a_perfect_fit_does_not_divide_by_zero() {
        let (phases, mags, tes, truth, mask) = echo_series(500, 0.0);
        let rob = multi_echo_robust_fit(&phases, &mags, &tes, &mask, &RobustFitParams::default());
        assert!(
            rob.robust_weights.iter().all(|w| w.iter().all(|&x| x == 1.0)),
            "noiseless data has no outliers, so nothing should be downweighted"
        );
        assert!(rob.quality.flagged.is_empty());
        assert!(
            slope_err(&rob.fit.field, &truth, &mask) < 1e-9,
            "a noiseless linear series must be recovered exactly"
        );
    }

    /// Flagging is relative to the series' own median, so it does not depend on an absolute
    /// downweighting rate that moves with SNR.
    #[test]
    fn flagging_is_relative_to_the_series() {
        let (mut phases, mut mags, tes, _, mask) = echo_series(4000, 0.02);
        corrupt_block(&mut phases, &mut mags, 2, 0.35, 0.8, 4.0);
        // A ratio high enough that nothing can reach it proves the ratio is what decides.
        let strict = multi_echo_robust_fit(
            &phases,
            &mags,
            &tes,
            &mask,
            &RobustFitParams { flag_ratio: 1e6, ..Default::default() },
        );
        assert!(strict.quality.flagged.is_empty(), "an unreachable ratio must flag nothing");

        let normal =
            multi_echo_robust_fit(&phases, &mags, &tes, &mask, &RobustFitParams::default());
        assert_eq!(normal.quality.flagged, vec![2], "the defaults do flag it");
    }

    /// A phase offset applied to one echo at *every* voxel is detected too — the final fit
    /// carries so little of the rejected echo that its residual is essentially the whole offset.
    #[test]
    fn a_whole_volume_offset_is_detected() {
        let (mut phases, mags, tes, _, mask) = echo_series(4000, 0.02);
        for v in 0..phases[2].len() {
            phases[2][v] += 3.0;
        }
        let rob = multi_echo_robust_fit(&phases, &mags, &tes, &mask, &RobustFitParams::default());
        println!(
            "whole-volume offset: residual (rad) {:?} flagged {:?}",
            rob.quality
                .median_abs_residual_rad
                .iter()
                .map(|x| format!("{x:.2}"))
                .collect::<Vec<_>>(),
            rob.quality.flagged
        );
        assert_eq!(rob.quality.flagged, vec![2]);
        // The residual on the rejected echo should be close to the offset itself, which is what
        // "the fit no longer uses it" means in practice.
        assert!(
            (rob.quality.median_abs_residual_rad[2] - 3.0).abs() < 0.3,
            "expected the rejected echo's residual to be the ~3 rad offset, got {}",
            rob.quality.median_abs_residual_rad[2]
        );
    }

    /// A known false positive, pinned so it is recorded rather than rediscovered: a series in
    /// which one echo carries almost no signal gets another echo flagged, on data with nothing
    /// wrong with it.
    ///
    /// The cause is structural rather than a threshold being wrong. With one of four echoes
    /// effectively absent the fit has three points and two parameters, and in a three-point
    /// linear fit the *middle* point carries the leverage and therefore the residual — so the
    /// middle echo scores an order of magnitude above its neighbours with no corruption
    /// anywhere. Measured: magnitudes scaled by 1e-4 on the first echo gives scores
    /// 0.0002 / 0.056 / 1.171 / 0.056.
    ///
    /// Two fixes were tried and neither works. Flooring the flagging reference at the robust
    /// scale does not help, because the scale is well below the spread. Taking the reference
    /// from the median rather than the minimum does not either: it suppresses this case and the
    /// genuine 12% dropout along with it. The honest position is that this function wants
    /// `n_params + 2` echoes *carrying signal*, not merely present, and that it cannot tell the
    /// difference — so a series with a dead echo needs that echo dropped by the caller before
    /// this is believed.
    #[test]
    fn a_dead_echo_causes_a_known_false_positive() {
        let (phases, mut mags, tes, _, mask) = echo_series(4000, 0.02);
        for m in mags[0].iter_mut() {
            *m *= 1e-4;
        }
        let rob = multi_echo_robust_fit(&phases, &mags, &tes, &mask, &RobustFitParams::default());
        println!(
            "dead echo on a clean series: scores {:?} flagged {:?}",
            rob.quality.outlier_score.iter().map(|x| format!("{x:.5}")).collect::<Vec<_>>(),
            rob.quality.flagged
        );
        assert_eq!(
            rob.quality.flagged,
            vec![2],
            "documented false positive. If this changes, the behaviour has moved — update the \
             limitation in `multi_echo_robust_fit`'s docs rather than the assertion"
        );
        // And the series really is clean: drop the dead echo and nothing is flagged.
        let kept: Vec<Vec<f64>> = phases[1..].to_vec();
        let kept_mags: Vec<Vec<f64>> = mags[1..].to_vec();
        let three = multi_echo_robust_fit(
            &kept, &kept_mags, &tes[1..], &mask, &RobustFitParams::default(),
        );
        assert!(
            three.quality.flagged.is_empty(),
            "with the dead echo removed the same data must be clean, got {:?}",
            three.quality.flagged
        );
    }

    /// A mask that selects nothing must not read as a clean series.
    ///
    /// Every statistic here is taken over the mask, so an empty one produces a flawless report:
    /// nothing flagged, nothing downweighted, every score zero. That is exactly what a failed
    /// brain extraction upstream yields, and the report alone cannot tell it from good data —
    /// a mechanism that goes quiet precisely when it can no longer speak.
    /// [`EchoQuality::voxels_examined`] is what makes the two distinguishable, so it is checked
    /// here rather than left to a caller who reads the docs.
    #[test]
    fn an_empty_mask_does_not_read_as_a_clean_series() {
        let (phases, mags, tes, _, _) = echo_series(500, 0.02);
        let empty = vec![0u8; 500];
        let rob = multi_echo_robust_fit(&phases, &mags, &tes, &empty, &RobustFitParams::default());

        // The report really does look perfect, which is the point.
        assert!(rob.quality.flagged.is_empty());
        assert!(rob.quality.outlier_score.iter().all(|&x| x == 0.0));
        assert!(rob.quality.downweighted_fraction.iter().all(|&x| x == 0.0));
        // And this is the only thing that says so.
        assert_eq!(
            rob.quality.voxels_examined, 0,
            "an empty mask must report that nothing was examined"
        );

        // A real mask reports a real count, so the field is not vacuously zero.
        let full = vec![1u8; 500];
        let ok = multi_echo_robust_fit(&phases, &mags, &tes, &full, &RobustFitParams::default());
        assert_eq!(ok.quality.voxels_examined, 500);

        // And a *partial* mask reports its population, not the volume it sits in. Without this
        // the only thing standing between `count()` and `len()` is the empty case above, which
        // is one assertion deep: an all-ones mask cannot tell the two apart, because for it they
        // are the same number.
        let mut partial = vec![0u8; 500];
        partial[..300].fill(1);
        let some = multi_echo_robust_fit(
            &phases, &mags, &tes, &partial, &RobustFitParams::default(),
        );
        assert_eq!(some.quality.voxels_examined, 300);

        // The short-series fallback reports it the same way — and on the partial mask, so this
        // pins its population too rather than a number that happens to match the volume.
        let short = multi_echo_robust_fit(
            &phases[..3], &mags[..3], &tes[..3], &partial, &RobustFitParams::default(),
        );
        assert_eq!(short.quality.voxels_examined, 300);
    }

    /// More echoes make this work better, and every other test here runs at the minimum.
    ///
    /// Four echoes is the fewest `multi_echo_robust_fit` accepts with an intercept, so every
    /// other test in this module sits exactly on its boundary — and a reader could reasonably
    /// take the limitations they measure for properties of the method rather than of that
    /// boundary. They are substantially the latter. Same corruption, same TE spacing, more
    /// echoes:
    ///
    /// | echoes | clean-series spread | corrupted spread | slope error vs the plain fit |
    /// |---|---|---|---|
    /// | 4 | 1.88 | 10.4 | −9% |
    /// | 6 | 1.34 | 17.5 | −28% |
    /// | 8 | 1.25 | 13.5 | −23% |
    ///
    /// Both halves improve: the clean spread tightens, so there is more headroom under the
    /// flagging threshold, and the correction roughly triples once there is a spare degree of
    /// freedom to lose.
    #[test]
    fn more_echoes_work_better_than_the_four_every_other_test_uses() {
        let fit_at = |n_echo: usize| -> (f64, f64, f64, Vec<usize>) {
            let tes: Vec<f64> = (0..n_echo).map(|e| 0.004 + 0.008 * e as f64).collect();
            let n = 4000;
            let mut seed = 0x1234_5678u32;
            let mut rnd = move || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f64 / ((1u32 << 24) as f64) - 0.5
            };
            let slope: Vec<f64> =
                (0..n).map(|v| 60.0 + 40.0 * ((v as f64) * 0.013).sin()).collect();
            let icpt: Vec<f64> = (0..n).map(|v| 0.3 * ((v as f64) * 0.07).cos()).collect();
            let prof: Vec<f64> = (0..n)
                .map(|v| 20.0 + 180.0 * (0.5 + 0.5 * ((v as f64) * 0.0031).sin()))
                .collect();
            let (mut ph, mut mg) = (Vec::new(), Vec::new());
            for &te in &tes {
                let d = (-te / 0.030_f64).exp();
                let m: Vec<f64> = (0..n).map(|v| d * prof[v]).collect();
                ph.push(
                    (0..n)
                        .map(|v| icpt[v] + slope[v] * te + 0.02 * rnd() * 100.0 / m[v])
                        .collect::<Vec<f64>>(),
                );
                mg.push(m);
            }
            let mask = vec![1u8; n];
            let p = RobustFitParams::default();
            let clean = multi_echo_robust_fit(&ph, &mg, &tes, &mask, &p);
            let spread = |q: &EchoQuality| {
                let lo = q.outlier_score.iter().copied().fold(f64::INFINITY, f64::min);
                q.outlier_score.iter().copied().fold(0.0f64, f64::max) / lo.max(1e-30)
            };
            let clean_spread = spread(&clean.quality);
            assert!(
                clean.quality.flagged.is_empty(),
                "{n_echo} echoes: a clean series must not be flagged"
            );

            let bad = n_echo / 2;
            let mut s2 = 0x9E37_79B9u32;
            for v in 0..(n * 35 / 100) {
                s2 = s2.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let r = (s2 >> 8) as f64 / ((1u32 << 24) as f64) - 0.5;
                ph[bad][v] += 0.8 * r;
                mg[bad][v] *= 0.8;
            }
            let lin = multi_echo_linear_fit(&ph, &mg, &tes, &mask, true);
            let rob = multi_echo_robust_fit(&ph, &mg, &tes, &mask, &p);
            let err = |f: &[f64]| -> f64 {
                (0..n).map(|v| (f[v] - slope[v]).abs()).sum::<f64>() / n as f64
            };
            let gain = (err(&lin.field) - err(&rob.fit.field)) / err(&lin.field);
            (clean_spread, spread(&rob.quality), gain, rob.quality.flagged.clone())
        };

        let (c4, d4, g4, f4) = fit_at(4);
        let (c6, d6, g6, f6) = fit_at(6);
        println!(
            "4 echoes: clean spread {c4:.2}, corrupted {d4:.1}, gain {:+.0}%, flagged {f4:?}\n\
             6 echoes: clean spread {c6:.2}, corrupted {d6:.1}, gain {:+.0}%, flagged {f6:?}",
            100.0 * g4,
            100.0 * g6
        );
        assert_eq!(f4, vec![2], "4 echoes: the corrupted one");
        assert_eq!(f6, vec![3], "6 echoes: the corrupted one");
        assert!(c6 < c4, "more echoes should tighten the clean spread: {c6} vs {c4}");
        assert!(d6 > d4, "and widen the corrupted one: {d6} vs {d4}");
        assert!(
            g6 > 2.0 * g4,
            "the correction should improve substantially past the four-echo boundary: \
             {:.1}% against {:.1}%",
            100.0 * g6,
            100.0 * g4
        );
    }

    /// The documented detection floor: corruption confined to a small share of the volume    /// The documented detection floor: corruption confined to a small share of the volume is not
    /// flagged, because the score is a high quantile over the mask.
    ///
    /// Pinned so the limitation is recorded rather than rediscovered. If this starts failing the
    /// detector has genuinely improved — update the "What it does not detect" docs rather than
    /// the assertion.
    #[test]
    fn corruption_over_a_small_share_of_the_volume_is_below_the_floor() {
        let (mut phases, mut mags, tes, _, mask) = echo_series(4000, 0.02);
        corrupt_block(&mut phases, &mut mags, 2, 0.04, 0.8, 4.0);
        let rob = multi_echo_robust_fit(&phases, &mags, &tes, &mask, &RobustFitParams::default());
        println!(
            "4% of the volume corrupted: downweighted {:?} flagged {:?}",
            rob.quality
                .downweighted_fraction
                .iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>(),
            rob.quality.flagged
        );
        assert!(
            rob.quality.flagged.is_empty(),
            "documented floor: 4% extent is below the reporting threshold, got {:?}",
            rob.quality.flagged
        );
        // It is still the worst-scoring echo — the information is there, it just does not clear
        // the bar for calling the whole echo corrupted.
        assert_eq!(rob.quality.worst().map(|(e, _)| e), Some(2));
    }

}
