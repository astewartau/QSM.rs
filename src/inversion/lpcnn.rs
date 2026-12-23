//! LPCNN dipole inversion (`onnx` feature).
//!
//! LPCNN (Lai 2020) solves the dipole deconvolution by unrolling **proximal
//! gradient descent** (`iter_num = 3`): each iteration takes a k-space
//! data-consistency step with the dipole kernel `D`, then applies a learned 3D-CNN
//! proximal operator `gen`. Only `gen` is a network (exported ONNX, a plain
//! conv/BN/ReLU residual stack); the FFT data-consistency, the unroll, the learned
//! step size `alpha`, and the mean/std normalization live here in Rust.
//!
//! Input is the background-removed **local field in ppm** (single orientation). The
//! authors' Hz↔ppm round-trip (`×tesla·γ` then `÷tesla·γ`) cancels, so the field is
//! consumed directly in ppm. Weights are not bundled; the caller passes `lpcnn.onnx`.
//!
//! # Reference pipeline
//!
//! From Lai et al., MICCAI 2020 (arXiv:2008.05024), "Dataset Acquisition and Preprocessing", and
//! `Sulam-Group/LPCNN`:
//!
//! - **Training data:** 7T Philips, 1×1×1 mm, multi-echo GRE (TE1/ΔTE 5/5 or 2/2 ms), 4–5
//!   orientations per subject, COSMOS labels; 64³ patches with a zero-padded full-size dipole.
//! - **Phase processing:** best-path unwrapping, FSL BET, V-SHARP, then averaging of the echoes
//!   with TE between 10 and 30 ms.
//! - **Units:** `LPCNN/inference.py:50` divides the local phase (Hz) by `tesla · γ` (γ =
//!   42.57747892 MHz/T), i.e. the network sees ppm; `--tesla` takes only 3 or 7.
//! - **Resampling:** none in the authors' code; the dipole kernel is built for the input's voxel
//!   size.
//! - **B0 direction:** the data-consistency kernel takes it; the CNN proximal operator does not.
//!   The authors' code runs on the grid it is given. The pipeline runs LPCNN on the scan's own grid
//!   with the scan's B0 direction while B0 is closest to the grid's third axis (`|z| >= |x|` and
//!   `|z| >= |y|`), with no B0-aligned grid (measured below, *On a tilted scan*), and resamples the
//!   scan to axial otherwise
//!   ([`OrientationSupport::ArbitraryWhileClosestToZ`](crate::pipeline::OrientationSupport::ArbitraryWhileClosestToZ)).
//!   With B0 closest to the first or second axis (sagittal or coronal slices) the proximal
//!   operator would see the anatomy turned by about 90° from its training data, which is not
//!   measured.
//!
//! # Agreement with the original
//!
//! `tests/models_onnx/dipole.rs` runs it on a 36×32×28 box of in-vivo data (1 mm, 2.89 T, across
//! the brain's edge) against its original's verified QSM-CI entry, LPCNN dd1ef2b (`lpcnn`)
//! (QSMxT/QSM-CI#316; the fixture is regenerated in Actions by
//! `tests/data/dl_dipole_qsmci_small.py`): NRMSE 3.7e-5 %, max |Δ| 8.5e-8 ppm (measured
//! 2026-10-30): float32 rounding.
//!
//! # On a tilted scan
//!
//! The QSM-CI simulated head (1 mm, B0 along z) resampled onto grids rotated about the first axis
//! by θ, with B0 = (0, sin θ, cos θ) in the metadata, scored in the tilted mask against the tilted
//! χ truth. "Scan grid" runs LPCNN on the tilted grid with the tilted B0 direction. "B0-aligned"
//! resamples to a grid with B0 along its third axis (as
//! [`run_on_network_grid`](crate::utils::run_on_network_grid) does), runs there with B0 =
//! (0, 0, 1), and resamples back. NRMSE (normalised by the truth's range), XSIM, and in brackets
//! the correlation; at 0° there is nothing to resample.
//!
//! | LPCNN | 0° | 5° | 10° | 20° | 30° |
//! |---|---|---|---|---|---|
//! | scan grid, B0 direction | 0.427 %, 0.662 (0.895) | 0.405 %, 0.657 (0.901) | 0.408 %, 0.652 (0.899) | 0.418 %, 0.636 (0.894) | 0.431 %, 0.620 (0.887) |
//! | B0-aligned | | 0.470 %, 0.586 (0.867) | 0.464 %, 0.596 (0.871) | 0.466 %, 0.595 (0.870) | 0.480 %, 0.577 (0.863) |
//!
//! XSIM is higher on the scan grid at every tilt, by 0.04 to 0.07, and NRMSE lower. Measured
//! 2026-12-23 by temporary tests in `tests/dl_models.rs` (QSM.rs PR #534, closed unmerged, commit
//! 4d34f24; CI run 51306627636); [`iqsm_plus`](mod@crate::inversion::iqsm_plus) has the same
//! measurement. Its limits: the B0-aligned arm interpolates once more than a host that resamples
//! the whole scan to axial and keeps the output there; the tilted phantom is itself interpolated,
//! which smooths the input and the truth (so 5° scores better than 0°); one noiseless phantom;
//! tilts only up to 30°, about the first axis. Directions closest to the first or second axis are
//! therefore resampled to axial: they are not measured.
//!
//! # Pipeline rules
//!
//! The facts above that a configuration can depart from are published as rules in
//! [`crate::pipeline::rules::RULES`] (each with its strength, basis, reason and source): `lpcnn.mask-bet`, `lpcnn.bg-vsharp`.

use num_complex::Complex64;

use crate::fft::{fft3d_real, ifft3d_real};
use crate::grid::Grid;
use crate::models::onnx::{OnnxError, OnnxModel, Tensor};

/// Learned data-consistency step size (checkpoint `alpha`, Bmodel).
pub const LPCNN_ALPHA: f64 = 3.718_820_571_899_414;
/// Ground-truth normalization (ppm), baked into the training pipeline.
pub const LPCNN_GT_MEAN: f64 = -0.000_247_246_032_403_825_13;
pub const LPCNN_GT_STD: f64 = 0.028_365_555_003_933_052;
const ITER_NUM: usize = 3;

/// Run LPCNN on a background-removed local field (ppm), column-major `(nx,ny,nz)`.
/// `bdir` is the B0 direction (for the dipole kernel). Returns χ (ppm), masked.
pub fn lpcnn(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &Grid,
    bdir: (f64, f64, f64),
    gen_onnx: &[u8],
) -> Result<Vec<f64>, OnnxError> {
    let (nx, ny, nz) = grid.dims;
    let n = nx * ny * nz;
    assert_eq!(local_field_ppm.len(), n, "field length must match grid");
    assert_eq!(mask.len(), n, "mask length must match grid");

    let model = OnnxModel::load(gen_onnx)?;
    let maskf: Vec<f64> = mask.iter().map(|&m| m as f64).collect();
    let dk = lpcnn_dipole_kernel(grid, bdir);
    let dipole = |v: &[f64]| dipole_apply(v, &dk, grid);

    // x_est = α·D(y)
    let x_est: Vec<f64> = dipole(local_field_ppm).iter().map(|&v| LPCNN_ALPHA * v).collect();

    let mut den = vec![0.0f64; n];
    let mut x_pred = vec![0.0f64; n];
    for i in 0..ITER_NUM {
        // Data-consistency step: pn = α·D(y) at i=0, else den + α·D(y − D(den)).
        let pn: Vec<f64> = if i == 0 {
            x_est.clone()
        } else {
            let dd = dipole(&dipole(&den)); // D²(den)
            (0..n).map(|k| den[k] + x_est[k] - LPCNN_ALPHA * dd[k]).collect()
        };
        // Proximal CNN on the normalized, masked estimate.
        let x_input: Vec<f64> =
            (0..n).map(|k| ((pn[k] - LPCNN_GT_MEAN) / LPCNN_GT_STD) * maskf[k]).collect();
        x_pred = run_gen(&model, &x_input, grid)?;
        den = (0..n)
            .map(|k| (x_pred[k] * LPCNN_GT_STD + LPCNN_GT_MEAN) * maskf[k])
            .collect();
    }
    // Denormalize the final proximal output, masked.
    Ok((0..n)
        .map(|k| (x_pred[k] * LPCNN_GT_STD + LPCNN_GT_MEAN) * maskf[k])
        .collect())
}

/// LPCNN dipole kernel `D = 1/3 − (k·B̂)²/|k|²` with `k` from `fftfreq` (DC at the
/// array corner, `D[0,0,0]=0`) — the convention the model's ortho-FFT expects.
pub(crate) fn lpcnn_dipole_kernel(grid: &Grid, bdir: (f64, f64, f64)) -> Vec<f64> {
    let (nx, ny, nz) = grid.dims;
    let (vx, vy, vz) = grid.voxel_size;
    let (bx, by, bz) = bdir;
    let bn = (bx * bx + by * by + bz * bz).sqrt();
    let (bx, by, bz) = (bx / bn, by / bn, bz / bn);
    let freq = |i: usize, ntot: usize, d: f64| -> f64 {
        let ii = if i < ntot.div_ceil(2) { i as f64 } else { i as f64 - ntot as f64 };
        ii / (ntot as f64 * d)
    };
    let mut k = vec![0.0f64; nx * ny * nz];
    for z in 0..nz {
        let kz = freq(z, nz, vz);
        for y in 0..ny {
            let ky = freq(y, ny, vy);
            for x in 0..nx {
                let kx = freq(x, nx, vx);
                let k2 = kx * kx + ky * ky + kz * kz;
                let kb = kx * bx + ky * by + kz * bz;
                k[x + nx * (y + ny * z)] = if k2 > 0.0 { 1.0 / 3.0 - kb * kb / k2 } else { 0.0 };
            }
        }
    }
    k
}

/// `D(v) = real(ifft3(fft3(v)·dk))` with `dk` in fftfreq (unshifted) layout.
fn dipole_apply(v: &[f64], dk: &[f64], grid: &Grid) -> Vec<f64> {
    let (nx, ny, nz) = grid.dims;
    let mut spec = fft3d_real(v, nx, ny, nz);
    for (s, &d) in spec.iter_mut().zip(dk) {
        *s *= Complex64::new(d, 0.0);
    }
    ifft3d_real(&spec, nx, ny, nz)
}

/// Run the single-in/single-out proximal CNN on a column-major volume.
fn run_gen(model: &OnnxModel, vol: &[f64], grid: &Grid) -> Result<Vec<f64>, OnnxError> {
    let (nx, ny, nz) = grid.dims;
    let mut input = vec![0.0f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                input[(x * ny + y) * nz + z] = vol[x + nx * (y + ny * z)] as f32;
            }
        }
    }
    let out = model.run_single(&Tensor::new(vec![1, 1, nx, ny, nz], input))?;
    let mut v = vec![0.0f64; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                v[x + nx * (y + ny * z)] = out.data[(x * ny + y) * nz + z] as f64;
            }
        }
    }
    Ok(v)
}

/// Memory-bounded LPCNN via whole-algorithm overlap-tiling — the entire unrolled net is run on
/// each patch sub-volume so peak memory is bounded (for the 32-bit WASM heap). LPCNN's k-space
/// data-consistency step is global, so tiling is **strongly off-design** and approximate; for
/// real work run whole-volume (e.g. in QSMxT). See [`crate::inversion::tiled::tiled_volume_algorithm`].
pub fn lpcnn_tiled(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &Grid,
    bdir: (f64, f64, f64),
    gen_onnx: &[u8],
    cfg: &super::tiled::TileConfig,
    progress: impl FnMut(usize, usize),
) -> Result<Vec<f64>, OnnxError> {
    super::tiled::tiled_volume_algorithm(
        local_field_ppm, mask, grid, &super::tiled::tile_cost_of("lpcnn"), cfg,
        |f, m, g| lpcnn(f, m, g, bdir, gen_onnx),
        progress,
    )
}
