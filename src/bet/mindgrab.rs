//! MindGrab deep-learning brain extraction (`onnx` feature).
//!
//! MindGrab is a 146 k-parameter MeshNet — 25 dilated 3×3×3 convolutions (15 channels,
//! dilations 16-8-4-2-1 five times over, each followed by instance normalisation and GELU) and a
//! 1×1×1 two-class head — trained only on synthetic, modality-agnostic data, so it skull-strips
//! head images of any contrast. This module ports the pipeline brainchop-cli runs around the
//! network (`mindgrab.onnx`, see [`crate::models`]) for `brainchop --skull-strip`:
//!
//! 1. conform the image as niimath's `-conform` does (a port of FastSurfer's `conform.py`):
//!    scale intensities to 0–255 over the robust range (0 to the 98th percentile of the
//!    histogram), then reslice trilinearly to a 256³, 1 mm, LIA grid centred on the image, and
//!    round to `u8`;
//! 2. normalise to the unit interval between the 2nd and 98th percentiles, clipping outside;
//! 3. run the network on the whole 256³ volume (optionally also on its left–right mirror,
//!    summing the logits, as brainchop's `--tta` does);
//! 4. take the argmax, keep the largest 26-connected component (niimath `-bwlabel 26`);
//! 5. reslice the mask back onto the input grid with nearest neighbour (niimath `-reslice_nn`).
//!
//! The conform step needs the image's voxel→world affine: the network expects its input in a
//! fixed anatomical orientation, and that is the only way to find it. Oblique acquisitions are
//! resliced, not just permuted, as niimath does.
//!
//! Instance normalisation runs over the whole volume, so the network cannot be tiled: one pass
//! holds a few 15-channel 256³ activations (≈1 GB each in `f32`).
//!
//! # Instance-norm statistics (why the graph is restated)
//!
//! Each block normalises every channel by its mean and variance over all 256³ = 16.8 M voxels
//! (`ReduceMean` over axes 2–4 in `mindgrab.onnx`). tract sums such a reduction in `f32` along
//! one long lane (a handful of running accumulators, each over millions of voxels; consecutive
//! reductions, and reductions split by reshapes, are merged back into that one lane), and once a
//! running sum is large the small terms lose most of their bits. On the KKI s002001
//! bridge-run1 head (QSM-CI's MindGrab pair) the first block's per-channel variances came out
//! up to 2.2 % off and its means 0.11 % off, against `f64`. Over 25 blocks that moved the
//! logit margin (brain − background) by up to 1.28 (mean 0.035), and 533 conformed voxels
//! whose `f64` margin was within 0.90 of zero took the other class: the 517 voxels by which the
//! port's mask differed from brainchop-cli's after the reslice. brainchop-cli (tinygrad) is
//! within 1e-4 of the `f64` margins everywhere, with no voxel of another class: its result is
//! the network's, and the port's was tract's rounding. Measured 2026-11-03, the network
//! evaluated in `f64` (numpy) from the same weights and input.
//!
//! [`mindgrab`] therefore loads the graph with every such `ReduceMean` restated as an
//! `AveragePool` of 16³ windows (stride 16) followed by the `ReduceMean` of the 16³ window means
//! ([`pool_instance_norm_means`]). The windows tile the 256³ cube exactly, so the mean of the
//! window means is the same mean; each sum now runs over 4 096 terms, which tract does not
//! merge with the reduction after it. The variances then agree with `f64` to 6e-6, the margins
//! to 5e-4, and the mask is brainchop-cli's to the voxel (0 of 16.8 M conformed voxels, 0 of
//! 8.4 M on the input grid). Same runtime and peak memory. The hosted weights are unchanged,
//! so the edit is made on the parsed protobuf at load time (`OnnxModel::load_edited`).
//!
//! # Normalisation arithmetic
//!
//! brainchop's `qnormalize` works in `f32`: numpy's quantiles of the `f32` volume are `f32`,
//! and `(v − q_low) / (q_high − q_low + 1e-3)` is evaluated in `f32`. [`normalize`] does the
//! same (quantiles in `f64`, rounded to `f32`). In `f64` throughout, 1.28 M of the 16.8 M inputs
//! were one `f32` ulp off brainchop's, which changed no voxel of the mask; in `f32` the
//! network input is brainchop's bit for bit.
//!
//! # Reference pipeline
//!
//! - **Contrast and resolution.** Any: the image is conformed to 256³ at 1 mm whatever its
//!   resolution, and the network was trained on synthetic data of random contrast. QSM.rs has
//!   no Dice against a reference brain mask on GRE recorded.
//! - **Orientation.** Needs the voxel→world affine (`ScanMetadata::affine` in the pipeline,
//!   which refuses to run MindGrab without it); a wrong affine gives the network a wrongly
//!   oriented head.
//! - **Defaults.** brainchop `--skull-strip` without `--tta`; [`MindGrabParams::default`]
//!   matches.
//! - **Network head.** The trained head bias (`[+1.525, −1.526]`) is kept, as brainchop's web app
//!   keeps it. brainchop-cli dropped it before neuroneural/brainchop-cli#60 (merged 2026-10-19,
//!   reported in neuroneural/brainchop-cli#59), which moved every logit pair by 3.05 towards brain;
//!   from 31150c3 (that merge) on it applies the bias, and that is the version the agreement in
//!   *Instance-norm statistics* was measured against. Older brainchop-cli masks are not the trained
//!   network's.
//! - **WASM.** The network always runs on the whole 256³ grid ([`CONFORM_DIM`]) and cannot be
//!   tiled. Its registry figures (`models::registry`, `mem(…, 363_000_000, 311)` for WASM) give
//!   `find_model("mindgrab").peak_bytes([256; 3], Heap::Wasm32)` = 363 MB + 311 B × 256³ ≈
//!   5.58 GB, above the 4 GiB a `wasm32` heap can hold (natively ≈7.3 GB measured at 256³,
//!   `models::memory_calibration`). MindGrab therefore does not run in a 32-bit WASM host.
//!
//! Reference:
//! Fani, A., Masoud, M., Rorden, C., Plis, S. (2025). "MindGrab for BrainChop: Fast and
//! Accurate Skull Stripping for Command Line and Browser." arXiv:2506.11860.
//! https://doi.org/10.48550/arXiv.2506.11860
//!
//! Reference implementation: https://github.com/neuroneural/brainchop-cli (MIT; archived,
//! development continues in neuroneural/brainchop-core), with niimath
//! (https://github.com/rordenlab/niimath, BSD-2-Clause) for conform, labelling and reslicing.
//!
//! # Pipeline rules
//!
//! The facts above that a configuration can depart from are published as rules in
//! [`crate::pipeline::rules::RULES`] (each with its strength, basis, reason and source): `mindgrab.wasm-heap`.

// The pre/post-processing is plain Rust; only inference needs `onnx`.
#![cfg_attr(not(feature = "onnx"), allow(dead_code))]

#[cfg(feature = "onnx")]
use crate::grid::Grid;
#[cfg(feature = "onnx")]
use crate::models::onnx::{OnnxError, OnnxModel, Tensor};
#[cfg(feature = "onnx")]
use crate::utils::connected::{largest_component, Connectivity};

/// Side of the conformed cube, in voxels (1 mm each).
pub const CONFORM_DIM: usize = 256;

/// Upper fraction of the histogram kept when scaling to `u8` (niimath `-conform`; FreeSurfer's
/// `mri_convert` uses 0.999).
const CONFORM_F_HIGH: f64 = 0.98;

/// MindGrab inference parameters.
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Debug, PartialEq, Default)]
pub struct MindGrabParams {
    /// Left–right flip test-time augmentation: also run the mirrored volume and sum the logits
    /// (brainchop's `--tta`). Doubles the run time. Default off, as brainchop runs it.
    pub flip_tta: bool,
}

/// Brain mask via MindGrab.
///
/// * `image` — head image of any contrast (for GRE, a magnitude), column-major `(nx, ny, nz)`.
/// * `affine` — the image's voxel→world affine (row-major 4×4, as in a NIfTI sform/qform).
/// * `model_onnx` — bytes of the exported `mindgrab.onnx` (see [`crate::models`]).
/// * `progress(done, total)` — called after each network evaluation.
///
/// Returns a binary mask (0/1) on the input grid.
#[cfg(feature = "onnx")]
pub fn mindgrab(
    image: &[f64],
    grid: &Grid,
    affine: &[f64; 16],
    model_onnx: &[u8],
    params: &MindGrabParams,
    mut progress: impl FnMut(usize, usize),
) -> Result<Vec<u8>, OnnxError> {
    let (nx, ny, nz) = grid.dims;
    assert_eq!(image.len(), nx * ny * nz, "image length must match grid");
    let conformed = Conformed::new(image, grid.dims, affine)
        .ok_or_else(|| OnnxError::Shape("MindGrab needs a non-singular affine".into()))?;
    let input = normalize(&conformed.data);

    let model = OnnxModel::load_edited(model_onnx, pool_instance_norm_means)?;
    let n = CONFORM_DIM;
    let shape = vec![1, 1, n, n, n];
    let passes = if params.flip_tta { 2 } else { 1 };
    let mut logits = model.run_single(&Tensor::new(shape.clone(), input.clone()))?.data;
    progress(1, passes);
    if params.flip_tta {
        let flipped = model.run_single(&Tensor::new(shape, flip_axis0(&input, 1)))?.data;
        logits.iter_mut().zip(flip_axis0(&flipped, 2)).for_each(|(l, f)| *l += f);
        progress(2, passes);
    }

    let mask = argmax_mask(&logits);
    let mask = largest_component(&mask, (n, n, n), Connectivity::Full);
    Ok(conformed.reslice_back(&mask))
}

/// The input conformed to the 256³ 1 mm LIA grid, plus what is needed to map a mask back.
///
/// The geometry is computed as niimath computes it — `f32` matrices, inverted in `f64` and
/// rounded back to `f32`, applied in `f32` in the same order — so that voxels whose sample point
/// falls on a rounding tie (common: a 0.9375 mm grid against a 1 mm one) land where niimath puts
/// them.
struct Conformed {
    /// Conformed `u8` intensities, column-major `(256, 256, 256)`.
    data: Vec<u8>,
    /// Input dimensions.
    dims: (usize, usize, usize),
    /// Input voxel→world, as `f32`.
    in_affine: M44,
    /// Conformed voxel→world, as `f32`.
    out_affine: M44,
}

impl Conformed {
    /// niimath `-conform`: scale to `u8`'s range, reslice to 256³ 1 mm LIA. `None` if the affine
    /// is singular.
    fn new(image: &[f64], dims: (usize, usize, usize), affine: &[f64; 16]) -> Option<Self> {
        let in_affine: M44 = std::array::from_fn(|r| std::array::from_fn(|c| affine[4 * r + c] as f32));
        let out_affine = conform_affine(dims, &in_affine);
        // conformed voxel → input voxel
        let to_input = vox2vox_inverse(&in_affine, &out_affine)?;
        let scaled = scale_to_u8_range(image);
        let data = reslice_linear(&scaled, dims, &to_input);
        Some(Self { data, dims, in_affine, out_affine })
    }

    /// niimath `-reslice_nn`: nearest-neighbour from the conformed grid back onto the input grid
    /// (rounding half away from zero; 0 outside the conformed cube).
    fn reslice_back(&self, mask: &[u8]) -> Vec<u8> {
        let (nx, ny, nz) = self.dims;
        let n = CONFORM_DIM as i64;
        // input voxel → conformed voxel
        let Some(m) = vox2vox_inverse(&self.out_affine, &self.in_affine) else {
            return vec![0; nx * ny * nz];
        };
        let mut out = vec![0u8; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                let yz = row_yz(&m, y, z);
                for x in 0..nx {
                    let c: [i64; 3] = std::array::from_fn(|r| (x as f32 * m[r][0] + yz[r]).round() as i64);
                    if c.iter().all(|&v| (0..n).contains(&v)) {
                        out[x + nx * (y + ny * z)] = mask[(c[0] + n * (c[1] + n * c[2])) as usize];
                    }
                }
            }
        }
        out
    }
}

/// Row-major 4×4 in `f32`, as niimath's `mat44`.
type M44 = [[f32; 4]; 4];

/// `nifti_mat44_mul`: `f32` products accumulated in `f32`.
fn mul44(a: &M44, b: &M44) -> M44 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut c = 0.0f32;
            for k in 0..4 {
                c += a[i][k] * b[k][j];
            }
            c
        })
    })
}

/// `nifti_mat44_inverse`: the inverse of the affine, computed in `f64` and rounded to `f32`.
/// `None` if singular.
fn inv44(r: &M44) -> Option<M44> {
    let g = |i: usize, j: usize| r[i][j] as f64;
    let (r11, r12, r13, r21, r22, r23, r31, r32, r33) =
        (g(0, 0), g(0, 1), g(0, 2), g(1, 0), g(1, 1), g(1, 2), g(2, 0), g(2, 1), g(2, 2));
    let (v1, v2, v3) = (g(0, 3), g(1, 3), g(2, 3));
    let det = r11 * r22 * r33 - r11 * r32 * r23 - r21 * r12 * r33 + r21 * r32 * r13 + r31 * r12 * r23
        - r31 * r22 * r13;
    if det == 0.0 {
        return None;
    }
    let d = 1.0 / det;
    let f = |v: f64| (d * v) as f32;
    Some([
        [
            f(r22 * r33 - r32 * r23),
            f(-r12 * r33 + r32 * r13),
            f(r12 * r23 - r22 * r13),
            f(-r12 * r23 * v3 + r12 * v2 * r33 + r22 * r13 * v3 - r22 * v1 * r33 - r32 * r13 * v2 + r32 * v1 * r23),
        ],
        [
            f(-r21 * r33 + r31 * r23),
            f(r11 * r33 - r31 * r13),
            f(-r11 * r23 + r21 * r13),
            f(r11 * r23 * v3 - r11 * v2 * r33 - r21 * r13 * v3 + r21 * v1 * r33 + r31 * r13 * v2 - r31 * v1 * r23),
        ],
        [
            f(r21 * r32 - r31 * r22),
            f(-r11 * r32 + r31 * r12),
            f(r11 * r22 - r21 * r12),
            f(-r11 * r22 * v3 + r11 * r32 * v2 + r21 * r12 * v3 - r21 * r32 * v1 - r31 * r12 * v2 + r31 * r22 * v1),
        ],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

/// `nifti_vect44mat44_mul`: `m · (v, 1)` in `f32`.
fn mul_vec(m: &M44, v: [f32; 3]) -> [f32; 4] {
    let v = [v[0], v[1], v[2], 1.0];
    std::array::from_fn(|i| {
        let mut o = 0.0f32;
        for j in 0..4 {
            o += m[i][j] * v[j];
        }
        o
    })
}

/// niimath's `resliceVox2Vox` inverse: destination voxel → source voxel, i.e.
/// `inv(inv(dst) · src)`, for resampling a `src`-grid image onto `dst`. `None` if singular.
fn vox2vox_inverse(src: &M44, dst: &M44) -> Option<M44> {
    inv44(&mul44(&inv44(dst)?, src))
}

/// niimath's per-row partial sums `y·m[r][1] + z·m[r][2] + m[r][3]`, in `f32`.
fn row_yz(m: &M44, y: usize, z: usize) -> [f32; 3] {
    std::array::from_fn(|r| y as f32 * m[r][1] + z as f32 * m[r][2] + m[r][3])
}

/// The conformed grid's voxel→world affine (niimath's `conformVox2Vox` with `toRAS = false`):
/// 1 mm voxels along LIA (+i left, +j inferior, +k anterior), with the cube's centre
/// `(128, 128, 128)` on the world position of the input's voxel `dims / 2`.
fn conform_affine(dims: (usize, usize, usize), affine: &M44) -> M44 {
    let half = [dims.0 as f32 / 2.0, dims.1 as f32 / 2.0, dims.2 as f32 / 2.0];
    let centre = mul_vec(affine, half);
    // rotation rows: x = -i, y = k, z = -j (1 mm, so no scaling)
    let mut out: M44 = [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let n = CONFORM_DIM as f32;
    let vol_centre = mul_vec(&out, [n, n, n]).map(|v| v * 0.5);
    for r in 0..3 {
        out[r][3] = centre[r] - vol_centre[r];
    }
    out
}

/// niimath's `voxelIntensityScale` (FastSurfer `getscale` + `scalecrop`) to `[0, 255]`, with
/// `f_low = 0` and `f_high = 0.98`.
///
/// The robust maximum is read from a 1000-bin histogram: the first bin whose cumulative count
/// reaches all voxels but 2 % of the *non-zero* ones. The minimum is the image minimum (or 0, if
/// fewer than 2 % of voxels are negative). niimath works in `f32`, and so does this.
fn scale_to_u8_range(image: &[f64]) -> Vec<f32> {
    let img: Vec<f32> = image.iter().map(|&v| v as f32).collect();
    let n = img.len();
    let (mut src_min, src_max) = img.iter().fold((img[0], img[0]), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let nz = img.iter().filter(|v| v.abs() >= 1e-15).count();
    let nltz = img.iter().filter(|&&v| v < 0.0).count();
    if src_min < 0.0 && 100.0 * (nltz as f64 / n as f64) < 2.0 {
        src_min = 0.0;
    }

    const BINS: usize = 1000;
    let bin_size = (src_max - src_min) / BINS as f32;
    let mut cs = vec![0usize; BINS];
    for &v in &img {
        // C's (int) cast truncates toward zero; then clamp into range
        let b = ((v - src_min) / bin_size) as i64;
        cs[b.clamp(0, BINS as i64 - 1) as usize] += 1;
    }
    for i in 1..BINS {
        cs[i] += cs[i - 1];
    }
    // f_low = 0: the lower limit is the first bin with a cumulative count >= 0, i.e. bin 0
    let nth = n - ((1.0 - CONFORM_F_HIGH as f32) * nz as f32) as usize;
    let mut idx = 0;
    while idx < BINS - 1 && cs[idx + 1] < nth {
        idx += 1;
    }
    let robust_max = idx as f32 * bin_size + src_min;
    let scale = if src_min != robust_max { 255.0 / (robust_max - src_min) } else { 1.0 };
    img.iter().map(|&v| (scale * (v - src_min)).clamp(0.0, 255.0)).collect()
}

/// niimath's linear `doReslice` onto the 256³ grid, rounded to `u8` (`-odt char`).
///
/// A conformed voxel whose 2×2×2 input neighbourhood is not wholly inside the input keeps the
/// image minimum, as niimath fills it.
fn reslice_linear(img: &[f32], (nx, ny, nz): (usize, usize, usize), m: &M44) -> Vec<u8> {
    let n = CONFORM_DIM;
    let fill = img.iter().copied().fold(f32::INFINITY, f32::min);
    let mut out = vec![fill; n * n * n];
    let (sy, sz) = (nx, nx * ny);
    for z in 0..n {
        for y in 0..n {
            let yz = row_yz(m, y, z);
            for x in 0..n {
                let [ix, iy, iz]: [f32; 3] = std::array::from_fn(|r| x as f32 * m[r][0] + yz[r]);
                let (fx, fy, fz) = (ix.floor(), iy.floor(), iz.floor());
                if fx < 0.0 || fy < 0.0 || fz < 0.0 {
                    continue;
                }
                let (fx, fy, fz) = (fx as usize, fy as usize, fz as usize);
                if fx + 1 >= nx || fy + 1 >= ny || fz + 1 >= nz {
                    continue;
                }
                let (dx, dy, dz) = (ix - fx as f32, iy - fy as f32, iz - fz as f32);
                let (wx0, wy0, wz0) = (1.0 - dx, 1.0 - dy, 1.0 - dz);
                let i000 = fx + fy * sy + fz * sz;
                // same terms, same order as niimath
                let mut v = 0.0f32;
                v += img[i000] * wx0 * wy0 * wz0;
                v += img[i000 + sz] * wx0 * wy0 * dz;
                v += img[i000 + sy] * wx0 * dy * wz0;
                v += img[i000 + sy + sz] * wx0 * dy * dz;
                v += img[i000 + 1] * dx * wy0 * wz0;
                v += img[i000 + 1 + sz] * dx * wy0 * dz;
                v += img[i000 + 1 + sy] * dx * dy * wz0;
                v += img[i000 + 1 + sy + sz] * dx * dy * dz;
                out[x + n * (y + n * z)] = v;
            }
        }
    }
    // C round(): half away from zero; values are already in [0, 255]
    out.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect()
}

/// brainchop's `qnormalize`: map the 2nd..98th percentile (numpy's linear interpolation) to
/// `[0, 1]` and clip. Returns the network input in C order `(x, y, z)` — brainchop feeds the
/// conformed volume to the network as `(x, y, z)`, the transpose of its column-major layout.
fn normalize(data: &[u8]) -> Vec<f32> {
    let mut hist = [0usize; 256];
    data.iter().for_each(|&v| hist[v as usize] += 1);
    // value at a sorted position, from the histogram
    let at = |pos: usize| {
        let mut cum = 0;
        for (v, &c) in hist.iter().enumerate() {
            cum += c;
            if cum > pos {
                return v as f64;
            }
        }
        255.0
    };
    let quantile = |q: f64| {
        let p = q * (data.len() - 1) as f64;
        let (lo, frac) = (p.floor() as usize, p - p.floor());
        let a = at(lo);
        if frac == 0.0 { a } else { a + (at(lo + 1) - a) * frac }
    };
    // numpy's quantiles of an f32 volume are f32, and qnormalize's arithmetic is f32 (see the
    // module docs, *Normalisation arithmetic*).
    let (qlow, qhigh) = (quantile(0.02) as f32, quantile(0.98) as f32);
    let denom = qhigh - qlow + 1e-3f32;
    let lut: Vec<f32> = (0..256).map(|v| ((v as f32 - qlow) / denom).clamp(0.0, 1.0)).collect();

    let n = CONFORM_DIM;
    let mut out = vec![0.0f32; n * n * n];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                out[(x * n + y) * n + z] = lut[data[x + n * (y + n * z)] as usize];
            }
        }
    }
    out
}

/// Side of the `AveragePool` window [`pool_instance_norm_means`] puts in front of each
/// instance-norm mean: it divides [`CONFORM_DIM`], so the windows tile the cube exactly.
const NORM_POOL: usize = 16;

/// Restate every `ReduceMean` over the spatial axes `[2, 3, 4]` (instance normalisation's mean and
/// variance) as an `AveragePool` of [`NORM_POOL`]³ windows, stride [`NORM_POOL`], followed by the
/// same `ReduceMean` over the window means. Mathematically the same mean (equal windows tiling the
/// cube); numerically it keeps tract's `f32` sums short (module docs, *Instance-norm
/// statistics*). Fails if the graph has no such reduction, so a re-exported graph cannot skip it
/// silently.
#[cfg(feature = "onnx")]
fn pool_instance_norm_means(proto: &mut tract_onnx::pb::ModelProto) -> Result<(), OnnxError> {
    use tract_onnx::pb::{attribute_proto::AttributeType, AttributeProto, NodeProto};
    let graph = proto.graph.as_mut().ok_or_else(|| OnnxError::Load("MindGrab: ONNX model has no graph".into()))?;
    let ints = |name: &str| AttributeProto {
        name: name.into(),
        r#type: AttributeType::Ints as i32,
        ints: vec![NORM_POOL as i64; 3],
        ..Default::default()
    };
    let mut rewritten = 0;
    let mut nodes = Vec::with_capacity(graph.node.len() + 64);
    for node in std::mem::take(&mut graph.node) {
        let spatial_mean = node.op_type == "ReduceMean"
            && node.input.len() == 1
            && node.attribute.iter().any(|a| a.name == "axes" && a.ints == [2, 3, 4])
            && node.attribute.iter().all(|a| a.name != "keepdims" || a.i == 1);
        if !spatial_mean {
            nodes.push(node);
            continue;
        }
        let pooled = format!("{}/window_means", node.output[0]);
        nodes.push(NodeProto {
            input: node.input.clone(),
            output: vec![pooled.clone()],
            name: format!("{}/window_means", node.name),
            op_type: "AveragePool".into(),
            attribute: vec![ints("kernel_shape"), ints("strides")],
            ..Default::default()
        });
        nodes.push(NodeProto { input: vec![pooled], ..node });
        rewritten += 1;
    }
    graph.node = nodes;
    if rewritten == 0 {
        return Err(OnnxError::Load("MindGrab: no instance-norm ReduceMean over axes [2, 3, 4] to restate".into()));
    }
    Ok(())
}

/// Two-class logits `(1, 2, x, y, z)` (C order) → column-major mask: class 1 where its logit
/// beats class 0 (ties go to class 0, as an argmax does).
fn argmax_mask(logits: &[f32]) -> Vec<u8> {
    let n = CONFORM_DIM;
    let n3 = n * n * n;
    assert_eq!(logits.len(), 2 * n3, "MindGrab must output two 256³ channels");
    let (bg, fg) = logits.split_at(n3);
    let mut mask = vec![0u8; n3];
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                let i = (x * n + y) * n + z;
                mask[x + n * (y + n * z)] = (fg[i] > bg[i]) as u8;
            }
        }
    }
    mask
}

/// Reverse the first spatial axis of `channels` C-order `(x, y, z)` 256³ volumes (the
/// sagittal flip of brainchop's TTA).
fn flip_axis0(data: &[f32], channels: usize) -> Vec<f32> {
    let n = CONFORM_DIM;
    let plane = n * n;
    let mut out = vec![0.0f32; data.len()];
    for c in 0..channels {
        let base = c * n * plane;
        for x in 0..n {
            let (src, dst) = (base + x * plane, base + (n - 1 - x) * plane);
            out[dst..dst + plane].copy_from_slice(&data[src..src + plane]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rustfmt::skip]
    const RAS_1MM: [f64; 16] = [
        1.0, 0.0, 0.0, -10.0,
        0.0, 1.0, 0.0, -20.0,
        0.0, 0.0, 1.0, -30.0,
        0.0, 0.0, 0.0, 1.0,
    ];

    #[test]
    fn conform_affine_is_lia_centred_on_the_input() {
        let aff: M44 = std::array::from_fn(|r| std::array::from_fn(|c| RAS_1MM[4 * r + c] as f32));
        let a = conform_affine((40, 60, 80), &aff);
        // input voxel dims/2 = (20, 30, 40) sits at world (10, 10, 10)
        assert_eq!(mul_vec(&a, [128.0, 128.0, 128.0])[..3], [10.0, 10.0, 10.0]);
        // +i → left (-x), +j → inferior (-z), +k → anterior (+y)
        assert_eq!([a[0][0], a[1][0], a[2][0]], [-1.0, 0.0, 0.0]);
        assert_eq!([a[0][1], a[1][1], a[2][1]], [0.0, 0.0, -1.0]);
        assert_eq!([a[0][2], a[1][2], a[2][2]], [0.0, 1.0, 0.0]);
    }

    #[test]
    fn mask_round_trips_through_the_conformed_grid() {
        // A 1 mm RAS box resliced into the conformed cube and back lands on the same voxels.
        let dims = (40, 60, 80);
        let n = dims.0 * dims.1 * dims.2;
        let mut img = vec![0.0; n];
        for z in 20..60 {
            for y in 15..45 {
                for x in 10..30 {
                    img[x + dims.0 * (y + dims.1 * z)] = 100.0;
                }
            }
        }
        let c = Conformed::new(&img, dims, &RAS_1MM).unwrap();
        let mask: Vec<u8> = c.data.iter().map(|&v| (v > 127) as u8).collect();
        let back = c.reslice_back(&mask);
        let want: Vec<u8> = img.iter().map(|&v| (v > 50.0) as u8).collect();
        assert_eq!(back, want);
    }

    #[test]
    fn intensity_scaling_maps_robust_range_to_u8() {
        // 98 % of the voxels at 1..=98, a 2 % bright tail: the tail saturates at 255.
        let img: Vec<f64> = (0..10_000).map(|i| if i < 9_800 { (i % 98 + 1) as f64 } else { 1000.0 }).collect();
        let s = scale_to_u8_range(&img);
        assert_eq!(s.iter().cloned().fold(f32::MIN, f32::max), 255.0);
        assert!(s[..9_800].iter().all(|&v| v < 255.0));
        assert_eq!(s.iter().cloned().fold(f32::MAX, f32::min), 0.0);
    }

    #[test]
    fn normalize_matches_numpy_quantiles() {
        // 0..=255 repeated evenly: np.quantile at 0.02 / 0.98 by linear interpolation.
        let n = CONFORM_DIM;
        let data: Vec<u8> = (0..n * n * n).map(|i| (i % 256) as u8).collect();
        let out = normalize(&data);
        // sorted position q*(N-1): value = floor(pos / (N/256)) with linear interpolation
        let total = (n * n * n) as f64;
        let per = total / 256.0;
        let q = |q: f64| {
            let p = q * (total - 1.0);
            let lo = (p.floor() / per).floor();
            let hi = ((p.floor() + 1.0) / per).floor();
            lo + (hi - lo) * (p - p.floor())
        };
        let (ql, qh) = (q(0.02), q(0.98));
        // in f32, as qnormalize computes it
        let (ql, qh) = (ql as f32, qh as f32);
        let want = |v: f64| ((v as f32 - ql) / (qh - ql + 1e-3f32)).clamp(0.0, 1.0);
        // voxel x=200, y=0, z=0 has value 200, lands at C-order index 200 * n * n
        assert_eq!(out[200 * n * n], want(200.0));
        assert_eq!(out[0], 0.0);
        assert_eq!(out[255 * n * n], 1.0);
    }

    #[test]
    fn flip_is_an_involution() {
        let n = CONFORM_DIM;
        let v: Vec<f32> = (0..n * n * n).map(|i| (i % 977) as f32).collect();
        assert_eq!(flip_axis0(&flip_axis0(&v, 1), 1), v);
        assert_eq!(flip_axis0(&v, 1)[0], v[(n - 1) * n * n]);
    }

    /// A one-node graph: the instance-norm mean (`ReduceMean` over axes 2–4, keepdims) of a
    /// `(1, 1, n, n, n)` input.
    #[cfg(feature = "onnx")]
    fn spatial_mean_graph() -> tract_onnx::pb::ModelProto {
        use tract_onnx::pb::*;
        let attr = |name: &str, ints: Vec<i64>, i: i64, t: attribute_proto::AttributeType| AttributeProto {
            name: name.into(),
            r#type: t as i32,
            ints,
            i,
            ..Default::default()
        };
        // an f32 tensor of unknown dims (the run binds the shape)
        let value = |name: &str, rank: usize| ValueInfoProto {
            name: name.into(),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: tensor_proto::DataType::Float as i32,
                    shape: Some(TensorShapeProto {
                        dim: (0..rank)
                            .map(|d| tensor_shape_proto::Dimension {
                                value: Some(tensor_shape_proto::dimension::Value::DimParam(format!("d{d}"))),
                                ..Default::default()
                            })
                            .collect(),
                    }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        };
        ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto { domain: String::new(), version: 17 }],
            graph: Some(GraphProto {
                name: "spatial_mean".into(),
                node: vec![NodeProto {
                    input: vec!["x".into()],
                    output: vec!["m".into()],
                    name: "mean".into(),
                    op_type: "ReduceMean".into(),
                    attribute: vec![
                        attr("axes", vec![2, 3, 4], 0, attribute_proto::AttributeType::Ints),
                        attr("keepdims", vec![], 1, attribute_proto::AttributeType::Int),
                    ],
                    ..Default::default()
                }],
                input: vec![value("x", 5)],
                output: vec![value("m", 5)],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// The restated instance-norm mean is the `f64` mean to `f32` precision on a 256³ volume,
    /// where tract's own `ReduceMean` is not (module docs, *Instance-norm statistics*). The
    /// volume is a head-like layout: a constant background around a varying block, values ~0.1,
    /// as squared deviations are.
    #[test]
    #[cfg(feature = "onnx")]
    fn restated_instance_norm_mean_is_accurate() {
        let n = CONFORM_DIM;
        let x: Vec<f32> = (0..n * n * n)
            .map(|i| {
                let (a, b, c) = (i % n, (i / n) % n, i / (n * n));
                let inside = [a, b, c].iter().all(|&v| (40..216).contains(&v));
                if inside { 0.1 + 0.05 * ((i * 7919 % 1009) as f32 / 1009.0) } else { 0.003 }
            })
            .collect();
        let exact = x.iter().map(|&v| v as f64).sum::<f64>() / x.len() as f64;
        let mean_of = |proto: &tract_onnx::pb::ModelProto| -> f64 {
            let model = OnnxModel::from_proto(proto).unwrap();
            model.run_single(&Tensor::new(vec![1, 1, n, n, n], x.clone())).unwrap().data[0] as f64
        };
        let plain = mean_of(&spatial_mean_graph());
        let mut proto = spatial_mean_graph();
        pool_instance_norm_means(&mut proto).unwrap();
        assert_eq!(proto.graph.as_ref().unwrap().node.len(), 2, "one AveragePool in front of the mean");
        let pooled = mean_of(&proto);
        let (e_plain, e_pooled) = ((plain - exact).abs() / exact, (pooled - exact).abs() / exact);
        eprintln!("relative error of the mean: tract ReduceMean {e_plain:.2e}, restated {e_pooled:.2e}");
        // Measured: 1.4e-2 for tract's ReduceMean, 2.7e-6 restated.
        assert!(e_pooled < 1e-5, "restated mean off by {e_pooled:.2e}");
        // If tract's own reduction became this accurate, the restatement could go.
        assert!(e_plain > 1e-3, "tract's ReduceMean is now accurate ({e_plain:.2e}): restatement unneeded?");
    }

    /// A graph without an instance-norm mean is refused, so a re-export cannot skip the restatement.
    #[test]
    #[cfg(feature = "onnx")]
    fn restatement_refuses_a_graph_without_spatial_means() {
        let mut proto = spatial_mean_graph();
        proto.graph.as_mut().unwrap().node[0].op_type = "ReduceMax".into();
        assert!(pool_instance_norm_means(&mut proto).is_err());
    }

    // ---- parity against brainchop-cli's own pipeline: see tests/models_onnx.rs (mindgrab_*) ----

    /// Minimal little-endian f32 C-order `.npy` reader.
    fn read_npy_f32(path: &str) -> (Vec<usize>, Vec<f32>) {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        assert_eq!(&b[..6], b"\x93NUMPY");
        let (hlen, off) = if b[6] == 1 {
            (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
        };
        let header = std::str::from_utf8(&b[off..off + hlen]).unwrap();
        assert!(header.contains("'<f4'") && header.contains("'fortran_order': False"), "{header}");
        let shape_str = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
        let shape: Vec<usize> = shape_str.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let data = b[off + hlen..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        (shape, data)
    }

    /// Fixture directory plus its `mag.nii`.
    type Ref = (String, crate::io::NiftiData);

    /// `MINDGRAB_REF_DIR` holds the fixtures `scripts/onnx-export/ref_mindgrab.py` writes.
    fn load_ref() -> Option<Ref> {
        let dir = std::env::var("MINDGRAB_REF_DIR").ok()?;
        let nii = crate::io::read_nifti_file(std::path::Path::new(&format!("{dir}/mag.nii"))).unwrap();
        Some((dir, nii))
    }

    fn read_conformed(dir: &str, name: &str) -> Vec<u8> {
        let nii = crate::io::read_nifti_file(std::path::Path::new(&format!("{dir}/{name}"))).unwrap();
        assert_eq!(nii.dims, (CONFORM_DIM, CONFORM_DIM, CONFORM_DIM));
        nii.data.iter().map(|&v| v as u8).collect()
    }

    /// Conform vs niimath `-conform`.
    #[test]
    #[ignore]
    fn conform_matches_niimath() {
        let Some((dir, mag)) = load_ref() else { return eprintln!("MINDGRAB_REF_DIR not set; skipping") };
        let c = Conformed::new(&mag.data, mag.dims, &mag.affine).unwrap();
        let want = read_conformed(&dir, "conformed.nii");
        let diff: Vec<i32> = c.data.iter().zip(&want).map(|(&a, &b)| a as i32 - b as i32).collect();
        let n_diff = diff.iter().filter(|&&d| d != 0).count();
        let max = diff.iter().map(|d| d.abs()).max().unwrap();
        eprintln!("{n_diff} conformed voxels differ, max |d| {max}");
        // the histogram scaling rounds differently at a handful of voxels
        assert!(max <= 1 && n_diff < 100, "{n_diff} voxels differ, max |d| = {max}");
    }

    /// Normalisation of niimath's conformed volume vs brainchop's `qnormalize`.
    #[test]
    #[ignore]
    fn normalization_matches_brainchop() {
        let Some((dir, ..)) = load_ref() else { return eprintln!("MINDGRAB_REF_DIR not set; skipping") };
        let got = normalize(&read_conformed(&dir, "conformed.nii"));
        let (shape, want) = read_npy_f32(&format!("{dir}/ref_input.npy"));
        assert_eq!(shape, vec![1, 1, CONFORM_DIM, CONFORM_DIM, CONFORM_DIM]);
        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-6, "max |d| = {err}");
    }

    /// Argmax + largest component + reslice back, applied to the reference logits, reproduces
    /// brainchop's post-processing (niimath `-bwlabel 26`, `-reslice_nn`) exactly.
    #[test]
    #[ignore]
    #[cfg(feature = "onnx")]
    fn postprocessing_matches_brainchop() {
        let Some((dir, mag)) = load_ref() else { return eprintln!("MINDGRAB_REF_DIR not set; skipping") };
        let (_, logits) = read_npy_f32(&format!("{dir}/ref_logits.npy"));
        let n = CONFORM_DIM;
        let mask = largest_component(&argmax_mask(&logits), (n, n, n), Connectivity::Full);
        let want_c = read_conformed(&dir, "ref_mask_conformed.nii");
        let diff_c = mask.iter().zip(&want_c).filter(|(&m, &w)| (m != 0) != (w != 0)).count();
        eprintln!("{diff_c} conformed voxels differ after the largest component");

        // the reslice itself, on brainchop's own conformed mask
        let c = Conformed::new(&mag.data, mag.dims, &mag.affine).unwrap();
        let back = c.reslice_back(&want_c.iter().map(|&w| (w != 0) as u8).collect::<Vec<_>>());
        let want = crate::io::read_nifti_file(std::path::Path::new(&format!("{dir}/ref_mask.nii.gz"))).unwrap();
        let diff = back.iter().zip(&want.data).filter(|(&m, &w)| (m != 0) != (w > 0.5)).count();
        eprintln!("{diff} native voxels differ from niimath -reslice_nn");
        assert_eq!(diff_c, 0, "largest component: {diff_c} differing voxels");
        assert_eq!(diff, 0, "reslice: {diff} differing voxels");
    }
}
