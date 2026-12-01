//! FFT wrapper for 3D transforms using rustfft
//!
//! Provides 3D FFT/IFFT operations compatible with NumPy's FFT conventions.
//! Uses Fortran (column-major) order indexing to match NIfTI convention.
//!
//! # Same bits whatever the threading
//!
//! Every 3-D transform here is [`transform_3d`]: three passes of batched 1-D rustfft calls on
//! a fixed set of tasks (row runs, then blocks of [`COL_BLOCK`] columns). With the `parallel`
//! feature the tasks run on rayon threads; without it (WASM hosts) they run in order on one
//! thread. The tasks, and so the rustfft calls, are the same either way, which is what makes
//! the output independent of the build and the thread count, bitwise.
//!
//! It has to be the same *calls*, not only the same transforms: rustfft's output for one
//! transform can depend on where it sits in a batch. On aarch64, rustfft 6.4's NEON f32
//! butterflies hold two complex f32 per vector and, given a batch, compute transforms in pairs
//! (`perform_parallel_fft_contiguous`) with a different operation order from the single
//! transform that ends an odd batch (`perform_fft_contiguous`); e.g. the length-5 butterfly's
//! single form uses fused multiply-adds and the paired form separate multiplies and adds
//! (`src/neon/neon_butterflies.rs`, `NeonF32Butterfly5`). A column transformed alone and the
//! same column transformed as part of a block then differ in the last bits. (x86's AVX f32
//! planner happens not to do this, so the difference showed only on arm64:
//! neurodesk/neurocontainers#3998.)

use num_complex::{Complex, Complex32, Complex64};
use rustfft::{Fft, FftDirection, FftNum, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Whether the public transforms run their tasks on rayon threads.
const THREADED: bool = cfg!(feature = "parallel");

/// Wrapper to send a raw mutable pointer across threads.
/// Stores as usize to avoid auto-trait issues with raw pointers.
/// Safety: caller must guarantee non-overlapping access patterns.
#[derive(Clone, Copy)]
struct SendPtr {
    ptr: usize,
    len: usize,
}
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[allow(clippy::mut_from_ref)]
impl SendPtr {
    fn new<T>(data: &mut [T]) -> Self {
        Self { ptr: data.as_mut_ptr() as usize, len: data.len() }
    }
    // SAFETY: Caller must guarantee non-overlapping access patterns across threads, and `T`
    // must be the element type the pointer was made from.
    // Each (k, i) or (j, i) pair accesses a unique strided column of the 3D array.
    unsafe fn as_slice<T>(&self) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len)
    }
}

/// Runs `task(state, t)` for every `t` in `0..n`: on rayon threads, each with its own `init()`
/// state, when `threaded` and the `parallel` feature is on; otherwise in order on this thread.
fn for_each_task<S>(
    n: usize,
    threaded: bool,
    init: impl Fn() -> S + Send + Sync,
    task: impl Fn(&mut S, usize) + Send + Sync,
) {
    #[cfg(feature = "parallel")]
    if threaded {
        (0..n).into_par_iter().for_each_init(init, task);
        return;
    }
    let _ = threaded;
    let mut state = init();
    for t in 0..n {
        task(&mut state, t);
    }
}

/// Half-open index ranges per axis: a box of a 3-D grid.
pub type Box3 = [std::ops::Range<usize>; 3];

/// Produces the x line of a transform's input that starts at linear index `l` (the slice has
/// length nx), instead of reading it from the data buffer.
pub type RowLoader<'a> = &'a (dyn Fn(usize, &mut [Complex64]) + Sync);

/// Pruning and fused elementwise steps for [`Fft3dWorkspace::fft3d_with`] and
/// [`Fft3dWorkspace::ifft3d_with`]. The default is the plain transform.
#[derive(Clone, Copy, Default)]
pub struct FftOpts<'a> {
    /// The input is treated as zero outside this box (whatever the buffer holds there).
    pub support: Option<&'a Box3>,
    /// Only this box of the output is computed; the buffer is unspecified (finite or not)
    /// elsewhere.
    pub needed: Option<&'a Box3>,
    /// Input lines come from this instead of the buffer (fused into the first pass).
    pub load: Option<RowLoader<'a>>,
    /// The output is multiplied elementwise by this real array (fused into the last pass).
    pub post: Option<&'a [f64]>,
}

/// FFT workspace that caches the plans for reuse
pub struct Fft3dWorkspace {
    nx: usize,
    ny: usize,
    nz: usize,
    n_total: usize,
    // Forward FFT plans
    fft_x: Arc<dyn Fft<f64>>,
    fft_y: Arc<dyn Fft<f64>>,
    fft_z: Arc<dyn Fft<f64>>,
    // Inverse FFT plans
    ifft_x: Arc<dyn Fft<f64>>,
    ifft_y: Arc<dyn Fft<f64>>,
    ifft_z: Arc<dyn Fft<f64>>,
}

impl Fft3dWorkspace {
    /// Create a new FFT workspace for the given dimensions
    pub fn new(nx: usize, ny: usize, nz: usize) -> Self {
        let mut planner = FftPlanner::new();

        let fft_x = planner.plan_fft(nx, FftDirection::Forward);
        let fft_y = planner.plan_fft(ny, FftDirection::Forward);
        let fft_z = planner.plan_fft(nz, FftDirection::Forward);

        let ifft_x = planner.plan_fft(nx, FftDirection::Inverse);
        let ifft_y = planner.plan_fft(ny, FftDirection::Inverse);
        let ifft_z = planner.plan_fft(nz, FftDirection::Inverse);

        Self {
            nx, ny, nz,
            n_total: nx * ny * nz,
            fft_x, fft_y, fft_z,
            ifft_x, ifft_y, ifft_z,
        }
    }

    /// In-place forward 3D FFT.
    ///
    /// Runs on rayon threads under the `parallel` feature, on this thread otherwise; both give
    /// the same bits (see the module docs).
    pub fn fft3d(&mut self, data: &mut [Complex64]) {
        self.transform(data, false, &FftOpts::default(), THREADED);
    }

    /// Forward 3D FFT with pruning and fused elementwise steps (see [`FftOpts`]):
    /// `data ← post ⊙ F(1_support · src)`, computed on `needed`, where `src` is `data` or the
    /// rows `opts.load` produces. Every 1-D transform it does is the same rustfft call on the
    /// same values as [`Self::fft3d`]'s, so the computed entries equal the plain transform of the
    /// masked input followed by the multiplication, bitwise (up to the sign of zeros).
    pub fn fft3d_with(&mut self, data: &mut [Complex64], opts: &FftOpts) {
        self.transform(data, false, opts, THREADED);
    }

    /// Inverse 3D FFT (with normalization) with pruning and fused elementwise steps; see
    /// [`Self::fft3d_with`]. `post` multiplies after the 1/N.
    pub fn ifft3d_with(&mut self, data: &mut [Complex64], opts: &FftOpts) {
        self.transform(data, true, opts, THREADED);
    }

    /// In-place inverse 3D FFT (with normalization); threaded as [`Self::fft3d`].
    pub fn ifft3d(&mut self, data: &mut [Complex64]) {
        self.transform(data, true, &FftOpts::default(), THREADED);
    }

    /// The forward transform on this thread, whatever the features (the tests' reference).
    #[cfg(all(test, feature = "parallel"))]
    fn fft3d_seq(&mut self, data: &mut [Complex64]) {
        self.transform(data, false, &FftOpts::default(), false);
    }

    /// The inverse transform on this thread, whatever the features (the tests' reference).
    #[cfg(all(test, feature = "parallel"))]
    fn ifft3d_seq(&mut self, data: &mut [Complex64]) {
        self.transform(data, true, &FftOpts::default(), false);
    }

    fn transform(&mut self, data: &mut [Complex64], inverse: bool, opts: &FftOpts, threaded: bool) {
        let full: Box3 = [0..self.nx, 0..self.ny, 0..self.nz];
        let (px, py, pz) = if inverse {
            (&self.ifft_x, &self.ifft_y, &self.ifft_z)
        } else {
            (&self.fft_x, &self.fft_y, &self.fft_z)
        };
        let pass = Pass {
            scale: inverse.then_some(self.n_total as f64),
            post: opts.post,
            load: opts.load,
            support: opts.support.unwrap_or(&full).clone(),
            needed: opts.needed.unwrap_or(&full).clone(),
        };
        transform_3d(data, self.nx, self.ny, self.nz, px, py, pz, &pass, threaded);
    }

    /// Apply dipole convolution in-place: out = real(ifft(D * fft(x)))
    /// Uses the provided complex buffer for the transform
    #[inline]
    pub fn apply_dipole_inplace(&mut self, x: &[f64], d_kernel: &[f64], out: &mut [f64], complex_buf: &mut [Complex64]) {
        // Copy real to complex buffer
        for (c, &r) in complex_buf.iter_mut().zip(x.iter()) {
            *c = Complex64::new(r, 0.0);
        }

        self.fft3d(complex_buf);

        // Multiply by kernel
        for (c, &d) in complex_buf.iter_mut().zip(d_kernel.iter()) {
            *c *= d;
        }

        self.ifft3d(complex_buf);

        // Extract real part
        for (o, c) in out.iter_mut().zip(complex_buf.iter()) {
            *o = c.re;
        }
    }
}

/// Index into a 3D array stored in Fortran order (column-major)
/// index = x + y*nx + z*nx*ny
#[inline(always)]
pub fn idx3d(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + j * nx + k * nx * ny
}

// ============================================================================
// F32 (Single Precision) FFT Workspace
// ============================================================================

/// FFT workspace using f32 for better WASM performance
/// Single precision halves memory bandwidth and is faster on most hardware
pub struct Fft3dWorkspaceF32 {
    nx: usize,
    ny: usize,
    nz: usize,
    n_total: usize,
    // Forward FFT plans
    fft_x: Arc<dyn Fft<f32>>,
    fft_y: Arc<dyn Fft<f32>>,
    fft_z: Arc<dyn Fft<f32>>,
    // Inverse FFT plans
    ifft_x: Arc<dyn Fft<f32>>,
    ifft_y: Arc<dyn Fft<f32>>,
    ifft_z: Arc<dyn Fft<f32>>,
}

impl Fft3dWorkspaceF32 {
    /// Create a new f32 FFT workspace for the given dimensions
    pub fn new(nx: usize, ny: usize, nz: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();

        let fft_x = planner.plan_fft(nx, FftDirection::Forward);
        let fft_y = planner.plan_fft(ny, FftDirection::Forward);
        let fft_z = planner.plan_fft(nz, FftDirection::Forward);

        let ifft_x = planner.plan_fft(nx, FftDirection::Inverse);
        let ifft_y = planner.plan_fft(ny, FftDirection::Inverse);
        let ifft_z = planner.plan_fft(nz, FftDirection::Inverse);

        Self {
            nx, ny, nz,
            n_total: nx * ny * nz,
            fft_x, fft_y, fft_z,
            ifft_x, ifft_y, ifft_z,
        }
    }

    /// In-place forward 3D FFT.
    ///
    /// Runs on rayon threads under the `parallel` feature, on this thread otherwise; both give
    /// the same bits (see the module docs).
    pub fn fft3d(&mut self, data: &mut [Complex32]) {
        self.transform(data, false, THREADED);
    }

    /// In-place inverse 3D FFT (with normalization); threaded as [`Self::fft3d`].
    pub fn ifft3d(&mut self, data: &mut [Complex32]) {
        self.transform(data, true, THREADED);
    }

    /// The forward transform on this thread, whatever the features (the tests' reference).
    #[cfg(all(test, feature = "parallel"))]
    fn fft3d_seq(&mut self, data: &mut [Complex32]) {
        self.transform(data, false, false);
    }

    /// The inverse transform on this thread, whatever the features (the tests' reference).
    #[cfg(all(test, feature = "parallel"))]
    fn ifft3d_seq(&mut self, data: &mut [Complex32]) {
        self.transform(data, true, false);
    }

    fn transform(&mut self, data: &mut [Complex32], inverse: bool, threaded: bool) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let full = [0..nx, 0..ny, 0..nz];
        let (px, py, pz) = if inverse {
            (&self.ifft_x, &self.ifft_y, &self.ifft_z)
        } else {
            (&self.fft_x, &self.fft_y, &self.fft_z)
        };
        let pass = Pass { scale: inverse.then_some(self.n_total as f32), post: None, load: None, support: full.clone(), needed: full };
        transform_3d(data, nx, ny, nz, px, py, pz, &pass, threaded);
    }

    /// Apply dipole convolution in-place: out = real(ifft(D * fft(x)))
    ///
    /// Any real kernel works (e.g. D² for D applied twice). The real-to-complex load is fused
    /// into the forward transform's first pass and the kernel multiply into its last; every
    /// value is computed with the same operations as the separate steps, so the output bits are
    /// the same.
    #[inline]
    pub fn apply_dipole_inplace(&mut self, x: &[f32], d_kernel: &[f32], out: &mut [f32], complex_buf: &mut [Complex32]) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let full = [0..nx, 0..ny, 0..nz];
        let load = |l: usize, row: &mut [Complex32]| {
            for (c, &r) in row.iter_mut().zip(&x[l..]) {
                *c = Complex32::new(r, 0.0);
            }
        };
        let fwd = Pass { scale: None, post: Some(d_kernel), load: Some(&load), support: full.clone(), needed: full.clone() };
        transform_3d(complex_buf, nx, ny, nz, &self.fft_x, &self.fft_y, &self.fft_z, &fwd, THREADED);
        let inv = Pass { scale: Some(self.n_total as f32), post: None, load: None, support: full.clone(), needed: full };
        transform_3d(complex_buf, nx, ny, nz, &self.ifft_x, &self.ifft_y, &self.ifft_z, &inv, THREADED);
        #[cfg(feature = "parallel")]
        out.par_iter_mut().zip(complex_buf.par_iter()).for_each(|(o, c)| *o = c.re);
        #[cfg(not(feature = "parallel"))]
        out.iter_mut().zip(complex_buf.iter()).for_each(|(o, c)| *o = c.re);
    }

    /// [`Self::apply_dipole_inplace`] as separate, unfused steps on this thread (the tests'
    /// reference).
    #[cfg(all(test, feature = "parallel"))]
    fn apply_dipole_seq(&mut self, x: &[f32], d_kernel: &[f32], out: &mut [f32], complex_buf: &mut [Complex32]) {
        // Copy real to complex buffer
        for (c, &r) in complex_buf.iter_mut().zip(x.iter()) {
            *c = Complex32::new(r, 0.0);
        }

        self.fft3d_seq(complex_buf);

        // Multiply by kernel
        for (c, &d) in complex_buf.iter_mut().zip(d_kernel.iter()) {
            *c *= d;
        }

        self.ifft3d_seq(complex_buf);

        // Extract real part
        for (o, c) in out.iter_mut().zip(complex_buf.iter()) {
            *o = c.re;
        }
    }
}

/// 3D FFT (in-place, complex-to-complex)
///
/// Transforms data in Fortran order with shape (nx, ny, nz).
/// Matches numpy.fft.fftn behavior.
pub fn fft3d(data: &mut [Complex64], nx: usize, ny: usize, nz: usize) {
    Fft3dWorkspace::new(nx, ny, nz).fft3d(data);
}

/// Columns gathered per strided (y/z) transform in [`transform_3d`]: adjacent x positions, so
/// each gather/scatter touches `COL_BLOCK` contiguous elements (whole cache lines) instead of
/// one, and rustfft runs the block as one batch of `COL_BLOCK` transforms.
const COL_BLOCK: usize = 16;

/// [`RowLoader`] for either precision
type RowLoaderOf<'a, T> = &'a (dyn Fn(usize, &mut [Complex<T>]) + Sync);

/// What a [`transform_3d`] call computes besides the three passes of 1-D transforms.
struct Pass<'a, T: FftNum> {
    /// divide by this in the last pass's write-back (the inverse transform's N)
    scale: Option<T>,
    /// then multiply by this real array
    post: Option<&'a [T]>,
    /// x lines come from this instead of the buffer
    load: Option<RowLoaderOf<'a, T>>,
    /// the input is zero outside this box
    support: Box3,
    /// only this box of the output is needed
    needed: Box3,
}

/// The 3-axis transform behind every workspace method, on rayon threads when `threaded`
/// (see [`for_each_task`]).
///
/// Applies the given per-axis FFT plans in place (x, then y, then z), as a fixed set of tasks
/// that depends only on the grid and the boxes, never on `threaded` or the thread count:
/// - x: runs of contiguous rows (~64 KiB of f64 rows), one rustfft batch per task;
/// - y and z: one task per (plane, block of [`COL_BLOCK`] adjacent x columns), gathered into
///   a per-thread buffer, transformed as one batch and scattered back.
///
/// Each task's rustfft call sees the same values whichever thread runs it, so the output is
/// the same bits either way. A column-by-column loop would not be: see the module docs.
///
/// Pruning: with input support S and needed output box R, the x pass transforms the rows with
/// (j, k) in S (zeroing their entries with i outside S), the y pass the columns with i in R and
/// k in S (reading zeros for j outside S, writing back j in R), the z pass the columns with
/// (i, j) in R (reading zeros for k outside S, writing back k in R). Lines left out are zero on
/// input or not needed on output. `scale` and `post` are applied in the z pass's write-back.
#[allow(clippy::too_many_arguments)]
fn transform_3d<T: FftNum>(
    data: &mut [Complex<T>],
    nx: usize, ny: usize, nz: usize,
    plan_x: &Arc<dyn Fft<T>>,
    plan_y: &Arc<dyn Fft<T>>,
    plan_z: &Arc<dyn Fft<T>>,
    pass: &Pass<T>,
    threaded: bool,
) {
    let nxy = nx * ny;
    let zero = Complex::new(T::zero(), T::zero());
    let (s, r) = (&pass.support, &pass.needed);
    let data_send = SendPtr::new(data);

    // x-axis: contiguous rows of length nx, ~64 KiB of rows per task.
    {
        let slen = plan_x.get_inplace_scratch_len();
        let s0_full = s[0].len() == nx;
        let prep = |l: usize, row: &mut [Complex<T>]| {
            if let Some(load) = pass.load {
                load(l, row);
            }
            if !s0_full {
                row[..s[0].start].fill(zero);
                row[s[0].end..].fill(zero);
            }
        };
        let prep_any = pass.load.is_some() || !s0_full;
        if s[1].len() == ny && s[2].len() == nz {
            let n_rows = ny * nz;
            let rows = (4096 / nx.max(1)).clamp(1, n_rows);
            for_each_task(n_rows.div_ceil(rows), threaded, || vec![zero; slen], |scratch, c| {
                // SAFETY: distinct c → disjoint runs of rows.
                let slice = unsafe { data_send.as_slice::<Complex<T>>() };
                let run = &mut slice[c * rows * nx..((c + 1) * rows).min(n_rows) * nx];
                if prep_any {
                    for (q, row) in run.chunks_mut(nx).enumerate() {
                        prep((c * rows + q) * nx, row);
                    }
                }
                plan_x.process_with_scratch(run, scratch)
            });
        } else if !s[1].is_empty() {
            let (j0, j1) = (s[1].start, s[1].end);
            for_each_task(s[2].len(), threaded, || vec![zero; slen], |scratch, t| {
                let k = s[2].start + t;
                // SAFETY: distinct k → disjoint z-planes.
                let slice = unsafe { data_send.as_slice::<Complex<T>>() };
                let run = &mut slice[k * nxy + j0 * nx..k * nxy + j1 * nx];
                if prep_any {
                    for (q, row) in run.chunks_mut(nx).enumerate() {
                        prep(k * nxy + (j0 + q) * nx, row);
                    }
                }
                plan_x.process_with_scratch(run, scratch)
            });
        }
    }

    // y-axis: task (k, block) transforms columns i0..i0+w (i in R) of z-slab k (k in S).
    {
        let (ir, kr) = (&r[0], &s[2]);
        let nb = ir.len().div_ceil(COL_BLOCK);
        let slen = plan_y.get_inplace_scratch_len();
        for_each_task(
            kr.len() * nb,
            threaded,
            || (vec![zero; COL_BLOCK * ny], vec![zero; slen]),
            |(buffer, scratch), t| {
                let (k, i0) = (kr.start + t / nb, ir.start + (t % nb) * COL_BLOCK);
                let w = COL_BLOCK.min(ir.end - i0);
                // SAFETY: distinct (k, block) → disjoint sets of (i, k) columns.
                let slice = unsafe { data_send.as_slice::<Complex<T>>() };
                let buf = &mut buffer[..w * ny];
                for j in 0..ny {
                    if s[1].contains(&j) {
                        let src = &slice[i0 + j * nx + k * nxy..][..w];
                        for (b, &v) in src.iter().enumerate() { buf[b * ny + j] = v; }
                    } else {
                        for b in 0..w { buf[b * ny + j] = zero; }
                    }
                }
                plan_y.process_with_scratch(buf, scratch);
                for j in r[1].clone() {
                    let dst = &mut slice[i0 + j * nx + k * nxy..][..w];
                    for (b, d) in dst.iter_mut().enumerate() { *d = buf[b * ny + j]; }
                }
            },
        );
    }

    // z-axis: task (j, block) transforms columns i0..i0+w of xz-plane j ((i, j) in R).
    {
        let (ir, jr) = (&r[0], &r[1]);
        let nb = ir.len().div_ceil(COL_BLOCK);
        let slen = plan_z.get_inplace_scratch_len();
        for_each_task(
            jr.len() * nb,
            threaded,
            || (vec![zero; COL_BLOCK * nz], vec![zero; slen]),
            |(buffer, scratch), t| {
                let (j, i0) = (jr.start + t / nb, ir.start + (t % nb) * COL_BLOCK);
                let w = COL_BLOCK.min(ir.end - i0);
                // SAFETY: distinct (j, block) → disjoint sets of (i, j) columns.
                let slice = unsafe { data_send.as_slice::<Complex<T>>() };
                let buf = &mut buffer[..w * nz];
                for k in 0..nz {
                    if s[2].contains(&k) {
                        let src = &slice[i0 + j * nx + k * nxy..][..w];
                        for (b, &v) in src.iter().enumerate() { buf[b * nz + k] = v; }
                    } else {
                        for b in 0..w { buf[b * nz + k] = zero; }
                    }
                }
                plan_z.process_with_scratch(buf, scratch);
                for k in r[2].clone() {
                    let at = i0 + j * nx + k * nxy;
                    let dst = &mut slice[at..][..w];
                    match (pass.scale, pass.post.map(|p| &p[at..][..w])) {
                        (Some(sc), Some(p)) => for (b, d) in dst.iter_mut().enumerate() { *d = buf[b * nz + k] / sc * p[b]; },
                        (Some(sc), None) => for (b, d) in dst.iter_mut().enumerate() { *d = buf[b * nz + k] / sc; },
                        (None, Some(p)) => for (b, d) in dst.iter_mut().enumerate() { *d = buf[b * nz + k] * p[b]; },
                        (None, None) => for (b, d) in dst.iter_mut().enumerate() { *d = buf[b * nz + k]; },
                    }
                }
            },
        );
    }
}

/// 3D IFFT (in-place, complex-to-complex)
///
/// Transforms data in Fortran order with shape (nx, ny, nz).
/// Matches numpy.fft.ifftn behavior (includes 1/N normalization).
pub fn ifft3d(data: &mut [Complex64], nx: usize, ny: usize, nz: usize) {
    Fft3dWorkspace::new(nx, ny, nz).ifft3d(data);
}

/// 3D FFT of real data (real-to-complex)
///
/// Returns complex array. Output shape is (nx, ny, nz) for simplicity
/// (not the half-spectrum like numpy's rfft).
pub fn fft3d_real(data: &[f64], nx: usize, ny: usize, nz: usize) -> Vec<Complex64> {
    let mut complex_data: Vec<Complex64> = data.iter()
        .map(|&x| Complex64::new(x, 0.0))
        .collect();
    fft3d(&mut complex_data, nx, ny, nz);
    complex_data
}

/// 3D IFFT returning real part (complex-to-real)
///
/// Takes complex array, returns real array (imaginary parts discarded).
pub fn ifft3d_real(data: &[Complex64], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut complex_data = data.to_vec();
    ifft3d(&mut complex_data, nx, ny, nz);
    complex_data.iter().map(|c| c.re).collect()
}

/// FFT a real-valued kernel, returning only real parts.
///
/// For symmetric kernels (dipole, SMV, Laplacian) the FFT is purely real,
/// so only the real component is returned.
pub fn fft_real_kernel(kernel: &[f64], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut complex: Vec<Complex64> = kernel.iter()
        .map(|&x| Complex64::new(x, 0.0))
        .collect();
    fft3d(&mut complex, nx, ny, nz);
    complex.iter().map(|c| c.re).collect()
}

/// Apply a real-valued k-space kernel to a real signal.
///
/// Computes Re(IFFT(FFT(x) .* kernel_fft)) where kernel_fft contains
/// pre-computed FFT real parts of a symmetric kernel.
pub fn apply_real_kernel(
    x: &[f64],
    kernel_fft: &[f64],
    nx: usize, ny: usize, nz: usize,
) -> Vec<f64> {
    let mut complex: Vec<Complex64> = x.iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    fft3d(&mut complex, nx, ny, nz);
    for i in 0..complex.len() {
        complex[i] *= kernel_fft[i];
    }
    ifft3d(&mut complex, nx, ny, nz);
    complex.iter().map(|c| c.re).collect()
}

// ============================================================================
// Real-to-complex (half-spectrum) equivalence
// ============================================================================
//
// QSM.jl's FFT inversions (`tkd`, `tsvd`, `tikh`, `tv`, `rts`, `nltv`; kamesy/QSM.jl fde4b92)
// work on FFTW's real-to-complex half spectrum: `rfft` keeps `kx` indices `0..=nx/2` of the
// first axis, every multiplier is computed there, and `irfft` (`c2r`) treats the stored half as
// the half of a Hermitian spectrum. A multiplier that is not even, `M(k) ≠ M(−k)`, is resolved by
// `c2r` differently from a full complex FFT followed by the real part (which applies the average
// of `M(k)` and `M(−k)` everywhere). The dipole kernel is such a multiplier once B0 is tilted
// from the grid axes: on the Nyquist plane of an even axis `−½` maps to itself, so
// `D(k) ≠ D(−k)` there. The two helpers below give the full-FFT path what `c2r` implies
// (astewartau/QSM.rs#329): with `h = nx/2` (integer division), for each `(i, j, k)` and its
// mirror `(−i, −j, −k)` (indices mod the size),
//
// - `0 < i` and `2i < nx` (stored, not self-conjugate): the stored value;
// - `2i > nx` (not stored): the conjugate of the mirror's stored value;
// - `i = 0`, and `i = nx/2` for even `nx` (stored and self-conjugate): the Hermitian part,
//   `(Y(k) + conj(Y(−k)))/2`; for a real multiplier, the average of `M(k)` and `M(−k)`.
//
// A NumPy TKD on `rfft` reproduced QSM.jl to 0.0000 % on the oblique KKI travelling head, and
// on the full FFT reproduced QSM.rs to 0.0000 %; with this kernel the full FFT reproduces
// `irfft` to 5e-16. Methods whose original is not a real-to-complex code (MEDI, STI Suite, …)
// keep the plain full FFT.

/// Where `(i, j, k)` sits in the half spectrum a real-to-complex FFT stores along the first
/// axis, and the linear index of its mirror `(−i, −j, −k)`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HalfSpectrum {
    /// Stored and not its own mirror: kept as is.
    Stored,
    /// Not stored: `c2r` reads the conjugate of the mirror.
    Mirrored(usize),
    /// Stored and on a self-conjugate plane (`i = 0` or `i = nx/2`): `c2r` reads the
    /// Hermitian part of the pair.
    SelfConjugate(usize),
}

#[inline]
fn half_spectrum(i: usize, j: usize, k: usize, nx: usize, ny: usize, nz: usize) -> HalfSpectrum {
    let mirror = || ((nx - i) % nx) + nx * (((ny - j) % ny) + ny * ((nz - k) % nz));
    if i == 0 || 2 * i == nx {
        HalfSpectrum::SelfConjugate(mirror())
    } else if 2 * i < nx {
        HalfSpectrum::Stored
    } else {
        HalfSpectrum::Mirrored(mirror())
    }
}

/// The real k-space multiplier that, applied with a full complex FFT and the real part of the
/// inverse, reproduces applying `m` on FFTW's real-to-complex half spectrum and `irfft`, as
/// QSM.jl does (astewartau/QSM.rs#329; see the comment above this function in `fft.rs`):
/// `m` where it is stored, `m(−k)` where it is not, and the average of `m(k)` and `m(−k)` on the
/// `i = 0` and `i = nx/2` planes. An even `m` is returned unchanged.
pub fn c2r_kernel(m: &[f64], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    assert_eq!(m.len(), nx * ny * nz, "c2r_kernel: kernel size");
    let mut out = vec![0.0; m.len()];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let l = i + nx * (j + ny * k);
                out[l] = match half_spectrum(i, j, k, nx, ny, nz) {
                    HalfSpectrum::Stored => m[l],
                    HalfSpectrum::Mirrored(r) => m[r],
                    HalfSpectrum::SelfConjugate(r) => 0.5 * (m[l] + m[r]),
                };
            }
        }
    }
    out
}

/// Replaces a full spectrum by the Hermitian spectrum `irfft` reads from its stored half (see
/// [`c2r_kernel`]), in place: the inverse complex FFT of the result is real and equals QSM.jl's
/// `irfft` of the half spectrum. For spectra built by more than one multiplier, or by an
/// iterative solver, between the forward and inverse transforms (RTS's LSMR, NLTV).
pub fn c2r_spectrum(y: &mut [Complex64], nx: usize, ny: usize, nz: usize) {
    assert_eq!(y.len(), nx * ny * nz, "c2r_spectrum: spectrum size");
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let l = i + nx * (j + ny * k);
                match half_spectrum(i, j, k, nx, ny, nz) {
                    HalfSpectrum::Stored => {}
                    // the mirror is stored, so not changed by this loop
                    HalfSpectrum::Mirrored(r) => y[l] = y[r].conj(),
                    // each pair once (the smaller index), its own mirror to its real part
                    HalfSpectrum::SelfConjugate(r) if l <= r => {
                        let h = 0.5 * (y[l] + y[r].conj());
                        y[l] = h;
                        y[r] = h.conj();
                    }
                    HalfSpectrum::SelfConjugate(_) => {}
                }
            }
        }
    }
}

/// Generate FFT frequency values for a given dimension
/// Matches numpy.fft.fftfreq(n, d)
pub fn fftfreq(n: usize, d: f64) -> Vec<f64> {
    let mut freq = vec![0.0; n];
    let val = 1.0 / (n as f64 * d);

    if n.is_multiple_of(2) {
        // Even: [0, 1, ..., n/2-1, -n/2, ..., -1]
        for i in 0..n / 2 {
            freq[i] = (i as f64) * val;
        }
        for i in n / 2..n {
            freq[i] = ((i as i64) - (n as i64)) as f64 * val;
        }
    } else {
        // Odd: [0, 1, ..., (n-1)/2, -(n-1)/2, ..., -1]
        for i in 0..=(n - 1) / 2 {
            freq[i] = (i as f64) * val;
        }
        for i in n.div_ceil(2)..n {
            freq[i] = ((i as i64) - (n as i64)) as f64 * val;
        }
    }
    freq
}

/// Generate FFT frequency values (f32 version for WASM performance)
/// Matches numpy.fft.fftfreq(n, d)
pub fn fftfreq_f32(n: usize, d: f32) -> Vec<f32> {
    let mut freq = vec![0.0f32; n];
    let val = 1.0f32 / (n as f32 * d);

    if n.is_multiple_of(2) {
        // Even: [0, 1, ..., n/2-1, -n/2, ..., -1]
        for i in 0..n / 2 {
            freq[i] = (i as f32) * val;
        }
        for i in n / 2..n {
            freq[i] = ((i as i64) - (n as i64)) as f32 * val;
        }
    } else {
        // Odd: [0, 1, ..., (n-1)/2, -(n-1)/2, ..., -1]
        for i in 0..=(n - 1) / 2 {
            freq[i] = (i as f32) * val;
        }
        for i in n.div_ceil(2)..n {
            freq[i] = ((i as i64) - (n as i64)) as f32 * val;
        }
    }
    freq
}

/// 3D FFT shift: swap quadrants so zero-frequency is at center
///
/// Returns a new array with the zero-frequency component shifted to the center.
/// Matches numpy.fft.fftshift behavior for 3D data in Fortran order.
pub fn fftshift(data: &[f64], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let n_total = nx * ny * nz;
    let mut out = vec![0.0; n_total];

    let hx = nx / 2;
    let hy = ny / 2;
    let hz = nz / 2;

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let si = (i + hx) % nx;
                let sj = (j + hy) % ny;
                let sk = (k + hz) % nz;
                out[idx3d(si, sj, sk, nx, ny)] = data[idx3d(i, j, k, nx, ny)];
            }
        }
    }

    out
}

/// 3D inverse FFT shift: undo fftshift
///
/// Returns a new array with the zero-frequency component shifted back to the corner.
/// Matches numpy.fft.ifftshift behavior for 3D data in Fortran order.
pub fn ifftshift(data: &[f64], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let n_total = nx * ny * nz;
    let mut out = vec![0.0; n_total];

    let hx = nx.div_ceil(2);
    let hy = ny.div_ceil(2);
    let hz = nz.div_ceil(2);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let si = (i + hx) % nx;
                let sj = (j + hy) % ny;
                let sk = (k + hz) % nz;
                out[idx3d(si, sj, sk, nx, ny)] = data[idx3d(i, j, k, nx, ny)];
            }
        }
    }

    out
}

/// 3D FFT shift in-place: swap quadrants so zero-frequency is at center
///
/// Modifies the input array in place. Only works correctly for even-sized dimensions.
pub fn fftshift_inplace(data: &mut [f64], nx: usize, ny: usize, nz: usize) {
    let hx = nx / 2;
    let hy = ny / 2;
    let hz = nz / 2;

    // For even dimensions, fftshift is its own inverse and can be done
    // by swapping pairs of elements
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let si = (i + hx) % nx;
                let sj = (j + hy) % ny;
                let sk = (k + hz) % nz;

                let idx_src = idx3d(i, j, k, nx, ny);
                let idx_dst = idx3d(si, sj, sk, nx, ny);

                // Only swap once (when src < dst)
                if idx_src < idx_dst {
                    data.swap(idx_src, idx_dst);
                }
            }
        }
    }
}

/// Wrap angle to [-π, π]
#[inline]
pub fn wrap_angle(angle: f64) -> f64 {
    let mut a = angle % (2.0 * PI);
    if a > PI {
        a -= 2.0 * PI;
    } else if a < -PI {
        a += 2.0 * PI;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real-to-complex FFT along x of a real volume, as FFTW's `rfft` stores it: the full
    /// complex FFT's `i = 0..=nx/2`.
    fn half_of(full: &[Complex64], nx: usize, ny: usize, nz: usize) -> Vec<Complex64> {
        let h = nx / 2 + 1;
        let mut out = Vec::with_capacity(h * ny * nz);
        for k in 0..nz { for j in 0..ny { for i in 0..h { out.push(full[i + nx * (j + ny * k)]); } } }
        out
    }

    /// FFTW's `c2r` along x (after the inverse complex FFT along y and z): a reference
    /// irfft, written out as a direct sum. Only the stored half is read; the imaginary parts at
    /// `i = 0` and `i = nx/2` are dropped, as `c2r` drops them.
    fn irfft_reference(half: &[Complex64], nx: usize, ny: usize, nz: usize) -> Vec<f64> {
        let h = nx / 2 + 1;
        // inverse DFT along y and z on each stored x column
        let mut yz = half.to_vec();
        let tau = 2.0 * std::f64::consts::PI;
        let mut tmp = vec![Complex64::new(0.0, 0.0); yz.len()];
        for k in 0..nz { for j in 0..ny { for i in 0..h {
            let mut acc = Complex64::new(0.0, 0.0);
            for kk in 0..nz { for jj in 0..ny {
                let ph = tau * ((j * jj) as f64 / ny as f64 + (k * kk) as f64 / nz as f64);
                acc += yz[i + h * (jj + ny * kk)] * Complex64::from_polar(1.0, ph);
            } }
            tmp[i + h * (j + ny * k)] = acc;
        } } }
        yz = tmp;
        // c2r along x
        let mut out = vec![0.0; nx * ny * nz];
        for k in 0..nz { for j in 0..ny { for x in 0..nx {
            let mut acc = 0.0;
            for i in 0..h {
                let c = yz[i + h * (j + ny * k)];
                let self_conj = i == 0 || 2 * i == nx;
                let ph = tau * (i * x) as f64 / nx as f64;
                let term = if self_conj { c.re * ph.cos() } else { 2.0 * (c * Complex64::from_polar(1.0, ph)).re };
                acc += term;
            }
            out[x + nx * (j + ny * k)] = acc / (nx * ny * nz) as f64;
        } } }
        out
    }

    #[test]
    fn c2r_kernel_and_spectrum_reproduce_irfft() {
        // An odd multiplier (like the oblique dipole kernel on Nyquist planes) on even and odd sizes.
        for &(nx, ny, nz) in &[(6usize, 4usize, 4usize), (6, 5, 4), (5, 4, 6), (4, 3, 3)] {
            let n = nx * ny * nz;
            let x: Vec<f64> = (0..n).map(|l| ((l * 7 + 3) % 11) as f64 - 5.0).collect();
            let m: Vec<f64> = (0..n).map(|l| 0.3 + ((l * 13) % 7) as f64 * 0.1).collect();
            let mut f: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
            fft3d(&mut f, nx, ny, nz);
            let mut y: Vec<Complex64> = f.iter().zip(&m).map(|(a, b)| a * b).collect();
            let want = irfft_reference(&half_of(&y, nx, ny, nz), nx, ny, nz);

            // the kernel, on a full FFT and the real part
            let k = c2r_kernel(&m, nx, ny, nz);
            let mut a: Vec<Complex64> = f.iter().zip(&k).map(|(a, b)| a * b).collect();
            ifft3d(&mut a, nx, ny, nz);
            // the spectrum
            c2r_spectrum(&mut y, nx, ny, nz);
            ifft3d(&mut y, nx, ny, nz);
            for l in 0..n {
                assert!((a[l].re - want[l]).abs() < 1e-12, "kernel {:?} at {l}: {} vs {}", (nx, ny, nz), a[l].re, want[l]);
                assert!((y[l].re - want[l]).abs() < 1e-12, "spectrum {:?} at {l}", (nx, ny, nz));
                assert!(a[l].im.abs() < 1e-12 && y[l].im.abs() < 1e-12, "real output");
            }
        }
    }

    #[test]
    fn c2r_kernel_leaves_an_even_kernel_unchanged() {
        let grid = crate::Grid::new(8, 6, 4, 1.0, 1.0, 1.0);
        let d = crate::kernels::dipole::dipole_kernel(&grid, (0.0, 0.0, 1.0));
        assert_eq!(c2r_kernel(&d, 8, 6, 4), d);
        // tilted B0: changed only on the Nyquist planes (on x's, to the average a full FFT's real
        // part applies anyway; on y's and z's, which is the difference from a full FFT)
        let d = crate::kernels::dipole::dipole_kernel(&grid, (0.1, -0.2, 0.97));
        let k = c2r_kernel(&d, 8, 6, 4);
        for kk in 0..4 { for j in 0..6 { for i in 0..8 {
            let l = i + 8 * (j + 6 * kk);
            if i != 4 && j != 3 && kk != 2 { assert!((k[l] - d[l]).abs() < 1e-15, "{:?}", (i, j, kk)); }
        } } }
        assert!(k.iter().zip(&d).any(|(a, b)| (a - b).abs() > 1e-6));
    }

    #[test]
    fn test_fft_ifft_roundtrip() {
        let nx = 4;
        let ny = 4;
        let nz = 4;

        // Create test data
        let original: Vec<f64> = (0..nx * ny * nz).map(|i| i as f64).collect();

        // FFT then IFFT
        let mut data: Vec<Complex64> = original.iter()
            .map(|&x| Complex64::new(x, 0.0))
            .collect();

        fft3d(&mut data, nx, ny, nz);
        ifft3d(&mut data, nx, ny, nz);

        // Check roundtrip
        for (i, (&orig, result)) in original.iter().zip(data.iter()).enumerate() {
            assert!(
                (result.re - orig).abs() < 1e-10,
                "Mismatch at index {}: expected {}, got {}",
                i, orig, result.re
            );
            assert!(
                result.im.abs() < 1e-10,
                "Imaginary part not zero at index {}: {}",
                i, result.im
            );
        }
    }

    #[test]
    fn test_fftfreq() {
        // Test even n=4
        let freq = fftfreq(4, 1.0);
        assert!((freq[0] - 0.0).abs() < 1e-10);
        assert!((freq[1] - 0.25).abs() < 1e-10);
        assert!((freq[2] - (-0.5)).abs() < 1e-10);
        assert!((freq[3] - (-0.25)).abs() < 1e-10);

        // Test odd n=5
        let freq = fftfreq(5, 1.0);
        assert!((freq[0] - 0.0).abs() < 1e-10);
        assert!((freq[1] - 0.2).abs() < 1e-10);
        assert!((freq[2] - 0.4).abs() < 1e-10);
        assert!((freq[3] - (-0.4)).abs() < 1e-10);
        assert!((freq[4] - (-0.2)).abs() < 1e-10);
    }

    #[test]
    fn test_fft_f32_roundtrip() {
        let nx = 4;
        let ny = 4;
        let nz = 4;

        let original: Vec<f32> = (0..nx * ny * nz).map(|i| i as f32).collect();

        let mut data: Vec<Complex32> = original.iter()
            .map(|&x| Complex32::new(x, 0.0))
            .collect();

        let mut ws = Fft3dWorkspaceF32::new(nx, ny, nz);
        ws.fft3d(&mut data);
        ws.ifft3d(&mut data);

        for (i, (&orig, result)) in original.iter().zip(data.iter()).enumerate() {
            assert!(
                (result.re - orig).abs() < 1e-4,
                "f32 roundtrip mismatch at index {}: expected {}, got {}",
                i, orig, result.re
            );
            assert!(
                result.im.abs() < 1e-4,
                "f32 imaginary part not zero at index {}: {}",
                i, result.im
            );
        }
    }

    #[test]
    fn test_fftshift_even() {
        // 4x4x4 array with sequential values
        let nx = 4;
        let ny = 4;
        let nz = 4;
        let n = nx * ny * nz;

        let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let shifted = fftshift(&data, nx, ny, nz);

        // After fftshift, element at (0,0,0) should move to (2,2,2)
        // Original index for (0,0,0) = 0
        // Shifted position (2,2,2) -> index = 2 + 2*4 + 2*4*4 = 2 + 8 + 32 = 42
        assert!(
            (shifted[idx3d(2, 2, 2, nx, ny)] - data[idx3d(0, 0, 0, nx, ny)]).abs() < 1e-12,
            "fftshift: element at (0,0,0) should move to (2,2,2)"
        );

        // Element at (1,1,1) should move to (3,3,3)
        assert!(
            (shifted[idx3d(3, 3, 3, nx, ny)] - data[idx3d(1, 1, 1, nx, ny)]).abs() < 1e-12,
            "fftshift: element at (1,1,1) should move to (3,3,3)"
        );

        // Size should be preserved
        assert_eq!(shifted.len(), n);
    }

    #[test]
    fn test_ifftshift_roundtrip() {
        let nx = 4;
        let ny = 4;
        let nz = 4;
        let n = nx * ny * nz;

        let data: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1).collect();

        // fftshift then ifftshift should be identity (for even dimensions)
        let shifted = fftshift(&data, nx, ny, nz);
        let unshifted = ifftshift(&shifted, nx, ny, nz);

        for i in 0..n {
            assert!(
                (unshifted[i] - data[i]).abs() < 1e-12,
                "ifftshift(fftshift(x)) != x at index {}: expected {}, got {}",
                i, data[i], unshifted[i]
            );
        }
    }

    #[test]
    fn test_fftshift_inplace() {
        let nx = 4;
        let ny = 4;
        let nz = 4;
        let n = nx * ny * nz;

        let original: Vec<f64> = (0..n).map(|i| i as f64).collect();

        // Compare in-place version with out-of-place version
        let shifted_copy = fftshift(&original, nx, ny, nz);

        let mut data = original.clone();
        fftshift_inplace(&mut data, nx, ny, nz);

        for i in 0..n {
            assert!(
                (data[i] - shifted_copy[i]).abs() < 1e-12,
                "fftshift_inplace mismatch at index {}: expected {}, got {}",
                i, shifted_copy[i], data[i]
            );
        }
    }

    /// Verify parallel workspace FFT matches sequential.
    #[cfg(feature = "parallel")]
    #[test]
    fn test_fft3d_workspace_parallel_matches_sequential() {
        let n = 16;
        let input: Vec<Complex64> = (0..n*n*n)
            .map(|i| Complex64::new((i as f64 * 0.3).sin(), (i as f64 * 0.7).cos()))
            .collect();

        // Sequential (1 thread)
        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let result_seq = pool_1.install(|| {
            let mut ws = super::Fft3dWorkspace::new(n, n, n);
            let mut data = input.clone();
            ws.fft3d(&mut data);
            data
        });

        // Parallel (default threads)
        let result_par = {
            let mut ws = super::Fft3dWorkspace::new(n, n, n);
            let mut data = input.clone();
            ws.fft3d(&mut data);
            data
        };

        for (i, (s, p)) in result_seq.iter().zip(result_par.iter()).enumerate() {
            assert!(
                (s - p).norm() < 1e-10,
                "FFT mismatch at {}: seq={} par={}", i, s, p
            );
        }
    }

    /// The threaded transforms are bitwise identical to the unthreaded ones (the only path of
    /// builds without `parallel`), with 1/N folded into the last pass, on sizes that leave a
    /// partial column block and a single-row x pass. (33, 7, 5) is the size that showed the
    /// NEON pairing on aarch64 (see the module docs). x86 CI cannot see that difference;
    /// [`threading_does_not_rely_on_batch_invariant_plans`] stands in for it there.
    #[cfg(feature = "parallel")]
    #[test]
    fn test_workspace_parallel_bitwise_equals_sequential() {
        for &(nx, ny, nz) in &[(44, 50, 12), (33, 7, 5), (1, 9, 6), (20, 1, 3), (352, 4, 6)] {
            let input: Vec<Complex64> = (0..nx * ny * nz)
                .map(|i| Complex64::new((i as f64 * 0.37).sin(), (i as f64 * 0.71).cos()))
                .collect();
            let mut ws = super::Fft3dWorkspace::new(nx, ny, nz);
            let (mut a, mut b) = (input.clone(), input.clone());
            ws.fft3d_seq(&mut a);
            ws.fft3d(&mut b);
            assert_eq!(a, b, "fft {:?}", (nx, ny, nz));
            ws.ifft3d_seq(&mut a);
            ws.ifft3d(&mut b);
            assert_eq!(a, b, "ifft {:?}", (nx, ny, nz));
        }
    }

    /// The same for the f32 workspace, and for its fused `apply_dipole_inplace`.
    #[cfg(feature = "parallel")]
    #[test]
    fn test_workspace_f32_parallel_bitwise_equals_sequential() {
        use num_complex::Complex32;
        for &(nx, ny, nz) in &[(44, 50, 12), (33, 7, 5), (1, 9, 6), (20, 1, 3), (352, 4, 6)] {
            let n = nx * ny * nz;
            let input: Vec<Complex32> = (0..n)
                .map(|i| Complex32::new((i as f32 * 0.37).sin(), (i as f32 * 0.71).cos()))
                .collect();
            let mut ws = super::Fft3dWorkspaceF32::new(nx, ny, nz);
            let (mut a, mut b) = (input.clone(), input.clone());
            ws.fft3d_seq(&mut a);
            ws.fft3d(&mut b);
            assert_eq!(a, b, "fft {:?}", (nx, ny, nz));
            ws.ifft3d_seq(&mut a);
            ws.ifft3d(&mut b);
            assert_eq!(a, b, "ifft {:?}", (nx, ny, nz));

            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.23).sin()).collect();
            let k: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos()).collect();
            let (mut oa, mut ob) = (vec![0.0f32; n], vec![0.0f32; n]);
            let mut buf = vec![Complex32::new(f32::NAN, 1.0); n];
            ws.apply_dipole_seq(&x, &k, &mut oa, &mut buf);
            buf.fill(Complex32::new(f32::NAN, 1.0));
            ws.apply_dipole_inplace(&x, &k, &mut ob, &mut buf);
            assert_eq!(oa, ob, "apply_dipole {:?}", (nx, ny, nz));
        }
    }

    /// A plan whose output for a transform depends on its place in a batched call, as that of
    /// rustfft's NEON f32 butterflies does on aarch64 (see the module docs): the transforms of
    /// a batch that are processed in pairs come out scaled by 1 + 64 ε, the odd one out not.
    struct PairedPlan(Arc<dyn Fft<f64>>);
    impl rustfft::Length for PairedPlan {
        fn len(&self) -> usize { self.0.len() }
    }
    impl rustfft::Direction for PairedPlan {
        fn fft_direction(&self) -> FftDirection { self.0.fft_direction() }
    }
    impl Fft<f64> for PairedPlan {
        fn process_with_scratch(&self, buffer: &mut [Complex64], scratch: &mut [Complex64]) {
            self.0.process_with_scratch(buffer, scratch);
            let n = self.0.len();
            let paired = buffer.len() / n / 2 * 2;
            for z in buffer[..paired * n].iter_mut() { *z *= 1.0 + 64.0 * f64::EPSILON; }
        }
        fn process_outofplace_with_scratch(&self, _: &mut [Complex64], _: &mut [Complex64], _: &mut [Complex64]) {
            unimplemented!("not used by transform_3d")
        }
        fn process_immutable_with_scratch(&self, _: &[Complex64], _: &mut [Complex64], _: &mut [Complex64]) {
            unimplemented!("not used by transform_3d")
        }
        fn get_inplace_scratch_len(&self) -> usize { self.0.get_inplace_scratch_len() }
        fn get_outofplace_scratch_len(&self) -> usize { self.0.get_outofplace_scratch_len() }
        fn get_immutable_scratch_len(&self) -> usize { self.0.get_immutable_scratch_len() }
    }

    /// The same-bits guarantee rests on the fixed tasks, not on rustfft giving every transform
    /// in a batch the same bits as alone: with [`PairedPlan`]s, which do not, the threaded and
    /// unthreaded transforms (and runs on 1 and 3 threads) still agree bitwise, while the same
    /// transforms done one line at a time do not. This holds on any architecture, so x86 CI
    /// catches a change that would break the guarantee only on aarch64.
    #[test]
    fn threading_does_not_rely_on_batch_invariant_plans() {
        let (nx, ny, nz) = (33, 7, 5);
        let mut planner = FftPlanner::<f64>::new();
        let mut plan = |n| -> Arc<dyn Fft<f64>> { Arc::new(PairedPlan(planner.plan_fft_forward(n))) };
        let (px, py, pz) = (plan(nx), plan(ny), plan(nz));
        let full = [0..nx, 0..ny, 0..nz];
        let pass = Pass { scale: None, post: None, load: None, support: full.clone(), needed: full };
        let input: Vec<Complex64> = (0..nx * ny * nz)
            .map(|i| Complex64::new((i as f64 * 0.37).sin(), (i as f64 * 0.71).cos()))
            .collect();
        let run = |threaded: bool| {
            let mut d = input.clone();
            transform_3d(&mut d, nx, ny, nz, &px, &py, &pz, &pass, threaded);
            d
        };
        let unthreaded = run(false);
        assert_eq!(unthreaded, run(true));
        #[cfg(feature = "parallel")]
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            assert_eq!(unthreaded, pool.install(|| run(true)), "{threads} threads");
        }

        // One line at a time, as the sequential path used to: the plans do make a difference.
        let mut by_line = input.clone();
        by_line.chunks_mut(nx).for_each(|row| px.process(row));
        let mut line = vec![Complex64::new(0.0, 0.0); ny.max(nz)];
        for k in 0..nz {
            for i in 0..nx {
                for j in 0..ny { line[j] = by_line[idx3d(i, j, k, nx, ny)]; }
                py.process(&mut line[..ny]);
                for j in 0..ny { by_line[idx3d(i, j, k, nx, ny)] = line[j]; }
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                for k in 0..nz { line[k] = by_line[idx3d(i, j, k, nx, ny)]; }
                pz.process(&mut line[..nz]);
                for k in 0..nz { by_line[idx3d(i, j, k, nx, ny)] = line[k]; }
            }
        }
        assert_ne!(unthreaded, by_line);
        let diff: f64 = unthreaded.iter().zip(&by_line).map(|(a, b)| (a - b).norm_sqr()).sum();
        let norm: f64 = unthreaded.iter().map(|a| a.norm_sqr()).sum();
        assert!((diff / norm).sqrt() < 1e-12, "the plans differ in the last bits only");
    }

    /// `fft3d_with`/`ifft3d_with` equal the plain transforms with the masking, loading and
    /// multiplication done as separate passes: forward on input with garbage outside the support
    /// box, inverse inside the needed box; compared bitwise (`==` treats ±0 as equal).
    #[test]
    fn test_pruned_fused_transforms_match_full() {
        use super::{Box3, FftOpts};
        let (nx, ny, nz) = (40, 18, 12);
        let bx: Box3 = [5..37, 3..11, 2..9];
        let inbox = |l: usize| bx[0].contains(&(l % nx)) && bx[1].contains(&((l / nx) % ny)) && bx[2].contains(&(l / (nx * ny)));
        let n = nx * ny * nz;
        let input: Vec<Complex64> = (0..n).map(|l| Complex64::new((l as f64 * 0.37).sin(), (l as f64 * 0.71).cos())).collect();
        let post: Vec<f64> = (0..n).map(|l| 1.0 + (l as f64 * 0.13).sin()).collect();
        let pre: Vec<f64> = (0..n).map(|l| (l as f64 * 0.29).cos()).collect();
        let mut ws = super::Fft3dWorkspace::new(nx, ny, nz);

        // forward: post ⊙ F(1_box · input)
        let mut a: Vec<Complex64> = (0..n).map(|l| if inbox(l) { input[l] } else { Complex64::new(0.0, 0.0) }).collect();
        ws.fft3d(&mut a);
        a.iter_mut().zip(&post).for_each(|(z, &p)| *z *= p);
        let mut b = input.clone();
        ws.fft3d_with(&mut b, &FftOpts { support: Some(&bx), post: Some(&post), ..Default::default() });
        assert_eq!(a, b);

        // inverse of pre ⊙ input, loaded row by row, times post, needed on the box only
        let mut a: Vec<Complex64> = input.iter().zip(&pre).map(|(&z, &p)| z * p).collect();
        ws.ifft3d(&mut a);
        a.iter_mut().zip(&post).for_each(|(z, &p)| *z *= p);
        let load = |l: usize, row: &mut [Complex64]| {
            for (q, o) in row.iter_mut().enumerate() { *o = input[l + q] * pre[l + q]; }
        };
        let mut b = vec![Complex64::new(f64::NAN, 0.0); n];
        ws.ifft3d_with(&mut b, &FftOpts { needed: Some(&bx), load: Some(&load), post: Some(&post), ..Default::default() });
        for l in (0..n).filter(|&l| inbox(l)) {
            assert_eq!(a[l], b[l], "at {l}");
        }
    }

    /// Verify parallel workspace IFFT matches sequential.
    #[cfg(feature = "parallel")]
    #[test]
    fn test_ifft3d_workspace_parallel_matches_sequential() {
        let n = 16;
        let input: Vec<Complex64> = (0..n*n*n)
            .map(|i| Complex64::new((i as f64 * 0.3).sin(), (i as f64 * 0.7).cos()))
            .collect();

        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let result_seq = pool_1.install(|| {
            let mut ws = super::Fft3dWorkspace::new(n, n, n);
            let mut data = input.clone();
            ws.ifft3d(&mut data);
            data
        });

        let result_par = {
            let mut ws = super::Fft3dWorkspace::new(n, n, n);
            let mut data = input.clone();
            ws.ifft3d(&mut data);
            data
        };

        for (i, (s, p)) in result_seq.iter().zip(result_par.iter()).enumerate() {
            assert!(
                (s - p).norm() < 1e-10,
                "IFFT mismatch at {}: seq={} par={}", i, s, p
            );
        }
    }

    /// Verify FFT roundtrip (FFT then IFFT = identity) with parallel.
    #[cfg(feature = "parallel")]
    #[test]
    fn test_fft_ifft_roundtrip_parallel() {
        let n = 16;
        let original: Vec<Complex64> = (0..n*n*n)
            .map(|i| Complex64::new((i as f64 * 0.3).sin(), 0.0))
            .collect();

        let mut ws = super::Fft3dWorkspace::new(n, n, n);
        let mut data = original.clone();
        ws.fft3d(&mut data);
        ws.ifft3d(&mut data);

        for (i, (orig, round)) in original.iter().zip(data.iter()).enumerate() {
            assert!(
                (orig - round).norm() < 1e-10,
                "Roundtrip mismatch at {}: orig={} round={}", i, orig, round
            );
        }
    }
}
