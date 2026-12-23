//! Resampling onto a B0-aligned grid around deep-learning networks that take no B0 direction.
//!
//! The networks below were trained only on data with B0 along the third voxel axis, and get no
//! B0 direction as an input (or, for their learned part, none that it uses). On a scan whose grid
//! is tilted to B0 (an oblique slab) they treat the tilted field as if B0 were along the grid's
//! third axis, and their output is wrong by an amount that grows with the tilt.
//! [`run_on_network_grid`] runs such a network on a grid rotated so that B0 lies along its third
//! axis, and takes the output back to the scan's grid. It also does #510's isotropic step
//! ([`IsotropicPlan`]), and when both apply it does them as one resampling.
//!
//! Which networks take a B0 direction, from their code (see each module's docs):
//!
//! | network | B0 direction | source | this step |
//! |---|---|---|---|
//! | iQSM, iQFM | none: field strength and TE only | `iqsm.rs` graph inputs `phase, mask, te, b0` | yes |
//! | IR2QSM | none | `ir2qsm.rs`: no dipole kernel, no `b_vec` | yes |
//! | QSMnet, QSMnet+ | none; inputs must be axial, B0 along the third axis | `qsmnet.rs` (`README.md:86`) | yes |
//! | xQSM | none; axial | `xqsm.rs` (`matlab/eval/run_demo.m:8`) | yes |
//! | QSMGAN | none | `qsmgan.rs`: the field is the only input | yes |
//! | BFRnet | none | `bfrnet.rs`: "the network never sees TE/B0/B0-direction" | no: measured no gain (below) |
//! | NeXtQSM | the data-consistency kernel takes it; the background-removal U-Net and the regulariser do not | `nextqsm.rs` (`dipole_kernel_shifted`) | yes |
//! | MoDL-QSM | the data-consistency kernel takes it; the CNN prior, which also sees the field, does not | `modl_qsm.rs` (`modl_dipole_kernel`) | yes |
//! | LPCNN | the data-consistency kernel takes it; the CNN proximal operator does not | `lpcnn.rs` (`lpcnn_dipole_kernel`) | no: measured worse at every tilt (`lpcnn.rs`, *On a tilted scan*) |
//! | AutoQSM | none; axial | `autoqsm.rs` | no: it takes the whole field of view without a mask, and this step resamples only the mask's region |
//! | iQSM+ | yes, a network input (`z_prjs`) | `iqsm_plus.rs` | no: measured slightly worse at every tilt (`iqsm_plus.rs`, *On a tilted scan*) |
//! | QSMnetME | yes: resamples into its own training frame | `qsmnetme.rs` (`chisep_frame::TrainingFrame`) | no |
//!
//! For NeXtQSM and MoDL-QSM, the network grid's B0 direction, `(0, 0, 1)`, goes to the kernel, so
//! the kernel stays correct on the rotated grid.
//!
//! The measured reason, and `Off`, are in [`B0AlignedResampling`].
//!
//! The pipeline reports these networks as
//! [`OrientationSupport::B0Aligned`](crate::pipeline::OrientationSupport::B0Aligned) with `Rotate`
//! ([`InversionConfig::orientation_support`](crate::pipeline::InversionConfig::orientation_support),
//! [`iqfm_orientation_support`](crate::pipeline::iqfm_orientation_support)), so hosts hand them the
//! scan's own grid rather than resampling the whole scan to axial; with `Off` they are
//! [`AxialOnly`](crate::pipeline::OrientationSupport::AxialOnly).
//!
//! # What is done
//!
//! - **When:** only if B0 is at least [`B0_ALIGNED_MIN_TILT_DEG`] from the grid's third axis
//!   (either sign: the networks cannot tell B0 from −B0). Below that the network runs as before,
//!   bit for bit, with #510's isotropic step if that applies.
//! - **Grid:** the scan's physical axes rotated by the smallest rotation that takes B0 to the
//!   third axis (Rodrigues' formula, no trigonometry), at the scan's voxel sizes, or at the finest
//!   voxel size on all three axes when the isotropic step applies too. It covers the mask's voxel
//!   centres with two voxels (the kernel's reach) to spare on each side, so it is about the size of the brain, not of the
//!   scan's field of view.
//! - **Interpolation:** cubic convolution (Keys' kernel, `a = −0.5`, 4 samples per axis), with
//!   samples outside the source counted as 0. Wrapped phase is masked and interpolated in the
//!   complex domain, as in [`IsotropicPlan::phase_to_iso`]. A field
//!   is interpolated as `S(f·m) / S(m)` inside the new mask (normalised interpolation), as in
//!   [`IsotropicPlan::field_to_iso`]. The mask is interpolated the same way and kept above 0.5.
//! - **Back:** the network's output is interpolated back the same normalised way, weighted by the
//!   network grid's mask (the networks set their output to 0 outside it, and the two masks' edges
//!   do not line up on a rotated grid), and set to 0 outside the scan's mask.
//!
//! The two interpolations smooth the result a little; at small tilts that costs more than the
//! tilt does, which is why there is a minimum tilt ([`B0_ALIGNED_MIN_TILT_DEG`]).

use crate::grid::Grid;
use crate::utils::isotropic::{IsotropicPlan, IsotropicResampling};
use crate::utils::portable_math::{atan2, cos, sin};

/// Whether a network that takes no B0 direction runs on a grid rotated so that B0 lies along its
/// third axis ([`run_on_network_grid`]).
///
/// The default rotates, for the networks marked "yes" in the table in the [module docs](self),
/// when the tilt is at least [`B0_ALIGNED_MIN_TILT_DEG`]: on the scan's grid their error grows
/// with the tilt (at 30°, IR2QSM's NRMSE more than doubles and xQSM's and iQSM's XSIM fall to a
/// third), while on the B0-aligned grid it stays near the untilted result.
///
/// Measured on the QSM-CI simulated head (1 mm, B0 along z) resampled onto grids rotated about the
/// first axis (cubic convolution for the maps, the complex signal for phase), with B0 in the
/// rotated grid's axes in the metadata, against its truth resampled the same way
/// (`tests/dl_models.rs`, `test_dl_b0_aligned_*`; CI run of 4525aff, with the minimum tilt at 1°
/// so that every tilt was resampled). NRMSE (normalised by the truth's range) and XSIM, `Off` →
/// `Rotate`; at 0° the two are the same run. Each network is scored against the truth of what it
/// outputs (local field for iQFM, χ for the rest).
///
/// | network | 0° | 5° | 10° | 20° | 30° |
/// |---|---|---|---|---|---|
/// | iQFM | 0.63 %, 0.512 | 0.60 → 0.59 %, 0.571 → 0.581 | 0.59 → 0.58 %, 0.568 → 0.577 | 0.60 → 0.58 %, 0.563 → 0.577 | 0.65 → 0.61 %, 0.556 → 0.578 |
/// | iQSM | 0.78 %, 0.332 | 0.72 → 0.71 %, 0.354 → 0.363 | 0.73 → 0.71 %, 0.308 → 0.365 | 0.83 → 0.72 %, 0.205 → 0.363 | 0.96 → 0.72 %, 0.128 → 0.361 |
/// | IR2QSM | 0.39 %, 0.719 | 0.37 → 0.39 %, 0.718 → 0.687 | 0.43 → 0.39 %, 0.631 → 0.688 | 0.64 → 0.39 %, 0.397 → 0.683 | 0.89 → 0.40 %, 0.226 → 0.669 |
/// | xQSM | 0.47 %, 0.662 | 0.43 → 0.44 %, 0.663 → 0.652 | 0.51 → 0.44 %, 0.572 → 0.653 | 0.75 → 0.45 %, 0.359 → 0.645 | 0.99 → 0.47 %, 0.207 → 0.630 |
/// | QSMnet | 0.46 %, 0.674 | 0.43 → 0.48 %, 0.687 → 0.623 | 0.47 → 0.48 %, 0.629 → 0.622 | 0.57 → 0.50 %, 0.488 → 0.609 | 0.68 → 0.51 %, 0.352 → 0.593 |
/// | QSMnet+ | 0.51 %, 0.584 | 0.50 → 0.53 %, 0.565 → 0.540 | 0.52 → 0.53 %, 0.543 → 0.546 | 0.58 → 0.53 %, 0.460 → 0.547 | 0.68 → 0.54 %, 0.342 → 0.535 |
/// | QSMGAN | 0.73 %, 0.266 | 0.70 → 0.72 %, 0.279 → 0.258 | 0.71 → 0.72 %, 0.268 → 0.259 | 0.74 → 0.72 %, 0.230 → 0.258 | 0.78 → 0.72 %, 0.181 → 0.255 |
/// | MoDL-QSM | 0.55 %, 0.494 | 0.52 → 0.54 %, 0.517 → 0.483 | 0.52 → 0.54 %, 0.505 → 0.486 | 0.55 → 0.54 %, 0.457 → 0.483 | 0.60 → 0.55 %, 0.375 → 0.473 |
/// | NeXtQSM | 0.66 %, 0.451 | 0.64 → 0.65 %, 0.451 → 0.440 | 0.65 → 0.65 %, 0.438 → 0.440 | 0.65 → 0.65 %, 0.425 → 0.439 | 0.68 → 0.66 %, 0.404 → 0.432 |
///
/// The tilted phantom is itself interpolated, which smooths both the input and the truth; that is
/// why some networks score better at 5° than at 0° on the scan's grid. The comparison at each
/// tilt is between the same input and truth.
///
/// Left out after measuring: LPCNN and iQSM+, which take the B0 direction, score lower XSIM and
/// higher NRMSE with the step at every tilt from 5° to 30°, LPCNN by 0.04 to 0.07 XSIM and iQSM+ by
/// 0.006 to 0.008, with cubic convolution (measured separately; the numbers are in
/// [`lpcnn`](mod@crate::inversion::lpcnn) and [`iqsm_plus`](mod@crate::inversion::iqsm_plus), *On a
/// tilted scan*), so they run on the scan's grid with its B0 direction while B0 is closest to its
/// third axis (resampled to axial otherwise: not measured); BFRnet changes little with
/// the tilt (NRMSE 0.48 % at 0°, 0.55 % at 30°) and the step does not improve it (XSIM 0.791 →
/// 0.779 at 30°, same run as the table).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum B0AlignedResampling {
    /// Run on a B0-aligned grid when B0 is tilted to the scan's grid by more than
    /// [`B0_ALIGNED_MIN_TILT_DEG`], and take the output back (default).
    #[default]
    Rotate,
    /// Run on the scan's grid, as every original does (for parity with them).
    Off,
}

/// The smallest tilt of B0 from the grid's third axis (degrees) for which
/// [`B0AlignedResampling::Rotate`] resamples. Below it the network runs on the scan's grid.
///
/// Halfway between the two smallest tilts measured ([`B0AlignedResampling`]'s table): at 5° the
/// step lowers XSIM for 7 of the 9 networks (all but iQSM and iQFM), by up to 0.06; at 10° it
/// raises XSIM for 6 of them, by up to 0.08 (IR2QSM, xQSM), and lowers it for QSMnet, QSMGAN and
/// MoDL-QSM by at most 0.02.
pub const B0_ALIGNED_MIN_TILT_DEG: f64 = 7.5;

/// The grid a network runs on, for one scan: #510's isotropic grid, or a B0-aligned grid (at the
/// isotropic voxel size when both apply).
#[derive(Clone, Debug)]
pub enum NetworkGrid {
    /// Only the voxels are resampled, along the scan's own axes ([`IsotropicPlan`]).
    Isotropic(IsotropicPlan),
    /// A grid rotated so that B0 lies along its third axis.
    B0Aligned(B0AlignedPlan),
}

impl NetworkGrid {
    /// The network grid for a scan on `grid` with `mask` and B0 along `b0_dir` (voxel axes), or
    /// `None` when the network is to run on the scan's grid: neither step applies.
    pub fn new(
        grid: &Grid,
        mask: &[u8],
        b0_dir: (f64, f64, f64),
        isotropic: IsotropicResampling,
        b0_aligned: B0AlignedResampling,
    ) -> Option<Self> {
        let iso = IsotropicPlan::new(grid, isotropic);
        match B0AlignedPlan::new(grid, mask, b0_dir, iso.as_ref().map(|p| p.grid().vsx()), b0_aligned) {
            Some(p) => Some(Self::B0Aligned(p)),
            None => iso.map(Self::Isotropic),
        }
    }

    /// The grid the network runs on.
    pub fn grid(&self) -> &Grid {
        match self {
            Self::Isotropic(p) => p.grid(),
            Self::B0Aligned(p) => &p.net,
        }
    }

    /// The B0 direction on the network grid, for a network whose kernel takes one: `b0_dir` along
    /// the scan's axes, `(0, 0, 1)` on a B0-aligned grid.
    pub fn b0_dir(&self, b0_dir: (f64, f64, f64)) -> (f64, f64, f64) {
        match self {
            Self::Isotropic(_) => b0_dir,
            Self::B0Aligned(_) => (0.0, 0.0, 1.0),
        }
    }

    /// The mask on the network grid.
    pub fn mask_to_net(&self, mask: &[u8]) -> Vec<u8> {
        match self {
            Self::Isotropic(p) => p.mask_to_iso(mask),
            Self::B0Aligned(p) => p.mask_to_net(mask),
        }
    }

    /// Wrapped phase (radians) on the network grid, interpolated in the complex domain.
    pub fn phase_to_net(&self, phase: &[f64], mask: &[u8]) -> Vec<f64> {
        match self {
            Self::Isotropic(p) => p.phase_to_iso(phase, mask),
            Self::B0Aligned(p) => p.phase_to_net(phase, mask),
        }
    }

    /// A field (or any real map defined inside `mask`) on the network grid, by normalised
    /// interpolation.
    pub fn field_to_net(&self, field: &[f64], mask: &[u8]) -> Vec<f64> {
        match self {
            Self::Isotropic(p) => p.field_to_iso(field, mask),
            Self::B0Aligned(p) => p.field_to_net(field, mask),
        }
    }

    /// The network's output back on the scan's grid, 0 outside `mask` (the scan's mask).
    /// `net_mask` is the mask the network ran with ([`Self::mask_to_net`]).
    pub fn to_scan(&self, values: &[f64], net_mask: &[u8], mask: &[u8]) -> Vec<f64> {
        match self {
            Self::Isotropic(p) => p.to_scan(values, mask),
            Self::B0Aligned(p) => p.to_scan(values, net_mask, mask),
        }
    }
}

/// Run `network` (a field-in, map-out network: `network(field, mask, grid, b0_dir)`) on the
/// network grid that `isotropic` and `b0_aligned` call for ([`NetworkGrid::new`]), and return its
/// output on the scan's grid. When neither applies, it runs on the scan's grid as it is.
/// `b0_dir` is along the scan's voxel axes; the network gets the direction on its own grid.
pub fn run_on_network_grid<E>(
    field: &[f64],
    mask: &[u8],
    grid: &Grid,
    b0_dir: (f64, f64, f64),
    isotropic: IsotropicResampling,
    b0_aligned: B0AlignedResampling,
    network: impl FnOnce(&[f64], &[u8], &Grid, (f64, f64, f64)) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, E> {
    match NetworkGrid::new(grid, mask, b0_dir, isotropic, b0_aligned) {
        None => network(field, mask, grid, b0_dir),
        Some(plan) => {
            let net_mask = plan.mask_to_net(mask);
            let net_field = plan.field_to_net(field, mask);
            let out = network(&net_field, &net_mask, plan.grid(), plan.b0_dir(b0_dir))?;
            Ok(plan.to_scan(&out, &net_mask, mask))
        }
    }
}

/// A grid rotated so that B0 lies along its third axis, and the maps between it and the scan's
/// grid (see the module docs).
#[derive(Clone, Debug)]
pub struct B0AlignedPlan {
    scan: Grid,
    net: Grid,
    /// Network voxel index → scan voxel index: `s = M·u + t`.
    to_scan: Affine,
    /// Scan voxel index → network voxel index.
    to_net: Affine,
}

/// A 3×3 matrix and a translation, `x ↦ m·x + t`.
#[derive(Clone, Copy, Debug)]
struct Affine {
    m: [[f64; 3]; 3],
    t: [f64; 3],
}

impl Affine {
    fn apply(&self, x: [f64; 3]) -> [f64; 3] {
        let mut out = self.t;
        for (r, o) in out.iter_mut().enumerate() {
            *o += self.m[r][0] * x[0] + self.m[r][1] * x[1] + self.m[r][2] * x[2];
        }
        out
    }
}

/// The smallest rotation taking the unit vector `b` (with `b[2] > 0`) to `(0, 0, 1)`: Rodrigues'
/// formula `I + [v]× + [v]×² / (1 + c)` with `v = b × z`, `c = b · z`.
fn rotation_to_z(b: [f64; 3]) -> [[f64; 3]; 3] {
    let v = [b[1], -b[0], 0.0];
    let c = b[2];
    let k = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let k2: f64 = (0..3).map(|l| k[i][l] * k[l][j]).sum();
            r[i][j] = f64::from(u8::from(i == j)) + k[i][j] + k2 / (1.0 + c);
        }
    }
    r
}

impl B0AlignedPlan {
    /// The plan for a scan on `grid` with `mask` and B0 along `b0_dir`, or `None` when nothing is
    /// to be resampled: `mode` is [`B0AlignedResampling::Off`], B0 is within
    /// [`B0_ALIGNED_MIN_TILT_DEG`] of the third axis, or the mask is empty. `voxel_mm` is the
    /// network grid's voxel size on all three axes (the isotropic step's); `None` keeps the scan's.
    pub fn new(
        grid: &Grid,
        mask: &[u8],
        b0_dir: (f64, f64, f64),
        voxel_mm: Option<f64>,
        mode: B0AlignedResampling,
    ) -> Option<Self> {
        if mode == B0AlignedResampling::Off {
            return None;
        }
        let norm = (b0_dir.0 * b0_dir.0 + b0_dir.1 * b0_dir.1 + b0_dir.2 * b0_dir.2).sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return None;
        }
        // The networks cannot tell B0 from −B0 (the dipole kernel is even in it).
        let s = if b0_dir.2 < 0.0 { -1.0 / norm } else { 1.0 / norm };
        let b = [b0_dir.0 * s, b0_dir.1 * s, b0_dir.2 * s];
        if b[2] > cos(B0_ALIGNED_MIN_TILT_DEG.to_radians()) {
            return None;
        }
        let q = rotation_to_z(b);
        let v = [grid.vsx(), grid.vsy(), grid.vsz()];
        let w = match voxel_mm {
            Some(mm) => [mm; 3],
            None => v,
        };
        let (nx, ny, nz) = grid.dims;
        // The mask's voxel centres in the rotated frame (mm).
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if mask[i + nx * (j + ny * k)] == 0 {
                        continue;
                    }
                    let x = [i as f64 * v[0], j as f64 * v[1], k as f64 * v[2]];
                    for a in 0..3 {
                        let y = q[a][0] * x[0] + q[a][1] * x[1] + q[a][2] * x[2];
                        lo[a] = lo[a].min(y);
                        hi[a] = hi[a].max(y);
                    }
                }
            }
        }
        if lo[0] > hi[0] {
            return None;
        }
        const MARGIN: usize = 2;
        let mut dims = [0usize; 3];
        let mut y0 = [0.0; 3];
        for a in 0..3 {
            dims[a] = ((hi[a] - lo[a]) / w[a]).ceil() as usize + 1 + 2 * MARGIN;
            y0[a] = lo[a] - MARGIN as f64 * w[a];
        }
        // s = V⁻¹·Qᵀ·(W·u + y0); u = W⁻¹·(Q·V·s − y0).
        let mut to_scan = Affine { m: [[0.0; 3]; 3], t: [0.0; 3] };
        let mut to_net = Affine { m: [[0.0; 3]; 3], t: [0.0; 3] };
        for r in 0..3 {
            for c in 0..3 {
                to_scan.m[r][c] = q[c][r] * w[c] / v[r];
                to_net.m[r][c] = q[r][c] * v[c] / w[r];
            }
            to_scan.t[r] = (0..3).map(|c| q[c][r] * y0[c]).sum::<f64>() / v[r];
            to_net.t[r] = -y0[r] / w[r];
        }
        Some(Self {
            scan: *grid,
            net: Grid::new(dims[0], dims[1], dims[2], w[0], w[1], w[2]),
            to_scan,
            to_net,
        })
    }

    /// The B0-aligned grid.
    pub fn grid(&self) -> &Grid {
        &self.net
    }

    /// The mask on the network grid: interpolated, kept above 0.5.
    pub fn mask_to_net(&self, mask: &[u8]) -> Vec<u8> {
        let m: Vec<f64> = mask.iter().map(|&v| if v != 0 { 1.0 } else { 0.0 }).collect();
        self.sample_scan(&m).iter().map(|&v| u8::from(v > 0.5)).collect()
    }

    /// Wrapped phase (radians) on the network grid: masked, then interpolated in the complex
    /// domain.
    pub fn phase_to_net(&self, phase: &[f64], mask: &[u8]) -> Vec<f64> {
        let (re, im): (Vec<f64>, Vec<f64>) = phase
            .iter()
            .zip(mask)
            .map(|(&p, &m)| if m != 0 { (cos(p), sin(p)) } else { (1.0, 0.0) })
            .unzip();
        let (re, im) = (self.sample_scan(&re), self.sample_scan(&im));
        re.iter().zip(&im).map(|(&r, &i)| if r == 0.0 && i == 0.0 { 0.0 } else { atan2(i, r) }).collect()
    }

    /// A field on the network grid: `S(f·m) / S(m)` inside the network grid's mask, 0 outside it.
    pub fn field_to_net(&self, field: &[f64], mask: &[u8]) -> Vec<f64> {
        let (fm, m): (Vec<f64>, Vec<f64>) =
            field.iter().zip(mask).map(|(&f, &m)| if m != 0 { (f, 1.0) } else { (0.0, 0.0) }).unzip();
        let (fm, m) = (self.sample_scan(&fm), self.sample_scan(&m));
        fm.iter().zip(&m).map(|(&f, &w)| if w > 0.5 { f / w } else { 0.0 }).collect()
    }

    /// A map on the network grid back on the scan's grid: normalised interpolation weighted by
    /// `net_mask`, then 0 outside `mask`.
    pub fn to_scan(&self, values: &[f64], net_mask: &[u8], mask: &[u8]) -> Vec<f64> {
        let (vm, m): (Vec<f64>, Vec<f64>) =
            values.iter().zip(net_mask).map(|(&v, &m)| if m != 0 { (v, 1.0) } else { (0.0, 0.0) }).unzip();
        let (vm, m) = (self.sample_net(&vm), self.sample_net(&m));
        vm.iter()
            .zip(&m)
            .zip(mask)
            .map(|((&v, &w), &k)| if k != 0 && w > 0.0 { v / w } else { 0.0 })
            .collect()
    }

    /// A scan-grid volume sampled at the network grid's voxels.
    fn sample_scan(&self, data: &[f64]) -> Vec<f64> {
        resample(data, self.scan.dims, self.net.dims, &self.to_scan)
    }

    /// A network-grid volume sampled at the scan grid's voxels.
    fn sample_net(&self, data: &[f64]) -> Vec<f64> {
        resample(data, self.net.dims, self.scan.dims, &self.to_net)
    }
}

/// Resampling of a column-major `src`-sized volume at `map(u)` for every voxel `u` of a
/// `dst`-sized grid by cubic convolution ([`keys_cubic`]), separable along the source axes.
/// Samples outside the source count as 0.
fn resample(data: &[f64], src: (usize, usize, usize), dst: (usize, usize, usize), map: &Affine) -> Vec<f64> {
    let (nx, ny, nz) = src;
    assert_eq!(data.len(), nx * ny * nz, "data length does not match dims");
    let (dx, dy, dz) = dst;
    let mut out = vec![0.0; dx * dy * dz];
    const R: isize = 2;
    // The taps along one axis at coordinate `c`: up to 4 (index, weight), inside the source.
    let taps = |c: f64, n: usize| -> ([(usize, f64); 4], usize) {
        let mut t = [(0usize, 0.0f64); 4];
        let mut len = 0;
        if c <= -(R as f64) || c >= (n as isize - 1 + R) as f64 {
            return (t, 0);
        }
        let c0 = c.floor();
        let f = c - c0;
        let c0 = c0 as isize;
        for o in (1 - R)..=R {
            let idx = c0 + o;
            if idx < 0 || idx >= n as isize {
                continue;
            }
            let w = keys_cubic(o as f64 - f);
            t[len] = (idx as usize, w);
            len += 1;
        }
        (t, len)
    };
    for k in 0..dz {
        for j in 0..dy {
            for i in 0..dx {
                let s = map.apply([i as f64, j as f64, k as f64]);
                let (tx, lx) = taps(s[0], nx);
                let (ty, ly) = taps(s[1], ny);
                let (tz, lz) = taps(s[2], nz);
                if lx == 0 || ly == 0 || lz == 0 {
                    continue;
                }
                let mut acc = 0.0;
                for &(cz, wz) in &tz[..lz] {
                    for &(cy, wy) in &ty[..ly] {
                        let row = nx * (cy + ny * cz);
                        let mut a = 0.0;
                        for &(cx, wx) in &tx[..lx] {
                            a += wx * data[cx + row];
                        }
                        acc += wz * wy * a;
                    }
                }
                out[i + dx * (j + dy * k)] = acc;
            }
        }
    }
    out
}

/// Keys' cubic convolution kernel with `a = −0.5` at distance `x` (voxels) (Keys 1981,
/// doi:10.1109/TASSP.1981.1163711): exact for quadratics, and it keeps more fine detail than
/// linear interpolation does.
fn keys_cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tilted(deg: f64) -> (f64, f64, f64) {
        let t = deg.to_radians();
        (0.0, t.sin(), t.cos())
    }

    /// The rotation takes B0 to the third axis and is orthonormal.
    #[test]
    fn rotation_takes_b0_to_the_third_axis() {
        let n = (0.3f64 * 0.3 + 0.2 * 0.2 + 0.9 * 0.9).sqrt();
        let b = [0.3 / n, -0.2 / n, 0.9 / n];
        let q = rotation_to_z(b);
        for (r, want) in q.iter().zip([0.0, 0.0, 1.0]) {
            let got = r[0] * b[0] + r[1] * b[1] + r[2] * b[2];
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        for i in 0..3 {
            for j in 0..3 {
                let d: f64 = (0..3).map(|l| q[i][l] * q[j][l]).sum();
                assert!((d - f64::from(u8::from(i == j))).abs() < 1e-12);
            }
        }
    }

    /// Below the minimum tilt, with `Off`, or with an empty mask, nothing is resampled; B0 along
    /// −z counts as along z.
    #[test]
    fn plan_only_for_a_tilt_above_the_minimum() {
        let g = Grid::new(6, 6, 6, 1.0, 1.0, 1.0);
        let m = vec![1u8; 216];
        let r = B0AlignedResampling::Rotate;
        assert!(B0AlignedPlan::new(&g, &m, (0.0, 0.0, 1.0), None, r).is_none());
        assert!(B0AlignedPlan::new(&g, &m, (0.0, 0.0, -1.0), None, r).is_none());
        assert!(B0AlignedPlan::new(&g, &m, tilted(B0_ALIGNED_MIN_TILT_DEG - 0.1), None, r).is_none());
        assert!(B0AlignedPlan::new(&g, &m, tilted(10.0), None, B0AlignedResampling::Off).is_none());
        assert!(B0AlignedPlan::new(&g, &[0; 216], tilted(10.0), None, r).is_none());
        let (x, y, z) = tilted(10.0);
        assert!(B0AlignedPlan::new(&g, &m, (-x, -y, -z), None, r).is_some());
        assert!(B0AlignedPlan::new(&g, &m, tilted(B0_ALIGNED_MIN_TILT_DEG + 0.1), None, r).is_some());
    }

    /// The grid keeps the scan's voxel sizes (or takes the isotropic step's) and covers the mask
    /// with two voxels to spare.
    #[test]
    fn grid_covers_the_mask_at_the_requested_voxel_size() {
        let g = Grid::new(10, 10, 5, 1.0, 1.0, 2.0);
        let m = vec![1u8; 500];
        let p = B0AlignedPlan::new(&g, &m, tilted(30.0), None, B0AlignedResampling::Rotate).unwrap();
        assert_eq!(p.grid().voxel_size, (1.0, 1.0, 2.0));
        let p = B0AlignedPlan::new(&g, &m, tilted(30.0), Some(1.0), B0AlignedResampling::Rotate).unwrap();
        assert_eq!(p.grid().voxel_size, (1.0, 1.0, 1.0));
        // Every mask voxel maps inside the network grid, at least two voxels from its edge.
        for k in 0..5 {
            for j in 0..10 {
                for i in 0..10 {
                    let u = p.to_net.apply([i as f64, j as f64, k as f64]);
                    let d = [p.net.nx(), p.net.ny(), p.net.nz()];
                    for a in 0..3 {
                        assert!(u[a] >= 2.0 - 1e-9 && u[a] <= (d[a] - 3) as f64 + 1e-9, "{u:?} in {d:?}");
                    }
                }
            }
        }
    }

    /// A linear field survives the round trip inside the mask away from its edge (cubic
    /// convolution is exact for it; the mask's edge, through the normalisation, moves it by under
    /// 1e-6 there), and the output is 0 outside the mask.
    #[test]
    fn linear_field_round_trips_and_output_is_masked() {
        let (nx, ny, nz) = (16, 16, 16);
        let g = Grid::new(nx, ny, nz, 1.0, 1.0, 1.5);
        let n = nx * ny * nz;
        let idx = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
        let mut mask = vec![0u8; n];
        let mut field = vec![0.0; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let inside = (2..14).contains(&i) && (2..14).contains(&j) && (2..14).contains(&k);
                    mask[idx(i, j, k)] = u8::from(inside);
                    field[idx(i, j, k)] = 0.1 * i as f64 - 0.05 * j as f64 + 0.2 * k as f64;
                }
            }
        }
        let out = run_on_network_grid(
            &field, &mask, &g, tilted(20.0), IsotropicResampling::Off, B0AlignedResampling::Rotate,
            |f, m, grid, b| {
                assert_eq!(b, (0.0, 0.0, 1.0));
                assert_eq!((f.len(), m.len()), (grid.n_total(), grid.n_total()));
                Ok::<_, ()>(f.to_vec())
            },
        )
        .unwrap();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let v = idx(i, j, k);
                    let core = (5..11).contains(&i) && (5..11).contains(&j) && (5..11).contains(&k);
                    if mask[v] == 0 {
                        assert_eq!(out[v], 0.0);
                    } else if core {
                        assert!((out[v] - field[v]).abs() < 1e-5, "({i},{j},{k}): {} vs {}", out[v], field[v]);
                    } else {
                        // At the mask's edge: within the field's range, not pulled towards 0.
                        assert!(out[v] > -1.0 && (out[v] - field[v]).abs() < 0.5, "({i},{j},{k}): {} vs {}", out[v], field[v]);
                    }
                }
            }
        }
    }

    /// Phase is interpolated in the complex domain: a constant phase next to the wrap stays there.
    #[test]
    fn phase_is_interpolated_across_the_wrap() {
        let g = Grid::new(8, 8, 8, 1.0, 1.0, 1.0);
        let mask = vec![1u8; 512];
        let phase: Vec<f64> = (0..512).map(|i| if i % 2 == 0 { 3.1 } else { -3.1 }).collect();
        let p = B0AlignedPlan::new(&g, &mask, tilted(15.0), None, B0AlignedResampling::Rotate).unwrap();
        let net_mask = p.mask_to_net(&mask);
        for (ph, m) in p.phase_to_net(&phase, &mask).iter().zip(&net_mask) {
            if *m != 0 {
                assert!(ph.abs() > 3.0, "{ph}");
            }
        }
    }

    /// Below the minimum tilt the network sees the scan's own arrays, or #510's isotropic grid.
    #[test]
    fn untilted_scans_run_as_before() {
        let g = Grid::new(2, 2, 2, 1.0, 1.0, 2.0);
        let b = (0.0, 0.0, 1.0);
        let out = run_on_network_grid(&[1.0; 8], &[1; 8], &g, b, IsotropicResampling::Off, B0AlignedResampling::Rotate, |f, _, grid, _| {
            assert_eq!(grid.dims, (2, 2, 2));
            Ok::<_, ()>(f.iter().map(|v| v * 2.0).collect())
        })
        .unwrap();
        assert_eq!(out, vec![2.0; 8]);
        let plan = NetworkGrid::new(&g, &[1; 8], b, IsotropicResampling::FinestVoxel, B0AlignedResampling::Rotate);
        assert!(matches!(plan, Some(NetworkGrid::Isotropic(_))));
        let plan = NetworkGrid::new(&g, &[1; 8], tilted(10.0), IsotropicResampling::FinestVoxel, B0AlignedResampling::Rotate);
        let Some(NetworkGrid::B0Aligned(p)) = plan else { panic!("expected a B0-aligned grid") };
        assert_eq!(p.grid().voxel_size, (1.0, 1.0, 1.0));
    }
}
