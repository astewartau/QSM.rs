//! Isotropic resampling around deep-learning networks trained on isotropic voxels.
//!
//! The networks below work in voxel units (convolutions, a learned Laplacian, a learned background
//! model) and were trained on (near) 1 mm isotropic data. On an anisotropic grid they see the field
//! squeezed along the long axis, so what they learned as background or as the dipole pattern no
//! longer matches it. [`run_isotropic`] runs such a network on an isotropic grid at the scan's
//! finest voxel size and takes its output back to the scan's grid. The networks that use it, each
//! through its pipeline runner, and on by default ([`IsotropicResampling::FinestVoxel`]):
//!
//! - **iQSM+**: parity with the authors' code, which resamples whenever the grid is anisotropic
//!   (`sunhongfu/iQSM_Plus` `inference.py:483-528` and `:601-630` @1ff4c1f; MATLAB
//!   `legacy/matlab/iQSM_plus.m:175-210`). Without it the port departs from its original on such
//!   data.
//! - **QSMGAN**: its authors zoom 0.8×0.8×1 mm scans to 0.8 mm isotropic and back
//!   (`utils/data.py:201,221`, `predict.py:112`); the same here.
//! - **iQSM, iQFM**: as iQSM's MATLAB demo (`demo_single_echo.m:52-60`); its Python does not
//!   resample.
//! - **QSMnet, MoDL-QSM**: their authors require 1 mm isotropic input (QSMnet: before phase
//!   processing; MoDL-QSM's `inter_data`, by k-space, to 1 mm). This step is the part of that the
//!   network's stage can do: isotropic, at the finest voxel size, linear.
//! - **NeXtQSM, BFRnet, IR2QSM**: a deviation from the originals, which run on the scan's grid.
//!
//! The measured reason is in [`IsotropicResampling`]; `Off` keeps each port's own behaviour.
//!
//! # What is done (the authors' iQSM+ steps)
//!
//! - **When:** only if rounding `n·v / min(v)` changes the size of some axis, the authors'
//!   criterion (`inference.py:490-491`, `iQSM_plus.m`'s `interp_flag`). An isotropic grid, or one
//!   anisotropic by less than half a voxel across the volume, runs unchanged, bit for bit.
//! - **Grid:** `round(n·v / min(v))` voxels per axis at `min(v)` mm.
//! - **Interpolation:** linear, corner-aligned: `scipy.ndimage.zoom(·, order=1)` (its default
//!   `grid_mode=False`), whose first and last samples sit on the input's first and last. Separable,
//!   so it is done one axis at a time. Wrapped phase is masked and interpolated in the complex
//!   domain (`angle(zoom(exp(iφ)))`, `inference.py:213-227` after `phase * mask` at `:470`); the
//!   mask is interpolated linearly and kept where it is above 0.5 (`:230-236`, `:533`).
//! - **Back:** the network's output is zoomed back linearly to exactly the scan's size
//!   (`inference.py:601-630`, which zooms by `min(v)/v` and then crops or pads to the scan's size;
//!   the corner-aligned mapping to that size is the same samples) and set to 0 outside the scan's
//!   mask, as every network here masks its output.
//!
//! A field (not phase) is interpolated as `zoom(f·m) / zoom(m)` inside the resampled mask
//! (normalised interpolation), so the voxels at the mask's edge are not pulled towards the zeros
//! outside it. The authors' iQSM+ code has no field input to follow.
//!
//! Memory and time grow with the isotropic grid: ×2 for 1×1×2 mm voxels.

use crate::grid::Grid;

/// Whether a deep-learning network trained on isotropic voxels runs on an isotropic grid
/// ([`run_isotropic`]).
///
/// The default resamples, for every network that takes it: on anisotropic data the networks
/// otherwise leave a slow residual (iQFM, BFRnet) or a broad shading (iQSM, iQSM+, NeXtQSM) and
/// streak through-plane (QSMnet, QSMGAN, IR2QSM, MoDL-QSM).
///
/// Measured on the QSM-CI simulated head with every two slices averaged (1×1×2 mm), against its
/// truth averaged the same way (`tests/dl_models.rs`, `test_dl_isotropic_*`, CI run of 48471ed):
/// NRMSE (normalised by the truth's range) and correlation, `Off` → `FinestVoxel`.
///
/// | network | NRMSE | correlation |
/// |---|---|---|
/// | iQFM (local field) | 1.6 % → 0.6 % | 0.32 → 0.70 |
/// | BFRnet (local field) | 1.0 % → 0.5 % | 0.46 → 0.78 |
/// | NeXtQSM | 1.5 % → 0.7 % | 0.31 → 0.70 |
/// | iQSM | 1.1 % → 0.7 % | 0.29 → 0.67 |
/// | iQSM+ | 1.0 % → 0.7 % | 0.34 → 0.60 |
/// | IR2QSM | 0.7 % → 0.4 % | 0.64 → 0.90 |
/// | QSMnet | 0.6 % → 0.5 % | 0.73 → 0.85 |
/// | MoDL-QSM | 0.6 % → 0.5 % | 0.81 → 0.83 |
/// | QSMGAN | 0.7 % → 0.7 % (lower, under 0.05 %) | 0.72 → 0.72 |
///
/// The same pattern held on in-vivo 1×1×2 mm and 0.75×0.75×1 mm scans: with the step, every
/// network came back to its level on the same subject's 1 mm scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IsotropicResampling {
    /// Run on an isotropic grid at the finest voxel size when the grid is anisotropic, and take the
    /// output back to the scan's grid (default).
    #[default]
    FinestVoxel,
    /// Run on the scan's grid, as every original but iQSM+'s does (for parity with them).
    Off,
}

/// The isotropic grid a network runs on, for one scan grid.
#[derive(Clone, Debug)]
pub struct IsotropicPlan {
    scan: Grid,
    iso: Grid,
}

impl IsotropicPlan {
    /// The plan for `grid`, or `None` when nothing is to be resampled: `mode` is
    /// [`IsotropicResampling::Off`], or no axis changes size (see the module docs).
    pub fn new(grid: &Grid, mode: IsotropicResampling) -> Option<Self> {
        if mode == IsotropicResampling::Off {
            return None;
        }
        let v = [grid.vsx(), grid.vsy(), grid.vsz()];
        let n = [grid.nx(), grid.ny(), grid.nz()];
        let vmin = v.iter().cloned().fold(f64::INFINITY, f64::min);
        let m: Vec<usize> = (0..3).map(|a| ((n[a] as f64) * v[a] / vmin).round().max(1.0) as usize).collect();
        if m == n {
            return None;
        }
        Some(Self { scan: *grid, iso: Grid::new(m[0], m[1], m[2], vmin, vmin, vmin) })
    }

    /// The isotropic grid.
    pub fn grid(&self) -> &Grid {
        &self.iso
    }

    fn scan_dims(&self) -> [usize; 3] {
        [self.scan.nx(), self.scan.ny(), self.scan.nz()]
    }

    fn iso_dims(&self) -> [usize; 3] {
        [self.iso.nx(), self.iso.ny(), self.iso.nz()]
    }

    /// The mask on the isotropic grid: interpolated linearly, kept above 0.5.
    pub fn mask_to_iso(&self, mask: &[u8]) -> Vec<u8> {
        let m: Vec<f64> = mask.iter().map(|&v| if v != 0 { 1.0 } else { 0.0 }).collect();
        zoom_linear(&m, self.scan_dims(), self.iso_dims()).iter().map(|&v| u8::from(v > 0.5)).collect()
    }

    /// Wrapped phase (radians) on the isotropic grid: masked, then interpolated in the complex
    /// domain, as the iQSM+ authors do.
    pub fn phase_to_iso(&self, phase: &[f64], mask: &[u8]) -> Vec<f64> {
        let (re, im): (Vec<f64>, Vec<f64>) = phase
            .iter()
            .zip(mask)
            .map(|(&p, &m)| if m != 0 { (p.cos(), p.sin()) } else { (1.0, 0.0) })
            .unzip();
        let (sd, id) = (self.scan_dims(), self.iso_dims());
        let (re, im) = (zoom_linear(&re, sd, id), zoom_linear(&im, sd, id));
        re.iter().zip(&im).map(|(&r, &i)| i.atan2(r)).collect()
    }

    /// A field (or any real map defined inside `mask`) on the isotropic grid: normalised linear
    /// interpolation, `zoom(f·m) / zoom(m)`, inside the isotropic mask and 0 outside it.
    pub fn field_to_iso(&self, field: &[f64], mask: &[u8]) -> Vec<f64> {
        let (fm, m): (Vec<f64>, Vec<f64>) =
            field.iter().zip(mask).map(|(&f, &m)| if m != 0 { (f, 1.0) } else { (0.0, 0.0) }).unzip();
        let (sd, id) = (self.scan_dims(), self.iso_dims());
        let (fm, m) = (zoom_linear(&fm, sd, id), zoom_linear(&m, sd, id));
        fm.iter().zip(&m).map(|(&f, &w)| if w > 0.5 { f / w } else { 0.0 }).collect()
    }

    /// A map on the isotropic grid back on the scan's grid: linear, then 0 outside `mask`.
    pub fn to_scan(&self, values: &[f64], mask: &[u8]) -> Vec<f64> {
        let out = zoom_linear(values, self.iso_dims(), self.scan_dims());
        out.iter().zip(mask).map(|(&v, &m)| if m != 0 { v } else { 0.0 }).collect()
    }
}

/// Run `network` (a field-in, map-out network: `network(field, mask, grid)`) on an isotropic grid
/// when `mode` and the grid call for it ([`IsotropicPlan::new`]), and return its output on the
/// scan's grid. Otherwise run it on the scan's grid as it is.
pub fn run_isotropic<E>(
    field: &[f64],
    mask: &[u8],
    grid: &Grid,
    mode: IsotropicResampling,
    network: impl FnOnce(&[f64], &[u8], &Grid) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, E> {
    match IsotropicPlan::new(grid, mode) {
        None => network(field, mask, grid),
        Some(plan) => {
            let iso_mask = plan.mask_to_iso(mask);
            let iso_field = plan.field_to_iso(field, mask);
            let out = network(&iso_field, &iso_mask, plan.grid())?;
            Ok(plan.to_scan(&out, mask))
        }
    }
}

/// Corner-aligned linear zoom of a column-major `(nx, ny, nz)` volume from `from` to `to` voxels:
/// `scipy.ndimage.zoom(·, order=1)` with `grid_mode=False`, applied one axis at a time.
fn zoom_linear(data: &[f64], from: [usize; 3], to: [usize; 3]) -> Vec<f64> {
    assert_eq!(data.len(), from.iter().product::<usize>(), "data length does not match dims");
    let mut out = data.to_vec();
    let mut dims = from;
    for axis in 0..3 {
        if dims[axis] != to[axis] {
            (out, dims) = zoom_axis(&out, dims, axis, to[axis]);
        }
    }
    out
}

fn zoom_axis(data: &[f64], dims: [usize; 3], axis: usize, m: usize) -> (Vec<f64>, [usize; 3]) {
    let n = dims[axis];
    let mut new_dims = dims;
    new_dims[axis] = m;
    // Column-major: axis 0 is fastest.
    let stride: usize = dims[..axis].iter().product();
    let outer: usize = dims[axis + 1..].iter().product();
    let scale = if m > 1 { (n - 1) as f64 / (m - 1) as f64 } else { 0.0 };
    let taps: Vec<(usize, usize, f64)> = (0..m)
        .map(|o| {
            let x = o as f64 * scale;
            let i0 = (x.floor() as usize).min(n - 1);
            let i1 = (i0 + 1).min(n - 1);
            (i0, i1, x - i0 as f64)
        })
        .collect();
    let mut out = vec![0.0; new_dims.iter().product()];
    for k in 0..outer {
        let (src, dst) = (k * n * stride, k * m * stride);
        for (o, &(i0, i1, t)) in taps.iter().enumerate() {
            for s in 0..stride {
                let a = data[src + i0 * stride + s];
                let b = data[src + i1 * stride + s];
                out[dst + o * stride + s] = a + t * (b - a);
            }
        }
    }
    (out, new_dims)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An isotropic grid, and one whose rounded isotropic size equals its own, are not resampled;
    /// `Off` never is.
    #[test]
    fn plan_follows_the_authors_size_criterion() {
        assert!(IsotropicPlan::new(&Grid::new(8, 8, 8, 1.0, 1.0, 1.0), IsotropicResampling::FinestVoxel).is_none());
        // 1.02 mm over 8 voxels rounds back to 8.
        assert!(IsotropicPlan::new(&Grid::new(8, 8, 8, 1.0, 1.0, 1.02), IsotropicResampling::FinestVoxel).is_none());
        assert!(IsotropicPlan::new(&Grid::new(8, 8, 4, 1.0, 1.0, 2.0), IsotropicResampling::Off).is_none());
        let p = IsotropicPlan::new(&Grid::new(8, 6, 4, 1.0, 1.0, 2.0), IsotropicResampling::FinestVoxel).unwrap();
        assert_eq!((p.grid().nx(), p.grid().ny(), p.grid().nz()), (8, 6, 8));
        assert_eq!((p.grid().vsx(), p.grid().vsy(), p.grid().vsz()), (1.0, 1.0, 1.0));
        let p = IsotropicPlan::new(&Grid::new(4, 4, 3, 0.75, 0.75, 1.0), IsotropicResampling::FinestVoxel).unwrap();
        assert_eq!((p.grid().nx(), p.grid().ny(), p.grid().nz(), p.grid().vsz()), (4, 4, 4, 0.75));
    }

    /// The zoom is scipy's `zoom(·, order=1)`: `zoom([0, 1, 4], 5/3, order=1)` is
    /// `[0, 0.5, 1, 2.5, 4]` (corner-aligned, first and last samples kept), along any axis.
    #[test]
    fn zoom_is_scipys_corner_aligned_linear_zoom() {
        let want = [0.0, 0.5, 1.0, 2.5, 4.0];
        for axis in 0..3 {
            let (mut from, mut to) = ([1, 1, 1], [1, 1, 1]);
            from[axis] = 3;
            to[axis] = 5;
            let out = zoom_linear(&[0.0, 1.0, 4.0], from, to);
            assert_eq!(out, want, "axis {axis}");
        }
        // Down again: the samples land back on the originals.
        assert_eq!(zoom_linear(&want, [1, 1, 5], [1, 1, 3]), vec![0.0, 1.0, 4.0]);
    }

    /// A field linear along the long axis survives the round trip exactly where the mask is whole,
    /// next to a hole in the mask it stays within the field's range (the normalised interpolation
    /// does not pull it towards the zeros outside), and the output is 0 outside the mask.
    #[test]
    fn linear_field_round_trips_and_output_is_masked() {
        let grid = Grid::new(4, 3, 5, 1.0, 1.0, 2.0);
        let n = 60;
        let field: Vec<f64> = (0..n).map(|i| (i / 12) as f64 * 0.1 + 1.0).collect();
        let mut mask = vec![1u8; n];
        mask[0] = 0;
        let out = run_isotropic(&field, &mask, &grid, IsotropicResampling::FinestVoxel, |f, m, g| {
            assert_eq!((g.nz(), f.len(), m.len()), (10, 120, 120));
            Ok::<_, ()>(f.to_vec())
        })
        .unwrap();
        assert_eq!(out[0], 0.0);
        for i in 1..n {
            if i % 12 == 0 {
                // The hole's column (x = y = 0).
                assert!((out[i] - field[i]).abs() < 0.05, "voxel {i}: {} vs {}", out[i], field[i]);
            } else {
                assert!((out[i] - field[i]).abs() < 1e-12, "voxel {i}: {} vs {}", out[i], field[i]);
            }
        }
    }

    /// Phase is interpolated in the complex domain: halfway between +3 and −3 rad (across the wrap)
    /// is π, not 0.
    #[test]
    fn phase_is_interpolated_across_the_wrap() {
        let p = IsotropicPlan::new(&Grid::new(1, 1, 2, 1.0, 1.0, 2.0), IsotropicResampling::FinestVoxel).unwrap();
        let iso = p.phase_to_iso(&[3.0, -3.0], &[1, 1]);
        assert_eq!(iso.len(), 4);
        assert!((iso[0] - 3.0).abs() < 1e-12 && (iso[3] + 3.0).abs() < 1e-12);
        assert!(iso[1].abs() > 3.0 && iso[2].abs() > 3.0, "{iso:?}");
    }

    /// Without resampling the network sees the scan's own arrays.
    #[test]
    fn off_runs_on_the_scan_grid() {
        let grid = Grid::new(2, 2, 2, 1.0, 1.0, 2.0);
        let out = run_isotropic(&[1.0; 8], &[1; 8], &grid, IsotropicResampling::Off, |f, _, g| {
            assert_eq!(g.nz(), 2);
            Ok::<_, ()>(f.iter().map(|v| v * 2.0).collect())
        })
        .unwrap();
        assert_eq!(out, vec![2.0; 8]);
    }
}
