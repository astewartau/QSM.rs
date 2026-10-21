//! TFI (preconditioned Total Field Inversion)
//!
//! Single-step QSM: inverts the total field, before background removal, over the whole field of
//! view. Background sources outside the mask are part of the solution, made cheap to reach by a
//! preconditioner `P`, and the susceptibility is `χ = P·y`:
//!
//! min_y ||wG ∇(P y)||₁ + 2λ ||m (D P y − f)||²₂
//!
//! # What follows which source
//!
//! Cornell's own TFI script (`TFI_L1.m`) is not public. The 2024.11.26 MEDI toolbox has the TFI
//! solver inside `MEDI_L1.m`: when `RDF.mat` holds a preconditioner `P` (`parse_QSM_input.m`),
//! `MEDI_L1` solves for `y` with `χ = P·y`. This port follows that code line for line:
//!
//! - **2024 `MEDI_L1.m` and its helpers** (`fgrad.m`, `bdiv.m`, `gradient_mask.m`,
//!   `dataterm_mask.m`, `cgsolve.m`, `dipole_kernel.m`): the `'linear'` data term (and the
//!   toolbox's default exponential one, as an option), the data weight `m` from `N_std`, the edge mask `wG` and then `wG.*Mask`
//!   (no regularisation outside the mask), the lagged-diffusivity weight
//!   `1/sqrt(|wG ∇(P y)|² + 1e-6·P²)` (epsilon scaled by `P²`), the operator
//!   `PH(reg(P dx)) + 2λ·PH(Dconv(|w|² Dconv(P dx)))`, the right-hand side, the Gauss-Newton
//!   stop `||dy||/||y||`, MERIT, the output `P y` in ppm masked by `Mask`, and the defaults of
//!   `parse_QSM_input.m` (λ = 1000, MERIT on, 10 Gauss-Newton and 100 CG iterations, tolerances
//!   0.1 and 0.01, `percentage` 0.9).
//! - **Liu et al. 2017**, for what the toolbox does not settle for TFI: `P = 1` inside the mask
//!   and `P_B = 30` outside (eq. 3; 30 is the paper's in-vivo value); the input is the total
//!   field over the whole field of view, so there is no SMV step (an SMV high-pass would remove
//!   the background TFI is meant to fit); and the data term is the linear one of eq. 5, which is
//!   `MEDI_L1`'s `'linear'` option rather than its exponential default. (With the exponential
//!   term, `MEDI_L1` itself fails on in-vivo total fields in radians: the field wraps inside
//!   `exp(i·)`. Set `linear: false` to run the toolbox default.)
//!
//! Not ported: the R2*-based preconditioner (eq. 4), zero padding and the CSF zero reference.
//!
//! # Units
//! Like the other inversions, `tfi` takes the field in ppm and returns ppm. `MEDI_L1` works on the
//! field in radians accumulated over the echo spacing (`delta_TE`) at `CF = γ·B0`; the field is
//! converted with `2π·CF·delta_TE·1e-6` first and back at the end, as `MEDI_L1.m` does. The
//! result depends on this scale, so `b0` and `te` are scan parameters filled from metadata.
//!
//! # Magnitude and data weight
//! As for [`medi`](super::medi): given the echo magnitudes ([`MediMagnitude::Echoes`]), the edge
//! mask uses their root sum of squares (`iMag = sqrt(sum(abs(iField).^2,4))`) and the data weight
//! `m = Mask./N_std` (mean 1 in the mask) uses `Fit_ppm_complex.m`'s noise map
//! ([`fit_ppm_complex_noise`](crate::utils::fit_ppm_complex_noise)), as MEDI's pipeline makes
//! them. Given only a combined magnitude ([`MediMagnitude::Combined`]) there is no noise map:
//! the data weight is the mask, and a warning is printed.
//!
//! Reference:
//! Liu, Z., Kee, Y., Zhou, D., Wang, Y., Spincemaille, P. (2017). "Preconditioned total field
//! inversion (TFI) method for quantitative susceptibility mapping." Magnetic Resonance in
//! Medicine, 78(1):303-315. https://doi.org/10.1002/mrm.26331
//!
//! Reference implementation: MEDI toolbox 2024.11.26 (Weill Cornell), `functions/MEDI_L1.m`.

use num_complex::Complex64;
use crate::fft::Fft3dWorkspace;
use crate::kernels::dipole::dipole_kernel;
use crate::Grid;

use super::medi::{bdiv, cgsolve, dataterm_mask, dconv, fgrad, gradient_mask, MediMagnitude};

/// TFI parameters (2024 `MEDI_L1.m` / `parse_QSM_input.m` defaults; `P_B` and the linear data
/// term from Liu et al. 2017)
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Debug)]
pub struct TfiParams {
    /// Weight of the data-fidelity term (`'lambda'`): larger fits the data more closely
    pub lambda: f64,
    /// Preconditioner outside the mask, `P_B` (1 inside); Liu et al. 2017 use 30 in vivo
    pub precond: f64,
    /// MERIT: reweight the noise by the data residual after each iteration (`'merit'`)
    pub merit: bool,
    /// Linear data term `||m (D P y − f)||²` (`'linear'`, Liu et al. 2017 eq. 5); `false` gives
    /// `MEDI_L1`'s default exponential term `||m (exp(i D P y) − exp(i f))||²`
    pub linear: bool,
    /// Data weighting: 0 uniform (1 everywhere), 1 SNR (`mask / n_std`, mean 1 in the mask)
    pub data_weighting: i32,
    /// Edge fraction for the gradient mask (`'percentage'`)
    pub percentage: f64,
    /// CG relative residual tolerance
    pub cg_tol: f64,
    /// Maximum CG iterations per Gauss-Newton step
    pub cg_max_iter: usize,
    /// Maximum Gauss-Newton iterations
    pub max_iter: usize,
    /// Stop when ||dy|| / ||y|| falls below this
    pub tol: f64,
    /// Field strength in Tesla (scan parameter, for the radian conversion)
    pub b0: f64,
    /// Echo spacing in seconds, `TE(2) − TE(1)`, or the echo time for one echo (scan parameter,
    /// for the radian conversion)
    pub te: f64,
}

impl Default for TfiParams {
    fn default() -> Self {
        Self {
            lambda: 1000.0,
            precond: 30.0,
            merit: true,
            linear: true,
            data_weighting: 1,
            percentage: 0.9,
            cg_tol: 0.01,
            cg_max_iter: 100,
            max_iter: 10,
            tol: 0.1,
            b0: 3.0,
            te: 0.005,
        }
    }
}

/// Preconditioned total field inversion (2024 `MEDI_L1.m` with a preconditioner)
///
/// # Arguments
/// * `total_field` - Total field in ppm, before background removal (nx * ny * nz)
/// * `mask` - Binary mask (nx * ny * nz), 1 = brain: `P = 1` and the data are fitted here
/// * `magnitude` - Echo magnitudes, or a combined magnitude (see module docs)
/// * `grid` - Volume grid (dimensions and voxel sizes)
/// * `bdir` - B0 field direction
/// * `params` - TFI parameters, including field strength and echo spacing
/// * `progress` - Progress callback `(current_step, total_steps)` over CG iterations
///
/// # Returns
/// Susceptibility `P·y` in ppm, zero outside the mask
pub fn tfi(
    total_field: &[f64],
    mask: &[u8],
    magnitude: MediMagnitude,
    grid: &Grid,
    bdir: (f64, f64, f64),
    params: &TfiParams,
    progress: impl FnMut(usize, usize),
) -> Vec<f64> {
    let n = grid.n_total();
    // iMag = sqrt(sum(abs(iField).^2,4)); [~, N_std] = Fit_ppm_complex(iField)
    let (imag, n_std) = match magnitude {
        MediMagnitude::Echoes(m, n_echoes) => {
            assert_eq!(m.len(), n * n_echoes, "magnitude is not n_echoes volumes");
            let imag = (0..n)
                .map(|i| (0..n_echoes).map(|e| m[i + n * e].powi(2)).sum::<f64>().sqrt())
                .collect();
            (imag, Some(crate::utils::fit_ppm_complex_noise(m, n_echoes)))
        }
        MediMagnitude::Combined(m) => {
            eprintln!(
                "warning: TFI was given a combined magnitude, not the echo magnitudes, so it has \
                 no noise map (Fit_ppm_complex N_std) and weights the data uniformly"
            );
            (m.to_vec(), None)
        }
    };
    tfi_l1(total_field, mask, &imag, n_std.as_deref(), grid, bdir, params, progress)
}

/// `MEDI_L1.m` with the preconditioner, on an `iMag` and an optional `N_std` (uniform when `None`)
#[allow(clippy::too_many_arguments)]
fn tfi_l1(
    total_field: &[f64],
    mask: &[u8],
    magnitude: &[f64],
    n_std: Option<&[f64]>,
    grid: &Grid,
    bdir: (f64, f64, f64),
    params: &TfiParams,
    mut progress: impl FnMut(usize, usize),
) -> Vec<f64> {
    let n = grid.n_total();
    let vs = [grid.vsx(), grid.vsy(), grid.vsz()];
    let mut fft = Fft3dWorkspace::new(grid.nx(), grid.ny(), grid.nz());
    let mut buf = vec![Complex64::new(0.0, 0.0); n];

    // ppm -> radians over delta_TE; MEDI_L1 converts back with x/(2*pi*delta_TE*CF)*1e6.
    let cf = 42.576e6 * params.b0;
    let ppm_to_rad = 2.0 * std::f64::consts::PI * params.te * cf * 1e-6;
    let rdf: Vec<f64> = total_field.iter().map(|&f| f * ppm_to_rad).collect();

    let mask: Vec<bool> = mask.iter().map(|&m| m != 0).collect();
    // P = 1*Mask + P_B*(1-Mask) (Liu et al. 2017, eq. 3). P is real, so PH = P.
    let p: Vec<f64> = mask.iter().map(|&m| if m { 1.0 } else { params.precond }).collect();

    // N_std = N_std.*Mask; tempn = N_std
    let mut n_std: Vec<f64> = (0..n)
        .map(|i| if mask[i] { n_std.map_or(1.0, |s| s[i]) } else { 0.0 })
        .collect();

    let d: Vec<Complex64> = dipole_kernel(grid, bdir).iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let mut m = dataterm_mask(params.data_weighting, &n_std, &mask);
    // opts.wG = gradient_mask(...); with a preconditioner, opts.wG = wG.*Mask
    let mut wg = gradient_mask(magnitude, &mask, grid, params.percentage);
    for c in wg.iter_mut() {
        for i in 0..n {
            if !mask[i] {
                c[i] = 0.0;
            }
        }
    }

    // B = m.*exp(1i*RDF), or m.*RDF with 'linear'
    let data = |m: &[f64]| -> Vec<Complex64> {
        (0..n)
            .map(|i| {
                if params.linear {
                    Complex64::new(m[i] * rdf[i], 0.0)
                } else {
                    m[i] * Complex64::new(0.0, rdf[i]).exp()
                }
            })
            .collect()
    };
    // W = m.*exp(1i*Dconv(x)), or m.*Dconv(x) with 'linear'
    let model = |m: &[f64], dpx: &[f64]| -> Vec<Complex64> {
        (0..n)
            .map(|i| {
                if params.linear {
                    Complex64::new(m[i] * dpx[i], 0.0)
                } else {
                    m[i] * Complex64::new(0.0, dpx[i]).exp()
                }
            })
            .collect()
    };
    let mut b0 = data(&m);

    // e = 0.000001, scaled with P: e*PH(P(ones(matrix_size)))
    let e: Vec<f64> = p.iter().map(|&v| 1e-6 * v * v).collect();
    let lambda2 = 2.0 * params.lambda;
    let scale = |a: &[f64]| -> Vec<f64> { a.iter().zip(&p).map(|(v, pv)| v * pv).collect() };
    // PH(div(wG.*Vr.*wG.*grad(P(real(dx)))))
    let reg = |dx: &[f64], vr: &[Vec<f64>; 3]| -> Vec<f64> {
        let mut g = fgrad(&scale(dx), grid, vs);
        for c in 0..3 {
            for i in 0..n {
                g[c][i] *= wg[c][i] * vr[c][i] * wg[c][i];
            }
        }
        scale(&bdiv(&g, grid, vs))
    };

    let mut x = vec![0.0f64; n];
    let mut vr = [vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]];
    let total = params.max_iter * params.cg_max_iter;
    let mut res_norm_ratio = f64::INFINITY;
    let mut iter = 0;
    while res_norm_ratio > params.tol && iter < params.max_iter {
        iter += 1;
        // w = W(opts.m, P(x))
        let px = scale(&x);
        let dpx = dconv(&px, &d, &mut fft, &mut buf);
        let w = model(&m, &dpx);
        // reg_MEDI(opts, P(x), PHP): Vr = 1./sqrt(abs(wG.*grad(real(P(x)))).^2 + e)
        let g = fgrad(&px, grid, vs);
        for c in 0..3 {
            for i in 0..n {
                let u = wg[c][i] * g[c][i];
                vr[c][i] = 1.0 / (u * u + e[i]).sqrt();
            }
        }
        // fidelity weight: conj(opts.m).*opts.m (linear) or conj(w).*w
        let w2: Vec<f64> = if params.linear {
            m.iter().map(|v| v * v).collect()
        } else {
            w.iter().map(|v| v.norm_sqr()).collect()
        };

        // b = reg(x) + 2*lambda*PH(Dconv(real(conj(w).*conj(1i).*(w-b0))))
        // or, with 'linear', b = reg(x) + 2*lambda*PH(Dconv(real(conj(opts.m).*(w-b0))))
        let r: Vec<f64> = (0..n)
            .map(|i| {
                if params.linear {
                    m[i] * (w[i] - b0[i]).re
                } else {
                    (w[i].conj() * Complex64::new(0.0, -1.0) * (w[i] - b0[i])).re
                }
            })
            .collect();
        let dr = scale(&dconv(&r, &d, &mut fft, &mut buf));
        let mut b = reg(&x, &vr);
        for i in 0..n {
            b[i] = -(b[i] + lambda2 * dr[i]);
        }

        // A = @(dx) reg(dx) + 2*lambda*PH(Dconv(w2.*Dconv(P(dx)))); dx = cgsolve(A, -b, ...)
        let base = (iter - 1) * params.cg_max_iter;
        let dx = cgsolve(
            |q: &[f64], out: &mut [f64], fft: &mut Fft3dWorkspace, buf: &mut [Complex64]| {
                let rg = reg(q, &vr);
                let mut t = dconv(&scale(q), &d, fft, buf);
                for i in 0..n {
                    t[i] *= w2[i];
                }
                let f = dconv(&t, &d, fft, buf);
                for i in 0..n {
                    out[i] = rg[i] + lambda2 * p[i] * f[i];
                }
            },
            &b, params.cg_tol, params.cg_max_iter, &mut fft, &mut buf,
            |k| progress(base + k, total),
        );

        // res_norm_ratio = norm(dx)/norm(x); x = x + dx
        let ndx = dx.iter().map(|v| v * v).sum::<f64>().sqrt();
        let nrm_x = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        res_norm_ratio = ndx / nrm_x;
        for i in 0..n {
            x[i] += dx[i];
        }

        if params.merit {
            // wres = W(opts.m, P(x)) - b0
            let dpx = dconv(&scale(&x), &d, &mut fft, &mut buf);
            let mut wres: Vec<Complex64> = model(&m, &dpx).iter().zip(&b0).map(|(a, b)| a - b).collect();
            let idx: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
            let mean = idx.iter().map(|&i| wres[i]).sum::<Complex64>() / idx.len() as f64;
            for v in wres.iter_mut() {
                *v -= mean;
            }
            // factor = std(abs(a))*6, MATLAB's std (normalised by N-1)
            let a: Vec<f64> = idx.iter().map(|&i| wres[i].norm()).collect();
            let am = a.iter().sum::<f64>() / a.len() as f64;
            let sd = (a.iter().map(|v| (v - am).powi(2)).sum::<f64>() / (a.len() as f64 - 1.0)).sqrt();
            let factor = sd * 6.0;
            for &i in &idx {
                let r = (wres[i].norm() / factor).max(1.0);
                n_std[i] *= r * r;
            }
            m = dataterm_mask(params.data_weighting, &n_std, &mask);
            b0 = data(&m);
        }
    }
    progress(total, total);

    // x = P(x)/(2*pi*delta_TE*CF)*1e6.*Mask
    (0..n).map(|i| if mask[i] { p[i] * x[i] / ppm_to_rad } else { 0.0 }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> TfiParams {
        TfiParams { cg_max_iter: 10, max_iter: 3, ..TfiParams::default() }
    }

    fn cube_mask(n: usize, lo: usize, hi: usize) -> Vec<u8> {
        (0..n * n * n)
            .map(|i| {
                let (x, y, z) = (i % n, (i / n) % n, i / (n * n));
                u8::from((lo..hi).contains(&x) && (lo..hi).contains(&y) && (lo..hi).contains(&z))
            })
            .collect()
    }

    #[test]
    fn zero_field_gives_zero() {
        let n = 8;
        let grid = Grid::new(n, n, n, 1.0, 1.0, 1.0);
        let mask = cube_mask(n, 2, 6);
        let mag: Vec<f64> = (0..n * n * n).map(|i| 1.0 + (i % 5) as f64).collect();
        let chi = tfi_l1(&vec![0.0; n * n * n], &mask, &mag, None, &grid, (0.0, 0.0, 1.0), &small(), |_, _| {});
        assert!(chi.iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn output_is_masked_and_finite() {
        let n = 8;
        let grid = Grid::new(n, n, n, 1.0, 1.0, 1.0);
        let mask = cube_mask(n, 2, 6);
        let field: Vec<f64> = (0..n * n * n).map(|i| 0.01 * ((i % 7) as f64 - 3.0)).collect();
        let mag: Vec<f64> = (0..n * n * n).map(|i| 1.0 + (i % 5) as f64).collect();
        for linear in [false, true] {
            let p = TfiParams { linear, ..small() };
            let chi = tfi_l1(&field, &mask, &mag, None, &grid, (0.0, 0.0, 1.0), &p, |_, _| {});
            assert!(chi.iter().any(|&v| v != 0.0));
            for i in 0..chi.len() {
                assert!(chi[i].is_finite());
                if mask[i] == 0 {
                    assert_eq!(chi[i], 0.0);
                }
            }
        }
    }

    /// The field scale matters (λ is fixed and, with the exponential term, the data term is
    /// nonlinear), so `b0` and `te` change the result.
    #[test]
    fn units_follow_b0_and_te() {
        let n = 8;
        let grid = Grid::new(n, n, n, 1.0, 1.0, 1.0);
        let mask = cube_mask(n, 2, 6);
        let field: Vec<f64> = (0..n * n * n).map(|i| 0.05 * ((i % 7) as f64 - 3.0)).collect();
        let mag: Vec<f64> = (0..n * n * n).map(|i| 1.0 + (i % 5) as f64).collect();
        let a = tfi_l1(&field, &mask, &mag, None, &grid, (0.0, 0.0, 1.0), &small(), |_, _| {});
        let p7 = TfiParams { b0: 7.0, ..small() };
        let b = tfi_l1(&field, &mask, &mag, None, &grid, (0.0, 0.0, 1.0), &p7, |_, _| {});
        assert_ne!(a, b);
    }

    /// Echo magnitudes give the RSS edge mask and the Fit_ppm_complex noise map; a combined
    /// magnitude gives a uniform data weight.
    #[test]
    fn echo_magnitudes_give_rss_and_the_fit_noise() {
        let n = 8;
        let nt = n * n * n;
        let grid = Grid::new(n, n, n, 1.0, 1.0, 1.0);
        let mask = cube_mask(n, 2, 6);
        let field: Vec<f64> = (0..nt).map(|i| 0.01 * ((i % 7) as f64 - 3.0)).collect();
        let mag: Vec<f64> = (0..nt).map(|i| 1.0 + (i % 5) as f64).collect();
        let echoes: Vec<f64> = mag.iter().copied().chain(mag.iter().map(|v| 0.5 * v + (v % 2.0))).collect();
        let p = small();
        let a = tfi(&field, &mask, MediMagnitude::Echoes(&echoes, 2), &grid, (0.0, 0.0, 1.0), &p, |_, _| {});
        let rss: Vec<f64> = (0..nt).map(|i| (echoes[i].powi(2) + echoes[i + nt].powi(2)).sqrt()).collect();
        let n_std = crate::utils::fit_ppm_complex_noise(&echoes, 2);
        let b = tfi_l1(&field, &mask, &rss, Some(&n_std), &grid, (0.0, 0.0, 1.0), &p, |_, _| {});
        assert_eq!(a, b);
        let c = tfi(&field, &mask, MediMagnitude::Combined(&mag), &grid, (0.0, 0.0, 1.0), &p, |_, _| {});
        let d = tfi_l1(&field, &mask, &mag, None, &grid, (0.0, 0.0, 1.0), &p, |_, _| {});
        assert_eq!(c, d);
    }
}
