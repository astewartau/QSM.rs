//! Least-squares polynomial fit over a mask, and its removal.
//!
//! [`fit_polynomial`] fits the monomials of degree at most N in the voxel coordinates to a field
//! inside a mask by least squares; [`remove_polynomial`] subtracts that fit. Background removal
//! uses it for a single echo's phase offset ([`BgRemovalConfig::offset_order`]), which is smooth
//! but not harmonic, so PDF, iSMV and LBV leave it in the local field.
//!
//! The coordinates are centred on the mask's centroid and scaled by its largest extent, so every
//! monomial lies in [-1, 1] and the normal equations are well conditioned up to order 3; the space
//! of polynomials of degree at most N does not change under that affine map, so neither does the
//! fit. The normal equations are accumulated over the mask in voxel order, without threads, and
//! solved by Gaussian elimination with partial pivoting, so the result is the same on every target.
//!
//! [`BgRemovalConfig::offset_order`]: crate::pipeline::BgRemovalConfig::offset_order

use crate::error::InputError;

/// Highest polynomial degree [`fit_polynomial`] accepts.
pub const MAX_POLYNOMIAL_ORDER: usize = 3;

/// The exponents `(i, j, k)` of the monomials `x^i y^j z^k` of degree at most `order`, by degree.
fn exponents(order: usize) -> Vec<[i32; 3]> {
    let mut out = Vec::new();
    for deg in 0..=order {
        for i in 0..=deg {
            for j in 0..=deg - i {
                out.push([i as i32, j as i32, (deg - i - j) as i32]);
            }
        }
    }
    out
}

/// The least-squares fit of a polynomial of degree at most `order` (0 to
/// [`MAX_POLYNOMIAL_ORDER`]) to `field` over the voxels where `mask` is nonzero, evaluated there;
/// 0 outside the mask. `field` and `mask` are on a grid of `dims` voxels, x fastest.
///
/// Errors if the lengths do not match `dims`, the order is above 3, or the mask has fewer voxels
/// than the polynomial has coefficients.
pub fn fit_polynomial(field: &[f64], mask: &[u8], dims: (usize, usize, usize), order: usize) -> Result<Vec<f64>, InputError> {
    let (nx, ny, nz) = dims;
    crate::error::check_len("polynomial fit field", field.len(), nx * ny * nz)?;
    crate::error::check_len("polynomial fit mask", mask.len(), nx * ny * nz)?;
    if order > MAX_POLYNOMIAL_ORDER {
        return Err(InputError::param("polynomial fit order", order, "0 to 3"));
    }
    let pw = exponents(order);
    let nc = pw.len();
    let idx: Vec<usize> = (0..field.len()).filter(|&i| mask[i] != 0).collect();
    if idx.len() < nc {
        return Err(InputError::new(format!(
            "a polynomial of degree {order} has {nc} coefficients, but the mask has only {} voxels", idx.len())));
    }
    let xyz = |i: usize| [(i % nx) as f64, ((i / nx) % ny) as f64, (i / (nx * ny)) as f64];
    let nm = idx.len() as f64;
    let mut centre = [0.0; 3];
    for &i in &idx {
        let p = xyz(i);
        (0..3).for_each(|a| centre[a] += p[a] / nm);
    }
    let scale = idx.iter().map(|&i| {
        let p = xyz(i);
        (0..3).map(|a| (p[a] - centre[a]).abs()).fold(0.0, f64::max)
    }).fold(0.0, f64::max).max(1.0);
    let row = |i: usize, out: &mut [f64]| {
        let p = xyz(i);
        let u = [(p[0] - centre[0]) / scale, (p[1] - centre[1]) / scale, (p[2] - centre[2]) / scale];
        for (o, e) in out.iter_mut().zip(&pw) {
            *o = u[0].powi(e[0]) * u[1].powi(e[1]) * u[2].powi(e[2]);
        }
    };

    // Normal equations A^T A c = A^T f, as an augmented nc x (nc + 1) matrix.
    let w = nc + 1;
    let mut m = vec![0.0; nc * w];
    let mut a = vec![0.0; nc];
    for &i in &idx {
        row(i, &mut a);
        for r in 0..nc {
            for c in r..nc {
                m[r * w + c] += a[r] * a[c];
            }
            m[r * w + nc] += a[r] * field[i];
        }
    }
    for r in 0..nc {
        for c in 0..r {
            m[r * w + c] = m[c * w + r];
        }
    }
    for col in 0..nc {
        let piv = (col..nc).max_by(|&p, &q| m[p * w + col].abs().total_cmp(&m[q * w + col].abs())).unwrap_or(col);
        if m[piv * w + col].abs() < 1e-12 * nm {
            return Err(InputError::new(format!(
                "the mask's voxels do not determine a polynomial of degree {order} (they lie on a lower-dimensional set)")));
        }
        if piv != col {
            for c in 0..w {
                m.swap(col * w + c, piv * w + c);
            }
        }
        for r in col + 1..nc {
            let f = m[r * w + col] / m[col * w + col];
            for c in col..w {
                m[r * w + c] -= f * m[col * w + c];
            }
        }
    }
    let mut coef = vec![0.0; nc];
    for r in (0..nc).rev() {
        let s: f64 = (r + 1..nc).map(|c| m[r * w + c] * coef[c]).sum();
        coef[r] = (m[r * w + nc] - s) / m[r * w + r];
    }

    let mut out = vec![0.0; field.len()];
    for &i in &idx {
        row(i, &mut a);
        out[i] = a.iter().zip(&coef).map(|(x, c)| x * c).sum();
    }
    Ok(out)
}

/// `field` less its least-squares polynomial of degree at most `order` over `mask`
/// ([`fit_polynomial`]) inside the mask; the field outside the mask is returned unchanged.
pub fn remove_polynomial(field: &[f64], mask: &[u8], dims: (usize, usize, usize), order: usize) -> Result<Vec<f64>, InputError> {
    let fit = fit_polynomial(field, mask, dims, order)?;
    Ok(field.iter().zip(&fit).map(|(f, p)| f - p).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(n: usize) -> Vec<u8> {
        let c = (n as f64 - 1.0) / 2.0;
        (0..n * n * n).map(|i| {
            let (x, y, z) = ((i % n) as f64 - c, ((i / n) % n) as f64 - c, (i / (n * n)) as f64 - c);
            u8::from(x * x + y * y + z * z <= (0.4 * n as f64).powi(2))
        }).collect()
    }

    fn cubic(n: usize) -> Vec<f64> {
        (0..n * n * n).map(|i| {
            let (x, y, z) = ((i % n) as f64 / n as f64, ((i / n) % n) as f64 / n as f64, (i / (n * n)) as f64 / n as f64);
            0.3 - 0.2 * x + 0.5 * y * z + 0.7 * x * x * z - 0.4 * z * z * z
        }).collect()
    }

    #[test]
    fn a_cubic_is_removed_exactly_inside_the_mask_and_the_outside_is_kept() {
        let n = 16;
        let (m, f) = (ball(n), cubic(n));
        let r = remove_polynomial(&f, &m, (n, n, n), 3).unwrap();
        for i in 0..f.len() {
            if m[i] != 0 { assert!(r[i].abs() < 1e-10, "{}", r[i]) } else { assert_eq!(r[i], f[i]) }
        }
    }

    #[test]
    fn a_lower_order_leaves_the_part_it_cannot_fit() {
        let n = 16;
        let (m, f) = (ball(n), cubic(n));
        let r = remove_polynomial(&f, &m, (n, n, n), 2).unwrap();
        let rms = |v: &[f64]| (v.iter().zip(&m).filter(|(_, &k)| k != 0).map(|(x, _)| x * x).sum::<f64>() / m.iter().filter(|&&k| k != 0).count() as f64).sqrt();
        assert!(rms(&r) > 1e-4 && rms(&r) < 0.2 * rms(&f), "{} {}", rms(&r), rms(&f));
    }

    #[test]
    fn the_residual_is_orthogonal_to_every_monomial() {
        let n = 12;
        let m = ball(n);
        // A field with no polynomial structure.
        let f: Vec<f64> = (0..n * n * n).map(|i| ((i * 7919) % 101) as f64 / 101.0).collect();
        let r = remove_polynomial(&f, &m, (n, n, n), 3).unwrap();
        for e in exponents(3) {
            let dot: f64 = (0..f.len()).filter(|&i| m[i] != 0).map(|i| {
                let p = [(i % n) as f64 / n as f64 - 0.5, ((i / n) % n) as f64 / n as f64 - 0.5, (i / (n * n)) as f64 / n as f64 - 0.5];
                r[i] * p[0].powi(e[0]) * p[1].powi(e[1]) * p[2].powi(e[2])
            }).sum();
            assert!(dot.abs() < 1e-9, "{e:?}: {dot}");
        }
    }

    #[test]
    fn order_zero_removes_the_mean_in_the_mask() {
        let n = 10;
        let m = ball(n);
        let f: Vec<f64> = (0..n * n * n).map(|i| i as f64).collect();
        let r = remove_polynomial(&f, &m, (n, n, n), 0).unwrap();
        let s: f64 = (0..f.len()).filter(|&i| m[i] != 0).map(|i| r[i]).sum();
        assert!(s.abs() < 1e-6, "{s}");
    }

    #[test]
    fn bad_orders_lengths_and_masks_are_errors() {
        let n = 8;
        let (m, f) = (ball(n), cubic(n));
        assert!(fit_polynomial(&f, &m, (n, n, n), 4).unwrap_err().0.contains("order = 4"));
        assert!(fit_polynomial(&f[1..], &m, (n, n, n), 1).is_err());
        assert!(fit_polynomial(&f, &m[1..], (n, n, n), 1).is_err());
        let mut few = vec![0u8; n * n * n];
        few[..5].iter_mut().for_each(|v| *v = 1);
        assert!(fit_polynomial(&f, &few, (n, n, n), 2).unwrap_err().0.contains("10 coefficients"));
        // Enough voxels, but all on one line: a quadratic in y or z is not determined.
        let mut line = vec![0u8; n * n * n];
        line[..n].iter_mut().for_each(|v| *v = 1);
        assert!(fit_polynomial(&f, &line, (n, n, n), 1).unwrap_err().0.contains("lower-dimensional"));
    }
}
