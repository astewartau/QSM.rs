//! `separation::hc_chisep` against its reference, QSM-CI's hc-chisep-qsmci submission
//! (`algorithms/hc-chisep-qsmci/recon.py` at QSMxT/QSM-CI db79def).
//!
//! `tests/data/hc_chisep_qsmci_small.bin` is made by `tests/data/hc_chisep_qsmci_small.py`,
//! which runs the submission's pinned container (`python -I /opt/qsm-ci/recon.py in out`, the
//! script checked by hash) and can regenerate it in Actions
//! (`.github/workflows/regenerate-fixtures.yml`). The case is 24x24x12 at 7 T: a white-matter
//! slab with a hollow-cylinder magnitude next to grey matter, 8 echoes (4 to 39 ms), with noise.
//! It holds the inputs (mask, χ_total, R2′, magnitude; float32) and recon.py's χ+ and |χ−| for
//! six runs: the defaults; `HCCHISEP_DRN=0`; `HCCHISEP_DRP=auto`; both; the first five echoes
//! only (24 ms, below the protocol gate), which gives the closed form; and those five echoes with
//! `HCCHISEP_DRP=auto HCCHISEP_DRN=0 HCCHISEP_FORCE_WM=1`, the reference before db79def.
//!
//! Measured 2026-12-23 (χ+ / |χ−| NRMSE against recon.py's output): the closed form ("short")
//! 4.2e-8 / 1.0e-7, float32 rounding. With the white-matter branch, 3.7e-4 to 7.1e-4 /
//! 8.5e-4 to 1.5e-3, largest difference 2.2e-4 ppm, in all five runs. That difference is recon.py
//! working in float32: the same recon.py with every `np.float32` replaced by `np.float64`, on the
//! same inputs, agrees with this port to 2.2e-8 to 2.7e-8 / 2.3e-8 to 2.5e-8 (default, `DRN=0`,
//! `DRP=auto`). The bounds are about twice the measured values.

use qsm_core::separation::{hc_chisep, HcChisepDrNeg, HcChisepParams};
use qsm_core::Grid;

const DIMS: (usize, usize, usize) = (24, 24, 12);
const NE: usize = 8;

fn nrmse(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / b.iter().map(|y| y * y).sum::<f64>()).sqrt()
}

#[test]
fn hc_chisep_matches_the_qsmci_reference() {
    let raw = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/hc_chisep_qsmci_small.bin")).expect("fixture");
    let n = DIMS.0 * DIMS.1 * DIMS.2;
    let runs = 6;
    assert_eq!(raw.len(), n + 4 * n * (2 + NE + 2 * runs));
    let mask = raw[..n].to_vec();
    let vol = |a: usize| -> Vec<f64> {
        let o = n + 4 * n * a;
        (0..n).map(|v| f32::from_le_bytes(raw[o + 4 * v..o + 4 * v + 4].try_into().unwrap()) as f64).collect()
    };
    let (chi, r2p) = (vol(0), vol(1));
    let echoes: Vec<Vec<f64>> = (0..NE).map(|e| vol(2 + e)).collect();
    let tes: Vec<f64> = (0..NE).map(|e| 0.004 + 0.005 * e as f64).collect();
    let grid = Grid::new(DIMS.0, DIMS.1, DIMS.2, 1.0, 1.0, 1.0);

    // (name, echoes, self-calibrate Dr+, Dr−, force the WM branch, χ+ and |χ−| NRMSE bound)
    let cases = [
        ("default", NE, false, HcChisepDrNeg::SameAsDrPos, false, 3e-3),
        ("drn0", NE, false, HcChisepDrNeg::Zero, false, 3e-3),
        ("drp_auto", NE, true, HcChisepDrNeg::SameAsDrPos, false, 3e-3),
        ("drp_auto_drn0", NE, true, HcChisepDrNeg::Zero, false, 3e-3),
        ("short", 5, false, HcChisepDrNeg::SameAsDrPos, false, 1e-6),
        ("short_old", 5, true, HcChisepDrNeg::Zero, true, 3e-3),
    ];
    let mut failed = vec![];
    for (r, &(name, ne, self_calibrate_dr_pos, dr_neg, force_wm_branch, bound)) in cases.iter().enumerate() {
        let mag: Vec<f64> = (0..n).flat_map(|i| echoes[..ne].iter().map(move |e| e[i])).collect();
        let params = HcChisepParams { b0: 7.0, self_calibrate_dr_pos, dr_neg, force_wm_branch, ..Default::default() };
        let (pos, neg, _) = hc_chisep(&chi, &r2p, &mag, &tes[..ne], None, &mask, &grid, &params, |_, _| {});
        let dia: Vec<f64> = neg.iter().map(|v| -v).collect();
        let (ref_pos, ref_dia) = (vol(2 + NE + 2 * r), vol(3 + NE + 2 * r));
        let (np, nd) = (nrmse(&pos, &ref_pos), nrmse(&dia, &ref_dia));
        let max_abs = pos.iter().zip(&ref_pos).chain(dia.iter().zip(&ref_dia)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("{name}: χ+ NRMSE {np:.2e}, |χ−| NRMSE {nd:.2e}, max |Δ| {max_abs:.2e} ppm");
        if !(np < bound && nd < bound) {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "outside the bound: {failed:?}");
}
