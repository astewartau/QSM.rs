//! `utils::mixture_csf` against UK Biobank's own `Mix_Mod_IDPs_CSF.py` (uk_biobank_pipeline_v_1.5,
//! `bb_QSM_pipeline/Mix_Mod_IDPs_CSF.py` with its `Python_Scripts/One_Dim_Mix_Mod`, unmodified).
//!
//! The reference was run once, on three synthetic ventricle ROIs written as its
//! `ROI_QSM_CSF.nii.gz` (float64, n×1×1) by the generator below (`values`, the same formulas in
//! numpy), with `python3 -I Mix_Mod_IDPs_CSF.py -id <case> -codedir Python_Scripts` (numpy 1.23.5,
//! scipy 1.10.1, nibabel); its `QSM_CSF.txt` values are [`REFERENCE`]. Case 0: a Gaussian peak at −8
//! with positive and negative heavy tails (ppb-like units); case 1: ppm-like units with exact zeros,
//! which the reference drops; case 2: a single Gaussian at 3. No measured data.

use qsm_core::pipeline::mixture_csf;

/// (n, case, the reference's `QSM_CSF.txt`).
const REFERENCE: [(usize, u32, f64); 3] = [
    (2000, 0, -7.99719905380759),
    (1500, 1, 0.0041630123620957395),
    (800, 2, 3.018162658991436),
];

/// The generator the reference ran on (golden-ratio and √2 low-discrepancy sequences through a
/// Box–Muller transform; every 20 values, tails in place of the peak).
fn values(n: usize, case: u32) -> Vec<f64> {
    (0..n).map(|i| {
        let x = (i + 1) as f64;
        let u = (x * 0.6180339887498949) % 1.0;
        let v = (x * 0.4142135623730951) % 1.0;
        let g = (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos();
        let k = i % 20;
        match case {
            0 => if k < 17 { -8.0 + 4.0 * g } else if k < 19 { 10.0 + 30.0 * u.powi(3) } else { -25.0 - 20.0 * v.powi(2) },
            1 => {
                if i % 97 == 0 { 0.0 }
                else if k < 15 { 0.004 + 0.006 * g } else if k < 17 { 0.02 + 0.05 * u.powi(2) } else { -0.03 - 0.04 * v.powi(3) }
            }
            _ => 3.0 + 1.5 * g,
        }
    }).collect()
}

#[test]
fn mixture_csf_matches_uk_biobanks_mix_mod_idps_csf() {
    for (n, case, want) in REFERENCE {
        let data = values(n, case);
        let got = mixture_csf(&data).expect("fit").csf;
        let nz: Vec<f64> = data.iter().copied().filter(|&v| v != 0.0).collect();
        let mean = nz.iter().sum::<f64>() / nz.len() as f64;
        let sd = (nz.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / nz.len() as f64).sqrt();
        println!("case {case}: QSM.rs {got:.15e}, reference {want:.15e}, |Δ|/SD {:.2e}", (got - want).abs() / sd);
        assert!((got - want).abs() <= 1e-12 * sd, "case {case}: {got} vs the reference's {want} (SD {sd})");
    }
}
