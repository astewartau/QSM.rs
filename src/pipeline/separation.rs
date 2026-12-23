//! Susceptibility source-separation stage.
//!
//! Config-driven dispatcher over the χ-separation methods (χ+ / χ−). Unlike the
//! main phase→field→BFR→inversion pipeline, separation is a downstream stage that
//! needs extra inputs (a conventional QSM plus a relaxometry map / multi-echo
//! magnitude), so it is invoked explicitly with a [`SeparationInputs`] bundle
//! rather than folded into the top-level runner.
//!
//! Units follow the library convention: local field & QSM in ppm, R2'/R2* in Hz,
//! echo times in seconds. Output is `(chi_pos ≥ 0, chi_neg ≤ 0, chi_total)` in ppm.
//!
//! # Reference pipelines
//!
//! Each method's module docs have a "Reference pipeline" section: the masking, unwrapping,
//! background removal and QSM method its authors fed it, and where this stage's inputs differ
//! from theirs. The main differences, all recorded there with sources:
//! - `Decompose` takes a QSM per echo ([`SeparationInputs::qsm_per_echo`]), as its authors
//!   do (a STAR-QSM per echo); producing those is the caller's.
//! - The analytic methods' D_r is calibrated at 3 T only. `ChiSepMedi` and `ChiSepIlsqr` default
//!   to the χ-separation toolbox's `137·(B0/2.9)` (from the authors' code), and `HcChisep` to
//!   `137·B0/3` (from its reference, QSM-CI's `recon.py`). `WaveSep` and `R2starQsm` scale theirs
//!   by B0/3 too; that choice does not come from their authors.
//! - `ChiSepNet` runs the authors' route by default ([`ChiSepNetRoute::Toolbox`](crate::separation::ChiSepNetRoute)):
//!   its own QSMnetME QSM (so [`SeparationInputs::qsm`] is not read), R2′ from a measured map or
//!   R2PRIMEnet on R2*, in the 3 T, 1 mm training frame.

use super::config::*;
use crate::separation::{
    ChiSepIlsqrInputs, ChiSepIlsqrParams, ChiSepMediInputs, ChiSepMediParams, DecomposeParams, HcChisepParams, R2starQsmParams, WaveSepParams,
};

/// Inputs for [`run_separation`]. Provide whatever the chosen algorithm needs;
/// the dispatcher errors if a required input is missing.
#[derive(Clone, Copy)]
pub struct SeparationInputs<'a> {
    /// Local (tissue) field in ppm — for `ChiSepIlsqr` / `ChiSepMedi`.
    pub local_field_ppm: &'a [f64],
    /// Conventional QSM χ_total in ppm — the QSM-init for `ChiSepIlsqr` / `ChiSepMedi` and the
    /// input for `R2starQsm` / `WaveSep` / `Decompose` / `HcChisep`.
    pub qsm: &'a [f64],
    /// QSM of each echo in ppm, voxel-major `(n_voxels, n_echoes)` (`Decompose`, required).
    pub qsm_per_echo: Option<&'a [f64]>,
    /// Binary brain mask (`n_voxels`, 1 = inside).
    pub mask: &'a [u8],
    /// R2' map in Hz (`ChiSepIlsqr` / `ChiSepMedi` / `WaveSep` / `HcChisep`).
    pub r2prime: Option<&'a [f64]>,
    /// R2* map in Hz (`R2starQsm`); if absent, fit from `magnitude_multi`.
    pub r2star: Option<&'a [f64]>,
    /// Root-sum-of-squares magnitude (`ChiSepMedi`; the toolbox's `chi_sep_iLSQR` takes it but
    /// never uses it, so `ChiSepIlsqr` does not).
    pub magnitude_rss: Option<&'a [f64]>,
    /// Noise standard deviation of the field, `N_std` (`ChiSepMedi`; see
    /// [`ChiSepMediInputs::n_std`]).
    pub n_std: Option<&'a [f64]>,
    /// CSF mask, nonzero inside (`ChiSepMedi`; see [`ChiSepMediInputs::mask_csf`]).
    pub mask_csf: Option<&'a [u8]>,
    /// Multi-echo magnitude, voxel-major `(n_voxels, n_echoes)`
    /// (`R2starQsm` / `Decompose` / `HcChisep`).
    pub magnitude_multi: Option<&'a [f64]>,
    /// Multi-echo spin-echo magnitude, voxel-major `(n_voxels, n_se)` (`HcChisep`, optional).
    pub se_magnitude_multi: Option<&'a [f64]>,
}

/// Result of [`run_separation`]: paramagnetic / diamagnetic / total maps in ppm.
#[derive(Clone, Debug)]
pub struct SeparationResult {
    /// χ+ ≥ 0 (paramagnetic).
    pub chi_pos: Vec<f64>,
    /// χ− ≤ 0 (diamagnetic, signed).
    pub chi_neg: Vec<f64>,
    /// χ_total = χ+ + χ−.
    pub chi_total: Vec<f64>,
}

/// Run the configured χ-separation algorithm.
///
/// # Arguments
/// * `inputs` — See [`SeparationInputs`]; provide what the algorithm requires.
/// * `metadata` — Scan metadata (grid, B0 direction, field strength, echo times).
/// * `config` — See [`SeparationConfig`].
/// * `progress` — Progress callback `(current_iter, max_iter)`.
pub fn run_separation(
    inputs: SeparationInputs,
    metadata: &ScanMetadata,
    config: &SeparationConfig,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<SeparationResult, PipelineError> {
    metadata.require_contiguous_slices()?;
    let grid = metadata.grid();
    let n = grid.n_total();
    let bdir = metadata.b0_direction;
    let cf = crate::constants::GAMMA_BAR_HZ_PER_T * metadata.field_strength;
    let b0 = metadata.field_strength;

    if inputs.qsm.len() != n || inputs.mask.len() != n {
        return Err(PipelineError::DimensionMismatch { expected: n, got: inputs.qsm.len() });
    }
    check_inputs(&inputs, metadata, config.algorithm, n)?;
    let mask = inputs.mask;

    let (chi_pos, chi_neg, chi_total) = match config.algorithm {
        SeparationAlgorithm::ChiSepIlsqr => {
            let ilsqr_inputs = ChiSepIlsqrInputs {
                local_field: inputs.local_field_ppm,
                r2prime: need(inputs.r2prime, "r2prime")?,
                qsm: inputs.qsm,
                mask,
            };
            let params = ChiSepIlsqrParams { cf, ..config.chi_sep_ilsqr.clone() };
            crate::separation::chi_sep_ilsqr(&ilsqr_inputs, &grid, bdir, &params, progress)?
        }
        SeparationAlgorithm::ChiSepMedi => {
            let medi_inputs = ChiSepMediInputs {
                magnitude: need(inputs.magnitude_rss, "magnitude_rss")?,
                local_field: inputs.local_field_ppm,
                r2prime: need(inputs.r2prime, "r2prime")?,
                n_std: need(inputs.n_std, "n_std")?,
                qsm: inputs.qsm,
                mask,
                mask_csf: need(inputs.mask_csf, "mask_csf")?,
            };
            let params = ChiSepMediParams { cf, ..config.chi_sep_medi.clone() };
            crate::separation::chi_sep_medi(&medi_inputs, &grid, bdir, &params, progress)?
        }
        SeparationAlgorithm::R2starQsm => {
            let params = R2starQsmParams { b0, ..config.r2star_qsm.clone() };
            if let Some(r2star) = inputs.r2star {
                crate::separation::r2star_qsm(inputs.qsm, r2star, mask, &params)
            } else {
                let magnitude = need(inputs.magnitude_multi, "r2star or magnitude_multi")?;
                crate::separation::r2star_qsm_from_magnitude(
                    magnitude, &metadata.echo_times, inputs.qsm, mask, &params,
                )
            }
        }
        SeparationAlgorithm::WaveSep => {
            let r2prime = need(inputs.r2prime, "r2prime")?;
            let params = WaveSepParams { b0, ..config.wavesep.clone() };
            crate::separation::wavesep(
                inputs.qsm, r2prime, mask, &grid, &params, progress,
            )?
        }
        SeparationAlgorithm::Decompose => {
            let magnitude = need(inputs.magnitude_multi, "magnitude_multi")?;
            let qsm_per_echo = need(inputs.qsm_per_echo, "qsm_per_echo")?;
            let params = DecomposeParams { b0, ..config.decompose.clone() };
            crate::separation::decompose(
                qsm_per_echo, magnitude, &metadata.echo_times, mask, &params, progress,
            )?
        }
        SeparationAlgorithm::HcChisep => {
            let r2prime = need(inputs.r2prime, "r2prime")?;
            let magnitude = need(inputs.magnitude_multi, "magnitude_multi")?;
            let params = HcChisepParams { b0, ..config.hc_chisep.clone() };
            crate::separation::hc_chisep(
                inputs.qsm, r2prime, magnitude, &metadata.echo_times,
                inputs.se_magnitude_multi, mask, &grid, &params, progress,
            )
        }
        SeparationAlgorithm::SusepNet => {
            let r2prime = need(inputs.r2prime, "r2prime")?;
            config.susep_net.validate().map_err(PipelineError::InvalidConfig)?;
            run_susep_net(
                inputs.local_field_ppm, inputs.qsm, r2prime, mask, &grid, &config.susep_net,
                progress,
            )?
        }
        SeparationAlgorithm::ChiSepNet => {
            config.chi_sepnet.validate().map_err(PipelineError::InvalidConfig)?;
            match config.chi_sepnet.route {
                crate::separation::ChiSepNetRoute::Native => {
                    let r2prime = need(inputs.r2prime, "r2prime")?;
                    run_chi_sepnet(
                        inputs.local_field_ppm, inputs.qsm, r2prime, mask, &grid, &config.chi_sepnet,
                    )?
                }
                // The authors' route makes its own QSM (QSMnetME) and, from R2*, its own R2′
                // (R2PRIMEnet), as the toolbox's script does: a measured R2′ when there is one,
                // else R2* (`Chisep_script.m`:177-185).
                crate::separation::ChiSepNetRoute::Toolbox => run_chi_sepnet_toolbox(
                    inputs.local_field_ppm, inputs.r2prime, inputs.r2star, mask, &grid, bdir, b0,
                    &config.chi_sepnet,
                )?,
            }
        }
    };

    Ok(SeparationResult { chi_pos, chi_neg, chi_total })
}

/// Source the SUSEP-Net weights and run inference (requires the `onnx` feature).
#[cfg(feature = "onnx")]
fn run_susep_net(
    local_field_ppm: &[f64],
    qsm: &[f64],
    r2prime: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    params: &crate::separation::SusepNetParams,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<crate::separation::ChiSepMaps, PipelineError> {
    let spec = crate::models::find_model("susep-net")
        .ok_or_else(|| PipelineError::InvalidConfig("susep-net not in model registry".into()))?;
    let bytes = crate::models::primary_weight_bytes(spec).map_err(PipelineError::InvalidConfig)?;
    crate::separation::susep_net(
        local_field_ppm, qsm, r2prime, mask, grid, &bytes,
        &crate::separation::SusepNetNorm::default(),
        params,
        progress,
    )
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
fn run_susep_net(
    _local_field_ppm: &[f64],
    _qsm: &[f64],
    _r2prime: &[f64],
    _mask: &[u8],
    _grid: &crate::Grid,
    _params: &crate::separation::SusepNetParams,
    _progress: &mut dyn FnMut(usize, usize),
) -> Result<crate::separation::ChiSepMaps, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "SUSEP-Net requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Source the χ-sepnet weights and run inference (requires the `onnx` feature).
#[cfg(feature = "onnx")]
fn run_chi_sepnet(
    local_field_ppm: &[f64],
    qsm: &[f64],
    r2prime: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    params: &crate::separation::ChiSepNetParams,
) -> Result<crate::separation::ChiSepMaps, PipelineError> {
    let bytes = crate::models::primary_weight("chi-sepnet").map_err(PipelineError::InvalidConfig)?;
    crate::separation::chisepnet(
        local_field_ppm, qsm, r2prime, mask, grid, &bytes,
        &crate::separation::ChiSepNetNorm::default(),
        params,
    )
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
fn run_chi_sepnet(
    _local_field_ppm: &[f64],
    _qsm: &[f64],
    _r2prime: &[f64],
    _mask: &[u8],
    _grid: &crate::Grid,
    _params: &crate::separation::ChiSepNetParams,
) -> Result<crate::separation::ChiSepMaps, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "χ-sepnet requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Source the weights and run χ-sepnet by the authors' route ([`crate::separation::chisepnet_toolbox`]).
#[cfg(feature = "onnx")]
#[allow(clippy::too_many_arguments)]
fn run_chi_sepnet_toolbox(
    local_field_ppm: &[f64],
    r2prime: Option<&[f64]>,
    r2star: Option<&[f64]>,
    mask: &[u8],
    grid: &crate::Grid,
    bdir: (f64, f64, f64),
    b0_tesla: f64,
    params: &crate::separation::ChiSepNetParams,
) -> Result<crate::separation::ChiSepMaps, PipelineError> {
    use crate::separation::{ChiSepNetR2, ChiSepNetToolboxModels};
    let r2 = match (r2prime, r2star) {
        (Some(v), _) => ChiSepNetR2::R2Prime(v),
        (None, Some(v)) => ChiSepNetR2::R2Star(v),
        (None, None) => {
            return Err(PipelineError::InvalidInput(
                "χ-sepnet needs a measured R2' (χ-sepnet-R2') or an R2* map (χ-sepnet-R2*)".into(),
            ))
        }
    };
    let weight = |id: &str| crate::models::primary_weight(id).map_err(PipelineError::InvalidConfig);
    let chisepnet = weight("chi-sepnet")?;
    let qsmnetme = weight("qsmnetme")?;
    let r2primenet = match r2 {
        ChiSepNetR2::R2Star(_) => Some(weight("r2primenet")?),
        ChiSepNetR2::R2Prime(_) => None,
    };
    let models = ChiSepNetToolboxModels { chisepnet: &chisepnet, qsmnetme: &qsmnetme, r2primenet: r2primenet.as_deref() };
    crate::separation::chisepnet_toolbox(
        local_field_ppm, r2, mask, grid, bdir, b0_tesla, &models,
        &crate::separation::ChiSepNetNorm::default(), params,
    )
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
#[allow(clippy::too_many_arguments)]
fn run_chi_sepnet_toolbox(
    _local_field_ppm: &[f64],
    _r2prime: Option<&[f64]>,
    _r2star: Option<&[f64]>,
    _mask: &[u8],
    _grid: &crate::Grid,
    _bdir: (f64, f64, f64),
    _b0_tesla: f64,
    _params: &crate::separation::ChiSepNetParams,
) -> Result<crate::separation::ChiSepMaps, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "χ-sepnet requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Check what the separation algorithms would otherwise `assert!` on, so bad input is an error
/// rather than a panic: map sizes, the multi-echo magnitude's echo count, Decompose's minimum
/// of three echoes, and an empty mask.
fn check_inputs(
    inputs: &SeparationInputs,
    metadata: &ScanMetadata,
    algorithm: SeparationAlgorithm,
    n: usize,
) -> Result<(), PipelineError> {
    let maps = [
        ("local_field_ppm", Some(inputs.local_field_ppm)),
        ("r2prime", inputs.r2prime),
        ("r2star", inputs.r2star),
        ("magnitude_rss", inputs.magnitude_rss),
    ];
    let needs_local_field = matches!(
        algorithm,
        SeparationAlgorithm::ChiSepIlsqr | SeparationAlgorithm::ChiSepMedi
            | SeparationAlgorithm::SusepNet | SeparationAlgorithm::ChiSepNet
    );
    for (name, map) in maps {
        if name == "local_field_ppm" && !needs_local_field {
            continue;
        }
        if let Some(m) = map {
            crate::error::check_len(name, m.len(), n)?;
        }
    }
    let n_echoes = metadata.echo_times.len();
    if let Some(m) = inputs.magnitude_multi {
        crate::error::check_len(
            &format!("magnitude_multi ({n_echoes} echoes x {n} voxels)"), m.len(), n * n_echoes,
        )?;
    }
    if let Some(m) = inputs.qsm_per_echo {
        crate::error::check_len(
            &format!("qsm_per_echo ({n_echoes} echoes x {n} voxels)"), m.len(), n * n_echoes,
        )?;
    }
    if algorithm == SeparationAlgorithm::Decompose && n_echoes < 3 {
        return Err(PipelineError::InvalidInput(format!(
            "Decompose needs at least 3 echoes, got {n_echoes}"
        )));
    }
    if !inputs.mask.iter().any(|&m| m != 0) {
        return Err(PipelineError::InvalidInput("the mask is empty".into()));
    }
    Ok(())
}

/// Require an optional input, or return an `InvalidInput` error naming it.
fn need<'a, T>(opt: Option<&'a [T]>, what: &str) -> Result<&'a [T], PipelineError> {
    opt.ok_or_else(|| PipelineError::InvalidInput(format!("{what} required for this algorithm")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(nx: usize, ny: usize, nz: usize) -> ScanMetadata {
        ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.004, 0.012, 0.020, 0.028],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        }
    }

    fn base_inputs<'a>(qsm: &'a [f64], mask: &'a [u8]) -> SeparationInputs<'a> {
        SeparationInputs {
            local_field_ppm: qsm,
            qsm,
            qsm_per_echo: None,
            mask,
            r2prime: None,
            r2star: None,
            magnitude_rss: None,
            n_std: None,
            mask_csf: None,
            magnitude_multi: None,
            se_magnitude_multi: None,
        }
    }

    #[test]
    fn r2star_qsm_dispatch_closed_form() {
        let (nx, ny, nz) = (6, 6, 6);
        let n = nx * ny * nz;
        let qsm = vec![0.02; n];
        let r2star = vec![10.0; n];
        let mask = vec![1u8; n];
        let m = meta(nx, ny, nz);
        let mut inputs = base_inputs(&qsm, &mask);
        inputs.r2star = Some(&r2star);
        let cfg = SeparationConfig { algorithm: SeparationAlgorithm::R2starQsm, ..Default::default() };
        let r = run_separation(inputs, &m, &cfg, &mut |_, _| {}).unwrap();
        assert_eq!(r.chi_pos.len(), n);
        for i in 0..n {
            assert!(r.chi_pos[i] >= 0.0 && r.chi_neg[i] <= 0.0);
            assert!((r.chi_total[i] - (r.chi_pos[i] + r.chi_neg[i])).abs() < 1e-9);
        }
    }

    #[test]
    fn wavesep_dispatch_runs() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let qsm = vec![0.01; n];
        let r2prime = vec![2.0; n];
        let mask = vec![1u8; n];
        let m = meta(nx, ny, nz);
        let mut inputs = base_inputs(&qsm, &mask);
        inputs.r2prime = Some(&r2prime);
        let cfg = SeparationConfig { algorithm: SeparationAlgorithm::WaveSep, ..Default::default() };
        let r = run_separation(inputs, &m, &cfg, &mut |_, _| {}).unwrap();
        assert_eq!(r.chi_pos.len(), n);
    }

    #[test]
    fn chi_sep_ilsqr_and_medi_dispatch() {
        let (nx, ny, nz) = (6, 6, 6);
        let n = nx * ny * nz;
        let field = vec![0.01; n];
        let r2prime = vec![2.0; n];
        let mag = vec![1.0; n];
        let mask = vec![1u8; n];
        let n_std = vec![0.01; n];
        let no_csf = vec![0u8; n];
        let m = meta(nx, ny, nz);
        for alg in [SeparationAlgorithm::ChiSepIlsqr, SeparationAlgorithm::ChiSepMedi] {
            let mut inputs = base_inputs(&field, &mask);
            inputs.r2prime = Some(&r2prime);
            inputs.magnitude_rss = Some(&mag);
            inputs.n_std = Some(&n_std);
            inputs.mask_csf = Some(&no_csf);
            let cfg = SeparationConfig { algorithm: alg, ..Default::default() };
            let r = run_separation(inputs, &m, &cfg, &mut |_, _| {}).unwrap();
            assert_eq!(r.chi_pos.len(), n);
        }
        // chi-sep-ilsqr takes no magnitude, noise map or CSF mask (the toolbox's chi_sep_iLSQR
        // never uses them)
        let mut inputs = base_inputs(&field, &mask);
        inputs.r2prime = Some(&r2prime);
        let cfg = SeparationConfig { algorithm: SeparationAlgorithm::ChiSepIlsqr, ..Default::default() };
        assert!(run_separation(inputs, &m, &cfg, &mut |_, _| {}).is_ok());
        // chi-sep-medi takes the noise map and the CSF mask the toolbox takes, and says so
        for missing in ["n_std", "mask_csf"] {
            let mut inputs = base_inputs(&field, &mask);
            inputs.r2prime = Some(&r2prime);
            inputs.magnitude_rss = Some(&mag);
            if missing != "n_std" {
                inputs.n_std = Some(&n_std);
            }
            if missing != "mask_csf" {
                inputs.mask_csf = Some(&no_csf);
            }
            let cfg = SeparationConfig { algorithm: SeparationAlgorithm::ChiSepMedi, ..Default::default() };
            let e = run_separation(inputs, &m, &cfg, &mut |_, _| {}).unwrap_err();
            assert!(e.to_string().contains(&format!("{missing} required")), "{e}");
        }
    }

    #[test]
    fn decompose_and_hc_dispatch() {
        let (nx, ny, nz) = (6, 6, 6);
        let n = nx * ny * nz;
        let ne = 4;
        let qsm = vec![0.01; n];
        let r2prime = vec![2.0; n];
        let mag_multi = vec![1.0; n * ne];
        let mask = vec![1u8; n];
        let m = meta(nx, ny, nz);

        let qsm_per_echo = vec![0.01; n * ne];
        let mut d_inputs = base_inputs(&qsm, &mask);
        d_inputs.magnitude_multi = Some(&mag_multi);
        let d_cfg = SeparationConfig { algorithm: SeparationAlgorithm::Decompose, ..Default::default() };
        // The per-echo QSM is required.
        assert!(run_separation(d_inputs, &m, &d_cfg, &mut |_, _| {}).is_err());
        d_inputs.qsm_per_echo = Some(&qsm_per_echo);
        let rd = run_separation(d_inputs, &m, &d_cfg, &mut |_, _| {}).unwrap();
        assert_eq!(rd.chi_pos.len(), n);
        // A per-echo QSM of the wrong length is an error, not a panic.
        d_inputs.qsm_per_echo = Some(&qsm_per_echo[..n]);
        assert!(run_separation(d_inputs, &m, &d_cfg, &mut |_, _| {}).is_err());

        let mut h_inputs = base_inputs(&qsm, &mask);
        h_inputs.r2prime = Some(&r2prime);
        h_inputs.magnitude_multi = Some(&mag_multi);
        let h_cfg = SeparationConfig { algorithm: SeparationAlgorithm::HcChisep, ..Default::default() };
        let rh = run_separation(h_inputs, &m, &h_cfg, &mut |_, _| {}).unwrap();
        assert_eq!(rh.chi_pos.len(), n);
    }

    #[test]
    fn r2star_from_magnitude_path() {
        let (nx, ny, nz) = (6, 6, 6);
        let n = nx * ny * nz;
        let ne = 4;
        let qsm = vec![0.02; n];
        let mag_multi = vec![1.0; n * ne];
        let mask = vec![1u8; n];
        let m = meta(nx, ny, nz);
        // No r2star provided → fit from magnitude_multi.
        let mut inputs = base_inputs(&qsm, &mask);
        inputs.magnitude_multi = Some(&mag_multi);
        let cfg = SeparationConfig { algorithm: SeparationAlgorithm::R2starQsm, ..Default::default() };
        let r = run_separation(inputs, &m, &cfg, &mut |_, _| {}).unwrap();
        assert_eq!(r.chi_pos.len(), n);
    }

    #[test]
    fn missing_input_errors() {
        let (nx, ny, nz) = (6, 6, 6);
        let n = nx * ny * nz;
        let qsm = vec![0.02; n];
        let mask = vec![1u8; n];
        let m = meta(nx, ny, nz);
        // R2starQsm with neither r2star nor magnitude_multi → InvalidInput.
        let inputs = base_inputs(&qsm, &mask);
        let cfg = SeparationConfig { algorithm: SeparationAlgorithm::R2starQsm, ..Default::default() };
        let err = run_separation(inputs, &m, &cfg, &mut |_, _| {}).unwrap_err();
        assert!(matches!(err, PipelineError::InvalidInput(_)), "got {err:?}");
    }

    /// The deep-learning methods take their patch from the config, and a patch the network
    /// cannot take is a config error, refused before any weights are fetched (so this needs
    /// none). The defaults are the networks' own: the authors' χ-sepnet patch and SUSEP-Net's
    /// whole volume.
    #[test]
    fn dl_patches_from_config() {
        use crate::separation::{chisepnet, ChiSepNetParams, SusepNetParams};
        let d = SeparationConfig::default();
        assert_eq!(d.chi_sepnet, ChiSepNetParams { patch: chisepnet::AUTHORS_PATCH, ..Default::default() });
        assert_eq!(d.chi_sepnet.route, crate::separation::ChiSepNetRoute::Toolbox);
        assert_eq!(d.susep_net, SusepNetParams { patch: None });

        let (nx, ny, nz) = (6, 6, 6);
        let n = nx * ny * nz;
        let v = vec![0.01; n];
        let mask = vec![1u8; n];
        let m = meta(nx, ny, nz);
        let mut inputs = base_inputs(&v, &mask);
        inputs.r2prime = Some(&v);
        let bad = [
            SeparationConfig {
                algorithm: SeparationAlgorithm::ChiSepNet,
                chi_sepnet: ChiSepNetParams { patch: (128, 120, 64), ..Default::default() },
                ..Default::default()
            },
            SeparationConfig {
                algorithm: SeparationAlgorithm::SusepNet,
                susep_net: SusepNetParams { patch: Some((128, 128, 4)) },
                ..Default::default()
            },
        ];
        for cfg in bad {
            let err = run_separation(inputs, &m, &cfg, &mut |_, _| {}).unwrap_err();
            match err {
                PipelineError::InvalidConfig(msg) => assert!(msg.contains("patch"), "{msg}"),
                e => panic!("{:?}: expected InvalidConfig, got {e:?}", cfg.algorithm),
            }
        }
    }

    /// Inputs the separation algorithms would `assert!` on are refused by the stage instead
    /// (QSMxT #273): too few echoes for Decompose, a multi-echo magnitude with the wrong echo
    /// count, a map of the wrong size, an empty mask.
    #[test]
    fn bad_inputs_are_errors_not_panics() {
        let (nx, ny, nz) = (6, 6, 6);
        let n = nx * ny * nz;
        let qsm = vec![0.01; n];
        let mask = vec![1u8; n];
        let mut m = meta(nx, ny, nz);
        let run = |inputs: SeparationInputs, m: &ScanMetadata, alg| {
            let cfg = SeparationConfig { algorithm: alg, ..Default::default() };
            run_separation(inputs, m, &cfg, &mut |_, _| {}).map(|_| ())
        };
        let invalid = |r: Result<(), PipelineError>| matches!(r, Err(PipelineError::InvalidInput(_)));

        // Decompose with two echoes
        m.echo_times = vec![0.004, 0.012];
        let mag2 = vec![1.0; n * 2];
        let mut inputs = base_inputs(&qsm, &mask);
        inputs.magnitude_multi = Some(&mag2);
        assert!(invalid(run(inputs, &m, SeparationAlgorithm::Decompose)));

        // multi-echo magnitude with 3 echoes for 4 echo times
        let m4 = meta(nx, ny, nz);
        let mag3 = vec![1.0; n * 3];
        let mut inputs = base_inputs(&qsm, &mask);
        inputs.magnitude_multi = Some(&mag3);
        assert!(invalid(run(inputs, &m4, SeparationAlgorithm::R2starQsm)));

        // R2' on another grid
        let short = vec![1.0; n - 1];
        let mut inputs = base_inputs(&qsm, &mask);
        inputs.r2prime = Some(&short);
        assert!(invalid(run(inputs, &m4, SeparationAlgorithm::WaveSep)));

        // empty mask
        let empty = vec![0u8; n];
        let r2prime = vec![2.0; n];
        let mut inputs = base_inputs(&qsm, &empty);
        inputs.r2prime = Some(&r2prime);
        inputs.magnitude_rss = Some(&qsm);
        assert!(invalid(run(inputs, &m4, SeparationAlgorithm::ChiSepIlsqr)));
    }
}
