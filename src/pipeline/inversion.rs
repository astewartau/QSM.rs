//! Dipole inversion stage
//!
//! Dispatcher for standard dipole inversion algorithms.
//! Also contains TGV and QSMART pipeline runners which combine
//! multiple stages internally.
//!
//! MEDI Hz↔radians conversion is handled internally — the caller
//! passes ppm fields and receives ppm results.


use super::config::*;

/// The echo magnitudes a MEDI-toolbox method requires (MEDI's edge mask, and the noise map that
/// MEDI, TFI and PDF weight the data by, `Fit_ppm_complex`'s or, for uneven echoes,
/// `Fit_ppm_complex_TE`'s: [`crate::fieldmap::fit_ppm_complex_noise_any_spacing`]): one volume
/// per echo, echo slowest, with echo times that noise map can use. `method` names the method in
/// the error messages.
pub(crate) fn echo_magnitudes<'a>(
    method: &str,
    magnitude: Option<&'a [f64]>,
    echo_times: &[f64],
    n_voxels: usize,
) -> Result<crate::inversion::EchoMagnitudes<'a>, PipelineError> {
    let n_echoes = echo_times.len();
    if n_echoes == 0 {
        return Err(PipelineError::InvalidInput(format!("{method} needs the echo times")));
    }
    if let Some(problem) = crate::fieldmap::fit_ppm_complex_any_spacing_problem(echo_times) {
        return Err(PipelineError::InvalidInput(format!("{method}'s noise map (Fit_ppm_complex) {problem}")));
    }
    match magnitude {
        Some(m) if m.len() == n_voxels * n_echoes => {
            Ok(crate::inversion::EchoMagnitudes { data: m, n_echoes })
        }
        Some(m) => Err(PipelineError::InvalidInput(format!(
            "{method} needs the magnitude of every echo ({n_echoes} volumes, {} values); got {} values",
            n_voxels * n_echoes, m.len(),
        ))),
        None => Err(PipelineError::InvalidInput(format!(
            "{method} needs the magnitude of every echo ({n_echoes} volumes)"
        ))),
    }
}

/// The scan's echo times for a method that converts ppm to radians at the echo time its `te`
/// choice picks, checked here so the method itself does not panic on them.
pub(crate) fn scan_echo_times(
    method: &str,
    te: crate::EchoTime,
    metadata: &ScanMetadata,
) -> Result<Vec<f64>, PipelineError> {
    te.resolve(&metadata.echo_times)
        .map_err(|e| PipelineError::InvalidInput(format!("{method}: {e}")))?;
    Ok(metadata.echo_times.clone())
}

/// Run a dipole inversion on the field its method takes.
///
/// Which field that is comes from [`InversionConfig::input`]:
///
/// - [`InversionInput::LocalField`] (most methods): the local field after background removal,
///   with the eroded mask background removal returned.
/// - [`InversionInput::TotalField`]: the total field straight from field mapping, with the
///   brain mask and no background removal. Through this function that is TFI,
///   AutoQSM and NeXtQSM. TFI solves over the whole FOV under its preconditioner (1 inside
///   `mask`, `precond` outside) and weights the data by the magnitude inside the mask, so the
///   total field and the brain mask are exactly what it needs; given a local field and an
///   eroded mask it would run, but would be solving a different problem.
/// - [`InversionInput::WrappedPhase`] methods, and TGV and QSMART, have their own entry points
///   and are refused here.
///
/// Handles MEDI's unit conversion (ppm → radians) internally.
///
/// # Arguments
/// * `field_ppm` - The local or total field in ppm, as above
/// * `mask` - The eroded mask from background removal (local field), or the brain mask
///   (total field)
/// * `metadata` - Scan metadata
/// * `config` - Inversion configuration
/// * `magnitude` - Combined magnitude image; MEDI, TFI and HD-QSM instead require the magnitude of every
///   echo, stacked with the echo slowest
/// * `progress` - Progress callback (current_iter, max_iter)
///
/// # Returns
/// Susceptibility map in ppm (unreferenced)
pub fn run_dipole_inversion(
    field_ppm: &[f64],
    mask: &[u8],
    metadata: &ScanMetadata,
    config: &InversionConfig,
    magnitude: Option<&[f64]>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    if let Some(problem) = heidi_seed_problem(config) {
        return Err(PipelineError::InvalidConfig(problem));
    }
    let chi = invert(field_ppm, mask, metadata, config, magnitude, &mut *progress)?;
    if config.cone_fill_after() {
        return run_heidi_cone_fill(&chi, field_ppm, mask, metadata, config, progress);
    }
    Ok(chi)
}

/// [`run_dipole_inversion`] without HEIDI's cone fill after a non-LSQR seed.
fn invert(
    field_ppm: &[f64],
    mask: &[u8],
    metadata: &ScanMetadata,
    config: &InversionConfig,
    magnitude: Option<&[f64]>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    // The dipole kernel is an FFT on a uniform grid, so a gapped volume is refused.
    metadata.require_contiguous_slices()?;
    let grid = metadata.grid();
    let bdir = metadata.b0_direction;
    let n_voxels = grid.n_total();
    use crate::utils::IsotropicResampling;
    // A field-in network on the grid `isotropic` and `config.b0_aligned` call for.
    type Network<'a> = dyn FnMut(&[f64], &[u8], &crate::Grid, (f64, f64, f64)) -> Result<Vec<f64>, PipelineError> + 'a;
    let on_net_grid = |isotropic: IsotropicResampling, network: &mut Network| {
        crate::utils::run_on_network_grid(field_ppm, mask, &grid, bdir, isotropic, config.b0_aligned, network)
    };

    if field_ppm.len() != n_voxels {
        return Err(PipelineError::DimensionMismatch {
            expected: n_voxels,
            got: field_ppm.len(),
        });
    }

    let chi = match config.algorithm {
        InversionAlgorithm::Tkd => {
            crate::inversion::tkd(
                field_ppm, mask, &grid, bdir, &config.tkd,
            )
        }
        InversionAlgorithm::Tsvd => {
            crate::inversion::tsvd(
                field_ppm, mask, &grid, bdir, &config.tsvd,
            )
        }
        InversionAlgorithm::Tikhonov => {
            crate::inversion::tikhonov(
                field_ppm, mask, &grid, bdir, &config.tikhonov,
            )
        }
        InversionAlgorithm::Tv => {
            crate::inversion::tv_admm(
                field_ppm, mask, &grid, bdir, &config.tv, progress,
            )
        }
        InversionAlgorithm::Rts => {
            crate::inversion::rts(
                field_ppm, mask, &grid, bdir, &config.rts, progress,
            )
        }
        InversionAlgorithm::Nltv => {
            // NLTV takes ppm and converts to radians itself, like NDI; field strength and echo
            // times come from metadata, and config.nltv.te picks the echo time. The magnitude
            // is the data weight and is required: without it the method can diverge (see the
            // module docs).
            let mag = magnitude.ok_or_else(|| PipelineError::InvalidInput(
                "NLTV needs the magnitude (its data weight)".into(),
            ))?;
            let params = crate::inversion::NltvParams {
                b0: metadata.field_strength,
                echo_times: scan_echo_times("NLTV", config.nltv.te, metadata)?,
                ..config.nltv.clone()
            };
            crate::inversion::nltv(
                field_ppm, mask, mag, &grid, bdir, &params, progress,
            )
        }
        InversionAlgorithm::Medi => {
            // MEDI takes ppm like the others and converts to radians itself, at the echo time
            // config.medi.te picks (by default MEDI's delta_TE: TE(2) - TE(1), or TE for one echo).
            // Field strength and echo times are scan parameters from metadata. It requires the
            // magnitude of every echo (edge mask, the Fit_ppm_complex noise map, and the ARLO R2*
            // behind MEDI+0's CSF mask).
            let te = &metadata.echo_times;
            let mag = crate::pipeline::inversion::echo_magnitudes("MEDI", magnitude, te, n_voxels)?;
            // MEDI-mSMV's vessel mask needs ARLO R2* from the echo magnitudes (three or more
            // echoes); MEDI_L1 errors without R2*, so this is refused rather than run without it.
            if config.medi.msmv.is_some() {
                if let Some(problem) = crate::utils::r2star::arlo_echo_times_problem(te) {
                    return Err(PipelineError::InvalidInput(format!(
                        "MEDI-mSMV needs R2* for its vessel mask: {problem}"
                    )));
                }
            }
            let params = crate::inversion::MediParams {
                b0: metadata.field_strength,
                echo_times: scan_echo_times("MEDI", config.medi.te, metadata)?,
                ..config.medi.clone()
            };
            crate::inversion::medi(field_ppm, mask, mag, &grid, bdir, &params, progress)
        }
        InversionAlgorithm::Tfi => {
            // TFI is single-step: `field_ppm` is the TOTAL field and `mask` the brain mask
            // (InversionConfig::input). Like MEDI it takes ppm and converts to radians itself,
            // at the echo time config.tfi.te picks (by default the echo spacing, TE(2) - TE(1),
            // or TE for one echo); field strength and echo times come from metadata. As for
            // MEDI, the magnitude of every echo is required (edge mask and the Fit_ppm_complex
            // noise map).
            let te = &metadata.echo_times;
            let mag = echo_magnitudes("TFI", magnitude, te, n_voxels)?;
            let params = crate::inversion::TfiParams {
                b0: metadata.field_strength,
                echo_times: scan_echo_times("TFI", config.tfi.te, metadata)?,
                ..config.tfi.clone()
            };
            params.validate().map_err(PipelineError::InvalidConfig)?;
            crate::inversion::tfi(field_ppm, mask, mag, &grid, bdir, &params, progress)
        }
        InversionAlgorithm::Ilsqr => {
            config.ilsqr.validate().map_err(PipelineError::InvalidConfig)?;
            let (chi, _, _, _) = crate::inversion::ilsqr(
                field_ppm, mask, &grid, bdir, &config.ilsqr, &mut *progress,
            );
            chi
        }
        InversionAlgorithm::Star => {
            // STAR-QSM's result depends on the field's scale in radians (see the module docs),
            // so it converts the ppm field to phase at the echo time config.star.te picks (by
            // default the sum of the echo times, as STI Suite's GUI gives it the phase summed
            // over the echoes) and this field strength.
            let params = crate::inversion::StarParams {
                echo_times: scan_echo_times("STAR-QSM", config.star.te, metadata)?,
                b0: metadata.field_strength,
                ..config.star.clone()
            };
            params.validate().map_err(PipelineError::InvalidConfig)?;
            crate::inversion::star_qsm(field_ppm, mask, &grid, bdir, &params, &mut *progress)
        }
        InversionAlgorithm::Ndi => {
            // NDI takes ppm like the others and converts to radians itself, at the echo time
            // config.ndi.te picks. Field strength and echo times are scan parameters from
            // metadata, not user knobs; the magnitude is the data weight and is required.
            let magnitude = magnitude.ok_or_else(|| PipelineError::InvalidConfig(
                "NDI needs the magnitude as its data weight".into()))?;
            let params = crate::inversion::NdiParams {
                b0: metadata.field_strength,
                echo_times: scan_echo_times("NDI", config.ndi.te, metadata)?,
                ..config.ndi.clone()
            };
            crate::inversion::ndi(
                field_ppm, mask, magnitude, &grid, bdir, &params, progress,
            )
        }
        InversionAlgorithm::Fansi | InversionAlgorithm::FansiTgv | InversionAlgorithm::L1qsm => {
            // FANSI nlTV/nlTGV and L1-QSM take ppm like the others and convert to radians
            // themselves, at the echo time their `te` picks. Field strength and echo times are
            // scan parameters from metadata. The magnitude is the data weight and is required:
            // with a flat weight these solvers can diverge.
            let magnitude = magnitude.ok_or_else(|| {
                PipelineError::InvalidInput(format!(
                    "{:?} requires magnitude data (its data weight)", config.algorithm
                ))
            })?;
            let b0 = metadata.field_strength;
            if config.algorithm == InversionAlgorithm::L1qsm {
                let params = crate::inversion::L1QsmParams {
                    b0,
                    echo_times: scan_echo_times("L1-QSM", config.l1qsm.te, metadata)?,
                    ..config.l1qsm.clone()
                };
                crate::inversion::l1qsm(
                    field_ppm, mask, magnitude, &grid, bdir, &params, progress,
                )
            } else {
                let params = crate::inversion::FansiParams {
                    b0,
                    echo_times: scan_echo_times("FANSI", config.fansi.te, metadata)?,
                    is_tgv: config.algorithm == InversionAlgorithm::FansiTgv,
                    ..config.fansi.clone()
                };
                crate::inversion::fansi(
                    field_ppm, mask, magnitude, &grid, bdir, &params, progress,
                )
            }
        }
        InversionAlgorithm::Whqsm => {
            // Like NDI: ppm in and out, radians inside at the echo time config.whqsm.te picks.
            // Field strength and echo times are scan parameters from metadata. The default
            // weight is WH_nlTV's flat one; a magnitude weight (config.whqsm.weight) needs the
            // magnitude.
            if config.whqsm.weight.needs_magnitude() && magnitude.is_none() {
                return Err(PipelineError::InvalidInput(format!(
                    "WH-QSM's {:?} weight needs magnitude data", config.whqsm.weight
                )));
            }
            let params = crate::inversion::WhQsmParams {
                b0: metadata.field_strength,
                echo_times: scan_echo_times("WH-QSM", config.whqsm.te, metadata)?,
                ..config.whqsm.clone()
            };
            crate::inversion::whqsm(
                field_ppm, mask, magnitude, &grid, bdir, &params, progress,
            )
        }
        InversionAlgorithm::Hdqsm => {
            // The data weight is the paper's Eq. 2 combination of every echo's magnitude
            // (hdqsm_magnitude), as the original is run with; the echoes are required.
            let te = &metadata.echo_times;
            let n_echoes = te.len();
            let echoes = match magnitude {
                Some(m) if n_echoes > 0 && m.len() == n_voxels * n_echoes => m,
                Some(m) => return Err(PipelineError::InvalidInput(format!(
                    "HD-QSM needs the magnitude of every echo ({n_echoes} volumes, {} values); got {} values",
                    n_voxels * n_echoes, m.len(),
                ))),
                None => return Err(PipelineError::InvalidInput(format!(
                    "HD-QSM needs the magnitude of every echo ({n_echoes} volumes)"
                ))),
            };
            let mag = crate::inversion::hdqsm_magnitude(echoes, te);
            crate::inversion::hdqsm(
                field_ppm, mask, Some(&mag), &grid, bdir, &config.hdqsm, progress,
            )
        }
        InversionAlgorithm::AmpPe => {
            // AMP-PE takes the local field in ppm (like NDI). `b0` (field strength)
            // is a scan parameter sourced from metadata, not a user knob. The one magnitude
            // this stage has serves as both the data weight and the morphology image; upstream
            // uses the first echo's magnitude for the first and the RSS over echoes for the
            // second, which a caller holding the echoes can pass to `amp_pe` directly.
            let params = crate::inversion::AmpPeParams {
                b0: metadata.field_strength,
                ..config.amp_pe.clone()
            };
            crate::inversion::amp_pe(
                field_ppm, mask, magnitude, None, &grid, bdir, &params, progress,
            )
            .map_err(|e| PipelineError::InvalidConfig(e.0))?
        }
        InversionAlgorithm::Lsqr if config.apply_heidi => {
            // LSQR+HEIDI, as published: qsm_heidi's inversion_lsqr.m, then inversion_heidi.m on
            // the unmasked seed and the same cropped grid. The field strength sets the seed's
            // residual weighting.
            let lsqr_params = crate::inversion::LsqrQsmParams {
                b0: metadata.field_strength,
                ..config.lsqr.clone()
            };
            crate::inversion::heidi(
                field_ppm, mask, magnitude, &grid, bdir, &lsqr_params, &heidi_params(config, metadata)?, progress,
            )
        }
        InversionAlgorithm::Lsqr => {
            let params = crate::inversion::LsqrQsmParams {
                b0: metadata.field_strength,
                ..config.lsqr.clone()
            };
            crate::inversion::lsqr_qsm(
                field_ppm, mask, magnitude, &grid, bdir, &params, progress,
            )
        }
        // The networks that take no B0 direction run on a B0-aligned grid, and those trained on
        // isotropic voxels on an isotropic one (`crate::utils::b0_aligned`, `isotropic`).
        InversionAlgorithm::Xqsm => on_net_grid(IsotropicResampling::Off, &mut |f, m, g, _| {
            run_xqsm(f, m, g, config.tile, progress)
        })?,
        InversionAlgorithm::Qsmnet => on_net_grid(config.isotropic, &mut |f, m, g, _| {
            run_qsmnet(f, m, g, "qsmnet", config.tile, progress)
        })?,
        InversionAlgorithm::QsmnetPlus => on_net_grid(IsotropicResampling::Off, &mut |f, m, g, _| {
            run_qsmnet(f, m, g, "qsmnet-plus", config.tile, progress)
        })?,
        InversionAlgorithm::Qsmnetme => run_qsmnetme(field_ppm, mask, &grid, bdir, config.tile)?,
        InversionAlgorithm::Autoqsm => run_autoqsm(field_ppm, mask, &grid)?,
        InversionAlgorithm::Qsmgan => on_net_grid(config.isotropic, &mut |f, m, g, _| run_qsmgan(f, m, g))?,
        InversionAlgorithm::Ir2qsm => on_net_grid(config.isotropic, &mut |f, m, g, _| {
            run_ir2qsm(f, m, g, config.tile, progress)
        })?,
        // LPCNN's kernel takes the B0 direction, and the B0-aligned grid measured worse for it.
        InversionAlgorithm::Lpcnn => run_lpcnn(field_ppm, mask, &grid, bdir, config.tile, progress)?,
        InversionAlgorithm::ModlQsm => on_net_grid(config.isotropic, &mut |f, m, g, b| {
            run_modl_qsm(f, m, g, b, config.tile, progress)
        })?,
        // NeXtQSM is single-step (own BFR): `field_ppm` must be the total field.
        InversionAlgorithm::Nextqsm => {
            run_nextqsm(field_ppm, mask, metadata, config.tile, config.isotropic, config.b0_aligned, progress)?
        }
        InversionAlgorithm::Tgv | InversionAlgorithm::Qsmart => {
            return Err(PipelineError::InvalidConfig(
                format!("{:?} should use run_tgv or run_qsmart", config.algorithm),
            ));
        }
        // iQSM/iQSM+ reconstruct from wrapped phase (not a local field) — end-to-end.
        InversionAlgorithm::Iqsm | InversionAlgorithm::IqsmPlus => {
            return Err(PipelineError::InvalidConfig(
                format!("{:?} should use run_iqsm / run_iqsm_plus (it takes wrapped phase)", config.algorithm),
            ));
        }
    };

    Ok(chi)
}

/// HEIDI's parameters with the scan's: NESTA's result depends on χ's scale in upstream's phase
/// units (see the HEIDI module docs), so the field strength and echo times come from metadata,
/// and `config.heidi.te` picks the echo time of the field (by default the last, as qsm_heidi's
/// phase2susceptibilityfactor uses).
fn heidi_params(config: &InversionConfig, metadata: &ScanMetadata) -> Result<crate::inversion::HeidiParams, PipelineError> {
    Ok(crate::inversion::HeidiParams {
        b0: metadata.field_strength,
        echo_times: scan_echo_times("HEIDI", config.heidi.te, metadata)?,
        ..config.heidi.clone()
    })
}

/// Why HEIDI's cone fill cannot follow `config`'s inversion, if it cannot (`None` when HEIDI is
/// off or the seed is allowed). The hard errors of [`run_heidi_cone_fill`], for hosts to check
/// at plan time:
///
/// - the method has no local field to fill the cone from (the total-field and phase methods);
/// - TKD's or TSVD's threshold is above HEIDI's cone threshold: the coefficients they truncated
///   would be kept as data (upstream: "DipoleFilter parameter must not be larger that Cone
///   threshold", `computesusceptibility_heidi.m` L922-923).
///
/// The softer advice on seeds (LSQR is the authors' seed; a regularised seed is suggested
/// against, not preselected) is in the `heidi.*` rules ([`super::rules`]).
pub fn heidi_seed_problem(config: &InversionConfig) -> Option<String> {
    if !config.apply_heidi {
        return None;
    }
    let cone = config.heidi.cone_threshold;
    let truncation = match config.algorithm {
        InversionAlgorithm::Tkd => Some(("TKD", config.tkd.threshold)),
        InversionAlgorithm::Tsvd => Some(("TSVD", config.tsvd.threshold)),
        _ => None,
    };
    if let Some((name, threshold)) = truncation {
        if threshold > cone {
            return Some(format!(
                "HEIDI after {name}: {name}'s threshold ({threshold}) is above HEIDI's cone threshold \
                 ({cone}), so coefficients {name} truncated would be kept as data; lower it to {cone} or less"
            ));
        }
    }
    (config.input(1) != InversionInput::LocalField).then(|| {
        format!("HEIDI needs the local field the seed was inverted from; {} has none", config.algorithm.id())
    })
}

/// HEIDI's cone fill on a seed χ map: streaking reduction after `config`'s inversion
/// ([`crate::inversion::heidi_cone_fill`]). [`run_dipole_inversion`] calls it when
/// [`InversionConfig::cone_fill_after`] holds; a host that combines several inversions (two-pass)
/// runs them with `apply_heidi` off and calls this once on the combined map, for any seed.
///
/// # Arguments
/// * `chi_seed` - The inversion's χ in ppm
/// * `field_ppm` - The local field the seed was inverted from
/// * `mask` - The mask the seed was inverted on (for two-pass, the main pass's)
/// * `metadata` - Scan metadata (field strength, echo times)
/// * `config` - The inversion's config: its algorithm is checked with [`heidi_seed_problem`],
///   and `heidi` holds the cone fill's parameters
/// * `progress` - Progress callback (current_iter, max_iter)
pub fn run_heidi_cone_fill(
    chi_seed: &[f64],
    field_ppm: &[f64],
    mask: &[u8],
    metadata: &ScanMetadata,
    config: &InversionConfig,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    if let Some(problem) = heidi_seed_problem(&InversionConfig { apply_heidi: true, ..config.clone() }) {
        return Err(PipelineError::InvalidConfig(problem));
    }
    metadata.require_contiguous_slices()?;
    let grid = metadata.grid();
    let n_voxels = grid.n_total();
    for (got, what) in [(chi_seed.len(), "seed"), (field_ppm.len(), "field"), (mask.len(), "mask")] {
        if got != n_voxels {
            return Err(PipelineError::InvalidInput(format!(
                "HEIDI's {what} has {got} voxels, the scan {n_voxels}"
            )));
        }
    }
    let params = heidi_params(config, metadata)?;
    Ok(crate::inversion::heidi_cone_fill(
        field_ppm, mask, chi_seed, &grid, metadata.b0_direction, &params, progress,
    ))
}

/// Source the xQSM weights and run inference. Requires the `onnx` feature;
/// weights resolve through [`crate::models`] (bytes supplied with
/// [`crate::models::provide_weights`], then `$QSM_MODEL_DIR`/cache/download on native).
#[cfg(feature = "onnx")]
fn run_xqsm(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    tile: Option<(usize, usize)>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    let spec = crate::models::find_model("xqsm")
        .ok_or_else(|| PipelineError::InvalidConfig("xqsm not in model registry".into()))?;
    let bytes = crate::models::primary_weight_bytes(spec)
        .map_err(PipelineError::InvalidConfig)?;
    match tile {
        Some((core, halo)) => crate::inversion::xqsm_tiled(
            local_field_ppm, mask, grid, &bytes, &crate::inversion::TileConfig { core, halo }, progress,
        ),
        None => crate::inversion::xqsm(local_field_ppm, mask, grid, &bytes),
    }
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
fn run_xqsm(
    _local_field_ppm: &[f64],
    _mask: &[u8],
    _grid: &crate::Grid,
    _tile: Option<(usize, usize)>,
    _progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "xQSM requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Run NeXtQSM end-to-end from the **total** field (it does its own background
/// removal), sourcing both weight files from the registry.
///
/// NeXtQSM spans BFR + dipole inversion, so unlike the other entries in
/// [`InversionAlgorithm`] its input is the *total* field rather than a local one. It is
/// reachable both ways: as [`InversionAlgorithm::Nextqsm`] through
/// [`run_dipole_inversion`], and directly here for a caller that wants it standalone.
///
/// `total_field_ppm` and `mask` are column-major `(nx,ny,nz)`; the grid and B0 direction come
/// from `metadata`. Requires the `onnx` feature; both weight files resolve through [`crate::models`]
/// (supplied bytes first, as for every network). Returns susceptibility (ppm), masked.
///
/// Refuses a volume whose slices are not contiguous, like every other stage here: NeXtQSM's
/// unrolled data-consistency term is an FFT dipole convolution, so a gap invalidates it as
/// thoroughly as it does a classical inversion. See
/// [`ScanMetadata::require_contiguous_slices`].
///
/// `isotropic` runs it on an isotropic grid when the voxels are anisotropic, and `b0_aligned` on a
/// grid rotated so that B0 lies along its third axis when the scan's grid is tilted to B0
/// ([`run_on_network_grid`](crate::utils::run_on_network_grid); both default on, deviations from
/// the original, which runs on the scan's grid: see
/// [`crate::inversion::nextqsm`](mod@crate::inversion::nextqsm)).
#[cfg(feature = "onnx")]
#[allow(clippy::too_many_arguments)]
pub fn run_nextqsm(
    total_field_ppm: &[f64],
    mask: &[u8],
    metadata: &ScanMetadata,
    tile: Option<(usize, usize)>,
    isotropic: crate::utils::IsotropicResampling,
    b0_aligned: crate::utils::B0AlignedResampling,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    // Checked here rather than only in `run_dipole_inversion`, because this is also a public
    // entry point in its own right. Reached through the dispatcher it runs twice, which costs
    // one float comparison.
    metadata.require_contiguous_slices()?;
    let grid = &metadata.grid();
    let bdir = metadata.b0_direction;
    let spec = crate::models::find_model("nextqsm")
        .ok_or_else(|| PipelineError::InvalidConfig("nextqsm not in model registry".into()))?;
    let files = crate::models::all_weight_bytes(spec).map_err(PipelineError::InvalidConfig)?;
    let [bf, vjp] = &files[..] else {
        return Err(PipelineError::InvalidConfig(
            format!("nextqsm expects 2 weight files (BFR, VJP), got {}", files.len()),
        ));
    };
    crate::utils::run_on_network_grid(total_field_ppm, mask, grid, bdir, isotropic, b0_aligned, |f, m, g, b| match tile {
        Some((core, halo)) => crate::inversion::nextqsm_tiled(
            f, m, g, b, bf, vjp, &crate::inversion::TileConfig { core, halo }, progress,
        ),
        None => crate::inversion::nextqsm(f, m, g, b, bf, vjp),
    })
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

/// Stub when built without the `onnx` feature.
#[cfg(not(feature = "onnx"))]
pub fn run_nextqsm(
    _total_field_ppm: &[f64],
    _mask: &[u8],
    _metadata: &ScanMetadata,
    _tile: Option<(usize, usize)>,
    _isotropic: crate::utils::IsotropicResampling,
    _b0_aligned: crate::utils::B0AlignedResampling,
    _progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "NeXtQSM requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Source a QSMnet-family model's weights and run inference (requires the `onnx`
/// feature). `model_id` selects the registry entry (`qsmnet` / `qsmnet-plus`),
/// `norm` supplies that checkpoint's normalization constants.
#[cfg(feature = "onnx")]
fn run_qsmnet(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    model_id: &str,
    tile: Option<(usize, usize)>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    use crate::inversion::QsmnetNorm;
    let norm = match model_id {
        "qsmnet-plus" => QsmnetNorm::qsmnet_plus(),
        _ => QsmnetNorm::qsmnet(),
    };
    let spec = crate::models::find_model(model_id).ok_or_else(|| {
        PipelineError::InvalidConfig(format!("{model_id} not in model registry"))
    })?;
    let bytes = crate::models::primary_weight_bytes(spec)
        .map_err(PipelineError::InvalidConfig)?;
    match tile {
        Some((core, halo)) => crate::inversion::qsmnet_tiled(
            local_field_ppm, mask, grid, &bytes, &norm, &crate::inversion::TileConfig { core, halo }, progress,
        ),
        None => crate::inversion::qsmnet(local_field_ppm, mask, grid, &bytes, &norm),
    }
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
fn run_qsmnet(
    _local_field_ppm: &[f64],
    _mask: &[u8],
    _grid: &crate::Grid,
    _model_id: &str,
    _tile: Option<(usize, usize)>,
    _progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "QSMnet requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Source the QSMnetME weights and run it by the authors' route (requires the `onnx` feature).
/// `tile` (the deep-learning inversions' `(core, halo)`) turns the toolbox's whole-volume pass into
/// a sliding window of `core + 2·halo` rounded up to a multiple of 16, for memory-limited hosts.
#[cfg(feature = "onnx")]
fn run_qsmnetme(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    bdir: (f64, f64, f64),
    tile: Option<(usize, usize)>,
) -> Result<Vec<f64>, PipelineError> {
    let bytes = crate::models::primary_weight("qsmnetme").map_err(PipelineError::InvalidConfig)?;
    let params = crate::inversion::QsmnetmeParams {
        patch: tile.map(|(core, halo)| {
            let p = (core + 2 * halo).max(16).div_ceil(16) * 16;
            (p, p, p)
        }),
    };
    crate::inversion::qsmnetme(
        local_field_ppm, mask, grid, bdir, &bytes, &crate::inversion::QsmnetmeNorm::default(), &params,
    )
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
fn run_qsmnetme(
    _local_field_ppm: &[f64],
    _mask: &[u8],
    _grid: &crate::Grid,
    _bdir: (f64, f64, f64),
    _tile: Option<(usize, usize)>,
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "QSMnetME requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Source the AutoQSM weights and run inference (requires the `onnx` feature).
/// `field` is the **total** field (AutoQSM does its own background removal).
#[cfg(feature = "onnx")]
fn run_autoqsm(
    field: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
) -> Result<Vec<f64>, PipelineError> {
    let spec = crate::models::find_model("autoqsm")
        .ok_or_else(|| PipelineError::InvalidConfig("autoqsm not in model registry".into()))?;
    let bytes = crate::models::primary_weight_bytes(spec).map_err(PipelineError::InvalidConfig)?;
    crate::inversion::autoqsm(field, mask, grid, &bytes)
        .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
fn run_autoqsm(
    _field: &[f64],
    _mask: &[u8],
    _grid: &crate::Grid,
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig(
        "AutoQSM requires building qsm-core with the 'onnx' feature".into(),
    ))
}

/// Source the QSMGAN generator weights and run inference (requires the `onnx` feature).
#[cfg(feature = "onnx")]
fn run_qsmgan(local_field_ppm: &[f64], mask: &[u8], grid: &crate::Grid) -> Result<Vec<f64>, PipelineError> {
    let bytes = crate::models::primary_weight("qsmgan").map_err(PipelineError::InvalidConfig)?;
    crate::inversion::qsmgan(local_field_ppm, mask, grid, &bytes)
        .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

/// Source the IR2QSM weights and run inference (requires the `onnx` feature).
#[cfg(feature = "onnx")]
fn run_ir2qsm(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    tile: Option<(usize, usize)>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    let bytes = crate::models::primary_weight("ir2qsm").map_err(PipelineError::InvalidConfig)?;
    match tile {
        Some((core, halo)) => crate::inversion::ir2qsm_tiled(
            local_field_ppm, mask, grid, &bytes, &crate::inversion::TileConfig { core, halo }, progress,
        ),
        None => crate::inversion::ir2qsm(local_field_ppm, mask, grid, &bytes),
    }
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

/// Source the LPCNN proximal-CNN weights and run inference (requires the `onnx` feature).
/// LPCNN's k-space data-consistency step uses the B0 direction.
#[cfg(feature = "onnx")]
fn run_lpcnn(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    bdir: (f64, f64, f64),
    tile: Option<(usize, usize)>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    let bytes = crate::models::primary_weight("lpcnn").map_err(PipelineError::InvalidConfig)?;
    match tile {
        Some((core, halo)) => crate::inversion::lpcnn_tiled(
            local_field_ppm, mask, grid, bdir, &bytes, &crate::inversion::TileConfig { core, halo }, progress,
        ),
        None => crate::inversion::lpcnn(local_field_ppm, mask, grid, bdir, &bytes),
    }
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

/// Source the MoDL-QSM prior-CNN weights and run inference (requires the `onnx` feature).
/// Output is the STI χ33 component.
#[cfg(feature = "onnx")]
fn run_modl_qsm(
    local_field_ppm: &[f64],
    mask: &[u8],
    grid: &crate::Grid,
    bdir: (f64, f64, f64),
    tile: Option<(usize, usize)>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    let bytes = crate::models::primary_weight("modl-qsm").map_err(PipelineError::InvalidConfig)?;
    match tile {
        Some((core, halo)) => crate::inversion::modl_qsm_tiled(
            local_field_ppm, mask, grid, bdir, &bytes, &crate::inversion::TileConfig { core, halo }, progress,
        ),
        None => crate::inversion::modl_qsm(local_field_ppm, mask, grid, bdir, &bytes),
    }
    .map_err(|e| PipelineError::AlgorithmError(e.to_string()))
}

#[cfg(not(feature = "onnx"))]
fn run_qsmgan(_f: &[f64], _m: &[u8], _g: &crate::Grid) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig("QSMGAN requires building qsm-core with the 'onnx' feature".into()))
}
#[cfg(not(feature = "onnx"))]
fn run_ir2qsm(
    _f: &[f64],
    _m: &[u8],
    _g: &crate::Grid,
    _tile: Option<(usize, usize)>,
    _progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig("IR2QSM requires building qsm-core with the 'onnx' feature".into()))
}
#[cfg(not(feature = "onnx"))]
fn run_lpcnn(
    _f: &[f64],
    _m: &[u8],
    _g: &crate::Grid,
    _b: (f64, f64, f64),
    _tile: Option<(usize, usize)>,
    _progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig("LPCNN requires building qsm-core with the 'onnx' feature".into()))
}
#[cfg(not(feature = "onnx"))]
fn run_modl_qsm(_f: &[f64], _m: &[u8], _g: &crate::Grid, _b: (f64, f64, f64), _tile: Option<(usize, usize)>, _progress: &mut dyn FnMut(usize, usize)) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig("MoDL-QSM requires building qsm-core with the 'onnx' feature".into()))
}

/// The authors' fixed inference conventions for the iQSM/iQFM LoT-Unet family:
/// phase sign `-1` and a 3-voxel mask-erosion radius. These are training-time
/// constants, not user knobs, so the pipeline runners bake them in.
#[cfg(feature = "onnx")]
const IQSM_PHASE_SIGN: f64 = -1.0;
#[cfg(feature = "onnx")]
const IQSM_ERODED_RAD: i32 = 3;

/// A wrapped-phase network (iQSM, iQSM+, iQFM) on an isotropic or B0-aligned grid, the iQSM+
/// authors' way: each echo's phase resampled
/// ([`NetworkGrid::phase_to_net`](crate::utils::NetworkGrid::phase_to_net)), reconstructed on its
/// own by `echo(phase, mask, grid, te)`, taken back to the scan's grid, and the echoes combined
/// there with `weighting` and the scan's magnitudes (`run_iqsm_plus` in `sunhongfu/iQSM_Plus`
/// `inference.py` @1ff4c1f resamples per echo, `run.py:199` combines after).
#[cfg(feature = "onnx")]
#[allow(clippy::too_many_arguments)]
fn phase_network_on_grid(
    plan: &crate::utils::NetworkGrid,
    phases: &[&[f64]],
    magnitudes: &[&[f64]],
    mask: &[u8],
    tes: &[f64],
    weighting: crate::inversion::IqsmEchoWeighting,
    mut echo: impl FnMut(&[f64], &[u8], &crate::Grid, f64) -> Result<Vec<f64>, crate::models::onnx::OnnxError>,
) -> Result<Vec<f64>, PipelineError> {
    let net_mask = plan.mask_to_net(mask);
    crate::inversion::iqsm_echo_weighting::combine_echoes(phases, magnitudes, tes, mask.len(), weighting, |phase, te| {
        let out = echo(&plan.phase_to_net(phase, mask), &net_mask, plan.grid(), te)?;
        Ok(plan.to_scan(&out, &net_mask, mask))
    })
    .map_err(|e: crate::models::onnx::OnnxError| PipelineError::AlgorithmError(e.to_string()))
}

/// Run iQSM single-step reconstruction from wrapped **phase** (joint unwrap +
/// background removal + dipole inversion). Multi-echo inputs are reconstructed
/// per echo and combined with `echo_weighting` (default (magnitude·TE)², the inverse-variance
/// weight; see [`IqsmEchoWeighting`](crate::inversion::IqsmEchoWeighting)). Requires the `onnx`
/// feature + `iqsm` weights.
///
/// `phases`/`magnitudes` are per-echo wrapped-phase / magnitude volumes (column-major);
/// `metadata` supplies the grid, echo times, and B0. Returns susceptibility (ppm),
/// referenced per `reference`.
///
/// `isotropic` runs each echo on an isotropic grid when the voxels are anisotropic, as the iQSM+
/// authors do ([`IsotropicResampling`](crate::utils::IsotropicResampling); default on). A
/// deviation from iQSM's Python, which runs on the scan's grid (its MATLAB demo resamples); see
/// [`crate::inversion::iqsm`](mod@crate::inversion::iqsm). `b0_aligned` runs each echo on a grid
/// rotated so that B0 lies along its third axis when the scan's grid is tilted to B0, since iQSM
/// takes no B0 direction ([`B0AlignedResampling`](crate::utils::B0AlignedResampling); default on, a
/// deviation from both of the authors' codes).
#[cfg(feature = "onnx")]
#[allow(clippy::too_many_arguments)]
pub fn run_iqsm(
    phases: &[&[f64]],
    magnitudes: &[&[f64]],
    mask: &[u8],
    metadata: &ScanMetadata,
    reference: QsmReference,
    tile: Option<(usize, usize)>,
    echo_weighting: crate::inversion::IqsmEchoWeighting,
    isotropic: crate::utils::IsotropicResampling,
    b0_aligned: crate::utils::B0AlignedResampling,
) -> Result<Vec<f64>, PipelineError> {
    metadata.require_contiguous_slices()?;
    let grid = metadata.grid();
    let bytes = crate::models::primary_weight("iqsm").map_err(PipelineError::InvalidConfig)?;
    let tile = tile.map(|(core, halo)| crate::inversion::TileConfig { core, halo });
    let run = |p: &[&[f64]], mg: &[&[f64]], m: &[u8], g: &crate::Grid, tes: &[f64]| {
        crate::inversion::iqsm_multi_echo(
            p, mg, m, g, tes, metadata.field_strength, IQSM_PHASE_SIGN, IQSM_ERODED_RAD, &bytes,
            tile.as_ref(), echo_weighting,
        )
    };
    let chi = match crate::utils::NetworkGrid::new(&grid, mask, metadata.b0_direction, isotropic, b0_aligned) {
        None => run(phases, magnitudes, mask, &grid, &metadata.echo_times)
            .map_err(|e| PipelineError::AlgorithmError(e.to_string()))?,
        Some(plan) => phase_network_on_grid(
            &plan, phases, magnitudes, mask, &metadata.echo_times, echo_weighting,
            |p, m, g, te| run(&[p], &[], m, g, &[te]),
        )?,
    };
    Ok(super::referencing::apply_reference(&chi, mask, reference))
}

#[cfg(not(feature = "onnx"))]
pub fn run_iqsm(
    _phases: &[&[f64]], _magnitudes: &[&[f64]], _mask: &[u8],
    _metadata: &ScanMetadata, _reference: QsmReference, _tile: Option<(usize, usize)>,
    _echo_weighting: crate::inversion::IqsmEchoWeighting, _isotropic: crate::utils::IsotropicResampling,
    _b0_aligned: crate::utils::B0AlignedResampling,
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig("iQSM requires building qsm-core with the 'onnx' feature".into()))
}

/// Run iQSM+ single-step reconstruction from wrapped **phase** (orientation-adaptive
/// variant; the B0 direction is a genuine network input). See [`run_iqsm`]; the echoes are
/// combined with (magnitude·TE)² weights, as in both of the authors' implementations.
///
/// `isotropic` runs each echo on an isotropic grid when the voxels are anisotropic: the authors'
/// own step ([`IsotropicResampling`](crate::utils::IsotropicResampling); default on, `Off` only
/// departs from them).
///
/// The network gets `metadata.b0_direction` on the scan's own axes, with no B0-aligned grid. The
/// authors' axis swap for B0 closer to the second axis than to the third is not ported; hosts
/// resample a scan with B0 closest to the first or second axis to axial first
/// ([`OrientationSupport::ArbitraryWhileClosestToZ`](super::OrientationSupport::ArbitraryWhileClosestToZ)).
#[cfg(feature = "onnx")]
pub fn run_iqsm_plus(
    phases: &[&[f64]],
    magnitudes: &[&[f64]],
    mask: &[u8],
    metadata: &ScanMetadata,
    reference: QsmReference,
    tile: Option<(usize, usize)>,
    isotropic: crate::utils::IsotropicResampling,
) -> Result<Vec<f64>, PipelineError> {
    metadata.require_contiguous_slices()?;
    let grid = metadata.grid();
    let bytes = crate::models::primary_weight("iqsm-plus").map_err(PipelineError::InvalidConfig)?;
    let tile = tile.map(|(core, halo)| crate::inversion::TileConfig { core, halo });
    let run = |p: &[&[f64]], mg: &[&[f64]], m: &[u8], g: &crate::Grid, tes: &[f64]| {
        crate::inversion::iqsm_plus_multi_echo(
            p, mg, m, g, tes, metadata.field_strength, metadata.b0_direction, IQSM_PHASE_SIGN,
            IQSM_ERODED_RAD, &bytes, tile.as_ref(),
        )
    };
    let chi = match crate::utils::IsotropicPlan::new(&grid, isotropic) {
        None => run(phases, magnitudes, mask, &grid, &metadata.echo_times)
            .map_err(|e| PipelineError::AlgorithmError(e.to_string()))?,
        Some(plan) => phase_network_on_grid(
            &crate::utils::NetworkGrid::Isotropic(plan), phases, magnitudes, mask, &metadata.echo_times,
            crate::inversion::IqsmEchoWeighting::MagnitudeSquaredTeSquared,
            |p, m, g, te| run(&[p], &[], m, g, &[te]),
        )?,
    };
    Ok(super::referencing::apply_reference(&chi, mask, reference))
}

#[cfg(not(feature = "onnx"))]
pub fn run_iqsm_plus(
    _phases: &[&[f64]], _magnitudes: &[&[f64]], _mask: &[u8],
    _metadata: &ScanMetadata, _reference: QsmReference, _tile: Option<(usize, usize)>,
    _isotropic: crate::utils::IsotropicResampling,
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig("iQSM+ requires building qsm-core with the 'onnx' feature".into()))
}

/// Run iQFM: joint unwrapping + background removal from wrapped **phase** in one
/// network (the tissue-field head of the iQSM LoT-Unet). Returns the local
/// (background-removed) field in ppm — feed it to any dipole inversion. This is a
/// deep-learning replacement for the unwrap + BFR stages, not an inversion. Multi-echo
/// inputs are combined with `echo_weighting`, as in [`run_iqsm`].
/// Requires the `onnx` feature + `iqfm` weights.
///
/// `isotropic` runs each echo on an isotropic grid when the voxels are anisotropic, as for
/// [`run_iqsm`] (default on; a deviation from the original: see [`crate::inversion::iqfm`](mod@crate::inversion::iqfm)).
/// `b0_aligned` runs each echo on a B0-aligned grid when the scan's grid is tilted to B0, as for
/// [`run_iqsm`] (default on).
#[cfg(feature = "onnx")]
#[allow(clippy::too_many_arguments)]
pub fn run_iqfm(
    phases: &[&[f64]],
    magnitudes: &[&[f64]],
    mask: &[u8],
    metadata: &ScanMetadata,
    tile: Option<(usize, usize)>,
    echo_weighting: crate::inversion::IqsmEchoWeighting,
    isotropic: crate::utils::IsotropicResampling,
    b0_aligned: crate::utils::B0AlignedResampling,
) -> Result<Vec<f64>, PipelineError> {
    metadata.require_contiguous_slices()?;
    let grid = metadata.grid();
    let bytes = crate::models::primary_weight("iqfm").map_err(PipelineError::InvalidConfig)?;
    let tile = tile.map(|(core, halo)| crate::inversion::TileConfig { core, halo });
    let run = |p: &[&[f64]], mg: &[&[f64]], m: &[u8], g: &crate::Grid, tes: &[f64]| {
        crate::inversion::iqfm_multi_echo(
            p, mg, m, g, tes, metadata.field_strength, IQSM_PHASE_SIGN, IQSM_ERODED_RAD, &bytes,
            tile.as_ref(), echo_weighting,
        )
    };
    match crate::utils::NetworkGrid::new(&grid, mask, metadata.b0_direction, isotropic, b0_aligned) {
        None => run(phases, magnitudes, mask, &grid, &metadata.echo_times)
            .map_err(|e| PipelineError::AlgorithmError(e.to_string())),
        Some(plan) => phase_network_on_grid(
            &plan, phases, magnitudes, mask, &metadata.echo_times, echo_weighting,
            |p, m, g, te| run(&[p], &[], m, g, &[te]),
        ),
    }
}

#[cfg(not(feature = "onnx"))]
pub fn run_iqfm(
    _phases: &[&[f64]], _magnitudes: &[&[f64]], _mask: &[u8], _metadata: &ScanMetadata,
    _tile: Option<(usize, usize)>, _echo_weighting: crate::inversion::IqsmEchoWeighting,
    _isotropic: crate::utils::IsotropicResampling, _b0_aligned: crate::utils::B0AlignedResampling,
) -> Result<Vec<f64>, PipelineError> {
    Err(PipelineError::InvalidConfig("iQFM requires building qsm-core with the 'onnx' feature".into()))
}

/// Run TGV single-step QSM reconstruction.
///
/// Multi-echo data goes through field mapping first and TGV runs on the field in ppm
/// ([`TgvInput::FieldPpm`](crate::inversion::TgvInput::FieldPpm)), expressed as phase at the
/// echo time [`TgvParams::te`](crate::inversion::TgvParams::te) gives (by default a fixed 5 ms
/// reference TE). Single-echo data goes in as the wrapped phase with its echo time
/// ([`TgvInput::WrappedPhase`](crate::inversion::TgvInput::WrappedPhase)), and TGV handles
/// unwrapping as well (with a reference TE, α are scaled by TE/reference TE, the same problem).
/// Either way the scan's field strength is passed, α are in the reference's rad units at the
/// TE `te` gives and the scan's B0, and TGV also does background removal and inversion. A multi-echo field is defined only in its
/// [`valid_mask`](super::FieldMappingResult::valid_mask), so TGV runs (and χ is non-zero) there.
///
/// # Returns
/// Susceptibility map in ppm (unreferenced — call `apply_reference` after)
pub fn run_tgv(
    phases: &[&[f64]],
    magnitudes: Option<&[&[f64]]>,
    mask: &[u8],
    metadata: &ScanMetadata,
    field_mapping_config: &FieldMappingConfig,
    tgv_params: &crate::inversion::TgvParams,
    reference: QsmReference,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f64>, PipelineError> {
    use crate::inversion::TgvInput;

    metadata.require_contiguous_slices()?;
    let grid = metadata.grid();
    let (bx, by, bz) = metadata.b0_direction;

    // The reference (QuantitativeSusceptibilityMappingTGV.jl) takes one echo and its TE; a
    // multi-echo field map is converted at the echo time tgv_params.te gives, and tgv_qsm
    // interprets α at that TE for a single wrapped echo too.
    let echo_times = &metadata.echo_times;
    let te_s = if phases.len() > 1 {
        tgv_params.te.resolve(echo_times)
    } else {
        crate::EchoTime::First.resolve(echo_times)
    }
    .map_err(|e| PipelineError::InvalidInput(format!("TGV: {e}")))?;
    let b0_t = metadata.field_strength;
    if !(b0_t.is_finite() && b0_t > 0.0) {
        return Err(PipelineError::InvalidInput(format!(
            "TGV needs a positive field strength, got B0 = {b0_t} T"
        )));
    }

    let (chi_ppm, chi_mask) = if phases.len() > 1 {
        let field_result = super::field_mapping::run_field_mapping(
            phases, magnitudes, mask, metadata,
            field_mapping_config, &mut |_, _| {},
        )?;
        // The field is defined only in `valid_mask` (MCPC-3D-S may leave part of the brain mask
        // without a phase offset), so TGV and the referencing work there.
        let chi = crate::inversion::tgv_qsm(
            TgvInput::FieldPpm { field: &field_result.b0_field_ppm, echo_times, b0_t },
            &field_result.valid_mask, &grid, tgv_params, (bx, by, bz), &mut *progress,
        )?;
        (chi, field_result.valid_mask)
    } else {
        let input = TgvInput::WrappedPhase {
            phase: phases[0],
            te_s,
            b0_t,
        };
        (crate::inversion::tgv_qsm(input, mask, &grid, tgv_params, (bx, by, bz), &mut *progress)?, mask.to_vec())
    };

    Ok(super::referencing::apply_reference(&chi_ppm, &chi_mask, reference))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calls the stage, rather than inspecting its source as the coverage test in `config.rs`
    /// does, so the refusal is proven to happen for a real inversion.
    /// NeXtQSM is reachable both as an `InversionAlgorithm` and as a standalone entry point, so
    /// both ways in have to refuse a gap. This covers the dispatcher route, which works in any
    /// build; the standalone route needs the `onnx` feature, because without it `run_nextqsm`
    /// is the stub and reporting the missing feature is more use than reporting the gap. What
    /// guarantees the standalone route in a default build is the source-level coverage test in
    /// `config.rs`, which reads the `onnx` body and requires the call to be there.
    ///
    /// Note what this does *not* pin: the NeXtQSM route is now defended twice, once in the
    /// dispatcher and once inside `run_nextqsm`, so deleting either one on its own leaves this
    /// test passing. Checked by perturbation — removing the dispatcher's call was caught only
    /// by the coverage test and by the default-algorithm test below, which has no second line
    /// of defence behind it. Both call sites are pinned by the coverage test, not by this one.
    #[test]
    fn nextqsm_refuses_a_gapped_acquisition_through_the_dispatcher() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let config = InversionConfig {
            algorithm: InversionAlgorithm::Nextqsm,
            ..InversionConfig::default()
        };
        let err = run_dipole_inversion(
            &vec![0.01; n], &vec![1u8; n], &gapped_meta(nx, ny, nz), &config, None, &mut |_, _| {},
        )
        .expect_err("a gapped volume must be refused");
        let PipelineError::InvalidInput(msg) = &err else { panic!("{err:?}") };
        assert!(msg.contains("1.0000 mm gap"), "{msg}");
    }

    /// The standalone entry point. Needs `onnx` for the real function to exist, but still does
    /// no I/O: the check runs before the weight registry is touched, which is the whole point
    /// of refusing before any work.
    #[cfg(feature = "onnx")]
    #[test]
    fn nextqsm_refuses_a_gapped_acquisition_standalone() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let err = run_nextqsm(
            &vec![0.01; n], &vec![1u8; n], &gapped_meta(nx, ny, nz), None, Default::default(), Default::default(), &mut |_, _| {},
        )
        .expect_err("a gapped volume must be refused");
        let PipelineError::InvalidInput(msg) = &err else { panic!("{err:?}") };
        assert!(msg.contains("1.0000 mm gap"), "{msg}");
    }

    /// 3 mm pitch with 2 mm slices: a 1 mm gap.
    fn gapped_meta(nx: usize, ny: usize, nz: usize) -> ScanMetadata {
        ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 3.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: Some(crate::grid::SliceGeometry { thickness: 2.0, axis: 2 }),
            affine: None,
        }
    }

    #[test]
    fn a_gapped_acquisition_is_refused_before_any_work() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let field = vec![0.01; n];
        let mask = vec![1u8; n];
        let mut meta = ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 3.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig::default();

        assert!(run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).is_ok());
        meta.slice_geometry = Some(crate::grid::SliceGeometry { thickness: 3.0, axis: 2 });
        assert!(run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).is_ok());

        meta.slice_geometry = Some(crate::grid::SliceGeometry { thickness: 2.0, axis: 2 });
        let err = run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {})
            .expect_err("a gapped volume must be refused");
        let PipelineError::InvalidInput(msg) = &err else { panic!("{err:?}") };
        assert!(msg.contains("1.0000 mm gap"), "{msg}");
    }

    #[test]
    fn test_inversion_tkd() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let field = vec![0.01; n];
        let mask = vec![1u8; n];
        let meta = ScanMetadata {
            dims: (nx, ny, nz),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig {
            algorithm: InversionAlgorithm::Tkd,
            ..Default::default()
        };

        let result = run_dipole_inversion(
            &field, &mask, &meta, &config, None, &mut |_, _| {},
        );
        assert!(result.is_ok());
        assert_eq!(result.unwrap().len(), n);
    }

    fn make_inversion_test(alg: InversionAlgorithm) -> Vec<f64> {
        make_inversion_test_with(InversionConfig { algorithm: alg, ..Default::default() })
    }

    fn make_inversion_test_with(config: InversionConfig) -> Vec<f64> {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let field = vec![0.01; n];
        let mask = vec![1u8; n];
        let meta = ScanMetadata {
            dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).unwrap()
    }

    #[test]
    fn test_inversion_tsvd() {
        let chi = make_inversion_test(InversionAlgorithm::Tsvd);
        assert_eq!(chi.len(), 8 * 8 * 8);
    }

    #[test]
    fn test_inversion_tikhonov() {
        let chi = make_inversion_test(InversionAlgorithm::Tikhonov);
        assert_eq!(chi.len(), 8 * 8 * 8);
    }

    #[test]
    fn test_inversion_tv() {
        let chi = make_inversion_test(InversionAlgorithm::Tv);
        assert_eq!(chi.len(), 8 * 8 * 8);
    }

    #[test]
    fn test_inversion_rts() {
        let chi = make_inversion_test(InversionAlgorithm::Rts);
        assert_eq!(chi.len(), 8 * 8 * 8);
    }

    #[test]
    fn test_inversion_nltv() {
        let n = 8 * 8 * 8;
        let field = vec![0.01; n];
        let mask = vec![1u8; n];
        let mag = vec![1.0; n];
        let meta = ScanMetadata {
            dims: (8, 8, 8), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig { algorithm: InversionAlgorithm::Nltv, ..Default::default() };
        let chi = run_dipole_inversion(&field, &mask, &meta, &config, Some(&mag), &mut |_, _| {}).unwrap();
        assert_eq!(chi.len(), n);
        // the magnitude is required
        let r = run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {});
        assert!(matches!(r, Err(PipelineError::InvalidInput(_))));
    }

    /// HD-QSM takes every echo's magnitude and weights by their Eq. 2 combination: the
    /// pipeline's result is `hdqsm` given `hdqsm_magnitude`; a combined magnitude or none is
    /// refused.
    #[test]
    fn test_inversion_hdqsm_takes_the_echo_magnitudes() {
        let n = 8 * 8 * 8;
        let field: Vec<f64> = (0..n).map(|i| 0.01 * ((i % 7) as f64 - 3.0)).collect();
        let mask = vec![1u8; n];
        let echoes: Vec<f64> = (0..2 * n).map(|i| 1.0 + (i % 5) as f64).collect();
        let meta = ScanMetadata {
            dims: (8, 8, 8), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005, 0.01], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let hdqsm = crate::inversion::HdQsmParams { max_iter_l1: 2, max_iter_l2: 2, ..Default::default() };
        let config = InversionConfig { algorithm: InversionAlgorithm::Hdqsm, hdqsm: hdqsm.clone(), ..Default::default() };
        let chi = run_dipole_inversion(&field, &mask, &meta, &config, Some(&echoes), &mut |_, _| {}).unwrap();
        let mag = crate::inversion::hdqsm_magnitude(&echoes, &meta.echo_times);
        let grid = meta.grid();
        let direct = crate::inversion::hdqsm(&field, &mask, Some(&mag), &grid, meta.b0_direction, &hdqsm, |_, _| {});
        assert_eq!(chi, direct);
        for magnitude in [Some(&echoes[..n]), None] {
            let r = run_dipole_inversion(&field, &mask, &meta, &config, magnitude, &mut |_, _| {});
            assert!(matches!(r, Err(PipelineError::InvalidInput(_))));
        }
    }

    #[test]
    fn test_inversion_ilsqr() {
        let ilsqr = crate::inversion::IlsqrParams { max_iter: 3, ..Default::default() };
        let chi = make_inversion_test_with(InversionConfig { algorithm: InversionAlgorithm::Ilsqr, ilsqr, ..Default::default() });
        assert_eq!(chi.len(), 8 * 8 * 8);
    }

    #[test]
    fn test_inversion_ilsqr_rejects_bad_padding() {
        let meta = ScanMetadata {
            dims: (8, 8, 8), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        for pad_mm in [-1.0, f64::NAN, f64::INFINITY] {
            let ilsqr = crate::inversion::IlsqrParams { pad_mm, ..Default::default() };
            let config = InversionConfig { algorithm: InversionAlgorithm::Ilsqr, ilsqr, ..Default::default() };
            let r = run_dipole_inversion(&[0.01; 512], &[1u8; 512], &meta, &config, None, &mut |_, _| {});
            assert!(matches!(r, Err(PipelineError::InvalidConfig(_))), "pad {pad_mm} accepted");
        }
    }

    #[test]
    fn test_inversion_star() {
        let star = crate::inversion::StarParams { pad: [4; 3], ..Default::default() };
        let chi = make_inversion_test_with(InversionConfig { algorithm: InversionAlgorithm::Star, star, ..Default::default() });
        assert_eq!(chi.len(), 8 * 8 * 8);
        assert!(chi.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_inversion_star_rejects_a_bad_field_strength() {
        let meta = ScanMetadata {
            dims: (8, 8, 8), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 0.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig { algorithm: InversionAlgorithm::Star, ..Default::default() };
        let r = run_dipole_inversion(&[0.01; 512], &[1u8; 512], &meta, &config, None, &mut |_, _| {});
        assert!(matches!(r, Err(PipelineError::InvalidConfig(_))));
    }

    /// STAR uses the scan's B0 direction (not STI Suite GUI's default `[0 0 1]`): the
    /// pipeline's result on an oblique scan is `star_qsm` with that direction.
    #[test]
    fn test_inversion_star_uses_metadata_b0_direction() {
        let (nx, ny, nz) = (12, 12, 12);
        let n = nx * ny * nz;
        let field: Vec<f64> = (0..n).map(|l| 0.01 * ((l % nx) as f64 - 5.5) + 0.02 * ((l / (nx * ny)) as f64 - 5.5)).collect();
        let mask = vec![1u8; n];
        let bdir = (0.3, -0.2, 0.932);
        let meta = ScanMetadata {
            dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 3.0, b0_direction: bdir,
            slice_geometry: None,
            affine: None,
        };
        let star = crate::inversion::StarParams { pad: [2; 3], ..Default::default() };
        let config = InversionConfig { algorithm: InversionAlgorithm::Star, star: star.clone(), ..Default::default() };
        let chi = run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).unwrap();
        let grid = crate::Grid::new(nx, ny, nz, 1.0, 1.0, 1.0);
        let params = crate::inversion::StarParams { echo_times: vec![0.005], b0: 3.0, ..star };
        let want = crate::inversion::star_qsm(&field, &mask, &grid, bdir, &params, |_, _| {});
        let axial = crate::inversion::star_qsm(&field, &mask, &grid, (0.0, 0.0, 1.0), &params, |_, _| {});
        assert_eq!(chi, want);
        assert_ne!(chi, axial, "the direction must matter for this test to mean anything");
    }

    #[test]
    fn test_fansi_family_requires_magnitude() {
        let meta = ScanMetadata {
            dims: (8, 8, 8), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        for algorithm in [InversionAlgorithm::Fansi, InversionAlgorithm::FansiTgv, InversionAlgorithm::L1qsm] {
            let mut config = InversionConfig { algorithm, ..Default::default() };
            config.fansi.max_iter = 2;
            config.l1qsm.max_iter = 2;
            let r = run_dipole_inversion(&[0.01; 512], &[1u8; 512], &meta, &config, None, &mut |_, _| {});
            assert!(matches!(r, Err(PipelineError::InvalidInput(_))), "{algorithm:?} ran without magnitude");
            let mag = [1.0; 512];
            let r = run_dipole_inversion(&[0.01; 512], &[1u8; 512], &meta, &config, Some(&mag), &mut |_, _| {});
            assert!(r.is_ok(), "{algorithm:?} failed with magnitude");
        }
    }

    #[test]
    fn test_inversion_amp_pe() {
        let chi = make_inversion_test(InversionAlgorithm::AmpPe);
        assert_eq!(chi.len(), 8 * 8 * 8);
    }

    #[test]
    fn test_inversion_lsqr() {
        let chi = make_inversion_test(InversionAlgorithm::Lsqr);
        assert_eq!(chi.len(), 8 * 8 * 8);
        assert!(chi.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_inversion_heidi() {
        // A short NESTA budget: the default runs all 8 x 500 iterations (tolerance eps).
        let heidi = crate::inversion::HeidiParams { continuation_steps: 2, inner_iterations: 20, ..Default::default() };
        let chi = make_inversion_test_with(InversionConfig { algorithm: InversionAlgorithm::Lsqr, apply_heidi: true, heidi, ..Default::default() });
        assert_eq!(chi.len(), 8 * 8 * 8);
        assert!(chi.iter().all(|v| v.is_finite()));
    }

    /// The hard errors of HEIDI after another inversion: a truncation threshold above the
    /// cone's, and a method with no local field.
    #[test]
    fn heidi_seed_problems() {
        let mut c = InversionConfig { algorithm: InversionAlgorithm::Tkd, ..Default::default() };
        assert_eq!(heidi_seed_problem(&c), None, "HEIDI off");
        c.apply_heidi = true;
        assert!(heidi_seed_problem(&c).is_some(), "TKD's default threshold is above the cone's 0.1");
        c.tkd.threshold = 0.1;
        assert_eq!(heidi_seed_problem(&c), None);
        c.heidi.cone_threshold = 0.05;
        assert!(heidi_seed_problem(&c).is_some(), "checks the configured cone threshold");
        c.algorithm = InversionAlgorithm::Tsvd;
        c.tsvd.threshold = 0.2;
        assert!(heidi_seed_problem(&c).is_some());
        for a in [InversionAlgorithm::Tfi, InversionAlgorithm::Qsmart, InversionAlgorithm::Tgv, InversionAlgorithm::Iqsm] {
            let c = InversionConfig { algorithm: a, apply_heidi: true, ..Default::default() };
            assert!(heidi_seed_problem(&c).is_some(), "{a:?} has no local field");
        }
        for a in [InversionAlgorithm::Lsqr, InversionAlgorithm::Rts, InversionAlgorithm::Medi, InversionAlgorithm::Ndi] {
            let c = InversionConfig { algorithm: a, apply_heidi: true, ..Default::default() };
            assert_eq!(heidi_seed_problem(&c), None, "{a:?}");
        }
    }

    /// HEIDI after TKD: `run_dipole_inversion` fills the cone of TKD's result, and refuses a TKD
    /// threshold above the cone's.
    #[test]
    fn heidi_after_tkd() {
        let heidi = crate::inversion::HeidiParams { continuation_steps: 2, inner_iterations: 5, ..Default::default() };
        let mut config = InversionConfig { algorithm: InversionAlgorithm::Tkd, apply_heidi: true, heidi, ..Default::default() };
        assert!(config.cone_fill_after());
        let meta = ScanMetadata {
            dims: (8, 8, 8), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let r = run_dipole_inversion(&[0.01; 512], &[1u8; 512], &meta, &config, None, &mut |_, _| {});
        assert!(matches!(r, Err(PipelineError::InvalidConfig(_))), "TKD's default threshold > cone 0.1 must be refused");
        config.tkd.threshold = 0.1;
        let chi = make_inversion_test_with(config.clone());
        assert!(chi.iter().all(|v| v.is_finite()));
        config.apply_heidi = false;
        let tkd = make_inversion_test_with(config);
        assert_ne!(chi, tkd, "the cone was not filled");
    }

    /// HEIDI runs LSQR first, so its progress must advance monotonically across
    /// both stages and end at the combined total rather than restarting.
    #[test]
    fn test_heidi_progress_is_monotonic() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let meta = ScanMetadata {
            dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig {
            algorithm: InversionAlgorithm::Lsqr,
            apply_heidi: true,
            heidi: crate::inversion::HeidiParams {
                continuation_steps: 2,
                inner_iterations: 4,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut seen: Vec<(usize, usize)> = Vec::new();
        run_dipole_inversion(
            &vec![0.01; n], &vec![1u8; n], &meta, &config, None,
            &mut |i, t| seen.push((i, t)),
        )
        .unwrap();

        assert!(!seen.is_empty(), "no progress was reported");
        assert!(
            seen.windows(2).all(|w| w[0].0 <= w[1].0),
            "progress went backwards: {seen:?}"
        );
        let total = seen[0].1;
        assert!(seen.iter().all(|&(_, t)| t == total), "total changed mid-run");
        assert!(seen.last().unwrap().0 <= total);
    }

    /// MEDI gets the ppm field, the field strength and the echo times, and needs the magnitude
    /// of every echo.
    #[test]
    fn test_inversion_medi() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let field: Vec<f64> = (0..n).map(|i| 0.01 * ((i * 7) % 5) as f64).collect();
        let mask = vec![1u8; n];
        let mag: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 3) % 7) as f64).collect();
        let medi = crate::inversion::MediParams { max_iter: 2, cg_max_iter: 5, smv: false, ..Default::default() };
        let config = InversionConfig { algorithm: InversionAlgorithm::Medi, medi: medi.clone(), ..Default::default() };
        use crate::inversion::EchoMagnitudes;
        let echoes: Vec<f64> = (0..3 * n).map(|i| 1.0 + ((i * 5) % 9) as f64).collect();
        let cases: [(Vec<f64>, &[f64], usize); 2] = [
            (vec![0.004, 0.010, 0.016], &echoes, 3),
            (vec![0.02], &mag, 1),
        ];
        for (tes, given, n_echoes) in cases {
            let meta = ScanMetadata {
                dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0),
                echo_times: tes, field_strength: 7.0, b0_direction: (0.0, 0.0, 1.0),
                slice_geometry: None,
                affine: None,
            };
            let via_stage = run_dipole_inversion(&field, &mask, &meta, &config, Some(given), &mut |_, _| {}).unwrap();
            let params = crate::inversion::MediParams { b0: 7.0, echo_times: meta.echo_times.clone(), ..medi.clone() };
            let direct = crate::inversion::medi(
                &field, &mask, EchoMagnitudes { data: given, n_echoes }, &meta.grid(), meta.b0_direction, &params, |_, _| {},
            );
            assert_eq!(via_stage, direct);
            assert!(run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).is_err());
            assert!(run_dipole_inversion(&field, &mask, &meta, &config, Some(&given[..n - 1]), &mut |_, _| {}).is_err());
        }
        // a combined magnitude of multi-echo data, or decreasing echo times, are refused; uneven
        // echoes run with Fit_ppm_complex_TE's noise map
        let meta = |tes: Vec<f64>| ScanMetadata {
            dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0),
            echo_times: tes, field_strength: 7.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        assert!(run_dipole_inversion(&field, &mask, &meta(vec![0.004, 0.010, 0.016]), &config, Some(&mag), &mut |_, _| {}).is_err());
        assert!(run_dipole_inversion(&field, &mask, &meta(vec![0.020, 0.010, 0.004]), &config, Some(&echoes), &mut |_, _| {}).is_err());
        assert!(run_dipole_inversion(&field, &mask, &meta(vec![0.004, 0.010, 0.020]), &config, Some(&echoes), &mut |_, _| {}).is_ok());

        // MEDI-mSMV needs R2* (three or more echoes) for its vessel mask: refused with one echo,
        // and with three it is medi() with mSMV on
        let msmv = InversionConfig {
            medi: crate::inversion::MediParams { msmv: Some(crate::inversion::MsmvParams::default()), ..medi.clone() },
            ..config.clone()
        };
        let err = run_dipole_inversion(&field, &mask, &meta(vec![0.02]), &msmv, Some(&mag), &mut |_, _| {});
        assert!(matches!(err, Err(PipelineError::InvalidInput(ref m)) if m.contains("mSMV")), "{err:?}");
        let m3 = meta(vec![0.004, 0.010, 0.016]);
        let via_stage = run_dipole_inversion(&field, &mask, &m3, &msmv, Some(&echoes), &mut |_, _| {}).unwrap();
        let params = crate::inversion::MediParams { b0: 7.0, echo_times: m3.echo_times.clone(), ..msmv.medi.clone() };
        let direct = crate::inversion::medi(
            &field, &mask, EchoMagnitudes { data: &echoes, n_echoes: 3 }, &m3.grid(), m3.b0_direction, &params, |_, _| {},
        );
        assert_eq!(via_stage, direct);
    }

    /// TFI is a total-field method (`InversionConfig::input`): the dispatcher hands `tfi` the
    /// field in ppm with the brain mask, the field strength and the echo spacing from metadata,
    /// and refuses to run without a magnitude.
    /// Each method's echo time for the ppm→rad conversion defaults to its reference's choice
    /// (sources on the parameters), except TGV's, a fixed 5 ms reference TE (its module docs,
    /// *Default weights*; the reference's first echo is `TgvParams::tgvjl`).
    #[test]
    fn echo_time_defaults_are_the_references() {
        use crate::EchoTime::{First, Last, Spacing, Sum};
        let c = InversionConfig::default();
        assert_eq!(c.ndi.te, First);
        assert_eq!(c.fansi.te, Spacing);
        assert_eq!(c.l1qsm.te, First);
        assert_eq!(c.whqsm.te, First);
        assert_eq!(c.whqsm.weight, crate::inversion::WhQsmWeight::Flat);
        assert_eq!(c.nltv.te, First);
        assert_eq!(c.tgv.te, crate::EchoTime::Seconds(crate::inversion::tgv::DEFAULT_REFERENCE_TE_S));
        assert_eq!(crate::inversion::TgvParams::tgvjl().te, First);
        assert_eq!(c.star.te, Sum);
        assert_eq!(c.medi.te, Spacing);
        assert_eq!(c.tfi.te, Spacing);
        assert_eq!(c.heidi.te, Last);
    }

    /// The dispatcher hands a method the scan's echo times and the method's own `te` choice,
    /// and refuses echo times the choice cannot use.
    #[test]
    fn dispatcher_converts_at_the_chosen_echo_time() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let field: Vec<f64> = (0..n).map(|i| 0.05 * ((i as f64) * 0.37).sin()).collect();
        let mask = vec![1u8; n];
        let mag = vec![1.0; n];
        let meta = ScanMetadata {
            dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.004, 0.012, 0.020], field_strength: 3.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let ndi = crate::inversion::NdiParams { max_iter: 3, ..Default::default() };
        let run = |te| {
            let config = InversionConfig {
                algorithm: InversionAlgorithm::Ndi,
                ndi: crate::inversion::NdiParams { te, ..ndi.clone() },
                ..Default::default()
            };
            run_dipole_inversion(&field, &mask, &meta, &config, Some(&mag), &mut |_, _| {})
        };
        let direct = |te_s: f64| crate::inversion::ndi(
            &field, &mask, &mag, &meta.grid(), meta.b0_direction,
            &crate::inversion::NdiParams { echo_times: vec![te_s], te: crate::EchoTime::First, ..ndi.clone() },
            |_, _| {},
        );
        // the echo spacing, 8 ms, and the last echo
        assert_eq!(run(crate::EchoTime::Spacing).unwrap(), direct(0.012 - 0.004));
        assert_eq!(run(crate::EchoTime::Last).unwrap(), direct(0.020));
        assert_ne!(direct(0.004), direct(0.012 - 0.004));
        let meta_none = ScanMetadata { echo_times: vec![], ..meta.clone() };
        let config = InversionConfig { algorithm: InversionAlgorithm::Ndi, ndi, ..Default::default() };
        let err = run_dipole_inversion(&field, &mask, &meta_none, &config, Some(&mag), &mut |_, _| {})
            .unwrap_err();
        assert!(err.to_string().contains("first echo time"), "{err}");
        // WH-QSM's default flat weight needs no magnitude; a magnitude weight does
        let whqsm = crate::inversion::WhQsmParams { max_iter: 2, ..Default::default() };
        let config = InversionConfig { algorithm: InversionAlgorithm::Whqsm, whqsm: whqsm.clone(), ..Default::default() };
        assert!(run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).is_ok());
        let config = InversionConfig {
            whqsm: crate::inversion::WhQsmParams { weight: crate::inversion::WhQsmWeight::MaxNormalised, ..whqsm },
            ..config
        };
        let err = run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).unwrap_err();
        assert!(err.to_string().contains("needs magnitude data"), "{err}");
    }

    #[test]
    fn tfi_gets_the_total_field_and_scan_parameters() {
        let (nx, ny, nz) = (10, 10, 10);
        let n = nx * ny * nz;
        // a background ramp plus a local bump: a total field
        let field: Vec<f64> = (0..n)
            .map(|i| {
                let (x, y, z) = ((i % nx) as f64, ((i / nx) % ny) as f64, (i / (nx * ny)) as f64);
                0.5 * (z - 4.5) / 4.5 + 0.02 * (-((x - 4.5).powi(2) + (y - 4.5).powi(2) + (z - 4.5).powi(2)) / 4.0).exp()
            })
            .collect();
        let mask: Vec<u8> = (0..n)
            .map(|i| {
                let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
                u8::from((2..8).contains(&x) && (2..8).contains(&y) && (2..8).contains(&z))
            })
            .collect();
        let mag: Vec<f64> = (0..n).map(|i| 1.0 + (i % 3) as f64).collect();
        let meta = ScanMetadata {
            dims: (nx, ny, nz), voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.004, 0.010, 0.016], field_strength: 7.0, b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig { algorithm: InversionAlgorithm::Tfi, ..Default::default() };
        assert_eq!(config.input(2), InversionInput::TotalField);
        let tfi = crate::inversion::TfiParams { max_iter: 2, cg_max_iter: 5, ..config.tfi.clone() };
        let config = InversionConfig { tfi: tfi.clone(), ..config };
        // converted at the echo spacing, TE(2) - TE(1), as MEDI's readers set delta_TE
        let params = crate::inversion::TfiParams { b0: 7.0, echo_times: meta.echo_times.clone(), ..tfi };
        let echoes: Vec<f64> = (0..3 * n).map(|i| 1.0 + ((i * 5) % 9) as f64).collect();
        let via_stage = run_dipole_inversion(&field, &mask, &meta, &config, Some(&echoes), &mut |_, _| {}).unwrap();
        let direct = crate::inversion::tfi(
            &field, &mask, crate::inversion::EchoMagnitudes { data: &echoes, n_echoes: 3 },
            &meta.grid(), meta.b0_direction, &params, |_, _| {},
        );
        assert_eq!(via_stage, direct);
        assert!(via_stage.iter().all(|v| v.is_finite()));
        // a combined magnitude of multi-echo data is refused
        assert!(run_dipole_inversion(&field, &mask, &meta, &config, Some(&mag), &mut |_, _| {}).is_err());
        assert!(run_dipole_inversion(&field, &mask, &meta, &config, Some(&mag[..n - 1]), &mut |_, _| {}).is_err());
        assert!(run_dipole_inversion(&field, &mask, &meta, &config, None, &mut |_, _| {}).is_err());
    }

    #[test]
    fn test_inversion_rejects_tgv() {
        let n = 64;
        let meta = ScanMetadata {
            dims: (4, 4, 4),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: None,
            affine: None,
        };
        let config = InversionConfig {
            algorithm: InversionAlgorithm::Tgv,
            ..Default::default()
        };

        let result = run_dipole_inversion(
            &vec![0.0; n], &vec![1u8; n], &meta, &config, None, &mut |_, _| {},
        );
        assert!(result.is_err());
    }
}
