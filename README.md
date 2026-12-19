# QSM.rs

A Rust library for Quantitative Susceptibility Mapping (QSM) of the brain.

QSM.rs provides a complete set of algorithms for reconstructing magnetic susceptibility maps from MRI phase data, including brain extraction, phase unwrapping, background field removal, and dipole inversion.

**[Website](https://astewartau.github.io/QSM.rs/)** · **[API Documentation](https://astewartau.github.io/QSM.rs/api/qsm_core/)**

QSM.rs is the shared reconstruction engine behind the wider QSM ecosystem: the
[QSMxT](https://qsmxt.github.io/QSMxT/) command-line pipeline and the
[QSMbly](https://astewartau.github.io/qsmbly/) in-browser app both call directly into this
library, and [QSM-CI](https://qsmxt.github.io/QSM-CI/) benchmarks these methods against
phantom ground truth. See the [ecosystem hub](https://qsmxt.github.io/) for an overview.

## Installation

Add `qsm-core` to your `Cargo.toml`:

```toml
[dependencies]
qsm-core = { git = "https://github.com/astewartau/QSM.rs" }
```

### Feature flags

| Feature | Enables |
|---------|---------|
| `parallel` | Rayon multi-threading (and multithreaded ONNX kernels with `onnx`) |
| `simd` | SIMD-accelerated inner loops via `wide` |
| `onnx` | Deep-learning methods, run through the pure-Rust `tract` engine (native and WASM) |
| `download` | Native download and SHA-256-checked caching of model weights (see `qsm_core::models`) |
| `introspection` | `Serialize` on the `*Params` structs, for tooling that inspects parameter names |

```toml
[dependencies]
qsm-core = { git = "https://github.com/astewartau/QSM.rs", features = ["parallel", "onnx"] }
```

Model weights are not bundled: deep-learning functions take the ONNX bytes from the caller.

## Usage

There are two ways to use the crate. Both are demonstrated as runnable examples
([`examples/pipeline_highlevel.rs`](examples/pipeline_highlevel.rs),
[`examples/pipeline_lowlevel.rs`](examples/pipeline_lowlevel.rs)):

```
cargo run --release --example pipeline_highlevel
cargo run --release --example pipeline_lowlevel
```

### High-level pipeline (recommended)

Describe the scan once with a `ScanMetadata`, then run the stages. The `run_*`
functions dispatch to the configured algorithm and handle unit conversions
internally.

```rust,no_run
use qsm_core::pipeline::{
    ScanMetadata, FieldMappingConfig, BgRemovalConfig, InversionConfig, QsmReference,
    run_field_mapping, run_bg_removal, run_dipole_inversion, apply_reference,
};

# fn run(phase: Vec<f64>, magnitude: Vec<f64>, mask: Vec<u8>) -> Result<(), qsm_core::pipeline::PipelineError> {
let meta = ScanMetadata {
    dims: (128, 128, 64),
    voxel_size: (1.0, 1.0, 1.0),
    echo_times: vec![0.020],        // seconds
    field_strength: 3.0,            // Tesla
    b0_direction: (0.0, 0.0, 1.0),
};

let phases: Vec<&[f64]> = vec![&phase];
let mags: Vec<&[f64]> = vec![&magnitude];

let field = run_field_mapping(&phases, Some(&mags), &mask, &meta,
    &FieldMappingConfig::default(), &mut |_, _| {})?;
let bg = run_bg_removal(&field.b0_field_ppm, &mask, &meta,
    &BgRemovalConfig::default(), Some(&magnitude), &mut |_, _| {})?;
let chi = run_dipole_inversion(&bg.local_field_ppm, &bg.eroded_mask, &meta,
    &InversionConfig::default(), Some(&magnitude), &mut |_, _| {})?;
let chi = apply_reference(&chi, &bg.eroded_mask, QsmReference::Mean);
# let _ = chi; Ok(())
# }
```

### Low-level building blocks

Call the individual algorithm functions directly when you want to wire stages
together yourself. Each takes a `Grid`, a `*Params` struct (all implement
`Default`), and — for iterative methods — a progress callback.

```rust,no_run
use qsm_core::{Grid, bet, unwrap, bgremove, inversion};
use qsm_core::bet::BetParams;
use qsm_core::bgremove::VsharpParams;
use qsm_core::inversion::TvParams;

# fn run(phase: &[f64], magnitude: &[f64]) {
let grid = Grid::new(128, 128, 64, 1.0, 1.0, 1.0);
let bdir = (0.0, 0.0, 1.0); // B0 direction

let mask = bet::run_bet(magnitude, &grid, &BetParams::default(), |_, _| {});
let unwrapped = unwrap::laplacian_unwrap(phase, &mask, &grid, unwrap::LaplacianSolver::Dct);
let (local, eroded) = bgremove::vsharp(&unwrapped, &mask, &grid, &VsharpParams::default(), |_, _| {});
let chi = inversion::tv_admm(&local, &eroded, &grid, bdir, &TvParams::default(), |_, _| {});
# let _ = chi;
# }
```

Load and save NIfTI volumes with [`qsm_core::io`](src/io.rs).

## Algorithms

Methods marked † need the `onnx` feature and model weights. Parity: agreement with the original implementation, checked by [QSM-CI](https://qsmxt.github.io/QSM-CI/parity.html).

### Brain Extraction and Segmentation

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **BET** | Brain extraction by surface-mesh evolution (`run_bet`) | Smith, S.M. (2002). "Fast robust automated brain extraction." *Human Brain Mapping*, 17(3):143-155. [DOI](https://doi.org/10.1002/hbm.10062) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **HD-BET** † | Deep-learning brain extraction from a magnitude image (`hd_bet`) | Isensee, F., et al. (2019). "Automated brain extraction of multisequence MRI using artificial neural networks." *Human Brain Mapping*, 40(17):4952-4964. [DOI](https://doi.org/10.1002/hbm.24750) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fhd-bet.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-hd-bet) |
| **RS2-Net** † | Deep-learning rodent brain extraction (`rs2_net`) | Lin, Y., et al. (2024). "RS2-Net: An end-to-end deep learning framework for rodent skull stripping in multi-center brain MRI." *NeuroImage*, 298:120769. [DOI](https://doi.org/10.1016/j.neuroimage.2024.120769) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **MindGrab** † | Deep-learning brain extraction for any contrast (`mindgrab`) | Fani, A., et al. (2025). "MindGrab for BrainChop: Fast and Accurate Skull Stripping for Command Line and Browser." *arXiv*:2506.11860. [DOI](https://doi.org/10.48550/arXiv.2506.11860) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **SynthSeg** † | Contrast-agnostic whole-brain segmentation into FreeSurfer labels (`segment::synthseg`) | Billot, B., et al. (2023). "SynthSeg: Segmentation of brain MRI scans of any contrast and resolution without retraining." *Medical Image Analysis*, 86:102789. [DOI](https://doi.org/10.1016/j.media.2023.102789); SynthSeg 2.0: Billot, B., et al. (2023). "Robust machine learning segmentation for large-scale analysis of heterogeneous clinical brain MRI datasets." *PNAS*, 120(9):e2216399120. [DOI](https://doi.org/10.1073/pnas.2216399120) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Threshold masking** | Otsu, fixed or percentile threshold of the magnitude or of the ROMEO phase-quality map (`MaskOp::Threshold`, `otsu_threshold`) | Otsu, N. (1979). "A Threshold Selection Method from Gray-Level Histograms." *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1):62-66. [DOI](https://doi.org/10.1109/TSMC.1979.4310076) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Mask Operations

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **Erosion / dilation** | Iterated 6-connected erosion and dilation (`erode_mask`, `dilate_mask`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fmorphology.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-morphology) |
| **Closing** | Dilation then erosion with a spherical structuring element (`morphological_close`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fmorphology.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-morphology) |
| **Hole filling** | Fills enclosed background components up to a size limit (`fill_holes`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Gaussian smoothing** | Smooths the mask and re-thresholds it at 0.5 (`MaskOp::GaussianSmooth`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Signal-gated erosion** | Mask refinement that erodes only low-signal boundary voxels (`signal_gated_erosion`) | QSM-CI harmonization masking, [QSMxT/QSM-CI](https://github.com/QSMxT/QSM-CI) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Connected components** | 6-connected component labelling, as `scipy.ndimage.label` (internal: signal-gated erosion, PRELUDE, SynthSeg) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Coil Combination and Field Mapping

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **Real/imaginary input** | Converts real/imaginary echoes to magnitude/phase, detecting and undoing alternate-slice π chopping with one decision for all echoes, and optionally negating the phase for GE's opposite sign convention (`complex_to_mag_phase`, `ComplexToMagPhaseParams`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **MCPC-3D-S** | Coil combination and phase-offset removal (`mcpc3ds_combine`, `phase_offset_removal`) | Eckstein, K., et al. (2018). "Computationally Efficient Combination of Multi-channel Phase Data From Multi-echo Acquisitions (ASPIRE)." *Magnetic Resonance in Medicine*, 79:2996-3006. [DOI](https://doi.org/10.1002/mrm.26963) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **UK Biobank coil combination** | UK Biobank's own MCPC-3D-S: the channels' inner product unwrapped by PRELUDE in a supplied brain mask, the channel offsets smoothed over the whole volume (`ukb_coil_combine`, `ukb_mask`); fixed-range phase scaling as UK Biobank's 12-bit phase (`scale_phases_from_range`) | Wang, C., et al. (2022). "Phenotypic and genetic associations of quantitative magnetic susceptibility in UK Biobank brain imaging." *Nature Neuroscience*, 25:818-831. [DOI](https://doi.org/10.1038/s41593-022-01074-w) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **UK Biobank CSF value** | UK Biobank's CSF reference value: the Gaussian mean of a three-component mixture model of the susceptibility in the ventricles (`mixture_csf`) | Wang, C., et al. (2022). *Nature Neuroscience*, 25:818-831. [DOI](https://doi.org/10.1038/s41593-022-01074-w) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Bipolar correction** | Removes the linear phase artefact of bipolar readout gradients; needs three or more echoes (`bipolar_correction`). `bipolar_signature` measures the odd/even echo phase pattern of a bipolar readout, for data whose readout polarity is not known | Eckstein, K. (2021). PhD thesis, TU Wien, Section 3.1.3. [DOI](https://doi.org/10.34726/hss.2021.43447) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **B0 weighted average** | Weighted average of unwrapped phase / TE over echoes; weights by phase SNR, phase variance, magnitude, TE, uniform, or an assumed T2* decay (`calculate_b0_weighted`, `B0WeightType`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Linear fit** | Magnitude-weighted least-squares fit of phase against TE, with optional phase offset and reliability mask (`multi_echo_linear_fit`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **QSMART echo fit** | QSMART's magnitude-weighted fit of phase against TE through the origin, on echoes unwrapped over the whole volume, with its reliability map `R_0` from the box-filtered fit residual, thresholded at a percentile or a fixed value (`qsmart_echofit`, `QsmartFitThreshold`, `B0EstimationMethod::QsmartEchofit`) | Yaghmaie, N., Syeda, W., et al. (2021). *NeuroImage*, 231:117701. [DOI](https://doi.org/10.1016/j.neuroimage.2020.117701) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Robust echo combination** | Robust-loss multi-echo field fit with per-echo outlier scores; QSM.rs's own method (iteratively reweighted least squares with a Tukey or Huber loss and one noise scale) (`multi_echo_robust_fit`, `B0EstimationMethod::RobustFit`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Frobust-fit.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-robust-fit) |
| **Complex fit (MEDI)** | Magnitude-weighted Gauss-Newton fit of the complex echoes, giving the wrapped field per echo spacing and its noise map, then spatial unwrapping, MEDI's region growing for MEDI's own field map (`fit_ppm_complex`, `B0EstimationMethod::ComplexFit`); port of MEDI's `Fit_ppm_complex.m`, and for unevenly spaced echoes of `Fit_ppm_complex_TE.m` (`fit_ppm_complex_te`). With bipolar correction on, MEDI's bipolar fit, with a separate phase for the even echoes (`fit_ppm_complex_bipolar`; port of `Fit_ppm_complex_bipolar.m`) | Liu, T., et al. (2013). "Nonlinear formulation of the magnetic field to source relationship for robust quantitative susceptibility mapping." *Magnetic Resonance in Medicine*, 69(2):467-476. [DOI](https://doi.org/10.1002/mrm.24272) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ffit-ppm-complex.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-fit-ppm-complex) |

### Phase Unwrapping

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **ROMEO** | Quality-guided region growing (`unwrap_romeo`) | Dymerska, B., et al. (2021). "Phase unwrapping with a rapid opensource minimum spanning tree algorithm (ROMEO)." *Magnetic Resonance in Medicine*, 85(4):2294-2308. [DOI](https://doi.org/10.1002/mrm.28563) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fromeo.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-romeo) |
| **Laplacian** | Poisson-equation unwrapping of the total field, DCT, zero-padded FFT or mirrored FFT (`lapunwrap.m`, as in QSMART) solver (`laplacian_unwrap`) | Ghiglia, D.C., Romero, L.A. (1994). *JOSA A*, 11(1):107-117. [DOI](https://doi.org/10.1364/JOSAA.11.000107); Schofield, M.A., Zhu, Y. (2003). "Fast phase unwrapping algorithm for interferometric applications." *Optics Letters*, 28(14):1194-1196. [DOI](https://doi.org/10.1364/OL.28.001194) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Flaplacian.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-laplacian) |
| **Best path** | 3D-SRNCP reliability-ordered edge merging (`unwrap_bestpath`) | Abdul-Rahman, H., et al. (2007). "Fast and robust three-dimensional best path phase unwrapping algorithm." *Applied Optics*, 46(26):6623-6635. [DOI](https://doi.org/10.1364/AO.46.006623) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **PRELUDE** | Region merging over phase-range bins, with regions labelled slice by slice (FSL `prelude`'s default) or over the whole volume (`prelude -f`) (`unwrap_prelude`) | Jenkinson, M. (2003). "Fast, automated, N-dimensional phase-unwrapping algorithm." *Magnetic Resonance in Medicine*, 49(1):193-197. [DOI](https://doi.org/10.1002/mrm.10354) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **MEDI region growing** | MEDI's magnitude-ordered region growing from the middle of the field of view, no mask, in single precision; with the complex fit, MEDI's field map (`unwrap_medi_region_growing`; port of MEDI's `unwrapPhase` / `mexUnwrap.c`) | Liu, T., et al. (2013). "Nonlinear formulation of the magnetic field to source relationship for robust quantitative susceptibility mapping." *Magnetic Resonance in Medicine*, 69(2):467-476. [DOI](https://doi.org/10.1002/mrm.24272) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ffit-ppm-complex.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-fit-ppm-complex) |
| **Slice-wise (2D)** | Any of the above per slice, for 2D multi-slice or thick-slice data (`unwrap_slicewise`, `unwrap_slicewise_multi_echo`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fslicewise-unwrap.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-slicewise-unwrap) |

### Background Field Removal

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **V-SHARP** | Variable-radius SHARP | Wu, B., et al. (2012). "Whole brain susceptibility mapping using compressed sensing." *Magnetic Resonance in Medicine*, 67(1):137-147. [DOI](https://doi.org/10.1002/mrm.23000) | [![parity (STI Suite)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fvsharp.json&label=parity%20%28STI%20Suite%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-vsharp) [![parity (QSM.jl)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fvsharp-qsmjl.json&label=parity%20%28QSM.jl%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-vsharp-qsmjl) |
| **SHARP** | Spherical-mean-value deconvolution with TSVD | Schweser, F., et al. (2011). "Quantitative imaging of intrinsic magnetic tissue properties using MRI signal phase." *NeuroImage*, 54(4):2789-2807. [DOI](https://doi.org/10.1016/j.neuroimage.2010.10.070) | [![parity (SEPIA)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fsharp.json&label=parity%20%28SEPIA%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-sharp) [![parity (QSM.jl)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fsharp-qsmjl.json&label=parity%20%28QSM.jl%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-sharp-qsmjl) |
| **RESHARP** | SHARP with Tikhonov regularization | Sun, H., Wilman, A.H. (2014). "Background field removal using spherical mean value filtering and Tikhonov regularization." *Magnetic Resonance in Medicine*, 71(3):1151-1157. [DOI](https://doi.org/10.1002/mrm.24765) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fresharp.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-resharp) |
| **SMV** | Spherical mean value filtering | Schweser, F., et al. (2011). *NeuroImage*, 54(4):2789-2807. [DOI](https://doi.org/10.1016/j.neuroimage.2010.10.070) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **iSMV** | Iterative spherical mean value | Wen, Y., et al. (2014). "An iterative spherical mean value method for background field removal in MRI." *Magnetic Resonance in Medicine*, 72(4):1065-1071. [DOI](https://doi.org/10.1002/mrm.24998) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fismv.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-ismv) |
| **PDF** | Projection onto dipole fields | Liu, T., et al. (2011). "A novel background field removal method for MRI using projection onto dipole fields." *NMR in Biomedicine*, 24(9):1129-1136. [DOI](https://doi.org/10.1002/nbm.1670) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fpdf.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-pdf) |
| **LBV** | Laplacian boundary value | Zhou, D., et al. (2014). "Background field removal by solving the Laplacian boundary value problem." *NMR in Biomedicine*, 27(3):312-319. [DOI](https://doi.org/10.1002/nbm.3064) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Flbv.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-lbv) |
| **SDF** | Spatially dependent filtering (QSMART) | Yaghmaie, N., Syeda, W., et al. (2021). "QSMART: Quantitative Susceptibility Mapping Artifact Reduction Technique." *NeuroImage*, 231:117701. [DOI](https://doi.org/10.1016/j.neuroimage.2020.117701) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **BFRnet** † | Deep-learning background field prediction | Zhu, X., et al. (2023). "BFRnet: A deep learning-based MR background field removal method for QSM of the brain containing significant pathological susceptibility sources." *Zeitschrift für Medizinische Physik*. [DOI](https://doi.org/10.1016/j.zemedi.2022.08.001) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fbfrnet.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-bfrnet) |

### Combined Phase Unwrapping and Background Removal

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **HARPERELLA** | Integrated Laplacian unwrapping and background removal, wrapped phase or total field (ppm) → local field (`harperella`, `HarperellaInput`) | Li, W., et al. (2014). "Integrated Laplacian-based phase unwrapping and background phase removal for quantitative susceptibility mapping." *NMR in Biomedicine*, 27(2):219-227. [DOI](https://doi.org/10.1002/nbm.3056) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fharperella.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-harperella) |
| **iHARPERELLA** | Improved HARPERELLA (`iharperella`) | Li, W., Wu, B., Liu, C. (2015). "iHARPERELLA: an improved method for integrated 3D phase unwrapping and background phase removal." *Proc. ISMRM* 23, p.3313. | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fiharperella.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-iharperella) |
| **iQFM** † | Deep-learning wrapped phase → local field (`run_iqfm`) | Gao, Y., et al. (2022). "Instant tissue field and magnetic susceptibility mapping from MRI raw phase using Laplacian enhanced deep neural networks." *NeuroImage*, 259:119410. [DOI](https://doi.org/10.1016/j.neuroimage.2022.119410) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Dipole Inversion

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **TKD** | Truncated k-space division | Shmueli, K., et al. (2009). "Magnetic susceptibility mapping of brain tissue in vivo using MRI phase data." *Magnetic Resonance in Medicine*, 62(6):1510-1522. [DOI](https://doi.org/10.1002/mrm.22135) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ftkd.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-tkd) |
| **TSVD** | Truncated SVD of the dipole kernel | Shmueli, K., et al. (2009). *Magnetic Resonance in Medicine*, 62(6):1510-1522. [DOI](https://doi.org/10.1002/mrm.22135) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ftsvd.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-tsvd) |
| **Tikhonov** | Closed-form L2 regularization (identity, gradient or Laplacian) | Bilgic, B., et al. (2014). "Fast image reconstruction with L2-regularization." *Journal of Magnetic Resonance Imaging*, 40(1):181-191. [DOI](https://doi.org/10.1002/jmri.24365) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ftikhonov.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-tikhonov) |
| **TV** | Total variation via ADMM (`tv_admm`) | Bilgic, B., et al. (2014). "Fast quantitative susceptibility mapping with L1-regularization and automatic parameter selection." *Magnetic Resonance in Medicine*, 72(5):1444-1459. [DOI](https://doi.org/10.1002/mrm.25029) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ftv.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-tv) |
| **NLTV** | Nonlinear-data-term TV via ADMM (QSM.jl `nltv`) | Milovic, C., Bilgic, B., Zhao, B., Acosta-Cabronero, J., Tejos, C. (2018). "Fast nonlinear susceptibility inversion with variational regularization." *Magnetic Resonance in Medicine*, 80(2):814-821. [DOI](https://doi.org/10.1002/mrm.27073) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnltv.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-nltv) |
| **RTS** | Rapid two-step: LSMR solve then TV refinement | Kames, C., Wiggermann, V., Rauscher, A. (2018). *NeuroImage*, 167:276-283. [DOI](https://doi.org/10.1016/j.neuroimage.2017.11.018) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Frts.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-rts) |
| **MEDI** | Morphology-enabled dipole inversion | Liu, T., et al. (2011). "Morphology enabled dipole inversion (MEDI) from a single-angle acquisition." *Magnetic Resonance in Medicine*, 66(3):777-783. [DOI](https://doi.org/10.1002/mrm.22816) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fmedi.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-medi) |
| **MEDI+0** | MEDI with the ventricular CSF zero reference (`MediParams::csf`, on by default; CSF from `arlo` R2* by `extract_csf`; needs at least three echoes, MEDI runs without it otherwise) | Liu, Z., et al. (2018). "MEDI+0: Morphology enabled dipole inversion with automatic uniform cerebrospinal fluid zero reference for quantitative susceptibility mapping." *Magnetic Resonance in Medicine*, 79(5):2795-2803. [DOI](https://doi.org/10.1002/mrm.26946) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **MEDI-mSMV** | MEDI with maximum spherical mean value filtering of the local field on the uneroded mask (vessel mask from R2*) and the SMV-filtered dipole kernel (`MediParams::msmv`) | Roberts, A.G., et al. (2024). "Maximum spherical mean value filtering for whole-brain QSM." *Magnetic Resonance in Medicine*, 91(4):1586-1597. [DOI](https://doi.org/10.1002/mrm.29963) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **iLSQR** | LSQR with streaking-artifact estimation and removal | Li, W., et al. (2015). "A method for estimating and removing streaking artifacts in quantitative susceptibility mapping." *NeuroImage*, 108:111-122. [DOI](https://doi.org/10.1016/j.neuroimage.2014.12.043) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Filsqr.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-ilsqr) |
| **STAR-QSM** | Streaking artifact reduction: clamped k-space division refined by L1-regularised SpaRSA (STI Suite 3.0 `QSM_star`) | Wei, H., et al. (2015). "Streaking artifact reduction for quantitative susceptibility mapping of sources with large dynamic range." *NMR in Biomedicine*, 28(10):1294-1303. [DOI](https://doi.org/10.1002/nbm.3383) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fstar.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-star) |
| **NDI** | Nonlinear dipole inversion by gradient descent | Polak, D., et al. (2020). "Nonlinear dipole inversion (NDI) enables robust quantitative susceptibility mapping (QSM)." *NMR in Biomedicine*, 33(12):e4271. [DOI](https://doi.org/10.1002/nbm.4271) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fndi.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-ndi) |
| **FANSI (nlTV / nlTGV)** | Nonlinear TV or TGV via ADMM | Milovic, C., et al. (2018). "Fast nonlinear susceptibility inversion with variational regularization." *Magnetic Resonance in Medicine*, 80(2):814-821. [DOI](https://doi.org/10.1002/mrm.27073) | [![parity (nlTV)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ffansi-nltv.json&label=parity%20%28nlTV%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-fansi-nltv) [![parity (nlTGV)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ffansi-nltgv.json&label=parity%20%28nlTGV%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-fansi-nltgv) |
| **L1-QSM** | L1-norm nonlinear data fidelity with TV | Milovic, C., et al. (2022). "Streaking artifact suppression of quantitative susceptibility mapping reconstructions via L1-norm data fidelity optimization (L1-QSM)." *Magnetic Resonance in Medicine*, 87(1):457-473. [DOI](https://doi.org/10.1002/mrm.28957) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fl1qsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-l1qsm) |
| **WH-QSM** | Joint susceptibility and residual harmonic background | Milovic, C., et al. (2019). "Weak-harmonic regularization for quantitative susceptibility mapping." *Magnetic Resonance in Medicine*, 81(2):1399-1411. [DOI](https://doi.org/10.1002/mrm.27483) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fwhqsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-whqsm) |
| **HD-QSM** | Two-stage L1 then L2 hybrid data fidelity | Lambert, M., et al. (2022). "Hybrid data fidelity term approach for quantitative susceptibility mapping." *Magnetic Resonance in Medicine*, 88(4):1567-1583. [DOI](https://doi.org/10.1002/mrm.29218) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fhdqsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-hdqsm) |
| **AMP-PE** | Approximate message passing with automatic parameter estimation | Huang, S., et al. (2023). "Approximate Message Passing with Parameter Estimation: a probabilistic Bayesian dipole inversion." *Magnetic Resonance in Medicine*, 90(4):1414-1430. [DOI](https://doi.org/10.1002/mrm.29722) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Famp-pe.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-amp-pe) |
| **LSQR** | Minimally regularized LSQR with residual-field and offset unknowns | Schweser, F., et al. (2010). "Differentiation between diamagnetic and paramagnetic cerebral lesions based on magnetic susceptibility mapping." *Medical Physics*, 37(10):5165-5178. [DOI](https://doi.org/10.1118/1.3481505) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Flsqr.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-lsqr) |
| **HEIDI** | LSQR seed plus weighted-TV recovery of the dipole cone; the cone fill also runs after other inversions as streaking reduction (`heidi_cone_fill`) | Schweser, F., et al. (2012). "Quantitative susceptibility mapping for investigating subtle susceptibility variations in the human brain." *NeuroImage*, 62(3):2083-2100. [DOI](https://doi.org/10.1016/j.neuroimage.2012.05.067) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fheidi.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-heidi) |
| **xQSM** † | Octave-convolution U-Net | Gao, Y., et al. (2021). "xQSM: quantitative susceptibility mapping with octave convolutional and noise-regularized neural networks." *NMR in Biomedicine*, 34(3):e4461. [DOI](https://doi.org/10.1002/nbm.4461) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fxqsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-xqsm) |
| **QSMnet / QSMnet+** † | 3D U-Net | Yoon, J., et al. (2018). *NeuroImage*, 179:199-206. [DOI](https://doi.org/10.1016/j.neuroimage.2018.06.030); Jung, W., et al. (2020). *NeuroImage*, 211:116579. [DOI](https://doi.org/10.1016/j.neuroimage.2020.116579) | [![parity (QSMnet)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fqsmnet.json&label=parity%20%28QSMnet%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-qsmnet) [![parity (QSMnet+)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fqsmnet-plus.json&label=parity%20%28QSMnet%2B%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-qsmnet-plus) |
| **QSMnetME** † | 3D U-Net, the χ-separation toolbox's route (B0-aligned 1 mm frame) | Kim, M., et al. (2025). *Human Brain Mapping*, 46(4):e70136. [DOI](https://doi.org/10.1002/hbm.70136) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fqsmnetme.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-qsmnetme) |
| **QSMGAN** † | U-Net generator refined by a Wasserstein GAN | Chen, Y., et al. (2020). "QSMGAN: Improved quantitative susceptibility mapping using 3D generative adversarial networks with increased receptive field." *NeuroImage*, 207:116389. [DOI](https://doi.org/10.1016/j.neuroimage.2019.116389) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fqsmgan.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-qsmgan) |
| **LPCNN** † | Unrolled proximal gradient descent with a learned proximal operator | Lai, K.-W., Aggarwal, M., van Zijl, P., Li, X., Sulam, J. (2020). "Learned proximal networks for quantitative susceptibility mapping." *MICCAI 2020*, LNCS 12262. [DOI](https://doi.org/10.1007/978-3-030-59713-9_13) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Flpcnn.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-lpcnn) |
| **MoDL-QSM** † | Unrolled model-based gradient descent with a learned prior | Feng, R., et al. (2021). "MoDL-QSM: Model-based deep learning for quantitative susceptibility mapping." *NeuroImage*, 240:118376. [DOI](https://doi.org/10.1016/j.neuroimage.2021.118376) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fmodl-qsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-modl-qsm) |
| **IR2QSM** † | Iterative reverse-concatenation recurrent U-Net | Li, M., et al. (2025). *Medical Physics*. [DOI](https://doi.org/10.1002/mp.17747); [arXiv:2406.12300](https://arxiv.org/abs/2406.12300) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fir2qsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-ir2qsm) |

### Single-Step QSM

| Algorithm | Input | Description | Reference | Parity |
|-----------|-------|-------------|-----------|--------|
| **TGV** | Total field (ppm) or one wrapped echo, with TE and B0 | Single-step total generalized variation (`tgv_qsm`, `TgvInput`) | Langkammer, C., et al. (2015). "Fast quantitative susceptibility mapping using 3D EPI and total generalized variation." *NeuroImage*, 111:622-630. [DOI](https://doi.org/10.1016/j.neuroimage.2015.02.041) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ftgv.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-tgv) |
| **TFI** | Total field (ppm) | Preconditioned total field inversion | Liu, Z., et al. (2017). "Preconditioned total field inversion (TFI) method for quantitative susceptibility mapping." *Magnetic Resonance in Medicine*, 78(1):303-315. [DOI](https://doi.org/10.1002/mrm.26331) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Ftfi.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-tfi) |
| **QSMART** | Total field (ppm), optional reliability map `R_0` | SDF background removal, inversion, and vasculature separation | Yaghmaie, N., Syeda, W., et al. (2021). *NeuroImage*, 231:117701. [DOI](https://doi.org/10.1016/j.neuroimage.2020.117701) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fqsmart.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-qsmart) |
| **AutoQSM** † | Total field (ppm) | Patch V-Net from total field to χ | Wei, H., et al. (2019). "Learning-based single-step quantitative susceptibility mapping reconstruction without brain extraction." *NeuroImage*, 202:116064. [DOI](https://doi.org/10.1016/j.neuroimage.2019.116064) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fautoqsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-autoqsm) |
| **NeXtQSM** † | Total field (ppm) | Background-removal U-Net followed by a variational inversion network | Cognolato, F., et al. (2023). "NeXtQSM—A complete deep learning pipeline for data-consistent Quantitative Susceptibility Mapping trained with hybrid data." *Medical Image Analysis*, 84:102700. [DOI](https://doi.org/10.1016/j.media.2022.102700) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnextqsm.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-nextqsm) |
| **iQSM** † | Wrapped phase | Wrapped phase → χ (`run_iqsm`) | Gao, Y., et al. (2022). *NeuroImage*, 259:119410. [DOI](https://doi.org/10.1016/j.neuroimage.2022.119410) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **iQSM+** † | Wrapped phase | Orientation-adaptive iQSM (`run_iqsm_plus`) | Gao, Y., et al. (2024). *Medical Image Analysis*. [DOI](https://doi.org/10.1016/j.media.2024.103160) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Multi-Orientation

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **COSMOS** | Closed-form multi-orientation inversion (`cosmos`, `cosmos_weighted`) | Liu, T., et al. (2009). "Calculation of susceptibility through multiple orientation sampling (COSMOS)." *Magnetic Resonance in Medicine*, 61(1):196-204. [DOI](https://doi.org/10.1002/mrm.21828) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fcosmos.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-cosmos) |
| **STI** | Susceptibility tensor imaging from six or more orientations (`sti`) | Liu, C. (2010). "Susceptibility tensor imaging." *Magnetic Resonance in Medicine*, 63(6):1471-1477. [DOI](https://doi.org/10.1002/mrm.22482) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Relaxometry

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **R2\*/T2\* (ARLO)** | R2* mapping from multi-echo magnitude (`arlo`, a port of the MEDI toolbox's `arlo.m`) | Pei, M., et al. (2015). "Algorithm for fast monoexponential fitting based on Auto-Regression on Linear Operations (ARLO) of data." *Magnetic Resonance in Medicine*, 73(2):843-850. [DOI](https://doi.org/10.1002/mrm.25137) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **R2 (EPG)** | R2 mapping from multi-echo spin echo by extended-phase-graph matching (`r2_epg`) | Weigel, M. (2015). "Extended phase graphs: dephasing, RF pulses, and echoes — pure and simple." *Journal of Magnetic Resonance Imaging*, 41(2):266-295. [DOI](https://doi.org/10.1002/jmri.24619) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **R2′** | R2* − R2 from paired gradient- and spin-echo data (`r2prime`) | Yablonskiy, D.A., Haacke, E.M. (1994). "Theory of NMR signal behavior in magnetically inhomogeneous tissues: the static dephasing regime." *Magnetic Resonance in Medicine*, 32(6):749-763. [DOI](https://doi.org/10.1002/mrm.1910320610) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **R2PRIMEnet** † | Deep-learning R2* → R2′ for GRE-only data (3 T) | Kim, M., et al. (2025). "χ-sepnet: Deep neural network for magnetic susceptibility source separation." *Human Brain Mapping*, 46(4):e70136. [DOI](https://doi.org/10.1002/hbm.70136) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Susceptibility Source Separation

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **χ-separation** | Paramagnetic/diamagnetic separation from local field, R2′ and magnitude: the SNU χ-separation toolbox's MEDI variant (`chi_sep_medi`, which also takes N_std, a QSM and a CSF mask) and an iLSQR-style variant (`chi_sep_ilsqr`) | Shin, H., et al. (2021). "χ-separation: Magnetic susceptibility source separation toward iron and myelin mapping in the brain." *NeuroImage*, 240:118371. [DOI](https://doi.org/10.1016/j.neuroimage.2021.118371) | [![parity (iLSQR)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fchisep-ilsqr.json&label=parity%20%28iLSQR%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-chisep-ilsqr) [![parity (MEDI)](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fchisep-medi.json&label=parity%20%28MEDI%29)](https://qsmxt.github.io/QSM-CI/parity.html#pair-chisep-medi) |
| **HC-ChiSep** | Hollow-cylinder separation with fibre angle estimated from multi-echo magnitude | Wharton, S., Bowtell, R. (2012). "Fiber orientation-dependent white matter contrast in gradient echo MRI." *PNAS*, 109(45):18559-18564. [DOI](https://doi.org/10.1073/pnas.1211075109) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **R2\*-QSM** | Closed-form separation from QSM and R2* | Dimov, A.V., et al. (2022). "Magnetic susceptibility source separation solely from gradient echo data: histological validation." *Tomography*, 8(3):1544-1551. [DOI](https://doi.org/10.3390/tomography8030128) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **WaveSep** | Wavelet-domain L1 separation from QSM and R2′ | Fang, Z., et al. (2023). "Wavelet-based single-step susceptibility source separation." *Proc. ISMRM*. | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fwavesep.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-wavesep) |
| **DECOMPOSE** | Per-voxel three-compartment fit of the complex multi-echo signal | Chen, J., et al. (2021). "Decompose quantitative susceptibility mapping (QSM) to sub-voxel diamagnetic and paramagnetic components based on gradient-echo MRI data." *NeuroImage*, 242:118477. [DOI](https://doi.org/10.1016/j.neuroimage.2021.118477) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fdecompose.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-decompose) |
| **χ-sepnet** † | 3D U-Net separation | Kim, M., et al. (2025). *Human Brain Mapping*, 46(4):e70136. [DOI](https://doi.org/10.1002/hbm.70136) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fchisepnet.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-chisepnet) |
| **SUSEP-Net** † | 3D U-Net separation | Li, Z., Gao, Y., Sun, H., et al. (2025). [arXiv:2506.13293](https://arxiv.org/abs/2506.13293) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fsusep-net.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-susep-net) |

### SWI Processing

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **CLEAR-SWI** | Multi-echo SWI: combined, bias-corrected magnitude × phase mask from the echo-combined, high-pass filtered phase; minimum intensity projection | Eckstein, K., et al. (2021). "Improved susceptibility weighted imaging at ultra-high field using bipolar multi-echo acquisition and optimized image processing: CLEAR-SWI." *NeuroImage*, 237:118175. [doi:10.1016/j.neuroimage.2021.118175](https://doi.org/10.1016/j.neuroimage.2021.118175) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **SMWI** | Magnitude weighted by a susceptibility-map mask | Gho, S.-M., et al. (2014). "Susceptibility map-weighted imaging (SMWI) for neuroimaging." *Magnetic Resonance in Medicine*, 72:337-346. [DOI](https://doi.org/10.1002/mrm.24920) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Preprocessing and Artefact Reduction

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **Bias correction** | Receive-field homogeneity correction (`makehomogeneous`) | Eckstein, K., Trattnig, S., Robinson, S.D. (2019). "A Simple Homogeneity Correction for Neuroimaging at 7T." *Proc. ISMRM 27th Annual Meeting*. | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **N4 bias correction** | N4ITK bias field correction as ANTs' `N4BiasFieldCorrection` (`n4_bias_correction`) | Tustison, N.J., et al. (2010). "N4ITK: Improved N3 Bias Correction." *IEEE Transactions on Medical Imaging*, 29(6):1310-1320. [DOI](https://doi.org/10.1109/TMI.2010.2046908) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **MP-PCA denoising** | Marchenko–Pastur PCA denoising across echoes or volumes (`mppca_denoise`) | Veraart, J., et al. (2016). "Denoising of diffusion MRI using random matrix theory." *NeuroImage*, 142:394-406. [DOI](https://doi.org/10.1016/j.neuroimage.2016.08.016) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Gibbs unringing** | Local subvoxel-shift Gibbs-ringing removal (`gibbs_unring`): 3-D for 3-D acquisitions (default), 2-D slice-wise for 2-D multi-slice acquisitions (MRtrix3 `mrdegibbs`; DIPY as an option) | Kellner, E., et al. (2016). "Gibbs-ringing artifact removal based on local subvoxel-shifts." *Magnetic Resonance in Medicine*, 76(5):1574-1581. [DOI](https://doi.org/10.1002/mrm.26054); Bautista, T., et al. (2021). "Removal of Gibbs ringing artefacts for 3D acquisitions using subvoxel shifts." *Proc. ISMRM* 29:3535. | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Tukey windowing** | The SNU χ-separation toolbox's k-space Tukey window on each echo's complex image before processing (`tukey_window_mag_phase`); taper ratio 0.4 for Siemens and GE, 0 for Philips | Shin, H.-G., et al. (2021). "χ-separation: Magnetic susceptibility source separation toward iron and myelin mapping in the brain." *NeuroImage*, 240:118371. [DOI](https://doi.org/10.1016/j.neuroimage.2021.118371) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Anisotropic diffusion** | Edge-preserving gradient anisotropic diffusion smoothing (`gradient_anisotropic_diffusion`) | Perona, P., Malik, J. (1990). "Scale-space and edge detection using anisotropic diffusion." *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 12(7):629-639. [DOI](https://doi.org/10.1109/34.56205) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Motion correction** | Rigid co-registration of a series in the complex domain, with a B0 direction per volume (`motion`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fmotion-correction.json)](https://qsmxt.github.io/QSM-CI/parity.html#pair-motion-correction) |
| **Two-pass** | Reconstructs on a hole-preserving and a filled mask and combines them, keeping streaking from strong sources out of the brain. Default `local` mode: holes only at strong sources, second pass used within 6-12 mm of them; `original` is the published algorithm | Stewart, A.W., et al. (2022). "QSMxT: Robust masking and artifact reduction for quantitative susceptibility mapping." *Magnetic Resonance in Medicine*, 87(3):1289-1300. [DOI](https://doi.org/10.1002/mrm.29048) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

### Utilities

| Algorithm | Description | Reference | Parity |
|-----------|-------------|-----------|--------|
| **Frangi filter** | Multi-scale 3D vesselness (`frangi_filter_3d`): Kroon's `FrangiFilter3D` in single precision, as QSMART runs it | Frangi, A.F., et al. (1998). "Multiscale vessel enhancement filtering." *MICCAI'98*, LNCS vol 1496, 130-137. [DOI](https://doi.org/10.1007/BFb0056195) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Vasculature mask** | Bottom-hat filtering then Frangi vesselness, for QSMART (`generate_vasculature_mask`), on QSMART's mean-echo, N4-corrected magnitude (`qsmart_vessel_magnitude`) | Yaghmaie, N., Syeda, W., et al. (2021). *NeuroImage*, 231:117701. [DOI](https://doi.org/10.1016/j.neuroimage.2020.117701) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Surface curvature** | Discrete differential-geometry operators on triangle meshes (`calculate_gaussian_curvature`) | Meyer, M., et al. (2003). "Discrete Differential-Geometry Operators for Triangulated 2-Manifolds." *Visualization and Mathematics III*, 35-57. [DOI](https://doi.org/10.1007/978-3-662-05105-4_2) | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Rigid registration** | 6-DOF registration by normalised cross-correlation, with the B0 direction of each orientation (`register_rigid`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |
| **Resampling / reorientation** | Affine-derived B0 direction and obliquity, reorientation, and resampling (complex-domain for phase) to an axial or another grid (`geometry`) | — | [![parity](https://img.shields.io/endpoint?url=https%3A%2F%2Fqsmxt.github.io%2FQSM-CI%2Fparity%2Fbadges%2Fnot-checked.json)](https://qsmxt.github.io/QSM-CI/parity.html) |

## Reference Implementations

This library was developed with reference to the following open-source implementations:

| Repository | Algorithms | Language |
|------------|------------|----------|
| [mSMV](https://github.com/agr78/mSMV) | iSMV (`iSMV.m`, `tdcsmv.m`) | MATLAB |
| [QSM.jl](https://github.com/kamesy/QSM.jl) | SHARP, V-SHARP, SMV, iSMV, Laplacian unwrap, TKD, TSVD, Tikhonov, TV, RTS, NLTV, multi-echo linear fit | Julia |
| [FANSI-toolbox](https://gitlab.com/cmilovic/FANSI-toolbox) | NDI, FANSI (nlTV/nlTGV), L1-QSM, WH-QSM | MATLAB |
| [HD-QSM](https://github.com/mglambert/HD-QSM) | HD-QSM | MATLAB |
| [QSM_AMP_PE](https://github.com/EmoryCN2L/QSM_AMP_PE) | AMP-PE | MATLAB |
| [qsm_heidi](https://gitlab.com/R01NS114227/qsm_heidi) | LSQR, HEIDI | MATLAB |
| [QuantitativeSusceptibilityMappingTGV.jl](https://github.com/korbinian90/QuantitativeSusceptibilityMappingTGV.jl) | TGV | Julia |
| [MriResearchTools.jl](https://github.com/korbinian90/MriResearchTools.jl) | ROMEO, MCPC-3D-S, B0 weighted average, R2*/T2*, bias correction, hole filling | Julia |
| [MEDI toolbox](http://pre.weill.cornell.edu/mri/pages/qsm.html) (release 2024.11.26) | MEDI, MEDI+0, PDF, LBV, TFI, R2*/T2* (ARLO), complex fit | MATLAB |
| [FSL-BET2](https://github.com/Bostrix/FSL-BET2) | BET | C++ |
| [Rodent-Skull-Stripping](https://github.com/VitoLin21/Rodent-Skull-Stripping) | RS2-Net | Python |
| [brainchop-cli](https://github.com/neuroneural/brainchop-cli) | MindGrab | Python |
| [niimath](https://github.com/rordenlab/niimath) | MindGrab conform and reslice | C |
| [QSMART](https://github.com/wtsyeda/QSMART) | SDF, QSMART pipeline, Frangi filter, vasculature mask, curvature | MATLAB |
| [CLEARSWI.jl](https://github.com/korbinian90/CLEARSWI.jl) | CLEAR-SWI | Julia |
| [SEPIA](https://github.com/kschan0214/sepia) | SMWI | MATLAB |
| [QSM-CI](https://github.com/QSMxT/QSM-CI) | Signal-gated mask erosion | Python |
| [ITK](https://github.com/InsightSoftwareConsortium/ITK) | Gradient anisotropic diffusion, N4 bias correction | C++ |
| [ANTs](https://github.com/ANTsX/ANTs) | N4 bias correction (command-line defaults) | C++ |
| [chi-separation](https://github.com/SNU-LIST/chi-separation) | Chi-separation | MATLAB |

## License

This project is licensed under the [MIT License](LICENSE).
