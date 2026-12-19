//! Utility functions for QSM processing
//!
//! This module provides common utility functions:
//! - Gradient operators (forward/backward differences)
//! - Padding utilities
//! - Mask creation and morphology (erosion, dilation, closing, hole filling, signal-gated erosion)
//! - R2*/R2 relaxometry and learned R2* -> R2' conversion (`onnx`)
//! - Real/imaginary to magnitude/phase conversion with slice-chopping correction
//! - Multi-echo field mapping (phase offset removal, B0 estimation)
//! - Bias field correction (makehomogeneous; N4 as in ANTs)
//! - The SNU χ-separation toolbox's k-space Tukey windowing of the complex echoes
//! - Frangi vesselness filter for vessel detection, and MATLAB's `fibermetric`
//! - Surface curvature calculation
//! - Vasculature mask generation
//! - QSMART offset adjustment and utilities
//! - SIMD-accelerated operations (optional, with `simd` feature)

pub mod gradient;
pub mod echo_time;
pub mod padding;
pub mod complex;
pub mod mixture_csf;
pub mod multi_echo;
pub mod fit_ppm_complex_te;
pub mod bias_correction;
pub mod n4;
pub mod frangi;
pub mod fibermetric;
pub mod curvature;
pub mod vasculature;
pub mod itk_geometry;
pub mod qsmart;
pub mod threshold;
pub mod mask;
pub mod phase_reliability;
pub mod ukb_coil_combination;
pub mod connected;
pub mod distance;
pub mod union_find;
pub mod morphology;
pub mod resample;
pub mod isotropic;
pub mod b0_aligned;
pub mod interp3;
pub mod chisep_frame;
pub mod simd_ops;
pub mod r2star;
pub mod epg;
pub mod tukey_window;
pub mod r2primenet;
#[cfg(feature = "onnx")]
pub(crate) mod sliding;
pub mod denoise;
pub mod anisotropic_diffusion;
pub mod gibbs;
pub mod gibbs_mrtrix;
pub mod ops;
pub mod special;
pub mod wavelet;
pub mod fdlibm;
pub mod portable_math;
pub mod polynomial;

pub use gradient::*;
pub use padding::*;
pub use polynomial::{fit_polynomial, remove_polynomial};
pub use isotropic::{IsotropicPlan, IsotropicResampling};
pub use b0_aligned::{run_on_network_grid, B0AlignedPlan, B0AlignedResampling, NetworkGrid, B0_ALIGNED_MIN_TILT_DEG};
pub use mixture_csf::{mixture_csf, MixtureCsf};
pub use multi_echo::*;
pub use ukb_coil_combination::{ukb_coil_combine, ukb_mask, UKB_MASK_THRESHOLD};
pub use fit_ppm_complex_te::*;
pub use bias_correction::*;
pub use n4::{n4_bias_correction, N4Output, N4Params};
pub use itk_geometry::ItkGeometry;
pub use frangi::*;
pub use fibermetric::{fibermetric, FiberPolarity, FIBERMETRIC_DEFAULT_C};
pub use curvature::*;
pub use vasculature::*;
pub use qsmart::*;
pub use threshold::*;
pub use mask::*;
pub use phase_reliability::{ukb_phase_reliability, ukb_trim_mask, UkbPhaseReliability, UkbTrim, UKB_RELIABILITY_RADIUS_MM, UKB_TRIM_FIELD, UKB_TRIM_LOCAL};
pub use morphology::*;
pub use simd_ops::*;
pub use r2star::*;
pub use epg::*;
pub use r2primenet::{
    R2PrimeNetNorm, R2PrimeNetParams, AUTHORS_PATCH, WASM_PATCH, B0_TOLERANCE_T, TRAINED_B0_T,
};
#[cfg(feature = "onnx")]
pub use r2primenet::{r2primenet, r2primenet_from_magnitude};
pub use denoise::*;
pub use anisotropic_diffusion::{gradient_anisotropic_diffusion, AnisotropicDiffusionParams};
pub use gibbs::*;
pub use ops::*;
