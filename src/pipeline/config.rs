//! Pipeline configuration types
//!
//! Defines the configuration structs and enums for the QSM pipeline runner.
//! These are pure algorithm config types (no serde). Consumers that need
//! serialization (e.g. qsmxt-config) provide their own serde wrappers
//! and convert to these types.

use crate::bgremove::{
    IsmvParams, LbvParams, PdfParams, ResharpParams, SharpParams, SdfParams, VsharpParams,
    HarperellaParams, IharperellaParams,
};
use crate::inversion::{
    IlsqrParams, MediParams, NltvParams, RtsParams, TgvParams, TikhonovParams, TkdParams, TsvdParams, TvParams,
    NdiParams, FansiParams, L1QsmParams, WhQsmParams, HdQsmParams, TfiParams, AmpPeParams,
    LsqrQsmParams, HeidiParams, StarParams,
};
use crate::separation::{
    ChiSepIlsqrParams, ChiSepMediParams, ChiSepNetParams, DecomposeParams, HcChisepParams,
    R2starQsmParams, SusepNetParams, WaveSepParams,
};
use crate::unwrap::romeo::RomeoParams;
use crate::unwrap::PreludeParams;
use crate::unwrap::LaplacianSolver;
use crate::utils::multi_echo::{B0WeightType, EchoQuality, FitPpmComplexParams, LinearFitParams, RobustFitParams};
use crate::utils::QsmartParams;


// =========================================================================
// Selection enums
// =========================================================================

/// How uncombined receive channels are combined into one phase and magnitude per echo, before
/// anything else runs ([`FieldMappingConfig::coil_combination`]). QSM.rs's stages take combined
/// echoes, so the host calls the chosen function on its per-channel data; this choice is in the
/// config so that rules and toolbox pipelines can name it. Data the scanner has already combined
/// is not combined again, whichever is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CoilCombination {
    /// MCPC-3D-S as MriResearchTools' `mcpc3ds` ([`crate::fieldmap::mcpc3ds_combine`]): the HIP
    /// unwrapped in its own robust mask, the channel offsets smoothed inside it. The host chooses
    /// its unwrapper and smoothing.
    #[default]
    Mcpc3ds,
    /// UK Biobank's own MCPC-3D-S ([`crate::fieldmap::ukb_coil_combine`], `UKBiobank_QSM.m`
    /// l. 44-131): the HIP unwrapped by PRELUDE in a brain mask the host supplies (UK Biobank's
    /// T1 brain mask on the SWI grid, [`crate::fieldmap::ukb_mask`]), the channel offsets
    /// smoothed over the whole volume with σ = 4 voxels. It needs that mask; there is no
    /// fallback (rules `ukb.coil-combination`, and `ukb-coil.mask-supplied`, required).
    Ukb,
}

impl CoilCombination {
    /// Every variant.
    pub const VARIANTS: [Self; 2] = [Self::Mcpc3ds, Self::Ukb];

    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Mcpc3ds => "mcpc3ds",
            Self::Ukb => "ukb",
        }
    }
}

/// How the host brings stored phase into radians before anything else reads it
/// ([`FieldMappingConfig::phase_scaling`]). QSM.rs's stages take phase in radians, so the host
/// applies the choice ([`PhaseScaling::apply`]) when it reads the phase; it is in the config so
/// that rules and toolbox pipelines can name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PhaseScaling {
    /// From the phase itself ([`scale_phases_to_pi`](super::scale_phases_to_pi)): radians are
    /// kept, anything else maps its observed range over every echo to [−π, π].
    #[default]
    Observed,
    /// The scanner's 12-bit range, `[−4096, 4096]` in the rescaled units Siemens phase is stored
    /// in (`RescaleSlope` 2, `RescaleIntercept` −4096, as dcm2niix and QSMxT's `dicom-convert`
    /// write it), mapped to [−π, π] ([`scale_phases_from_range`](super::scale_phases_from_range)):
    /// UK Biobank's `((raw − 2048)/2048)·π` on the raw integers (`UKBiobank_QSM.m` l. 20, 39, UK
    /// Biobank pipeline v1.5; rule `ukb.phase-scaling`). The observed range of such phase is at most
    /// [0, 4095] raw, so [`Self::Observed`] gives a slope 4096/4095 (0.024 %) steeper.
    Fixed12Bit,
}

impl PhaseScaling {
    /// Every variant.
    pub const VARIANTS: [Self; 2] = [Self::Observed, Self::Fixed12Bit];

    /// The stored range of [`Self::Fixed12Bit`] phase, in rescaled units.
    pub const RANGE_12_BIT: (f64, f64) = (-4096.0, 4096.0);

    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::Fixed12Bit => "fixed-12-bit",
        }
    }

    /// Bring every echo's phase (and every coil's, for uncombined channels) into radians, in place,
    /// with one conversion for all of them.
    pub fn apply<T: AsMut<[f64]>>(self, echoes: &mut [T]) {
        match self {
            Self::Observed => super::scale_phases_to_pi(echoes),
            Self::Fixed12Bit => {
                let (lo, hi) = Self::RANGE_12_BIT;
                super::scale_phases_from_range(echoes, lo, hi).expect("a valid fixed range");
            }
        }
    }
}

/// Where the host takes [`ScanMetadata::field_strength`] from, which every conversion to ppm
/// scales with ([`FieldMappingConfig::field_strength_source`]). In the config so that rules and
/// toolbox pipelines can name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FieldStrengthSource {
    /// The scanner's centre frequency over γ̄ (DICOM `ImagingFrequency`), when the scan gives it;
    /// otherwise the nominal field. The field the scanner actually ran at: Siemens' 3 T systems run
    /// at about 2.89 T (the shared difference in
    /// [`DIFFERENCES`](super::reference_pipelines::DIFFERENCES)).
    #[default]
    CentreFrequency,
    /// The nominal field strength (DICOM `MagneticFieldStrength`), as UK Biobank converts
    /// (`UKBiobank_QSM.m` l. 151, pipeline v1.5; rule `ukb.field-strength-nominal`). On UK Biobank
    /// data the centre frequency gives χ 3.5-3.6 % larger.
    Nominal,
}

impl FieldStrengthSource {
    /// Every variant.
    pub const VARIANTS: [Self; 2] = [Self::CentreFrequency, Self::Nominal];

    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::CentreFrequency => "centre-frequency",
            Self::Nominal => "nominal",
        }
    }
}

/// Phase unwrapping algorithm
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnwrappingAlgorithm {
    Romeo,
    Laplacian,
    /// PRELUDE ([`crate::unwrap::unwrap_prelude`], with
    /// [`FieldMappingConfig::prelude_params`]): each echo unwrapped spatially on its own, as
    /// FSL's `prelude` unwraps one volume, then whole turns aligned between echoes
    /// ([`crate::unwrap::correct_multi_echo_wraps`]). The magnitude is not used: FSL's `prelude`
    /// uses it only to make a mask when none is given, and here the mask is always given.
    Prelude,
    /// MEDI's region growing ([`crate::unwrap::unwrap_medi_region_growing`], MEDI toolbox
    /// `unwrapPhase` / `mexUnwrap.c`), bit-identical to the original. As in MEDI it takes no
    /// mask: it grows over the whole array from the middle of the field of view, through voxels
    /// above 0.5 % of the largest magnitude, and the brain mask is applied only after. It needs
    /// the magnitude (a run without one is [`PipelineError::InvalidInput`]),
    /// as its quality map:
    /// - with [`B0EstimationMethod::ComplexFit`], MEDI's `iMag`, the root-sum-of-squares of the
    ///   echo magnitudes, unwrapping the fit per echo spacing: MEDI's field map
    ///   (`README.m:80-95`);
    /// - on the multi-echo paths, each echo is unwrapped on its own with that same `iMag`, then
    ///   whole turns are aligned between echoes
    ///   ([`crate::unwrap::correct_multi_echo_wraps`]), as for PRELUDE. MEDI never unwraps
    ///   echoes one by one, so this use is QSM.rs's own; `iMag` is used because it is what MEDI
    ///   orders its growth by;
    /// - for a single echo, and per echo
    ///   ([`super::per_echo::run_field_mapping_per_echo`]), that
    ///   echo's magnitude (its `iMag`).
    MediRegionGrowing,
}

/// Whether an algorithm is valid when B0 does not lie along the voxel `+z` axis.
///
/// The dipole relationship is direction-dependent, and the FFT that implements it lives in the
/// voxel grid, so an oblique acquisition has to be handled deliberately. There are three cases,
/// and the difference matters because getting it wrong is silent — the reconstruction completes
/// and the numbers are simply wrong.
///
/// Every algorithm enum reports its case through `orientation_support()`; for a dipole
/// inversion the case depends on its configuration, so hosts ask
/// [`InversionConfig::orientation_support`] (and [`iqfm_orientation_support`]
/// for iQFM). Hosts should check [`OrientationSupport::requires_axial`] with the scan's B0
/// direction before running an oblique dataset, and hand every method that does not require it
/// the scan's own grid. See
/// [`crate::geometry`] for the B0 direction and for resampling to a cardinal grid,
/// [`crate::registration`] for recovering the rigid transform between volumes (which is how a
/// multi-orientation set gets onto one grid, and where its per-orientation B0 directions come
/// from, since the object rotates and B0 does not), and [`crate::motion`] for the same within
/// one acquisition, which reports one B0 direction per volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrientationSupport {
    /// The B0 direction is an explicit parameter — the dipole kernel is built from it — so the
    /// method reconstructs correctly on the grid the data was acquired on, whatever its
    /// orientation. See [`crate::geometry::b0_direction_from_affine`].
    Arbitrary,
    /// The method never uses B0. The SMV-family background removals rest on the spherical mean
    /// value property of harmonic fields, which is rotation-invariant.
    NotApplicable,
    /// Assumes B0 along `+z` and offers no way to say otherwise. Deep-learning methods learned
    /// the dipole relationship from axially-acquired training data, so there is no direction to
    /// rotate; oblique data must be resampled to a cardinal grid first
    /// ([`crate::geometry::resample_complex_to_axial`]).
    ///
    /// Unrolled networks with a physics data-consistency term (MoDL-QSM, NeXtQSM) build that
    /// term from the true direction, so they are partly corrected — but their learned prior is
    /// still axial, so they belong here unless their runner aligns the grid itself
    /// ([`OrientationSupport::B0Aligned`]).
    AxialOnly,
    /// [`Arbitrary`](Self::Arbitrary) while B0 is closest to the grid's third axis
    /// (`|b0_dir.z| >= |b0_dir.x|` and `|b0_dir.z| >= |b0_dir.y|`, voxel axes),
    /// [`AxialOnly`](Self::AxialOnly) otherwise ([`requires_axial`](Self::requires_axial)).
    ///
    /// LPCNN and iQSM+ take the B0 direction (LPCNN in its data-consistency kernel, iQSM+ as a
    /// network input) and run on the scan's grid with it, which measured better than a B0-aligned
    /// grid on the QSM-CI phantom tilted by up to 30° about the first axis
    /// ([`lpcnn`](mod@crate::inversion::lpcnn) and [`iqsm_plus`](mod@crate::inversion::iqsm_plus),
    /// *On a tilted scan*). A scan with B0 closest to the first or second axis (sagittal or coronal
    /// slices) is resampled to axial, because there the learned part would see the anatomy turned
    /// by about 90°, and that is not measured. For iQSM+ with B0 closest to the second axis the
    /// authors swap the second and third axes (`sunhongfu/iQSM_Plus` 3ba25f5,
    /// `inference.py:537-544`), a step QSM.rs does not port; they do nothing for B0 closest to the
    /// first axis.
    ArbitraryWhileClosestToZ,
    /// A network that assumes B0 along `+z`, whose pipeline runner resamples a tilted scan onto a
    /// B0-aligned grid itself and returns its output on the scan's grid
    /// ([`crate::utils::run_on_network_grid`], with
    /// [`B0AlignedResampling::Rotate`](crate::utils::B0AlignedResampling::Rotate)). The host hands
    /// it the scan's own grid: resampling the whole scan to axial first would only add
    /// interpolation, and the scan's other outputs would then be on another grid.
    ///
    /// The runner resamples only when B0 is at least
    /// [`B0_ALIGNED_MIN_TILT_DEG`](crate::utils::B0_ALIGNED_MIN_TILT_DEG) (7.5°) from the grid's
    /// third axis. Below that the network runs on the scan's grid, which measured better on the
    /// QSM-CI phantom at 5° than resampling (the interpolation costs more than the tilt; the
    /// measurements are in [`B0AlignedResampling`](crate::utils::B0AlignedResampling)).
    ///
    /// The networks this covers (iQSM, iQFM, QSMnet, QSMnet+, xQSM, QSMGAN, IR2QSM, MoDL-QSM,
    /// NeXtQSM) report it with `Rotate` and [`OrientationSupport::AxialOnly`] with `Off`.
    B0Aligned,
}

impl OrientationSupport {
    /// Whether a scan with B0 along `b0_dir` (voxel axes, as
    /// [`crate::geometry::b0_direction_from_affine`] gives it; any length or sign) must be
    /// resampled to axial before this method can be trusted. Always for
    /// [`AxialOnly`](Self::AxialOnly), whatever `b0_dir` (a host may leave a scan whose tilt is
    /// only rounding in the affine as it is); for
    /// [`ArbitraryWhileClosestToZ`](Self::ArbitraryWhileClosestToZ), when `|b0_dir.x|` or
    /// `|b0_dir.y|` is greater than `|b0_dir.z|`; never for the others.
    pub fn requires_axial(&self, b0_dir: (f64, f64, f64)) -> bool {
        match self {
            OrientationSupport::AxialOnly => true,
            // For y this is the iQSM+ authors' condition for swapping the axes
            // (`inference.py:537`: `abs(b0_dir[1]) > abs(b0_dir[2])`).
            OrientationSupport::ArbitraryWhileClosestToZ => {
                b0_dir.0.abs() > b0_dir.2.abs() || b0_dir.1.abs() > b0_dir.2.abs()
            }
            OrientationSupport::Arbitrary | OrientationSupport::NotApplicable | OrientationSupport::B0Aligned => false,
        }
    }

    /// A network that assumes B0 along `+z` and is covered by the B0-aligned resampling:
    /// [`B0Aligned`](Self::B0Aligned) with `Rotate`, [`AxialOnly`](Self::AxialOnly) with `Off`.
    fn b0_blind_network(b0_aligned: crate::utils::B0AlignedResampling) -> Self {
        match b0_aligned {
            crate::utils::B0AlignedResampling::Rotate => Self::B0Aligned,
            crate::utils::B0AlignedResampling::Off => Self::AxialOnly,
        }
    }
}

/// How iQFM ([`run_iqfm`](super::run_iqfm)) behaves when B0 is not along voxel `+z`, with the
/// `b0_aligned` its runner is given: it takes no B0 direction, and its runner aligns the grid with
/// `Rotate` ([`OrientationSupport::B0Aligned`]).
pub fn iqfm_orientation_support(b0_aligned: crate::utils::B0AlignedResampling) -> OrientationSupport {
    OrientationSupport::b0_blind_network(b0_aligned)
}

/// What a dipole inversion reconstructs from, and so which earlier stages a host has to run.
///
/// Reported by [`InversionConfig::input`], the one place this is decided. A host should route
/// from it rather than keep its own lists of methods that skip background removal.
///
/// The pipeline's own background-removal methods ([`BgRemovalAlgorithm`]) all take the total
/// field in ppm and produce a local field, and so does iQFM ([`run_iqfm`](super::run_iqfm)) from
/// wrapped phase. Each of them is therefore only useful in front of a
/// [`InversionInput::LocalField`] inversion: with the others it would have no effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InversionInput {
    /// The background-removed local field in ppm: field mapping, then background removal,
    /// then [`run_dipole_inversion`](super::run_dipole_inversion) with the eroded mask the
    /// background removal returned.
    LocalField,
    /// The total field in ppm, straight from field mapping with **no** background removal,
    /// and the brain mask. The method removes or models the background itself.
    TotalField,
    /// The per-echo wrapped phase (and magnitude): no field mapping and no background removal.
    WrappedPhase,
}

impl InversionInput {
    /// Whether a background-removal stage (or iQFM) belongs in front of the inversion.
    pub fn needs_bg_removal(&self) -> bool {
        matches!(self, InversionInput::LocalField)
    }

    /// Whether the echoes have to be field-mapped (unwrapped and combined) first.
    pub fn needs_field_mapping(&self) -> bool {
        !matches!(self, InversionInput::WrappedPhase)
    }
}

/// Background field removal algorithm
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BgRemovalAlgorithm {
    Vsharp,
    Pdf,
    Lbv,
    Ismv,
    Sharp,
    Resharp,
    Harperella,
    Iharperella,
    /// BFRnet deep-learning background removal (requires the `onnx` feature and
    /// the `bfrnet` model weights; see [`crate::models`]).
    Bfrnet,
}

/// Dipole inversion algorithm
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InversionAlgorithm {
    Tkd,
    Tsvd,
    Tikhonov,
    Tv,
    Rts,
    Nltv,
    Medi,
    /// Preconditioned Total Field Inversion (single-step, total field).
    Tfi,
    Ilsqr,
    /// STAR-QSM (STI Suite 3.0's `QSM_star`): k-space initial guess refined by SpaRSA.
    Star,
    Tgv,
    Qsmart,
    /// Nonlinear Dipole Inversion (FANSI ndi.m).
    Ndi,
    /// FANSI nonlinear Total Variation (nlTV).
    Fansi,
    /// FANSI nonlinear Total Generalized Variation (nlTGV).
    FansiTgv,
    /// L1 data-fidelity QSM (FANSI nlL1TV / PI-QSM).
    L1qsm,
    /// Weak-Harmonic QSM (FANSI WH_nlTV).
    Whqsm,
    /// Hybrid two-stage L1→L2 QSM (HD-QSM).
    Hdqsm,
    /// Approximate Message Passing with built-in Parameter Estimation (AMP-PE).
    AmpPe,
    /// Minimally regularised LSQR with residual-field and global-offset unknowns
    /// (Schweser 2010).
    Lsqr,
    /// xQSM deep-learning dipole inversion (requires the `onnx` feature and the
    /// `xqsm` model weights; see [`crate::models`]).
    Xqsm,
    /// QSMnet deep-learning dipole inversion (requires the `onnx` feature and the
    /// `qsmnet` model weights; see [`crate::models`]).
    Qsmnet,
    /// QSMnet+ deep-learning dipole inversion (susceptibility-scaling augmented;
    /// requires the `onnx` feature and the `qsmnet-plus` weights).
    QsmnetPlus,
    /// QSMnetME deep-learning dipole inversion, the χ-separation toolbox's QSM network, by the
    /// toolbox's route (rotation to B0 along z and 1 mm resampling inside; requires the `onnx`
    /// feature and the `qsmnetme` weights; see [`crate::inversion::qsmnetme`]).
    Qsmnetme,
    /// AutoQSM single-step reconstruction (requires the `onnx` feature and the
    /// `autoqsm` weights). NOTE: takes the **total** field — it does its own
    /// background removal, so the `local_field_ppm` argument should be the total field.
    Autoqsm,
    /// QSMGAN deep-learning dipole inversion (local field → χ; `onnx` + `qsmgan` weights).
    Qsmgan,
    /// IR2QSM unrolled deep-learning dipole inversion (local field → χ; `onnx` + `ir2qsm` weights).
    Ir2qsm,
    /// LPCNN learned-proximal deep-learning dipole inversion (local field → χ; `onnx` + `lpcnn` weights).
    Lpcnn,
    /// MoDL-QSM model-based deep-learning dipole inversion (local field → χ33/STI component;
    /// `onnx` + `modl-qsm` weights).
    ModlQsm,
    /// NeXtQSM single-step reconstruction (requires `onnx` + the two `nextqsm` weight files).
    /// NOTE: takes the **total** field — it does its own background removal.
    Nextqsm,
    /// iQSM single-step reconstruction from wrapped **phase** (end-to-end: joint unwrap +
    /// background removal + inversion). Not a dipole-inversion-stage option — use
    /// [`super::run_iqsm`]. Rejected by `run_dipole_inversion`.
    Iqsm,
    /// iQSM+ single-step reconstruction from wrapped **phase** with orientation-adaptive
    /// feature editing (uses the B0 direction). End-to-end; use [`super::run_iqsm_plus`].
    IqsmPlus,
}

/// How [`run_field_mapping`](super::run_field_mapping) combines the unwrapped echoes into one
/// B0 map. Each method carries exactly the settings it reads, so a weighting cannot be set on a
/// fit that ignores it.
///
/// Only multi-echo data is combined. A single echo is `φ/TE` whatever is chosen here, except
/// that [`Self::RobustFit`] refuses a series too short for it (see [`RobustFitParams::min_echoes`])
/// and [`Self::ComplexFit`] needs the echo's magnitude (it is also `φ/TE` there, as in MEDI).
#[derive(Clone, Debug, PartialEq)]
pub enum B0EstimationMethod {
    /// Weighted mean of the per-echo frequencies, `B0 = Σ wₑ (φₑ/TEₑ) / Σ wₑ`, with `wₑ` from
    /// `weighting` (default [`B0WeightType::PhaseSNR`]). The default method.
    WeightedAvg {
        /// Per-echo weight; [`B0WeightType::AssumedDecay`] needs a finite, positive T2*.
        weighting: B0WeightType,
    },
    /// Magnitude-weighted least-squares fit of phase against TE
    /// ([`multi_echo_linear_fit`](crate::utils::multi_echo_linear_fit)). The weight is always the
    /// magnitude; there is no `B0WeightType` here.
    LinearFit(LinearFitParams),
    /// Motion-robust echo combination
    /// ([`multi_echo_robust_fit`](crate::utils::multi_echo_robust_fit)): the same
    /// magnitude-weighted fit as [`Self::LinearFit`], iteratively reweighted so that an echo which
    /// departs from a straight line in TE at a voxel stops pulling the slope there. The weight is
    /// magnitude × robust weight; there is no `B0WeightType`, because the robust scale is measured
    /// on magnitude-standardised residuals and another weighting would break that.
    ///
    /// Needs at least [`RobustFitParams::min_echoes`] echoes (4 with `estimate_offset`, else 3);
    /// fewer is [`PipelineError::InvalidConfig`] rather than a silent plain fit. The per-echo
    /// report is returned in [`FieldMappingResult::robust_fit`].
    RobustFit(RobustFitParams),
    /// MEDI's field map: the complex fit of `Fit_ppm_complex.m`
    /// ([`fit_ppm_complex`](crate::utils::fit_ppm_complex)), or for unevenly spaced echoes of
    /// `Fit_ppm_complex_TE.m` ([`fit_ppm_complex_te`](crate::utils::fit_ppm_complex_te); the
    /// choice is [`fit_ppm_complex_any_spacing`](crate::utils::fit_ppm_complex_any_spacing)'s),
    /// to the wrapped echoes, then spatial
    /// unwrapping of the fitted phase per echo spacing with `unwrapping_algorithm`, then division
    /// by the echo spacing. MEDI uses its region-growing `unwrapPhase`
    /// ([`UnwrappingAlgorithm::MediRegionGrowing`]); the rule `complex-fit.unwrap-region-growing`
    /// offers it as the authors' setting, never preselected, and ROMEO (given MEDI's `iMag`, the
    /// root-sum-of-squares of the echo magnitudes) stays the default. MEDI's region growing can
    /// leave a whole region one wrap off (2π per echo spacing) where a path through dark voxels
    /// crosses a phase step over π; see [`crate::unwrap::medi_region_growing`].
    ///
    /// This replaces the per-echo path rather than combining unwrapped echoes: the fit has its own
    /// phase offset (`p0`), so `phase_offset_removal` does not apply and is not run. With
    /// `bipolar_correction` on, the fit is MEDI's bipolar one, `Fit_ppm_complex_bipolar`
    /// ([`fit_ppm_complex_bipolar`](crate::utils::fit_ppm_complex_bipolar)), which fits the even
    /// echoes' extra phase in every voxel instead of MCPC-3D-S's correction; it has no uneven-echo
    /// version in the toolbox, so it needs evenly spaced echoes. Needs the magnitude of every echo
    /// and increasing echo times. Also returns the field's noise map
    /// ([`FieldMappingResult::field_noise_ppm`], MEDI's `N_std`).
    ComplexFit(FitPpmComplexParams),
    /// QSMART's echo fit (`echofit.m`, [`qsmart_echofit`](crate::utils::qsmart_echofit)): the
    /// magnitude-weighted fit of phase against TE through the origin, over every voxel of the
    /// unwrapped echoes, with no per-echo constant removed after Laplacian unwrapping (with ROMEO,
    /// whole turns between echoes are aligned, as for the weighted mean). Also returns QSMART's
    /// reliability map `R_0` ([`FieldMappingResult::reliability`]): voxels whose fit residual,
    /// box-filtered over ~1 mm, reaches `fit_threshold` (by default `QSMART_toolbox_v1.0`'s fixed
    /// 40; see
    /// [`QsmartFitThreshold`](crate::utils::QsmartFitThreshold)). The field is converted to ppm
    /// with QSMART's γ = 2.675e8 rad/s/T.
    ///
    /// The echoes come from the configured unwrapping, phase-offset removal and bipolar
    /// correction. QSMART unwraps each echo with Laplacian unwrapping on the raw phase
    /// (`unwrap_phase.m`: [`LaplacianSolver::Mirror`],
    /// [`FieldMappingConfig::laplacian_unmasked`]) and does neither of the others; with those
    /// settings this is QSMART's field map, bit for bit. For a QSMART run, `qsmart.unwrap-laplacian`
    /// recommends Laplacian unwrapping (with this echo fit and no mask erosion: QSM.rs
    /// `pipeline::qsmart` docs, *Recommended with QSMART*), and `qsmart.laplacian-solver` and
    /// `qsmart.unwrap-unmasked` give the authors' solver and unmasked phase.
    QsmartEchofit {
        /// Residual threshold for `R_0`
        fit_threshold: crate::utils::QsmartFitThreshold,
    },
}

impl Default for B0EstimationMethod {
    fn default() -> Self {
        B0EstimationMethod::WeightedAvg { weighting: B0WeightType::PhaseSNR }
    }
}

/// QSM referencing method
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QsmReference {
    Mean,
    None,
    /// A value the host measures on a region of its segmentation
    /// ([`QsmPipelineConfig::reference_region`], with [`QsmPipelineConfig::reference_statistic`])
    /// and subtracts: referencing to a region is the host's. [`apply_reference`](super::apply_reference)
    /// only masks for it, as for [`Self::None`]. UK Biobank's released map is referenced this
    /// way (rule `ukb.reference-csf`).
    Region,
}

impl QsmReference {
    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::None => "none",
            Self::Region => "region",
        }
    }
}

/// The region a [`QsmReference::Region`] reference is measured on, as rules name it. The host
/// resolves its own region names to these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ReferenceRegion {
    /// Any region other than those named here.
    #[default]
    Other,
    /// The lateral and inferior lateral ventricles of both hemispheres (SynthSeg labels 4, 5, 43
    /// and 44, [`crate::segment`]): UK Biobank's CSF region, `T1_unbiased_ventmask` from its
    /// BIANCA step (`bb_QSM_IDPs` l. 44-57, pipeline v1.5), which covers the lateral ventricles;
    /// rule `ukb.reference-ventricles`. UK Biobank measures on that mask in T1 space, eroded by
    /// a 1 mm sphere ([`QsmPipelineConfig::reference_erosion_mm`]); a host measures on its
    /// segmentation on the map's grid (the pipeline's `differences`).
    LateralVentricles,
}

impl ReferenceRegion {
    /// SynthSeg's labels of [`Self::LateralVentricles`], ascending.
    pub const LATERAL_VENTRICLE_LABELS: [i32; 4] = [4, 5, 43, 44];

    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::LateralVentricles => "lateral-ventricles",
        }
    }

    /// The region a set of SynthSeg labels is, in any order.
    pub fn of_labels(labels: &[i32]) -> Self {
        let mut l = labels.to_vec();
        l.sort_unstable();
        l.dedup();
        if l == Self::LATERAL_VENTRICLE_LABELS { Self::LateralVentricles } else { Self::Other }
    }
}

/// The statistic of a region's susceptibility a [`QsmReference::Region`] reference subtracts
/// ([`QsmPipelineConfig::reference_statistic`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RegionStatistic {
    /// The mean over the region.
    #[default]
    Mean,
    /// The median over the region.
    Median,
    /// The Gaussian mean of UK Biobank's three-component mixture model
    /// ([`mixture_csf`](crate::utils::mixture_csf); `Mix_Mod_IDPs_CSF.py`, `bb_QSM_IDPs` l. 74-88,
    /// pipeline v1.5; rule `ukb.reference-mixture-csf`).
    MixtureCsf,
}

impl RegionStatistic {
    /// Every variant.
    pub const VARIANTS: [Self; 3] = [Self::Mean, Self::Median, Self::MixtureCsf];

    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Median => "median",
            Self::MixtureCsf => "mixture-csf",
        }
    }
}

/// Where the brain mask comes from ([`MaskingConfig::source`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MaskSource {
    /// Made from the scan by the mask recipe ([`MaskingConfig::sections`]).
    #[default]
    Recipe,
    /// A mask the host is given with the scan, binarised by [`MaskingConfig::supplied_threshold`]
    /// and used as it is. UK Biobank masks with its T1 brain mask brought to the SWI
    /// (`bb_QSM_main` l. 106-155, pipeline v1.5), which it releases as `QSM_mask`; rule
    /// `ukb.mask-supplied`.
    Supplied,
}

impl MaskSource {
    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Recipe => "recipe",
            Self::Supplied => "supplied",
        }
    }
}

/// How a supplied, possibly fractional, mask is made binary ([`MaskingConfig::supplied_threshold`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SuppliedMaskThreshold {
    /// Voxels above 0.5.
    #[default]
    Above0_5,
    /// Voxels of at least 0.6: UK Biobank's `fslmaths -thr 0.6 -bin` on its fractional T1 mask
    /// (`UKBiobank_QSM.m` l. 67-69, [`ukb_mask`](crate::fieldmap::ukb_mask); rule
    /// `ukb.mask-supplied-threshold`). A binary mask is the same either way.
    AtLeast0_6,
}

impl SuppliedMaskThreshold {
    /// Every variant.
    pub const VARIANTS: [Self; 2] = [Self::Above0_5, Self::AtLeast0_6];

    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Above0_5 => "above-0.5",
            Self::AtLeast0_6 => "at-least-0.6",
        }
    }

    /// The binary mask: 1 where the value passes, 0 elsewhere (NaN included).
    pub fn binarise(self, values: &[f64]) -> Vec<u8> {
        match self {
            Self::Above0_5 => values.iter().map(|&v| u8::from(v > 0.5)).collect(),
            Self::AtLeast0_6 => crate::fieldmap::ukb_mask(values),
        }
    }
}

// =========================================================================
// Masking types
// =========================================================================

/// Input data source for mask generation
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskingInput {
    MagnitudeFirst,
    Magnitude,
    MagnitudeLast,
    PhaseQuality,
}

impl MaskingInput {
    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::MagnitudeFirst => "magnitude-first",
            Self::Magnitude => "magnitude",
            Self::MagnitudeLast => "magnitude-last",
            Self::PhaseQuality => "phase-quality",
        }
    }
}

/// How the host corrects the magnitude for receive-coil inhomogeneity before a mask is made from
/// it. QSM.rs does not apply it itself (the host prepares the magnitude); it is part of the config
/// so that rules can say what a toolbox's pipeline does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InhomogeneityCorrection {
    /// No correction: the toolboxes that run BET on the raw magnitude (MEDI, the χ-separation
    /// toolbox, DECOMPOSE).
    None,
    /// MriResearchTools' `makehomogeneous` box filter
    /// ([`MaskingConfig::homogeneity_sigma_mm`], [`MaskingConfig::homogeneity_nbox`]).
    #[default]
    Makehomogeneous,
    /// ANTs' N4 bias-field correction ([`crate::utils::n4`]), as QSMART's `brainmask.m` runs it.
    N4,
}

impl InhomogeneityCorrection {
    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Makehomogeneous => "makehomogeneous",
            Self::N4 => "n4",
        }
    }
}

/// The image geometry the host gives N4 when [`InhomogeneityCorrection::N4`] corrects the
/// magnitude before masking. N4 runs on a shrunk image whose voxel offsets ITK derives from the
/// header ([`crate::utils::ItkGeometry::shrink_offsets`]), so the geometry changes the correction.
/// Like the correction itself, the host applies it; it is part of the config so rules can say what
/// a toolbox's pipeline does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum N4Geometry {
    /// The scanner's header ([`crate::utils::ItkGeometry::from_nifti_header`]), as ANTs reads the
    /// acquired NIfTI.
    #[default]
    Scanner,
    /// The axis-aligned header MATLAB's `make_nii(img, vox)` writes
    /// ([`crate::utils::ItkGeometry::make_nii`]): what QSMART hands ANTs (`brainmask.m` writes
    /// `mag1_sos.nii` with it). On the in-vivo s005001 Prisma scan, whose sform carries a 5e-12
    /// off-diagonal term, ITK's shrink offsets are (2,1,2) with the scanner's header and (2,2,2)
    /// with this one, and N4 differs from ANTs on QSMART's file by 1.14 % and 0.0003 % NRMSE
    /// (QSMxT/QSM-CI#421, 2026-11-10).
    MakeNii,
}

impl N4Geometry {
    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Scanner => "scanner",
            Self::MakeNii => "make-nii",
        }
    }
}

/// Threshold method for mask generation
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskThresholdMethod {
    Otsu,
    Fixed,
    Percentile,
    /// STI Suite 3.0 QSM_GUI's "Thresholding": the level its `thresh_tool` starts at, which the
    /// GUI keeps unless the user drags it ([`crate::utils::sti_gui_threshold`]). The value is
    /// ignored.
    StiGui,
}

impl MaskThresholdMethod {
    /// Stable id, as rules and hosts name it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Otsu => "otsu",
            Self::Fixed => "fixed",
            Self::Percentile => "percentile",
            Self::StiGui => "sti-gui",
        }
    }

    /// The value a threshold of this method uses when it is given none: 0.5 for `Fixed` (in the
    /// input's units) and the 75th percentile of the positive voxels for `Percentile`. No
    /// reference toolbox defines either: they are generic thresholds, and these are the values
    /// QSMxT has always used. `None` for the methods that take no value.
    pub const fn default_value(self) -> Option<f64> {
        match self {
            Self::Fixed => Some(0.5),
            Self::Percentile => Some(75.0),
            Self::Otsu | Self::StiGui => None,
        }
    }
}

/// A single mask operation (generator or refinement)
#[derive(Clone, Debug, PartialEq)]
pub enum MaskOp {
    Threshold {
        method: MaskThresholdMethod,
        value: Option<f64>,
    },
    /// BET brain extraction from the **magnitude** (a generator), with the full
    /// [`BetParams`](crate::bet::BetParams) — fractional intensity, smoothness, gradient
    /// threshold, iterations, subdivisions and voxel scale. `BetParams::default()` is FSL's
    /// defaults on the acquisition's own geometry.
    Bet(crate::bet::BetParams),
    Erode {
        iterations: usize,
    },
    Dilate {
        iterations: usize,
    },
    Close {
        radius: usize,
    },
    /// Keep only the mask voxels whose section input is at least `value` (a refinement): QSMART's
    /// `mask(BET_map < mag_threshold) = 0`, `BET_map` being BET's brain image of that input.
    MinIntensity {
        value: f64,
    },
    /// MATLAB's `bwmorph3(mask, 'majority')`: a voxel is in the mask when at least 14 of the 27
    /// voxels of its 3×3×3 neighbourhood (itself included) are, voxels beyond the volume counting
    /// as out. One pass, as QSMART's `brainmask.m` runs it.
    Majority,
    FillHoles {
        max_size: usize,
    },
    /// Keep only the largest 26-connected component (MATLAB `bwlabeln`'s default connectivity,
    /// the largest `regionprops` `Area`; a tie goes to the component met first in the raster
    /// scan, as MATLAB's `max` takes the first). STI Suite QSM_GUI's mask and its `PolishMask`.
    LargestComponent,
    /// MATLAB `imfill(mask, 'holes')` in 3-D: every background region that does not reach the
    /// volume's edge through face neighbours is filled, whatever its size (unlike
    /// [`MaskOp::FillHoles`], which has a size cap). `regionprops`' `FilledImage` of a single
    /// component is the same mask: a region reaching its bounding box's face reaches the edge.
    Imfill,
    GaussianSmooth {
        sigma_mm: f64,
    },
    /// Signal-gated erosion: peel only low-signal boundary voxels (skull-base / sinus dropout)
    /// down to a depth cap. See [`crate::utils::morphology::signal_gated_erosion`].
    ///
    /// Gates on the **magnitude** image, never on the section's input: it divides out a
    /// receive-coil bias estimate and compares against the in-mask median, which only means
    /// anything for magnitude. Errors if no magnitude is supplied, so a phase-quality mask input
    /// can still be refined with it as long as the magnitude is available.
    SignalErode(crate::utils::morphology::SignalErosionParams),
    /// HD-BET deep-learning brain extraction from the **magnitude** (a generator, like `Bet`),
    /// whatever the section's input is. Requires the `onnx` feature and the `hd-bet` model
    /// weights; see [`crate::models`].
    HdBet(crate::bet::HdBetParams),
    /// RS2-Net deep-learning **rodent** brain extraction from the **magnitude** (a generator,
    /// like `HdBet`). Requires the `onnx` feature and the `rs2-net` model weights; see
    /// [`crate::models`].
    Rs2Net(crate::bet::Rs2NetParams),
    /// MindGrab deep-learning brain extraction from the **magnitude** (a generator, like
    /// `HdBet`), for any contrast. Needs [`ScanMetadata::affine`], the `onnx` feature and the
    /// `mindgrab` model weights; see [`crate::models`].
    MindGrab(crate::bet::MindGrabParams),
}

impl MaskOp {
    /// Registry id of the deep-learning model this op runs, if any.
    pub fn dl_model_id(&self) -> Option<&'static str> {
        match self {
            Self::HdBet(_) => Some("hd-bet"),
            Self::Rs2Net(_) => Some("rs2-net"),
            Self::MindGrab(_) => Some("mindgrab"),
            Self::Threshold { .. } | Self::Bet(_) | Self::Erode { .. } | Self::Dilate { .. }
            | Self::Close { .. } | Self::FillHoles { .. } | Self::GaussianSmooth { .. }
            | Self::MinIntensity { .. } | Self::Majority | Self::LargestComponent | Self::Imfill
            | Self::SignalErode(_) => None,
        }
    }
}

/// A mask section: input source + generator + refinements
#[derive(Clone, Debug, PartialEq)]
pub struct MaskSection {
    pub input: MaskingInput,
    pub generator: MaskOp,
    pub refinements: Vec<MaskOp>,
}

impl MaskSection {
    /// Get all operations (generator + refinements) in order
    pub fn all_ops(&self) -> Vec<MaskOp> {
        let mut ops = vec![self.generator.clone()];
        ops.extend(self.refinements.iter().cloned());
        ops
    }
}

// =========================================================================
// Per-stage config structs
// =========================================================================

/// Masking configuration
#[derive(Clone, Debug)]
pub struct MaskingConfig {
    /// Where the brain mask comes from (default [`MaskSource::Recipe`]). The host reads a
    /// supplied mask; QSM.rs's masking stage makes the recipe's.
    pub source: MaskSource,
    /// How a supplied mask is made binary (default [`SuppliedMaskThreshold::Above0_5`]); only
    /// with [`MaskSource::Supplied`].
    pub supplied_threshold: SuppliedMaskThreshold,
    pub inhomogeneity_correction: InhomogeneityCorrection,
    /// The geometry N4 is given when [`Self::inhomogeneity_correction`] is N4.
    pub n4_geometry: N4Geometry,
    pub homogeneity_sigma_mm: f64,
    pub homogeneity_nbox: usize,
    pub sections: Vec<MaskSection>,
}

impl Default for MaskingConfig {
    fn default() -> Self {
        Self {
            source: MaskSource::Recipe,
            supplied_threshold: SuppliedMaskThreshold::Above0_5,
            inhomogeneity_correction: InhomogeneityCorrection::Makehomogeneous,
            n4_geometry: N4Geometry::Scanner,
            homogeneity_sigma_mm: 7.0,
            homogeneity_nbox: 15,
            sections: vec![MaskSection {
                input: MaskingInput::PhaseQuality,
                generator: MaskOp::Threshold {
                    method: MaskThresholdMethod::Otsu,
                    value: None,
                },
                refinements: vec![
                    MaskOp::Dilate { iterations: 1 },
                    MaskOp::FillHoles { max_size: 0 },
                    MaskOp::Erode { iterations: 1 },
                ],
            }],
        }
    }
}

/// Field mapping configuration
#[derive(Clone, Debug)]
pub struct FieldMappingConfig {
    /// How the host combines uncombined receive channels before field mapping (default
    /// [`CoilCombination::Mcpc3ds`]); see [`CoilCombination`].
    pub coil_combination: CoilCombination,
    /// How the host brings stored phase into radians (default [`PhaseScaling::Observed`]); see
    /// [`PhaseScaling`].
    pub phase_scaling: PhaseScaling,
    /// Where the host takes the field strength from (default
    /// [`FieldStrengthSource::CentreFrequency`]); see [`FieldStrengthSource`].
    pub field_strength_source: FieldStrengthSource,
    pub unwrapping_algorithm: UnwrappingAlgorithm,
    /// Remove the echo-independent phase offset (MCPC-3D-S) before unwrapping multi-echo data
    /// (default true), with any unwrapper. Laplacian unwrapping does not remove it: it leaves
    /// the offset's non-harmonic part in the field (see [`crate::pipeline::field_mapping`],
    /// *Phase offsets and Laplacian unwrapping*). Off is what STI Suite, QSMART and UK Biobank
    /// do after their own coil combination.
    pub phase_offset_removal: bool,
    /// Gaussian smoothing sigma of the MCPC-3D-S phase offsets, in **mm** per axis (default
    /// [7, 7, 7]); divided by the voxel size to give the smoothing in voxels
    /// ([`Self::phase_offset_sigma_voxels`]). The default is the ROMEO command line's (what
    /// users run, `romeo -B`): `--phase-offset-smoothing-sigma-mm`, "default: [7,7,7]", divided
    /// by the NIfTI voxel size (ROMEO.jl 08776d4, `ext/RomeoApp/argparse.jl` l. 79-84 and
    /// 217-224, `caller.jl` l. 137-138). The same physical width at every resolution.
    /// MriResearchTools' `mcpc3ds` function itself defaults to `sigma = [10, 10, 5]` in voxels
    /// (`src/mcpc3ds.jl` l. 39), which QSM.rs used before; that is 10/10/5 mm at 1 mm voxels but
    /// a different width at any other resolution.
    ///
    /// Measured on 1 mm data (ROMEO field, default V-SHARP, RTS), where the old default is
    /// 10/10/5 mm: χ moves by at most 0.003 XSIM, on the qsm-forward phantom XSIM 0.254 → 0.256,
    /// NRMSE 85.9 → 85.7 %, and on an in-vivo 3T Philips scan, agreement with the UK Biobank
    /// pipeline's χ, XSIM 0.714 → 0.714, NRMSE 69.7 → 69.4 %.
    pub phase_offset_sigma_mm: [f64; 3],
    pub bipolar_correction: bool,
    /// How the unwrapped echoes are combined, with that method's own settings (default
    /// [`B0EstimationMethod::WeightedAvg`] with [`B0WeightType::PhaseSNR`]).
    pub b0_estimation: B0EstimationMethod,
    /// Poisson solver used when `unwrapping_algorithm` is [`UnwrappingAlgorithm::Laplacian`]
    /// (default [`LaplacianSolver::Dct`]). With [`LaplacianSolver::Fft`] `{ pad: [64; 3] }` and
    /// `b0_estimation` [`B0EstimationMethod::WeightedAvg`] with
    /// [`B0WeightType::AssumedDecay`] at 40 ms, a multi-echo run gives UK Biobank's field map
    /// (see [`run_field_mapping`](super::run_field_mapping)).
    pub laplacian_solver: LaplacianSolver,
    /// Laplacian unwrapping on the raw phase over the whole volume, instead of on the phase
    /// zeroed outside the brain mask (default `false`). Zeroing first keeps the noise outside the
    /// brain out of the global Poisson solve, and is what UK Biobank (`MRPhaseUnwrap(mask .*
    /// phase)`) does. QSM.jl's `unwrap_laplacian` takes the raw phase: its `:dct` solver (this
    /// crate's [`LaplacianSolver::Dct`]) ignores the mask, so it is `laplacian_unmasked: true`
    /// here, while its default `:mgpcg` ([`LaplacianSolver::Mgpcg`]) multiplies the Laplacian by
    /// the mask and solves with a Dirichlet boundary on it, which also removes the background (see
    /// [`crate::unwrap::laplacian`]); QSM.jl's README gives it the raw phase too, so
    /// `laplacian_unmasked: true` is QSM.jl's choice there (with `Mgpcg` the two differ only at
    /// the mask voxels next to its edge, whose Laplacian reads the phase outside it). STI Suite 3.0's `QSM_GUI` and QSMART unwrap the raw phase
    /// (rules `sti.unwrap-unmasked`, `qsmart.unwrap-unmasked`; see [`crate::unwrap::laplacian`]).
    /// With [`B0EstimationMethod::QsmartEchofit`] the unwrapped echoes are also kept over the
    /// whole volume, as QSMART fits them; the other combinations use the voxels inside the mask.
    /// Only with Laplacian unwrapping.
    pub laplacian_unmasked: bool,
    /// Keep the Laplacian-unwrapped, echo-combined field over the whole volume, not only inside
    /// the mask (default `false`). Only with Laplacian unwrapping of the masked phase
    /// (`laplacian_unmasked` off) and [`B0EstimationMethod::WeightedAvg`]: each echo's unwrapped
    /// phase is kept everywhere (the Poisson solution continues smoothly outside the mask) with
    /// the constant its solve leaves (DC → 0 on the padded volume, as STI Suite's `MRPhaseUnwrap`;
    /// the other paths remove each echo's masked mean instead), and the echoes are combined at
    /// every voxel. UK Biobank does
    /// this: `MRPhaseUnwrap(mask .* phase)` gives the whole volume and its weighted combination
    /// `phs_comb` goes to `V_SHARP` unmasked, and STI Suite's `V_SHARP` reads the field outside
    /// the mask it is given. Measured on the QSM-CI in-vivo Prisma scan through UK Biobank's
    /// trimmed mask: `V_SHARP` given the field zeroed outside the brain mask differs from the one
    /// given the whole volume at 3,514 voxels by up to 1.1 rad (NRMSE 0.93 %); with the whole
    /// volume, QSM.rs's `vsharp` matches the `ukb-qsm` container to 2e-6 rad (rule
    /// `ukb.laplacian-keep-outside`). The field's valid mask is still the brain mask.
    ///
    /// The constant matters to `V_SHARP`: where the mask reaches the volume's first or last slices
    /// (UK Biobank's slab often cuts the cerebellum), its 1 mm resampling blends the field with the
    /// zero crop margin, so a constant added to the field is not removed there. On a synthetic UK
    /// Biobank-geometry case (Shi et al. 2022 subject 1 through qsm-forward, 256×288×48 at
    /// 0.8×0.8×3 mm, mask reaching the first slice, QSM-CI `ukb-qsm` v3 as the reference;
    /// astewartau/QSM.rs#491), removing each echo's masked mean left the field 0.044 ppm off
    /// UK Biobank's and the local field NRMSE 0.10 % from it (744 voxels in the three lowest
    /// slices), χ 0.080 %; with MRPhaseUnwrap's constant, 1e-6 % and 0.010 %.
    pub laplacian_keep_outside: bool,
    /// ROMEO's settings (default [`RomeoParams::default`], ROMEO.jl's API defaults).
    /// [`RomeoParams::romeo_cli`] gives the `romeo` command line's (`romeo3` weights with a
    /// magnitude, no temporal re-unwrapping), which with the rest of this default config is the
    /// CLI's B0 pipeline. Which of the two QSMxT should default to is being measured (QSM.rs#319).
    pub romeo_params: RomeoParams,
    /// PRELUDE's settings, used when `unwrapping_algorithm` is [`UnwrappingAlgorithm::Prelude`]
    /// (default [`PreludeParams::default`]: FSL `prelude`'s defaults, 8 phase partitions with
    /// regions labelled slice by slice, and the median wrap count removed per echo as FSL's
    /// output has it).
    pub prelude_params: PreludeParams,
    /// Which echoes were acquired together, for a scan whose echoes come from several
    /// acquisitions: each entry lists one acquisition's echoes, as indices into the echoes given
    /// (which are in order of echo time). Empty (the default) is one acquisition of every echo.
    /// The host sets it from the scan (QSMxT: two interleaved acquisitions exported as one run,
    /// QSMxT#631). Phase-offset removal treats each acquisition as its own multi-echo scan
    /// ([`crate::pipeline::field_mapping`], *Several acquisitions*); MEDI's complex fit and the
    /// path without phase-offset removal do not read it.
    pub echo_groups: Vec<Vec<usize>>,
}

/// The ROMEO command line's default phase-offset smoothing sigma, in mm (the default of
/// [`FieldMappingConfig::phase_offset_sigma_mm`]).
pub const ROMEO_CLI_PHASE_OFFSET_SIGMA_MM: [f64; 3] = [7.0, 7.0, 7.0];

impl FieldMappingConfig {
    /// The acquisitions of `n_echoes` echoes ([`echo_groups`](Self::echo_groups)), each's echoes
    /// in increasing order and the acquisitions in the order of their first echo: every echo in
    /// one acquisition when `echo_groups` is empty. An error when the groups do not list each echo
    /// once, or when an acquisition has a single echo, whose phase offset cannot be estimated.
    pub fn acquisitions(&self, n_echoes: usize) -> Result<Vec<Vec<usize>>, PipelineError> {
        if self.echo_groups.is_empty() {
            return Ok(vec![(0..n_echoes).collect()]);
        }
        let mut groups: Vec<Vec<usize>> = self.echo_groups.iter().map(|g| {
            let mut g = g.clone();
            g.sort_unstable();
            g
        }).collect();
        let mut all: Vec<usize> = groups.iter().flatten().copied().collect();
        all.sort_unstable();
        if all != (0..n_echoes).collect::<Vec<_>>() {
            return Err(PipelineError::InvalidInput(format!(
                "echo_groups must list each of the {n_echoes} echoes (0 to {}) exactly once, got {:?}",
                n_echoes.saturating_sub(1), self.echo_groups)));
        }
        if let Some(g) = groups.iter().find(|g| g.len() < 2) {
            return Err(PipelineError::InvalidInput(format!(
                "echo group {:?} has a single echo: phase-offset removal estimates an acquisition's \
                 offset from its first two echoes, so every acquisition needs at least two", g)));
        }
        groups.sort_by_key(|g| g[0]);
        Ok(groups)
    }

    /// [`phase_offset_sigma_mm`](Self::phase_offset_sigma_mm) in voxels of `voxel_size`
    /// (mm), as the ROMEO command line converts it.
    pub fn phase_offset_sigma_voxels(&self, voxel_size: (f64, f64, f64)) -> [f64; 3] {
        let s = self.phase_offset_sigma_mm;
        [s[0] / voxel_size.0, s[1] / voxel_size.1, s[2] / voxel_size.2]
    }
}

impl Default for FieldMappingConfig {
    fn default() -> Self {
        Self {
            coil_combination: CoilCombination::Mcpc3ds,
            phase_scaling: PhaseScaling::Observed,
            field_strength_source: FieldStrengthSource::CentreFrequency,
            unwrapping_algorithm: UnwrappingAlgorithm::Romeo,
            phase_offset_removal: true,
            phase_offset_sigma_mm: ROMEO_CLI_PHASE_OFFSET_SIGMA_MM,
            bipolar_correction: false,
            b0_estimation: B0EstimationMethod::default(),
            laplacian_solver: LaplacianSolver::Dct,
            laplacian_unmasked: false,
            laplacian_keep_outside: false,
            romeo_params: RomeoParams::default(),
            prelude_params: PreludeParams::default(),
            echo_groups: Vec::new(),
        }
    }
}

/// Background removal configuration
#[derive(Clone, Debug)]
pub struct BgRemovalConfig {
    pub algorithm: BgRemovalAlgorithm,
    pub vsharp: VsharpParams,
    pub pdf: PdfParams,
    pub lbv: LbvParams,
    pub ismv: IsmvParams,
    pub sharp: SharpParams,
    pub resharp: ResharpParams,
    pub harperella: HarperellaParams,
    pub iharperella: IharperellaParams,
    pub sdf: SdfParams,
    /// Overlap-tiling for BFRnet, as `(core, halo)` in voxels, as [`InversionConfig::tile`] is
    /// for the inversion networks. `None` (default) runs the whole volume, which on a whole-head
    /// scan does not fit a 32-bit (WASM) heap; `Some` runs it patch by patch, an approximation
    /// with bounded memory ([`bfrnet_tiled`](crate::bgremove::bfrnet_tiled)). Ignored by the
    /// classical methods.
    pub tile: Option<(usize, usize)>,
    /// Erode the brain mask by this many voxels (6-connected,
    /// [`erode_mask`](crate::utils::morphology::erode_mask)) after field mapping, before background
    /// removal. 0 (default) leaves it as it is.
    ///
    /// Not part of any method. QSMxT offers it as an option (QSMxT decision, 10 Nov 2026), because
    /// the masked field map's outer voxels carry the step at the mask edge. Methods that take the
    /// Laplacian of the field inside the mask (HARPERELLA, iHARPERELLA) and methods that keep the
    /// brain's edge (PDF, LBV) carry that error inwards. The field is not changed, so the voxels
    /// between the two masks are still there for the method's own boundary terms. Eroding in the
    /// masking stage instead does not help, because the field map is then masked to the smaller mask.
    ///
    /// Measured (v11 background-removal sweep, 14 travelling-head scans, ROMEO field, RTS):
    /// iHARPERELLA inter-scanner median |a−1| 7.1 % → 3.0 % with 3 voxels. On the QSM-CI simulated
    /// head, χ XSIM 0.244 → 0.274 despite losing 9 % of the brain's voxels. No rule suggests it
    /// yet. That waits for confirmation as a harmonization-campaign variant, and Laplacian +
    /// PDF/LBV still need testing. The eroded mask is the stage's output mask
    /// ([`BgRemovalResult::eroded_mask`]), so the inversion runs on it too.
    pub erode_voxels: usize,
    /// After background removal, keep the largest 26-connected component of the stage's mask and
    /// fill its holes ([`MaskOp::LargestComponent`], [`MaskOp::Imfill`]), and zero the local field
    /// outside it: STI Suite 3.0 QSM_GUI's `PolishMask`, which it runs on V-SHARP's mask before
    /// its inversions (probed headless 2026-11-11, licensed MATLAB R2023b: on the QSM-CI in-vivo
    /// s005001 Prisma scan, 1,276,570 → 1,265,491 voxels, reproduced voxel for voxel by these two
    /// operations). The polished mask is the stage's output mask. Off by default.
    pub polish_mask: bool,
    /// UK Biobank's phase-reliability mask trimming around V-SHARP
    /// ([`crate::utils::phase_reliability`]): before background removal, the brain mask less the
    /// voxels whose phase is unreliable ([`UKB_TRIM_FIELD`](crate::utils::UKB_TRIM_FIELD)), and
    /// after it, the stage's mask trimmed again more tightly
    /// ([`UKB_TRIM_LOCAL`](crate::utils::UKB_TRIM_LOCAL)); the local field is left as background
    /// removal made it, as UK Biobank hands it to iLSQR.
    /// Both trims read the two reliability maps of the wrapped first and last echoes over the
    /// untrimmed mask ([`UkbPhaseReliability`](crate::utils::UkbPhaseReliability)), which the host
    /// computes and passes to [`run_bg_removal_trimmed`](super::bg_removal::run_bg_removal_trimmed).
    ///
    /// UK Biobank unwraps the phase inside the untrimmed mask and trims only then, so the trim
    /// belongs to this stage, not to masking: field mapping still runs on the whole brain mask.
    /// Off by default; the `uk-biobank` toolbox pipeline turns it on
    /// ([`reference_pipelines`](super::reference_pipelines)).
    pub ukb_mask_trim: bool,
    /// After background removal, subtract the least-squares polynomial of this degree over the
    /// stage's output mask from the local field ([`remove_polynomial`](crate::utils::remove_polynomial)),
    /// last, after [`polish_mask`](Self::polish_mask) and [`ukb_mask_trim`](Self::ukb_mask_trim).
    /// 0 (default) leaves the local field as the method made it; 1 to 3 otherwise.
    ///
    /// Not part of any method: an extension for single-echo field maps. A multi-echo fit removes
    /// each echo's initial phase φ0; a single-echo field map (phase / TE) keeps φ0/TE, which is
    /// smooth but not harmonic. PDF, iSMV and LBV remove only a harmonic background (and keep the
    /// brain's edge), so φ0's non-harmonic part stays in the local field and the inversion turns
    /// it into a smooth bright or dark centre in χ. SHARP-type methods (V-SHARP, SHARP, RESHARP)
    /// already suppress it with their SMV high-pass. TFI, which has no background removal stage,
    /// solves the offset itself ([`TfiParams::offset_order`](crate::inversion::TfiParams::offset_order)).
    ///
    /// Measured on the QSM-CI simulated head (164×205×205, 7 T, TE 4/12/20/28 ms; its phase carries
    /// a φ0), ROMEO field map of one echo or of all four, the simulation's mask, RTS, otherwise
    /// defaults. χ XSIM, then NRMSE (both demeaned in the mask), against the true χ, without and
    /// with order 3:
    ///
    /// | method | echo 1 (4 ms) | echo 2 (12 ms) | 4 echoes (no φ0) |
    /// |---|---|---|---|
    /// | PDF | 0.044, 443 % → 0.069, 279 % | 0.136, 181 % → 0.180, 142 % | 0.310, 102 % → 0.293, 103 % |
    /// | iSMV | 0.034, 364 % → 0.130, 104 % | 0.114, 138 % → 0.208, 82 % | 0.251, 74 % → 0.228, 78 % |
    /// | LBV | 0.043, 425 % → 0.172, 119 % | 0.139, 158 % → 0.285, 85 % | 0.297, 83 % → 0.290, 84 % |
    ///
    /// On one echo it roughly doubles XSIM. On a field with no φ0 it costs 0.007 to 0.023 XSIM:
    /// iSMV and LBV leave a low-order residual of their own, and the fit also takes out the
    /// lowest-order part of the brain's own field. That trade-off is why it is off by default and
    /// proposed only where each susceptibility map comes from one echo's field: the
    /// `bgremove.single-echo-offset` rule proposes order 3 with PDF, iSMV or LBV on a single-echo
    /// scan, or on a QSM per echo ([`QsmPipelineConfig::qsm_per_echo`]) at any echo count. Lower
    /// orders were not measured here.
    ///
    /// A QSM per echo makes each echo's field as phase / TE with no offset removal, so every echo
    /// keeps its φ0. Measured on the same head (2026-12-23), each echo's ROMEO field as the
    /// per-echo path makes it, then the method and RTS, without and with order 3; χ XSIM, then
    /// NRMSE, as above. The mean of the echoes' maps is the per-echo reconstruction's result; the
    /// last column is one QSM from all four echoes combined, for comparison:
    ///
    /// | method | echo 1 | echo 2 | echo 3 | echo 4 | mean of the echoes | 4-echo QSM |
    /// |---|---|---|---|---|---|---|
    /// | PDF | 0.044, 443 % → 0.069, 279 % | 0.136, 181 % → 0.180, 142 % | 0.179, 152 % → 0.223, 137 % | 0.198, 158 % → 0.231, 151 % | 0.113, 210 % → 0.156, 154 % | 0.310, 102 % |
    /// | iSMV | 0.034, 321 % → 0.130, 103 % | 0.114, 130 % → 0.209, 87 % | 0.159, 100 % → 0.219, 83 % | 0.180, 94 % → 0.214, 86 % | 0.093, 151 % → 0.199, 86 % | 0.251, 81 % |
    /// | LBV | 0.043, 413 % → 0.172, 118 % | 0.138, 156 % → 0.285, 86 % | 0.166, 120 % → 0.266, 89 % | 0.157, 128 % → 0.222, 110 % | 0.110, 189 % → 0.256, 89 % | 0.297, 84 % |
    ///
    /// The correction raised XSIM on every echo and on the mean, for every method. Echoes 1 and 2
    /// repeat the single-echo measurement above. Limits: one noiseless simulated head, and only
    /// order 3 against none. (QSM.rs#535, a measuring test not merged, at 49a75db.)
    pub offset_order: usize,
    /// BFRnet on an isotropic grid at the finest voxel size when the scan's voxels are
    /// anisotropic, and back ([`run_on_network_grid`](crate::utils::run_on_network_grid)). On by default: a
    /// deviation from the original, which runs on the scan's grid; see [`crate::bgremove::bfrnet`](mod@crate::bgremove::bfrnet).
    /// Ignored by the classical methods.
    pub isotropic: crate::utils::IsotropicResampling,
}

impl Default for BgRemovalConfig {
    fn default() -> Self {
        Self {
            algorithm: BgRemovalAlgorithm::Vsharp,
            vsharp: VsharpParams::default(),
            pdf: PdfParams::default(),
            lbv: LbvParams::default(),
            ismv: IsmvParams::default(),
            sharp: SharpParams::default(),
            resharp: ResharpParams::default(),
            harperella: HarperellaParams::default(),
            iharperella: IharperellaParams::default(),
            sdf: SdfParams::default(),
            tile: None,
            erode_voxels: 0,
            polish_mask: false,
            ukb_mask_trim: false,
            offset_order: 0,
            isotropic: Default::default(),
        }
    }
}

/// Dipole inversion configuration
#[derive(Clone, Debug)]
pub struct InversionConfig {
    pub algorithm: InversionAlgorithm,
    pub tkd: TkdParams,
    pub tsvd: TsvdParams,
    pub tikhonov: TikhonovParams,
    pub tv: TvParams,
    pub rts: RtsParams,
    pub nltv: NltvParams,
    pub medi: MediParams,
    pub tfi: TfiParams,
    pub ilsqr: IlsqrParams,
    /// STAR-QSM (`te` and `b0` are overridden from scan metadata by the dispatcher).
    pub star: StarParams,
    pub tgv: TgvParams,
    pub qsmart: QsmartParams,
    pub ndi: NdiParams,
    /// Shared by the `Fansi` (nlTV) and `FansiTgv` (nlTGV) algorithms; the
    /// dispatcher sets `is_tgv` from the selected algorithm.
    pub fansi: FansiParams,
    pub l1qsm: L1QsmParams,
    pub whqsm: WhQsmParams,
    pub hdqsm: HdQsmParams,
    /// AMP-PE (`b0` is overridden from scan metadata by the dispatcher).
    pub amp_pe: AmpPeParams,
    /// Minimally regularised LSQR (`b0` is overridden from scan metadata by the
    /// dispatcher). Also HEIDI's reference seed.
    pub lsqr: LsqrQsmParams,
    /// HEIDI (Schweser 2012) as streaking reduction after the inversion: its cone fill
    /// ([`crate::inversion::heidi_cone_fill`]) keeps the well-conditioned k-space of the method's
    /// χ and refills the dipole cone under a field-derived weighted-TV prior. With
    /// [`InversionAlgorithm::Lsqr`] this is HEIDI as published, run as the authors' pipeline runs
    /// it ([`crate::inversion::heidi()`]: the unmasked LSQR seed on LSQR's grid). Other seeds:
    /// see the HEIDI module docs (*Any seed*), the `heidi.*` rules and [`heidi_seed_problem`](super::heidi_seed_problem).
    pub apply_heidi: bool,
    /// HEIDI's parameters, used with [`Self::apply_heidi`].
    pub heidi: HeidiParams,
    /// Overlap-tiling for the deep-learning inversions, as `(core, halo)` in voxels. `None`
    /// (default) runs the net whole-volume; `Some` runs it patch-by-patch (bounded memory) via the
    /// `*_tiled` variants — an approximation, mainly for memory-constrained targets (e.g. WASM).
    /// Stored as a plain tuple so this config type stays available without the `onnx` feature;
    /// the dispatcher converts it to a [`crate::inversion::TileConfig`]. Ignored by the
    /// natively-patch-based nets (autoqsm/qsmgan) and by non-DL algorithms.
    pub tile: Option<(usize, usize)>,
    /// NeXtQSM, QSMnet, QSMGAN, IR2QSM and MoDL-QSM on an isotropic grid at the finest voxel size
    /// when the scan's voxels are anisotropic, and back
    /// ([`run_on_network_grid`](crate::utils::run_on_network_grid)). On by default: a deviation from those
    /// originals, which run on the scan's grid; the measured reason is in
    /// [`IsotropicResampling`](crate::utils::IsotropicResampling). iQSM, iQSM+ and iQFM take theirs
    /// as an argument of [`run_iqsm`](super::run_iqsm), [`run_iqsm_plus`](super::run_iqsm_plus) and
    /// [`run_iqfm`](super::run_iqfm). Ignored by the other methods.
    pub isotropic: crate::utils::IsotropicResampling,
    /// The networks that take no B0 direction for their learned part (QSMnet, QSMnet+, xQSM,
    /// QSMGAN, IR2QSM, MoDL-QSM, NeXtQSM) on a grid rotated so that B0 lies along its third axis
    /// when the scan's grid is tilted to B0 by at least
    /// [`B0_ALIGNED_MIN_TILT_DEG`](crate::utils::B0_ALIGNED_MIN_TILT_DEG), and back
    /// ([`run_on_network_grid`](crate::utils::run_on_network_grid)). On by default: a deviation
    /// from those originals, which run on the scan's grid; the measured reason is in
    /// [`B0AlignedResampling`](crate::utils::B0AlignedResampling). iQSM and iQFM take theirs as an
    /// argument of [`run_iqsm`](super::run_iqsm) and [`run_iqfm`](super::run_iqfm). Ignored by the
    /// other methods (AutoQSM, iQSM+, QSMnetME and LPCNN among the networks: see
    /// [`crate::utils::b0_aligned`]).
    pub b0_aligned: crate::utils::B0AlignedResampling,
}

impl InversionConfig {
    /// How the selected inversion behaves when B0 is not along voxel `+z`, with this
    /// configuration's [`b0_aligned`](Self::b0_aligned): the query hosts use to decide whether to
    /// resample an oblique scan to axial before the inversion ([`OrientationSupport`]).
    pub fn orientation_support(&self) -> OrientationSupport {
        self.algorithm.orientation_support(self.b0_aligned)
    }

    /// What the selected inversion reconstructs from, for data with `n_echoes` echoes. See
    /// [`InversionInput`].
    ///
    /// It is a property of the config rather than of [`InversionAlgorithm`] alone, because
    /// **TGV** depends on more than its name:
    ///
    /// - **TGV** ([`run_tgv`](super::run_tgv)) reconstructs multi-echo data from the
    ///   field-mapped total field ([`TgvInput::FieldPpm`](crate::inversion::TgvInput::FieldPpm),
    ///   expressed as phase at [`TgvParams::te`](crate::inversion::TgvParams::te)) and a single
    ///   echo from its wrapped phase
    ///   ([`TgvInput::WrappedPhase`](crate::inversion::TgvInput::WrappedPhase)). Either way it
    ///   does its own background removal.
    ///
    /// The other total-field methods are TFI (a total-field method by definition: it inverts
    /// the field over the whole FOV under a preconditioner), QSMART
    /// ([`run_qsmart`](super::run_qsmart), whose two SDF stages are its background removal),
    /// AutoQSM and NeXtQSM (networks with their own background removal). iQSM and iQSM+
    /// ([`run_iqsm`](super::run_iqsm), [`run_iqsm_plus`](super::run_iqsm_plus)) take wrapped
    /// phase. Every other method, including WH-QSM (which models only a *residual* harmonic
    /// field) and LSQR (a residual-field term), takes the local field.
    ///
    /// **MEDI** takes the local field with every option: plain MEDI, MEDI-SMV
    /// ([`MediParams::smv`]) and MEDI-mSMV ([`MediParams::msmv`]). That is how the MEDI authors
    /// run it. MEDI toolbox `README.m` runs `RDF = PDF(iFreq, N_std, Mask, ...)` and then
    /// `MEDI_L1('lambda',1000,'lambda_CSF',100,'merit','smv',5)` on `RDF`, which its naming
    /// convention defines as the local field. `MEDI_L1` reads `iFreq` but never uses it. The
    /// mSMV paper (Roberts et al. 2024, Eqs. 4 and 13) defines MEDI-SMV as the SMV high-pass of
    /// the *local* field after PDF, and SEPIA passes MEDI its local field. The SMV step removes
    /// the residual background that a background removal leaves near the brain edge. It is not
    /// a background removal itself. On the total field, MEDI-SMV is a different pipeline. With
    /// the default mask shrinking it gives nearly the same χ, but without shrinking it fails
    /// (see the MEDI module docs). The authors' pipeline uses PDF for the background removal
    /// ([`reference_bg_removal`](Self::reference_bg_removal)).
    pub fn input(&self, n_echoes: usize) -> InversionInput {
        use InversionAlgorithm as A;
        match self.algorithm {
            A::Tgv if n_echoes > 1 => InversionInput::TotalField,
            A::Tgv | A::Iqsm | A::IqsmPlus => InversionInput::WrappedPhase,
            A::Tfi | A::Qsmart | A::Autoqsm | A::Nextqsm => InversionInput::TotalField,
            A::Medi
            | A::Tkd
            | A::Tsvd
            | A::Tikhonov
            | A::Tv
            | A::Rts
            | A::Nltv
            | A::Ilsqr
            | A::Star
            | A::Ndi
            | A::Fansi
            | A::FansiTgv
            | A::L1qsm
            | A::Whqsm
            | A::Hdqsm
            | A::AmpPe
            | A::Lsqr
            | A::Xqsm
            | A::Qsmnet
            | A::QsmnetPlus
            | A::Qsmnetme
            | A::Qsmgan
            | A::Ir2qsm
            | A::Lpcnn
            | A::ModlQsm => InversionInput::LocalField,
        }
    }

    /// Whether HEIDI's cone fill runs on the method's result after the inversion, rather than
    /// inside it: [`Self::apply_heidi`] with any seed but LSQR, whose reference recipe
    /// ([`crate::inversion::heidi()`]) [`run_dipole_inversion`](super::run_dipole_inversion) runs as
    /// one step. [`run_dipole_inversion`](super::run_dipole_inversion) applies it either way. A
    /// host that combines several inversions (two-pass) instead runs them with `apply_heidi` off
    /// and fills the combined map once with [`run_heidi_cone_fill`](super::run_heidi_cone_fill),
    /// whatever the seed (an LSQR map is then filled as the method's masked result, as
    /// `Wrapper_QSM_HEIDI4all` fills any seed).
    pub fn cone_fill_after(&self) -> bool {
        self.apply_heidi && self.algorithm != InversionAlgorithm::Lsqr
    }

    /// The background removal the selected method's authors run in front of it, for a
    /// [`InversionInput::LocalField`] method whose authors' pipeline QSM.rs ports. Hosts can use
    /// it as the default background removal for that method.
    ///
    /// - MEDI (with or without SMV or mSMV): [`BgRemovalAlgorithm::Pdf`]. The MEDI toolbox's
    ///   `README.m` runs `PDF.m` (ported as [`BgRemovalAlgorithm::Pdf`], with the same
    ///   `Fit_ppm_complex` noise weighting) and gives `MEDI_L1` its result. The mSMV paper
    ///   (Roberts et al. 2024) also runs MEDI-SMV and MEDI-mSMV after PDF.
    ///
    /// `None` when no such pipeline is recorded for the method. It is then the host's choice.
    pub fn reference_bg_removal(&self) -> Option<BgRemovalAlgorithm> {
        match self.algorithm {
            InversionAlgorithm::Medi => Some(BgRemovalAlgorithm::Pdf),
            _ => None,
        }
    }
}

impl Default for InversionConfig {
    fn default() -> Self {
        Self {
            algorithm: InversionAlgorithm::Rts,
            tkd: TkdParams::default(),
            tsvd: TsvdParams::default(),
            tikhonov: TikhonovParams::default(),
            tv: TvParams::default(),
            rts: RtsParams::default(),
            nltv: NltvParams::default(),
            medi: MediParams::default(),
            tfi: TfiParams::default(),
            ilsqr: IlsqrParams::default(),
            star: StarParams::default(),
            tgv: TgvParams::default(),
            qsmart: QsmartParams::default(),
            ndi: NdiParams::default(),
            fansi: FansiParams::default(),
            l1qsm: L1QsmParams::default(),
            whqsm: WhQsmParams::default(),
            hdqsm: HdQsmParams::default(),
            amp_pe: AmpPeParams::default(),
            lsqr: LsqrQsmParams::default(),
            apply_heidi: false,
            heidi: HeidiParams::default(),
            tile: None,
            isotropic: Default::default(),
            b0_aligned: Default::default(),
        }
    }
}

/// Susceptibility source-separation algorithm (χ+ / χ−).
#[cfg_attr(feature = "introspection", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SeparationAlgorithm {
    /// Shin 2021 projected-CG, QSM-initialized (local field + R2' + magnitude + QSM).
    ChiSepIlsqr,
    /// MEDI-based Gauss-Newton (local field + R2' + magnitude).
    ChiSepMedi,
    /// Closed-form from a QSM + R2* (Dimov 2022; R2* fit from magnitude if absent).
    R2starQsm,
    /// Wavelet-L1 proximal-gradient from a QSM + R2' (Fang 2023).
    WaveSep,
    /// Signal-domain per-voxel fit from a QSM + multi-echo magnitude (Chen 2021).
    Decompose,
    /// Hollow-cylinder fit from a QSM + R2' + multi-echo magnitude (Wharton & Bowtell).
    HcChisep,
    /// SUSEP-Net deep-learning separation from QSM + R2' + local field (requires
    /// the `onnx` feature and the `susep-net` weights; see [`crate::models`]).
    SusepNet,
    /// χ-sepnet (SNU-LIST) deep-learning separation from local field + QSM + R2'
    /// (requires the `onnx` feature and the `chi-sepnet` weights; see [`crate::models`]).
    ChiSepNet,
}

impl BgRemovalAlgorithm {
    /// How this method behaves when B0 is not along voxel `+z`.
    ///
    /// Only PDF projects onto dipole fields and therefore needs the direction; every other
    /// method here is harmonic/SMV-based and is direction-independent. BFRnet is a network, but
    /// background removal has no dipole orientation to get wrong in the way inversion does — it
    /// separates harmonic from non-harmonic content, so it is treated as direction-independent.
    pub fn orientation_support(&self) -> OrientationSupport {
        match self {
            BgRemovalAlgorithm::Pdf => OrientationSupport::Arbitrary,
            BgRemovalAlgorithm::Vsharp
            | BgRemovalAlgorithm::Lbv
            | BgRemovalAlgorithm::Ismv
            | BgRemovalAlgorithm::Sharp
            | BgRemovalAlgorithm::Resharp
            | BgRemovalAlgorithm::Harperella
            | BgRemovalAlgorithm::Iharperella
            | BgRemovalAlgorithm::Bfrnet => OrientationSupport::NotApplicable,
        }
    }
}

impl InversionAlgorithm {
    /// How this method behaves when B0 is not along voxel `+z`.
    ///
    /// Every classical inversion builds its dipole kernel from the supplied direction, directly
    /// or through the shared ADMM/FANSI spectral setup, so all of them handle oblique data on
    /// the acquired grid. The deep-learning methods take no direction for their learned part;
    /// those the B0-aligned resampling covers depend on `b0_aligned`
    /// ([`OrientationSupport::B0Aligned`] with `Rotate`). AutoQSM is not covered and needs axial
    /// data. LPCNN and iQSM+ take the B0 direction and run on the scan's grid while B0 is
    /// closest to its third axis ([`OrientationSupport::ArbitraryWhileClosestToZ`],
    /// [`crate::utils::b0_aligned`]). Hosts with a configuration ask
    /// [`InversionConfig::orientation_support`].
    pub fn orientation_support(&self, b0_aligned: crate::utils::B0AlignedResampling) -> OrientationSupport {
        match self {
            InversionAlgorithm::Tkd
            | InversionAlgorithm::Tsvd
            | InversionAlgorithm::Tikhonov
            | InversionAlgorithm::Tv
            | InversionAlgorithm::Rts
            | InversionAlgorithm::Nltv
            | InversionAlgorithm::Medi
            | InversionAlgorithm::Tfi
            | InversionAlgorithm::Ilsqr
            | InversionAlgorithm::Star
            | InversionAlgorithm::Tgv
            | InversionAlgorithm::Qsmart
            | InversionAlgorithm::Ndi
            | InversionAlgorithm::Fansi
            | InversionAlgorithm::FansiTgv
            | InversionAlgorithm::L1qsm
            | InversionAlgorithm::Whqsm
            | InversionAlgorithm::Hdqsm
            | InversionAlgorithm::AmpPe
            | InversionAlgorithm::Lsqr
            // QSMnetME's route rotates the field into its training frame (B0 along z) itself.
            | InversionAlgorithm::Qsmnetme => OrientationSupport::Arbitrary,
            InversionAlgorithm::Xqsm
            | InversionAlgorithm::Qsmnet
            | InversionAlgorithm::QsmnetPlus
            | InversionAlgorithm::Qsmgan
            | InversionAlgorithm::Ir2qsm
            | InversionAlgorithm::ModlQsm
            | InversionAlgorithm::Nextqsm
            | InversionAlgorithm::Iqsm => OrientationSupport::b0_blind_network(b0_aligned),
            InversionAlgorithm::Autoqsm => OrientationSupport::AxialOnly,
            // Measured on the scan's grid up to 30° from z (`crate::inversion::lpcnn` and
            // `iqsm_plus`, "On a tilted scan").
            InversionAlgorithm::Lpcnn | InversionAlgorithm::IqsmPlus => OrientationSupport::ArbitraryWhileClosestToZ,
        }
    }
}

impl SeparationAlgorithm {
    /// How this method behaves when B0 is not along voxel `+z`.
    ///
    /// The model-based separations carry the direction through their field terms. The rest
    /// either consume an already-reconstructed χ map and R2\* (so orientation was settled
    /// upstream) or are networks trained on axial data.
    pub fn orientation_support(&self) -> OrientationSupport {
        match self {
            SeparationAlgorithm::ChiSepIlsqr | SeparationAlgorithm::ChiSepMedi => {
                OrientationSupport::Arbitrary
            }
            SeparationAlgorithm::R2starQsm
            | SeparationAlgorithm::WaveSep
            | SeparationAlgorithm::Decompose
            | SeparationAlgorithm::HcChisep => OrientationSupport::NotApplicable,
            // χ-sepnet's default route (ChiSepNetRoute::Toolbox) rotates its inputs into the
            // training frame itself, as the authors' toolbox does; the Native route expects
            // B0 along z, which is the caller's to arrange.
            SeparationAlgorithm::ChiSepNet => OrientationSupport::Arbitrary,
            SeparationAlgorithm::SusepNet => OrientationSupport::AxialOnly,
        }
    }
}

// ─── Deep-learning model-registry mapping ───
//
// These map each stage enum's deep-learning variants to their [`crate::models`]
// registry id. Exhaustive matches: adding a variant forces a decision here, and the
// `registry_models_are_pipeline_wired` test asserts every registry model of a pipeline
// stage is claimed by some variant — so a model added to the registry but not wired
// into an enum fails the build's tests (registry↔pipeline drift guard).

impl BgRemovalAlgorithm {
    /// Model-registry id for deep-learning variants, else `None` (classical methods).
    pub fn dl_model_id(self) -> Option<&'static str> {
        match self {
            Self::Bfrnet => Some("bfrnet"),
            Self::Vsharp | Self::Pdf | Self::Lbv | Self::Ismv | Self::Sharp
            | Self::Resharp | Self::Harperella | Self::Iharperella => None,
        }
    }
    /// Every variant, for exhaustiveness in tests/tools.
    pub const VARIANTS: &'static [Self] = &[
        Self::Vsharp, Self::Pdf, Self::Lbv, Self::Ismv, Self::Sharp,
        Self::Resharp, Self::Harperella, Self::Iharperella, Self::Bfrnet,
    ];
}

impl InversionAlgorithm {
    /// Model-registry id for deep-learning variants, else `None` (classical methods).
    pub fn dl_model_id(self) -> Option<&'static str> {
        match self {
            Self::Xqsm => Some("xqsm"),
            Self::Qsmnet => Some("qsmnet"),
            Self::QsmnetPlus => Some("qsmnet-plus"),
            Self::Qsmnetme => Some("qsmnetme"),
            Self::Autoqsm => Some("autoqsm"),
            Self::Qsmgan => Some("qsmgan"),
            Self::Ir2qsm => Some("ir2qsm"),
            Self::Lpcnn => Some("lpcnn"),
            Self::ModlQsm => Some("modl-qsm"),
            Self::Nextqsm => Some("nextqsm"),
            Self::Iqsm => Some("iqsm"),
            Self::IqsmPlus => Some("iqsm-plus"),
            Self::Tkd | Self::Tsvd | Self::Tikhonov | Self::Tv | Self::Rts | Self::Nltv
            | Self::Medi | Self::Tfi | Self::Ilsqr | Self::Star | Self::Tgv | Self::Qsmart | Self::Ndi
            | Self::Fansi | Self::FansiTgv | Self::L1qsm | Self::Whqsm | Self::Hdqsm
            | Self::AmpPe | Self::Lsqr => None,
        }
    }
    pub const VARIANTS: &'static [Self] = &[
        Self::Tkd, Self::Tsvd, Self::Tikhonov, Self::Tv, Self::Rts, Self::Nltv, Self::Medi,
        Self::Tfi, Self::Ilsqr, Self::Star, Self::Tgv, Self::Qsmart, Self::Ndi, Self::Fansi, Self::FansiTgv,
        Self::L1qsm, Self::Whqsm, Self::Hdqsm, Self::AmpPe, Self::Lsqr,
        Self::Xqsm, Self::Qsmnet,
        Self::QsmnetPlus, Self::Qsmnetme, Self::Autoqsm, Self::Qsmgan, Self::Ir2qsm, Self::Lpcnn, Self::ModlQsm,
        Self::Nextqsm, Self::Iqsm, Self::IqsmPlus,
    ];
}

impl SeparationAlgorithm {
    /// Model-registry id for deep-learning variants, else `None` (classical methods).
    pub fn dl_model_id(self) -> Option<&'static str> {
        match self {
            Self::SusepNet => Some("susep-net"),
            Self::ChiSepNet => Some("chi-sepnet"),
            Self::ChiSepIlsqr | Self::ChiSepMedi | Self::R2starQsm | Self::WaveSep
            | Self::Decompose | Self::HcChisep => None,
        }
    }
    pub const VARIANTS: &'static [Self] = &[
        Self::ChiSepIlsqr, Self::ChiSepMedi, Self::R2starQsm, Self::WaveSep,
        Self::Decompose, Self::HcChisep, Self::SusepNet, Self::ChiSepNet,
    ];
}

// ─── Stable choice ids ───
//
// Each selection enum names its variants by a stable kebab-case id, used by the pipeline rules
// ([`super::rules`]) to name a choice in data and JSON. They are the names QSMxT's config uses for
// the same choices, so a host's mapping is the identity wherever the two agree.

impl UnwrappingAlgorithm {
    /// Stable id (`"romeo"`, `"laplacian"`, `"prelude"`, `"medi-region-growing"`).
    pub fn id(self) -> &'static str {
        match self {
            Self::Romeo => "romeo",
            Self::Laplacian => "laplacian",
            Self::Prelude => "prelude",
            Self::MediRegionGrowing => "medi-region-growing",
        }
    }
}

impl B0EstimationMethod {
    /// Stable id of the method (its settings are not part of it).
    pub fn id(&self) -> &'static str {
        match self {
            Self::WeightedAvg { .. } => "weighted-avg",
            Self::LinearFit(_) => "linear-fit",
            Self::RobustFit(_) => "robust-fit",
            Self::ComplexFit(_) => "complex-fit",
            Self::QsmartEchofit { .. } => "qsmart-echofit",
        }
    }
}

impl MaskOp {
    /// Stable id of the operation (its parameters are not part of it).
    pub fn id(&self) -> &'static str {
        match self {
            Self::Threshold { .. } => "threshold",
            Self::Bet(_) => "bet",
            Self::Erode { .. } => "erode",
            Self::Dilate { .. } => "dilate",
            Self::Close { .. } => "close",
            Self::MinIntensity { .. } => "min-intensity",
            Self::Majority => "majority",
            Self::FillHoles { .. } => "fill-holes",
            Self::LargestComponent => "largest-component",
            Self::Imfill => "imfill",
            Self::GaussianSmooth { .. } => "gaussian-smooth",
            Self::SignalErode(_) => "signal-erode",
            Self::HdBet(_) => "hd-bet",
            Self::Rs2Net(_) => "rs2-net",
            Self::MindGrab(_) => "mindgrab",
        }
    }
}

impl BgRemovalAlgorithm {
    /// Stable id (`"vsharp"`, `"pdf"`, …).
    pub fn id(self) -> &'static str {
        match self {
            Self::Vsharp => "vsharp",
            Self::Pdf => "pdf",
            Self::Lbv => "lbv",
            Self::Ismv => "ismv",
            Self::Sharp => "sharp",
            Self::Resharp => "resharp",
            Self::Harperella => "harperella",
            Self::Iharperella => "iharperella",
            Self::Bfrnet => "bfrnet",
        }
    }
}

impl InversionAlgorithm {
    /// Stable id (`"rts"`, `"medi"`, `"fansi-tgv"`, …).
    pub fn id(self) -> &'static str {
        match self {
            Self::Tkd => "tkd",
            Self::Tsvd => "tsvd",
            Self::Tikhonov => "tikhonov",
            Self::Tv => "tv",
            Self::Rts => "rts",
            Self::Nltv => "nltv",
            Self::Medi => "medi",
            Self::Tfi => "tfi",
            Self::Ilsqr => "ilsqr",
            Self::Star => "star",
            Self::Tgv => "tgv",
            Self::Qsmart => "qsmart",
            Self::Ndi => "ndi",
            Self::Fansi => "fansi",
            Self::FansiTgv => "fansi-tgv",
            Self::L1qsm => "l1qsm",
            Self::Whqsm => "whqsm",
            Self::Hdqsm => "hdqsm",
            Self::AmpPe => "amp-pe",
            Self::Lsqr => "lsqr",
            Self::Xqsm => "xqsm",
            Self::Qsmnet => "qsmnet",
            Self::QsmnetPlus => "qsmnet-plus",
            Self::Qsmnetme => "qsmnetme",
            Self::Autoqsm => "autoqsm",
            Self::Qsmgan => "qsmgan",
            Self::Ir2qsm => "ir2qsm",
            Self::Lpcnn => "lpcnn",
            Self::ModlQsm => "modl-qsm",
            Self::Nextqsm => "nextqsm",
            Self::Iqsm => "iqsm",
            Self::IqsmPlus => "iqsm-plus",
        }
    }
}

impl SeparationAlgorithm {
    /// Stable id (`"chi-sep-ilsqr"`, `"decompose"`, …).
    pub fn id(self) -> &'static str {
        match self {
            Self::ChiSepIlsqr => "chi-sep-ilsqr",
            Self::ChiSepMedi => "chi-sep-medi",
            Self::R2starQsm => "r2star-qsm",
            Self::WaveSep => "wavesep",
            Self::Decompose => "decompose",
            Self::HcChisep => "hc-chisep",
            Self::SusepNet => "susep-net",
            Self::ChiSepNet => "chi-sepnet",
        }
    }
}

/// Configuration for the χ-separation stage.
#[derive(Clone, Debug)]
pub struct SeparationConfig {
    pub algorithm: SeparationAlgorithm,
    /// `cf` on the chi-sep params is overridden from scan metadata by the dispatcher.
    pub chi_sep_ilsqr: ChiSepIlsqrParams,
    pub chi_sep_medi: ChiSepMediParams,
    /// `b0` overridden from scan metadata by the dispatcher.
    pub r2star_qsm: R2starQsmParams,
    pub wavesep: WaveSepParams,
    /// `b0` overridden from scan metadata by the dispatcher.
    pub decompose: DecomposeParams,
    /// `b0` overridden from scan metadata; `se_echo_times` supplies the SE echoes.
    pub hc_chisep: HcChisepParams,
    /// χ-sepnet sliding-window patch (default: the authors' 192×192×128).
    pub chi_sepnet: ChiSepNetParams,
    /// SUSEP-Net whole volume (default) or sliding-window patch.
    pub susep_net: SusepNetParams,
}

impl Default for SeparationConfig {
    fn default() -> Self {
        Self {
            algorithm: SeparationAlgorithm::ChiSepIlsqr,
            chi_sep_ilsqr: ChiSepIlsqrParams::default(),
            chi_sep_medi: ChiSepMediParams::default(),
            r2star_qsm: R2starQsmParams::default(),
            wavesep: WaveSepParams::default(),
            decompose: DecomposeParams::default(),
            hc_chisep: HcChisepParams::default(),
            chi_sepnet: ChiSepNetParams::default(),
            susep_net: SusepNetParams::default(),
        }
    }
}

// =========================================================================
// Top-level pipeline config
// =========================================================================

/// Complete QSM pipeline configuration.
///
/// Contains all per-stage configs. Consumers call individual stage functions
/// (e.g. `run_field_mapping`, `run_bg_removal`) passing the relevant section.
/// Masking config is used when the consumer needs to generate a mask.
#[derive(Clone, Debug)]
pub struct QsmPipelineConfig {
    pub masking: MaskingConfig,
    pub field_mapping: FieldMappingConfig,
    pub bg_removal: BgRemovalConfig,
    pub inversion: InversionConfig,
    pub reference: QsmReference,
    /// The region a [`QsmReference::Region`] reference is measured on (default
    /// [`ReferenceRegion::Other`]); only with that reference.
    pub reference_region: ReferenceRegion,
    /// The statistic of the region a [`QsmReference::Region`] reference subtracts (default
    /// [`RegionStatistic::Mean`]); only with that reference.
    pub reference_statistic: RegionStatistic,
    /// The radius, in mm, of the sphere a [`QsmReference::Region`] reference's region is eroded by
    /// before its statistic is measured ([`erode_sphere_mm`](crate::utils::erode_sphere_mm), FSL's
    /// `-kernel sphere r -ero`); default 0, no erosion. UK Biobank erodes its ventricle mask by
    /// 1 mm (`bb_QSM_IDPs` l. 56-59, pipeline v1.5; rule `ukb.reference-erosion`). Only with
    /// that reference.
    pub reference_erosion_mm: f64,
    /// Reconstruct a QSM for each echo instead of one from the echo-combined field (see
    /// [`super::per_echo`]): each echo's phase is unwrapped and divided by its own echo time
    /// ([`super::per_echo::run_field_mapping_per_echo`]), and background removal, inversion and
    /// referencing run on that echo's field with its own echo time ([`ScanMetadata::echo`]). The
    /// echo combination ([`FieldMappingConfig::b0_estimation`]), phase-offset removal and bipolar
    /// correction then do not run. Default `false`: one QSM from the combined field.
    pub qsm_per_echo: bool,
    /// Taper ratio of the SNU χ-separation toolbox's k-space Tukey window
    /// ([`crate::utils::tukey_window`]), which the host applies to every echo's magnitude and
    /// phase on the acquired grid before anything else reads them
    /// ([`tukey_window_mag_phase`](crate::utils::tukey_window::tukey_window_mag_phase)). The
    /// toolbox uses 0.4 for Siemens and GE and 0 for Philips, before all three of its χ-separation
    /// methods (the authors' setting: rules `chi-sep.tukey-*` and `chi-sepnet.tukey-*`). Default
    /// 0: no windowing.
    pub tukey_window: f64,
}

impl Default for QsmPipelineConfig {
    fn default() -> Self {
        Self {
            masking: MaskingConfig::default(),
            field_mapping: FieldMappingConfig::default(),
            bg_removal: BgRemovalConfig::default(),
            inversion: InversionConfig::default(),
            reference: QsmReference::Mean,
            reference_region: ReferenceRegion::Other,
            reference_statistic: RegionStatistic::Mean,
            reference_erosion_mm: 0.0,
            qsm_per_echo: false,
            tukey_window: 0.0,
        }
    }
}

// =========================================================================
// Scan metadata and stage result types
// =========================================================================

/// Metadata about the scan
#[derive(Clone, Debug)]
pub struct ScanMetadata {
    /// Volume dimensions (nx, ny, nz)
    pub dims: (usize, usize, usize),
    /// Voxel size in mm (vsx, vsy, vsz)
    pub voxel_size: (f64, f64, f64),
    /// Echo times in seconds
    pub echo_times: Vec<f64>,
    /// Main field strength in Tesla
    pub field_strength: f64,
    /// B0 direction as unit vector in voxel coordinates
    pub b0_direction: (f64, f64, f64),
    /// Slice thickness and slice axis, when the acquisition recorded them.
    ///
    /// `voxel_size` along the slice axis is the slice-to-slice *pitch*; this supplies the
    /// thickness, and the two together say whether the sampled volume has holes in it. A 2D
    /// multi-slice acquisition often leaves a gap, and a gapped volume cannot be reconstructed
    /// at all — the FFT dipole and spherical-mean kernels are defined on a uniform grid, so on
    /// one with holes they compute a different convolution and produce a map that is wrong
    /// while still looking like a susceptibility map.
    ///
    /// `None` means the acquisition did not say. BIDS only *recommends* `SliceThickness`, so
    /// this is common, and a gap then cannot be detected by this crate or by anything else
    /// reading the NIfTI alone. The stages run anyway rather than refusing the vast majority of
    /// data that has no gap — so a host that can read the field should set it, and a host that
    /// cannot should tell its user that this check could not run. See
    /// [`Grid::require_contiguous_slices_if_known`](crate::Grid::require_contiguous_slices_if_known).
    pub slice_geometry: Option<crate::grid::SliceGeometry>,
    /// The image's voxel→world affine (row-major 4×4, as in a NIfTI sform/qform), when the host
    /// has one. Only the steps that need the anatomical orientation read it — currently
    /// [`MaskOp::MindGrab`], which errors without it; everything else works in voxel space.
    pub affine: Option<[f64; 16]>,
}

impl ScanMetadata {
    /// Get a Grid from this metadata's dimensions and voxel sizes.
    #[inline]
    pub fn grid(&self) -> crate::Grid {
        crate::Grid {
            dims: self.dims,
            voxel_size: self.voxel_size,
        }
    }

    /// This scan's metadata for echo `e` alone (`echo_times = [echo_times[e]]`), for the stages
    /// of a per-echo reconstruction ([`QsmPipelineConfig::qsm_per_echo`]): each echo's field,
    /// local field and χ are computed at that echo's time. Panics if `e` is out of range.
    pub fn echo(&self, e: usize) -> ScanMetadata {
        ScanMetadata { echo_times: vec![self.echo_times[e]], ..self.clone() }
    }

    /// Refuse an acquisition whose slices are not contiguous.
    ///
    /// Every stage that convolves with a kernel defined on the voxel grid calls this first —
    /// background removal, dipole inversion, TGV, chi-separation. They call it unconditionally
    /// rather than per algorithm, because every one of those is three-dimensional: a complete
    /// background removal needs a 3D stage to have the mean value property at all, and the
    /// dipole kernel is inherently 3D, so there is no variant for which a gap is harmless.
    ///
    /// Phase unwrapping deliberately does **not** call this. A gap degrades 3D unwrapping too,
    /// but the remedy there is to unwrap in plane ([`crate::unwrap::unwrap_slicewise`]) rather
    /// than to refuse, and refusing would block the one path that handles the case.
    ///
    /// Returns [`PipelineError::InvalidInput`] carrying the measured thickness, pitch and gap.
    pub fn require_contiguous_slices(&self) -> Result<(), PipelineError> {
        self.grid()
            .require_contiguous_slices_if_known(self.slice_geometry)
            .map_err(|e| PipelineError::InvalidInput(e.to_string()))
    }
}

/// Results from field mapping stage
pub struct FieldMappingResult {
    /// B0 field map in ppm; 0 outside [`valid_mask`](Self::valid_mask) (inside `mask`).
    pub b0_field_ppm: Vec<f64>,
    /// Where the field is defined: the brain mask passed in, less the voxels where MCPC-3D-S's
    /// phase offset is undefined ([`PhaseOffsetRemoval::valid`](crate::utils::PhaseOffsetRemoval::valid))
    /// when phase-offset removal ran; the brain mask itself on every other path. The reference
    /// (MriResearchTools' `mcpc3ds` → ROMEO.jl → `calculateB0_unwrapped`) leaves the field NaN
    /// there, so later stages (background removal, inversion, referencing) must work in this mask,
    /// not in the brain mask.
    pub valid_mask: Vec<u8>,
    /// Phase offset map (if phase offset removal was used); 0 where it is undefined.
    pub phase_offset: Option<Vec<f64>>,
    /// What the robust fit found, when [`B0EstimationMethod::RobustFit`] combined the echoes;
    /// `None` for every other method.
    pub robust_fit: Option<RobustFitReport>,
    /// QSMART's reliability map `R_0` (1 = reliable), when [`B0EstimationMethod::QsmartEchofit`]
    /// combined the echoes; `None` for every other method. Pass it to
    /// [`run_qsmart`](crate::pipeline::run_qsmart).
    pub reliability: Option<Vec<u8>>,
    /// The blurred echo-fit residual [`reliability`](Self::reliability) was cut at, when
    /// [`B0EstimationMethod::QsmartEchofit`] combined the echoes: the percentile's value for
    /// [`QsmartFitThreshold::Percentile`](crate::utils::QsmartFitThreshold::Percentile), the
    /// value itself for a fixed threshold (`echofit.m` prints it as "Setting adaptive echo-fit
    /// threshold at %2.2f"). `None` for every other method.
    pub qsmart_fit_threshold: Option<f64>,
    /// Standard deviation of `b0_field_ppm` per voxel, in ppm, for the methods that estimate it:
    /// [`B0EstimationMethod::ComplexFit`] (`Fit_ppm_complex.m`'s `dp1`, MEDI's `N_std`, which
    /// MEDI passes to PDF and MEDI_L1). `None` for every other method.
    pub field_noise_ppm: Option<Vec<f64>>,
    /// MEDI's complex fit itself, when [`B0EstimationMethod::ComplexFit`] made the field map:
    /// [`fit_ppm_complex_any_spacing`](crate::utils::fit_ppm_complex_any_spacing)'s result (or
    /// the bipolar fit's), before spatial unwrapping.
    /// Its [`field`](crate::utils::FitPpmComplexResult::field) is MEDI's `iFreq_raw` (phase per
    /// echo spacing, radians, wrapped) and its [`noise`](crate::utils::FitPpmComplexResult::noise)
    /// MEDI's `N_std` (radians per echo spacing), so a caller that wants them need not run the fit
    /// again. `None` for every other method.
    pub complex_fit: Option<crate::utils::FitPpmComplexResult>,
}

/// Per-echo evidence from [`B0EstimationMethod::RobustFit`]: which echoes the fit stopped
/// trusting, and where. Diagnostics only; the field map has already been computed with these
/// weights and nothing here drops an echo.
#[derive(Clone, Debug)]
pub struct RobustFitReport {
    /// Per-echo summary, including [`EchoQuality::flagged`] (the echoes that are out of line
    /// with the rest) and [`EchoQuality::voxels_examined`] (check it before trusting a clean
    /// report).
    pub quality: EchoQuality,
    /// Final robust weight per echo per voxel, on `[0, 1]`, before the magnitude is multiplied
    /// in: `robust_weights[echo][voxel]`, same voxel order as the input. `1.0` where the loss
    /// never fired, including
    /// everywhere outside the mask, which is never examined.
    pub robust_weights: Vec<Vec<f64>>,
}

/// Results from background removal stage
pub struct BgRemovalResult {
    /// Local field in ppm
    pub local_field_ppm: Vec<f64>,
    /// Eroded mask
    pub eroded_mask: Vec<u8>,
}

/// Pipeline error type
#[derive(Debug)]
pub enum PipelineError {
    /// Invalid configuration
    InvalidConfig(String),
    /// Invalid input data
    InvalidInput(String),
    /// Algorithm failure
    AlgorithmError(String),
    /// Dimension mismatch
    DimensionMismatch { expected: usize, got: usize },
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid config: {}", msg),
            Self::InvalidInput(msg) => write!(f, "invalid input: {}", msg),
            Self::AlgorithmError(msg) => write!(f, "algorithm error: {}", msg),
            Self::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {}, got {}", expected, got)
            }
        }
    }
}

impl std::error::Error for PipelineError {}

impl From<crate::error::InputError> for PipelineError {
    fn from(e: crate::error::InputError) -> Self {
        Self::InvalidInput(e.0)
    }
}

#[cfg(test)]
mod orientation_tests {
    use super::*;
    use crate::utils::B0AlignedResampling;

    /// B0 tilted 30° from the third axis towards the second, as on an oblique axial slab.
    const TILTED: (f64, f64, f64) = (0.0, 0.5, 0.866_025_403_784_438_6);

    /// Every classical inversion builds its kernel from the supplied direction, so it must claim
    /// Arbitrary. If a new one is added without wiring bdir through, this is where it shows up.
    /// QSMnetME rotates into its training frame itself.
    #[test]
    fn classical_inversions_take_a_direction() {
        for a in [
            InversionAlgorithm::Tkd, InversionAlgorithm::Tsvd, InversionAlgorithm::Tikhonov,
            InversionAlgorithm::Tv, InversionAlgorithm::Rts, InversionAlgorithm::Nltv,
            InversionAlgorithm::Medi, InversionAlgorithm::Tfi, InversionAlgorithm::Ilsqr,
            InversionAlgorithm::Star, InversionAlgorithm::Tgv, InversionAlgorithm::Qsmart, InversionAlgorithm::Ndi,
            InversionAlgorithm::Fansi, InversionAlgorithm::FansiTgv, InversionAlgorithm::L1qsm,
            InversionAlgorithm::Whqsm, InversionAlgorithm::Hdqsm, InversionAlgorithm::AmpPe,
            InversionAlgorithm::Lsqr, InversionAlgorithm::Qsmnetme,
        ] {
            for r in [B0AlignedResampling::Rotate, B0AlignedResampling::Off] {
                assert_eq!(a.orientation_support(r), OrientationSupport::Arbitrary, "{a:?}");
                assert!(!a.orientation_support(r).requires_axial(TILTED), "{a:?}");
            }
        }
    }

    /// The networks the B0-aligned resampling covers take the scan's grid with `Rotate` (the
    /// default) and need axial data with `Off`; the configuration's query follows its
    /// `b0_aligned`. iQFM, run on its own, the same.
    #[test]
    fn b0_aligned_networks_take_the_scan_grid_unless_off() {
        use crate::utils::B0AlignedResampling as R;
        for a in [
            InversionAlgorithm::Xqsm, InversionAlgorithm::Qsmnet, InversionAlgorithm::QsmnetPlus,
            InversionAlgorithm::Qsmgan, InversionAlgorithm::Ir2qsm, InversionAlgorithm::ModlQsm,
            InversionAlgorithm::Nextqsm, InversionAlgorithm::Iqsm,
        ] {
            let config = InversionConfig { algorithm: a, ..Default::default() };
            assert_eq!(config.orientation_support(), OrientationSupport::B0Aligned, "{a:?}");
            assert!(!config.orientation_support().requires_axial(TILTED), "{a:?}");
            let off = InversionConfig { b0_aligned: R::Off, ..config };
            assert_eq!(off.orientation_support(), OrientationSupport::AxialOnly, "{a:?}");
            assert!(off.orientation_support().requires_axial(TILTED), "{a:?}");
        }
        assert_eq!(iqfm_orientation_support(R::Rotate), OrientationSupport::B0Aligned);
        assert_eq!(iqfm_orientation_support(R::Off), OrientationSupport::AxialOnly);
    }

    /// AutoQSM, which the B0-aligned resampling leaves out and which takes no B0 direction, needs
    /// axial data either way.
    #[test]
    fn autoqsm_needs_axial_data() {
        let a = InversionAlgorithm::Autoqsm;
        for r in [B0AlignedResampling::Rotate, B0AlignedResampling::Off] {
            assert_eq!(a.orientation_support(r), OrientationSupport::AxialOnly);
            assert!(a.orientation_support(r).requires_axial(TILTED));
        }
        let config = InversionConfig { algorithm: a, ..Default::default() };
        assert!(config.orientation_support().requires_axial(TILTED));
    }

    /// LPCNN and iQSM+ run on the scan's grid while B0 is closest to its third axis (measured to
    /// 30° from it) and need axial data when B0 is closest to the first or second axis (sagittal or
    /// coronal slices, not measured), whatever `b0_aligned` says.
    #[test]
    fn lpcnn_and_iqsm_plus_take_the_scan_grid_while_b0_is_closest_to_z() {
        let (s30, c30) = (0.5, 0.866_025_403_784_438_6);
        let scan_grid = [
            (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
            (0.0, s30, c30), (0.0, -s30, -c30), // 30° from z towards y
            (s30, 0.0, c30), (-s30, 0.0, c30),  // 30° from z towards x
            (0.0, 0.707, 0.707), (0.707, 0.0, 0.707), // 45°: a tie stays (the authors' `>`)
            (-0.35, -0.18, 0.92), // a tilted in-vivo direction in the iQSM+ README, Fig. 2
        ];
        let axial = [
            (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), // along x: sagittal
            (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), // along y: coronal
            (0.0, c30, s30), (0.0, -c30, s30), // 60° from z towards y
            (c30, 0.0, s30), (c30, 0.0, -s30), // 60° from z towards x
            (0.6, 0.6, 0.53),
        ];
        for a in [InversionAlgorithm::Lpcnn, InversionAlgorithm::IqsmPlus] {
            for r in [B0AlignedResampling::Rotate, B0AlignedResampling::Off] {
                let support = a.orientation_support(r);
                assert_eq!(support, OrientationSupport::ArbitraryWhileClosestToZ, "{a:?}");
                for d in scan_grid {
                    assert!(!support.requires_axial(d), "{a:?} {d:?}");
                }
                for d in axial {
                    assert!(support.requires_axial(d), "{a:?} {d:?}");
                }
            }
            let config = InversionConfig { algorithm: a, ..Default::default() };
            assert!(!config.orientation_support().requires_axial(TILTED), "{a:?}");
            assert!(config.orientation_support().requires_axial((1.0, 0.0, 0.0)), "{a:?}");
        }
    }

    /// SMV-family background removal is harmonic and rotation-invariant; only PDF cares.
    #[test]
    fn background_removal_is_direction_independent_except_pdf() {
        assert_eq!(BgRemovalAlgorithm::Pdf.orientation_support(), OrientationSupport::Arbitrary);
        for a in [
            BgRemovalAlgorithm::Vsharp, BgRemovalAlgorithm::Sharp, BgRemovalAlgorithm::Resharp,
            BgRemovalAlgorithm::Ismv, BgRemovalAlgorithm::Lbv, BgRemovalAlgorithm::Harperella,
            BgRemovalAlgorithm::Iharperella, BgRemovalAlgorithm::Bfrnet,
        ] {
            assert_eq!(a.orientation_support(), OrientationSupport::NotApplicable, "{a:?}");
            assert!(!a.orientation_support().requires_axial(TILTED), "{a:?}");
        }
    }

    /// No background removal or separation method should ever force a resample on its own.
    #[test]
    fn only_learned_methods_force_a_resample() {
        for a in [SeparationAlgorithm::ChiSepIlsqr, SeparationAlgorithm::ChiSepMedi, SeparationAlgorithm::ChiSepNet] {
            assert_eq!(a.orientation_support(), OrientationSupport::Arbitrary, "{a:?}");
        }
        assert!(SeparationAlgorithm::SusepNet.orientation_support().requires_axial(TILTED));
        for a in [
            SeparationAlgorithm::R2starQsm, SeparationAlgorithm::WaveSep,
            SeparationAlgorithm::Decompose, SeparationAlgorithm::HcChisep,
        ] {
            assert!(!a.orientation_support().requires_axial(TILTED), "{a:?}");
        }
    }
}

#[cfg(test)]
mod inversion_input_tests {
    use super::*;

    fn input(algorithm: InversionAlgorithm, smv: bool, n_echoes: usize) -> InversionInput {
        let mut c = InversionConfig { algorithm, ..Default::default() };
        c.medi.smv = smv;
        c.input(n_echoes)
    }

    /// Every variant, spelled out, so a new algorithm cannot be added without deciding its input.
    #[test]
    fn every_inversion_declares_its_input() {
        use InversionAlgorithm as A;
        use InversionInput::*;
        let expected: &[(A, InversionInput)] = &[
            (A::Tkd, LocalField), (A::Tsvd, LocalField), (A::Tikhonov, LocalField),
            (A::Tv, LocalField), (A::Rts, LocalField), (A::Nltv, LocalField),
            (A::Tfi, TotalField), (A::Ilsqr, LocalField), (A::Star, LocalField), (A::Qsmart, TotalField),
            (A::Ndi, LocalField), (A::Fansi, LocalField), (A::FansiTgv, LocalField),
            (A::L1qsm, LocalField), (A::Whqsm, LocalField), (A::Hdqsm, LocalField),
            (A::AmpPe, LocalField), (A::Lsqr, LocalField),
            (A::Xqsm, LocalField), (A::Qsmnet, LocalField), (A::QsmnetPlus, LocalField), (A::Qsmnetme, LocalField),
            (A::Autoqsm, TotalField), (A::Qsmgan, LocalField), (A::Ir2qsm, LocalField),
            (A::Lpcnn, LocalField), (A::ModlQsm, LocalField), (A::Nextqsm, TotalField),
            (A::Iqsm, WrappedPhase), (A::IqsmPlus, WrappedPhase), (A::Medi, LocalField),
        ];
        // TGV depends on more than the name; checked below.
        let special = [A::Tgv];
        for v in A::VARIANTS {
            if special.contains(v) {
                continue;
            }
            let (_, want) = expected.iter().find(|(a, _)| a == v)
                .unwrap_or_else(|| panic!("{v:?} is missing from this test"));
            for n_echoes in [1, 4] {
                for smv in [false, true] {
                    assert_eq!(input(*v, smv, n_echoes), *want, "{v:?}, {n_echoes} echoes, smv {smv}");
                }
            }
        }
        assert_eq!(expected.len() + special.len(), A::VARIANTS.len());
    }

    /// MEDI takes a background removal's local field with every SMV option, as the MEDI
    /// toolbox's README.m pipeline and the mSMV paper run it (#287).
    #[test]
    fn medi_takes_the_local_field_with_every_smv_option() {
        for smv in [true, false] {
            for shrink in [true, false] {
                for msmv in [None, Some(crate::inversion::MsmvParams::default())] {
                    let mut c = InversionConfig { algorithm: InversionAlgorithm::Medi, ..Default::default() };
                    c.medi.smv = smv;
                    c.medi.smv_shrink_mask = shrink;
                    c.medi.msmv = msmv;
                    for n in [1, 4] {
                        assert_eq!(c.input(n), InversionInput::LocalField);
                    }
                }
            }
        }
    }

    /// The MEDI toolbox's pipeline runs PDF before MEDI_L1.
    #[test]
    fn medi_reference_bg_removal_is_pdf() {
        let c = InversionConfig { algorithm: InversionAlgorithm::Medi, ..Default::default() };
        assert_eq!(c.reference_bg_removal(), Some(BgRemovalAlgorithm::Pdf));
        let c = InversionConfig { algorithm: InversionAlgorithm::Rts, ..Default::default() };
        assert_eq!(c.reference_bg_removal(), None);
    }

    #[test]
    fn tgv_takes_the_field_for_multi_echo_and_phase_for_one_echo() {
        assert_eq!(input(InversionAlgorithm::Tgv, true, 1), InversionInput::WrappedPhase);
        for n in [2, 4] {
            assert_eq!(input(InversionAlgorithm::Tgv, true, n), InversionInput::TotalField);
        }
    }

    #[test]
    fn routing_predicates() {
        assert!(InversionInput::LocalField.needs_bg_removal());
        assert!(!InversionInput::TotalField.needs_bg_removal());
        assert!(!InversionInput::WrappedPhase.needs_bg_removal());
        assert!(InversionInput::LocalField.needs_field_mapping());
        assert!(InversionInput::TotalField.needs_field_mapping());
        assert!(!InversionInput::WrappedPhase.needs_field_mapping());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{all_models, ModelStage};

    /// Registry↔pipeline drift guard: every deep-learning model whose `stage` maps to a
    /// pipeline stage enum must be claimed by some enum variant's `dl_model_id()`. A model
    /// added to the registry but not wired into an enum (so no pipeline consumer could
    /// select it) fails here. `PhaseToField` (iQFM) is intentionally exempt — it's exposed
    /// as the standalone `run_iqfm` field-preparation building block, not a stage enum.
    #[test]
    fn registry_models_are_pipeline_wired() {
        let inv: Vec<&str> = InversionAlgorithm::VARIANTS.iter().filter_map(|v| v.dl_model_id()).collect();
        let bfr: Vec<&str> = BgRemovalAlgorithm::VARIANTS.iter().filter_map(|v| v.dl_model_id()).collect();
        let sep: Vec<&str> = SeparationAlgorithm::VARIANTS.iter().filter_map(|v| v.dl_model_id()).collect();
        for m in all_models() {
            let (wired, enum_name) = match m.stage {
                ModelStage::BackgroundRemoval => (bfr.contains(&m.id), "BgRemovalAlgorithm"),
                ModelStage::DipoleInversion | ModelStage::SingleStep => (inv.contains(&m.id), "InversionAlgorithm"),
                ModelStage::ChiSeparation => (sep.contains(&m.id), "SeparationAlgorithm"),
                ModelStage::BrainExtraction => {
                    let ops = [
                        MaskOp::HdBet(Default::default()),
                        MaskOp::Rs2Net(Default::default()),
                        MaskOp::MindGrab(Default::default()),
                    ];
                    (ops.iter().any(|op| op.dl_model_id() == Some(m.id)), "MaskOp")
                }
                // iQFM: standalone run_iqfm, no stage enum.
                ModelStage::PhaseToField => continue,
                // SynthSeg: standalone segment::synthseg, an analysis step rather than a
                // reconstruction stage. Remove this arm if a segmentation stage is added.
                ModelStage::Segmentation => continue,
                // R2PRIMEnet: standalone relaxometry::r2primenet, an input-preparation step
                // that feeds the R2'-consuming separation methods rather than a stage of its own.
                ModelStage::R2PrimeGeneration => continue,
            };
            assert!(wired, "registry model '{}' (stage {:?}) has no {} variant — wire it or add a dl_model_id mapping", m.id, m.stage, enum_name);
        }
    }

    #[test]
    fn test_default_config() {
        let config = QsmPipelineConfig::default();
        assert_eq!(config.field_mapping.unwrapping_algorithm, UnwrappingAlgorithm::Romeo);
        assert_eq!(config.bg_removal.algorithm, BgRemovalAlgorithm::Vsharp);
        assert_eq!(config.inversion.algorithm, InversionAlgorithm::Rts);
        assert_eq!(config.reference, QsmReference::Mean);
        assert!(config.field_mapping.phase_offset_removal);
        assert!(!config.field_mapping.bipolar_correction);
    }

    #[test]
    fn test_default_masking_config() {
        let config = MaskingConfig::default();
        assert_eq!(config.sections.len(), 1);
        assert_eq!(config.sections[0].input, MaskingInput::PhaseQuality);
        assert_eq!(config.sections[0].refinements.len(), 3);
    }

    #[test]
    fn test_mask_section_all_ops() {
        let section = MaskSection {
            input: MaskingInput::Magnitude,
            generator: MaskOp::Threshold { method: MaskThresholdMethod::Otsu, value: None },
            refinements: vec![MaskOp::Erode { iterations: 1 }, MaskOp::Dilate { iterations: 2 }],
        };
        let ops = section.all_ops();
        assert_eq!(ops.len(), 3);
        assert!(matches!(ops[0], MaskOp::Threshold { .. }));
        assert!(matches!(ops[1], MaskOp::Erode { iterations: 1 }));
        assert!(matches!(ops[2], MaskOp::Dilate { iterations: 2 }));
    }
}

#[cfg(test)]
mod slice_gap_tests {
    use super::*;

    // What gates the slice-gap wiring, recorded so the sweep can be reconstructed. Each of
    // these was applied and confirmed to fail at least one assertion in this module,
    // `slice_gap_coverage`, or the stage tests: the check removed from each of background
    // removal, dipole inversion, chi-separation and `run_nextqsm`; the helper swallowing the
    // refusal and returning `Ok`; the refusal downgraded to `InvalidConfig`; the tolerance
    // widened to half the pitch; a non-positive thickness accepted; `None` refused instead of
    // allowed; the `Option`-aware check ignoring the declared geometry; `gap()` sign-flipped;
    // `spacing()` reading the wrong axis; `SliceGeometry::contiguous` ignoring its axis; and
    // the pinned stage count made stale.
    //
    // Worth knowing: removing the *dispatcher's* check does not fail the NeXtQSM route test,
    // because that route is defended twice. `slice_gap_coverage` is what pins both call sites.
    use crate::grid::SliceGeometry;

    fn meta(thickness: Option<f64>) -> ScanMetadata {
        ScanMetadata {
            dims: (8, 8, 4),
            voxel_size: (1.0, 1.0, 3.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: (0.0, 0.0, 1.0),
            slice_geometry: thickness.map(|t| SliceGeometry { thickness: t, axis: 2 }),
            affine: None,
        }
    }

    #[test]
    fn a_declared_gap_is_refused_with_the_numbers_in_the_message() {
        let err = meta(Some(2.0)).require_contiguous_slices().unwrap_err();
        let PipelineError::InvalidInput(msg) = &err else {
            panic!("a gap should be invalid *input*, not a config or algorithm error: {err:?}");
        };
        // the host has to be able to tell its user what was wrong with the data
        assert!(msg.contains("2.0000"), "no thickness in the message: {msg}");
        assert!(msg.contains("3.0000"), "no pitch in the message: {msg}");
        assert!(msg.contains("1.0000"), "no gap in the message: {msg}");
        assert!(msg.contains("not contiguous"), "no explanation in the message: {msg}");
    }

    #[test]
    fn a_declared_contiguous_acquisition_passes() {
        assert!(meta(Some(3.0)).require_contiguous_slices().is_ok());
    }

    #[test]
    fn an_undeclared_acquisition_passes_because_nothing_can_be_concluded() {
        // Not a silent skip: the thickness is genuinely absent from the input, and refusing
        // every acquisition that omitted a recommended BIDS field would block almost all data.
        assert!(meta(None).require_contiguous_slices().is_ok());
    }

    #[test]
    fn the_slice_axis_is_honoured() {
        let mut m = meta(None);
        // 1 mm slices stacked along x on a 1 x 1 x 3 mm grid: contiguous
        m.slice_geometry = Some(SliceGeometry { thickness: 1.0, axis: 0 });
        assert!(m.require_contiguous_slices().is_ok());
        m.slice_geometry = Some(SliceGeometry { thickness: 0.5, axis: 0 });
        assert!(m.require_contiguous_slices().is_err());
    }
}

/// Every pipeline stage that convolves on the voxel grid has to refuse a gapped volume, and a
/// stage added later must not be able to skip that by omission. These tests read the stage
/// sources and require each `pub fn` taking a `&ScanMetadata` to either call
/// [`ScanMetadata::require_contiguous_slices`] or appear on an allow-list with a reason —
/// the same spirit as the orientation tests above, which enumerate every algorithm variant so a
/// new one cannot be added without declaring what it supports.
#[cfg(test)]
mod slice_gap_coverage {
    /// Stages that legitimately do not check, and why.
    const EXEMPT: &[(&str, &str)] = &[
        // Unwrapping is degraded by a gap, not invalidated by it, and the remedy is
        // unwrap::unwrap_slicewise rather than refusal. Refusing here would block the one path
        // that handles the case.
        ("run_field_mapping", "unwrapping: the remedy is slice-wise, not refusal"),
        ("run_field_mapping_per_echo", "unwrapping, as run_field_mapping"),
        // Masking is thresholding and morphology on the voxel grid. It reads no kernel and
        // produces no field, so a gap changes nothing about whether its output is meaningful —
        // and the stages that consume the mask refuse the gap themselves.
        ("run_masking", "no kernel, no field: a gap is irrelevant"),
        ("build_mask_section", "no kernel, no field: a gap is irrelevant"),
        ("resolve_masking_input", "no kernel, no field: a gap is irrelevant"),
        ("section_magnitude", "no kernel, no field: a gap is irrelevant"),
        ("apply_mask_ops", "no kernel, no field: a gap is irrelevant"),
        // Registration and resampling are interpolation on the sampled grid, not a convolution
        // with a kernel that assumes one. A gap makes the through-plane interpolation cross
        // tissue that was never measured, which costs accuracy bounded by how smooth the field
        // is — it does not turn the operation into a different operation. The output stays on
        // the reference echo's grid, so `slice_geometry` still describes it, and the stages that
        // genuinely cannot cope refuse before any kernel runs.
        ("run_motion_correction", "interpolation, not a kernel: a gap degrades rather than invalidates"),
    ];

    const SOURCES: &[(&str, &str)] = &[
        ("bg_removal.rs", include_str!("bg_removal.rs")),
        ("inversion.rs", include_str!("inversion.rs")),
        ("separation.rs", include_str!("separation.rs")),
        ("qsmart.rs", include_str!("qsmart.rs")),
        ("field_mapping.rs", include_str!("field_mapping.rs")),
        ("masking.rs", include_str!("masking.rs")),
        ("motion.rs", include_str!("motion.rs")),
        ("two_pass.rs", include_str!("two_pass.rs")),
        ("referencing.rs", include_str!("referencing.rs")),
        ("phase_utils.rs", include_str!("phase_utils.rs")),
    ];

    /// Every `pub fn` in a stage source, with its signature and body, excluding test modules.
    fn public_stage_fns(src: &str) -> Vec<(String, String)> {
        // stop at the test module so test helpers taking metadata are not scanned
        let code = match src.find("\nmod tests {") {
            Some(i) => &src[..i],
            None => src,
        };
        let mut out = Vec::new();
        let mut rest = code;
        while let Some(i) = rest.find("\npub fn ") {
            let after = &rest[i + "\npub fn ".len()..];
            let name: String = after.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            // the body runs to the next top-level `pub fn`, which is enough to see the call
            let body_end = after.find("\npub fn ").unwrap_or(after.len());
            out.push((name, after[..body_end].to_string()));
            rest = &rest[i + 1..];
        }
        out
    }

    #[test]
    fn every_stage_taking_scan_metadata_refuses_a_gapped_volume() {
        let mut checked = 0usize;
        for (file, src) in SOURCES {
            for (name, body) in public_stage_fns(src) {
                // The cfg(not(feature = "onnx")) stubs name it `_metadata` and return an error
                // without touching the data, so they have nothing to check. Match on the
                // leading delimiter: "_metadata: &ScanMetadata" contains the unprefixed string.
                let takes_metadata = body.contains(" metadata: &ScanMetadata")
                    || body.contains("(metadata: &ScanMetadata");
                let returns_result = body.contains("PipelineError");
                if !takes_metadata || !returns_result {
                    continue;
                }
                if let Some((_, why)) = EXEMPT.iter().find(|(n, _)| *n == name) {
                    assert!(
                        !body.contains("require_contiguous_slices()"),
                        "{file}: {name} is on the slice-gap exemption list ({why}) but calls \
                         require_contiguous_slices anyway - remove it from EXEMPT"
                    );
                    continue;
                }
                assert!(
                    body.contains("metadata.require_contiguous_slices()?"),
                    "{file}: {name} takes a &ScanMetadata and returns a PipelineError but never \
                     calls metadata.require_contiguous_slices(). Either call it, or add it to \
                     EXEMPT with a reason a gap cannot invalidate it."
                );
                checked += 1;
            }
        }
        // if the scan stops finding stages the test has quietly stopped testing anything
        // Background removal (run_bg_removal and run_bg_removal_trimmed), dipole inversion,
        // HEIDI's cone fill, the four single-step DL reconstructions (NeXtQSM, iQSM, iQSM+, iQFM),
        // TGV, chi-separation, QSMART and two-pass's LBV rim fill: twelve stages convolve on the
        // grid and must refuse a gap. If this count drops, the source scan has stopped seeing stages rather than the
        // stages having stopped needing the check.
        assert_eq!(
            checked, 12,
            "expected 12 checking stages, scanned {checked}; either a stage was added without \
             the check and without an exemption, or the source scan has broken"
        );
    }

    #[test]
    fn the_exemption_list_names_stages_that_exist() {
        for (name, _) in EXEMPT {
            assert!(
                SOURCES.iter().any(|(_, src)| src.contains(&format!("pub fn {name}("))),
                "EXEMPT names {name}, which no longer exists - stale exemption"
            );
        }
    }
}

#[cfg(test)]
mod host_step_tests {
    use super::*;

    /// A supplied mask is cut above 0.5 by default and at 0.6 and above for UK Biobank; a binary
    /// mask is the same either way.
    #[test]
    fn supplied_mask_thresholds_keep_above_half_or_at_least_six_tenths() {
        let v = [0.0, 0.5, 0.55, 0.6, 1.0, f64::NAN];
        assert_eq!(SuppliedMaskThreshold::Above0_5.binarise(&v), vec![0, 0, 1, 1, 1, 0]);
        assert_eq!(SuppliedMaskThreshold::AtLeast0_6.binarise(&v), vec![0, 0, 0, 1, 1, 0]);
        let binary = [0.0, 1.0, 1.0, 0.0];
        assert_eq!(SuppliedMaskThreshold::Above0_5.binarise(&binary), SuppliedMaskThreshold::AtLeast0_6.binarise(&binary));
    }

    /// The fixed 12-bit range maps rescaled Siemens phase as UK Biobank maps the raw integers; the
    /// observed range is the default.
    #[test]
    fn fixed_12_bit_phase_scaling_is_uk_biobanks() {
        let raw = [0.0, 2048.0, 4095.0];
        let mut echoes = vec![raw.iter().map(|r| 2.0 * r - 4096.0).collect::<Vec<f64>>()];
        PhaseScaling::Fixed12Bit.apply(&mut echoes);
        for (got, r) in echoes[0].iter().zip(raw) {
            assert!((got - ((r - 2048.0) / 2048.0) * std::f64::consts::PI).abs() < 1e-15);
        }
        assert_eq!(PhaseScaling::default(), PhaseScaling::Observed);
    }

    /// SynthSeg's lateral and inferior lateral ventricles, in any order, are the lateral
    /// ventricles; any other label set is another region.
    #[test]
    fn the_lateral_ventricles_are_their_four_labels() {
        assert_eq!(ReferenceRegion::of_labels(&[44, 4, 43, 5]), ReferenceRegion::LateralVentricles);
        assert_eq!(ReferenceRegion::of_labels(&[4, 5, 14, 15, 43, 44]), ReferenceRegion::Other);
        assert_eq!(QsmReference::Region.id(), "region");
    }
}
