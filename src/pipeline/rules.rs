//! Pipeline rules: what each method requires, recommends and discourages, with sources.
//!
//! Many methods only work as intended with certain other methods, settings or values (the
//! pipeline their authors ran them in), and some combinations are known to fail. This module
//! publishes that knowledge as data, so a host can check a configuration and offer the change
//! instead of letting a user silently run something a method was never meant for.
//!
//! A [`Rule`] reads:
//!
//! > **when** every [`Condition`] in [`Rule::when`] holds, **then** [`Rule::setting`] should pass
//! > [`Rule::expect`] (one of a set of values, none of a set, or a range), with
//! > [`Rule::default`] as the value to apply, at a [`Strength`], for a [`Rule::reason`], citing a
//! > [`Rule::source`].
//!
//! [`evaluate`] checks a configuration ([`RuleInput`]) against every rule in [`RULES`], given what
//! is known about the scan ([`ScanFacts`]), and returns a [`Finding`] for each rule whose
//! conditions hold and whose setting does not pass. [`RULES`] is the catalogue; both it and the
//! findings serialise to JSON (`serde::Serialize`) for hosts that are not written in Rust.
//!
//! # Decisions
//!
//! - **No source, no rule.** A rule says "the method's reference pipeline does this" (the authors'
//!   code, file and line, or their paper) or "QSM.rs measured this" (and the measurement is
//!   recorded in that method's QSM.rs docs). It never encodes a preference. Where the reference is
//!   ambiguous, there is no rule; the open question is recorded in the method's docs instead.
//! - **Scoped to the triggering choice.** The first condition in [`Rule::when`] is the choice
//!   that triggers the rule (usually a method being selected), and the rule is about what that
//!   choice needs. "MEDI recommends PDF" fires only when MEDI is chosen, never as a general
//!   statement about background removal. This keeps two rules from disagreeing about one setting
//!   except where two chosen methods genuinely want different things, and then the host sees both
//!   findings with their triggers.
//! - **Two kinds of rule** ([`Rule::kind`], a [`Kind`]; decided 2026-11-04). A host must be able
//!   to tell "this is what the method's authors did" from "this is better, for this reason",
//!   because only the second is advice:
//!   - [`Kind::Reference`], **the original authors' setting**: their code, paper or README does
//!     or instructs it, and nobody has shown that it is needed or better. Following it reproduces
//!     their pipeline; departing from it is a legitimate choice. E.g. QSMART's `bet2 -f 0.2` in
//!     `brainmask.m`, MEDI's region-growing unwrapper after its complex fit, a network trained on
//!     V-SHARP fields, or a toolbox default such as `Chisep_script.m`'s Tukey window, even where
//!     the code's comment calls it a "Recommendation".
//!   - [`Kind::Reasoned`], **a reasoned recommendation**: there is a stated reason why the
//!     setting is needed or better (the method cannot run, a combination is known to fail, the
//!     authors explain why, or QSM.rs measured it), and the reason is in [`Rule::reason`]. E.g.
//!     no smoothing method ahead of HEIDI (its author's reason), PDF's `n_cg` (measured).
//!
//!   The kind is fixed by the [`Strength`]: [`Strength::Reference`] is the reference kind, every
//!   other strength is reasoned. It is one field rather than two so that the two cannot
//!   disagree. The JSON form carries both (`"kind"` and `"strength"`).
//! - **Strength**, and the basis it rests on ([`Rule::basis`], a [`Basis`]):
//!   - [`Strength::Required`]: the method cannot run correctly otherwise (e.g. it does not fit
//!     the heap). Usually measured.
//!   - [`Strength::Recommended`]: the authors say why it is needed or better (their paper, README
//!     or a comment in their code gives the reason; [`Basis::Stated`]), or QSM.rs measured a
//!     benefit and recorded it in the method's docs ([`Basis::Measured`]).
//!   - [`Strength::Discouraged`]: a combination known to fail, stated by the authors or measured
//!     (or a setting QSM.rs ignores in that combination, [`Basis::Implementation`]).
//!   - [`Strength::Suggested`]: QSM.rs measured a benefit on some data but not all (better in
//!     vivo, slightly worse on QSM-CI's simulated head), so it is offered with its reason but
//!     not preselected ([`Basis::Measured`]; decided 2026-11-10). E.g. NDI's in-mask weight
//!     normaliser and WH-QSM's in-mask flat weight. Also advice an author states with its
//!     reason where QSM.rs's measurements do not show a clear benefit on all data
//!     ([`Basis::Stated`]; decided 2026-11-11): HEIDI's seed (`heidi.seed-regularised`).
//!   - [`Strength::Reference`]: the original authors' setting ([`Kind::Reference`]): their code
//!     or paper simply does it ([`Basis::ReferenceChoice`]), or their README or a code comment
//!     instructs it without saying why ([`Basis::Stated`]).
//!
//!   Precedence is `Required > Recommended > Discouraged > Suggested > Reference` (`Strength: Ord`). A
//!   reason outranks a bare reference choice; a recommendation outranks a discouragement because
//!   a recommendation names the value to use, while a discouragement only names one to avoid.
//!   This module reports every finding and leaves resolving them to the host.
//! - **Intended front-end handling** (QSMxT/QSMxT#419, astewartau/qsmbly#194; 2026-11-04):
//!   - `Required`: keeps the host's "forces" behaviour; the run does not proceed as configured.
//!   - `Recommended` and `Discouraged` (reasoned): offered as a change, labelled as a
//!     recommendation with its reason, with the recommended value **preselected**; a host's
//!     "accept recommendations" applies them. A badge on the setting afterwards.
//!   - `Suggested` (reasoned): offered and labelled as a recommendation with its reason, like
//!     `Recommended`, but **not preselected** and not applied by "accept recommendations"; a host
//!     applies it only when the user picks it ([`Strength::preselected`]).
//!   - `Reference`: shown (e.g. when its method is chosen), labelled as the original authors'
//!     setting, but **never preselected** and never applied by "accept recommendations"; a host
//!     applies it only when the user picks it or asks for the authors' settings explicitly.
//!     Recorded in the run record, and listed in the methods' Note section in a softer form
//!     ("differs from the reference pipeline"), separately from departures from recommendations.
//! - **Rules that restate a default.** Since #293 most methods' own defaults are their reference
//!   values, so many `Reference` rules (STAR's padding and TE, RESHARP's radius and iterations,
//!   iLSQR's iterations and padding, QSMART's iLSQR settings, the reference echo times) hold on
//!   the default config and fire only when a user departs from it. They are kept: they say what
//!   the departure is from and why, which the methods Note needs. A host that also shows
//!   "differs from default" should show one or the other for these, not both.
//! - **Data, not code.** Conditions and expectations are values ([`Condition`], [`Test`],
//!   [`Value`]) over named settings and scan facts, not closures, so the JSON form says
//!   everything the Rust evaluation does. The only code is [`current`] (a setting's value in a
//!   config) and [`ScanFacts::fact`] (a fact's value for a scan).
//! - **Settings are QSM.rs's own.** A setting is a dotted path into QSM.rs's config types:
//!   `masking.*`, `field_mapping.*`, `bg_removal.*`, `inversion.*` ([`QsmPipelineConfig`]),
//!   `separation.*` ([`SeparationConfig`]) and `segmentation.*` (SynthSeg's
//!   [`SynthSegParams`]). Enum choices are named by their `id()` (e.g.
//!   [`InversionAlgorithm::id`](super::config::InversionAlgorithm::id)). A host maps these to its own config paths. [`SETTINGS`] lists
//!   every path a rule may use.
//! - **Settings not in play have no value.** A setting of a stage that does not run (background
//!   removal ahead of a total-field inversion; field mapping ahead of a wrapped-phase one), or of
//!   a method that is not selected anywhere (HD-BET's parameters with no HD-BET step in the mask
//!   recipe), has no current value, and a rule on it does not fire. A setting with several values
//!   (one per mask section) triggers a condition if any value does, and passes a rule's
//!   expectation only if every value does.
//! - **Scan facts may be unknown.** A host checks a config before it has seen data. A condition
//!   on a fact that is not known (`None` in [`ScanFacts`]) does not hold, so scan-dependent rules
//!   stay silent until the scan is known; evaluate again at plan time with the scan's facts.
//!   [`Rule::needs_scan`] says which rules those are.
//! - **Values with scan-relative meaning** are stated in the unit the setting uses ([`Unit`]):
//!   millimetres, voxels, bytes. A rule never converts mm to voxels itself; where that matters it
//!   conditions on the voxel size.
//! - **Inclusive ranges.** [`Test::Range`] bounds are inclusive. Byte and voxel counts are
//!   integers, so "more than the heap" is `min: heap + 1`.

use serde::Serialize;

use super::config::{QsmPipelineConfig, SeparationConfig};
use crate::bet::{hd_bet_memory_bytes, HdBetInference, HdBetParams};
use crate::models::Heap;
use crate::segment::synthseg::{synthseg_network_grid, SynthSegInference, SynthSegParams};

// =========================================================================
// Types
// =========================================================================

/// How strongly a rule applies. Ordered `Reference < Suggested < Discouraged < Recommended < Required`, so
/// `max` is the finding that takes precedence on a setting (see the module docs, *Strength*).
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Strength {
    /// The original authors' setting: what the method's reference pipeline does or instructs,
    /// where nobody has said why it is needed or better ([`Kind::Reference`]). Never preselected.
    Reference,
    /// Better for a measured reason on some data but not all (e.g. better in vivo, slightly worse
    /// on QSM-CI's simulated head), or for an author's stated reason that QSM.rs's measurements
    /// do not clearly confirm: offered with its reason, but never preselected
    /// ([`Strength::preselected`]).
    Suggested,
    /// A combination known to fail (measured, or stated by the authors with the reason).
    Discouraged,
    /// Better for a stated reason: the authors say why (paper, README or code comment), or
    /// QSM.rs measured a benefit and recorded it in the method's docs.
    Recommended,
    /// The method cannot run correctly otherwise.
    Required,
}

impl Strength {
    /// The kind of suggestion a rule of this strength is: [`Kind::Reference`] for
    /// [`Strength::Reference`], [`Kind::Reasoned`] for every other.
    pub const fn kind(self) -> Kind {
        match self {
            Strength::Reference => Kind::Reference,
            Strength::Suggested | Strength::Discouraged | Strength::Recommended | Strength::Required => {
                Kind::Reasoned
            }
        }
    }

    /// Whether a host offers this rule's change preselected, and its "accept recommendations"
    /// applies it: every reasoned strength but [`Strength::Suggested`].
    pub const fn preselected(self) -> bool {
        matches!(self, Strength::Discouraged | Strength::Recommended | Strength::Required)
    }
}

/// Whether a rule is the original authors' setting or a reasoned recommendation (see the module
/// docs, *Two kinds of rule*). Fixed by the rule's [`Strength`] ([`Strength::kind`]).
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// The original authors' setting: their code, paper or README does or instructs it, without
    /// a reason why it is needed or better. A host shows it, labelled as the authors' setting,
    /// and never preselects or bulk-applies it.
    Reference,
    /// Needed or better for the reason in [`Rule::reason`]: a hard requirement, a known failure,
    /// the authors' stated reason, or a QSM.rs measurement. A host preselects it, except a
    /// [`Strength::Suggested`] one ([`Strength::preselected`]).
    Reasoned,
}

/// What a rule rests on.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// The authors say so: their paper, README or a comment in their code. With
    /// [`Strength::Reference`], they instruct it without saying why; otherwise they give the
    /// reason.
    Stated,
    /// QSM.rs measured it (memory, accuracy), and the measurement is in the method's docs.
    Measured,
    /// The authors' code or paper does it, without saying it is needed or better.
    ReferenceChoice,
    /// What QSM.rs's own implementation does (recorded in its docs), e.g. a setting it ignores
    /// in some combination.
    Implementation,
}

/// A setting's (or a scan fact's) value. Serialised untagged: `true`, `3.0`, `"pdf"`,
/// `[8.0, 8.0, 20.0]`.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(untagged)]
pub enum Value {
    Bool(bool),
    Number(f64),
    /// An enum choice, by its `id()` (e.g. `"pdf"`, `"medi"`, `"sliding-window"`).
    Choice(&'static str),
    /// A fixed-length numeric setting (per-axis padding, kernel radii).
    Vector(&'static [f64]),
}

/// The current value of a setting, owned (a config's vectors are not `'static`).
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum Current {
    Bool(bool),
    Number(f64),
    Choice(&'static str),
    Vector(Vec<f64>),
}

impl Current {
    fn number(&self) -> Option<f64> {
        match self {
            Current::Number(x) => Some(*x),
            _ => None,
        }
    }

    fn equals(&self, v: &Value) -> bool {
        match (self, v) {
            (Current::Bool(a), Value::Bool(b)) => a == b,
            (Current::Number(a), Value::Number(b)) => a == b,
            (Current::Choice(a), Value::Choice(b)) => a == b,
            (Current::Vector(a), Value::Vector(b)) => a.as_slice() == *b,
            _ => false,
        }
    }
}

/// A test on a value: what a condition requires of a setting or fact, or what a rule expects of
/// its setting.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(tag = "test", rename_all = "snake_case")]
pub enum Test {
    /// Equal to one of these.
    OneOf { values: &'static [Value] },
    /// Equal to none of these.
    NoneOf { values: &'static [Value] },
    /// A number within `[min, max]` (inclusive; either bound may be open).
    Range { min: Option<f64>, max: Option<f64> },
}

impl Test {
    fn passes(&self, v: &Current) -> bool {
        match self {
            Test::OneOf { values } => values.iter().any(|x| v.equals(x)),
            Test::NoneOf { values } => !values.iter().any(|x| v.equals(x)),
            Test::Range { min, max } => v.number().is_some_and(|x| {
                min.is_none_or(|m| x >= m) && max.is_none_or(|m| x <= m)
            }),
        }
    }
}

/// A fact about the scan or the host, as opposed to a setting.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Fact {
    /// Main field strength, T.
    FieldStrength,
    /// Number of echoes.
    EchoCount,
    /// Number of echoes each susceptibility map is reconstructed from: one for a per-echo
    /// reconstruction ([`QsmPipelineConfig::qsm_per_echo`]), which runs every stage on one echo at
    /// a time, and [`Fact::EchoCount`] otherwise. Known once the echo count is.
    EchoesPerQsm,
    /// Smallest voxel edge, mm.
    MinVoxelSize,
    /// Largest voxel edge, mm.
    MaxVoxelSize,
    /// Where the pipeline runs: `"native"` or `"wasm"` ([`Target::id`]).
    Target,
    /// Peak bytes of the configured HD-BET step on this scan in a `wasm32` heap
    /// ([`hd_bet_memory_bytes`] with [`Heap::Wasm32`]; the largest over HD-BET steps).
    HdBetWasmBytes,
    /// Voxels of the grid SynthSeg's network sees for this scan ([`synthseg_network_grid`]).
    SynthSegNetworkVoxels,
    /// The scanner's manufacturer ([`Manufacturer::id`]: `"siemens"`, `"ge"`, `"philips"` or
    /// `"other"`), from the BIDS sidecar's `Manufacturer` (DICOM (0008,0070)).
    Manufacturer,
    /// Whether the echoes are unevenly spaced: three or more echo times that
    /// [`echo_spacing_problem`](crate::fieldmap::echo_spacing_problem) does not accept as evenly
    /// spaced (each spacing within 0.02 ms of the first), so MEDI's complex fit runs
    /// `Fit_ppm_complex_TE` ([`crate::utils::fit_ppm_complex_te`]). From [`ScanFacts::echo_times`].
    UnevenEchoSpacing,
    /// Whether B0 is oblique to the voxel grid by `PDF.m`'s test, `norm(B0_dir, 1) >= 1.01` on the
    /// unit direction ([`b0_is_oblique`](crate::bgremove::b0_is_oblique)): exactly when `PDF.m`
    /// uses the kernel its `space` names. From [`ScanFacts::b0_direction`].
    ObliqueB0,
}

/// A scanner manufacturer, as far as a rule distinguishes them.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Manufacturer {
    Siemens,
    Ge,
    Philips,
    /// Any other (Canon, Toshiba, United Imaging, Hitachi, Bruker, ...).
    Other,
}

impl Manufacturer {
    /// The manufacturer a BIDS `Manufacturer` value (DICOM (0008,0070)) names, as dcm2niix and the
    /// scanners spell it: `"Siemens"`, `"SIEMENS"`, `"Siemens Healthineers"`; `"GE"`,
    /// `"GE MEDICAL SYSTEMS"`, `"General Electric"`; `"Philips"`, `"Philips Medical Systems"`,
    /// `"Philips Healthcare"`. Case and surrounding spaces do not matter; anything else is
    /// [`Manufacturer::Other`].
    pub fn from_name(name: &str) -> Self {
        let m = name.trim().to_uppercase();
        if m.starts_with("SIEMENS") {
            Manufacturer::Siemens
        } else if m == "GE" || m.starts_with("GE ") || m.contains("GENERAL ELECTRIC") {
            Manufacturer::Ge
        } else if m.starts_with("PHILIPS") {
            Manufacturer::Philips
        } else {
            Manufacturer::Other
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Manufacturer::Siemens => "siemens",
            Manufacturer::Ge => "ge",
            Manufacturer::Philips => "philips",
            Manufacturer::Other => "other",
        }
    }
}

impl Fact {
    /// Whether the fact depends on the scan (and so is unknown before the scan is).
    pub fn needs_scan(self) -> bool {
        !matches!(self, Fact::Target)
    }
}

/// One condition of a rule.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(tag = "on", rename_all = "snake_case")]
pub enum Condition {
    /// A setting in the config passes `is`. With several current values (one per mask section)
    /// it holds if any of them passes: a method chosen anywhere triggers its rules. A setting
    /// not in play never holds.
    Setting { setting: &'static str, is: Test },
    /// A scan or host fact passes `is` (an unknown fact never holds).
    Fact { fact: Fact, is: Test },
    /// No value of a setting passes `is`: the [`Condition::Setting`] it names does not hold. A
    /// setting not in play has no value, so this holds. It scopes a rule out of a choice that has
    /// its own value for the setting: STI Suite's field-mapping rules do not apply under the
    /// χ-separation toolbox, which runs STI Suite's iLSQR but maps the field its own way
    /// (`sti.unwrap-laplacian`). Never a rule's trigger.
    Unless { setting: &'static str, is: Test },
}

/// The unit of a rule's setting, for numbers and vectors.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    /// A choice, a flag or a dimensionless number.
    None,
    Mm,
    Voxels,
    Seconds,
    Bytes,
}

/// A rule: when [`Self::when`] holds, [`Self::setting`] should pass [`Self::expect`].
///
/// Serialised with every field, its [`Kind`] (`"kind"`) and whether a host preselects it
/// (`"preselected"`), both from the strength.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// Stable identifier, `<method>.<what>` in kebab case.
    pub id: &'static str,
    /// Conditions, all of which must hold. The first is the triggering choice the rule is scoped
    /// to (see the module docs).
    pub when: &'static [Condition],
    /// The setting the rule is about (a path in [`SETTINGS`]).
    pub setting: &'static str,
    /// What the setting should pass.
    pub expect: Test,
    /// The value to apply to resolve the finding (one that passes `expect`).
    pub default: Value,
    /// Unit of `default` and of any range in `expect`.
    pub unit: Unit,
    pub strength: Strength,
    /// What the rule rests on: a statement by the authors, a QSM.rs measurement, the reference's
    /// choice, or QSM.rs's implementation.
    pub basis: Basis,
    /// One line: why.
    pub reason: &'static str,
    /// The authors' code (file, line) or paper (section), or the QSM.rs docs recording the
    /// measurement.
    pub source: &'static str,
}

impl Rule {
    /// The triggering choice (the first condition).
    pub fn trigger(&self) -> &'static Condition {
        &self.when[0]
    }

    /// The original authors' setting, or a reasoned recommendation ([`Strength::kind`]).
    pub fn kind(&self) -> Kind {
        self.strength.kind()
    }

    /// Whether the rule can only fire once the scan is known.
    pub fn needs_scan(&self) -> bool {
        self.when.iter().any(|c| matches!(c, Condition::Fact { fact, .. } if fact.needs_scan()))
    }
}

impl Serialize for Rule {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut m = s.serialize_struct("Rule", 12)?;
        m.serialize_field("id", self.id)?;
        m.serialize_field("when", self.when)?;
        m.serialize_field("setting", self.setting)?;
        m.serialize_field("expect", &self.expect)?;
        m.serialize_field("default", &self.default)?;
        m.serialize_field("unit", &self.unit)?;
        m.serialize_field("kind", &self.kind())?;
        m.serialize_field("strength", &self.strength)?;
        m.serialize_field("preselected", &self.strength.preselected())?;
        m.serialize_field("basis", &self.basis)?;
        m.serialize_field("reason", self.reason)?;
        m.serialize_field("source", self.source)?;
        m.end()
    }
}

/// A rule that fires on a configuration: its conditions hold and its setting does not pass.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Finding {
    #[serde(flatten)]
    pub rule: &'static Rule,
    /// The setting's current value(s), one per place it is set (e.g. one per mask section).
    pub current: Vec<Current>,
}

/// Where the pipeline runs. A WASM host has a 32-bit heap ([`WASM32_HEAP_BYTES`]).
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    #[default]
    Native,
    Wasm,
}

impl Target {
    /// The target this build runs on.
    pub fn current() -> Self {
        if cfg!(target_arch = "wasm32") { Target::Wasm } else { Target::Native }
    }

    pub fn id(self) -> &'static str {
        match self {
            Target::Native => "native",
            Target::Wasm => "wasm",
        }
    }
}

/// The hard ceiling of a 32-bit WASM linear memory: 4 GiB. A step whose estimated peak exceeds
/// it cannot run in a browser at all.
pub const WASM32_HEAP_BYTES: u64 = 1 << 32;

/// What is known about the scan and the host. Every scan fact is optional: a host checks a config
/// before it has seen data, and a rule conditioned on an unknown fact does not fire.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScanFacts {
    pub field_strength: Option<f64>,
    pub echo_count: Option<usize>,
    /// Voxel size in mm.
    pub voxel_size: Option<(f64, f64, f64)>,
    /// Matrix size in voxels.
    pub dims: Option<(usize, usize, usize)>,
    /// The scanner's manufacturer, from the sidecar ([`Manufacturer::from_name`]).
    pub manufacturer: Option<Manufacturer>,
    /// Echo times in seconds, in acquisition order.
    pub echo_times: Option<Vec<f64>>,
    /// B0 direction in voxel coordinates ([`ScanMetadata::b0_direction`](super::config::ScanMetadata::b0_direction)).
    pub b0_direction: Option<(f64, f64, f64)>,
    pub target: Target,
}

impl ScanFacts {
    /// Every fact of a scan's metadata, on `target`. [`ScanMetadata`](super::config::ScanMetadata)
    /// does not carry the manufacturer; a host that read it sets [`Self::manufacturer`].
    pub fn from_metadata(m: &super::config::ScanMetadata, target: Target) -> Self {
        Self {
            field_strength: Some(m.field_strength),
            echo_count: Some(m.echo_times.len()),
            voxel_size: Some(m.voxel_size),
            dims: Some(m.dims),
            manufacturer: None,
            echo_times: Some(m.echo_times.clone()),
            b0_direction: Some(m.b0_direction),
            target,
        }
    }

    fn grid(&self) -> Option<crate::Grid> {
        Some(crate::Grid { dims: self.dims?, voxel_size: self.voxel_size? })
    }

    /// The fact's value for this scan and config, if known.
    pub fn fact(&self, fact: Fact, input: &RuleInput) -> Option<Current> {
        let vs = |f: fn(f64, f64) -> f64| self.voxel_size.map(|(x, y, z)| f(f(x, y), z));
        match fact {
            Fact::FieldStrength => self.field_strength.map(Current::Number),
            Fact::EchoCount => self.echo_count.map(|n| Current::Number(n as f64)),
            Fact::EchoesPerQsm => self
                .echo_count
                .map(|n| Current::Number(if input.pipeline.qsm_per_echo { 1.0 } else { n as f64 })),
            Fact::MinVoxelSize => vs(f64::min).map(Current::Number),
            Fact::MaxVoxelSize => vs(f64::max).map(Current::Number),
            Fact::Target => Some(Current::Choice(self.target.id())),
            Fact::HdBetWasmBytes => {
                let grid = self.grid()?;
                hd_bet_steps(input.pipeline)
                    .map(|p| hd_bet_memory_bytes(&grid, p, Heap::Wasm32))
                    .max()
                    .map(|b| Current::Number(b as f64))
            }
            Fact::SynthSegNetworkVoxels => {
                let grid = self.grid()?;
                let d = synthseg_network_grid(&grid, input.segmentation?);
                Some(Current::Number(d.iter().map(|&v| v as f64).product()))
            }
            Fact::Manufacturer => self.manufacturer.map(|m| Current::Choice(m.id())),
            Fact::UnevenEchoSpacing => self.echo_times.as_ref().map(|te| {
                Current::Bool(te.len() >= 3 && crate::fieldmap::echo_spacing_problem(te).is_some())
            }),
            Fact::ObliqueB0 => self.b0_direction.map(|b| Current::Bool(crate::bgremove::b0_is_oblique(b))),
        }
    }
}

/// The configuration a host checks: the QSM pipeline, and the optional stages it runs.
#[derive(Clone, Copy, Debug)]
pub struct RuleInput<'a> {
    pub pipeline: &'a QsmPipelineConfig,
    /// The χ-separation stage's config, when it runs.
    pub separation: Option<&'a SeparationConfig>,
    /// SynthSeg's parameters, when segmentation runs.
    pub segmentation: Option<&'a SynthSegParams>,
}

impl<'a> RuleInput<'a> {
    /// Just the QSM pipeline: no separation, no segmentation.
    pub fn pipeline(pipeline: &'a QsmPipelineConfig) -> Self {
        Self { pipeline, separation: None, segmentation: None }
    }
}

// =========================================================================
// Settings
// =========================================================================

/// Every setting path a rule may name, with what it is. [`current`] reads each of them.
pub const SETTINGS: &[(&str, &str)] = &[
    ("masking.source", "Where the brain mask comes from (MaskSource::id): recipe (the mask sections) or supplied (a mask the host is given)"),
    ("masking.supplied_threshold", "How a supplied mask is made binary (SuppliedMaskThreshold::id): above-0.5 or at-least-0.6; only with a supplied mask"),
    ("masking.generator", "Each mask section's generator (MaskOp::id)"),
    ("masking.input", "Each mask section's input image (MaskingInput::id): magnitude-first, magnitude (RSS over echoes), magnitude-last or phase-quality"),
    ("masking.inhomogeneity_correction", "The host's correction of the magnitude before masking (InhomogeneityCorrection::id): none, makehomogeneous or n4"),
    ("masking.n4_geometry", "The image geometry the host gives N4 before masking (N4Geometry::id): scanner or make-nii"),
    ("masking.bet.fractional_intensity", "Each BET step's fractional intensity threshold (BetParams::fractional_intensity)"),
    ("masking.bet.orientation", "Which way round each BET step sees the left-right axis (BetOrientation::id): fsl (as FSL reads the file) or as-stored"),
    ("masking.erosion", "Each mask section's erosion: the voxels its Erode refinements take off in total (0 = none)"),
    ("masking.min_intensity", "Each mask section's lowest input intensity kept (its MinIntensity refinement; 0 = none)"),
    ("masking.majority", "Each mask section's 3×3×3 majority filter (its Majority refinement, bool)"),
    ("masking.close_radius", "Each mask section's closing radius, voxels (its Close refinement; 0 = none)"),
    ("masking.threshold_method", "Each mask section's threshold method (MaskThresholdMethod::id): otsu, fixed, percentile or sti-gui; none for a section whose generator is not a threshold"),
    ("masking.largest_component", "Each mask section keeps only its largest 26-connected component (its LargestComponent refinement, bool)"),
    ("masking.imfill", "Each mask section's holes filled whatever their size, as MATLAB's imfill(·, 'holes') (its Imfill refinement, bool)"),
    ("masking.hd_bet.inference", "Each HD-BET step's inference: full-volume, sliding-window (HdBetInference::SLIDING_WINDOW), low-memory (HdBetInference::LOW_MEMORY) or custom-window"),
    ("field_mapping.coil_combination", "How the host combines uncombined receive channels (CoilCombination::id): mcpc3ds or ukb"),
    ("field_mapping.phase_scaling", "How the host brings stored phase into radians (PhaseScaling::id): observed or fixed-12-bit"),
    ("field_mapping.field_strength_source", "Where the host takes the field strength from (FieldStrengthSource::id): centre-frequency or nominal"),
    ("field_mapping.unwrapping_algorithm", "Phase unwrapping (UnwrappingAlgorithm::id)"),
    ("field_mapping.romeo.weights", "ROMEO's edge weights (RomeoParams::weights_id): romeo4 (ROMEO.jl's :romeo), romeo3 (the romeo command line's with a magnitude: no phase linearity), romeo2, romeo6, bestpath or custom; only with ROMEO"),
    ("field_mapping.romeo.individual", "ROMEO unwraps each echo on its own instead of temporally from a template echo (RomeoParams::individual, bool); only with ROMEO on multi-echo field mapping"),
    ("field_mapping.romeo.template", "ROMEO's template echo, counted from 1 as ROMEO's --template (RomeoParams::template + 1); only with ROMEO's template unwrapping"),
    ("field_mapping.romeo.correct_global", "ROMEO's global 2π correction (RomeoParams::correct_global, bool); only with ROMEO"),
    ("field_mapping.romeo.temporal_uncertain_unwrapping", "ROMEO's quality threshold for re-unwrapping uncertain voxels spatially, 0 = off (RomeoParams::temporal_uncertain_unwrapping); only with ROMEO's template unwrapping"),
    ("field_mapping.b0_estimation", "Echo combination (B0EstimationMethod::id)"),
    ("field_mapping.b0_estimation.weighting", "Weighted average's per-echo weight (B0WeightType, by `weight_id`); only with weighted-avg"),
    ("field_mapping.b0_estimation.qsmart_fit_threshold", "QSMART echo fit's residual threshold for R_0 (QsmartFitThreshold): absolute-40 (QSMART_toolbox_v1.0), absolute (another value), percentile-99 (the October 2020 demo) or percentile (another); only with qsmart-echofit"),
    ("field_mapping.phase_offset_removal", "MCPC-3D-S phase-offset removal before unwrapping (bool)"),
    ("field_mapping.phase_offset_sigma_mm", "MCPC-3D-S smoothing sigma per axis, mm; only with phase-offset removal"),
    ("field_mapping.bipolar_correction", "Bipolar readout correction (bool)"),
    ("field_mapping.laplacian_solver", "Laplacian unwrapping's solver: dct, fft-12 (LaplacianSolver::FFT_DEFAULT_PAD), fft-64 (LaplacianSolver::FFT_UKB_PAD), fft (other padding), mirror or mgpcg; only with Laplacian unwrapping"),
    ("field_mapping.laplacian_unmasked", "Laplacian unwrapping on the raw phase over the whole volume, not the phase zeroed outside the mask (bool); only with Laplacian unwrapping"),
    ("field_mapping.laplacian_keep_outside", "The Laplacian-unwrapped, weighted-mean field kept over the whole volume, not only inside the mask (bool); only with Laplacian unwrapping of the masked phase and a weighted mean"),
    ("bg_removal.algorithm", "Background field removal (BgRemovalAlgorithm::id)"),
    ("bg_removal.vsharp.deconvolve", "V-SHARP's TSVD deconvolution (bool); only with V-SHARP"),
    ("bg_removal.polish_mask", "STI Suite QSM_GUI's PolishMask after background removal: largest 26-connected component, holes filled (BgRemovalConfig::polish_mask, bool)"),
    ("bg_removal.offset_order", "Degree of the polynomial removed from the local field after background removal, 0 for none (BgRemovalConfig::offset_order)"),
    ("bg_removal.ukb_mask_trim", "UK Biobank's phase-reliability mask trimming before and after background removal (BgRemovalConfig::ukb_mask_trim, bool)"),
    ("bg_removal.vsharp.max_radius", "V-SHARP's largest kernel radius, mm; only with V-SHARP"),
    ("bg_removal.vsharp.min_radius", "V-SHARP's smallest kernel radius, mm; only with V-SHARP"),
    ("bg_removal.vsharp.radius_step", "V-SHARP's step between kernel radii, mm; only with V-SHARP"),
    ("bg_removal.vsharp.grid", "V-SHARP's working grid: native, isotropic-finest, isotropic-1mm or isotropic (other spacing); only with V-SHARP"),
    ("bg_removal.ismv.variant", "iSMV's implementation: wen2014 or qsmjl (IsmvVariant::id); only with iSMV"),
    ("bg_removal.ismv.tol", "iSMV's stopping tolerance (IsmvParams::tol); only with iSMV"),
    ("bg_removal.ismv.max_iter", "iSMV's iteration cap (IsmvParams::max_iter); no cap reads as +∞ (null in JSON); only with iSMV"),
    ("bg_removal.resharp.radius", "RESHARP's kernel radius, mm; only with RESHARP"),
    ("bg_removal.resharp.max_iter", "RESHARP's cgs iteration cap; only with RESHARP"),
    ("bg_removal.pdf.n_cg", "PDF's CG iteration cap (PdfParams::n_cg); only with PDF"),
    ("bg_removal.pdf.space", "PDF's dipole kernel for a B0 oblique to the voxel grid: kspace or imagespace (DipoleKernelSpace::id); only with PDF"),
    ("bg_removal.iharperella.rim", "iHARPERELLA's boundary-rim rule: sti or whole (HarperellaRim::id); only with iHARPERELLA"),
    ("bg_removal.lbv.tol", "LBV's coarsest-grid stopping tolerance, radians over the echo spacing (LbvParams::tol); only with LBV"),
    ("inversion.algorithm", "Dipole inversion (InversionAlgorithm::id)"),
    ("inversion.star.pad", "STAR-QSM padding per side, voxels (StarParams::pad)"),
    ("inversion.ilsqr.max_iter", "iLSQR's LSQR iteration cap (IlsqrParams::max_iter); only with iLSQR"),
    ("inversion.ilsqr.pad_mm", "iLSQR's padding, mm (IlsqrParams::pad_mm); only with iLSQR"),
    ("inversion.ilsqr.precision", "iLSQR's arithmetic: double or single (IlsqrPrecision); with iLSQR, or QSMART inverting with iLSQR"),
    ("inversion.whqsm.weight", "WH-QSM's data weight: flat, flat-in-mask, max-normalised or in-vivo (WhQsmWeight); only with WH-QSM"),
    ("inversion.whqsm.alpha1", "WH-QSM's TV regularisation weight (WhQsmParams::alpha1); only with WH-QSM"),
    ("inversion.whqsm.mu1", "WH-QSM's ADMM penalty for the TV splitting (WhQsmParams::mu1); only with WH-QSM"),
    ("inversion.ndi.auto_stop", "NDI stops by FANSI ndi_auto's cone-energy criterion (NdiParams::auto_stop, bool); only with NDI"),
    ("inversion.ndi.tau", "NDI's gradient-descent step (NdiParams::tau); only with NDI"),
    ("inversion.ndi.alpha", "NDI's L2 regularisation weight (NdiParams::alpha); only with NDI"),
    ("inversion.ndi.max_iter", "NDI's iteration count, the cap with auto-stop (NdiParams::max_iter); only with NDI"),
    ("inversion.ndi.weight_norm", "NDI's magnitude-weight normaliser: global-max or mask-p999 (NdiWeightNorm::id); only with NDI"),
    ("inversion.star.te", "Echo time STAR-QSM converts at (EchoTime: first, last, spacing, sum, seconds); only with STAR"),
    ("inversion.fansi.te", "Echo time FANSI nlTV/nlTGV convert at (EchoTime); only with fansi or fansi-tgv"),
    ("inversion.ndi.te", "Echo time NDI converts at (EchoTime); only with NDI"),
    ("inversion.l1qsm.te", "Echo time L1-QSM converts at (EchoTime); only with L1-QSM"),
    ("inversion.whqsm.te", "Echo time WH-QSM converts at (EchoTime); only with WH-QSM"),
    ("inversion.medi.msmv", "MEDI-mSMV: MediParams::msmv is set (bool); only with MEDI"),
    ("inversion.medi.msmv.prefilter", "MEDI-mSMV's SMV prefilter (MsmvParams::prefilter, bool); only with MEDI-mSMV"),
    ("inversion.medi.te", "Echo time MEDI converts at (EchoTime); only with MEDI"),
    ("inversion.tfi.te", "Echo time TFI converts at (EchoTime); only with TFI"),
    ("inversion.tfi.offset_order", "Degree of TFI's phase-offset term, 0 for none (TfiParams::offset_order); only with TFI"),
    ("inversion.apply_heidi", "HEIDI's cone fill after the inversion (InversionConfig::apply_heidi, bool)"),
    ("inversion.heidi.cone_threshold", "HEIDI's cone threshold, |D| (HeidiParams::cone_threshold); only with HEIDI"),
    ("inversion.heidi.te", "Echo time HEIDI converts at (EchoTime); only with HEIDI"),
    ("inversion.heidi.denoise_itk", "HEIDI's anisotropic diffusion in ITK's float arithmetic (AnisotropicDiffusionParams::reference_itk, bool); only with HEIDI's denoising on"),
    ("inversion.tkd.threshold", "TKD's truncation threshold, |D| (TkdParams::threshold); only with TKD"),
    ("inversion.tsvd.threshold", "TSVD's truncation threshold, |D| (TsvdParams::threshold); only with TSVD"),
    ("inversion.qsmart.inversion", "QSMART's inner inversion (InversionAlgorithm::id); only with QSMART"),
    ("inversion.qsmart.ilsqr_max_iter", "QSMART's iLSQR iteration count; only with QSMART"),
    ("inversion.qsmart.ilsqr_pad_mm", "QSMART's iLSQR padding, mm; only with QSMART"),
    ("inversion.qsmart.offset_grid", "QSMART's offset-adjustment dipole grid: fft or qsmart-reference (QsmartOffsetGrid::id); only with QSMART"),
    ("inversion.qsmart.frangi_c_mode", "How QSMART's Frangi c is set: absolute or relative (FrangiC::id); only with QSMART"),
    ("reference", "QSM referencing (QsmReference::id): mean, none or region (a value the host measures on a region and subtracts)"),
    ("reference.region", "The region a region reference is measured on (ReferenceRegion::id): lateral-ventricles or other; only with a region reference"),
    ("reference.erosion_mm", "The radius, mm, of the sphere a region reference's region is eroded by before its statistic, 0 = none (QsmPipelineConfig::reference_erosion_mm); only with a region reference"),
    ("reference.statistic", "The statistic a region reference subtracts (RegionStatistic::id): mean, median or mixture-csf; only with a region reference"),
    ("qsm_per_echo", "A QSM per echo, and their mean, instead of one QSM from the echo-combined field (QsmPipelineConfig::qsm_per_echo, bool)"),
    ("tukey_window", "Taper ratio of the χ-separation toolbox's k-space Tukey window on the complex echoes, 0 = none (QsmPipelineConfig::tukey_window)"),
    ("separation.algorithm", "χ-separation (SeparationAlgorithm::id)"),
    ("separation.chi_sepnet.route", "χ-sepnet's input route: toolbox or native (ChiSepNetRoute::id); only with χ-sepnet"),
    ("separation.chi_sep_medi.csf_r2star", "The R2* method the host extracts χ-separation-MEDI's CSF mask from (ChiSepCsfR2star::id): arlo or nnls (the χ-separation toolbox's r2star_nnls); only with χ-separation-MEDI"),
    ("separation.decompose.unwrap_phase", "DECOMPOSE's phase unwrapping along the echoes (DecomposeParams::unwrap_phase, bool); only with DECOMPOSE"),
    ("separation.decompose.fit", "DECOMPOSE's fit (DecomposeParams::fit_id): reference-code (Tim Ho's script: lsqcurvefit for every stage, global-max scale), paper (Chen et al. 2021's solvers on per-voxel S(0) = 1 data) or custom; only with DECOMPOSE"),
    ("separation.decompose.chi_bound", "DECOMPOSE's bound on |χ| in the fit (DecomposeChiBound::id): ppm (a fixed bound, the authors' 0.5) or echo-spacing (π / ((2/3)·γ·B0·ΔTE_max), computed from the scan); only with DECOMPOSE"),
    ("segmentation.inference", "SynthSeg inference: full-volume, low-memory (SynthSegInference::LOW_MEMORY) or sliding-window"),
    ("segmentation.inference.patch", "SynthSeg window edge, voxels at 1 mm (SlidingWindow::patch)"),
];

/// Stable id of an [`EchoTime`](crate::EchoTime) choice (`Seconds` is `"seconds"`, whatever its
/// value).
pub fn echo_time_id(t: crate::EchoTime) -> &'static str {
    match t {
        crate::EchoTime::First => "first",
        crate::EchoTime::Last => "last",
        crate::EchoTime::Spacing => "spacing",
        crate::EchoTime::Sum => "sum",
        crate::EchoTime::Seconds(_) => "seconds",
    }
}

/// Stable id of a weighted average's per-echo weight.
pub fn weight_id(w: &crate::utils::multi_echo::B0WeightType) -> &'static str {
    use crate::utils::multi_echo::B0WeightType as W;
    match w {
        W::PhaseSNR => "phase-snr",
        W::PhaseVar => "phase-var",
        W::Average => "average",
        W::TEs => "tes",
        W::Mag => "mag",
        W::AssumedDecay { .. } => "assumed-decay",
    }
}

/// Every HD-BET step in the mask recipe.
fn hd_bet_steps(c: &QsmPipelineConfig) -> impl Iterator<Item = &HdBetParams> {
    c.masking.sections.iter().flat_map(|s| std::iter::once(&s.generator).chain(&s.refinements)).filter_map(
        |op| match op {
            super::config::MaskOp::HdBet(p) => Some(p),
            _ => None,
        },
    )
}

/// The current value(s) of `setting` in `input`: empty when the setting is not in play (its
/// stage does not run, or its method is not selected), one value per place it is set otherwise.
/// `None` for a path that is not in [`SETTINGS`].
///
/// Whether background removal and field mapping run depends on the inversion's input
/// ([`InversionConfig::input`](super::config::InversionConfig::input)), which for TGV depends on
/// the echo count; that difference is only between two inputs that both skip background removal,
/// so one echo is assumed when the count is not known.
///
/// A per-echo reconstruction ([`QsmPipelineConfig::qsm_per_echo`]) runs every stage on one echo
/// at a time, so its inversion's input is the one-echo input, and the settings that combine or
/// compare echoes (the echo combination and its weighting, phase-offset removal and its sigma,
/// bipolar correction) are not in play.
pub fn current(input: &RuleInput, facts: &ScanFacts, setting: &str) -> Option<Vec<Current>> {
    let c = input.pipeline;
    let inv_input = c.inversion.input(if c.qsm_per_echo { 1 } else { facts.echo_count.unwrap_or(1) });
    // Field mapping that combines or compares echoes: not on a per-echo reconstruction.
    let combines = inv_input.needs_field_mapping() && !c.qsm_per_echo;
    // ROMEO unwraps the field map
    let romeo = inv_input.needs_field_mapping()
        && c.field_mapping.unwrapping_algorithm == super::config::UnwrappingAlgorithm::Romeo;
    let rp = &c.field_mapping.romeo_params;
    let one = |v: Current| vec![v];
    let gated = |on: bool, v: Current| if on { vec![v] } else { vec![] };
    let bg = |a: super::config::BgRemovalAlgorithm| inv_input.needs_bg_removal() && c.bg_removal.algorithm == a;
    let vsharp = bg(super::config::BgRemovalAlgorithm::Vsharp);
    let resharp = bg(super::config::BgRemovalAlgorithm::Resharp);
    let ismv = bg(super::config::BgRemovalAlgorithm::Ismv);
    let pdf = bg(super::config::BgRemovalAlgorithm::Pdf);
    let lbv = bg(super::config::BgRemovalAlgorithm::Lbv);
    use super::config::InversionAlgorithm as A;
    let alg = |a: &[A]| a.contains(&c.inversion.algorithm);
    let qsmart = alg(&[A::Qsmart]);
    Some(match setting {
        "masking.generator" => {
            c.masking.sections.iter().map(|s| Current::Choice(s.generator.id())).collect()
        }
        "masking.input" => c.masking.sections.iter().map(|s| Current::Choice(s.input.id())).collect(),
        "masking.inhomogeneity_correction" => one(Current::Choice(c.masking.inhomogeneity_correction.id())),
        "masking.n4_geometry" => one(Current::Choice(c.masking.n4_geometry.id())),
        "masking.bet.fractional_intensity" => c
            .masking
            .sections
            .iter()
            .flat_map(|s| std::iter::once(&s.generator).chain(&s.refinements))
            .filter_map(|op| match op {
                super::config::MaskOp::Bet(p) => Some(Current::Number(p.fractional_intensity)),
                _ => None,
            })
            .collect(),
        "masking.bet.orientation" => c
            .masking
            .sections
            .iter()
            .flat_map(|s| std::iter::once(&s.generator).chain(&s.refinements))
            .filter_map(|op| match op {
                super::config::MaskOp::Bet(p) => Some(Current::Choice(p.orientation.id())),
                _ => None,
            })
            .collect(),
        "masking.erosion" => c
            .masking
            .sections
            .iter()
            .map(|s| {
                let n: usize = s
                    .refinements
                    .iter()
                    .map(|op| match op {
                        super::config::MaskOp::Erode { iterations } => *iterations,
                        _ => 0,
                    })
                    .sum();
                Current::Number(n as f64)
            })
            .collect(),
        "masking.min_intensity" => c.masking.sections.iter().map(|s| Current::Number(
            s.refinements.iter().find_map(|op| match op {
                super::config::MaskOp::MinIntensity { value } => Some(*value),
                _ => None,
            }).unwrap_or(0.0))).collect(),
        "masking.majority" => c.masking.sections.iter().map(|s| Current::Bool(
            s.refinements.iter().any(|op| matches!(op, super::config::MaskOp::Majority)))).collect(),
        // A section that is not thresholded reads `none`, so a rule on the threshold method is in
        // play whatever the mask (`sti.mask-threshold-gui` fires on a BET mask too): one rule then
        // says both "threshold" and "at which level", and no generator rule restates the first.
        "masking.threshold_method" => c.masking.sections.iter().map(|s| Current::Choice(match &s.generator {
            super::config::MaskOp::Threshold { method, .. } => method.id(),
            _ => "none",
        })).collect(),
        "masking.largest_component" => c.masking.sections.iter().map(|s| Current::Bool(
            s.refinements.iter().any(|op| matches!(op, super::config::MaskOp::LargestComponent)))).collect(),
        "masking.imfill" => c.masking.sections.iter().map(|s| Current::Bool(
            s.refinements.iter().any(|op| matches!(op, super::config::MaskOp::Imfill)))).collect(),
        "masking.close_radius" => c.masking.sections.iter().map(|s| Current::Number(
            s.refinements.iter().find_map(|op| match op {
                super::config::MaskOp::Close { radius } => Some(*radius as f64),
                _ => None,
            }).unwrap_or(0.0))).collect(),
        "masking.hd_bet.inference" => hd_bet_steps(c)
            .map(|p| {
                Current::Choice(match p.inference {
                    HdBetInference::FullVolume => "full-volume",
                    i if i == HdBetInference::SLIDING_WINDOW => "sliding-window",
                    i if i == HdBetInference::LOW_MEMORY => "low-memory",
                    HdBetInference::SlidingWindow { .. } => "custom-window",
                })
            })
            .collect(),
        "field_mapping.coil_combination" => one(Current::Choice(c.field_mapping.coil_combination.id())),
        "field_mapping.unwrapping_algorithm" => gated(
            inv_input.needs_field_mapping(),
            Current::Choice(c.field_mapping.unwrapping_algorithm.id()),
        ),
        "field_mapping.romeo.weights" => gated(romeo, Current::Choice(rp.weights_id())),
        "field_mapping.romeo.individual" => gated(romeo && combines, Current::Bool(rp.individual)),
        "field_mapping.romeo.template" => {
            gated(romeo && combines && !rp.individual, Current::Number((rp.template + 1) as f64))
        }
        "field_mapping.romeo.correct_global" => gated(romeo, Current::Bool(rp.correct_global)),
        "field_mapping.romeo.temporal_uncertain_unwrapping" => {
            gated(romeo && combines && !rp.individual, Current::Number(rp.temporal_uncertain_unwrapping))
        }
        "field_mapping.b0_estimation" => gated(combines, Current::Choice(c.field_mapping.b0_estimation.id())),
        "field_mapping.b0_estimation.weighting" => match &c.field_mapping.b0_estimation {
            super::config::B0EstimationMethod::WeightedAvg { weighting } if combines => {
                one(Current::Choice(weight_id(weighting)))
            }
            _ => vec![],
        },
        "field_mapping.b0_estimation.qsmart_fit_threshold" => match &c.field_mapping.b0_estimation {
            super::config::B0EstimationMethod::QsmartEchofit { fit_threshold } if combines => {
                use crate::utils::QsmartFitThreshold as T;
                one(Current::Choice(match *fit_threshold {
                    T::Absolute(t) if t == crate::utils::QSMART_FIT_THRESHOLD => "absolute-40",
                    T::Absolute(_) => "absolute",
                    T::Percentile(p) if p == crate::utils::QSMART_FIT_PERCENTILE => "percentile-99",
                    T::Percentile(_) => "percentile",
                }))
            }
            _ => vec![],
        },
        "field_mapping.phase_offset_removal" => gated(combines, Current::Bool(c.field_mapping.phase_offset_removal)),
        "field_mapping.bipolar_correction" => gated(combines, Current::Bool(c.field_mapping.bipolar_correction)),
        "qsm_per_echo" => one(Current::Bool(c.qsm_per_echo)),
        "tukey_window" => one(Current::Number(c.tukey_window)),
        "reference" => one(Current::Choice(c.reference.id())),
        "reference.region" => gated(c.reference == super::config::QsmReference::Region, Current::Choice(c.reference_region.id())),
        "reference.erosion_mm" => gated(c.reference == super::config::QsmReference::Region, Current::Number(c.reference_erosion_mm)),
        "reference.statistic" => gated(c.reference == super::config::QsmReference::Region, Current::Choice(c.reference_statistic.id())),
        "masking.source" => one(Current::Choice(c.masking.source.id())),
        "masking.supplied_threshold" => gated(c.masking.source == super::config::MaskSource::Supplied,
            Current::Choice(c.masking.supplied_threshold.id())),
        "field_mapping.phase_scaling" => one(Current::Choice(c.field_mapping.phase_scaling.id())),
        "field_mapping.field_strength_source" => one(Current::Choice(c.field_mapping.field_strength_source.id())),
        "field_mapping.laplacian_solver" => {
            use crate::unwrap::LaplacianSolver as L;
            gated(
                inv_input.needs_field_mapping()
                    && c.field_mapping.unwrapping_algorithm == super::config::UnwrappingAlgorithm::Laplacian,
                Current::Choice(match c.field_mapping.laplacian_solver {
                    L::Dct => "dct",
                    s if s == L::FFT_DEFAULT_PAD => "fft-12",
                    s if s == L::FFT_UKB_PAD => "fft-64",
                    L::Fft { .. } => "fft",
                    L::Mirror => "mirror",
                    L::Mgpcg => "mgpcg",
                }),
            )
        }
        "field_mapping.laplacian_unmasked" => gated(
            inv_input.needs_field_mapping()
                && c.field_mapping.unwrapping_algorithm == super::config::UnwrappingAlgorithm::Laplacian,
            Current::Bool(c.field_mapping.laplacian_unmasked),
        ),
        "field_mapping.laplacian_keep_outside" => gated(
            inv_input.needs_field_mapping()
                && c.field_mapping.unwrapping_algorithm == super::config::UnwrappingAlgorithm::Laplacian
                && !c.field_mapping.laplacian_unmasked
                && matches!(c.field_mapping.b0_estimation, super::config::B0EstimationMethod::WeightedAvg { .. }),
            Current::Bool(c.field_mapping.laplacian_keep_outside),
        ),
        "bg_removal.vsharp.deconvolve" => gated(vsharp, Current::Bool(c.bg_removal.vsharp.deconvolve)),
        "bg_removal.polish_mask" => gated(inv_input.needs_bg_removal(), Current::Bool(c.bg_removal.polish_mask)),
        "bg_removal.offset_order" => gated(inv_input.needs_bg_removal(), Current::Number(c.bg_removal.offset_order as f64)),
        "bg_removal.ukb_mask_trim" => gated(inv_input.needs_bg_removal(), Current::Bool(c.bg_removal.ukb_mask_trim)),
        "bg_removal.vsharp.max_radius" => gated(vsharp, Current::Number(c.bg_removal.vsharp.max_radius)),
        "bg_removal.vsharp.min_radius" => gated(vsharp, Current::Number(c.bg_removal.vsharp.min_radius)),
        "bg_removal.vsharp.radius_step" => gated(vsharp, Current::Number(c.bg_removal.vsharp.radius_step)),
        "field_mapping.phase_offset_sigma_mm" => gated(
            combines && c.field_mapping.phase_offset_removal,
            Current::Vector(c.field_mapping.phase_offset_sigma_mm.to_vec()),
        ),
        "inversion.ilsqr.max_iter" => gated(alg(&[A::Ilsqr]), Current::Number(c.inversion.ilsqr.max_iter as f64)),
        "inversion.ilsqr.pad_mm" => gated(alg(&[A::Ilsqr]), Current::Number(c.inversion.ilsqr.pad_mm)),
        // QSMART's two stages take their iLSQR precision from `inversion.ilsqr` (`run_qsmart`).
        "inversion.ilsqr.precision" => gated(
            alg(&[A::Ilsqr]) || (qsmart && c.inversion.qsmart.inversion == A::Ilsqr),
            Current::Choice(match c.inversion.ilsqr.precision {
                crate::inversion::IlsqrPrecision::Double => "double",
                crate::inversion::IlsqrPrecision::Single => "single",
            }),
        ),
        "bg_removal.vsharp.grid" => gated(
            vsharp,
            Current::Choice(match c.bg_removal.vsharp.grid {
                crate::bgremove::VsharpGrid::Native => "native",
                crate::bgremove::VsharpGrid::IsotropicFinest => "isotropic-finest",
                crate::bgremove::VsharpGrid::Isotropic { spacing_mm: 1.0 } => "isotropic-1mm",
                crate::bgremove::VsharpGrid::Isotropic { .. } => "isotropic",
            }),
        ),
        "bg_removal.ismv.variant" => gated(ismv, Current::Choice(c.bg_removal.ismv.variant.id())),
        "bg_removal.ismv.tol" => gated(ismv, Current::Number(c.bg_removal.ismv.tol)),
        "bg_removal.ismv.max_iter" => gated(
            ismv,
            Current::Number(c.bg_removal.ismv.max_iter.map_or(f64::INFINITY, |n| n as f64)),
        ),
        "bg_removal.resharp.radius" => gated(resharp, Current::Number(c.bg_removal.resharp.radius)),
        "bg_removal.resharp.max_iter" => gated(resharp, Current::Number(c.bg_removal.resharp.max_iter as f64)),
        "bg_removal.pdf.n_cg" => gated(pdf, Current::Number(c.bg_removal.pdf.n_cg as f64)),
        "bg_removal.pdf.space" => gated(pdf, Current::Choice(c.bg_removal.pdf.space.id())),
        "bg_removal.lbv.tol" => gated(lbv, Current::Number(c.bg_removal.lbv.tol)),
        "bg_removal.iharperella.rim" => gated(
            bg(super::config::BgRemovalAlgorithm::Iharperella),
            Current::Choice(c.bg_removal.iharperella.rim.id()),
        ),
        "inversion.ndi.auto_stop" => gated(alg(&[A::Ndi]), Current::Bool(c.inversion.ndi.auto_stop)),
        "inversion.ndi.tau" => gated(alg(&[A::Ndi]), Current::Number(c.inversion.ndi.tau)),
        "inversion.ndi.alpha" => gated(alg(&[A::Ndi]), Current::Number(c.inversion.ndi.alpha)),
        "inversion.ndi.max_iter" => gated(alg(&[A::Ndi]), Current::Number(c.inversion.ndi.max_iter as f64)),
        "inversion.ndi.weight_norm" => gated(alg(&[A::Ndi]), Current::Choice(c.inversion.ndi.weight_norm.id())),
        "inversion.whqsm.weight" => gated(
            alg(&[A::Whqsm]),
            Current::Choice(match c.inversion.whqsm.weight {
                crate::inversion::WhQsmWeight::Flat => "flat",
                crate::inversion::WhQsmWeight::MaxNormalised => "max-normalised",
                crate::inversion::WhQsmWeight::InVivo => "in-vivo",
                crate::inversion::WhQsmWeight::FlatInMask => "flat-in-mask",
            }),
        ),
        "inversion.whqsm.alpha1" => gated(alg(&[A::Whqsm]), Current::Number(c.inversion.whqsm.alpha1)),
        "inversion.whqsm.mu1" => gated(alg(&[A::Whqsm]), Current::Number(c.inversion.whqsm.mu1)),
        "inversion.star.te" => gated(alg(&[A::Star]), Current::Choice(echo_time_id(c.inversion.star.te))),
        "inversion.fansi.te" => {
            gated(alg(&[A::Fansi, A::FansiTgv]), Current::Choice(echo_time_id(c.inversion.fansi.te)))
        }
        "inversion.ndi.te" => gated(alg(&[A::Ndi]), Current::Choice(echo_time_id(c.inversion.ndi.te))),
        "inversion.l1qsm.te" => gated(alg(&[A::L1qsm]), Current::Choice(echo_time_id(c.inversion.l1qsm.te))),
        "inversion.whqsm.te" => gated(alg(&[A::Whqsm]), Current::Choice(echo_time_id(c.inversion.whqsm.te))),
        "inversion.medi.msmv" => gated(alg(&[A::Medi]), Current::Bool(c.inversion.medi.msmv.is_some())),
        "inversion.medi.msmv.prefilter" => match &c.inversion.medi.msmv {
            Some(m) if alg(&[A::Medi]) => one(Current::Bool(m.prefilter)),
            _ => vec![],
        },
        "inversion.medi.te" => gated(alg(&[A::Medi]), Current::Choice(echo_time_id(c.inversion.medi.te))),
        "inversion.tfi.te" => gated(alg(&[A::Tfi]), Current::Choice(echo_time_id(c.inversion.tfi.te))),
        "inversion.tfi.offset_order" => gated(alg(&[A::Tfi]), Current::Number(c.inversion.tfi.offset_order as f64)),
        "inversion.apply_heidi" => one(Current::Bool(c.inversion.apply_heidi)),
        "inversion.heidi.cone_threshold" => gated(c.inversion.apply_heidi, Current::Number(c.inversion.heidi.cone_threshold)),
        "inversion.heidi.te" => gated(c.inversion.apply_heidi, Current::Choice(echo_time_id(c.inversion.heidi.te))),
        "inversion.heidi.denoise_itk" => match &c.inversion.heidi.denoise {
            Some(d) if c.inversion.apply_heidi => one(Current::Bool(d.reference_itk)),
            _ => vec![],
        },
        "inversion.tkd.threshold" => gated(alg(&[A::Tkd]), Current::Number(c.inversion.tkd.threshold)),
        "inversion.tsvd.threshold" => gated(alg(&[A::Tsvd]), Current::Number(c.inversion.tsvd.threshold)),
        "inversion.qsmart.inversion" => gated(qsmart, Current::Choice(c.inversion.qsmart.inversion.id())),
        "inversion.qsmart.ilsqr_max_iter" => {
            gated(qsmart, Current::Number(c.inversion.qsmart.ilsqr_max_iter as f64))
        }
        "inversion.qsmart.ilsqr_pad_mm" => gated(qsmart, Current::Number(c.inversion.qsmart.ilsqr_pad_mm)),
        "inversion.qsmart.offset_grid" => gated(qsmart, Current::Choice(c.inversion.qsmart.adjust_offset_grid.id())),
        "inversion.qsmart.frangi_c_mode" => gated(qsmart, Current::Choice(c.inversion.qsmart.frangi_c.id())),
        "bg_removal.algorithm" => gated(
            inv_input.needs_bg_removal(),
            Current::Choice(c.bg_removal.algorithm.id()),
        ),
        "inversion.algorithm" => one(Current::Choice(c.inversion.algorithm.id())),
        "inversion.star.pad" => gated(
            c.inversion.algorithm == super::config::InversionAlgorithm::Star,
            Current::Vector(c.inversion.star.pad.iter().map(|&p| p as f64).collect()),
        ),
        "separation.algorithm" => {
            input.separation.map(|s| Current::Choice(s.algorithm.id())).into_iter().collect()
        }
        "separation.chi_sepnet.route" => input
            .separation
            .filter(|s| s.algorithm == super::config::SeparationAlgorithm::ChiSepNet)
            .map(|s| Current::Choice(s.chi_sepnet.route.id()))
            .into_iter()
            .collect(),
        "separation.chi_sep_medi.csf_r2star" => input
            .separation
            .filter(|s| s.algorithm == super::config::SeparationAlgorithm::ChiSepMedi)
            .map(|s| Current::Choice(s.chi_sep_medi.csf_r2star.id()))
            .into_iter()
            .collect(),
        "separation.decompose.unwrap_phase" => input
            .separation
            .filter(|s| s.algorithm == super::config::SeparationAlgorithm::Decompose)
            .map(|s| Current::Bool(s.decompose.unwrap_phase))
            .into_iter()
            .collect(),
        "separation.decompose.fit" => input
            .separation
            .filter(|s| s.algorithm == super::config::SeparationAlgorithm::Decompose)
            .map(|s| Current::Choice(s.decompose.fit_id()))
            .into_iter()
            .collect(),
        "separation.decompose.chi_bound" => input
            .separation
            .filter(|s| s.algorithm == super::config::SeparationAlgorithm::Decompose)
            .map(|s| Current::Choice(s.decompose.chi_bound.id()))
            .into_iter()
            .collect(),
        "segmentation.inference" => input
            .segmentation
            .map(|s| {
                Current::Choice(match s.inference {
                    SynthSegInference::FullVolume => "full-volume",
                    i if i == SynthSegInference::LOW_MEMORY => "low-memory",
                    SynthSegInference::SlidingWindow { .. } => "sliding-window",
                })
            })
            .into_iter()
            .collect(),
        "segmentation.inference.patch" => input
            .segmentation
            .and_then(|s| match s.inference {
                SynthSegInference::SlidingWindow { patch, .. } => Some(Current::Number(patch as f64)),
                SynthSegInference::FullVolume => None,
            })
            .into_iter()
            .collect(),
        _ => return None,
    })
}

// =========================================================================
// Evaluation
// =========================================================================

fn holds(cond: &Condition, input: &RuleInput, facts: &ScanFacts) -> bool {
    match cond {
        Condition::Setting { setting, is } => {
            current(input, facts, setting).unwrap_or_default().iter().any(|v| is.passes(v))
        }
        Condition::Fact { fact, is } => facts.fact(*fact, input).is_some_and(|v| is.passes(&v)),
        Condition::Unless { setting, is } => !holds(&Condition::Setting { setting, is: *is }, input, facts),
    }
}

/// Check one rule: `Some` finding when its conditions hold and its setting does not pass.
pub fn check(rule: &'static Rule, input: &RuleInput, facts: &ScanFacts) -> Option<Finding> {
    if !rule.when.iter().all(|c| holds(c, input, facts)) {
        return None;
    }
    let current = current(input, facts, rule.setting).unwrap_or_default();
    if current.is_empty() || current.iter().all(|v| rule.expect.passes(v)) {
        return None;
    }
    Some(Finding { rule, current })
}

/// Every finding for `input` on a scan with `facts`, in [`RULES`] order.
pub fn evaluate(input: &RuleInput, facts: &ScanFacts) -> Vec<Finding> {
    RULES.iter().filter_map(|r| check(r, input, facts)).collect()
}


// =========================================================================
// The rules
// =========================================================================

use Condition as C;
use Value::{Bool, Choice, Number};

const fn method(setting: &'static str, values: &'static [Value]) -> Condition {
    C::Setting { setting, is: Test::OneOf { values } }
}
const fn inv(values: &'static [Value]) -> Condition {
    method("inversion.algorithm", values)
}
const fn bg(values: &'static [Value]) -> Condition {
    method("bg_removal.algorithm", values)
}
const fn sep(values: &'static [Value]) -> Condition {
    method("separation.algorithm", values)
}
/// None of these χ-separation methods is chosen (χ-separation off holds too).
const fn unless_sep(values: &'static [Value]) -> Condition {
    C::Unless { setting: "separation.algorithm", is: Test::OneOf { values } }
}
/// UK Biobank's mask trimming is on: the trigger of the `ukb.*` rules, and what UK Biobank's
/// toolbox pipeline sets.
/// UK Biobank's pipeline script, at the commit QSM-CI's verified `ukb-qsm` vendors.
const UKB_SOURCE: &str = "UK Biobank QSM pipeline UKBiobank_QSM.m l. 158-226 (git.fmrib.ox.ac.uk/cwang/uk_biobank_qsm_pipeline; \
    Wang et al. 2022, Nat. Neurosci., doi:10.1038/s41593-022-01074-w); QSM.rs utils::phase_reliability";
/// UK Biobank's coil combination, in pipeline v1.5.
const UKB_V15_COIL_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/to_compile/UKBiobank_QSM.m l. 44-131 \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f); QSM.rs utils::ukb_coil_combination";
/// UK Biobank pipeline v1.5's other steps (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5,
/// 0e39a7f, `bb_QSM_pipeline/`).
const UKB_V15_MASK_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/bb_QSM_main l. 106-155 \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f)";
const UKB_V15_THRESHOLD_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/to_compile/UKBiobank_QSM.m l. 67-69 \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f); QSM.rs fieldmap::ukb_mask";
const UKB_V15_PHASE_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/to_compile/UKBiobank_QSM.m l. 20, 39 \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f); QSM.rs pipeline::scale_phases_from_range";
const UKB_V15_FIELD_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/to_compile/UKBiobank_QSM.m l. 151 \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f)";
const UKB_V15_IDP_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/bb_QSM_IDPs l. 16-59, 74-88 \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f)";
const UKB_V15_EROSION_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/bb_QSM_IDPs l. 56-59 (fslmaths -kernel sphere 1 -ero) \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f); QSM.rs utils::erode_sphere_mm";
const UKB_V15_MIXTURE_SOURCE: &str = "UK Biobank pipeline v1.5 bb_QSM_pipeline/Mix_Mod_IDPs_CSF.py l. 20-48, bb_QSM_IDPs l. 74-88 \
    (git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5, 0e39a7f); QSM.rs utils::mixture_csf";
const UKB: Condition = method("bg_removal.ukb_mask_trim", &[Bool(true)]);
/// UK Biobank's mask trimming is off (or not in play): STI Suite's GUI rules that UK Biobank,
/// which calls STI Suite's functions from its own script, does not follow.
const NOT_UKB: Condition = C::Unless { setting: "bg_removal.ukb_mask_trim", is: Test::OneOf { values: &[Bool(true)] } };
const fn fact_at_least(fact: Fact, min: f64) -> Condition {
    C::Fact { fact, is: Test::Range { min: Some(min), max: None } }
}
const fn fact_at_most(fact: Fact, max: f64) -> Condition {
    C::Fact { fact, is: Test::Range { min: None, max: Some(max) } }
}
const fn manufacturer(values: &'static [Value]) -> Condition {
    C::Fact { fact: Fact::Manufacturer, is: Test::OneOf { values } }
}
/// A known manufacturer other than these (an unknown one does not hold).
const fn not_manufacturer(values: &'static [Value]) -> Condition {
    C::Fact { fact: Fact::Manufacturer, is: Test::NoneOf { values } }
}
const ON_WASM: Condition = C::Fact { fact: Fact::Target, is: Test::OneOf { values: &[Choice("wasm")] } };
const MULTI_ECHO: Condition = fact_at_least(Fact::EchoCount, 2.0);
/// Each susceptibility map comes from one echo's field: a single-echo scan, or a per-echo
/// reconstruction at any echo count (`Fact::EchoesPerQsm`).
const ONE_ECHO_PER_QSM: Condition = fact_at_most(Fact::EchoesPerQsm, 1.0);
const UNEVEN_ECHOES: Condition = C::Fact { fact: Fact::UnevenEchoSpacing, is: Test::OneOf { values: &[Bool(true)] } };
/// B0 oblique to the voxel grid, by `PDF.m`'s test (`Fact::ObliqueB0`).
const OBLIQUE_B0: Condition = C::Fact { fact: Fact::ObliqueB0, is: Test::OneOf { values: &[Bool(true)] } };
/// The field strength from which `decompose.unwrap-7t` and `decompose.chi-bound-7t` fire: 7 T scanners, including those that
/// report 6.98 T (Siemens), and nothing at 3 T or below.
const DECOMPOSE_UNWRAP_FROM_T: f64 = 6.5;

/// A choice of `strength` on `basis`: `setting` should be one of `values`, the first being the
/// default.
const fn one_of(
    id: &'static str,
    when: &'static [Condition],
    setting: &'static str,
    values: &'static [Value],
    strength: Strength,
    basis: Basis,
    reason: &'static str,
    source: &'static str,
) -> Rule {
    Rule {
        id,
        when,
        setting,
        expect: Test::OneOf { values },
        default: values[0],
        unit: Unit::None,
        strength,
        basis,
        reason,
        source,
    }
}

/// A reasoned recommendation the authors make: they say why it is needed or better, and
/// `reason` says it.
const fn recommend(
    id: &'static str,
    when: &'static [Condition],
    setting: &'static str,
    values: &'static [Value],
    reason: &'static str,
    source: &'static str,
) -> Rule {
    one_of(id, when, setting, values, Strength::Recommended, Basis::Stated, reason, source)
}

/// What QSM.rs measured to be better (recorded in the method's docs).
const fn measured_better(
    id: &'static str,
    when: &'static [Condition],
    setting: &'static str,
    values: &'static [Value],
    reason: &'static str,
    source: &'static str,
) -> Rule {
    one_of(id, when, setting, values, Strength::Recommended, Basis::Measured, reason, source)
}

/// What QSM.rs measured to be better on some data but not all ([`Strength::Suggested`]): offered
/// with its reason, never preselected.
const fn suggest(
    id: &'static str,
    when: &'static [Condition],
    setting: &'static str,
    values: &'static [Value],
    reason: &'static str,
    source: &'static str,
) -> Rule {
    one_of(id, when, setting, values, Strength::Suggested, Basis::Measured, reason, source)
}

/// The original authors' setting: what their code or paper does, without saying it is needed or
/// better.
const fn reference(
    id: &'static str,
    when: &'static [Condition],
    setting: &'static str,
    values: &'static [Value],
    reason: &'static str,
    source: &'static str,
) -> Rule {
    one_of(id, when, setting, values, Strength::Reference, Basis::ReferenceChoice, reason, source)
}

/// The original authors' setting as their README or a code comment instructs it ("do X", "we
/// recommend X"), without saying why it is needed or better: still [`Kind::Reference`].
const fn reference_stated(
    id: &'static str,
    when: &'static [Condition],
    setting: &'static str,
    values: &'static [Value],
    reason: &'static str,
    source: &'static str,
) -> Rule {
    one_of(id, when, setting, values, Strength::Reference, Basis::Stated, reason, source)
}

/// A discouraged choice: `setting` should be none of `avoid`; `default` replaces it.
const fn discourage(
    id: &'static str,
    when: &'static [Condition],
    setting: &'static str,
    avoid: &'static [Value],
    default: Value,
    basis: Basis,
    reason: &'static str,
    source: &'static str,
) -> Rule {
    Rule {
        id,
        when,
        setting,
        expect: Test::NoneOf { values: avoid },
        default,
        unit: Unit::None,
        strength: Strength::Discouraged,
        basis,
        reason,
        source,
    }
}

const BET: &[Value] = &[Choice("bet")];
/// Mask inputs that are a magnitude image (not the phase-quality map).
const MAGNITUDE_INPUTS: &[Value] = &[Choice("magnitude"), Choice("magnitude-first"), Choice("magnitude-last")];
/// The reason shared by QSMART's recommended group (orchestrator decision 142, 2026-11-13):
/// Laplacian unwrapping, QSMART's echo fit and no mask erosion, recommended (preselected) together
/// when QSMART is chosen. The evidence is in the QSM.rs `pipeline::qsmart` docs (*Recommended
/// with QSMART*): on three travelling-head scans ROMEO instead of Laplacian unwrapping, with
/// QSMART's unreduced mask, put 1-1.4 ppm artefacts in a ring along the cortex (χ NRMSE from
/// QSMART's own pipeline 128-141 % Siemens, 583 % Philips, 651 % GE); a weighted echo average instead
/// of the echo fit raised the outer band's χ RMS 24-54 % in vivo and lowered χ XSIM on the
/// simulated head (0.214 against 0.223); eroding the mask by one voxel lowered it too (0.214
/// against 0.223), and avoiding erosion is what QSMART's authors built SDF for.
const QSMART_EDGE_REASON: &str = "QSMART keeps the brain's edge rather than eroding it, and relies on Laplacian unwrapping and its echo fit to handle the unreliable phase there";
/// The unwrapping and echo-fit rows of QSMART's group: each says what it does for the edge, and
/// the mask row gives the group's reason (`QSMART_EDGE_REASON`).
const QSMART_EDGE_UNWRAP_REASON: &str = "Laplacian unwrapping is not thrown off by the unreliable phase \
    at the brain's edge, which QSMART keeps in its mask";
const QSMART_EDGE_FIT_REASON: &str = "QSMART's echo fit gives the reliability map QSMART uses at the \
    brain's edge, which it keeps in its mask";
const MEDI_MASK_SOURCE: &str = "MEDI toolbox README.m (iMag = sqrt(sum(abs(iField).^2,4)); Mask = BET(iMag, ...)), \
    l. 92 and 111 in the 2020 fork at ~/code/ref/medi; BET.m calls the bet2 mex";
const DECOMPOSE_MASK_SOURCE: &str = "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §3.6 (\"The GRE \
    magnitude images of the first echo was used to mask and extract the brain tissue using ... BET\"); \
    BET's f, erosion and correction are not stated";
const MEDI_BET_SOURCE: &str = "MEDI toolbox 2024.11.26 functions/bet2/BET.m (tmp = bet2(fM, matrix_size, \
    voxel_size); fM is the double array, reshaped) and bet2.cpp's mexFunction (copies it into a volume<float> \
    voxel by voxel, no orientation); FSL fslio.c FslGetLeftRightOrder2 / read_volume's makeradiological() \
    for the flip a file gets. Measured against the mex 2026-11-10 (QSM-CI#421): identical masks as stored, \
    3,680 of 1.55 M voxels differ with the flip";
const CHI_SEP_MASK_SOURCE: &str = "χ-separation toolbox v1.1.3 Chisep_script.m:75 (mag = sqrt(sum(abs(mag_multi_echo).^2,4))), :82 (BET)";
/// The CG iteration count `pdf.cg-iterations` suggests (measured; see `PdfParams::n_cg`).
const PDF_SUGGESTED_N_CG: f64 = 300.0;
const PDF: &[Value] = &[Choice("pdf")];
const LBV: &[Value] = &[Choice("lbv")];
const VSHARP: &[Value] = &[Choice("vsharp")];
const LAPLACIAN: &[Value] = &[Choice("laplacian")];
/// Background removal that fits only a harmonic background and keeps the brain's edge, so the
/// non-harmonic phase offset a Laplacian unwrap leaves in reaches the whole brain
/// (`laplacian.non-eroding-bfr`). iSMV is not included: on QSM-CI's simulated head Laplacian + iSMV
/// without offset removal was much worse than with it (χ XSIM 0.12 against 0.25), but on 14
/// travelling-head scans with the fixed kernel (#436) it was as reproducible as ROMEO (median
/// |slope − 1| 2.8 % against 3.3 %); revisit with the full re-run.
const RIM_SENSITIVE_BFR: &[Value] = &[Choice("pdf"), Choice("lbv")];
/// Background removal that removes only a harmonic background and keeps the brain's edge, so the
/// non-harmonic phase offset of a field from one echo stays in its local field
/// (`bgremove.single-echo-offset`; BgRemovalConfig::offset_order). SHARP-type methods suppress it with their SMV high-pass.
const OFFSET_KEEPING_BFR: &[Value] = &[Choice("pdf"), Choice("ismv"), Choice("lbv")];
const ROMEO: &[Value] = &[Choice("romeo")];
const ROMEO_OR_LAPLACIAN: &[Value] = &[Choice("romeo"), Choice("laplacian")];
/// ROMEO unwraps the field map: the trigger of the ROMEO-settings rules.
const ROMEO_UNWRAPS: Condition = method("field_mapping.unwrapping_algorithm", ROMEO);
/// What the χ-separation toolbox's ROMEO call resolves to (QSM.rs unwrap::romeo docs, *Pipelines
/// that run the CLI*).
const ROMEO_CLI_SOURCE: &str = "χ-separation toolbox v1.1.3 Chisep_script.m:99-111 (mritools ROMEO.m: -p -o -m -t -k --phase-offset-correction on -q); mritools 4.7.1 romeo's settings_romeo.txt for that call (individual-unwrapping false, template 1, correct-global false, temporal-uncertain-unwrapping 0.0); QSMxT/QSM-CI#421";
const ROMEO_CLI_WEIGHTS_SOURCE: &str = "χ-separation toolbox v1.1.3 Chisep_script.m:99-111 (no -w, a magnitude given); ROMEO.jl ext/RomeoApp/caller.jl:49-55 (the default romeo becomes romeo3 with a magnitude); mritools 4.7.1 romeo's settings_romeo.txt for that call (weights: romeo3); QSMxT/QSM-CI#421";
const ROMEO_CLI_WEIGHTS_REASON: &str = "The χ-separation toolbox runs ROMEO with its default weights, which leave out phase linearity";
const ROMEO_CLI_TEMPLATE_REASON: &str = "The χ-separation toolbox's ROMEO unwraps one template echo spatially and the others from it along the echoes";
const ROMEO_CLI_TEMPLATE_ECHO_REASON: &str = "The χ-separation toolbox's ROMEO uses the first echo as its template";
const ROMEO_CLI_GLOBAL_REASON: &str = "The χ-separation toolbox's ROMEO does not correct the global 2π offset";
const ROMEO_CLI_UNCERTAIN_REASON: &str = "The χ-separation toolbox's ROMEO leaves uncertain voxels as unwrapping along the echoes gives them";
const COMPLEX_FIT: &[Value] = &[Choice("complex-fit")];
const WEIGHTED_AVG: &[Value] = &[Choice("weighted-avg")];
const CHI_SEP_TOOLBOX: &[Value] = &[Choice("chi-sep-ilsqr"), Choice("chi-sep-medi"), Choice("chi-sepnet")];
/// χ-sepnet's toolbox route (`ChiSepNetRoute::Toolbox`).
const CHI_SEPNET_TOOLBOX_ROUTE: Condition = method("separation.chi_sepnet.route", &[Choice("toolbox")]);
/// The χ-separation toolbox's taper ratio (`tukey_fac`): its script's value, which its comment
/// leaves for every manufacturer but Philips (0).
pub const CHISEP_TUKEY: f64 = 0.4;
const TUKEY_SOURCE: &str = "χ-separation toolbox v1.1.3 Chisep_script.m:69-73 \
    (\"tukey_fac = 0.4; % Recommendation: Siemens, GE: 0.4, Philips: 0\"); QSM.rs utils::tukey_window docs";
const TUKEY_NOT_PHILIPS_REASON: &str = "The χ-separation toolbox smooths the echoes with a Tukey window in k-space (taper 0.4) before anything else, except on Philips data";
const TUKEY_PHILIPS_REASON: &str = "The χ-separation toolbox uses no Tukey windowing (a taper ratio of 0) \
    for Philips data";
/// The χ-separation toolbox's iterative methods (χ-sepnet has two routes; only its toolbox route
/// is the toolbox's pipeline).
const CHI_SEP_TOOLBOX_ITERATIVE: &[Value] = &[Choice("chi-sep-ilsqr"), Choice("chi-sep-medi")];
/// QSMnetME: the χ-separation toolbox's QSM network, trained on that toolbox's pipeline.
const QSMNETME: &[Value] = &[Choice("qsmnetme")];
const STI: &[Value] = &[Choice("star"), Choice("ilsqr")];
/// Where `sti.unwrap-laplacian` does not fire: the χ-separation toolbox (ROMEO) and DECOMPOSE
/// (its own rule sets the same unwrapping).
const STI_UNWRAP_NOT: &[Value] =
    &[Choice("chi-sep-ilsqr"), Choice("chi-sep-medi"), Choice("chi-sepnet"), Choice("decompose")];
const STI_NOT_REFERENCE_NONE: &[Value] =
    &[Choice("decompose"), Choice("chi-sep-ilsqr"), Choice("chi-sep-medi"), Choice("chi-sepnet")];
const STI_GUI_MASK_SOURCE: &str = "STI Suite 3.0 QSM_GUI driven headless with every call logged, licensed MATLAB \
    R2023b, 2026-11-11 (QSM-CI#421 STI probe; thresh_tool.m l. 15-36, 84-89, 143; mythresh and \
    PolishMask are P-code, read off from their logged inputs and outputs); QSM.rs \
    utils::sti_gui_threshold, pipeline::bg_removal::polish_mask";
/// HEIDI's cone fill is on (`inversion.apply_heidi`): the trigger of the `heidi.*` rules.
/// NDI stops by FANSI `ndi_auto.m`'s criterion.
const NDI_AUTO_STOP: Condition = method("inversion.ndi.auto_stop", &[Bool(true)]);
const WHQSM_SINGLE_ECHO_REASON: &str = "A one-echo field is noisier than a multi-echo fit, and WH-QSM streaks at its default regularisation. On the simulated head cut to one echo, alpha1 2e-3 (mu1 100 times that, as the defaults pair them) raised XSIM in 7 of 8 background removal and echo cases, by 0.02-0.08, and lowered it by 0.008 in one";
const WHQSM_SINGLE_ECHO_SOURCE: &str = "QSM.rs WhQsmParams::alpha1 docs (QSM-CI simulated head cut to echo 1 or echo 2)";
const NDI_AUTO_REASON: &str = "With auto-stop, NDI runs as FANSI's auto-stopping version, whose authors use step 1, alpha 1e-6 and up to 500 iterations";
const NDI_AUTO_SOURCE: &str = "FANSI-toolbox 93044a3 Inversion/eNDI/ndi_auto.m L32-36 (alpha 1E-6), \
    L43-47 (tau 1.0), L55-59 (num_iter 500); decision 203";
const HEIDI_ON: Condition = method("inversion.apply_heidi", &[Bool(true)]);
/// Inversions with no local field to fill the cone from (the total-field and phase methods).
const HEIDI_NO_LOCAL_FIELD: &[Value] = &[
    Choice("tfi"), Choice("tgv"), Choice("qsmart"), Choice("autoqsm"), Choice("nextqsm"),
    Choice("iqsm"), Choice("iqsm-plus"),
];
/// Minimally regularised seeds other than LSQR (the reference): their k-space outside the cone
/// is near data-consistent (the HEIDI module docs, *Any seed*). RTS is one: its first step is a
/// TKD-like division outside the cone, and its TV changes only the cone.
const HEIDI_UNREGULARISED_SEEDS: &[Value] =
    &[Choice("tkd"), Choice("tsvd"), Choice("tikhonov"), Choice("ndi"), Choice("rts")];
/// Seeds whose regularisation outside the cone HEIDI would keep.
const HEIDI_REGULARISED_SEEDS: &[Value] = &[
    Choice("medi"), Choice("tv"), Choice("nltv"), Choice("fansi"), Choice("fansi-tgv"),
    Choice("l1qsm"), Choice("whqsm"), Choice("hdqsm"), Choice("amp-pe"), Choice("ilsqr"),
    Choice("star"), Choice("xqsm"), Choice("qsmnet"), Choice("qsmnet-plus"), Choice("qsmnetme"),
    Choice("qsmgan"), Choice("ir2qsm"), Choice("lpcnn"), Choice("modl-qsm"),
];
/// Upstream's error when a truncating seed's threshold is above the cone's.
const HEIDI_CONE_SOURCE: &str = "qsm_heidi computesusceptibility_heidi.m L922-923 (4592631); QSM.rs heidi.rs docs (Any seed)";

/// HEIDI's default cone threshold: the `heidi.*-cone` rules are exact for it;
/// [`heidi_seed_problem`](super::heidi_seed_problem) checks any.
const HEIDI_DEFAULT_CONE: Condition = C::Setting {
    setting: "inversion.heidi.cone_threshold",
    is: Test::Range { min: Some(0.1), max: Some(0.1) },
};

/// `heidi.<method>-cone`: a truncating seed's threshold must not be above HEIDI's cone threshold.
const fn heidi_truncation(id: &'static str, when: &'static [Condition], setting: &'static str) -> Rule {
    Rule {
        id,
        when,
        setting,
        expect: Test::Range { min: None, max: Some(0.1) },
        default: Number(0.1),
        unit: Unit::None,
        strength: Strength::Required,
        basis: Basis::Stated,
        reason: "Values the first inversion cut off would be kept as data outside HEIDI's cone; the original package stops with an error",
        source: HEIDI_CONE_SOURCE,
    }
}

const FANSI_FAMILY: &[Value] =
    &[Choice("ndi"), Choice("fansi"), Choice("fansi-tgv"), Choice("l1qsm"), Choice("whqsm")];

/// The catalogue. Each rule's reason and source are also recorded in the docs of the method it
/// is about (its "Reference pipeline" section). Rules that depend on work not yet merged are
/// listed in issue #289, not here.
pub static RULES: &[Rule] = &[
    // ---------------------------------------------------------------- Brain masking
    reference("medi.mask-bet", &[inv(&[Choice("medi")])], "masking.generator", BET,
        "MEDI's pipeline masks with FSL's brain extraction (fractional threshold 0.5) on the combined magnitude",
        "MEDI toolbox 2024.11.26 README.m:80,118; functions/bet2/bet2.cpp:136"),
    reference("tfi.mask-bet", &[inv(&[Choice("tfi")])], "masking.generator", BET,
        "TFI's in-vivo ROI is a BET brain mask",
        "Liu et al. 2017 MRM 79:2950 (TFI), Methods"),
    reference("pdf.mask-bet", &[bg(PDF)], "masking.generator", BET,
        "MEDI's PDF runs inside the brain extraction's mask",
        "MEDI toolbox 2024.11.26 README.m:118,124"),
    reference("amp-pe.mask-bet", &[inv(&[Choice("amp-pe")])], "masking.generator", BET,
        "AMP-PE's pipeline masks with brain extraction (fractional threshold 0.5) on the combined magnitude, then erodes 2 mm",
        "QSM_AMP_PE qsm_multi_echo_combined.m L71-81"),
    reference_stated("qsmnet.mask-bet", &[inv(&[Choice("qsmnet"), Choice("qsmnet-plus")])], "masking.generator", BET,
        "QSMnet's instructions extract the brain with FSL's brain extraction before making its input",
        "SNU-LIST/QSMnet README.md:64-68 (Process flow)"),
    reference("qsmgan.mask-bet", &[inv(&[Choice("qsmgan")])], "masking.generator", BET,
        "QSMGAN's training inputs were masked with FSL BET",
        "Chen et al. 2020 NeuroImage 207:116389 (QSMGAN), Methods"),
    reference("lpcnn.mask-bet", &[inv(&[Choice("lpcnn")])], "masking.generator", BET,
        "LPCNN's data were masked with FSL BET",
        "Lai et al. MICCAI 2020 (LPCNN, arXiv:2008.05024), Dataset Acquisition and Preprocessing"),
    reference("nextqsm.mask-bet", &[inv(&[Choice("nextqsm")])], "masking.generator", BET,
        "NeXtQSM's in-vivo pipeline masks with FSL BET",
        "Cognolato et al. 2023 Med. Image Anal. 84:102700 (NeXtQSM), §3.2"),
    reference("iqsm.mask-bet", &[inv(&[Choice("iqsm"), Choice("iqsm-plus")])], "masking.generator", BET,
        "iQSM's default mask is FSL's brain extraction (fractional threshold 0.5) on the first echo's magnitude",
        "sunhongfu/iQSM run.py:499-506, bet2_utils.py:47,64"),
    reference("bfrnet.mask-bet", &[bg(&[Choice("bfrnet")])], "masking.generator", BET,
        "BFRnet's in-vivo masks are FSL brain extractions (fractional threshold 0.2), eroded by 3 voxels",
        "Zhu et al. 2023 Z. Med. Phys. (BFRnet), Methods"),
    reference("chi-sep.mask-bet", &[sep(CHI_SEP_TOOLBOX)], "masking.generator", BET,
        "The χ-separation toolbox masks with brain extraction",
        "χ-separation toolbox Chisep_script.m:79-82; Kim et al. 2025 (χ-sepnet, arXiv:2409.14030) §2.1.1"),
    reference("qsmnetme.mask-bet", &[inv(QSMNETME)], "masking.generator", BET,
        "QSMnetME runs in the χ-separation toolbox, which masks with BET",
        "χ-separation toolbox Chisep_script.m:79-82; Kim et al. 2025 (χ-sepnet) §2.1.1"),
    reference("qsmart.mask-bet", &[inv(&[Choice("qsmart")])], "masking.generator", BET,
        "QSMART's authors mask with FSL's brain extraction on the bias-corrected first echo",
        "Yaghmaie et al. 2021 NeuroImage 231:117701 (QSMART) §3.1; QSMART brainmask.m l. 7-33"),
    reference("decompose.mask-bet", &[sep(&[Choice("decompose")])], "masking.generator", BET,
        "DECOMPOSE's authors mask with FSL's brain extraction",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §3.6"),
    // The rest of each toolbox's mask recipe: what BET reads, how that image is corrected, and
    // what is done to the mask after. QSMxT's `bet` preset (BET on the corrected RSS, then a
    // 2-voxel erosion) does none of these toolboxes' recipes.
    // STI Suite 3.0 QSM_GUI's "Thresholding" mask, which its iLSQR runs on (the STI pipeline is
    // the GUI's iLSQR path, decisions 15(2), 27). Its "single button" (STAR-QSM) masks with
    // Getmasking instead, which is P-code that calls no traceable function, so these rules are
    // iLSQR's only. The GUI stores the mask with only the slices up to its bounding box's last
    // (126 of 128 on the QSM-CI scan) and V-SHARP takes it so; not copied (the missing slices are
    // outside the mask), unless parity shows it matters.
    //
    // One rule says how the GUI thresholds: the level its thresh_tool starts at (graythresh on
    // the middle slice of the last echo, scaled so that slice's maximum is 256; the STI probe
    // reproduced its level and mask exactly, utils::sti_gui_threshold). Until 2026-11-12 a second
    // rule, `sti.mask-threshold`, also wanted `masking.generator = threshold` under the same
    // trigger. Both were about one choice, and a host shows "threshold" as its default threshold
    // (Otsu over the whole image, QSMxT's), so under iLSQR its Masking help said both "authors'
    // setting: Otsu threshold" and "differs from thresh_tool's starting level" (orchestrator
    // decision 112). The threshold method now reads `none` on a section that is not a threshold
    // ([`current`]), so this rule alone fires on a BET mask as well, and its value says the whole
    // thing. `no_two_rules_on_one_choice_disagree` keeps it that way.
    reference("sti.mask-threshold-gui", &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        "masking.threshold_method", &[Choice("sti-gui")],
        "STI Suite's GUI masks the magnitude above the level its threshold tool starts at",
        STI_GUI_MASK_SOURCE),
    reference("sti.mask-input", &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB], "masking.input",
        &[Choice("magnitude-last")], "STI Suite's GUI thresholds the last echo's magnitude",
        STI_GUI_MASK_SOURCE),
    reference("sti.mask-no-correction", &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        "masking.inhomogeneity_correction", &[Choice("none")],
        "STI Suite's GUI thresholds the magnitude as loaded, with no bias-field correction", STI_GUI_MASK_SOURCE),
    reference("sti.mask-largest-component", &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        "masking.largest_component", &[Bool(true)],
        "STI Suite's GUI keeps the largest connected piece of the thresholded mask",
        STI_GUI_MASK_SOURCE),
    reference("sti.mask-imfill", &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        "masking.imfill", &[Bool(true)],
        "STI Suite's GUI fills every hole in that piece", STI_GUI_MASK_SOURCE),
    reference("sti.mask-no-erosion", &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        "masking.erosion", &[Number(0.0)],
        "STI Suite's GUI does not erode its mask; V-SHARP erodes it later", STI_GUI_MASK_SOURCE),
    reference("medi.mask-input", &[inv(&[Choice("medi")])], "masking.input", &[Choice("magnitude")],
        "The MEDI toolbox runs its brain extraction on the magnitude combined over echoes",
        MEDI_MASK_SOURCE),
    reference("medi.mask-no-correction", &[inv(&[Choice("medi")])], "masking.inhomogeneity_correction",
        &[Choice("none")], "The MEDI toolbox runs brain extraction on the magnitude as read, with no bias-field correction",
        MEDI_MASK_SOURCE),
    reference("medi.mask-no-erosion", &[inv(&[Choice("medi")])], "masking.erosion", &[Number(0.0)],
        "The MEDI toolbox uses the brain mask as it is, without eroding it", MEDI_MASK_SOURCE),
    reference("medi.bet-as-stored", &[inv(&[Choice("medi")])], "masking.bet.orientation", &[Choice("as-stored")],
        "The MEDI toolbox runs brain extraction on the image as stored, while FSL's own tool flips a neurologically stored image first; the two masks differ slightly at the brain's edge",
        MEDI_BET_SOURCE),
    reference("chi-sep.mask-input", &[sep(CHI_SEP_TOOLBOX)], "masking.input", &[Choice("magnitude")],
        "The χ-separation toolbox runs brain extraction on the magnitude combined over echoes",
        CHI_SEP_MASK_SOURCE),
    reference("chi-sep.mask-no-correction", &[sep(CHI_SEP_TOOLBOX)], "masking.inhomogeneity_correction",
        &[Choice("none")], "The χ-separation toolbox runs brain extraction on the magnitude as read, with no bias-field correction",
        CHI_SEP_MASK_SOURCE),
    reference("chi-sep.mask-no-erosion", &[sep(CHI_SEP_TOOLBOX)], "masking.erosion", &[Number(0.0)],
        "The χ-separation toolbox uses the brain mask as it is, without eroding it", CHI_SEP_MASK_SOURCE),
    reference("chi-sep.bet-as-stored", &[sep(CHI_SEP_TOOLBOX)], "masking.bet.orientation", &[Choice("as-stored")],
        "The χ-separation toolbox runs brain extraction on the image as stored, while FSL's own tool flips a neurologically stored image first",
        "χ-separation toolbox v1.1.3 Chisep_script.m:82 (mask_brain = BET(mag, matrix_size, voxel_size)), \
         which is MEDI's BET.m and bet2 mex (see medi.bet-as-stored)"),
    // DECOMPOSE's paper describes BET on the first echo's magnitude and nothing more: no
    // correction before it and no erosion after it are stated, so none is what its pipeline runs.
    reference("decompose.mask-input", &[sep(&[Choice("decompose")])], "masking.input",
        &[Choice("magnitude-first")], "DECOMPOSE's authors run brain extraction on the first echo's magnitude",
        DECOMPOSE_MASK_SOURCE),
    reference("decompose.mask-no-correction", &[sep(&[Choice("decompose")])],
        "masking.inhomogeneity_correction", &[Choice("none")],
        "DECOMPOSE's authors describe no bias-field correction before brain extraction",
        DECOMPOSE_MASK_SOURCE),
    reference("decompose.mask-no-erosion", &[sep(&[Choice("decompose")])], "masking.erosion", &[Number(0.0)],
        "DECOMPOSE's authors describe no erosion of the brain mask",
        DECOMPOSE_MASK_SOURCE),
    reference("qsmart.mask-input", &[inv(&[Choice("qsmart")])], "masking.input", &[Choice("magnitude-first")],
        "QSMART runs brain extraction on the first echo's magnitude",
        "QSMART brainmask.m l. 7"),
    reference("qsmart.mask-n4", &[inv(&[Choice("qsmart")])], "masking.inhomogeneity_correction",
        &[Choice("n4")], "QSMART corrects the first echo's magnitude with ANTs' N4 before brain extraction",
        "QSMART brainmask.m l. 10-11"),
    reference("qsmart.mask-n4-make-nii", &[inv(&[Choice("qsmart")])], "masking.n4_geometry",
        &[Choice("make-nii")], "QSMART gives N4 the magnitude with a simplified, axis-aligned image header, which slightly changes N4's correction",
        "QSMART brainmask.m l. 8-11 (make_nii(mag1_sos, vox); save_nii; N4BiasFieldCorrection -i mag1_sos.nii)"),
    reference("qsmart.bet-f", &[inv(&[Choice("qsmart")])], "masking.bet.fractional_intensity",
        &[Number(0.2)], "QSMART runs brain extraction with a fractional threshold of 0.2", "QSMART brainmask.m l. 14"),
    // brainmask.m l. 24-33, after BET: the threshold on BET's brain image (v1.0's fixed 100,
    // adaptive_threshold 0), the majority filter, and a closing with strel('sphere', 2).
    // The threshold is a fixed intensity, so it only means what QSMART meant on the image QSMART
    // applies it to: the N4-corrected magnitude BET ran on (orchestrator decision 142, 2026-11-13).
    // On a makehomogeneous-corrected magnitude (values near 1) or the phase-quality map (0 to 1)
    // it removes every voxel, so the rule needs N4 and a magnitude input chosen first; a host that
    // follows the rules offers it once they are (QSMART's pipeline sets them before it). Measured
    // on Bunya (qsmart-refs, 2026-11-13): with makehomogeneous or the phase-quality input the
    // threshold of 100 left an empty mask and the run stopped on every scan; with N4 on the first
    // echo it removed the dark edge on the Siemens scan only. It still empties the mask of a
    // magnitude whose values are all below 100 (QSM-CI's simulated head, maximum ~60); QSMxT
    // refuses an empty mask with a plain message. A threshold that does not depend on the
    // magnitude's scale is a possible later option, not QSMART's.
    reference("qsmart.mask-threshold",
        &[inv(&[Choice("qsmart")]), method("masking.inhomogeneity_correction", &[Choice("n4")]),
          method("masking.input", MAGNITUDE_INPUTS)],
        "masking.min_intensity",
        &[Number(100.0)], "QSMART removes mask voxels whose bias-corrected magnitude is below 100",
        "QSMART brainmask.m l. 24-29; Demo_QSMART.m l. 35, 38"),
    reference("qsmart.mask-majority", &[inv(&[Choice("qsmart")])], "masking.majority", &[Bool(true)],
        "QSMART smooths its mask with a 3×3×3 majority filter", "QSMART brainmask.m l. 30; bwmorph3(mask, 'majority')"),
    reference("qsmart.mask-close", &[inv(&[Choice("qsmart")])], "masking.close_radius", &[Number(2.0)],
        "QSMART closes its mask with a ball of radius 2 voxels",
        "QSMART brainmask.m l. 31-33; Demo_QSMART.m l. 36; sph_radius1 = 2"),
    // One of QSMART's recommended group (`QSMART_EDGE_REASON`, decision 142): its authors give
    // the reason (Stated, decision 102), and QSM.rs's measurement agrees on the simulated head.
    recommend("qsmart.mask-no-erosion", &[inv(&[Choice("qsmart")])], "masking.erosion", &[Number(0.0)],
        QSMART_EDGE_REASON,
        "QSMART brainmask.m l. 7-33; Yaghmaie et al. 2021 NeuroImage 231:117701 §1, §5; \
         QSM.rs pipeline::qsmart docs (Recommended with QSMART)"),
    Rule {
        id: "mindgrab.wasm-heap",
        when: &[method("masking.generator", &[Choice("mindgrab")]), ON_WASM],
        setting: "masking.generator",
        expect: Test::NoneOf { values: &[Choice("mindgrab")] },
        default: Choice("bet"),
        unit: Unit::None,
        strength: Strength::Required,
        basis: Basis::Measured,
        reason: "MindGrab always runs a whole 256³ volume and cannot be tiled; its WASM peak \
                 (about 5.6 GB) exceeds a 4 GiB heap",
        source: "QSM.rs models registry (mindgrab memory figures) and bet::mindgrab docs",
    },
    Rule {
        id: "hd-bet.wasm-heap",
        when: &[
            method("masking.generator", &[Choice("hd-bet")]),
            ON_WASM,
            fact_at_least(Fact::HdBetWasmBytes, (WASM32_HEAP_BYTES + 1) as f64),
        ],
        setting: "masking.hd_bet.inference",
        expect: Test::OneOf { values: &[Choice("low-memory")] },
        default: Choice("low-memory"),
        unit: Unit::None,
        strength: Strength::Required,
        basis: Basis::Measured,
        reason: "The configured HD-BET step needs more than a 4 GiB WASM heap on this scan; 128×128×64 sliding windows peak at about 1.6 GB and agree with the trained patch size at Dice ≈0.99",
        source: "QSM.rs bet::hdbet, HdBetParams::low_memory and hd_bet_memory_bytes (#280)",
    },
    // ---------------------------------------------------------------- Segmentation
    Rule {
        id: "synthseg.wasm-windows",
        when: &[method("segmentation.inference", &[Choice("full-volume")]), ON_WASM],
        setting: "segmentation.inference",
        expect: Test::NoneOf { values: &[Choice("full-volume")] },
        default: Choice("low-memory"),
        unit: Unit::None,
        strength: Strength::Required,
        basis: Basis::Measured,
        reason: "SynthSeg's whole-volume pass needs 6–12 GB on 1 mm head scans; no whole-volume \
                 setting fits a 4 GB WASM heap",
        source: "QSM.rs segment::synthseg module docs and SynthSegInference::LOW_MEMORY (#281)",
    },
    Rule {
        id: "synthseg.wasm-128-window",
        when: &[
            C::Setting {
                setting: "segmentation.inference.patch",
                is: Test::Range { min: Some(128.0), max: None },
            },
            ON_WASM,
            fact_at_least(Fact::SynthSegNetworkVoxels, (192 * 256 * 128 + 1) as f64),
        ],
        setting: "segmentation.inference.patch",
        expect: Test::Range { min: None, max: Some(96.0) },
        default: Number(96.0),
        unit: Unit::Voxels,
        strength: Strength::Required,
        basis: Basis::Measured,
        reason: "128³ SynthSeg windows took a 192×256×128 grid to 3.83 GB of the 4 GB WASM heap; \
                 a larger grid does not fit, 96³ windows do",
        source: "QSM.rs SynthSegInference::LOW_MEMORY docs (#281)",
    },
    // ---------------------------------------------------------------- Phase unwrapping
    discourage("fansi.no-laplacian-multi-echo", &[inv(FANSI_FAMILY), MULTI_ECHO],
        "field_mapping.unwrapping_algorithm", LAPLACIAN, Choice("romeo"), Basis::Stated,
        "FANSI's authors advise against Laplacian unwrapping for multi-echo data: it removes \
         harmonic components of the phase",
        "FANSI-toolbox script_DICOM_Philips.m L196-197 (93044a3)"),
    reference_stated("qsmnet.unwrap-laplacian", &[inv(&[Choice("qsmnet"), Choice("qsmnet-plus")])],
        "field_mapping.unwrapping_algorithm", LAPLACIAN,
        "QSMnet's README instructs Laplacian phase unwrapping (STI Suite)",
        "SNU-LIST/QSMnet README.md:64-68 (Process flow)"),
    reference("autoqsm.unwrap-laplacian", &[inv(&[Choice("autoqsm")])],
        "field_mapping.unwrapping_algorithm", LAPLACIAN,
        "AutoQSM was trained on Laplacian-unwrapped total phase",
        "Wei et al. 2019 NeuroImage 201:116064 (AutoQSM), Methods"),
    reference("qsmgan.unwrap-laplacian", &[inv(&[Choice("qsmgan")])],
        "field_mapping.unwrapping_algorithm", LAPLACIAN,
        "QSMGAN's training inputs were Laplacian-unwrapped",
        "Chen et al. 2020 NeuroImage 207:116389 (QSMGAN), Methods"),
    reference("decompose.unwrap-laplacian", &[sep(&[Choice("decompose")])],
        "field_mapping.unwrapping_algorithm", LAPLACIAN,
        "DECOMPOSE's authors unwrap each echo with STI Suite's Laplacian unwrapping",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §3.6"),
    reference("chi-sep.unwrap-romeo", &[sep(CHI_SEP_TOOLBOX)],
        "field_mapping.unwrapping_algorithm", ROMEO,
        "The χ-separation toolbox and χ-sepnet unwrap each echo with ROMEO",
        "χ-separation toolbox Chisep_script.m:99-111; Kim et al. 2025 (χ-sepnet) §2.1.1"),
    reference("qsmnetme.unwrap-romeo", &[inv(QSMNETME)],
        "field_mapping.unwrapping_algorithm", ROMEO,
        "QSMnetME's toolbox unwraps each echo with ROMEO",
        "χ-separation toolbox Chisep_script.m:99-111; Kim et al. 2025 (χ-sepnet) §2.1.1"),
    // The toolbox runs mritools' `romeo` command line with no -w, -i, -g, --template or
    // --temporal-uncertain-unwrapping: the CLI's settings (RomeoParams::romeo_cli). Measured on the
    // QSM-CI in-vivo travelling-head scan (QSMxT/QSM-CI#421): total field 23 % NRMSE from the
    // toolbox's with QSMxT's ROMEO settings, 0.00 % with these.
    reference("chi-sep.romeo-weights", &[sep(CHI_SEP_TOOLBOX), ROMEO_UNWRAPS],
        "field_mapping.romeo.weights", &[Choice("romeo3")], ROMEO_CLI_WEIGHTS_REASON, ROMEO_CLI_WEIGHTS_SOURCE),
    reference("chi-sep.romeo-template", &[sep(CHI_SEP_TOOLBOX), ROMEO_UNWRAPS, MULTI_ECHO],
        "field_mapping.romeo.individual", &[Bool(false)], ROMEO_CLI_TEMPLATE_REASON, ROMEO_CLI_SOURCE),
    reference("chi-sep.romeo-template-echo", &[sep(CHI_SEP_TOOLBOX), ROMEO_UNWRAPS, MULTI_ECHO],
        "field_mapping.romeo.template", &[Number(1.0)], ROMEO_CLI_TEMPLATE_ECHO_REASON, ROMEO_CLI_SOURCE),
    reference("chi-sep.romeo-no-global-correction", &[sep(CHI_SEP_TOOLBOX), ROMEO_UNWRAPS],
        "field_mapping.romeo.correct_global", &[Bool(false)], ROMEO_CLI_GLOBAL_REASON, ROMEO_CLI_SOURCE),
    reference("chi-sep.romeo-no-uncertain-rewrap", &[sep(CHI_SEP_TOOLBOX), ROMEO_UNWRAPS, MULTI_ECHO],
        "field_mapping.romeo.temporal_uncertain_unwrapping", &[Number(0.0)], ROMEO_CLI_UNCERTAIN_REASON,
        ROMEO_CLI_SOURCE),
    reference("qsmnetme.romeo-weights", &[inv(QSMNETME), ROMEO_UNWRAPS],
        "field_mapping.romeo.weights", &[Choice("romeo3")], ROMEO_CLI_WEIGHTS_REASON, ROMEO_CLI_WEIGHTS_SOURCE),
    reference("qsmnetme.romeo-template", &[inv(QSMNETME), ROMEO_UNWRAPS, MULTI_ECHO],
        "field_mapping.romeo.individual", &[Bool(false)], ROMEO_CLI_TEMPLATE_REASON, ROMEO_CLI_SOURCE),
    reference("qsmnetme.romeo-template-echo", &[inv(QSMNETME), ROMEO_UNWRAPS, MULTI_ECHO],
        "field_mapping.romeo.template", &[Number(1.0)], ROMEO_CLI_TEMPLATE_ECHO_REASON, ROMEO_CLI_SOURCE),
    reference("qsmnetme.romeo-no-global-correction", &[inv(QSMNETME), ROMEO_UNWRAPS],
        "field_mapping.romeo.correct_global", &[Bool(false)], ROMEO_CLI_GLOBAL_REASON, ROMEO_CLI_SOURCE),
    reference("qsmnetme.romeo-no-uncertain-rewrap", &[inv(QSMNETME), ROMEO_UNWRAPS, MULTI_ECHO],
        "field_mapping.romeo.temporal_uncertain_unwrapping", &[Number(0.0)], ROMEO_CLI_UNCERTAIN_REASON,
        ROMEO_CLI_SOURCE),
    // Scoped out of DECOMPOSE too: `decompose.unwrap-laplacian` sets the same unwrapping and names
    // STI Suite's in its reason, so the two would only repeat each other.
    // Scoped out of the χ-separation toolbox: it runs STI Suite's iLSQR (`chi-sep-*.qsm-ilsqr`)
    // but unwraps with ROMEO (`chi-sep.unwrap-romeo`), so this rule is not its pipeline's.
    reference("sti.unwrap-laplacian", &[inv(STI), unless_sep(STI_UNWRAP_NOT), NOT_UKB],
        "field_mapping.unwrapping_algorithm", LAPLACIAN,
        "STI Suite unwraps each echo with its Laplacian unwrapping",
        "STI Suite 3.0 QSM_GUI, probed headless (recorded in QSM.rs laplacian.rs docs)"),
    reference("sti.laplacian-solver",
        &[inv(STI), method("field_mapping.unwrapping_algorithm", LAPLACIAN), NOT_UKB],
        "field_mapping.laplacian_solver", &[Choice("fft-12")],
        "STI Suite's Laplacian unwrapping is FFT-based, with 12 voxels of padding",
        "STI Suite 3.0 MRPhaseUnwrap, probed (recorded in QSM.rs LaplacianSolver::Fft docs)"),
    reference("sti.unwrap-unmasked",
        &[inv(STI), method("field_mapping.unwrapping_algorithm", LAPLACIAN), NOT_UKB],
        "field_mapping.laplacian_unmasked", &[Bool(true)],
        "STI Suite's Laplacian unwrapping runs on the raw wrapped phase, not on phase masked first",
        "STI Suite 3.0 QSM_GUI, probed headless (recorded in QSM.rs laplacian.rs docs)"),
    reference("sti.no-phase-offset-removal",
        &[inv(STI), method("field_mapping.unwrapping_algorithm", LAPLACIAN), MULTI_ECHO, NOT_UKB],
        "field_mapping.phase_offset_removal", &[Bool(false)],
        "STI Suite unwraps each echo's phase as it is, with no phase-offset removal first",
        "STI Suite 3.0 QSM_GUI, probed headless (recorded in QSM.rs laplacian.rs docs)"),
    // One of QSMART's recommended group (`QSMART_EDGE_REASON`, decision 142), measured.
    measured_better("qsmart.unwrap-laplacian", &[inv(&[Choice("qsmart")])],
        "field_mapping.unwrapping_algorithm", LAPLACIAN, QSMART_EDGE_UNWRAP_REASON,
        "QSMART Demo_QSMART.m l. 32; unwrap_phase.m l. 5-10; QSM.rs pipeline::qsmart docs \
         (Recommended with QSMART)"),
    reference("qsmart.laplacian-solver",
        &[inv(&[Choice("qsmart")]), method("field_mapping.unwrapping_algorithm", LAPLACIAN)],
        "field_mapping.laplacian_solver", &[Choice("mirror")],
        "QSMART's Laplacian unwrapping solves on a mirrored copy of the volume",
        "QSMART unwrap_phase.m l. 5-10, lapunwrap.m"),
    reference("qsmart.unwrap-unmasked",
        &[inv(&[Choice("qsmart")]), method("field_mapping.unwrapping_algorithm", LAPLACIAN)],
        "field_mapping.laplacian_unmasked", &[Bool(true)],
        "QSMART unwraps each echo's raw phase over the whole volume, and its echo fit fits every voxel",
        "QSMART unwrap_phase.m l. 5-10; echofit.m"),
    reference("qsmart.no-phase-offset-removal",
        &[inv(&[Choice("qsmart")]), method("field_mapping.unwrapping_algorithm", LAPLACIAN), MULTI_ECHO],
        "field_mapping.phase_offset_removal", &[Bool(false)],
        "QSMART unwraps each echo's raw phase, with no phase-offset removal first",
        "QSMART QSMART.m l. 26; unwrap_phase.m l. 5-10"),
    // ---------------------------------------------------------------- Field mapping
    // One of QSMART's recommended group (`QSMART_EDGE_REASON`, decision 142), measured.
    measured_better("qsmart.field-echofit", &[inv(&[Choice("qsmart")])],
        "field_mapping.b0_estimation", &[Choice("qsmart-echofit")], QSMART_EDGE_FIT_REASON,
        "QSMART QSMART.m l. 26; echofit.m; QSM.rs pipeline::qsmart docs (Recommended with QSMART)"),
    reference("qsmart.fit-threshold",
        &[inv(&[Choice("qsmart")]), method("field_mapping.b0_estimation", &[Choice("qsmart-echofit")])],
        "field_mapping.b0_estimation.qsmart_fit_threshold", &[Choice("absolute-40")],
        "QSMART's example run marks voxels whose echo-fit residual is above 40 as unreliable",
        "QSMART Demo_QSMART.m l. 38, 46; echofit.m l. 96-101; QSMART_toolbox_v1.0 demo, adaptive_threshold 0"),
    reference("sti.echo-combination", &[inv(STI), MULTI_ECHO, NOT_UKB],
        "field_mapping.b0_estimation", WEIGHTED_AVG,
        "STI Suite sums the unwrapped echoes and divides by the summed echo times",
        "STI Suite 3.0 QSM_GUI, probed headless (recorded in QSM.rs star.rs docs)"),
    // Scoped out of the χ-separation toolbox, which weights the echoes its own way
    // (`chi-sep.echo-weights`).
    reference("sti.echo-weights", &[inv(STI), MULTI_ECHO, unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        "field_mapping.b0_estimation.weighting", &[Choice("tes")],
        "Dividing the summed phase by the summed echo times weights each echo's field by its echo time",
        "STI Suite 3.0 QSM_GUI, probed headless (recorded in QSM.rs star.rs docs)"),
    // Laplacian too since 2026-11-18 (decision 192): Laplacian unwrapping removes only the
    // harmonic part of an echo's phase offset, so the rest stays in the field (QSM.rs
    // pipeline::field_mapping docs, *Phase offsets and Laplacian unwrapping*).
    recommend("field-mapping.phase-offsets",
        &[method("field_mapping.b0_estimation", WEIGHTED_AVG),
          method("field_mapping.unwrapping_algorithm", ROMEO_OR_LAPLACIAN), MULTI_ECHO],
        "field_mapping.phase_offset_removal", &[Bool(true)],
        "The B0 fit's authors state that phase offsets must be removed first, and ROMEO removes them for multi-echo data. Laplacian unwrapping removes only part of them, and the rest stays in the field map",
        "MriResearchTools.jl romeofunctions.jl:3-7; ROMEO.jl caller.jl:80-91; QSM.rs \
         pipeline::field_mapping docs (Phase offsets and Laplacian unwrapping)"),
    Rule {
        id: "field-mapping.phase-offset-sigma",
        when: &[method("field_mapping.phase_offset_removal", &[Bool(true)])],
        setting: "field_mapping.phase_offset_sigma_mm",
        expect: Test::OneOf { values: &[Value::Vector(&super::config::ROMEO_CLI_PHASE_OFFSET_SIGMA_MM)] },
        default: Value::Vector(&super::config::ROMEO_CLI_PHASE_OFFSET_SIGMA_MM),
        unit: Unit::Mm,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "The ROMEO command line smooths the MCPC-3D-S phase offsets with σ = 7 mm per axis",
        source: "ROMEO.jl 08776d4 argparse.jl l. 79-84, 217-224; caller.jl l. 137-138 (#293)",
    },
    discourage("field-mapping.bipolar-needs-three-echoes",
        &[method("field_mapping.bipolar_correction", &[Bool(true)]), fact_at_most(Fact::EchoCount, 2.0)],
        "field_mapping.bipolar_correction", &[Bool(true)], Bool(false), Basis::Stated,
        "Bipolar correction needs echoes 1–3; with fewer it is skipped",
        "ROMEO.jl argparse.jl:71-76; MriResearchTools.jl mcpc3ds.jl:110-119"),
    // QSM.rs#439, decision 192. Measured 2026-11-09 (v11, Laplacian without offset removal against
    // ROMEO with it: QSM-CI simulated head RTS χ XSIM, travelling heads inter-scanner median |a−1|)
    // and 2026-11-18 (simulated head, Laplacian with and without offset removal). The error was
    // first put down to the mask rim; on the simulated head it is the phase offset that Laplacian
    // unwrapping leaves in (pipeline::field_mapping docs, *Phase offsets and Laplacian unwrapping*).
    discourage("laplacian.non-eroding-bfr",
        &[bg(RIM_SENSITIVE_BFR), method("field_mapping.unwrapping_algorithm", LAPLACIAN), MULTI_ECHO],
        "field_mapping.phase_offset_removal", &[Bool(false)], Bool(true), Basis::Measured,
        "Laplacian unwrapping without phase-offset removal leaves part of each echo's offset in the field, which PDF and LBV keep. On the simulated head this more than halved the susceptibility map's similarity to the truth",
        "QSM.rs#439 (QSM-CI simulated head and harmonization travelling heads, v11); QSM.rs \
         pipeline::field_mapping docs (Phase offsets and Laplacian unwrapping)"),
    // A field from one echo (a single-echo scan, or each echo of a per-echo QSM) keeps the echo's
    // initial phase, which PDF, iSMV and LBV leave in the local field. Per-echo QSM: decided
    // 2026-12-24, measured 2026-12-23 (BgRemovalConfig::offset_order docs).
    Rule {
        id: "bgremove.single-echo-offset",
        when: &[bg(OFFSET_KEEPING_BFR), ONE_ECHO_PER_QSM],
        setting: "bg_removal.offset_order",
        expect: Test::Range { min: Some(3.0), max: None },
        default: Number(3.0),
        unit: Unit::None,
        strength: Strength::Recommended,
        basis: Basis::Measured,
        reason: "A field from one echo (a single-echo scan, or each echo of a QSM per echo) keeps the \
                 echo's initial phase, which PDF, iSMV and LBV leave in the local field and the \
                 inversion turns into a smooth bright or dark centre in χ. Removing a cubic from the \
                 local field took most of it out on the simulated head, where the second echo's XSIM \
                 rose from 0.11–0.14 to 0.18–0.29, and the mean of four per-echo maps' from 0.09–0.11 \
                 to 0.16–0.26",
        source: "QSM.rs BgRemovalConfig::offset_order docs",
    },
    // The complex fit runs no offset removal; with bipolar correction on it is MEDI's bipolar fit.
    discourage("field-mapping.bipolar-needs-offset-removal",
        &[method("field_mapping.bipolar_correction", &[Bool(true)]),
          method("field_mapping.phase_offset_removal", &[Bool(false)]),
          C::Unless { setting: "field_mapping.b0_estimation", is: Test::OneOf { values: COMPLEX_FIT } }],
        "field_mapping.bipolar_correction", &[Bool(true)], Bool(false), Basis::Implementation,
        "Bipolar correction is part of the phase-offset removal (MCPC-3D-S); with that off it is skipped",
        "MriResearchTools.jl mcpc3ds.jl:55; QSM.rs pipeline::field_mapping docs"),
    // MEDI's README.m unwraps Fit_ppm_complex's field with unwrapPhase. ROMEO stays the default
    // unwrapper (QSMxT's too); this is only the authors' pairing, offered when the complex fit is
    // chosen and never preselected (2026-11-04).
    reference("complex-fit.unwrap-region-growing", &[method("field_mapping.b0_estimation", COMPLEX_FIT)],
        "field_mapping.unwrapping_algorithm", &[Choice("medi-region-growing")],
        "MEDI's pipeline unwraps its complex echo fit's field with its region-growing unwrapping, guided by the combined magnitude",
        "MEDI toolbox 2024.11.26 README.m:80-95; functions/unwrapPhase.m, mexUnwrap.c (QSM.rs \
         unwrap::medi_region_growing docs)"),
    // Fit_ppm_complex_TE's temporal unwrapping assumes the field is under pi per first echo
    // spacing; above it the fit is biased on uneven echoes (measured; QSM.rs
    // utils::fit_ppm_complex_te docs). Decided 2026-12-15: keep the complex fit available there,
    // discouraged.
    discourage("complex-fit.uneven-echoes", &[method("field_mapping.b0_estimation", COMPLEX_FIT), UNEVEN_ECHOES],
        "field_mapping.b0_estimation", COMPLEX_FIT, Choice("weighted-avg"), Basis::Measured,
        "With unevenly spaced echoes, MEDI's complex fit is biased wherever the field exceeds half a cycle per first \
         echo spacing, 1/(2(TE2 - TE1)) Hz (0.69 ppm at 3 T for a 5.67 ms first spacing), off by 0.08 ppm in a \
         noise-free test. Unwrapping the echoes and combining them, as the weighted average does, has no such limit",
        "QSM.rs utils::fit_ppm_complex_te docs (Fields over pi per first echo spacing; measured 2026-12-14); \
         MEDI toolbox 2024.11.26 Fit_ppm_complex_TE.m:45-70"),
    reference("medi.field-complex-fit", &[inv(&[Choice("medi")])],
        "field_mapping.b0_estimation", COMPLEX_FIT,
        "MEDI's field map and its noise map both come from its complex echo fit",
        "MEDI toolbox 2024.11.26 README.m:87,140; dataterm_mask.m:23-27; Fit_ppm_complex gives the field and N_std"),
    reference("pdf.field-complex-fit", &[bg(PDF)],
        "field_mapping.b0_estimation", COMPLEX_FIT,
        "PDF weights the field by the noise map from MEDI's complex echo fit",
        "MEDI toolbox 2024.11.26 README.m:87,124; PDF.m:74-76"),
    reference("r2star-qsm.field-complex-fit", &[sep(&[Choice("r2star-qsm")])],
        "field_mapping.b0_estimation", COMPLEX_FIT,
        "R2*-QSM's field was a nonlinear complex fit",
        "Dimov et al. 2022 Tomography 8:1544, Methods"),
    reference("amp-pe.echo-combination", &[inv(&[Choice("amp-pe")]), MULTI_ECHO],
        "field_mapping.b0_estimation", WEIGHTED_AVG,
        "AMP-PE's pipeline averages φ/TE over the echoes",
        "QSM_AMP_PE qsm_multi_echo_combined.m L100-104"),
    reference("amp-pe.echo-weights", &[inv(&[Choice("amp-pe")]), MULTI_ECHO],
        "field_mapping.b0_estimation.weighting", &[Choice("average")],
        "AMP-PE's average of φ/TE is unweighted",
        "QSM_AMP_PE qsm_multi_echo_combined.m L100-104"),
    reference("qsmnet.echo-combination", &[inv(&[Choice("qsmnet"), Choice("qsmnet-plus")]), MULTI_ECHO],
        "field_mapping.b0_estimation", WEIGHTED_AVG,
        "QSMnet's input is the summed phase over the summed echo times",
        "SNU-LIST/QSMnet save_input_data_for_QSMnet.m:22"),
    reference("qsmnet.echo-weights", &[inv(&[Choice("qsmnet"), Choice("qsmnet-plus")]), MULTI_ECHO],
        "field_mapping.b0_estimation.weighting", &[Choice("tes")],
        "Dividing the summed phase by the summed echo times weights each echo's field by its echo time",
        "SNU-LIST/QSMnet save_input_data_for_QSMnet.m:22"),
    reference("autoqsm.echo-combination", &[inv(&[Choice("autoqsm")]), MULTI_ECHO],
        "field_mapping.b0_estimation", WEIGHTED_AVG,
        "AutoQSM's input is the summed phase over the summed echo times",
        "Wei et al. 2019 NeuroImage 201:116064 (AutoQSM), Methods"),
    reference("autoqsm.echo-weights", &[inv(&[Choice("autoqsm")]), MULTI_ECHO],
        "field_mapping.b0_estimation.weighting", &[Choice("tes")],
        "Dividing the summed phase by the summed echo times weights each echo's field by its echo time",
        "Wei et al. 2019 NeuroImage 201:116064 (AutoQSM), Methods"),
    reference("chi-sep.echo-combination", &[sep(CHI_SEP_TOOLBOX), MULTI_ECHO],
        "field_mapping.b0_estimation", WEIGHTED_AVG,
        "The χ-separation toolbox combines the unwrapped echoes by a weighted average",
        "χ-separation toolbox Chisep_script.m:113-123; Kim et al. 2025 (χ-sepnet) §2.1.1"),
    reference("chi-sep.echo-weights", &[sep(CHI_SEP_TOOLBOX), MULTI_ECHO],
        "field_mapping.b0_estimation.weighting", &[Choice("assumed-decay")],
        "The χ-separation toolbox weights the echoes by TE·exp(−TE/T2*) with T2* = 40 ms",
        "χ-separation toolbox Chisep_script.m:113-123"),
    reference("qsmnetme.echo-combination", &[inv(QSMNETME), MULTI_ECHO],
        "field_mapping.b0_estimation", WEIGHTED_AVG,
        "QSMnetME's toolbox combines the unwrapped echoes by a weighted average",
        "χ-separation toolbox Chisep_script.m:113-123; Kim et al. 2025 (χ-sepnet) §2.1.1"),
    reference("qsmnetme.echo-weights", &[inv(QSMNETME), MULTI_ECHO],
        "field_mapping.b0_estimation.weighting", &[Choice("assumed-decay")],
        "QSMnetME's toolbox weights the echoes by TE·exp(−TE/T2*) with T2* = 40 ms",
        "χ-separation toolbox Chisep_script.m:113-123"),
    // ---------------------------------------------------------------- Background field removal
    reference("hdqsm.bg-pdf", &[inv(&[Choice("hdqsm")])], "bg_removal.algorithm", PDF,
        "HD-QSM's in-vivo pipeline removes the background with PDF",
        "Lambert et al. 2022 MRM 88:1600 (HD-QSM), §3.3"),
    reference("amp-pe.bg-pdf", &[inv(&[Choice("amp-pe")])], "bg_removal.algorithm", PDF,
        "AMP-PE's pipeline removes the background with PDF",
        "QSM_AMP_PE README (Overview, step 4); qsm_multi_echo_combined.m L112-139"),
    reference("lsqr.bg-sharp", &[inv(&[Choice("lsqr")])], "bg_removal.algorithm",
        &[Choice("sharp")],
        "The HEIDI package inverts a local field from SHARP",
        "qsm_heidi makefile L16-23, def.sh (4592631)"),
    reference("rts.bg-vsharp", &[inv(&[Choice("rts")])], "bg_removal.algorithm", VSHARP,
        "RTS's author's toolbox, QSM.jl, runs V-SHARP before it",
        "QSM.jl README.md:49 (fde4b92)"),
    reference("xqsm.bg-resharp", &[inv(&[Choice("xqsm")])], "bg_removal.algorithm", &[Choice("resharp")],
        "xQSM's in-vivo pipeline removes the background with RESHARP",
        "Gao et al. 2021 NMR Biomed 34:e4461 (xQSM), in-vivo experiments"),
    reference_stated("qsmnet.bg-vsharp", &[inv(&[Choice("qsmnet"), Choice("qsmnet-plus")])], "bg_removal.algorithm",
        VSHARP, "QSMnet's README instructs 3D V-SHARP (STI Suite) background removal",
        "SNU-LIST/QSMnet README.md:64-68 (Process flow), :75"),
    reference("qsmgan.bg-vsharp", &[inv(&[Choice("qsmgan")])], "bg_removal.algorithm", VSHARP,
        "QSMGAN was trained on V-SHARP local fields",
        "Chen et al. 2020 NeuroImage 207:116389 (QSMGAN), Methods; checkpoint config input_algo"),
    reference("lpcnn.bg-vsharp", &[inv(&[Choice("lpcnn")])], "bg_removal.algorithm", VSHARP,
        "LPCNN's local fields were from V-SHARP",
        "Lai et al. MICCAI 2020 (LPCNN), Dataset Acquisition and Preprocessing"),
    reference("chi-sep.bg-vsharp", &[sep(CHI_SEP_TOOLBOX)], "bg_removal.algorithm", VSHARP,
        "The χ-separation toolbox and χ-sepnet remove the background with V-SHARP",
        "χ-separation toolbox Chisep_script.m:136-139; Kim et al. 2025 (χ-sepnet) §2.1.1"),
    reference("qsmnetme.bg-vsharp", &[inv(QSMNETME)], "bg_removal.algorithm", VSHARP,
        "QSMnetME's toolbox removes the background with V-SHARP",
        "χ-separation toolbox Chisep_script.m:136-139; Kim et al. 2025 (χ-sepnet) §2.1.1"),
    reference("r2star-qsm.bg-pdf", &[sep(&[Choice("r2star-qsm")])], "bg_removal.algorithm", PDF,
        "R2*-QSM's local field was from PDF",
        "Dimov et al. 2022 Tomography 8:1544, Methods"),
    reference("decompose.bg-vsharp", &[sep(&[Choice("decompose")])], "bg_removal.algorithm", VSHARP,
        "DECOMPOSE's pipeline removes the background with V-SHARP",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §3.6"),
    reference("sti.bg-vsharp", &[inv(STI), NOT_UKB], "bg_removal.algorithm", VSHARP,
        "STI Suite removes the background field with V-SHARP before its inversion",
        "STI Suite 3.0 QSM_GUI, probed headless (recorded in QSM.rs star.rs and ilsqr.rs docs)"),
    // STI Suite QSM_GUI runs PolishMask on V-SHARP's mask before either inversion (probed headless,
    // licensed MATLAB R2023b, 2026-11-11; QSM.rs pipeline::bg_removal::polish_mask). Not the
    // χ-separation toolbox, whose script calls V_SHARP itself.
    reference("sti.vsharp-polish-mask", &[inv(STI), bg(VSHARP), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        "bg_removal.polish_mask", &[Bool(true)],
        "STI Suite keeps the largest connected piece of V-SHARP's mask, with its holes filled, and inverts the field inside it",
        STI_GUI_MASK_SOURCE),
    reference("sti.vsharp-no-deconvolve", &[inv(STI), bg(VSHARP)], "bg_removal.vsharp.deconvolve",
        &[Bool(false)],
        "STI Suite's V-SHARP does not deconvolve",
        "STI Suite 3.0 V_SHARP, probed (recorded in QSM.rs vsharp.rs docs)"),
    Rule {
        id: "sti.vsharp-radius",
        when: &[inv(STI), bg(VSHARP)],
        setting: "bg_removal.vsharp.max_radius",
        expect: Test::OneOf { values: &[Number(12.0)] },
        default: Number(12.0),
        unit: Unit::Mm,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "STI Suite runs V-SHARP with a 12 mm largest kernel",
        source: "STI Suite 3.0 QSM_GUI and V_SHARP, probed (recorded in QSM.rs vsharp.rs docs)",
    },
    reference("sti.vsharp-grid", &[inv(STI), bg(VSHARP)], "bg_removal.vsharp.grid",
        &[Choice("isotropic-1mm")],
        "STI Suite's V-SHARP estimates the background on a 1 mm grid",
        "STI Suite 3.0 V_SHARP (recorded in QSM.rs vsharp.rs docs)"),
    Rule {
        id: "sti.vsharp-min-radius",
        when: &[inv(STI), bg(VSHARP)],
        setting: "bg_removal.vsharp.min_radius",
        expect: Test::OneOf { values: &[Number(crate::bgremove::vsharp::STI_MIN_RADIUS_MM)] },
        default: Number(crate::bgremove::vsharp::STI_MIN_RADIUS_MM),
        unit: Unit::Mm,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "STI Suite's V-SHARP leaves out the voxels that only its 1 mm kernel fits, so its kernels in effect run down to 2 mm",
        source: "STI Suite 3.0 V_SHARP, probed (QSM.rs VsharpParams, #293)",
    },
    Rule {
        id: "sti.vsharp-radius-step",
        when: &[inv(STI), bg(VSHARP)],
        setting: "bg_removal.vsharp.radius_step",
        expect: Test::OneOf { values: &[Number(crate::bgremove::vsharp::STI_RADIUS_STEP_MM)] },
        default: Number(crate::bgremove::vsharp::STI_RADIUS_STEP_MM),
        unit: Unit::Mm,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "STI Suite's V-SHARP steps its kernel radius by 1 mm",
        source: "STI Suite 3.0 V_SHARP, probed (QSM.rs VsharpParams, #293)",
    },
    // STI Suite's pipeline is its QSM_GUI's (decided 2026-11-10), not STI_Templates.m's: 40
    // iterations. The χ-separation toolbox calls QSM_iLSQR without 'niter' (100), so this rule is
    // scoped out of it (`chi-sep.ilsqr-iterations`).
    Rule {
        id: "sti.ilsqr-iterations",
        when: &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX), NOT_UKB],
        setting: "inversion.ilsqr.max_iter",
        expect: Test::OneOf { values: &[Number(crate::inversion::STI_GUI_NITER as f64)] },
        default: Number(crate::inversion::STI_GUI_NITER as f64),
        unit: Unit::None,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "STI Suite's GUI runs iLSQR for 40 iterations",
        source: "STI Suite 3.0 QSM_GUI, probed headless (QSM.rs ilsqr.rs docs, Reference pipeline; STI_GUI_NITER)",
    },
    Rule {
        id: "chi-sep.ilsqr-iterations",
        when: &[sep(CHI_SEP_TOOLBOX_ITERATIVE), inv(&[Choice("ilsqr")])],
        setting: "inversion.ilsqr.max_iter",
        expect: Test::OneOf { values: &[Number(crate::inversion::STI_DEFAULT_NITER as f64)] },
        default: Number(crate::inversion::STI_DEFAULT_NITER as f64),
        unit: Unit::None,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "The χ-separation toolbox runs iLSQR for its default 100 iterations",
        source: "χ-separation toolbox v1.1.3 Chisep_script.m:145; STI Suite 3.0 QSM_iLSQR default, probed (bitwise equal to niter 100)",
    },
    // Single precision is STI Suite's own arithmetic, so it is part of STI Suite's pipeline and of
    // QSMART's (which calls STI's QSM_iLSQR), and of nothing else: the χ-separation toolbox also
    // calls QSM_iLSQR, but its pipeline keeps QSM.rs's double precision (decided 2026-11-10).
    reference("sti.ilsqr-single", &[inv(&[Choice("ilsqr")]), unless_sep(CHI_SEP_TOOLBOX)],
        "inversion.ilsqr.precision", &[Choice("single")],
        "STI Suite's iLSQR runs its least-squares solves in single precision",
        "STI Suite 3.0 QSM_iLSQR, probed (QSM.rs ilsqr.rs docs, Performance and precision)"),
    Rule {
        id: "sti.ilsqr-pad",
        when: &[inv(&[Choice("ilsqr")]), NOT_UKB],
        setting: "inversion.ilsqr.pad_mm",
        expect: Test::OneOf { values: &[Number(crate::inversion::STI_GUI_PAD_MM)] },
        default: Number(crate::inversion::STI_GUI_PAD_MM),
        unit: Unit::Mm,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "STI Suite's GUI pads iLSQR's grid by 12 mm per side",
        source: "STI Suite 3.0 QSM_GUI, probed headless (QSM.rs IlsqrParams::pad_mm, #293)",
    },
    // ---------------------------------------------------------------- UK Biobank
    // UK Biobank's QSM pipeline (UKBiobank_QSM.m): its phase-reliability mask trimming (the
    // trigger, BgRemovalConfig::ukb_mask_trim) around STI Suite's MRPhaseUnwrap, V_SHARP and
    // QSM_iLSQR, called as functions with UK Biobank's own arguments, not through STI Suite's GUI.
    // So the STI GUI's own choices (its threshold mask, raw-phase unwrapping, summed echoes,
    // PolishMask, 40 iterations and 12 mm padding) are scoped out of it (NOT_UKB), and these
    // replace them. What the functions do whoever calls them (V_SHARP's radii, grid and no
    // deconvolution; QSM_iLSQR's single precision) stays with the `sti.*` rules, which fire here
    // too. Before that, UK Biobank combines its channels with its own MCPC-3D-S
    // (`ukb.coil-combination`), in its T1 brain mask warped to the SWI and cut at 0.6, which the
    // host is given (UK Biobank releases it as QSM_mask; `ukb.mask-supplied`,
    // `ukb.mask-supplied-threshold`); it scales the stored phase by the scanner's fixed 12-bit range
    // (`ukb.phase-scaling`), converts to ppm with the nominal field strength
    // (`ukb.field-strength-nominal`), and references its released map to the Gaussian mean of a
    // mixture model of χ in the lateral ventricles (`ukb.reference-csf`,
    // `ukb.reference-ventricles`, `ukb.reference-erosion`, `ukb.reference-mixture-csf`). Those are host-side steps
    // (reference_pipelines.rs, UK Biobank); the config names them so the pipeline can.
    reference("ukb.coil-combination", &[UKB], "field_mapping.coil_combination", &[Choice("ukb")],
        "UK Biobank combines its receive channels with its own MCPC-3D-S, unwrapping the echoes' inner product with PRELUDE in its brain mask",
        UKB_V15_COIL_SOURCE),
    reference("ukb.mask-supplied", &[UKB], "masking.source", &[Choice("supplied")],
        "UK Biobank masks with its T1 brain mask brought onto the SWI, which it releases with the scan, not with a mask made from the SWI",
        UKB_V15_MASK_SOURCE),
    reference("ukb.mask-supplied-threshold", &[UKB, method("masking.source", &[Choice("supplied")])],
        "masking.supplied_threshold", &[Choice("at-least-0.6")],
        "UK Biobank keeps the voxels of its fractional T1 brain mask of at least 0.6",
        UKB_V15_THRESHOLD_SOURCE),
    reference("ukb.phase-scaling", &[UKB], "field_mapping.phase_scaling", &[Choice("fixed-12-bit")],
        "UK Biobank maps the scanner's 12-bit phase range to [-π, π], whatever range a scan's phase reaches",
        UKB_V15_PHASE_SOURCE),
    reference("ukb.field-strength-nominal", &[UKB], "field_mapping.field_strength_source", &[Choice("nominal")],
        "UK Biobank converts to ppm with the nominal field strength the DICOM header gives",
        UKB_V15_FIELD_SOURCE),
    reference("ukb.reference-csf", &[UKB], "reference", &[Choice("region")],
        "UK Biobank's released susceptibility map is referenced to the CSF in the ventricles",
        UKB_V15_IDP_SOURCE),
    reference("ukb.reference-ventricles", &[UKB, method("reference", &[Choice("region")])], "reference.region",
        &[Choice("lateral-ventricles")],
        "UK Biobank measures its CSF value in the lateral ventricles",
        UKB_V15_IDP_SOURCE),
    reference("ukb.reference-mixture-csf", &[UKB, method("reference", &[Choice("region")])], "reference.statistic",
        &[Choice("mixture-csf")],
        "UK Biobank's CSF value is the Gaussian mean of a three-component mixture model of the ventricles' susceptibility",
        UKB_V15_MIXTURE_SOURCE),
    reference("ukb.reference-erosion", &[UKB, method("reference", &[Choice("region")])], "reference.erosion_mm",
        &[Number(1.0)],
        "UK Biobank erodes its ventricle mask by a 1 mm sphere before it measures the CSF value",
        UKB_V15_EROSION_SOURCE),
    // UK Biobank's coil combination unwraps the HIP in a brain mask it is given and has no way
    // to make one (utils::ukb_coil_combination; UKBiobank_QSM.m l. 67-72), whoever chooses it.
    Rule {
        id: "ukb-coil.mask-supplied",
        when: &[method("field_mapping.coil_combination", &[Choice("ukb")])],
        setting: "masking.source",
        expect: Test::OneOf { values: &[Choice("supplied")] },
        default: Choice("supplied"),
        unit: Unit::None,
        strength: Strength::Required,
        basis: Basis::Implementation,
        reason: "UK Biobank's coil combination unwraps the echoes' inner product in a supplied brain mask, and cannot make one",
        source: UKB_V15_COIL_SOURCE,
    },
    // HD-BET on the magnitude, for a run with no T1 mask to supply: a measured stand-in for UK
    // Biobank's mask, not the authors' setting. Suggested, not preselected: with UK Biobank's own
    // mask supplied (the pipeline's default), that mask is UK Biobank's, and HD-BET is not better.
    suggest("ukb.mask-hd-bet", &[UKB, method("masking.source", &[Choice("recipe")])], "masking.generator", &[Choice("hd-bet")],
        "Without UK Biobank's own T1 brain mask, HD-BET on the magnitude came closest to it of the masks an SWI alone can give",
        "QSM.rs pipeline::reference_pipelines docs (UK Biobank, decision 202): SWI-only masks compared with \
         UK Biobank's registered T1 mask"),
    // The window mode the comparison above measured. HD-BET on the whole volume gave a mask
    // 0.5-1 % smaller on UK Biobank data, mostly at the inferior edge, which is where the
    // head-size bias of the comparison came from; so HD-BET under this pipeline keeps the window,
    // while hosts' HD-BET elsewhere may run on the whole volume.
    measured_better("ukb.mask-hd-bet-window", &[UKB, method("masking.generator", &[Choice("hd-bet")])],
        "masking.hd_bet.inference", &[Choice("sliding-window")],
        "HD-BET runs in sliding windows, as in the comparison that chose it",
        "QSM.rs pipeline::reference_pipelines docs (UK Biobank, decision 202); UK Biobank QSMxT v9 study"),
    reference("ukb.inversion-ilsqr", &[UKB], "inversion.algorithm", &[Choice("ilsqr")],
        "UK Biobank inverts its trimmed local field with STI Suite's iLSQR", UKB_SOURCE),
    reference("ukb.unwrap-laplacian", &[UKB], "field_mapping.unwrapping_algorithm", LAPLACIAN,
        "UK Biobank unwraps each echo with STI Suite's Laplacian unwrapping", UKB_SOURCE),
    reference("ukb.laplacian-solver", &[UKB, method("field_mapping.unwrapping_algorithm", LAPLACIAN)],
        "field_mapping.laplacian_solver", &[Choice("fft-64")],
        "UK Biobank's Laplacian unwrapping is FFT-based, with 64 voxels of padding",
        UKB_SOURCE),
    reference("ukb.unwrap-masked", &[UKB, method("field_mapping.unwrapping_algorithm", LAPLACIAN)],
        "field_mapping.laplacian_unmasked", &[Bool(false)],
        "UK Biobank unwraps the phase after setting it to zero outside its untrimmed brain mask",
        UKB_SOURCE),
    reference("ukb.no-phase-offset-removal",
        &[UKB, method("field_mapping.unwrapping_algorithm", LAPLACIAN), MULTI_ECHO],
        "field_mapping.phase_offset_removal", &[Bool(false)],
        "UK Biobank removes phase offsets when it combines the coils, and unwraps the combined echoes with no further offset removal",
        UKB_SOURCE),
    reference("ukb.laplacian-keep-outside", &[UKB, method("field_mapping.unwrapping_algorithm", LAPLACIAN)],
        "field_mapping.laplacian_keep_outside", &[Bool(true)],
        "UK Biobank gives V-SHARP the unwrapped field over the whole volume, with MRPhaseUnwrap's own constant, and V-SHARP reads it outside the mask and, at the volume's end slices, does not remove a constant",
        UKB_SOURCE),
    reference("ukb.echo-combination", &[UKB, MULTI_ECHO], "field_mapping.b0_estimation", WEIGHTED_AVG,
        "UK Biobank averages the unwrapped echoes with weights and divides by the same weighted mean echo time",
        UKB_SOURCE),
    reference("ukb.echo-weights", &[UKB, MULTI_ECHO], "field_mapping.b0_estimation.weighting",
        &[Choice("assumed-decay")],
        "UK Biobank weights the echoes by TE·exp(−TE/T2*) with T2* = 40 ms", UKB_SOURCE),
    reference("ukb.bg-vsharp", &[UKB], "bg_removal.algorithm", VSHARP,
        "UK Biobank removes the background with STI Suite's V-SHARP, largest kernel 12 mm", UKB_SOURCE),
    Rule {
        id: "ukb.ilsqr-iterations",
        when: &[UKB, inv(&[Choice("ilsqr")])],
        setting: "inversion.ilsqr.max_iter",
        expect: Test::OneOf { values: &[Number(crate::inversion::STI_DEFAULT_NITER as f64)] },
        default: Number(crate::inversion::STI_DEFAULT_NITER as f64),
        unit: Unit::None,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "UK Biobank runs iLSQR for its default 100 iterations",
        source: UKB_SOURCE,
    },
    Rule {
        id: "ukb.ilsqr-pad",
        when: &[UKB, inv(&[Choice("ilsqr")])],
        setting: "inversion.ilsqr.pad_mm",
        expect: Test::OneOf { values: &[Number(crate::inversion::STI_PAD_MM)] },
        default: Number(crate::inversion::STI_PAD_MM),
        unit: Unit::Mm,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "UK Biobank pads iLSQR's grid by 64 mm per side",
        source: UKB_SOURCE,
    },
    reference("resharp.radius", &[bg(&[Choice("resharp")])], "bg_removal.resharp.radius",
        &[Number(3.0)],
        "RESHARP's author's code defaults to a 3 mm kernel",
        "sunhongfu/QSM background_field_removal/resharp.m l. 24-26"),
    Rule {
        id: "resharp.iterations",
        when: &[bg(&[Choice("resharp")])],
        setting: "bg_removal.resharp.max_iter",
        expect: Test::Range { min: Some(200.0), max: None },
        default: Number(200.0),
        unit: Unit::None,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "RESHARP's author's code allows its cgs solve up to 200 iterations",
        source: "sunhongfu/QSM background_field_removal/resharp.m l. 32-34, 92",
    },
    Rule {
        id: "pdf.cg-iterations",
        when: &[bg(PDF)],
        setting: "bg_removal.pdf.n_cg",
        expect: Test::Range { min: Some(PDF_SUGGESTED_N_CG), max: None },
        default: Number(PDF_SUGGESTED_N_CG),
        unit: Unit::None,
        strength: Strength::Recommended,
        basis: Basis::Measured,
        reason: "A tuning value: PDF's default 30 iterations can stop far from convergence. At 300, local fields agreed better with V-SHARP's on Philips scans and the simulated head's error fell from 101 % to 84 %",
        source: "QSM.rs PdfParams::n_cg docs (travelling-head scans and the simulated head, \
                 2026-11-09); PDF.m default n_CG 30, MEDI toolbox 2024.11.26",
    },
    discourage("pdf.space-oblique", &[bg(PDF), OBLIQUE_B0], "bg_removal.pdf.space",
        &[Choice("imagespace")], Choice("kspace"), Basis::Measured,
        "On the simulated head tilted 10° and 30° to the voxel grid, with PDF near convergence, the k-space kernel gave the same result as with no tilt while the image-space kernel was worse at both tilts on every measure. At the default 30 iterations the solver's stopping point mattered more than the kernel",
        "QSM.rs PdfParams::space docs (QSM-CI simulated head resampled onto tilted grids, \
         test_bgremove_pdf_oblique); PDF.m:32-34,81-85, MEDI toolbox 2024.11.26"),
    // A settings file from before the multigrid port can hold the SOR solver's 1e-6, a relative
    // tolerance; the setting is kept as given and this suggests LBV.m's own (QSM.rs#406).
    reference("lbv.tolerance", &[bg(LBV)], "bg_removal.lbv.tol", &[Number(0.01)],
        "LBV's original code stops refining when the summed update falls to 0.01",
        "MEDI toolbox 2024.11.26 functions/_LBV/LBV.m:29-31; QSM.rs LbvParams::tol"),
    reference("ismv-qsmjl.tolerance", &[method("bg_removal.ismv.variant", &[Choice("qsmjl")])],
        "bg_removal.ismv.tol", &[Number(1e-3)],
        "QSM.jl's iSMV stops when the residual falls to 1e-3 of the first",
        "QSM.jl src/bgremove/ismv.jl:39 (fde4b92); QSM.rs IsmvParams::qsmjl"),
    reference("ismv-qsmjl.max-iterations", &[method("bg_removal.ismv.variant", &[Choice("qsmjl")])],
        "bg_removal.ismv.max_iter", &[Number(500.0)],
        "QSM.jl's iSMV stops after at most 500 iterations",
        "QSM.jl src/bgremove/ismv.jl:40 (fde4b92); QSM.rs IsmvParams::qsmjl"),
    // ---------------------------------------------------------------- Dipole inversion
    Rule {
        id: "star.padding",
        // DECOMPOSE's pipeline calls QSM_star itself, not through the GUI (decompose.star-pad).
        when: &[inv(&[Choice("star")]), unless_sep(&[Choice("decompose")])],
        setting: "inversion.star.pad",
        expect: Test::OneOf { values: &[Value::Vector(&[8.0, 8.0, 20.0])] },
        default: Value::Vector(&[8.0, 8.0, 20.0]),
        unit: Unit::Voxels,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "STI Suite's GUI pads STAR-QSM's grid by 8, 8 and 20 voxels",
        source: "STI Suite 3.0 QSM_GUI (probed headless, recorded in QSM.rs StarParams::pad, #283)",
    },
    reference("qsmart.inner-inversion", &[inv(&[Choice("qsmart")])], "inversion.qsmart.inversion",
        &[Choice("ilsqr")],
        "QSMART's two stages invert with STI Suite's iLSQR",
        "Yaghmaie et al. 2021 §3.4; QSMART QSMART.m l. 32-39"),
    Rule {
        id: "qsmart.ilsqr-iterations",
        when: &[inv(&[Choice("qsmart")])],
        setting: "inversion.qsmart.ilsqr_max_iter",
        expect: Test::OneOf { values: &[Number(50.0)] },
        default: Number(50.0),
        unit: Unit::None,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "QSMART runs iLSQR for 50 iterations",
        source: "QSMART QSMART.m l. 32-33; Yaghmaie et al. 2021 §3.4",
    },
    Rule {
        id: "qsmart.ilsqr-pad",
        when: &[inv(&[Choice("qsmart")])],
        setting: "inversion.qsmart.ilsqr_pad_mm",
        expect: Test::OneOf { values: &[Number(crate::inversion::STI_DEFAULT_PAD_MM)] },
        default: Number(crate::inversion::STI_DEFAULT_PAD_MM),
        unit: Unit::Mm,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "QSMART uses iLSQR's default padding",
        source: "QSMART QSMART.m l. 32; STI Suite QSM_iLSQR default, probed (QSM.rs ilsqr.rs docs)",
    },
    reference("qsmart.ilsqr-single",
        &[inv(&[Choice("qsmart")]), method("inversion.qsmart.inversion", &[Choice("ilsqr")])],
        "inversion.ilsqr.precision", &[Choice("single")],
        "QSMART inverts with STI Suite's iLSQR, which runs its least-squares solves in single precision",
        "QSMART QSMART.m l. 32-39; STI Suite QSM_iLSQR, probed (QSM.rs ilsqr.rs docs, Performance and precision)"),
    reference("qsmart.offset-grid", &[inv(&[Choice("qsmart")])], "inversion.qsmart.offset_grid",
        &[Choice("qsmart-reference")],
        "QSMART's final offset adjustment builds its dipole kernel half a step off the FFT grid on odd matrix sizes",
        "QSMART adjust_offset.m; QSM.rs QsmartOffsetGrid::QsmartReference docs (#386)"),
    // Decision 173 (2026-11-16): Suggested, not Recommended, because the in-vivo agreement was
    // mixed and the simulation's deep-GM NRMSE rose. Fires whenever QSMART is the inversion, so
    // after the QSMART pipeline too, which keeps v1.0's c (see `utils::vasculature`).
    suggest("qsmart.frangi-c-relative", &[inv(&[Choice("qsmart")])],
        "inversion.qsmart.frangi_c_mode", &[Choice("relative")],
        "QSMART's vessel-detection constant is in magnitude units, and scanners scale magnitude very differently, so it labelled 27-63 % of the brain as vessel on most scanners. A constant relative to the brain's median magnitude labelled 2-9 % on all of them",
        "QSM.rs utils::vasculature FrangiC docs (QSMART v1.0 code and QSMxT on six datasets, \
         travelling heads s003001/s004001 and the simulated head, 2026-11-12/16)"),
    // ---------------------------------------------------------------- MEDI (#288)
    reference("medi.bg-pdf",
        &[inv(&[Choice("medi")]), method("inversion.medi.msmv", &[Bool(false)])],
        "bg_removal.algorithm", PDF,
        "MEDI's pipeline inverts the PDF local field",
        "MEDI toolbox 2024.11.26 README.m:124,144"),
    // Triggered by MEDI, so the MEDI toolbox pipeline keeps PDF.m's kernel; `pdf.space-oblique`
    // (triggered by PDF) still discourages it, and a host shows both (module docs, *Scoped to the
    // triggering choice*).
    reference("medi.pdf-imagespace",
        &[inv(&[Choice("medi")]), method("inversion.medi.msmv", &[Bool(false)]), bg(PDF), OBLIQUE_B0],
        "bg_removal.pdf.space", &[Choice("imagespace")],
        "MEDI's pipeline runs PDF with its default image-space dipole kernel when B0 is oblique to the voxel grid",
        "MEDI toolbox 2024.11.26 README.m:124 (PDF called without space); PDF.m:32-34,81-85"),
    // ---------------------------------------------------------------- MEDI-mSMV (#285)
    Rule {
        id: "medi-msmv.three-echoes",
        when: &[inv(&[Choice("medi")]), method("inversion.medi.msmv", &[Bool(true)]),
                fact_at_most(Fact::EchoCount, 2.0)],
        setting: "inversion.medi.msmv",
        expect: Test::OneOf { values: &[Bool(false)] },
        default: Bool(false),
        unit: Unit::None,
        strength: Strength::Required,
        basis: Basis::Implementation,
        reason: "MEDI-mSMV's vessel mask needs an R2* map, which needs at least three echoes",
        source: "MEDI toolbox arlo.m:22-26; QSM.rs MediParams::msmv docs (#285)",
    },
    one_of("medi-msmv.bg-removal",
        &[inv(&[Choice("medi")]), method("inversion.medi.msmv", &[Bool(true)])],
        "bg_removal.algorithm", &[Choice("pdf"), Choice("vsharp"), Choice("lbv")],
        Strength::Reference, Basis::ReferenceChoice,
        "The mSMV authors run it on a local field from PDF, V-SHARP or LBV, without recommending one",
        "agr78/mSMV README (in_file; MEDI example: PDF(...,0,100)); Roberts et al. 2024 MRM, Methods"),
    discourage("medi-msmv.prefilter",
        &[inv(&[Choice("medi")]), method("inversion.medi.msmv", &[Bool(true)])],
        "inversion.medi.msmv.prefilter", &[Bool(false)], Bool(true), Basis::Measured,
        "With the prefilter off, MEDI fits the unfiltered field with the SMV-filtered kernel: \
         NRMSE 280-740 % on the phantom after PDF, V-SHARP or LBV, and 481 % in the authors' MATLAB",
        "QSM.rs inversion::msmv docs and MsmvParams::prefilter (#285)"),
    // ---------------------------------------------------------------- Boundary rim and in-vivo weights (v11, #437, #438)
    measured_better("iharperella.whole-rim", &[bg(&[Choice("iharperella")])],
        "bg_removal.iharperella.rim", &[Choice("whole")],
        "Zeroing the whole boundary rim, rather than STI Suite's largest 20 %, made iHARPERELLA more reproducible across scanners and better on the simulated head",
        "QSM.rs bgremove::harperella HarperellaRim docs (#438)"),
    // Not preselected (decision 201, 2026-11-20): HARPERELLA is a published method, and the gain
    // comes from one campaign. No toolbox pipeline runs HARPERELLA, so none is exempted.
    suggest("harperella.bg-iharperella", &[bg(&[Choice("harperella")])],
        "bg_removal.algorithm", &[Choice("iharperella")],
        "iHARPERELLA with the whole rim made scans of the same heads on different scanners agree better than HARPERELLA",
        "QSM.rs bgremove::harperella docs (EMTP travelling heads, 2026-11-20)"),
    // NDI with auto-stop runs as FANSI's `ndi_auto.m`, whose own defaults differ from `ndi.m`'s
    // (decision 203): step 1 and alpha 1e-6 for stability, and 500 iterations as a cap the
    // stopping criterion ends early. QSM.rs's defaults stay `ndi.m`'s (2 / 1e-5 / 100), which are
    // for the fixed-iteration NDI; these are offered as the reference settings once auto-stop is on.
    reference("ndi-auto.tau", &[inv(&[Choice("ndi")]), NDI_AUTO_STOP],
        "inversion.ndi.tau", &[Number(1.0)], NDI_AUTO_REASON, NDI_AUTO_SOURCE),
    reference("ndi-auto.alpha", &[inv(&[Choice("ndi")]), NDI_AUTO_STOP],
        "inversion.ndi.alpha", &[Number(1e-6)], NDI_AUTO_REASON, NDI_AUTO_SOURCE),
    reference("ndi-auto.max-iter", &[inv(&[Choice("ndi")]), NDI_AUTO_STOP],
        "inversion.ndi.max_iter", &[Number(500.0)], NDI_AUTO_REASON, NDI_AUTO_SOURCE),
    suggest("ndi.weight-norm-in-vivo", &[inv(&[Choice("ndi")])],
        "inversion.ndi.weight_norm", &[Choice("mask-p999")],
        "In vivo the magnitude's maximum is often outside the brain, so NDI's scale varies from scan to scan. Normalising by the brain's 99.9th percentile made it consistent",
        "QSM.rs inversion::ndi NdiWeightNorm docs (#437)"),
    // WH-QSM's data weight inside the mask only (decision 120, 2026-11-12): Recommended and
    // preselected for all data, while the authors' whole-volume `Flat` stays QSM.rs's default and
    // the parity/reference setting. Measured on QSM-CI's simulated head through realistic chains
    // (ground-truth total field -> background removal -> WH-QSM), flat -> flat-in-mask XSIM:
    // PDF 0.442 -> 0.535, LBV 0.572 -> 0.640, V-SHARP 0.522 -> 0.536, RESHARP 0.558 -> 0.584. On
    // the EMTP travelling-head harmonization (30 chains), inter-scanner deviation
    // 8.6 -> 6.8 %, against the bridge scanner 10.1 -> 6.1 %, test-retest 2.2 -> 1.9 %; 28 of 30
    // chains better. The one case where flat is better is the dipole-only sim, whose input is
    // the ground-truth local field (true outside the mask too): NRMSE 33.6 vs 38.2 %. Earlier
    // (2026-11-10, #437/#448) this was a not-preselected in-vivo suggestion
    // (`whqsm.flat-in-mask-in-vivo`). Triage: ~/work/handovers/2026-11-11/status/whqsm-triage.md.
    measured_better("whqsm.flat-in-mask",
        &[inv(&[Choice("whqsm")]), method("inversion.whqsm.weight", &[Choice("flat")])],
        "inversion.whqsm.weight", &[Choice("flat-in-mask")],
        "Weighting the data inside the brain only removes smooth shading that data outside the brain adds. It did better after every background removal on the simulated head and was more consistent across scanners",
        "QSM.rs inversion::whqsm WhQsmWeight::FlatInMask docs (#437); decision 120"),
    // WH-QSM regularises in radians at the echo time it converts at, and one echo's field is
    // noisier than a multi-echo fit's. Suggested, not Recommended: on the simulated head cut to one
    // echo α1 2e-3 did better in 7 of 8 background removal × echo cases and worse in 1 (V-SHARP,
    // echo 1), and with 4 echoes the default region (6e-4) did better.
    suggest("whqsm.single-echo-alpha1", &[inv(&[Choice("whqsm")]), fact_at_most(Fact::EchoCount, 1.0)],
        "inversion.whqsm.alpha1", &[Number(2e-3)], WHQSM_SINGLE_ECHO_REASON, WHQSM_SINGLE_ECHO_SOURCE),
    suggest("whqsm.single-echo-mu1", &[inv(&[Choice("whqsm")]), fact_at_most(Fact::EchoCount, 1.0)],
        "inversion.whqsm.mu1", &[Number(2e-1)], WHQSM_SINGLE_ECHO_REASON, WHQSM_SINGLE_ECHO_SOURCE),
    // ---------------------------------------------------------------- Echo time of the ppm↔rad conversion (#276)
    // With one echo every choice is the same time, so these need several.
    measured_better("fansi.te-spacing", &[inv(&[Choice("fansi"), Choice("fansi-tgv")]), MULTI_ECHO],
        "inversion.fansi.te", &[Choice("spacing")],
        "FANSI's multi-echo script converts at a TE difference; at the echo spacing nlTV and nlTGV \
         did better than at the first echo on every metric on the phantom",
        "FANSI-toolbox script_DICOM_Philips.m L364, L370; QSM.rs FansiParams::te docs (#276, #418)"),
    measured_better("ndi.te-first", &[inv(&[Choice("ndi")]), MULTI_ECHO],
        "inversion.ndi.te", &[Choice("first")],
        "FANSI's script allows any single echo time; the first echo gave NDI its best NRMSE and \
         correlation on the phantom",
        "FANSI-toolbox script_DICOM_Philips.m L364; QSM.rs NdiParams::te docs (#276, #418)"),
    measured_better("l1qsm.te-first", &[inv(&[Choice("l1qsm")]), MULTI_ECHO],
        "inversion.l1qsm.te", &[Choice("first")],
        "FANSI's script allows any single echo time; the first echo did better than the spacing \
         on the phantom (XSIM 0.776 vs 0.764, NRMSE 38.9 vs 46.9 %)",
        "FANSI-toolbox script_DICOM_Philips.m L364; QSM.rs L1QsmParams::te docs (#276, #418)"),
    discourage("whqsm.flat-weight-te-spacing",
        &[inv(&[Choice("whqsm")]), method("inversion.whqsm.weight", &[Choice("flat")]), MULTI_ECHO],
        "inversion.whqsm.te", &[Choice("spacing")], Choice("first"), Basis::Measured,
        "With the flat weight, WH-QSM did worse at the echo spacing than at the first echo on the \
         simulated head (NRMSE 42.0 vs 33.6 %, r 0.914 vs 0.945)",
        "QSM.rs WhQsmParams::te docs (#276)"),
    measured_better("whqsm.magnitude-weight-te-spacing",
        &[inv(&[Choice("whqsm")]),
          method("inversion.whqsm.weight", &[Choice("max-normalised"), Choice("in-vivo")]), MULTI_ECHO],
        "inversion.whqsm.te", &[Choice("spacing")],
        "With a magnitude weight, the echo spacing did better than the first echo on the phantom \
         (XSIM 0.676 vs 0.638); FANSI's script converts at a TE difference with a magnitude-derived weight",
        "QSM.rs WhQsmParams::te docs (#276, #418); FANSI-toolbox script_DICOM_Philips.m L364, L436"),
    reference("star.te-sum", &[inv(&[Choice("star")]), MULTI_ECHO], "inversion.star.te", &[Choice("sum")],
        "STI Suite gives STAR-QSM the summed phase of all echoes, converted at the summed echo time",
        "STI Suite 3.0 QSM_GUI, probed (recorded in QSM.rs StarParams::te, #276); QSM_star(TissuePhase, NewMask, 'TE', sum_TE)"),
    reference("medi.te-spacing", &[inv(&[Choice("medi")]), MULTI_ECHO], "inversion.medi.te", &[Choice("spacing")],
        "MEDI converts the field to phase at the echo spacing",
        "MEDI toolbox 2024.11.26 MEDI_L1.m:202; Read_DICOM.m:166-168"),
    reference("tfi.te-spacing", &[inv(&[Choice("tfi")]), MULTI_ECHO], "inversion.tfi.te", &[Choice("spacing")],
        "TFI converts the field to phase at the echo spacing, as MEDI does",
        "MEDI toolbox 2024.11.26 MEDI_L1.m:202 (QSM.rs TfiParams::te, #276)"),
    // A field from one echo (a single-echo scan, or each echo of a per-echo QSM) keeps the echo's
    // initial phase, which TFI otherwise takes for χ. Per-echo QSM: decided 2026-12-24, measured
    // 2026-12-23 (tfi module docs, Phase-offset term).
    Rule {
        id: "tfi.single-echo-offset",
        when: &[inv(&[Choice("tfi")]), ONE_ECHO_PER_QSM],
        setting: "inversion.tfi.offset_order",
        expect: Test::Range { min: Some(2.0), max: None },
        default: Number(2.0),
        unit: Unit::None,
        strength: Strength::Recommended,
        basis: Basis::Measured,
        reason: "A field from one echo (a single-echo scan, or each echo of a QSM per echo) keeps the \
                 echo's initial phase, which TFI turns into a smooth bright or dark centre in χ. \
                 Fitting a polynomial offset with χ removed it on the simulated head, where the second \
                 echo's XSIM went from 0.132 to 0.251, and the mean of four per-echo maps' from 0.107 \
                 to 0.219",
        source: "QSM.rs TfiParams::offset_order docs (module docs, Phase-offset term)",
    },
    reference("heidi.te-last", &[HEIDI_ON, MULTI_ECHO], "inversion.heidi.te", &[Choice("last")],
        "The HEIDI package converts the field at the last echo time",
        "qsm_heidi phase2susceptibilityfactor.m L70-71 (QSM.rs HeidiParams::te, #276)"),
    // ---------------------------------------------------------------- HEIDI after the inversion
    Rule {
        id: "heidi.local-field",
        when: &[HEIDI_ON],
        setting: "inversion.algorithm",
        expect: Test::NoneOf { values: HEIDI_NO_LOCAL_FIELD },
        default: Choice("lsqr"),
        unit: Unit::None,
        strength: Strength::Required,
        basis: Basis::Implementation,
        reason: "HEIDI's homogeneity weights and cone fill take the local field the seed was \
                 inverted from; this method has none",
        source: "QSM.rs heidi.rs docs (Any seed); run_heidi_cone_fill",
    },
    // The seed rules name the seeds they are about in `expect` (none of them), not in `when`, so
    // each fires on its own seeds only and is resolved by the seed it names. Measured on QSM-CI's
    // simulated head (HEIDI module docs, *Any seed*: XSIM of each seed with HEIDI), LSQR is not a
    // better seed than the other minimally regularised methods (LSQR 0.575; TKD 0.640, TSVD 0.638,
    // Tikhonov 0.625, NDI 0.674, RTS 0.607), and in vivo TKD and LSQR give the same streak-free
    // result; so for those, LSQR is offered only as the authors' setting, not preselected.
    Rule {
        id: "heidi.seed-lsqr",
        when: &[HEIDI_ON],
        setting: "inversion.algorithm",
        expect: Test::NoneOf { values: HEIDI_UNREGULARISED_SEEDS },
        default: Choice("lsqr"),
        unit: Unit::None,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "The HEIDI package first inverts the local field with LSQR, a least-squares fit with almost no regularisation, which keeps the measured data that HEIDI builds on",
        source: "Schweser et al. 2012 NeuroImage 62:2083 (HEIDI); qsm_heidi makefile, inversion_lsqr.m then inversion_heidi.m (4592631); QSM.rs heidi.rs docs (Any seed: measured on QSM-CI's simulated head and in vivo, 2026-11-11)",
    },
    reference("heidi.denoise-itk-float", &[HEIDI_ON, inv(&[Choice("lsqr")])], "inversion.heidi.denoise_itk",
        &[Bool(true)],
        "The HEIDI package smooths the field with ITK's anisotropic diffusion filter, which computes in single precision",
        "qsm_heidi computesusceptibility_heidi.m L1439, diffusionimagefilter.m L129-134 (4592631); QSM.rs heidi.rs docs (AnisotropicDiffusionParams::reference_itk)"),
    // Not preselected (decided 2026-11-11): the reason is the HEIDI author's, but the measurements
    // (HEIDI module docs, *Any seed*) show no clear loss from keeping a regularised seed under
    // HEIDI. On QSM-CI's simulated head, after HEIDI, FANSI nlTV (0.708) and L1-QSM (0.721)
    // beat LSQR (0.575), while TV (0.390), HD-QSM (0.554), iR2QSM (0.540) and NLTV (0.578)
    // trail it; in vivo, FANSI nlTV with HEIDI looks much like TKD or LSQR with HEIDI.
    Rule {
        id: "heidi.seed-regularised",
        when: &[HEIDI_ON],
        setting: "inversion.algorithm",
        expect: Test::NoneOf { values: HEIDI_REGULARISED_SEEDS },
        default: Choice("lsqr"),
        unit: Unit::None,
        strength: Strength::Suggested,
        basis: Basis::Stated,
        reason: "This method smooths its result, which changes the data HEIDI keeps as they are, and HEIDI cannot undo that. HEIDI's author recommends a method with little or no smoothing, such as LSQR or TKD",
        source: "HEIDI's author (personal communication, 2026-11-11); Schweser et al. 2012 NeuroImage 62:2083 (HEIDI); QSM.rs heidi.rs docs (Any seed: measured on QSM-CI's simulated head and in vivo, 2026-11-11)",
    },
    heidi_truncation("heidi.tkd-cone", &[HEIDI_ON, inv(&[Choice("tkd")]), HEIDI_DEFAULT_CONE],
        "inversion.tkd.threshold"),
    heidi_truncation("heidi.tsvd-cone", &[HEIDI_ON, inv(&[Choice("tsvd")]), HEIDI_DEFAULT_CONE],
        "inversion.tsvd.threshold"),
    // ---------------------------------------------------------------- χ-separation inputs
    reference("chi-sep-ilsqr.qsm-ilsqr", &[sep(&[Choice("chi-sep-ilsqr")])], "inversion.algorithm",
        &[Choice("ilsqr")],
        "The χ-separation toolbox starts the separation from STI Suite's iLSQR susceptibility map",
        "χ-separation toolbox v1.1.3 Chisep_script.m:145,170"),
    reference("chi-sep-medi.qsm-ilsqr", &[sep(&[Choice("chi-sep-medi")])], "inversion.algorithm",
        &[Choice("ilsqr")],
        "The χ-separation toolbox starts χ-separation-MEDI from STI Suite's iLSQR susceptibility map",
        "χ-separation toolbox v1.1.3 Chisep_script.m:145,158"),
    // Chisep_script.m:87-93 picks r2star_arlo when use_arlo(TE) and r2star_nnls otherwise, and
    // documents TE as a row vector (l. 64). use_arlo is true only for a column vector of three or
    // more equally spaced echo times: every row vector gives false (probed 2026-11-10, licensed
    // MATLAB R2023b Update 5, toolbox v1.1.3 use_arlo.p). So the script as written always runs
    // r2star_nnls; its R2* feeds extract_CSF for chi_sep_MEDI's CSF mask (l. 96, 159). QSM.rs
    // separation::chi_sep_medi docs, *Reference pipeline*.
    reference("chi-sep-medi.csf-r2star-nnls", &[sep(&[Choice("chi-sep-medi")])],
        "separation.chi_sep_medi.csf_r2star", &[Choice("nnls")],
        "The χ-separation toolbox finds its CSF mask from an R2* map fitted by non-negative least squares",
        "χ-separation toolbox v1.1.3 Chisep_script.m:64,87-93,96; use_arlo.p probed 2026-11-10 in \
         MATLAB R2023b Update 5 (true only for a column of ≥ 3 equally spaced echo times); QSM.rs \
         separation::chi_sep_medi docs"),
    reference("r2star-qsm.qsm-medi", &[sep(&[Choice("r2star-qsm")])], "inversion.algorithm",
        &[Choice("medi")],
        "R2*-QSM's χ was reconstructed with MEDI",
        "Dimov et al. 2022 Tomography 8:1544, Methods"),
    reference("decompose.qsm-star", &[sep(&[Choice("decompose")])], "inversion.algorithm",
        &[Choice("star")],
        "DECOMPOSE's authors invert each echo's field with STAR-QSM",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §3.6"),
    Rule {
        id: "decompose.star-pad",
        when: &[sep(&[Choice("decompose")]), inv(&[Choice("star")])],
        setting: "inversion.star.pad",
        expect: Test::OneOf { values: &[Value::Vector(&[0.0, 0.0, 0.0])] },
        default: Value::Vector(&[0.0, 0.0, 0.0]),
        unit: Unit::Voxels,
        strength: Strength::Reference,
        basis: Basis::ReferenceChoice,
        reason: "DECOMPOSE's paper gives no settings for STAR-QSM, so it runs with STAR-QSM's own default of no padding",
        source: "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §3.6; STI Suite 3.0 QSM_star's \
                 own default, probed (QSM.rs StarParams::pad, QSM_STAR_DEFAULT_PAD); Ashley \
                 2026-11-10 (decision 56)",
    },
    recommend("decompose.qsm-per-echo", &[sep(&[Choice("decompose")])], "qsm_per_echo", &[Bool(true)],
        "DECOMPOSE's authors reconstruct a QSM for each echo, χ(t), rather than one QSM from all \
         echoes combined, and state that a TE-dependent QSM input is necessary",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §2.2, §4.1; STAR-QSM per echo §3.6"),
    measured_better("decompose.unwrap-7t",
        &[sep(&[Choice("decompose")]), fact_at_least(Fact::FieldStrength, DECOMPOSE_UNWRAP_FROM_T)],
        "separation.decompose.unwrap_phase", &[Bool(true)],
        "DECOMPOSE was designed for 3 T; at 7 T the phase wraps between echoes and the paramagnetic map partly collapses unless the phase is unwrapped along the echoes",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §2.2; measured on the QSM-CI 7 T \
         chisep phantom, χ+ r 0.48 off, 0.66 on, 0.90 on with the echo-spacing χ bound (QSM.rs \
         separation::decompose docs, At 7 T)"),
    measured_better("decompose.chi-bound-7t",
        &[sep(&[Choice("decompose")]), fact_at_least(Fact::FieldStrength, DECOMPOSE_UNWRAP_FROM_T)],
        "separation.decompose.chi_bound", &[Choice("echo-spacing")],
        "A tuning value: limit the susceptibility search to the largest value whose phase step between echoes stays under π (0.31 ppm at 7 T with 8 ms spacing). The authors' 0.5 ppm was set for 3 T",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §2.2; measured on the QSM-CI 7 T \
         chisep phantom, χ− r 0.75 → 0.85 with this bound alone, χ+ r 0.66 → 0.90 with \
         unwrapping (QSM.rs separation::decompose docs, At 7 T)"),
    // DECOMPOSE's pipeline is its paper's (decided 2026-11-10), not Tim Ho's script.
    reference("decompose.fit-paper", &[sep(&[Choice("decompose")])], "separation.decompose.fit",
        &[Choice("paper")],
        "DECOMPOSE's paper fits the compartment amplitudes (summing to 1) and R2*₀ by linear least \
         squares, and χ+ and χ− by nonlinear least squares",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §2.2 Eq. 5.1-5.3, §3.1; QSM.rs \
         separation::decompose docs (DecomposeStageSolver, DecomposeNormalisation)"),
    reference("decompose.reference-mean", &[sep(&[Choice("decompose")])], "reference",
        &[Choice("mean")],
        "DECOMPOSE's χ is referenced to the whole-brain mean",
        "Chen et al. 2021 NeuroImage 242:118477 (DECOMPOSE), §3.6"),
    // ---------------------------------------------------------------- Referencing
    // Toolboxes whose pipeline ends at the inversion's own output: nothing is subtracted after it.
    reference("medi.reference-none", &[inv(&[Choice("medi")])], "reference", &[Choice("none")],
        "MEDI references susceptibility to the ventricular CSF inside its inversion (with three or more echoes), and the pipeline does nothing after it",
        "MEDI toolbox 2024.11.26 MEDI_L1.m:204-207; arlo.m:22-26 (QSM.rs inversion::medi docs, MEDI+0)"),
    reference("qsmart.reference-none", &[inv(&[Choice("qsmart")])], "reference", &[Choice("none")],
        "QSMART's result is its combined susceptibility map, which nothing references afterwards",
        "QSMART QSMART.m l. 43-45; adjust_offset.m"),
    // STI Suite QSM_GUI keeps QSM_iLSQR's and QSM_star's output as they return it (the GUI's
    // stored χ equals the function's output exactly; probed 2026-11-11). Not DECOMPOSE, which
    // runs STAR-QSM per echo and references its own χ (decompose.reference-mean), nor the
    // χ-separation toolbox, whose script is its own pipeline (chi-sep.reference-none).
    reference("sti.reference-none", &[inv(STI), unless_sep(STI_NOT_REFERENCE_NONE), NOT_UKB], "reference",
        &[Choice("none")],
        "STI Suite keeps the inversion's susceptibility as it is, without referencing it",
        STI_GUI_MASK_SOURCE),
    reference("heidi.reference-none", &[HEIDI_ON, inv(&[Choice("lsqr")])], "reference", &[Choice("none")],
        "The HEIDI package saves its susceptibility map without referencing it",
        "qsm_heidi inversion_heidi.m L55-65 (4592631)"),
    // The χ-separation toolbox's script reconstructs its QSM with STI Suite's QSM_iLSQR and hands
    // it straight to chi_sep_iLSQR / chi_sep_MEDI as option_data.qsm: nothing is subtracted. On the
    // QSM-CI in-vivo s005001 Prisma scan the toolbox's QSM (QSM-CI toolbox-pipeline-chisep v3) has
    // a mean of 9.75e-5 ppm in the brain mask; mean referencing it was the whole 0.23 % NRMSE gap
    // of QSMxT's published QSM against it, with χ+ and |χ−| equal to ≤ 0.0011 % (QSM-CI#425,
    // 2026-11-11). Only with the toolbox's own iLSQR as the run's QSM: χ-sepnet's pipeline makes
    // no QSM, and a QSM by another method is not the toolbox's.
    reference("chi-sep.reference-none",
        &[sep(CHI_SEP_TOOLBOX_ITERATIVE), inv(&[Choice("ilsqr")])], "reference", &[Choice("none")],
        "The χ-separation toolbox uses its iLSQR susceptibility map as it is, without referencing it",
        "χ-separation toolbox v1.1.3 Chisep_script.m:145,158,170; QSM-CI toolbox-pipeline-chisep \
         in vivo (QSM-CI#425)"),
    reference("susep-net.qsm-iqsm-plus", &[sep(&[Choice("susep-net")])], "inversion.algorithm",
        &[Choice("iqsm-plus")],
        "SUSEP-Net's in-vivo QSM input is from iQSM+",
        "SUSEP-Net (arXiv:2506.13293) §3.2"),
    discourage("chi-sepnet.min-resolution",
        &[sep(&[Choice("chi-sepnet")]), fact_at_most(Fact::MinVoxelSize, 0.6)],
        "separation.algorithm", &[Choice("chi-sepnet")], Choice("chi-sep-ilsqr"), Basis::Stated,
        "χ-sepnet's authors state the networks process resolutions coarser than 0.6 mm",
        "SNU-LIST/chi-separation README; Kim et al. 2024 (arXiv:2410.12239) §4"),
    // The toolbox's Tukey window, before all three of its χ-separation methods (Chisep_script.m
    // l. 69-73 run ahead of the χ-sepnet, χ-sep-MEDI and χ-sep-iLSQR calls). The script's comment
    // calls the vendor values a "Recommendation" but gives no reason: the authors' setting. The
    // script's value is 0.4 ("Siemens, GE: 0.4, Philips: 0"), so every known manufacturer but
    // Philips gets 0.4 (Canon and the others too: 0.4 is what the script runs unless the user
    // changes it for Philips). An unknown manufacturer fires neither rule, and the window stays
    // at the host's default.
    reference_stated("chi-sep.tukey-not-philips",
        &[sep(CHI_SEP_TOOLBOX_ITERATIVE), not_manufacturer(&[Choice("philips")])],
        "tukey_window", &[Number(CHISEP_TUKEY)], TUKEY_NOT_PHILIPS_REASON, TUKEY_SOURCE),
    reference_stated("chi-sep.tukey-philips",
        &[sep(CHI_SEP_TOOLBOX_ITERATIVE), manufacturer(&[Choice("philips")])],
        "tukey_window", &[Number(0.0)], TUKEY_PHILIPS_REASON, TUKEY_SOURCE),
    reference_stated("chi-sepnet.tukey-not-philips",
        &[sep(&[Choice("chi-sepnet")]), CHI_SEPNET_TOOLBOX_ROUTE, not_manufacturer(&[Choice("philips")])],
        "tukey_window", &[Number(CHISEP_TUKEY)], TUKEY_NOT_PHILIPS_REASON, TUKEY_SOURCE),
    reference_stated("chi-sepnet.tukey-philips",
        &[sep(&[Choice("chi-sepnet")]), CHI_SEPNET_TOOLBOX_ROUTE, manufacturer(&[Choice("philips")])],
        "tukey_window", &[Number(0.0)], TUKEY_PHILIPS_REASON, TUKEY_SOURCE),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::config::*;

    fn facts() -> ScanFacts {
        ScanFacts {
            field_strength: Some(3.0),
            echo_count: Some(4),
            voxel_size: Some((1.0, 1.0, 1.0)),
            dims: Some((192, 256, 160)),
            manufacturer: Some(Manufacturer::Siemens),
            echo_times: Some(vec![0.004, 0.008, 0.012, 0.016]),
            b0_direction: Some((0.0, 0.0, 1.0)),
            target: Target::Native,
        }
    }

    /// A configuration under test: the pipeline, the optional stages, and the scan.
    #[derive(Clone)]
    struct Case {
        cfg: QsmPipelineConfig,
        sep: Option<SeparationConfig>,
        seg: Option<SynthSegParams>,
        facts: ScanFacts,
    }

    impl Case {
        fn new(f: impl FnOnce(&mut Case)) -> Case {
            let mut c = Case { cfg: QsmPipelineConfig::default(), sep: None, seg: None, facts: facts() };
            f(&mut c);
            c
        }
        fn input(&self) -> RuleInput<'_> {
            RuleInput { pipeline: &self.cfg, separation: self.sep.as_ref(), segmentation: self.seg.as_ref() }
        }
        fn ids(&self) -> Vec<&'static str> {
            evaluate(&self.input(), &self.facts).iter().map(|f| f.rule.id).collect()
        }
    }

    /// UK Biobank's mask trimming on (the `ukb.*` rules' trigger).
    fn ukb(c: &mut Case) {
        c.cfg.bg_removal.ukb_mask_trim = true;
    }
    fn inversion(a: InversionAlgorithm) -> impl FnOnce(&mut Case) {
        move |c| c.cfg.inversion.algorithm = a
    }
    fn separation(a: SeparationAlgorithm) -> impl FnOnce(&mut Case) {
        move |c| c.sep = Some(SeparationConfig { algorithm: a, ..Default::default() })
    }
    fn background(a: BgRemovalAlgorithm) -> impl FnOnce(&mut Case) {
        move |c| c.cfg.bg_removal.algorithm = a
    }
    fn linear_fit(c: &mut Case) {
        c.cfg.field_mapping.b0_estimation = B0EstimationMethod::LinearFit(Default::default());
    }

    /// A suggestion is reasoned (it gives a reason) but never preselected; every other reasoned
    /// strength is, and the JSON says so.
    #[test]
    fn suggested_is_reasoned_and_not_preselected() {
        assert_eq!(Strength::Suggested.kind(), Kind::Reasoned);
        assert!(!Strength::Suggested.preselected() && !Strength::Reference.preselected());
        assert!(Strength::Discouraged.preselected() && Strength::Recommended.preselected() && Strength::Required.preselected());
        assert!(Strength::Reference < Strength::Suggested && Strength::Suggested < Strength::Discouraged);
        let ndi = RULES.iter().find(|r| r.id == "ndi.weight-norm-in-vivo").unwrap();
        let json = serde_json::to_value(ndi).unwrap();
        assert_eq!((json["kind"].as_str(), json["strength"].as_str(), json["preselected"].as_bool()),
            (Some("reasoned"), Some("suggested"), Some(false)));
        let rim = RULES.iter().find(|r| r.id == "iharperella.whole-rim").unwrap();
        assert_eq!(serde_json::to_value(rim).unwrap()["preselected"].as_bool(), Some(true));
    }

    /// WH-QSM's in-mask weight is recommended and preselected for all data (decision 120), while
    /// the authors' flat weight stays the default.
    #[test]
    fn whqsm_flat_in_mask_is_recommended() {
        assert_eq!(crate::inversion::WhQsmWeight::default(), crate::inversion::WhQsmWeight::Flat);
        let rule = RULES.iter().find(|r| r.id == "whqsm.flat-in-mask").unwrap();
        let json = serde_json::to_value(rule).unwrap();
        assert_eq!((json["strength"].as_str(), json["preselected"].as_bool()),
            (Some("recommended"), Some(true)));
        assert!(RULES.iter().all(|r| r.id != "whqsm.flat-in-mask-in-vivo"));
    }

    /// WH-QSM's one-echo α1 and μ1 are offered, not preselected, only with one echo, and the
    /// defaults stay WH_nlTV.m's pairing.
    #[test]
    fn whqsm_single_echo_is_suggested_for_one_echo_only() {
        let p = crate::inversion::WhQsmParams::default();
        assert_eq!((p.alpha1, p.mu1), (2e-4, 2e-2));
        let ids = ["whqsm.single-echo-alpha1", "whqsm.single-echo-mu1"];
        for id in ids {
            let rule = RULES.iter().find(|r| r.id == id).unwrap();
            assert_eq!(rule.strength, Strength::Suggested, "{id}");
        }
        let fired = |case: &Case| -> Vec<&str> {
            evaluate(&case.input(), &case.facts).into_iter().map(|f| f.rule.id).filter(|r| ids.contains(r)).collect()
        };
        let mut case = Case::new(inversion(InversionAlgorithm::Whqsm));
        assert!(fired(&case).is_empty(), "4 echoes");
        case.facts.echo_count = None;
        assert!(fired(&case).is_empty(), "echo count unknown");
        case.facts.echo_count = Some(1);
        assert_eq!(fired(&case), ids);
        case.cfg.inversion.whqsm.alpha1 = 2e-3;
        case.cfg.inversion.whqsm.mu1 = 2e-1;
        assert!(fired(&case).is_empty());
    }

    /// The single-echo phase-offset rules fire wherever each susceptibility map comes from one
    /// echo's field: a single-echo scan, or a QSM per echo at any echo count. Not on one QSM from
    /// several echoes, not before the echo count is known, not with V-SHARP, and not once the
    /// order is set.
    #[test]
    fn single_echo_offset_rules_cover_a_qsm_per_echo() {
        use BgRemovalAlgorithm as B;
        let ids = ["bgremove.single-echo-offset", "tfi.single-echo-offset"];
        for id in ids {
            let rule = RULES.iter().find(|r| r.id == id).unwrap();
            assert_eq!((rule.strength, rule.basis), (Strength::Recommended, Basis::Measured), "{id}");
            assert!(rule.needs_scan(), "{id}");
        }
        let fired = |set: &dyn Fn(&mut Case), echoes: Option<usize>, per_echo: bool| -> Vec<&'static str> {
            let mut case = Case::new(|c| set(c));
            case.facts.echo_count = echoes;
            case.cfg.qsm_per_echo = per_echo;
            case.ids().into_iter().filter(|r| ids.contains(r)).collect()
        };
        let tfi = |c: &mut Case| inversion(InversionAlgorithm::Tfi)(c);
        for (set, id) in [
            (&(|c: &mut Case| background(B::Pdf)(c)) as &dyn Fn(&mut Case), ids[0]),
            (&|c: &mut Case| background(B::Ismv)(c), ids[0]),
            (&|c: &mut Case| background(B::Lbv)(c), ids[0]),
            (&tfi, ids[1]),
        ] {
            assert_eq!(fired(set, Some(1), false), [id], "one echo");
            assert_eq!(fired(set, Some(1), true), [id], "one echo, per echo");
            for n in [2, 4, 8] {
                assert_eq!(fired(set, Some(n), true), [id], "{n} echoes, per echo");
                assert!(fired(set, Some(n), false).is_empty(), "{n} echoes combined");
            }
            assert!(fired(set, None, true).is_empty(), "echo count unknown");
        }
        assert!(fired(&|c: &mut Case| background(B::Vsharp)(c), Some(4), true).is_empty(), "V-SHARP");
        let mut set = Case::new(|c| { background(B::Pdf)(c); c.cfg.qsm_per_echo = true });
        set.cfg.bg_removal.offset_order = 3;
        assert!(!set.ids().contains(&ids[0]));
        let mut set = Case::new(|c| { tfi(c); c.cfg.qsm_per_echo = true });
        set.cfg.inversion.tfi.offset_order = 2;
        assert!(!set.ids().contains(&ids[1]));
    }

    /// With HEIDI on, every inversion but LSQR gets a `heidi.*` finding that offers LSQR (the
    /// authors' seed): at least as the authors' setting, more strongly for the regularised and
    /// the total-field methods.
    #[test]
    fn heidi_offers_lsqr_for_every_other_seed() {
        for &a in InversionAlgorithm::VARIANTS {
            let mut case = Case::new(|c| { inversion(a)(c); c.cfg.inversion.apply_heidi = true });
            // TKD/TSVD at the cone threshold, so their truncation rule does not fire too.
            case.cfg.inversion.tkd.threshold = 0.1;
            case.cfg.inversion.tsvd.threshold = 0.1;
            let lsqr: Vec<Strength> = evaluate(&case.input(), &case.facts).into_iter().filter(|f| {
                f.rule.setting == "inversion.algorithm" && f.rule.id.starts_with("heidi.")
                    && f.rule.default == Choice("lsqr")
            }).map(|f| f.rule.strength).collect();
            assert_eq!(!lsqr.is_empty(), a != InversionAlgorithm::Lsqr, "{a:?}: {:?}", case.ids());
            let minimal = HEIDI_UNREGULARISED_SEEDS.contains(&Choice(a.id()));
            if a != InversionAlgorithm::Lsqr {
                assert_eq!(lsqr.iter().all(|&s| s == Strength::Reference), minimal, "{a:?}: {lsqr:?}");
            }
        }
    }

    /// A configuration that violates each rule, keyed by rule id.
    fn violations() -> Vec<(&'static str, Case)> {
        use BgRemovalAlgorithm as B;
        use InversionAlgorithm as I;
        use SeparationAlgorithm as S;
        vec![
            ("medi.mask-bet", Case::new(inversion(I::Medi))),
            ("tfi.mask-bet", Case::new(inversion(I::Tfi))),
            ("pdf.mask-bet", Case::new(background(B::Pdf))),
            ("amp-pe.mask-bet", Case::new(inversion(I::AmpPe))),
            ("qsmnet.mask-bet", Case::new(inversion(I::QsmnetPlus))),
            ("qsmgan.mask-bet", Case::new(inversion(I::Qsmgan))),
            ("lpcnn.mask-bet", Case::new(inversion(I::Lpcnn))),
            ("nextqsm.mask-bet", Case::new(inversion(I::Nextqsm))),
            ("iqsm.mask-bet", Case::new(inversion(I::Iqsm))),
            ("bfrnet.mask-bet", Case::new(background(B::Bfrnet))),
            ("chi-sep.mask-bet", Case::new(separation(S::ChiSepMedi))),
            ("qsmnetme.mask-bet", Case::new(inversion(I::Qsmnetme))),
            ("decompose.mask-bet", Case::new(separation(S::Decompose))),
            // The default mask (phase quality, makehomogeneous, Otsu, erode 1) departs from each.
            ("medi.mask-input", Case::new(inversion(I::Medi))),
            ("medi.mask-no-correction", Case::new(inversion(I::Medi))),
            ("medi.mask-no-erosion", Case::new(inversion(I::Medi))),
            ("medi.bet-as-stored", Case::new(|c| {
                inversion(I::Medi)(c);
                c.cfg.masking.sections[0].generator = MaskOp::Bet(Default::default());
            })),
            ("chi-sep.mask-input", Case::new(separation(S::ChiSepIlsqr))),
            ("chi-sep.mask-no-correction", Case::new(separation(S::ChiSepNet))),
            ("chi-sep.mask-no-erosion", Case::new(separation(S::ChiSepMedi))),
            ("chi-sep.bet-as-stored", Case::new(|c| {
                separation(S::ChiSepMedi)(c);
                c.cfg.masking.sections[0].generator = MaskOp::Bet(Default::default());
            })),
            ("decompose.mask-input", Case::new(separation(S::Decompose))),
            ("decompose.mask-no-correction", Case::new(separation(S::Decompose))),
            ("decompose.mask-no-erosion", Case::new(separation(S::Decompose))),
            ("qsmart.mask-input", Case::new(inversion(I::Qsmart))),
            ("qsmart.mask-n4", Case::new(inversion(I::Qsmart))),
            ("qsmart.mask-n4-make-nii", Case::new(inversion(I::Qsmart))),
            ("qsmart.bet-f", Case::new(|c| {
                inversion(I::Qsmart)(c);
                c.cfg.masking.sections[0].generator = MaskOp::Bet(Default::default());
            })),
            ("qsmart.mask-no-erosion", Case::new(inversion(I::Qsmart))),
            ("qsmart.mask-threshold", Case::new(|c| {
                inversion(I::Qsmart)(c);
                c.cfg.masking.inhomogeneity_correction = InhomogeneityCorrection::N4;
                c.cfg.masking.sections[0].input = MaskingInput::MagnitudeFirst;
            })),
            ("sti.mask-threshold-gui", Case::new(inversion(I::Ilsqr))),
            ("sti.mask-input", Case::new(inversion(I::Ilsqr))),
            ("sti.mask-no-correction", Case::new(inversion(I::Ilsqr))),
            ("sti.mask-largest-component", Case::new(inversion(I::Ilsqr))),
            ("sti.mask-imfill", Case::new(inversion(I::Ilsqr))),
            ("sti.mask-no-erosion", Case::new(inversion(I::Ilsqr))),
            ("sti.vsharp-polish-mask", Case::new(inversion(I::Star))),
            ("sti.reference-none", Case::new(inversion(I::Ilsqr))),
            ("qsmart.mask-majority", Case::new(inversion(I::Qsmart))),
            ("qsmart.mask-close", Case::new(inversion(I::Qsmart))),
            ("mindgrab.wasm-heap", Case::new(|c| {
                c.cfg.masking.sections[0].generator = MaskOp::MindGrab(Default::default());
                c.facts.target = Target::Wasm;
            })),
            ("hd-bet.wasm-heap", Case::new(|c| {
                c.cfg.masking.sections[0].generator = MaskOp::HdBet(crate::bet::HdBetParams::default());
                c.facts.target = Target::Wasm;
            })),
            ("synthseg.wasm-windows", Case::new(|c| {
                c.seg = Some(SynthSegParams::default());
                c.facts.target = Target::Wasm;
            })),
            ("synthseg.wasm-128-window", Case::new(|c| {
                c.seg = Some(SynthSegParams {
                    inference: SynthSegInference::SlidingWindow { patch: 128, overlap: 48 },
                    ..SynthSegParams::low_memory()
                });
                c.facts.target = Target::Wasm;
            })),
            ("fansi.no-laplacian-multi-echo", Case::new(|c| {
                c.cfg.inversion.algorithm = I::Ndi;
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("qsmnet.unwrap-laplacian", Case::new(inversion(I::Qsmnet))),
            ("autoqsm.unwrap-laplacian", Case::new(inversion(I::Autoqsm))),
            ("qsmgan.unwrap-laplacian", Case::new(inversion(I::Qsmgan))),
            ("decompose.unwrap-laplacian", Case::new(separation(S::Decompose))),
            ("chi-sep.unwrap-romeo", Case::new(|c| {
                separation(S::ChiSepIlsqr)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("qsmnetme.unwrap-romeo", Case::new(|c| {
                inversion(I::Qsmnetme)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("chi-sep.romeo-weights", Case::new(separation(S::ChiSepIlsqr))),
            ("chi-sep.romeo-template", Case::new(|c| {
                separation(S::ChiSepMedi)(c);
                c.cfg.field_mapping.romeo_params.individual = true;
            })),
            ("chi-sep.romeo-template-echo", Case::new(|c| {
                separation(S::ChiSepNet)(c);
                c.cfg.field_mapping.romeo_params.template = 2;
            })),
            ("chi-sep.romeo-no-global-correction", Case::new(|c| {
                separation(S::ChiSepIlsqr)(c);
                c.cfg.field_mapping.romeo_params.correct_global = true;
            })),
            ("chi-sep.romeo-no-uncertain-rewrap", Case::new(separation(S::ChiSepMedi))),
            ("qsmnetme.romeo-weights", Case::new(inversion(I::Qsmnetme))),
            ("qsmnetme.romeo-template", Case::new(|c| {
                inversion(I::Qsmnetme)(c);
                c.cfg.field_mapping.romeo_params.individual = true;
            })),
            ("qsmnetme.romeo-template-echo", Case::new(|c| {
                inversion(I::Qsmnetme)(c);
                c.cfg.field_mapping.romeo_params.template = 1;
            })),
            ("qsmnetme.romeo-no-global-correction", Case::new(|c| {
                inversion(I::Qsmnetme)(c);
                c.cfg.field_mapping.romeo_params.correct_global = true;
            })),
            ("qsmnetme.romeo-no-uncertain-rewrap", Case::new(inversion(I::Qsmnetme))),
            ("field-mapping.phase-offsets", Case::new(|c| c.cfg.field_mapping.phase_offset_removal = false)),
            ("field-mapping.bipolar-needs-three-echoes", Case::new(|c| {
                c.cfg.field_mapping.bipolar_correction = true;
                c.facts.echo_count = Some(2);
            })),
            ("bgremove.single-echo-offset", Case::new(|c| { background(B::Ismv)(c); c.facts.echo_count = Some(1) })),
            ("bgremove.single-echo-offset", Case::new(|c| { background(B::Pdf)(c); c.cfg.qsm_per_echo = true })),
            ("laplacian.non-eroding-bfr", Case::new(|c| {
                background(B::Lbv)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
                c.cfg.field_mapping.phase_offset_removal = false;
            })),
            ("field-mapping.bipolar-needs-offset-removal", Case::new(|c| {
                c.cfg.field_mapping.bipolar_correction = true;
                c.cfg.field_mapping.phase_offset_removal = false;
            })),
            ("medi.field-complex-fit", Case::new(inversion(I::Medi))),
            ("pdf.field-complex-fit", Case::new(background(B::Pdf))),
            ("r2star-qsm.field-complex-fit", Case::new(separation(S::R2starQsm))),
            ("amp-pe.echo-combination", Case::new(|c| { inversion(I::AmpPe)(c); linear_fit(c) })),
            ("amp-pe.echo-weights", Case::new(inversion(I::AmpPe))),
            ("qsmnet.echo-combination", Case::new(|c| { inversion(I::Qsmnet)(c); linear_fit(c) })),
            ("qsmnet.echo-weights", Case::new(inversion(I::Qsmnet))),
            ("autoqsm.echo-combination", Case::new(|c| { inversion(I::Autoqsm)(c); linear_fit(c) })),
            ("autoqsm.echo-weights", Case::new(inversion(I::Autoqsm))),
            ("chi-sep.echo-combination", Case::new(|c| { separation(S::ChiSepNet)(c); linear_fit(c) })),
            ("chi-sep.echo-weights", Case::new(separation(S::ChiSepIlsqr))),
            ("qsmnetme.echo-combination", Case::new(|c| { inversion(I::Qsmnetme)(c); linear_fit(c) })),
            ("qsmnetme.echo-weights", Case::new(inversion(I::Qsmnetme))),
            ("hdqsm.bg-pdf", Case::new(inversion(I::Hdqsm))),
            ("amp-pe.bg-pdf", Case::new(inversion(I::AmpPe))),
            ("lsqr.bg-sharp", Case::new(inversion(I::Lsqr))),
            ("heidi.local-field", Case::new(|c| { inversion(I::Tfi)(c); c.cfg.inversion.apply_heidi = true })),
            ("heidi.seed-lsqr", Case::new(|c| {
                inversion(I::Tkd)(c);
                c.cfg.inversion.apply_heidi = true;
                c.cfg.inversion.tkd.threshold = 0.1;
            })),
            ("heidi.seed-regularised", Case::new(|c| { inversion(I::Medi)(c); c.cfg.inversion.apply_heidi = true })),
            ("heidi.tkd-cone", Case::new(|c| { inversion(I::Tkd)(c); c.cfg.inversion.apply_heidi = true })),
            ("heidi.tsvd-cone", Case::new(|c| { inversion(I::Tsvd)(c); c.cfg.inversion.apply_heidi = true })),
            ("rts.bg-vsharp", Case::new(background(B::Pdf))),
            ("xqsm.bg-resharp", Case::new(inversion(I::Xqsm))),
            ("qsmnet.bg-vsharp", Case::new(|c| { inversion(I::Qsmnet)(c); background(B::Lbv)(c) })),
            ("qsmgan.bg-vsharp", Case::new(|c| { inversion(I::Qsmgan)(c); background(B::Lbv)(c) })),
            ("lpcnn.bg-vsharp", Case::new(|c| { inversion(I::Lpcnn)(c); background(B::Lbv)(c) })),
            ("chi-sep.bg-vsharp", Case::new(|c| { separation(S::ChiSepIlsqr)(c); background(B::Pdf)(c) })),
            ("qsmnetme.bg-vsharp", Case::new(|c| { inversion(I::Qsmnetme)(c); background(B::Pdf)(c) })),
            ("r2star-qsm.bg-pdf", Case::new(separation(S::R2starQsm))),
            ("decompose.fit-paper", Case::new(separation(S::Decompose))),
            ("decompose.bg-vsharp", Case::new(|c| { separation(S::Decompose)(c); background(B::Pdf)(c) })),
            ("star.padding", Case::new(|c| {
                c.cfg.inversion.algorithm = I::Star;
                c.cfg.inversion.star.pad = [12; 3];
            })),
            ("chi-sep-ilsqr.qsm-ilsqr", Case::new(separation(S::ChiSepIlsqr))),
            ("chi-sep-medi.qsm-ilsqr", Case::new(separation(S::ChiSepMedi))),
            ("chi-sep-medi.csf-r2star-nnls", Case::new(separation(S::ChiSepMedi))),
            ("medi.bg-pdf", Case::new(inversion(I::Medi))),
            ("medi.pdf-imagespace", Case::new(|c| {
                inversion(I::Medi)(c);
                background(B::Pdf)(c);
                c.facts.b0_direction = Some((0.0, 0.17, 0.98));
            })),
            ("sti.vsharp-min-radius", Case::new(|c| { inversion(I::Ilsqr)(c); c.cfg.bg_removal.vsharp.min_radius = 1.0 })),
            ("sti.vsharp-radius-step", Case::new(|c| { inversion(I::Star)(c); c.cfg.bg_removal.vsharp.radius_step = 2.0 })),
            ("sti.ilsqr-iterations", Case::new(inversion(I::Ilsqr))),
            ("chi-sep.ilsqr-iterations", Case::new(|c| {
                separation(S::ChiSepIlsqr)(c);
                inversion(I::Ilsqr)(c);
                c.cfg.inversion.ilsqr.max_iter = 40;
            })),
            ("sti.ilsqr-single", Case::new(inversion(I::Ilsqr))),
            ("qsmart.ilsqr-single", Case::new(inversion(I::Qsmart))),
            ("qsmart.offset-grid", Case::new(inversion(I::Qsmart))),
            ("qsmart.frangi-c-relative", Case::new(inversion(I::Qsmart))),
            ("qsmart.fit-threshold", Case::new(|c| {
                inversion(I::Qsmart)(c);
                c.cfg.field_mapping.b0_estimation = B0EstimationMethod::QsmartEchofit {
                    fit_threshold: crate::utils::QsmartFitThreshold::Percentile(99.0),
                };
            })),
            ("heidi.denoise-itk-float", Case::new(|c| { inversion(I::Lsqr)(c); c.cfg.inversion.apply_heidi = true })),
            ("sti.ilsqr-pad", Case::new(|c| { inversion(I::Ilsqr)(c); c.cfg.inversion.ilsqr.pad_mm = 6.0 })),
            ("field-mapping.phase-offset-sigma", Case::new(|c| c.cfg.field_mapping.phase_offset_sigma_mm = [10.0, 10.0, 5.0])),
            ("medi-msmv.three-echoes", Case::new(|c| {
                inversion(I::Medi)(c);
                c.cfg.inversion.medi.msmv = Some(Default::default());
                c.facts.echo_count = Some(2);
            })),
            ("medi-msmv.bg-removal", Case::new(|c| {
                inversion(I::Medi)(c);
                c.cfg.inversion.medi.msmv = Some(Default::default());
                background(B::Sharp)(c);
            })),
            ("medi-msmv.prefilter", Case::new(|c| {
                inversion(I::Medi)(c);
                c.cfg.inversion.medi.msmv =
                    Some(crate::inversion::MsmvParams { prefilter: false, ..Default::default() });
            })),
            ("fansi.te-spacing", Case::new(|c| { inversion(I::FansiTgv)(c); c.cfg.inversion.fansi.te = crate::EchoTime::First })),
            ("ndi.te-first", Case::new(|c| { inversion(I::Ndi)(c); c.cfg.inversion.ndi.te = crate::EchoTime::Spacing })),
            ("iharperella.whole-rim", Case::new(background(B::Iharperella))),
            ("harperella.bg-iharperella", Case::new(background(B::Harperella))),
            ("ndi.weight-norm-in-vivo", Case::new(inversion(I::Ndi))),
            ("ndi-auto.tau", Case::new(|c| { inversion(I::Ndi)(c); c.cfg.inversion.ndi.auto_stop = true })),
            ("ndi-auto.alpha", Case::new(|c| { inversion(I::Ndi)(c); c.cfg.inversion.ndi.auto_stop = true })),
            ("ndi-auto.max-iter", Case::new(|c| { inversion(I::Ndi)(c); c.cfg.inversion.ndi.auto_stop = true })),
            ("whqsm.flat-in-mask", Case::new(inversion(I::Whqsm))),
            ("whqsm.single-echo-alpha1", Case::new(|c| { inversion(I::Whqsm)(c); c.facts.echo_count = Some(1) })),
            ("whqsm.single-echo-mu1", Case::new(|c| { inversion(I::Whqsm)(c); c.facts.echo_count = Some(1) })),
            ("l1qsm.te-first", Case::new(|c| { inversion(I::L1qsm)(c); c.cfg.inversion.l1qsm.te = crate::EchoTime::Sum })),
            ("whqsm.flat-weight-te-spacing", Case::new(|c| { inversion(I::Whqsm)(c); c.cfg.inversion.whqsm.te = crate::EchoTime::Spacing })),
            ("whqsm.magnitude-weight-te-spacing", Case::new(|c| {
                inversion(I::Whqsm)(c);
                c.cfg.inversion.whqsm.weight = crate::inversion::WhQsmWeight::InVivo;
            })),
            ("star.te-sum", Case::new(|c| { inversion(I::Star)(c); c.cfg.inversion.star.te = crate::EchoTime::First })),
            ("medi.te-spacing", Case::new(|c| { inversion(I::Medi)(c); c.cfg.inversion.medi.te = crate::EchoTime::First })),
            ("tfi.te-spacing", Case::new(|c| { inversion(I::Tfi)(c); c.cfg.inversion.tfi.te = crate::EchoTime::Last })),
            ("tfi.single-echo-offset", Case::new(|c| { inversion(I::Tfi)(c); c.facts.echo_count = Some(1) })),
            ("tfi.single-echo-offset", Case::new(|c| { inversion(I::Tfi)(c); c.cfg.qsm_per_echo = true })),
            ("heidi.te-last", Case::new(|c| {
                inversion(I::Lsqr)(c);
                c.cfg.inversion.apply_heidi = true;
                c.cfg.inversion.heidi.te = crate::EchoTime::First;
            })),
            ("sti.bg-vsharp", Case::new(|c| { inversion(I::Star)(c); background(B::Pdf)(c) })),
            ("sti.vsharp-no-deconvolve", Case::new(|c| { inversion(I::Ilsqr)(c); c.cfg.bg_removal.vsharp.deconvolve = true })),
            ("sti.vsharp-radius", Case::new(|c| { inversion(I::Ilsqr)(c); c.cfg.bg_removal.vsharp.max_radius = 8.0 })),
            ("sti.vsharp-grid", Case::new(|c| { inversion(I::Star)(c); c.cfg.bg_removal.vsharp.grid = crate::bgremove::VsharpGrid::Native })),
            ("resharp.radius", Case::new(|c| { background(B::Resharp)(c); c.cfg.bg_removal.resharp.radius = 6.0 })),
            ("resharp.iterations", Case::new(|c| { background(B::Resharp)(c); c.cfg.bg_removal.resharp.max_iter = 30 })),
            ("pdf.cg-iterations", Case::new(background(B::Pdf))),
            ("pdf.space-oblique", Case::new(|c| {
                background(B::Pdf)(c);
                c.cfg.bg_removal.pdf.space = crate::bgremove::DipoleKernelSpace::ImageSpace;
                c.facts.b0_direction = Some((0.0, 0.17, 0.98));
            })),
            ("lbv.tolerance", Case::new(|c| { background(B::Lbv)(c); c.cfg.bg_removal.lbv.tol = 1e-6 })),
            ("ismv-qsmjl.tolerance", Case::new(|c| { background(B::Ismv)(c); c.cfg.bg_removal.ismv.variant = crate::bgremove::IsmvVariant::QsmJl })),
            ("ismv-qsmjl.max-iterations", Case::new(|c| { background(B::Ismv)(c); c.cfg.bg_removal.ismv.variant = crate::bgremove::IsmvVariant::QsmJl })),
            ("sti.unwrap-laplacian", Case::new(inversion(I::Ilsqr))),
            ("sti.laplacian-solver", Case::new(|c| {
                inversion(I::Star)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("qsmart.unwrap-laplacian", Case::new(inversion(I::Qsmart))),
            ("qsmart.laplacian-solver", Case::new(|c| {
                inversion(I::Qsmart)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("qsmart.field-echofit", Case::new(inversion(I::Qsmart))),
            ("qsmart.unwrap-unmasked", Case::new(|c| {
                inversion(I::Qsmart)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("sti.unwrap-unmasked", Case::new(|c| {
                inversion(I::Ilsqr)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("sti.no-phase-offset-removal", Case::new(|c| {
                inversion(I::Ilsqr)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("qsmart.no-phase-offset-removal", Case::new(|c| {
                inversion(I::Qsmart)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("ukb.no-phase-offset-removal", Case::new(|c| {
                ukb(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("sti.echo-combination", Case::new(|c| { inversion(I::Star)(c); linear_fit(c) })),
            ("sti.echo-weights", Case::new(inversion(I::Ilsqr))),
            ("ukb.coil-combination", Case::new(ukb)),
            ("ukb.mask-supplied", Case::new(ukb)),
            ("ukb.mask-supplied-threshold", Case::new(|c| { ukb(c); c.cfg.masking.source = MaskSource::Supplied })),
            ("ukb.phase-scaling", Case::new(ukb)),
            ("ukb.field-strength-nominal", Case::new(ukb)),
            ("ukb.reference-csf", Case::new(ukb)),
            ("ukb.reference-ventricles", Case::new(|c| { ukb(c); c.cfg.reference = QsmReference::Region })),
            ("ukb.reference-mixture-csf", Case::new(|c| { ukb(c); c.cfg.reference = QsmReference::Region })),
            ("ukb.reference-erosion", Case::new(|c| { ukb(c); c.cfg.reference = QsmReference::Region })),
            ("ukb-coil.mask-supplied", Case::new(|c| { c.cfg.field_mapping.coil_combination = CoilCombination::Ukb })),
            ("ukb.mask-hd-bet", Case::new(ukb)),
            ("ukb.mask-hd-bet-window", Case::new(|c| {
                ukb(c);
                c.cfg.masking.sections[0].generator = MaskOp::HdBet(crate::bet::HdBetParams::default());
            })),
            ("ukb.inversion-ilsqr", Case::new(ukb)),
            ("ukb.unwrap-laplacian", Case::new(|c| { ukb(c); inversion(I::Ilsqr)(c) })),
            ("ukb.laplacian-solver", Case::new(|c| {
                ukb(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("ukb.unwrap-masked", Case::new(|c| {
                ukb(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
                c.cfg.field_mapping.laplacian_unmasked = true;
            })),
            ("ukb.laplacian-keep-outside", Case::new(|c| {
                ukb(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            })),
            ("ukb.echo-combination", Case::new(|c| { ukb(c); linear_fit(c) })),
            ("ukb.echo-weights", Case::new(ukb)),
            ("ukb.bg-vsharp", Case::new(|c| { ukb(c); background(B::Pdf)(c) })),
            ("ukb.ilsqr-iterations", Case::new(|c| { ukb(c); inversion(I::Ilsqr)(c); c.cfg.inversion.ilsqr.max_iter = 40 })),
            ("ukb.ilsqr-pad", Case::new(|c| { ukb(c); inversion(I::Ilsqr)(c) })),
            ("qsmart.mask-bet", Case::new(inversion(I::Qsmart))),
            ("qsmart.inner-inversion", Case::new(|c| {
                inversion(I::Qsmart)(c);
                c.cfg.inversion.qsmart.inversion = I::Star;
            })),
            ("qsmart.ilsqr-iterations", Case::new(|c| { inversion(I::Qsmart)(c); c.cfg.inversion.qsmart.ilsqr_max_iter = 100 })),
            ("qsmart.ilsqr-pad", Case::new(|c| { inversion(I::Qsmart)(c); c.cfg.inversion.qsmart.ilsqr_pad_mm = 12.0 })),
            ("r2star-qsm.qsm-medi", Case::new(separation(S::R2starQsm))),
            ("decompose.qsm-star", Case::new(separation(S::Decompose))),
            ("decompose.star-pad", Case::new(|c| {
                separation(S::Decompose)(c);
                c.cfg.inversion.algorithm = I::Star;
                c.cfg.inversion.star.pad = [8, 8, 20];
            })),
            ("decompose.qsm-per-echo", Case::new(separation(S::Decompose))),
            ("decompose.unwrap-7t", Case::new(|c| {
                separation(S::Decompose)(c);
                c.facts.field_strength = Some(7.0);
            })),
            ("decompose.chi-bound-7t", Case::new(|c| {
                separation(S::Decompose)(c);
                c.facts.field_strength = Some(7.0);
            })),
            ("decompose.reference-mean", Case::new(|c| {
                separation(S::Decompose)(c);
                c.cfg.reference = QsmReference::None;
            })),
            ("susep-net.qsm-iqsm-plus", Case::new(separation(S::SusepNet))),
            ("chi-sepnet.min-resolution", Case::new(|c| {
                separation(S::ChiSepNet)(c);
                c.facts.voxel_size = Some((0.5, 0.5, 0.5));
            })),
            ("medi.reference-none", Case::new(inversion(I::Medi))),
            ("qsmart.reference-none", Case::new(inversion(I::Qsmart))),
            ("heidi.reference-none", Case::new(|c| { inversion(I::Lsqr)(c); c.cfg.inversion.apply_heidi = true })),
            ("chi-sep.reference-none", Case::new(|c| {
                separation(S::ChiSepIlsqr)(c);
                c.cfg.inversion.algorithm = I::Ilsqr;
            })),
            ("chi-sepnet.tukey-not-philips", Case::new(separation(S::ChiSepNet))),
            ("chi-sep.tukey-not-philips", Case::new(separation(S::ChiSepMedi))),
            ("chi-sep.tukey-philips", Case::new(|c| {
                separation(S::ChiSepIlsqr)(c);
                c.facts.manufacturer = Some(Manufacturer::Philips);
                c.cfg.tukey_window = 0.4;
            })),
            ("complex-fit.unwrap-region-growing", Case::new(|c| {
                c.cfg.field_mapping.b0_estimation = B0EstimationMethod::ComplexFit(Default::default());
            })),
            ("complex-fit.uneven-echoes", Case::new(|c| {
                c.cfg.field_mapping.b0_estimation = B0EstimationMethod::ComplexFit(Default::default());
                c.facts.echo_times = Some(vec![0.0077, 0.01337, 0.01879, 0.02525]);
            })),
            ("chi-sepnet.tukey-philips", Case::new(|c| {
                separation(S::ChiSepNet)(c);
                c.facts.manufacturer = Some(Manufacturer::Philips);
                c.cfg.tukey_window = 0.4;
            })),
        ]
    }

    /// Every path a rule names is one [`current`] reads, every default passes its own test, and
    /// every id is unique.
    #[test]
    fn rules_are_well_formed() {
        let cfg = QsmPipelineConfig::default();
        let input = RuleInput::pipeline(&cfg);
        let facts = ScanFacts::default();
        let known = |p: &str| SETTINGS.iter().any(|(s, _)| *s == p);
        let mut ids = std::collections::HashSet::new();
        for r in RULES {
            assert!(ids.insert(r.id), "duplicate rule id {}", r.id);
            assert!(!r.when.is_empty(), "{}: no trigger", r.id);
            assert!(matches!(r.trigger(), Condition::Setting { .. }), "{}: the trigger is a choice", r.id);
            assert!(known(r.setting), "{}: {} not in SETTINGS", r.id, r.setting);
            for c in r.when {
                if let Condition::Setting { setting, .. } | Condition::Unless { setting, .. } = c {
                    assert!(known(setting), "{}: {setting} not in SETTINGS", r.id);
                }
            }
            let d = match r.default {
                Value::Bool(b) => Current::Bool(b),
                Value::Number(x) => Current::Number(x),
                Value::Choice(s) => Current::Choice(s),
                Value::Vector(v) => Current::Vector(v.to_vec()),
            };
            assert!(r.expect.passes(&d), "{}: default does not pass its own test", r.id);
            assert!(!r.reason.is_empty() && !r.source.is_empty(), "{}: reason and source", r.id);
        }
        for (p, _) in SETTINGS {
            assert!(current(&input, &facts, p).is_some(), "{p} in SETTINGS but unreadable");
        }
    }

    /// The default pipeline (with SynthSeg's defaults, natively) raises nothing, with or without
    /// scan facts. χ-separation is not part of the default pipeline: its default method's rules
    /// fire on the default QSM settings, because the χ-separation toolbox's pipeline differs
    /// from them.
    #[test]
    fn default_config_raises_nothing() {
        for facts in [ScanFacts::default(), facts()] {
            let c = Case { seg: Some(SynthSegParams::default()), facts, ..Case::new(|_| {}) };
            assert!(c.ids().is_empty(), "{:?}", c.ids());
        }
    }

    /// Each rule fires on a configuration that violates it, and every rule has such a case.
    #[test]
    fn each_rule_fires_on_a_violation() {
        let cases = violations();
        for r in RULES {
            assert!(cases.iter().any(|(id, _)| *id == r.id), "{}: no violating case", r.id);
        }
        for (id, case) in &cases {
            assert!(RULES.iter().any(|r| r.id == *id), "{id}: not a rule");
            assert!(case.ids().contains(id), "{id} did not fire: {:?}", case.ids());
        }
    }

    /// Each rule's kind follows its strength: only `Reference` rules are the authors' setting,
    /// and the JSON form says which.
    #[test]
    fn kinds_follow_strengths() {
        for r in RULES {
            assert_eq!(r.kind() == Kind::Reference, r.strength == Strength::Reference, "{}", r.id);
        }
        let json = serde_json::to_value(RULES).unwrap();
        for (r, j) in RULES.iter().zip(json.as_array().unwrap()) {
            assert_eq!(j["kind"], serde_json::to_value(r.kind()).unwrap(), "{}", r.id);
        }
        let kind = |id: &str| RULES.iter().find(|r| r.id == id).unwrap().kind();
        // Ashley's examples (2026-11-04): the authors' pairing vs better for a stated reason.
        assert_eq!(kind("complex-fit.unwrap-region-growing"), Kind::Reference);
        assert_eq!(kind("chi-sepnet.tukey-not-philips"), Kind::Reference);
        assert_eq!(kind("qsmnet.bg-vsharp"), Kind::Reference);
        assert_eq!(kind("heidi.seed-lsqr"), Kind::Reference);
        assert_eq!(kind("heidi.seed-regularised"), Kind::Reasoned);
        assert_eq!(kind("pdf.cg-iterations"), Kind::Reasoned);
    }

    /// Precedence, and the basis matching each strength.
    #[test]
    fn strengths_order_and_rest_on_their_basis() {
        use Strength::*;
        assert!(Required > Recommended && Recommended > Discouraged && Discouraged > Suggested && Suggested > Reference);
        for r in RULES {
            match r.strength {
                Reference => assert!(matches!(r.basis, Basis::ReferenceChoice | Basis::Stated), "{}", r.id),
                Recommended => assert!(matches!(r.basis, Basis::Stated | Basis::Measured), "{}", r.id),
                Suggested => assert!(matches!(r.basis, Basis::Measured | Basis::Stated), "{}", r.id),
                Required | Discouraged => assert_ne!(r.basis, Basis::ReferenceChoice, "{}", r.id),
            }
        }
    }

    /// Scan-dependent rules stay silent until the scan is known.
    #[test]
    fn unknown_facts_do_not_fire() {
        for (id, case) in violations() {
            let r = RULES.iter().find(|r| r.id == id).unwrap();
            let blind = Case { facts: ScanFacts { target: case.facts.target, ..Default::default() }, ..case };
            if r.needs_scan() {
                assert!(!blind.ids().contains(&id), "{id} fired without scan facts");
            }
        }
    }

    /// The complex fit is discouraged on unevenly spaced echoes only: not on an even train (to
    /// sidecar rounding), two echoes, or echo times not yet known, and not for another B0 method.
    #[test]
    fn complex_fit_is_discouraged_on_uneven_echoes_only() {
        let fires = |te: Option<Vec<f64>>, complex: bool| {
            Case::new(|c| {
                if complex {
                    c.cfg.field_mapping.b0_estimation = B0EstimationMethod::ComplexFit(Default::default());
                }
                c.facts.echo_times = te;
            })
            .ids()
            .contains(&"complex-fit.uneven-echoes")
        };
        assert!(fires(Some(vec![0.0077, 0.01337, 0.01879, 0.02525, 0.03171, 0.03817]), true));
        assert!(fires(Some(vec![0.005, 0.010, 0.020]), true));
        assert!(!fires(Some(vec![0.005, 0.010, 0.020]), false), "another B0 estimation");
        assert!(!fires(Some(vec![4.92e-3, 9.84e-3, 14.77e-3, 19.68e-3]), true), "even to sidecar rounding");
        assert!(!fires(Some(vec![0.005, 0.012]), true), "two echoes are evenly spaced");
        assert!(!fires(None, true), "echo times not known");
        let r = RULES.iter().find(|r| r.id == "complex-fit.uneven-echoes").unwrap();
        assert_eq!((r.strength, r.basis, r.default), (Strength::Discouraged, Basis::Measured, Choice("weighted-avg")));
        assert!(r.needs_scan());
    }

    #[test]
    fn hd_bet_low_memory_resolves_it() {
        let c = Case::new(|c| {
            c.cfg.masking.sections[0].generator = MaskOp::HdBet(crate::bet::HdBetParams::low_memory());
            c.facts.target = Target::Wasm;
        });
        assert!(!c.ids().contains(&"hd-bet.wasm-heap"));
    }

    #[test]
    fn synthseg_window_scales_with_the_grid() {
        let c = Case::new(|c| {
            c.seg = Some(SynthSegParams {
                inference: SynthSegInference::SlidingWindow { patch: 128, overlap: 48 },
                ..SynthSegParams::low_memory()
            });
            c.facts.target = Target::Wasm;
            c.facts.dims = Some((184, 256, 128));
        });
        assert!(!c.ids().contains(&"synthseg.wasm-128-window"));
        let low = Case { seg: Some(SynthSegParams::low_memory()), ..c };
        assert!(low.ids().is_empty(), "{:?}", low.ids());
    }

    /// Rules are scoped to their trigger: STAR's padding is not reported when STAR is not chosen,
    /// and background-removal rules are silent when the inversion skips background removal.
    #[test]
    fn rules_are_scoped() {
        let c = Case::new(|c| c.cfg.inversion.star.pad = [12; 3]);
        assert!(c.ids().is_empty(), "{:?}", c.ids());
        // AutoQSM takes the total field: LBV is never run, so no BFR rule fires for it.
        let c = Case::new(|c| {
            c.cfg.inversion.algorithm = InversionAlgorithm::Autoqsm;
            c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Lbv;
        });
        assert!(!c.ids().iter().any(|id| id.contains(".bg-")), "{:?}", c.ids());
        // Fixed per the defaults, the findings go away.
        let c = Case::new(|c| {
            c.cfg.inversion.algorithm = InversionAlgorithm::Hdqsm;
            c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Pdf;
            c.cfg.masking.sections[0].generator = MaskOp::Bet(Default::default());
            c.cfg.field_mapping.b0_estimation = B0EstimationMethod::ComplexFit(Default::default());
            c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::MediRegionGrowing;
            c.cfg.bg_removal.pdf.n_cg = 300;
        });
        assert!(c.ids().is_empty(), "{:?}", c.ids());
    }

    /// The χ-separation toolbox's ROMEO is the command line's ([`RomeoParams::romeo_cli`]): with
    /// those settings no ROMEO rule fires; the template rules are silent in individual mode, and
    /// all of them when ROMEO does not unwrap.
    #[test]
    fn chi_sep_romeo_is_the_command_line() {
        use crate::unwrap::RomeoParams;
        let romeo = |c: &Case| c.ids().into_iter().filter(|id| id.contains(".romeo-")).collect::<Vec<_>>();
        for s in [SeparationAlgorithm::ChiSepIlsqr, SeparationAlgorithm::ChiSepMedi, SeparationAlgorithm::ChiSepNet] {
            let c = Case::new(|c| {
                separation(s)(c);
                c.cfg.field_mapping.romeo_params = RomeoParams::romeo_cli();
            });
            assert!(romeo(&c).is_empty(), "{s:?}: {:?}", romeo(&c));
            let c = Case::new(|c| {
                separation(s)(c);
                c.cfg.field_mapping.romeo_params.individual = true;
            });
            assert_eq!(romeo(&c), ["chi-sep.romeo-weights", "chi-sep.romeo-template"], "{s:?}");
            let c = Case::new(|c| {
                separation(s)(c);
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Laplacian;
            });
            assert!(romeo(&c).is_empty(), "{s:?}: {:?}", romeo(&c));
        }
        let c = Case::new(|c| {
            inversion(InversionAlgorithm::Qsmnetme)(c);
            c.cfg.field_mapping.romeo_params = RomeoParams::romeo_cli();
        });
        assert!(romeo(&c).is_empty(), "{:?}", romeo(&c));
        assert_eq!(RomeoParams::romeo_cli().weights_id(), "romeo3");
        assert_eq!(RomeoParams::default().weights_id(), "romeo4");
        assert_eq!(RomeoParams { mag_weight: true, ..RomeoParams::default() }.weights_id(), "custom");
    }

    /// PDF's kernel on an oblique B0: the default is the k-space kernel; the image-space kernel
    /// is discouraged only when B0 is oblique by PDF.m's own test, and MEDI's pipeline keeps it as
    /// the authors' setting. Silent on an axial or unknown B0.
    #[test]
    fn pdf_discourages_the_image_space_kernel_on_an_oblique_b0() {
        use crate::bgremove::DipoleKernelSpace as K;
        assert_eq!(crate::bgremove::PdfParams::default().space, K::KSpace);
        let r = RULES.iter().find(|r| r.id == "pdf.space-oblique").unwrap();
        assert_eq!((r.strength, r.basis, r.default), (Strength::Discouraged, Basis::Measured, Choice("kspace")));
        let fired = |medi: bool, space: K, b0: Option<(f64, f64, f64)>| -> Vec<&'static str> {
            Case::new(|c| {
                if medi {
                    c.cfg.inversion.algorithm = InversionAlgorithm::Medi;
                }
                c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Pdf;
                c.cfg.bg_removal.pdf.space = space;
                c.facts.b0_direction = b0;
            }).ids().into_iter().filter(|id| id.contains("space")).collect()
        };
        let ten = (0.0, 10f64.to_radians().sin(), 10f64.to_radians().cos());
        let tilted = Some(ten);
        let slight = Some((0.0, 0.3f64.to_radians().sin(), 0.3f64.to_radians().cos()));
        assert_eq!(fired(false, K::ImageSpace, tilted), ["pdf.space-oblique"]);
        assert!(fired(false, K::KSpace, tilted).is_empty());
        for b0 in [Some((0.0, 0.0, 1.0)), slight, None] {
            assert!(fired(false, K::ImageSpace, b0).is_empty(), "{b0:?}");
            assert!(fired(true, K::KSpace, b0).is_empty(), "{b0:?}");
        }
        // Under MEDI, one finding either way: the authors' kernel, or the discouragement of it.
        assert_eq!(fired(true, K::KSpace, tilted), ["medi.pdf-imagespace"]);
        assert_eq!(fired(true, K::ImageSpace, tilted), ["pdf.space-oblique"]);
        // The fact comes from ScanMetadata's B0 direction.
        let meta = crate::pipeline::config::ScanMetadata {
            dims: (8, 8, 8),
            voxel_size: (1.0, 1.0, 1.0),
            echo_times: vec![0.005],
            field_strength: 3.0,
            b0_direction: ten,
            slice_geometry: None,
            affine: None,
        };
        let facts = ScanFacts::from_metadata(&meta, Target::Native);
        let cfg = QsmPipelineConfig::default();
        assert_eq!(facts.fact(Fact::ObliqueB0, &RuleInput::pipeline(&cfg)), Some(Current::Bool(true)));
    }

    /// PDF's iteration count: the default is PDF.m's 30, and 300 (or more) is a measured
    /// suggestion, silent once followed and when PDF is not run.
    #[test]
    fn pdf_suggests_more_iterations() {
        let id = "pdf.cg-iterations";
        let r = RULES.iter().find(|r| r.id == id).unwrap();
        assert_eq!((r.strength, r.basis, r.default), (Strength::Recommended, Basis::Measured, Number(300.0)));
        assert_eq!(crate::bgremove::PdfParams::default().n_cg, 30);
        let with = |n: usize| Case::new(|c| {
            c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Pdf;
            c.cfg.bg_removal.pdf.n_cg = n;
        }).ids().contains(&id);
        assert!(with(30) && with(299));
        assert!(!with(300) && !with(1000));
        // Not in play without PDF, nor when the inversion skips background removal.
        assert!(!Case::new(|c| c.cfg.bg_removal.pdf.n_cg = 30).ids().contains(&id));
        let total_field = Case::new(|c| {
            c.cfg.inversion.algorithm = InversionAlgorithm::Autoqsm;
            c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Pdf;
        });
        assert!(!total_field.ids().contains(&id), "{:?}", total_field.ids());
    }

    /// χ-sepnet's toolbox route, χ-sep-MEDI and χ-sep-iLSQR suggest the toolbox's Tukey window by
    /// manufacturer (the authors' setting, never preselected): 0 for Philips, the script's 0.4
    /// for every other known manufacturer; nothing on χ-sepnet's native route, with other
    /// separation methods, for an unknown manufacturer, or once followed.
    #[test]
    fn chi_sepnet_suggests_the_vendor_tukey_window() {
        use crate::separation::ChiSepNetRoute;
        let ids = |m: Option<Manufacturer>, route: ChiSepNetRoute, tukey: f64| Case::new(|c| {
            separation(SeparationAlgorithm::ChiSepNet)(c);
            c.sep.as_mut().unwrap().chi_sepnet.route = route;
            c.facts.manufacturer = m;
            c.cfg.tukey_window = tukey;
        }).ids().into_iter().filter(|id| id.starts_with("chi-sepnet.tukey")).collect::<Vec<_>>();
        let (sg, ph) = ("chi-sepnet.tukey-not-philips", "chi-sepnet.tukey-philips");
        use Manufacturer::*;
        use ChiSepNetRoute::*;
        assert_eq!(ids(Some(Siemens), Toolbox, 0.0), [sg]);
        assert_eq!(ids(Some(Ge), Toolbox, 0.2), [sg]);
        assert!(ids(Some(Ge), Toolbox, 0.4).is_empty());
        assert_eq!(ids(Some(Philips), Toolbox, 0.4), [ph]);
        assert!(ids(Some(Philips), Toolbox, 0.0).is_empty());
        assert_eq!(ids(Some(Other), Toolbox, 0.0), [sg]);
        assert!(ids(None, Toolbox, 0.0).is_empty());
        assert!(ids(Some(Siemens), Native, 0.0).is_empty());
        let r = RULES.iter().find(|r| r.id == sg).unwrap();
        assert_eq!((r.strength, r.basis, r.default), (Strength::Reference, Basis::Stated, Number(0.4)));
        assert!(r.needs_scan());
        // χ-sep-MEDI and χ-sep-iLSQR: the same values, under their own rule ids.
        let tukey = |a: SeparationAlgorithm, m: Manufacturer, t: f64| Case::new(|c| {
            separation(a)(c);
            c.facts.manufacturer = Some(m);
            c.cfg.tukey_window = t;
        }).ids().into_iter().filter(|id| id.contains(".tukey")).collect::<Vec<_>>();
        for a in [SeparationAlgorithm::ChiSepMedi, SeparationAlgorithm::ChiSepIlsqr] {
            for m in [Siemens, Ge, Other] {
                assert_eq!(tukey(a, m, 0.0), ["chi-sep.tukey-not-philips"], "{a:?} {m:?}");
                assert!(tukey(a, m, 0.4).is_empty(), "{a:?} {m:?}");
            }
            assert_eq!(tukey(a, Philips, 0.4), ["chi-sep.tukey-philips"], "{a:?}");
            assert!(tukey(a, Philips, 0.0).is_empty(), "{a:?}");
        }
        // Not with the other separation methods.
        for a in [SeparationAlgorithm::Decompose, SeparationAlgorithm::R2starQsm, SeparationAlgorithm::SusepNet] {
            assert!(tukey(a, Siemens, 0.0).is_empty(), "{a:?}");
        }
        for id in ["chi-sep.tukey-not-philips", "chi-sep.tukey-philips", "chi-sepnet.tukey-philips"] {
            assert_eq!(RULES.iter().find(|r| r.id == id).unwrap().kind(), Kind::Reference, "{id}");
        }
    }

    /// The toolboxes that reference nothing after their inversion (MEDI, QSMART, LSQR with HEIDI)
    /// ask for no referencing; HEIDI only with its own seed, and DECOMPOSE keeps the mean.
    #[test]
    fn toolboxes_that_reference_nothing_after_the_inversion() {
        let fires = |c: Case, id: &str| c.ids().contains(&id);
        let with = |a: InversionAlgorithm, heidi: bool, reference: QsmReference| Case::new(|c| {
            inversion(a)(c);
            c.cfg.inversion.apply_heidi = heidi;
            c.cfg.reference = reference;
        });
        use InversionAlgorithm as I;
        for (id, a) in [("medi.reference-none", I::Medi), ("qsmart.reference-none", I::Qsmart)] {
            assert!(fires(with(a, false, QsmReference::Mean), id), "{id}");
            assert!(!fires(with(a, false, QsmReference::None), id), "{id}");
        }
        assert!(fires(with(I::Lsqr, true, QsmReference::Mean), "heidi.reference-none"));
        assert!(!fires(with(I::Lsqr, true, QsmReference::None), "heidi.reference-none"));
        assert!(!fires(with(I::Tkd, true, QsmReference::Mean), "heidi.reference-none"));
        assert!(!fires(with(I::Lsqr, false, QsmReference::Mean), "heidi.reference-none"));
        for id in ["medi.reference-none", "qsmart.reference-none", "heidi.reference-none"] {
            let r = RULES.iter().find(|r| r.id == id).unwrap();
            assert_eq!((r.kind(), r.default), (Kind::Reference, Choice("none")), "{id}");
        }
        let decompose = Case::new(|c| { separation(SeparationAlgorithm::Decompose)(c); c.cfg.reference = QsmReference::None });
        assert!(fires(decompose, "decompose.reference-mean"));
        // The χ-separation toolbox's iterative methods, with its iLSQR QSM only.
        let chisep = |s: SeparationAlgorithm, a: InversionAlgorithm| Case::new(move |c| {
            separation(s)(c);
            c.cfg.inversion.algorithm = a;
        });
        for s in [SeparationAlgorithm::ChiSepIlsqr, SeparationAlgorithm::ChiSepMedi] {
            assert!(fires(chisep(s, I::Ilsqr), "chi-sep.reference-none"), "{s:?}");
            assert!(!fires(chisep(s, I::Rts), "chi-sep.reference-none"), "{s:?}");
        }
        assert!(!fires(chisep(SeparationAlgorithm::ChiSepNet, I::Ilsqr), "chi-sep.reference-none"));
    }

    /// The reference rules that apply to `case` (their conditions hold and their setting is in
    /// play), whether or not it follows them.
    fn applying(case: &Case) -> Vec<&'static Rule> {
        RULES.iter().filter(|r| r.strength == Strength::Reference).filter(|r| {
            r.when.iter().all(|c| holds(c, &case.input(), &case.facts))
                && !current(&case.input(), &case.facts, r.setting).unwrap_or_default().is_empty()
        }).collect()
    }

    /// Pairs of reference rules that apply to `case` and want different values of one setting.
    fn conflicts(case: &Case) -> Vec<(&'static str, &'static str)> {
        let rules = applying(case);
        let d = default_of;
        let mut out = Vec::new();
        for (i, a) in rules.iter().enumerate() {
            for b in &rules[i + 1..] {
                if a.setting == b.setting && !(b.expect.passes(&d(a)) && a.expect.passes(&d(b))) {
                    out.push((a.id, b.id));
                }
            }
        }
        out
    }

    /// The χ-separation toolbox runs STI Suite's iLSQR but maps the field its own way, so under
    /// its methods STI Suite's field-mapping rules do not apply: no two reference rules disagree,
    /// and once the toolbox's field mapping is followed no STI Suite rule is departed from (a
    /// host's methods text would otherwise say ROMEO differs from iLSQR's reference). STI Suite's
    /// V-SHARP rules still apply: the toolbox calls STI Suite's V_SHARP.
    #[test]
    fn chi_sep_toolbox_methods_and_sti_suite_agree() {
        use crate::separation::ChiSepNetRoute;
        let toolbox = |a: SeparationAlgorithm, inv_a: InversionAlgorithm, followed: bool| Case::new(move |c| {
            separation(a)(c);
            c.sep.as_mut().unwrap().chi_sepnet.route = ChiSepNetRoute::Toolbox;
            inversion(inv_a)(c);
            if followed {
                c.cfg.field_mapping.unwrapping_algorithm = UnwrappingAlgorithm::Romeo;
                c.cfg.field_mapping.b0_estimation = B0EstimationMethod::WeightedAvg {
                    weighting: crate::utils::multi_echo::B0WeightType::assumed_decay_default(),
                };
                c.cfg.field_mapping.phase_offset_removal = true;
                c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Vsharp;
            }
        });
        for a in [SeparationAlgorithm::ChiSepIlsqr, SeparationAlgorithm::ChiSepMedi, SeparationAlgorithm::ChiSepNet] {
            for inv_a in [InversionAlgorithm::Ilsqr, InversionAlgorithm::Star] {
                for followed in [false, true] {
                    let case = toolbox(a, inv_a, followed);
                    assert!(conflicts(&case).is_empty(), "{a:?} {inv_a:?}: {:?}", conflicts(&case));
                    if followed {
                        let sti: Vec<_> = case.ids().into_iter().filter(|id| id.starts_with("sti.")).collect();
                        assert!(sti.is_empty(), "{a:?} {inv_a:?}: {sti:?}");
                    }
                }
            }
            let case = toolbox(a, InversionAlgorithm::Ilsqr, true);
            assert!(applying(&case).iter().any(|r| r.id == "sti.vsharp-radius"), "{a:?}");
            assert!(!applying(&case).iter().any(|r| r.id == "sti.echo-weights"), "{a:?}");
        }
        // Without χ-separation, and under DECOMPOSE (STAR-QSM with Laplacian, as STI Suite), they
        // apply; under DECOMPOSE its own rule sets the unwrapping in place of `sti.unwrap-laplacian`.
        assert!(Case::new(inversion(InversionAlgorithm::Ilsqr)).ids().contains(&"sti.unwrap-laplacian"));
        let decompose = Case::new(|c| { separation(SeparationAlgorithm::Decompose)(c); inversion(InversionAlgorithm::Star)(c) });
        assert!(applying(&decompose).iter().any(|r| r.id == "decompose.unwrap-laplacian"));
        assert!(!applying(&decompose).iter().any(|r| r.id == "sti.unwrap-laplacian"));
        assert!(conflicts(&decompose).is_empty(), "{:?}", conflicts(&decompose));
    }

    /// A rule's default as the value it sets.
    fn default_of(r: &Rule) -> Current {
        match r.default {
            Value::Bool(b) => Current::Bool(b),
            Value::Number(x) => Current::Number(x),
            Value::Choice(s) => Current::Choice(s),
            Value::Vector(v) => Current::Vector(v.to_vec()),
        }
    }

    /// What a rule chooses: (choice, whether a value passes, the value applying it sets).
    type Choosing = (&'static str, Box<dyn Fn(&Current) -> bool>, Current);

    /// The choices a rule makes: its setting, except that a mask section's generator and its
    /// threshold method are one choice, the generator, named `threshold:<method>` for a threshold
    /// (hosts offer each threshold method as a generator of its own: QSMxT's "Otsu threshold",
    /// "STI Suite threshold"). A rule asking only for `threshold` passes every method, and
    /// applying it gives Otsu's, QSM.rs's default threshold. BET's and HD-BET's parameters are in
    /// play only on their generator's section, so a rule on one also chooses that generator.
    fn choices(r: &'static Rule) -> Vec<Choosing> {
        let generator = |v: &Current| match v {
            Current::Choice(g) => Current::Choice(g.split_once(':').map_or(g, |(g, _)| g)),
            other => other.clone(),
        };
        let threshold = |m: &str| Current::Choice(Box::leak(format!("threshold:{m}").into_boxed_str()));
        match (r.setting, r.default) {
            ("masking.generator", Choice(g)) => vec![(
                "masking.generator",
                Box::new(move |v| r.expect.passes(&generator(v))),
                if g == "threshold" { threshold(MaskThresholdMethod::Otsu.id()) } else { Current::Choice(g) },
            )],
            ("masking.threshold_method", Choice(m)) => vec![(
                "masking.generator",
                Box::new(move |v| r.expect.passes(&match v {
                    Current::Choice(g) => Current::Choice(g.strip_prefix("threshold:").unwrap_or("none")),
                    other => other.clone(),
                })),
                threshold(m),
            )],
            (s, _) => {
                let mut out: Vec<Choosing> = vec![(s, Box::new(move |v| r.expect.passes(v)), default_of(r))];
                let step = if s.starts_with("masking.bet.") {
                    Some("bet")
                } else if s.starts_with("masking.hd_bet.") {
                    Some("hd-bet")
                } else {
                    None
                };
                if let Some(g) = step {
                    out.push(("masking.generator", Box::new(move |v| generator(v) == Current::Choice(g)), Current::Choice(g)));
                }
                out
            }
        }
    }

    /// Whether two rules' conditions can all hold at once: no setting or fact is required to be
    /// one of two disjoint sets of values, or both one of a set and not one of it (`Unless`).
    fn compatible(a: &Rule, b: &Rule) -> bool {
        let one_of = |t: &Test| match t { Test::OneOf { values } => Some(*values), _ => None };
        let disjoint = |x: &[Value], y: &[Value]| !x.iter().any(|v| y.contains(v));
        let within = |x: &[Value], y: &[Value]| x.iter().all(|v| y.contains(v));
        let clash = |c: &Condition, d: &Condition| match (c, d) {
            (C::Setting { setting: s, is }, C::Setting { setting: t, is: js }) if s == t => {
                matches!((one_of(is), one_of(js)), (Some(x), Some(y)) if disjoint(x, y))
            }
            (C::Setting { setting: s, is }, C::Unless { setting: t, is: js })
            | (C::Unless { setting: t, is: js }, C::Setting { setting: s, is }) if s == t => {
                matches!((one_of(is), one_of(js)), (Some(x), Some(y)) if within(x, y))
            }
            (C::Fact { fact: f, is }, C::Fact { fact: g, is: js }) if f == g => match (is, js) {
                (Test::OneOf { values: x }, Test::OneOf { values: y }) => disjoint(x, y),
                (Test::OneOf { values: x }, Test::NoneOf { values: y })
                | (Test::NoneOf { values: y }, Test::OneOf { values: x }) => within(x, y),
                (Test::Range { min: lo, max: hi }, Test::Range { min: lo2, max: hi2 }) => {
                    matches!((lo, hi2), (Some(l), Some(h)) if l > h) || matches!((lo2, hi), (Some(l), Some(h)) if l > h)
                }
                _ => false,
            },
            _ => false,
        };
        !a.when.iter().any(|c| b.when.iter().any(|d| clash(c, d)))
    }

    /// No two rules with the same trigger want different values for one choice (decision 112:
    /// `sti.mask-threshold` wanted a threshold mask, which a host shows as its own default
    /// threshold, while `sti.mask-threshold-gui` wanted QSM_GUI's level; the help showed both).
    ///
    /// "The same trigger" is a trigger on the same setting with a value in common, so iLSQR's
    /// rules and STI Suite's (iLSQR or STAR-QSM) are compared too. Pairs whose other conditions
    /// cannot hold together (the χ-separation toolbox's Tukey window on Philips and elsewhere)
    /// are not. "One choice" is a setting, except that a mask's generator and its threshold
    /// method are one ([`choices`]). Every strength is compared: two rules of
    /// one method that disagree are one rule too many, whatever their strengths. Rules with
    /// different triggers may still disagree (MEDI and STI Suite want different masks); a host
    /// shows both findings with their triggers (module docs, *Scoped to the triggering choice*).
    #[test]
    fn no_two_rules_on_one_choice_disagree() {
        let trigger_values = |r: &Rule| match r.trigger() {
            C::Setting { setting, is: Test::OneOf { values } } => Some((*setting, *values)),
            _ => None,
        };
        let mut out = Vec::new();
        for (i, a) in RULES.iter().enumerate() {
            for b in &RULES[i + 1..] {
                let (Some((sa, va)), Some((sb, vb))) = (trigger_values(a), trigger_values(b)) else { continue };
                if sa != sb || !va.iter().any(|v| vb.contains(v)) || !compatible(a, b) {
                    continue;
                }
                for (setting, ea, da) in choices(a) {
                    for (other, eb, db) in choices(b) {
                        if setting == other && !(eb(&da) && ea(&db)) {
                            out.push(format!("{} and {} on {setting}", a.id, b.id));
                        }
                    }
                }
            }
        }
        assert!(out.is_empty(), "{}", out.join("\n"));
    }

    /// STI Suite's mask is one rule: on a BET mask under iLSQR it fires with the threshold
    /// method `none`, and no rule asks for the generator on its own.
    #[test]
    fn sti_suite_thresholds_in_one_rule() {
        let bet = Case::new(|c| {
            inversion(InversionAlgorithm::Ilsqr)(c);
            c.cfg.masking.sections[0].generator = MaskOp::Bet(Default::default());
        });
        let findings = evaluate(&bet.input(), &bet.facts);
        let f = findings.iter().find(|f| f.rule.id == "sti.mask-threshold-gui").expect("fires on a BET mask");
        assert_eq!(f.current, [Current::Choice("none")]);
        assert!(!findings.iter().any(|f| f.rule.id.starts_with("sti.") && f.rule.setting == "masking.generator"),
            "{:?}", bet.ids());
        let gui = Case::new(|c| {
            inversion(InversionAlgorithm::Ilsqr)(c);
            c.cfg.masking.sections[0].generator = MaskOp::Threshold { method: MaskThresholdMethod::StiGui, value: None };
        });
        assert!(!gui.ids().contains(&"sti.mask-threshold-gui"), "{:?}", gui.ids());
    }

    /// `Unless` holds when the setting is not in play, and serialises with its tag.
    #[test]
    fn unless_holds_when_the_setting_is_not_in_play() {
        let cond = unless_sep(CHI_SEP_TOOLBOX);
        let plain = Case::new(|_| {});
        assert!(holds(&cond, &plain.input(), &plain.facts));
        let chisep = Case::new(separation(SeparationAlgorithm::ChiSepMedi));
        assert!(!holds(&cond, &chisep.input(), &chisep.facts));
        let decompose = Case::new(separation(SeparationAlgorithm::Decompose));
        assert!(holds(&cond, &decompose.input(), &decompose.facts));
        assert_eq!(serde_json::to_value(cond).unwrap()["on"], "unless");
    }

    /// The complex fit (MEDI's Fit_ppm_complex) suggests MEDI's region-growing unwrapper as the
    /// authors' setting: a reference rule, silent once followed or without the complex fit, and
    /// ROMEO stays the default unwrapper.
    /// Bipolar correction without offset removal is skipped, except with the complex fit, where
    /// it is MEDI's bipolar fit.
    #[test]
    fn bipolar_correction_needs_offset_removal_except_with_the_complex_fit() {
        let id = "field-mapping.bipolar-needs-offset-removal";
        let with = |b0: B0EstimationMethod| Case::new(move |c| {
            c.cfg.field_mapping.b0_estimation = b0.clone();
            c.cfg.field_mapping.bipolar_correction = true;
            c.cfg.field_mapping.phase_offset_removal = false;
        }).ids().contains(&id);
        assert!(with(B0EstimationMethod::default()));
        assert!(!with(B0EstimationMethod::ComplexFit(Default::default())));
    }

    #[test]
    fn complex_fit_suggests_medi_region_growing_as_the_authors_setting() {
        let id = "complex-fit.unwrap-region-growing";
        let r = RULES.iter().find(|r| r.id == id).unwrap();
        assert_eq!((r.kind(), r.basis, r.default), (Kind::Reference, Basis::ReferenceChoice, Choice("medi-region-growing")));
        let with = |b0: B0EstimationMethod, u: UnwrappingAlgorithm| Case::new(|c| {
            c.cfg.field_mapping.b0_estimation = b0;
            c.cfg.field_mapping.unwrapping_algorithm = u;
        }).ids().contains(&id);
        let fit = || B0EstimationMethod::ComplexFit(Default::default());
        assert!(with(fit(), UnwrappingAlgorithm::Romeo) && with(fit(), UnwrappingAlgorithm::Laplacian));
        assert!(!with(fit(), UnwrappingAlgorithm::MediRegionGrowing));
        assert!(!with(B0EstimationMethod::default(), UnwrappingAlgorithm::Romeo));
        assert_eq!(FieldMappingConfig::default().unwrapping_algorithm, UnwrappingAlgorithm::Romeo);
    }

    #[test]
    fn manufacturers_are_read_as_dcm2niix_writes_them() {
        use Manufacturer::*;
        for (name, m) in [
            ("Siemens", Siemens), ("SIEMENS", Siemens), ("Siemens Healthineers", Siemens),
            ("GE", Ge), ("GE MEDICAL SYSTEMS", Ge), ("General Electric", Ge), (" ge ", Ge),
            ("Philips", Philips), ("Philips Medical Systems", Philips), ("Philips Healthcare", Philips),
            ("Canon_MEC", Other), ("TOSHIBA", Other), ("UIH", Other), ("GEMINI", Other), ("", Other),
        ] {
            assert_eq!(Manufacturer::from_name(name), m, "{name:?}");
        }
    }

    /// The JSON form carries everything the evaluation uses.
    #[test]
    fn serialises_to_json() {
        let json = serde_json::to_value(RULES).unwrap();
        let star = json.as_array().unwrap().iter().find(|r| r["id"] == "star.padding").unwrap();
        assert_eq!(star["kind"], "reference");
        assert_eq!(star["strength"], "reference");
        assert_eq!(star["basis"], "reference_choice");
        assert_eq!(star["setting"], "inversion.star.pad");
        assert_eq!(star["unit"], "voxels");
        assert_eq!(star["when"][0]["on"], "setting");
        assert_eq!(star["when"][0]["is"]["test"], "one_of");
        assert_eq!(star["when"][0]["is"]["values"][0], "star");
        assert_eq!(star["expect"]["test"], "one_of");
        assert_eq!(star["default"], serde_json::json!([8.0, 8.0, 20.0]));
        let wasm = json.as_array().unwrap().iter().find(|r| r["id"] == "mindgrab.wasm-heap").unwrap();
        assert_eq!(wasm["when"][1]["on"], "fact");
        assert_eq!(wasm["when"][1]["fact"], "target");

        let c = Case::new(|c| {
            c.cfg.inversion.algorithm = InversionAlgorithm::Star;
            c.cfg.inversion.star.pad = [12; 3];
        });
        let j = serde_json::to_value(evaluate(&c.input(), &c.facts)).unwrap();
        let pad = j.as_array().unwrap().iter().find(|f| f["id"] == "star.padding").unwrap();
        assert_eq!(pad["current"], serde_json::json!([[12.0, 12.0, 12.0]]));
        assert_eq!(pad["default"], serde_json::json!([8.0, 8.0, 20.0]));
    }

    /// QSMART's group (decision 142): Laplacian unwrapping, the echo fit and no erosion are
    /// recommended (preselected) together when QSMART is chosen, for one reason (given in full on the
    /// mask rule); the rest of its
    /// pipeline stays the authors' settings.
    #[test]
    fn qsmart_recommends_its_edge_group() {
        let group = ["qsmart.unwrap-laplacian", "qsmart.field-echofit", "qsmart.mask-no-erosion"];
        let case = Case::new(inversion(InversionAlgorithm::Qsmart));
        let found = evaluate(&case.input(), &case.facts);
        for id in group {
            let f = found.iter().find(|f| f.rule.id == id).unwrap_or_else(|| panic!("{id} not offered"));
            assert_eq!(f.rule.strength, Strength::Recommended, "{id}");
            assert!(f.rule.strength.preselected(), "{id}");
            // One reason for the group, on the mask row; the other two say what they do for the edge.
            let want = match id {
                "qsmart.unwrap-laplacian" => QSMART_EDGE_UNWRAP_REASON,
                "qsmart.field-echofit" => QSMART_EDGE_FIT_REASON,
                _ => QSMART_EDGE_REASON,
            };
            assert_eq!(f.rule.reason, want, "{id}");
        }
        assert_eq!(RULES.iter().find(|r| r.id == "qsmart.mask-no-erosion").unwrap().basis, Basis::Stated);
        for id in ["qsmart.unwrap-laplacian", "qsmart.field-echofit"] {
            assert_eq!(RULES.iter().find(|r| r.id == id).unwrap().basis, Basis::Measured, "{id}");
        }
        // The relative Frangi c is suggested (decision 173); the rest are the authors' settings.
        for r in RULES.iter().filter(|r| r.id.starts_with("qsmart.") && !group.contains(&r.id) && r.id != "qsmart.frangi-c-relative") {
            assert_eq!(r.strength, Strength::Reference, "{}", r.id);
        }
    }

    /// The relative Frangi c (decision 173) is suggested whenever QSMART is chosen: offered with
    /// its reason, not preselected, and quiet once chosen.
    #[test]
    fn qsmart_suggests_a_relative_frangi_c() {
        let id = "qsmart.frangi-c-relative";
        let case = Case::new(inversion(InversionAlgorithm::Qsmart));
        let f = evaluate(&case.input(), &case.facts).into_iter().find(|f| f.rule.id == id).expect("offered");
        assert_eq!((f.rule.strength, f.rule.basis), (Strength::Suggested, Basis::Measured));
        assert!(!f.rule.strength.preselected());
        let chosen = Case::new(|c| {
            inversion(InversionAlgorithm::Qsmart)(c);
            c.cfg.inversion.qsmart.frangi_c = crate::utils::FrangiC::relative();
        });
        assert!(!evaluate(&chosen.input(), &chosen.facts).iter().any(|f| f.rule.id == id));
        let other = Case::new(inversion(InversionAlgorithm::Rts));
        assert!(!evaluate(&other.input(), &other.facts).iter().any(|f| f.rule.id == id));
    }

    /// QSMART's magnitude threshold of 100 (decision 142) applies only to the N4-corrected
    /// magnitude: never with makehomogeneous, no correction or the phase-quality input, where it
    /// would empty the mask.
    #[test]
    fn qsmart_threshold_only_with_n4_and_a_magnitude() {
        use super::super::config::InhomogeneityCorrection as H;
        let id = "qsmart.mask-threshold";
        let with = |h: H, input: MaskingInput| Case::new(move |c| {
            inversion(InversionAlgorithm::Qsmart)(c);
            c.cfg.masking.inhomogeneity_correction = h;
            c.cfg.masking.sections[0].input = input;
        }).ids().contains(&id);
        for input in [MaskingInput::MagnitudeFirst, MaskingInput::Magnitude, MaskingInput::MagnitudeLast] {
            assert!(with(H::N4, input), "{input:?}");
            assert!(!with(H::Makehomogeneous, input), "{input:?}");
            assert!(!with(H::None, input), "{input:?}");
        }
        for h in [H::N4, H::Makehomogeneous, H::None] {
            assert!(!with(h, MaskingInput::PhaseQuality), "{h:?}");
        }
    }

    /// DECOMPOSE's per-echo QSM: recommended with DECOMPOSE (stated by its authors), satisfied
    /// by a per-echo reconstruction, and silent without DECOMPOSE.
    #[test]
    fn decompose_wants_a_qsm_per_echo() {
        let id = "decompose.qsm-per-echo";
        let r = RULES.iter().find(|r| r.id == id).unwrap();
        assert_eq!((r.strength, r.basis, r.default), (Strength::Recommended, Basis::Stated, Bool(true)));
        assert!(Case::new(separation(SeparationAlgorithm::Decompose)).ids().contains(&id));
        let on = Case::new(|c| { separation(SeparationAlgorithm::Decompose)(c); c.cfg.qsm_per_echo = true });
        assert!(!on.ids().contains(&id), "{:?}", on.ids());
        assert!(!Case::new(separation(SeparationAlgorithm::ChiSepIlsqr)).ids().contains(&id));
    }

    /// DECOMPOSE's unwrapping is suggested at 7 T (a Siemens 7 T reports 6.98 T) and not at 3 T,
    /// nor when it is already on, nor before the field strength is known.
    #[test]
    fn decompose_unwrapping_at_7t_only() {
        let id = "decompose.unwrap-7t";
        let at = |b0: Option<f64>, unwrap: bool| Case::new(|c| {
            separation(SeparationAlgorithm::Decompose)(c);
            c.sep.as_mut().unwrap().decompose.unwrap_phase = unwrap;
            c.facts.field_strength = b0;
        }).ids().contains(&id);
        assert!(at(Some(7.0), false) && at(Some(6.98), false) && at(Some(9.4), false));
        assert!(!at(Some(3.0), false) && !at(Some(2.89), false) && !at(Some(1.5), false));
        assert!(!at(Some(7.0), true));
        assert!(!at(None, false));
        let r = RULES.iter().find(|r| r.id == id).unwrap();
        assert_eq!((r.strength, r.basis), (Strength::Recommended, Basis::Measured));
        assert!(r.needs_scan());
        // The authors' default stays: DecomposeParams leaves unwrapping off.
        assert!(!crate::separation::DecomposeParams::default().unwrap_phase);
    }

    /// DECOMPOSE's echo-spacing χ bound is suggested at 7 T and not at 3 T, nor when it is already
    /// chosen, nor before the field strength is known; a fixed bound of any value reads as "ppm".
    #[test]
    fn decompose_chi_bound_at_7t_only() {
        use crate::separation::DecomposeChiBound as B;
        let id = "decompose.chi-bound-7t";
        let at = |b0: Option<f64>, bound: B| Case::new(|c| {
            separation(SeparationAlgorithm::Decompose)(c);
            c.sep.as_mut().unwrap().decompose.chi_bound = bound;
            c.facts.field_strength = b0;
        }).ids().contains(&id);
        assert!(at(Some(7.0), B::Ppm(0.5)) && at(Some(6.98), B::Ppm(0.3)) && at(Some(9.4), B::Ppm(0.5)));
        assert!(!at(Some(3.0), B::Ppm(0.5)) && !at(Some(1.5), B::Ppm(0.5)));
        assert!(!at(Some(7.0), B::EchoSpacing));
        assert!(!at(None, B::Ppm(0.5)));
        let r = RULES.iter().find(|r| r.id == id).unwrap();
        assert_eq!((r.strength, r.basis), (Strength::Recommended, Basis::Measured));
        assert_eq!(r.default, Value::Choice("echo-spacing"));
        assert!(r.needs_scan());
        // The authors' default stays: 0.5 ppm.
        assert_eq!(crate::separation::DecomposeParams::default().chi_bound, B::Ppm(0.5));
    }

    /// QSM.jl's iSMV variant suggests QSM.jl's tolerance and cap; its own params pass, the
    /// default variant raises nothing, and "no cap" reads as +∞ (null in JSON).
    #[test]
    fn ismv_qsmjl_suggests_qsmjl_values() {
        use crate::bgremove::{IsmvParams, IsmvVariant};
        let ids = ["ismv-qsmjl.tolerance", "ismv-qsmjl.max-iterations"];
        let with = |p: IsmvParams| Case::new(|c| {
            c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Ismv;
            c.cfg.bg_removal.ismv = p;
        });
        let ismv_ids = |c: &Case| -> Vec<&'static str> { c.ids().into_iter().filter(|id| id.starts_with("ismv")).collect() };
        let variant_only = with(IsmvParams { variant: IsmvVariant::QsmJl, ..Default::default() });
        assert!(ids.iter().all(|id| variant_only.ids().contains(id)), "{:?}", variant_only.ids());
        let f = evaluate(&variant_only.input(), &variant_only.facts);
        let cap = f.iter().find(|f| f.rule.id == ids[1]).unwrap();
        assert_eq!(cap.current, vec![Current::Number(f64::INFINITY)]);
        assert!(serde_json::to_value(cap).unwrap()["current"][0].is_null());
        assert!(ismv_ids(&with(IsmvParams::qsmjl())).is_empty());
        assert!(ismv_ids(&with(IsmvParams::default())).is_empty());
        let p = IsmvParams::qsmjl();
        for r in RULES.iter().filter(|r| ids.contains(&r.id)) {
            assert_eq!(r.strength, Strength::Reference, "{}", r.id);
            let v = if r.setting == "bg_removal.ismv.tol" { p.tol } else { p.max_iter.unwrap() as f64 };
            assert_eq!(r.default, Number(v), "{}", r.id);
        }
        // Not in play without iSMV.
        let off = Case::new(|c| c.cfg.bg_removal.ismv.variant = IsmvVariant::QsmJl);
        assert!(off.ids().is_empty(), "{:?}", off.ids());
    }

    /// LBV's tolerance is kept as given: at LBV.m's 0.01 nothing is said; another (the SOR
    /// solver's old 1e-6) gets LBV.m's value suggested; without LBV it is not in play.
    #[test]
    fn lbv_tolerance_is_suggested_not_rewritten() {
        let with = |tol: f64| Case::new(move |c| {
            c.cfg.bg_removal.algorithm = BgRemovalAlgorithm::Lbv;
            c.cfg.bg_removal.lbv.tol = tol;
        });
        assert!(!with(0.01).ids().contains(&"lbv.tolerance"));
        let old = with(1e-6);
        assert!(old.ids().contains(&"lbv.tolerance"), "{:?}", old.ids());
        let f = evaluate(&old.input(), &old.facts);
        let r = f.iter().find(|f| f.rule.id == "lbv.tolerance").unwrap();
        assert_eq!(r.current, vec![Current::Number(1e-6)]);
        assert_eq!(r.rule.strength, Strength::Reference);
        let off = Case::new(|c| c.cfg.bg_removal.lbv.tol = 1e-6);
        assert!(!off.ids().contains(&"lbv.tolerance"));
    }

    /// On a per-echo reconstruction the settings that combine or compare echoes are not in play.
    #[test]
    fn per_echo_takes_echo_combination_out_of_play() {
        let combining = ["field_mapping.b0_estimation", "field_mapping.phase_offset_removal",
            "field_mapping.phase_offset_sigma_mm", "field_mapping.bipolar_correction",
            "field_mapping.b0_estimation.weighting"];
        let mut c = Case::new(|c| c.cfg.field_mapping.phase_offset_removal = true);
        for p in combining {
            assert!(!current(&c.input(), &c.facts, p).unwrap().is_empty(), "{p}");
        }
        c.cfg.qsm_per_echo = true;
        for p in combining {
            assert!(current(&c.input(), &c.facts, p).unwrap().is_empty(), "{p}");
        }
        assert!(!current(&c.input(), &c.facts, "field_mapping.unwrapping_algorithm").unwrap().is_empty());
        assert_eq!(current(&c.input(), &c.facts, "qsm_per_echo").unwrap(), vec![Current::Bool(true)]);
        // STI Suite's echo weighting is about how echoes are combined: silent per echo.
        let combined = Case::new(inversion(InversionAlgorithm::Star));
        assert!(combined.ids().contains(&"sti.echo-weights"), "{:?}", combined.ids());
        let per_echo = Case { cfg: QsmPipelineConfig { qsm_per_echo: true, ..combined.cfg.clone() }, ..combined.clone() };
        assert!(!per_echo.ids().contains(&"sti.echo-weights"), "{:?}", per_echo.ids());
    }
}

/// Why `reason` is not plain user text, or `None`: a host shows a rule's reason (and a pipeline's
/// choice reasons) to users on pipeline pages, in pop-ups and in run logs, so it names steps in
/// words and leaves code to `source`. At most two sentences, no file names, no backticks, no
/// snake_case or `::` identifiers, no parenthesised code, no closing full stop.
#[cfg(test)]
pub(crate) fn reason_problem(reason: &str) -> Option<String> {
    let words = || reason.split(|c: char| c.is_whitespace() || ",;:()".contains(c)).filter(|w| !w.is_empty());
    if reason.trim().is_empty() || reason.trim() != reason { return Some("empty or untrimmed".into()); }
    if reason.ends_with('.') { return Some("ends in a full stop".into()); }
    if reason.contains('`') || reason.contains("::") { return Some("code identifier".into()); }
    if let Some(w) = words().find(|w| {
        let w = w.trim_end_matches(['.', '\'', '"']);
        [".m", ".p", ".c", ".py", ".sh", ".txt"].iter().any(|e| w.len() > e.len() && w.ends_with(e))
    }) { return Some(format!("file name {w:?}")); }
    if let Some(w) = words().find(|w| w.contains('_')) { return Some(format!("identifier {w:?}")); }
    let mut depth = 0;
    for (i, c) in reason.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            '=' | '[' | ']' | ':' | '\'' if depth > 0 && !(c == '\'' && reason[..i].ends_with(char::is_alphabetic)) => {
                return Some("code in parentheses".into());
            }
            _ => {}
        }
    }
    let sentences = 1 + reason.match_indices(". ").filter(|(i, _)| {
        reason[i + 2..].starts_with(|c: char| c.is_uppercase())
    }).count();
    if sentences > 2 { return Some(format!("{sentences} sentences")); }
    None
}

#[cfg(test)]
mod reason_text_tests {
    use super::{reason_problem, RULES};

    /// Every rule's reason is plain user text (see [`reason_problem`]).
    #[test]
    fn rule_reasons_are_plain_text_of_at_most_two_sentences() {
        let bad: Vec<String> = RULES.iter()
            .filter_map(|r| reason_problem(r.reason).map(|p| format!("{}: {p}: {:?}", r.id, r.reason)))
            .collect();
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    #[test]
    fn the_plain_text_check_catches_code() {
        for code in ["MEDI's BET.m runs bet2", "calls QSM_iLSQR", "the kernel (-N/2:N/2-1)", "with `niter`",
                     "One. Two. Three", "ends."] {
            assert!(reason_problem(code).is_some(), "{code:?}");
        }
        assert_eq!(reason_problem("STI Suite's V-SHARP steps its kernel radius by 1 mm (also its default)"), None);
    }
}
