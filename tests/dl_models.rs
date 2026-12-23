//! Integration tests for the deep-learning QSM models (`onnx` feature).
//!
//! Each runs a hosted model on the synthetic phantom and reports the same
//! `RESULT:` metrics + centre slices as the classical algorithms, so they flow
//! into the PR summary comment. Weights are fetched from the model registry at
//! run time (needs the `download` feature, or `$QSM_MODEL_DIR`). Ignored by
//! default (network + weights). Metrics are informational — DL models are run on
//! an out-of-distribution synthetic phantom — so tests assert only finiteness and
//! that each output correlates positively with its ground truth above
//! [`MIN_CORR`]: a sign or units convention mix-up shows up as a negative or
//! near-zero correlation, not as a merely poor one.
#![cfg(feature = "onnx")]

mod common;

use std::time::Instant;

use common::{ChallengeMetrics, TestData, TestResult};

/// Correlation floor for every network's output against the phantom's ground truth.
///
/// Out of distribution as the phantom is, the lowest a correctly wired network has scored is
/// ~0.5 (iQFM 0.53, AutoQSM 0.52, the rest 0.6-0.93). A sign convention mix-up scores below
/// zero instead: AutoQSM, fed this crate's field without the negation its training convention
/// needs, scored -0.50 with deep grey matter dark.
const MIN_CORR: f64 = 0.3;

/// Assert the sign/units floor (see [`MIN_CORR`]).
fn assert_corr(name: &str, recon: &[f64], truth: &[f64], mask: &[u8]) {
    let corr = common::correlation(recon, truth, mask);
    assert!(
        corr > MIN_CORR,
        "{name} correlates at {corr:.3} with ground truth (floor {MIN_CORR}): sign or units convention?"
    );
}
use qsm_core::inversion;
use qsm_core::Grid;

fn grid_of(data: &TestData) -> Grid {
    let (nx, ny, nz) = data.dims;
    let (vx, vy, vz) = data.voxel_size;
    Grid::new(nx, ny, nz, vx, vy, vz)
}

/// First weight file of a registry model (downloads + caches with `download`).
fn weights(id: &str) -> qsm_core::models::WeightBytes {
    let spec = qsm_core::models::find_model(id).unwrap_or_else(|| panic!("no registry model '{id}'"));
    qsm_core::models::primary_weight_bytes(spec)
        .expect("weights not found (set $QSM_MODEL_DIR or build with the 'download' feature)")
}

/// Report a χ map against the ground-truth susceptibility (Dipole-Inversion table).
fn report_chi(name: &str, slug: &str, chi: &[f64], data: &TestData, elapsed: std::time::Duration) {
    let challenge =
        ChallengeMetrics::compute(name, chi, &data.chi, &data.mask, &data.segmentation, data.dims);
    challenge.print();
    challenge.print_ci_metrics(elapsed);
    common::save_center_slices(chi, &data.mask, data.dims, slug);
    assert!(chi.iter().all(|v| v.is_finite()), "{name} produced non-finite values");
    assert_corr(name, chi, &data.chi, &data.mask);
}

#[test]
#[ignore]
fn test_dl_qsmgan() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("qsmgan");
    let t = Instant::now();
    let chi = inversion::qsmgan(&data.fieldmap_local, &data.mask, &grid, &w).expect("qsmgan");
    report_chi("QSMGAN", "dl_qsmgan", &chi, &data, t.elapsed());
}

#[test]
#[ignore]
fn test_dl_lpcnn() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("lpcnn");
    let t = Instant::now();
    let chi = inversion::lpcnn(&data.fieldmap_local, &data.mask, &grid, data.b0_dir, &w).expect("lpcnn");
    report_chi("LPCNN", "dl_lpcnn", &chi, &data, t.elapsed());
}

#[test]
#[ignore]
fn test_dl_ir2qsm() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("ir2qsm");
    let t = Instant::now();
    let chi = inversion::ir2qsm(&data.fieldmap_local, &data.mask, &grid, &w).expect("ir2qsm");
    report_chi("IR2QSM", "dl_ir2qsm", &chi, &data, t.elapsed());
}

#[test]
#[ignore]
fn test_dl_modl_qsm() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("modl-qsm");
    let t = Instant::now();
    let chi = inversion::modl_qsm(&data.fieldmap_local, &data.mask, &grid, data.b0_dir, &w).expect("modl_qsm");
    report_chi("MoDL-QSM", "dl_modl_qsm", &chi, &data, t.elapsed());
}

#[test]
#[ignore]
fn test_dl_nextqsm() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let spec = qsm_core::models::find_model("nextqsm").expect("nextqsm in registry");
    let files = qsm_core::models::all_weight_bytes(spec).expect("nextqsm weights");
    // NeXtQSM consumes the TOTAL field (it does its own background removal).
    let t = Instant::now();
    let chi = inversion::nextqsm(&data.fieldmap, &data.mask, &grid, data.b0_dir, &files[0], &files[1])
        .expect("nextqsm");
    report_chi("NeXtQSM", "dl_nextqsm", &chi, &data, t.elapsed());
}

#[test]
#[ignore]
fn test_dl_iqfm() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("iqfm");
    // iQFM maps wrapped phase → local field (ppm); compare to the ground-truth local field.
    let phase = &data.phase_echoes[0];
    let te = data.echo_times.first().copied().unwrap_or(0.004);
    let t = Instant::now();
    let lfs = inversion::iqfm(phase, &data.mask, &grid, te, data.field_strength, -1.0, 3, &w).expect("iqfm");
    let res = TestResult::new("iQFM", &lfs, &data.fieldmap_local, &data.mask, data.dims);
    res.print_with_time(t.elapsed());
    res.print_ci_metrics(t.elapsed());
    common::save_center_slices(&lfs, &common::valid_support(&lfs, &data.mask), data.dims, "dl_iqfm");
    assert!(lfs.iter().all(|v| v.is_finite()), "iQFM produced non-finite values");
    assert_corr("iQFM", &lfs, &data.fieldmap_local, &data.mask);
}

/// R2PRIMEnet on the phantom's multi-echo magnitude: fit R2* with ARLO — the route a GRE-only
/// dataset actually takes — then predict R2′ from it.
///
/// This phantom has no R2′ ground truth, so the check is that the network runs and returns a
/// physically admissible map. `chisep_r2primenet` scores it against a reference R2′.
#[test]
#[ignore]
fn test_dl_r2primenet() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("r2primenet");

    let n = data.mag_echoes[0].len();
    let r2star: Vec<f64> = qsm_core::r2star::arlo(&data.mag_echoes.concat(), &data.echo_times, n)
        .unwrap()
        .iter()
        .zip(&data.mask)
        .map(|(&r, &m)| if m != 0 { r } else { 0.0 })
        .collect();

    let t = Instant::now();
    // This phantom is 7 T and R2PRIMEnet's weights are 3 T, so the guard would refuse it. What
    // is under test here is the inference path — that the network runs and returns a physically
    // admissible map — not whether the prediction is calibrated for this subject, which at 7 T it
    // is not (see QSM.rs#129). Overridden deliberately, and the numbers printed below should be
    // read as uncalibrated.
    let r2prime = qsm_core::relaxometry::r2primenet(
        &r2star, &data.mask, &grid, data.field_strength, &w,
        &qsm_core::relaxometry::R2PrimeNetNorm::default(),
        &qsm_core::relaxometry::R2PrimeNetParams {
            ignore_field_mismatch: true,
            ..Default::default()
        },
        |_, _| {},
    )
    .expect("r2primenet");
    let elapsed = t.elapsed();

    let in_mask = |v: &[f64]| -> (f64, f64) {
        let vals: Vec<f64> = v.iter().zip(&data.mask).filter(|(_, &m)| m > 0).map(|(&x, _)| x).collect();
        let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
        (mean, vals.iter().cloned().fold(f64::MIN, f64::max))
    };
    let (r2s_mean, r2s_max) = in_mask(&r2star);
    let (r2p_mean, r2p_max) = in_mask(&r2prime);
    println!("[INFO] R2* mean {r2s_mean:.2} Hz (max {r2s_max:.2}) → R2′ mean {r2p_mean:.2} Hz (max {r2p_max:.2})");
    println!("R2PRIMEnet     {:>10.2?}", elapsed);
    println!("RESULT:R2PRIMEnet,-,-,-,-,{:.2}", elapsed.as_secs_f64());
    common::save_center_slices(&r2prime, &data.mask, data.dims, "dl_r2primenet");

    assert_eq!(r2prime.len(), n, "R2′ should be one value per voxel");
    assert!(r2prime.iter().all(|v| v.is_finite()), "R2PRIMEnet produced non-finite values");
    // R2′ is a reversible relaxation rate, and it is a *component* of R2*: negative is not
    // physical, and exceeding R2* would mean the irreversible part were negative.
    for (i, (&p, &m)) in r2prime.iter().zip(&data.mask).enumerate() {
        if m > 0 {
            assert!(p >= -1e-6, "negative R2′ {p} at voxel {i}");
        }
    }
    assert!(r2p_mean > 0.0, "R2′ is uniformly zero — the network did not predict anything");
}

/// HD-BET brain extraction on the phantom's root-sum-of-squares magnitude, scored like BET
/// (Dice vs the ground-truth mask) so it lands in the Brain Extraction table next to it.
#[test]
#[ignore]
fn test_dl_hdbet() {
    use qsm_core::bet::{hd_bet, HdBetParams};

    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("hd-bet");
    let rss: Vec<f64> = (0..data.mask.len())
        .map(|i| data.mag_echoes.iter().map(|e| e[i] * e[i]).sum::<f64>().sqrt())
        .collect();
    let t = Instant::now();
    let mask = hd_bet(&rss, &grid, &w, &HdBetParams::default(), |_, _| {}).expect("hd_bet");
    let elapsed = t.elapsed();

    let dice = common::dice_coefficient(&mask, &data.mask);
    println!("HD-BET          Dice={:.4}      {:>10.2?}", dice, elapsed);
    println!("RESULT:HD-BET,{:.6},-,-,{:.2}", dice, elapsed.as_secs_f64());

    // Same layout as test_bet: result = predicted mask, mask overlay = ground truth, plus the
    // magnitude HD-BET segmented, so the figure can draw both boundaries on it.
    let predicted: Vec<f64> = mask.iter().map(|&v| v as f64).collect();
    common::save_center_slices(&predicted, &data.mask, data.dims, "dl_hdbet");
    common::save_center_slices(&rss, &data.mask, data.dims, "dl_hdbet_magnitude");

    assert!(dice > 0.9, "HD-BET Dice coefficient too low: {dice}");
}

// ---------------------------------------------------------------------------------------------
// The rest of the registry. Every model QSM.rs hosts gets a run here, on the same phantom and
// through the same public function the pipeline dispatches to, so a regression in its pre- or
// post-processing shows up in the PR comment rather than only in the reference-parity tests
// (`tests/models_onnx.rs`), which need locally exported Python references and do not run in CI.
// ---------------------------------------------------------------------------------------------

/// iQSM / iQSM+ / iQFM phase-sign and mask-erosion settings, as `pipeline::inversion` uses them.
const IQSM_PHASE_SIGN: f64 = -1.0;
const IQSM_ERODED_RAD: i32 = 3;

/// The phantom's NIfTI affine (row-major 4x4), which MindGrab and SynthSeg orient by.
fn affine_of() -> [f64; 16] {
    common::load_nifti_file("bids/sub-1/anat/sub-1_echo-1_part-mag_MEGRE.nii")
        .expect("phantom magnitude")
        .affine
}

/// Root-sum-of-squares magnitude over echoes: the image the brain-extraction tests segment.
fn rss_magnitude(data: &TestData) -> Vec<f64> {
    (0..data.mask.len())
        .map(|i| data.mag_echoes.iter().map(|e| e[i] * e[i]).sum::<f64>().sqrt())
        .collect()
}

/// Report a local field against the ground-truth local field (Background Field Removal table).
fn report_local_field(name: &str, slug: &str, lfs: &[f64], data: &TestData, elapsed: std::time::Duration) {
    let res = TestResult::new(name, lfs, &data.fieldmap_local, &data.mask, data.dims);
    res.print_with_time(elapsed);
    res.print_ci_metrics(elapsed);
    common::save_center_slices(lfs, &common::valid_support(lfs, &data.mask), data.dims, slug);
    assert!(lfs.iter().all(|v| v.is_finite()), "{name} produced non-finite values");
    assert_corr(name, lfs, &data.fieldmap_local, &data.mask);
}

/// Report a brain mask against the ground-truth mask (Brain Extraction table), in the
/// `RESULT:name,dice,-,-,time` layout `test_bet` and `test_dl_hdbet` use.
fn report_mask(name: &str, slug: &str, mask: &[u8], data: &TestData, elapsed: std::time::Duration) -> f64 {
    assert_eq!(mask.len(), data.mask.len(), "{name}: one mask value per voxel");
    let dice = common::dice_coefficient(mask, &data.mask);
    println!("{name:<15} Dice={dice:.4}      {elapsed:>10.2?}");
    println!("RESULT:{name},{dice:.6},-,-,{:.2}", elapsed.as_secs_f64());
    let predicted: Vec<f64> = mask.iter().map(|&v| v as f64).collect();
    common::save_center_slices(&predicted, &data.mask, data.dims, slug);
    dice
}

#[test]
#[ignore]
fn test_dl_xqsm() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("xqsm");
    let t = Instant::now();
    let chi = inversion::xqsm(&data.fieldmap_local, &data.mask, &grid, &w).expect("xqsm");
    report_chi("xQSM", "dl_xqsm", &chi, &data, t.elapsed());
}

#[test]
#[ignore]
fn test_dl_qsmnet() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("qsmnet");
    let t = Instant::now();
    let chi = inversion::qsmnet(&data.fieldmap_local, &data.mask, &grid, &w, &inversion::QsmnetNorm::qsmnet())
        .expect("qsmnet");
    report_chi("QSMnet", "dl_qsmnet", &chi, &data, t.elapsed());
}

#[test]
#[ignore]
fn test_dl_qsmnet_plus() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("qsmnet-plus");
    let t = Instant::now();
    let chi = inversion::qsmnet(&data.fieldmap_local, &data.mask, &grid, &w, &inversion::QsmnetNorm::qsmnet_plus())
        .expect("qsmnet+");
    report_chi("QSMnet+", "dl_qsmnet_plus", &chi, &data, t.elapsed());
}

/// QSMnetME by the χ-separation toolbox's route, as `InversionAlgorithm::Qsmnetme` runs it (the
/// field resampled into its 1 mm, B0-along-z training frame and the map resampled back).
#[test]
#[ignore]
fn test_dl_qsmnetme() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("qsmnetme");
    let t = Instant::now();
    let chi = inversion::qsmnetme(
        &data.fieldmap_local, &data.mask, &grid, data.b0_dir, &w,
        &inversion::QsmnetmeNorm::default(), &inversion::QsmnetmeParams::default(),
    )
    .expect("qsmnetme");
    report_chi("QSMnetME", "dl_qsmnetme", &chi, &data, t.elapsed());
}

/// AutoQSM takes the TOTAL field: it does its own background removal.
#[test]
#[ignore]
fn test_dl_autoqsm() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("autoqsm");
    let t = Instant::now();
    let chi = inversion::autoqsm(&data.fieldmap, &data.mask, &grid, &w).expect("autoqsm");
    report_chi("AutoQSM", "dl_autoqsm", &chi, &data, t.elapsed());
}

/// iQSM takes wrapped phase: unwrapping, background removal and inversion in one network.
#[test]
#[ignore]
fn test_dl_iqsm() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("iqsm");
    let phases: Vec<&[f64]> = data.phase_echoes.iter().map(|p| p.as_slice()).collect();
    let mags: Vec<&[f64]> = data.mag_echoes.iter().map(|m| m.as_slice()).collect();
    let t = Instant::now();
    let chi = inversion::iqsm_multi_echo(
        &phases, &mags, &data.mask, &grid, &data.echo_times, data.field_strength,
        IQSM_PHASE_SIGN, IQSM_ERODED_RAD, &w, None, Default::default(),
    )
    .expect("iqsm");
    report_chi("iQSM", "dl_iqsm", &chi, &data, t.elapsed());
}

/// iQSM+ is iQSM with the B0 direction as a network input.
#[test]
#[ignore]
fn test_dl_iqsm_plus() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("iqsm-plus");
    let phases: Vec<&[f64]> = data.phase_echoes.iter().map(|p| p.as_slice()).collect();
    let mags: Vec<&[f64]> = data.mag_echoes.iter().map(|m| m.as_slice()).collect();
    let t = Instant::now();
    let chi = inversion::iqsm_plus_multi_echo(
        &phases, &mags, &data.mask, &grid, &data.echo_times, data.field_strength, data.b0_dir,
        IQSM_PHASE_SIGN, IQSM_ERODED_RAD, &w, None,
    )
    .expect("iqsm+");
    report_chi("iQSM+", "dl_iqsm_plus", &chi, &data, t.elapsed());
}

/// BFRnet: total field → local field, scored like the classical background-removal methods.
#[test]
#[ignore]
fn test_dl_bfrnet() {
    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("bfrnet");
    let t = Instant::now();
    let lfs = qsm_core::bgremove::bfrnet(&data.fieldmap, &data.mask, &grid, &w).expect("bfrnet");
    report_local_field("BFRnet", "dl_bfrnet", &lfs, &data, t.elapsed());
}

/// MindGrab brain extraction on the RSS magnitude, oriented by the phantom's affine.
#[test]
#[ignore]
fn test_dl_mindgrab() {
    use qsm_core::bet::{mindgrab, MindGrabParams};

    let data = TestData::load().expect("test data");
    let grid = grid_of(&data);
    let w = weights("mindgrab");
    let rss = rss_magnitude(&data);
    let affine = affine_of();
    let t = Instant::now();
    let mask = mindgrab(&rss, &grid, &affine, &w, &MindGrabParams::default(), |_, _| {}).expect("mindgrab");
    let dice = report_mask("MindGrab", "dl_mindgrab", &mask, &data, t.elapsed());
    assert!(dice > 0.85, "MindGrab Dice coefficient too low: {dice}");
}

/// RS2-Net is a rodent model and this phantom is a human head, so the phantom is handed to it at
/// a tenth of its voxel size: a 16 x 20 x 20 mm head, the scale of a rat brain, which is what the
/// network's resampling to 0.25 x 0.2 x 0.16 mm expects. The anatomy is still human, so the Dice
/// is informational. What is checked is that preprocessing, tiled inference and the resample back
/// run end to end and return a mask on the input grid that is neither empty nor the whole volume.
#[test]
#[ignore]
fn test_dl_rs2net() {
    use qsm_core::bet::{rs2_net, Rs2NetParams};

    let data = TestData::load().expect("test data");
    let (nx, ny, nz) = data.dims;
    let (vx, vy, vz) = data.voxel_size;
    let rodent_grid = Grid::new(nx, ny, nz, vx * 0.1, vy * 0.1, vz * 0.1);
    let w = weights("rs2-net");
    let t = Instant::now();
    let mask = rs2_net(&data.mag_echoes[0], &rodent_grid, &w, &Rs2NetParams::default(), |_, _| {})
        .expect("rs2_net");
    report_mask("RS2-Net (rodent model; scaled phantom)", "dl_rs2net", &mask, &data, t.elapsed());
    let inside = mask.iter().filter(|&&m| m > 0).count();
    assert!(inside > 0, "RS2-Net returned an empty mask");
    assert!(inside < mask.len(), "RS2-Net masked the whole volume");
}

/// SynthSeg on the RSS magnitude. Scored as the brain mask the labels imply (every non-background
/// label) against the ground-truth mask, plus how many of the version's structures it found;
/// the phantom's own `dseg` uses a different label set, so a per-structure score is not possible.
fn run_synthseg(
    data: &TestData,
    params: &qsm_core::segment::SynthSegParams,
    model: &str,
) -> (qsm_core::segment::SynthSegResult, std::time::Duration) {
    let grid = grid_of(data);
    let w = weights(model);
    let rss = rss_magnitude(data);
    let affine = affine_of();
    let t = Instant::now();
    let seg = qsm_core::segment::synthseg(&rss, &grid, &affine, &w, params, |_, _| {}).expect("synthseg");
    (seg, t.elapsed())
}

fn report_synthseg(
    name: &str,
    slug: &str,
    seg: &qsm_core::segment::SynthSegResult,
    params: &qsm_core::segment::SynthSegParams,
    data: &TestData,
    elapsed: std::time::Duration,
) -> f64 {
    assert_eq!(seg.labels.len(), data.mask.len(), "{name}: one label per voxel");
    let ids = params.version.labels().ids;
    assert!(seg.labels.iter().all(|l| ids.contains(l)), "{name}: label outside the version's table");
    let brain: Vec<u8> = seg.labels.iter().map(|&l| (l != 0) as u8).collect();
    let dice = common::dice_coefficient(&brain, &data.mask);
    let found = ids.iter().filter(|&&id| id != 0 && seg.labels.contains(&id)).count();
    println!("{name:<15} brain Dice={dice:.4}  structures {found}/{}  {elapsed:>10.2?}", ids.len() - 1);
    println!("RESULT:{name},{dice:.6},{found},{},{:.2}", ids.len() - 1, elapsed.as_secs_f64());
    let labels: Vec<f64> = seg.labels.iter().map(|&l| l as f64).collect();
    common::save_center_slices(&labels, &data.mask, data.dims, slug);
    dice
}

/// Mean Dice over the structures either segmentation contains (background excluded).
fn mean_label_dice(a: &[i32], b: &[i32], ids: &[i32]) -> (f64, f64) {
    let mut dices = Vec::new();
    for &id in ids.iter().filter(|&&id| id != 0) {
        let (mut both, mut na, mut nb) = (0usize, 0usize, 0usize);
        for (&x, &y) in a.iter().zip(b) {
            let (ia, ib) = (x == id, y == id);
            both += (ia && ib) as usize;
            na += ia as usize;
            nb += ib as usize;
        }
        if na + nb > 0 {
            dices.push(2.0 * both as f64 / (na + nb) as f64);
        }
    }
    let mean = dices.iter().sum::<f64>() / dices.len().max(1) as f64;
    let min = dices.iter().cloned().fold(1.0, f64::min);
    (mean, min)
}

/// SynthSeg 1.0, whole-volume inference (the CLI's default).
#[test]
#[ignore]
fn test_dl_synthseg() {
    let data = TestData::load().expect("test data");
    let params = qsm_core::segment::SynthSegParams::default();
    let (seg, elapsed) = run_synthseg(&data, &params, "synthseg");
    let dice = report_synthseg("SynthSeg", "dl_synthseg", &seg, &params, &data, elapsed);
    common::save_center_slices(&rss_magnitude(&data), &data.mask, data.dims, "dl_synthseg_magnitude");
    assert!(dice > 0.7, "SynthSeg brain Dice too low: {dice}");
}

/// SynthSeg 1.0 through the memory-bounded sliding window (what the browser runs), against the
/// ground-truth mask and against the whole-volume segmentation it is meant to reproduce.
#[test]
#[ignore]
fn test_dl_synthseg_window() {
    use qsm_core::segment::SynthSegParams;

    let data = TestData::load().expect("test data");
    let windowed = SynthSegParams::low_memory();
    let (seg, elapsed) = run_synthseg(&data, &windowed, "synthseg");
    let dice = report_synthseg("SynthSeg (sliding window)", "dl_synthseg_window", &seg, &windowed, &data, elapsed);

    let (whole, _) = run_synthseg(&data, &SynthSegParams::default(), "synthseg");
    let (mean, min) = mean_label_dice(&seg.labels, &whole.labels, windowed.version.labels().ids);
    println!("[INFO] sliding window vs whole volume: mean structure Dice {mean:.4} (lowest {min:.4})");
    println!("RESULT:SynthSeg window vs whole,{mean:.6},{min:.6}");
    assert!(dice > 0.7, "windowed SynthSeg brain Dice too low: {dice}");
    // On this phantom the two agree at mean 0.82 (one small structure found by only one of them),
    // below the 0.985 measured on an in-vivo scan: the phantom's magnitude is far from SynthSeg's
    // training contrasts, and the windowed posteriors are less certain there. A regression floor.
    assert!(mean > 0.75, "sliding window departs from the whole volume: mean structure Dice {mean:.4}");
}

/// The phantom with every two slices averaged into one: 1 × 1 × 2 mm voxels, the geometry the
/// isotropic resampling ([`qsm_core::utils::IsotropicResampling`]) is for. Phase and magnitude
/// are averaged as the complex signal, the maps as values; the mask keeps a voxel where both
/// slices are in it. The last slice of an odd stack is dropped.
struct Thick {
    m: qsm_core::pipeline::ScanMetadata,
    phases: Vec<Vec<f64>>,
    mags: Vec<Vec<f64>>,
    mask: Vec<u8>,
    total: Vec<f64>,
    local: Vec<f64>,
    chi: Vec<f64>,
}

impl Thick {
    fn of(data: &TestData) -> Self {
        let (nx, ny, nz) = data.dims;
        let (nz2, plane) = (nz / 2, nx * ny);
        let pair = |v: &[f64], f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
            (0..nz2 * plane).map(|i| {
                let (k, p) = (i / plane, i % plane);
                f(v[2 * k * plane + p], v[(2 * k + 1) * plane + p])
            }).collect()
        };
        let mean = |v: &[f64]| pair(v, &|a, b| 0.5 * (a + b));
        let (mut phases, mut mags) = (Vec::new(), Vec::new());
        for (ph, mg) in data.phase_echoes.iter().zip(&data.mag_echoes) {
            let re: Vec<f64> = ph.iter().zip(mg).map(|(p, m)| m * p.cos()).collect();
            let im: Vec<f64> = ph.iter().zip(mg).map(|(p, m)| m * p.sin()).collect();
            let (re, im) = (mean(&re), mean(&im));
            phases.push(re.iter().zip(&im).map(|(r, i)| i.atan2(*r)).collect());
            mags.push(re.iter().zip(&im).map(|(r, i)| r.hypot(*i)).collect());
        }
        let m: Vec<f64> = data.mask.iter().map(|&v| f64::from(v)).collect();
        let mask = pair(&m, &|a, b| a.min(b)).iter().map(|&v| u8::from(v > 0.0)).collect();
        let (vx, vy, vz) = data.voxel_size;
        Thick {
            m: qsm_core::pipeline::ScanMetadata {
                dims: (nx, ny, nz2),
                voxel_size: (vx, vy, 2.0 * vz),
                echo_times: data.echo_times.clone(),
                field_strength: data.field_strength,
                b0_direction: data.b0_dir,
                slice_geometry: None,
                affine: None,
            },
            phases,
            mags,
            mask,
            total: mean(&data.fieldmap),
            local: mean(&data.fieldmap_local),
            chi: mean(&data.chi),
        }
    }
}

/// Run `net` on the thick phantom without and with the isotropic resampling, print both NRMSEs
/// against the thick truth, and require the resampled one to be lower.
fn isotropic_check(name: &str, truth: &[f64], mask: &[u8], net: impl Fn(qsm_core::utils::IsotropicResampling) -> Vec<f64>) {
    use qsm_core::utils::IsotropicResampling as R;
    let t = Instant::now();
    let off = net(R::Off);
    let iso = net(R::FinestVoxel);
    for (v, which) in [(&off, "off"), (&iso, "isotropic")] {
        assert!(v.iter().all(|x| x.is_finite()), "{name} ({which}) produced non-finite values");
    }
    let (e_off, e_iso) = (common::nrmse(&off, truth, mask), common::nrmse(&iso, truth, mask));
    let (c_off, c_iso) = (common::correlation(&off, truth, mask), common::correlation(&iso, truth, mask));
    println!(
        "ISOTROPIC: {name} on 1x1x2 mm: NRMSE {:.1} % -> {:.1} %, correlation {c_off:.3} -> {c_iso:.3} ({:.0} s)",
        100.0 * e_off, 100.0 * e_iso, t.elapsed().as_secs_f64(),
    );
    assert!(e_iso < e_off, "{name}: resampling to isotropic did not lower the NRMSE ({e_off:.4} -> {e_iso:.4})");
}

/// iQSM, iQSM+ and iQFM (wrapped phase in) on the phantom averaged to 1 × 1 × 2 mm.
#[test]
#[ignore]
fn test_dl_isotropic_phase_networks() {
    use qsm_core::pipeline::{run_iqfm, run_iqsm, run_iqsm_plus, QsmReference};
    let data = TestData::load().expect("test data");
    let th = Thick::of(&data);
    let ph: Vec<&[f64]> = th.phases.iter().map(|v| v.as_slice()).collect();
    let mg: Vec<&[f64]> = th.mags.iter().map(|v| v.as_slice()).collect();
    isotropic_check("iQFM", &th.local, &th.mask, |r| {
        run_iqfm(&ph, &mg, &th.mask, &th.m, None, Default::default(), r, Default::default()).expect("iqfm")
    });
    isotropic_check("iQSM", &th.chi, &th.mask, |r| {
        run_iqsm(&ph, &mg, &th.mask, &th.m, QsmReference::None, None, Default::default(), r, Default::default()).expect("iqsm")
    });
    isotropic_check("iQSM+", &th.chi, &th.mask, |r| {
        run_iqsm_plus(&ph, &mg, &th.mask, &th.m, QsmReference::None, None, r).expect("iqsm+")
    });
}

/// BFRnet and NeXtQSM (total field in) on the phantom averaged to 1 × 1 × 2 mm.
#[test]
#[ignore]
fn test_dl_isotropic_total_field_networks() {
    use qsm_core::pipeline::{run_bg_removal, run_nextqsm, BgRemovalAlgorithm, BgRemovalConfig};
    let data = TestData::load().expect("test data");
    let th = Thick::of(&data);
    isotropic_check("BFRnet", &th.local, &th.mask, |r| {
        let config = BgRemovalConfig { algorithm: BgRemovalAlgorithm::Bfrnet, isotropic: r, ..Default::default() };
        run_bg_removal(&th.total, &th.mask, &th.m, &config, None, &mut |_, _| {}).expect("bfrnet").local_field_ppm
    });
    isotropic_check("NeXtQSM", &th.chi, &th.mask, |r| {
        run_nextqsm(&th.total, &th.mask, &th.m, None, r, Default::default(), &mut |_, _| {}).expect("nextqsm")
    });
}

/// QSMnet, QSMGAN, IR2QSM and MoDL-QSM (local field in) on the phantom averaged to 1 × 1 × 2 mm.
#[test]
#[ignore]
fn test_dl_isotropic_local_field_networks() {
    use qsm_core::pipeline::{run_dipole_inversion, InversionAlgorithm as A, InversionConfig};
    let data = TestData::load().expect("test data");
    let th = Thick::of(&data);
    for (name, algorithm) in [("QSMnet", A::Qsmnet), ("QSMGAN", A::Qsmgan), ("IR2QSM", A::Ir2qsm), ("MoDL-QSM", A::ModlQsm)] {
        isotropic_check(name, &th.chi, &th.mask, |r| {
            let config = InversionConfig { algorithm, isotropic: r, ..Default::default() };
            run_dipole_inversion(&th.local, &th.mask, &th.m, &config, None, &mut |_, _| {}).expect(name)
        });
    }
}

/// The tilts of the B0-aligned phantom tests (degrees); 0 is the control.
const B0_TILTS_DEG: [f64; 5] = [0.0, 5.0, 10.0, 20.0, 30.0];

/// The phantom resampled onto a grid rotated by `deg` about its first axis, around the volume's
/// centre: the geometry the B0-aligned resampling ([`qsm_core::utils::B0AlignedResampling`]) is
/// for. The fields were simulated with B0 along the original third axis, so on the rotated grid
/// B0 is `(0, sin θ, cos θ)` in voxel axes, which goes in the metadata. Phase and magnitude are
/// resampled as the complex signal, the maps trilinearly, and the mask linearly and kept above
/// 0.5. Same dimensions and voxel size; what leaves the field of view is dropped.
struct Tilted {
    m: qsm_core::pipeline::ScanMetadata,
    phases: Vec<Vec<f64>>,
    mags: Vec<Vec<f64>>,
    mask: Vec<u8>,
    total: Vec<f64>,
    local: Vec<f64>,
    chi: Vec<f64>,
}

impl Tilted {
    fn of(data: &TestData, deg: f64) -> Self {
        use qsm_core::geometry::{resample_complex_onto, resample_onto};
        let (s, c) = deg.to_radians().sin_cos();
        let (nx, ny, nz) = data.dims;
        let (vx, vy, vz) = data.voxel_size;
        let centre = [(nx - 1) as f64 * vx / 2.0, (ny - 1) as f64 * vy / 2.0, (nz - 1) as f64 * vz / 2.0];
        let src = [vx, 0.0, 0.0, 0.0, 0.0, vy, 0.0, 0.0, 0.0, 0.0, vz, 0.0, 0.0, 0.0, 0.0, 1.0];
        // World position of a rotated-grid voxel: centre + R·(V·i − centre), R about the first axis.
        let r = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
        let v = [vx, vy, vz];
        let mut dst = [0.0; 16];
        for i in 0..3 {
            for j in 0..3 {
                dst[4 * i + j] = r[i][j] * v[j];
            }
            dst[4 * i + 3] = centre[i] - (0..3).map(|j| r[i][j] * centre[j]).sum::<f64>();
        }
        dst[15] = 1.0;
        let d = data.dims;
        let map = |x: &[f64]| resample_onto(x, d, &src, d, &dst).expect("resample");
        let (mut phases, mut mags) = (Vec::new(), Vec::new());
        for (ph, mg) in data.phase_echoes.iter().zip(&data.mag_echoes) {
            let (mg, ph) = resample_complex_onto(mg, ph, d, &src, d, &dst).expect("resample");
            phases.push(ph);
            mags.push(mg);
        }
        let m: Vec<f64> = data.mask.iter().map(|&v| f64::from(v)).collect();
        Tilted {
            m: qsm_core::pipeline::ScanMetadata {
                dims: d,
                voxel_size: data.voxel_size,
                echo_times: data.echo_times.clone(),
                field_strength: data.field_strength,
                // Bᵀ·z: world z in the rotated grid's axes.
                b0_direction: (0.0, s, c),
                slice_geometry: None,
                affine: None,
            },
            phases,
            mags,
            mask: map(&m).iter().map(|&v| u8::from(v > 0.5)).collect(),
            total: map(&data.fieldmap),
            local: map(&data.fieldmap_local),
            chi: map(&data.chi),
        }
    }
}

/// Which truth a network's output is scored against.
#[derive(Clone, Copy)]
enum Truth {
    Local,
    Chi,
}

/// Run `net` on the phantom tilted by each of [`B0_TILTS_DEG`], on the scan's grid (`Off`) and
/// with the B0-aligned resampling, and print NRMSE, correlation and XSIM against the tilted truth.
/// At 0° the two are the same run, and below the minimum tilt they must be equal. Require the
/// resampling to lower the NRMSE at 30°.
fn b0_aligned_check(
    name: &str,
    truth: Truth,
    net: impl Fn(&Tilted, qsm_core::utils::B0AlignedResampling) -> Vec<f64>,
) {
    use qsm_core::utils::B0AlignedResampling as R;
    let data = TestData::load().expect("test data");
    let mut last = (0.0, 0.0);
    for deg in B0_TILTS_DEG {
        let t = Instant::now();
        let ph = Tilted::of(&data, deg);
        let truth = match truth {
            Truth::Local => &ph.local,
            Truth::Chi => &ph.chi,
        };
        let score = |v: &[f64], which: &str| {
            assert!(v.iter().all(|x| x.is_finite()), "{name} ({which}, {deg}°) produced non-finite values");
            (
                common::nrmse(v, truth, &ph.mask),
                common::correlation(v, truth, &ph.mask),
                common::xsim(v, truth, &ph.mask, ph.m.dims),
            )
        };
        let rot = net(&ph, R::Rotate);
        let (e1, c1, x1) = score(&rot, "rotate");
        let (e0, c0, x0) = if deg == 0.0 {
            (e1, c1, x1)
        } else {
            let off = net(&ph, R::Off);
            if deg < qsm_core::utils::B0_ALIGNED_MIN_TILT_DEG {
                assert!(off == rot, "{name}: below the minimum tilt the output must be the scan grid's, bit for bit");
            }
            score(&off, "off")
        };
        println!(
            "B0ALIGNED: {name} at {deg:.0}°: NRMSE {:.2} % -> {:.2} %, correlation {c0:.3} -> {c1:.3}, XSIM {x0:.3} -> {x1:.3} ({:.0} s)",
            100.0 * e0, 100.0 * e1, t.elapsed().as_secs_f64(),
        );
        last = (e0, e1);
    }
    let (e0, e1) = last;
    assert!(e1 < e0, "{name}: the B0-aligned grid did not lower the NRMSE at 30° ({e0:.4} -> {e1:.4})");
}

/// A local-field inversion through `run_dipole_inversion` on the tilted phantom.
fn b0_aligned_inversion(name: &str, algorithm: qsm_core::pipeline::InversionAlgorithm) {
    use qsm_core::pipeline::{run_dipole_inversion, InversionConfig};
    b0_aligned_check(name, Truth::Chi, |ph, r| {
        let config = InversionConfig { algorithm, b0_aligned: r, ..Default::default() };
        run_dipole_inversion(&ph.local, &ph.mask, &ph.m, &config, None, &mut |_, _| {}).expect(name)
    });
}

#[test]
#[ignore]
fn test_dl_b0_aligned_iqfm() {
    b0_aligned_check("iQFM", Truth::Local, |ph, r| {
        let ph_: Vec<&[f64]> = ph.phases.iter().map(|v| v.as_slice()).collect();
        let mg: Vec<&[f64]> = ph.mags.iter().map(|v| v.as_slice()).collect();
        qsm_core::pipeline::run_iqfm(&ph_, &mg, &ph.mask, &ph.m, None, Default::default(), Default::default(), r)
            .expect("iqfm")
    });
}

#[test]
#[ignore]
fn test_dl_b0_aligned_iqsm() {
    use qsm_core::pipeline::{run_iqsm, QsmReference};
    b0_aligned_check("iQSM", Truth::Chi, |ph, r| {
        let ph_: Vec<&[f64]> = ph.phases.iter().map(|v| v.as_slice()).collect();
        let mg: Vec<&[f64]> = ph.mags.iter().map(|v| v.as_slice()).collect();
        run_iqsm(&ph_, &mg, &ph.mask, &ph.m, QsmReference::None, None, Default::default(), Default::default(), r)
            .expect("iqsm")
    });
}

#[test]
#[ignore]
fn test_dl_b0_aligned_nextqsm() {
    b0_aligned_check("NeXtQSM", Truth::Chi, |ph, r| {
        qsm_core::pipeline::run_nextqsm(&ph.total, &ph.mask, &ph.m, None, Default::default(), r, &mut |_, _| {})
            .expect("nextqsm")
    });
}

#[test]
#[ignore]
fn test_dl_b0_aligned_qsmnet() {
    b0_aligned_inversion("QSMnet", qsm_core::pipeline::InversionAlgorithm::Qsmnet);
}

#[test]
#[ignore]
fn test_dl_b0_aligned_qsmnet_plus() {
    b0_aligned_inversion("QSMnet+", qsm_core::pipeline::InversionAlgorithm::QsmnetPlus);
}

#[test]
#[ignore]
fn test_dl_b0_aligned_xqsm() {
    b0_aligned_inversion("xQSM", qsm_core::pipeline::InversionAlgorithm::Xqsm);
}

#[test]
#[ignore]
fn test_dl_b0_aligned_qsmgan() {
    b0_aligned_inversion("QSMGAN", qsm_core::pipeline::InversionAlgorithm::Qsmgan);
}

#[test]
#[ignore]
fn test_dl_b0_aligned_ir2qsm() {
    b0_aligned_inversion("IR2QSM", qsm_core::pipeline::InversionAlgorithm::Ir2qsm);
}

#[test]
#[ignore]
fn test_dl_b0_aligned_modl_qsm() {
    b0_aligned_inversion("MoDL-QSM", qsm_core::pipeline::InversionAlgorithm::ModlQsm);
}

// ---------------------------------------------------------------------------------------------
// Measurement only (branch chore/measure-lpcnn-iqsm-plus-tilt, never merged): LPCNN and iQSM+,
// which take the B0 direction, on the tilted phantom (a) on the scan's grid with the tilted B0
// direction passed in, and (b) on a B0-aligned grid with B0 = (0, 0, 1), taken back to the scan
// grid. (b) uses a copy of `qsm_core::utils::B0AlignedPlan` (same rotation, extent, cubic
// interpolation and normalised maps), because the library's plan refuses tilts below
// `B0_ALIGNED_MIN_TILT_DEG` (7.5°) and the 5° row needs one; at 10° and above the copy is checked
// against the library's plan.

/// A 3×3 matrix and a translation, `x ↦ m·x + t` (copy of `b0_aligned.rs`).
#[derive(Clone, Copy)]
struct MAffine {
    m: [[f64; 3]; 3],
    t: [f64; 3],
}

impl MAffine {
    fn apply(&self, x: [f64; 3]) -> [f64; 3] {
        let mut out = self.t;
        for (r, o) in out.iter_mut().enumerate() {
            *o += self.m[r][0] * x[0] + self.m[r][1] * x[1] + self.m[r][2] * x[2];
        }
        out
    }
}

/// Copy of `B0AlignedPlan` (scan voxel sizes, no isotropic step) without the minimum tilt.
struct MPlan {
    scan_dims: (usize, usize, usize),
    net: Grid,
    to_scan: MAffine,
    to_net: MAffine,
}

fn m_keys_cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

fn m_resample(data: &[f64], src: (usize, usize, usize), dst: (usize, usize, usize), map: &MAffine) -> Vec<f64> {
    let (nx, ny, nz) = src;
    let (dx, dy, dz) = dst;
    let mut out = vec![0.0; dx * dy * dz];
    const R: isize = 2;
    let taps = |c: f64, n: usize| -> ([(usize, f64); 4], usize) {
        let mut t = [(0usize, 0.0f64); 4];
        let mut len = 0;
        if c <= -(R as f64) || c >= (n as isize - 1 + R) as f64 {
            return (t, 0);
        }
        let c0 = c.floor();
        let f = c - c0;
        let c0 = c0 as isize;
        for o in (1 - R)..=R {
            let idx = c0 + o;
            if idx < 0 || idx >= n as isize {
                continue;
            }
            t[len] = (idx as usize, m_keys_cubic(o as f64 - f));
            len += 1;
        }
        (t, len)
    };
    for k in 0..dz {
        for j in 0..dy {
            for i in 0..dx {
                let s = map.apply([i as f64, j as f64, k as f64]);
                let (tx, lx) = taps(s[0], nx);
                let (ty, ly) = taps(s[1], ny);
                let (tz, lz) = taps(s[2], nz);
                if lx == 0 || ly == 0 || lz == 0 {
                    continue;
                }
                let mut acc = 0.0;
                for &(cz, wz) in &tz[..lz] {
                    for &(cy, wy) in &ty[..ly] {
                        let row = nx * (cy + ny * cz);
                        let mut a = 0.0;
                        for &(cx, wx) in &tx[..lx] {
                            a += wx * data[cx + row];
                        }
                        acc += wz * wy * a;
                    }
                }
                out[i + dx * (j + dy * k)] = acc;
            }
        }
    }
    out
}

impl MPlan {
    fn new(grid: &Grid, mask: &[u8], b0_dir: (f64, f64, f64)) -> Self {
        let norm = (b0_dir.0 * b0_dir.0 + b0_dir.1 * b0_dir.1 + b0_dir.2 * b0_dir.2).sqrt();
        let s = if b0_dir.2 < 0.0 { -1.0 / norm } else { 1.0 / norm };
        let b = [b0_dir.0 * s, b0_dir.1 * s, b0_dir.2 * s];
        // Rodrigues: I + [v]× + [v]×² / (1 + c), v = b × z, c = b · z.
        let v_ = [b[1], -b[0], 0.0];
        let c = b[2];
        let kx = [[0.0, -v_[2], v_[1]], [v_[2], 0.0, -v_[0]], [-v_[1], v_[0], 0.0]];
        let mut q = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let k2: f64 = (0..3).map(|l| kx[i][l] * kx[l][j]).sum();
                q[i][j] = f64::from(u8::from(i == j)) + kx[i][j] + k2 / (1.0 + c);
            }
        }
        let v = [grid.vsx(), grid.vsy(), grid.vsz()];
        let w = v;
        let (nx, ny, nz) = grid.dims;
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if mask[i + nx * (j + ny * k)] == 0 {
                        continue;
                    }
                    let x = [i as f64 * v[0], j as f64 * v[1], k as f64 * v[2]];
                    for a in 0..3 {
                        let y = q[a][0] * x[0] + q[a][1] * x[1] + q[a][2] * x[2];
                        lo[a] = lo[a].min(y);
                        hi[a] = hi[a].max(y);
                    }
                }
            }
        }
        const MARGIN: usize = 2;
        let mut dims = [0usize; 3];
        let mut y0 = [0.0; 3];
        for a in 0..3 {
            dims[a] = ((hi[a] - lo[a]) / w[a]).ceil() as usize + 1 + 2 * MARGIN;
            y0[a] = lo[a] - MARGIN as f64 * w[a];
        }
        let mut to_scan = MAffine { m: [[0.0; 3]; 3], t: [0.0; 3] };
        let mut to_net = MAffine { m: [[0.0; 3]; 3], t: [0.0; 3] };
        for r in 0..3 {
            for c in 0..3 {
                to_scan.m[r][c] = q[c][r] * w[c] / v[r];
                to_net.m[r][c] = q[r][c] * v[c] / w[r];
            }
            to_scan.t[r] = (0..3).map(|c| q[c][r] * y0[c]).sum::<f64>() / v[r];
            to_net.t[r] = -y0[r] / w[r];
        }
        MPlan {
            scan_dims: grid.dims,
            net: Grid::new(dims[0], dims[1], dims[2], w[0], w[1], w[2]),
            to_scan,
            to_net,
        }
    }
    fn sample_scan(&self, d: &[f64]) -> Vec<f64> {
        m_resample(d, self.scan_dims, self.net.dims, &self.to_scan)
    }
    fn sample_net(&self, d: &[f64]) -> Vec<f64> {
        m_resample(d, self.net.dims, self.scan_dims, &self.to_net)
    }
    fn mask_to_net(&self, mask: &[u8]) -> Vec<u8> {
        let m: Vec<f64> = mask.iter().map(|&v| if v != 0 { 1.0 } else { 0.0 }).collect();
        self.sample_scan(&m).iter().map(|&v| u8::from(v > 0.5)).collect()
    }
    fn phase_to_net(&self, phase: &[f64], mask: &[u8]) -> Vec<f64> {
        let (re, im): (Vec<f64>, Vec<f64>) =
            phase.iter().zip(mask).map(|(&p, &m)| if m != 0 { (p.cos(), p.sin()) } else { (1.0, 0.0) }).unzip();
        let (re, im) = (self.sample_scan(&re), self.sample_scan(&im));
        re.iter().zip(&im).map(|(&r, &i)| if r == 0.0 && i == 0.0 { 0.0 } else { i.atan2(r) }).collect()
    }
    fn field_to_net(&self, field: &[f64], mask: &[u8]) -> Vec<f64> {
        let (fm, m): (Vec<f64>, Vec<f64>) =
            field.iter().zip(mask).map(|(&f, &m)| if m != 0 { (f, 1.0) } else { (0.0, 0.0) }).unzip();
        let (fm, m) = (self.sample_scan(&fm), self.sample_scan(&m));
        fm.iter().zip(&m).map(|(&f, &w)| if w > 0.5 { f / w } else { 0.0 }).collect()
    }
    fn to_scan(&self, values: &[f64], net_mask: &[u8], mask: &[u8]) -> Vec<f64> {
        let (vm, m): (Vec<f64>, Vec<f64>) =
            values.iter().zip(net_mask).map(|(&v, &m)| if m != 0 { (v, 1.0) } else { (0.0, 0.0) }).unzip();
        let (vm, m) = (self.sample_net(&vm), self.sample_net(&m));
        vm.iter().zip(&m).zip(mask).map(|((&v, &w), &k)| if k != 0 && w > 0.0 { v / w } else { 0.0 }).collect()
    }
}

/// Which way the method is run in the B0-direction measurement.
#[derive(Clone, Copy, PartialEq)]
enum B0Way {
    /// On the scan's grid, with the tilted B0 direction.
    ScanGrid,
    /// On a B0-aligned grid with B0 = (0, 0, 1), and back.
    Aligned,
}

/// Run `net(phases, mags, mask, metadata)` both ways at each tilt and print NRMSE, correlation and
/// XSIM against the tilted χ truth inside the tilted mask.
fn b0_dir_check(name: &str, net: impl Fn(&[Vec<f64>], &[Vec<f64>], &[f64], &[u8], &qsm_core::pipeline::ScanMetadata) -> Vec<f64>) {
    let data = TestData::load().expect("test data");
    for deg in B0_TILTS_DEG {
        let ph = Tilted::of(&data, deg);
        let grid = ph.m.grid();
        let score = |v: &[f64], way: &str| {
            assert!(v.iter().all(|x| x.is_finite()), "{name} ({way}, {deg}°) produced non-finite values");
            (
                common::nrmse(v, &ph.chi, &ph.mask),
                common::correlation(v, &ph.chi, &ph.mask),
                common::xsim(v, &ph.chi, &ph.mask, ph.m.dims),
            )
        };
        for way in [B0Way::ScanGrid, B0Way::Aligned] {
            if way == B0Way::Aligned && deg == 0.0 {
                continue; // the same run as on the scan's grid
            }
            let t = Instant::now();
            let out = match way {
                B0Way::ScanGrid => net(&ph.phases, &ph.mags, &ph.local, &ph.mask, &ph.m),
                B0Way::Aligned => {
                    let plan = MPlan::new(&grid, &ph.mask, ph.m.b0_direction);
                    // At 10° and above, the library's plan must give the same field.
                    if let Some(lib) = qsm_core::utils::B0AlignedPlan::new(
                        &grid, &ph.mask, ph.m.b0_direction, None, qsm_core::utils::B0AlignedResampling::Rotate,
                    ) {
                        assert_eq!(lib.grid().dims, plan.net.dims, "plan copy: grid");
                        let (a, b) = (lib.field_to_net(&ph.local, &ph.mask), plan.field_to_net(&ph.local, &ph.mask));
                        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                        println!("B0DIR: plan copy against the library's plan at {deg:.0}°: max |Δ field| {d:e}");
                    }
                    let net_mask = plan.mask_to_net(&ph.mask);
                    let phases: Vec<Vec<f64>> = ph.phases.iter().map(|p| plan.phase_to_net(p, &ph.mask)).collect();
                    let mags: Vec<Vec<f64>> = ph.mags.iter().map(|m| plan.field_to_net(m, &ph.mask)).collect();
                    let local = plan.field_to_net(&ph.local, &ph.mask);
                    let (gx, gy, gz) = plan.net.dims;
                    let m = qsm_core::pipeline::ScanMetadata {
                        dims: (gx, gy, gz),
                        voxel_size: ph.m.voxel_size,
                        b0_direction: (0.0, 0.0, 1.0),
                        ..ph.m.clone()
                    };
                    let out = net(&phases, &mags, &local, &net_mask, &m);
                    plan.to_scan(&out, &net_mask, &ph.mask)
                }
            };
            let (e, c, x) = score(&out, if way == B0Way::ScanGrid { "scan" } else { "aligned" });
            println!(
                "B0DIR: {name} at {deg:.0}° {}: NRMSE {:.3} %, correlation {c:.3}, XSIM {x:.3} ({:.0} s)",
                if way == B0Way::ScanGrid { "scan grid + B0 dir" } else { "B0-aligned grid" },
                100.0 * e,
                t.elapsed().as_secs_f64(),
            );
        }
    }
}

#[test]
#[ignore]
fn test_dl_b0_aligned_vs_b0_dir_lpcnn() {
    use qsm_core::pipeline::{run_dipole_inversion, InversionAlgorithm, InversionConfig};
    b0_dir_check("LPCNN", |_, _, local, mask, m| {
        let config = InversionConfig { algorithm: InversionAlgorithm::Lpcnn, ..Default::default() };
        run_dipole_inversion(local, mask, m, &config, None, &mut |_, _| {}).expect("lpcnn")
    });
}

#[test]
#[ignore]
fn test_dl_b0_aligned_vs_b0_dir_iqsm_plus() {
    use qsm_core::pipeline::{run_iqsm_plus, QsmReference};
    b0_dir_check("iQSM+", |phases, mags, _, mask, m| {
        let p: Vec<&[f64]> = phases.iter().map(|v| v.as_slice()).collect();
        let g: Vec<&[f64]> = mags.iter().map(|v| v.as_slice()).collect();
        run_iqsm_plus(&p, &g, mask, m, QsmReference::None, None, Default::default()).expect("iqsm+")
    });
}
