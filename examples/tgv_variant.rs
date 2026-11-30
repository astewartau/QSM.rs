//! TGV-QSM with every weight and solver setting on the command line, for the TGV smoothness
//! investigation (2026-12-01). Not a pipeline: QSM.rs's `tgv_qsm` with [`TgvParams::default`]
//! except what the flags set.
//!
//! usage: tgv_variant <field|phase> <input> <mask> <chi_out> --te S --b0 T [--alpha0 A0] [--alpha1 A1]
//!        [--iterations N] [--erosions E] [--step S] [--field-scale K]
//!
//! `field`: an unwrapped field, multiplied by `--field-scale` (default 1) to get ppm, expressed as
//! phase at `--te`. `phase`: one wrapped echo in rad at `--te` (DEL Laplacian).
use qsm_core::inversion::{tgv_qsm, TgvInput, TgvParams};
use qsm_core::io::{read_nifti_file, save_nifti_to_file};
use qsm_core::Grid;
use std::path::Path;

fn main() {
    let all: Vec<String> = std::env::args().collect();
    let get = |f: &str| all.iter().position(|x| x == f).map(|i| all[i + 1].clone());
    let num = |f: &str| get(f).map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("{f}: not a number: {v}")));
    let pos: Vec<String> = {
        let mut v = Vec::new();
        let mut i = 1;
        while i < all.len() {
            if all[i].starts_with("--") { i += 2; } else { v.push(all[i].clone()); i += 1; }
        }
        v
    };
    if pos.len() != 4 {
        eprintln!("usage: tgv_variant <field|phase> <input> <mask> <chi_out> --te S --b0 T [--alpha0] [--alpha1] [--iterations] [--erosions] [--step] [--field-scale]");
        std::process::exit(2);
    }
    let f = read_nifti_file(Path::new(&pos[1])).expect("read input");
    let m = read_nifti_file(Path::new(&pos[2])).expect("read mask");
    let mask: Vec<u8> = m.data.iter().map(|&v| (v > 0.5) as u8).collect();
    let grid = Grid::new(f.dims.0, f.dims.1, f.dims.2, f.voxel_size.0, f.voxel_size.1, f.voxel_size.2);
    let te_s = num("--te").expect("--te");
    let b0_t = num("--b0").expect("--b0");
    let scale = num("--field-scale").unwrap_or(1.0);
    let field: Vec<f64> = f.data.iter().map(|&v| v * scale).collect();
    let tes = [te_s];
    let input = match pos[0].as_str() {
        "field" => TgvInput::FieldPpm { field: &field, echo_times: &tes, b0_t },
        "phase" => TgvInput::WrappedPhase { phase: &f.data, te_s, b0_t },
        other => panic!("input kind must be field or phase, got {other}"),
    };
    let d = TgvParams::default();
    let params = TgvParams {
        alpha0: num("--alpha0").map_or(d.alpha0, |v| v as f32),
        alpha1: num("--alpha1").map_or(d.alpha1, |v| v as f32),
        iterations: num("--iterations").map(|v| v as usize),
        erosions: num("--erosions").map_or(d.erosions, |v| v as usize),
        step_size: num("--step").map_or(d.step_size, |v| v as f32),
        ..d
    };
    eprintln!("tgv params: {params:?} te={te_s} b0={b0_t}");
    let t = std::time::Instant::now();
    let chi = tgv_qsm(input, &mask, &grid, &params, (0.0, 0.0, 1.0), |_, _| {}).expect("tgv");
    eprintln!("tgv: {:.1}s", t.elapsed().as_secs_f64());
    save_nifti_to_file(Path::new(&pos[3]), &chi, f.dims, f.voxel_size, &f.affine).expect("write chi");
}
