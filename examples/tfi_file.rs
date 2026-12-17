//! Run `tfi` on NIfTI files, with an optional polynomial offset term ([`TfiParams::offset_order`]).
//!
//! usage: tfi_file <totalfield_ppm> <mask> <magnitude_4d> <B0_T> <TE1,TE2,..(s)> <bx,by,bz> <offset_order> <out_chimap>
//!
//! With `QSMRS_TFI_OFFSET_OUT=<path>` set, the fitted offset field (ppm) is written there as raw
//! little-endian f64 in NIfTI voxel order.
use qsm_core::inversion::{tfi, EchoMagnitudes, TfiParams};
use qsm_core::io::{load_nifti_4d, read_nifti_file, save_nifti_to_file};
use qsm_core::Grid;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 9 {
        eprintln!("usage: {} <totalfield> <mask> <magnitude_4d> <B0> <TE1,..> <bx,by,bz> <offset_order> <out>", a[0]);
        std::process::exit(2);
    }
    let f = read_nifti_file(Path::new(&a[1])).expect("read field");
    let mask: Vec<u8> = read_nifti_file(Path::new(&a[2])).expect("read mask").data.iter().map(|&v| u8::from(v > 0.5)).collect();
    let (mag, mdims, _, _) = load_nifti_4d(&std::fs::read(&a[3]).expect("read magnitude")).expect("magnitude");
    let tes: Vec<f64> = a[5].split(',').map(|t| t.parse().expect("echo time")).collect();
    let b: Vec<f64> = a[6].split(',').map(|t| t.parse().expect("b0 direction")).collect();
    let (nx, ny, nz) = f.dims;
    let grid = Grid::new(nx, ny, nz, f.voxel_size.0, f.voxel_size.1, f.voxel_size.2);
    let params = TfiParams {
        b0: a[4].parse().expect("B0"),
        echo_times: tes,
        offset_order: a[7].parse().expect("offset order"),
        ..TfiParams::default()
    };
    let t = std::time::Instant::now();
    let chi = tfi(&f.data, &mask, EchoMagnitudes { data: &mag, n_echoes: mdims.3 }, &grid, (b[0], b[1], b[2]), &params, |_, _| {});
    eprintln!("tfi: {:.1}s", t.elapsed().as_secs_f64());
    save_nifti_to_file(Path::new(&a[8]), &chi, f.dims, f.voxel_size, &f.affine).expect("write");
}
