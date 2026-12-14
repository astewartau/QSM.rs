# Generator of tests/data/fit_ppm_complex_te_medi.bin: MEDI's Fit_ppm_complex_TE (and, on the
# evenly spaced case, Fit_ppm_complex) run in licensed MATLAB R2023b on the MEDI toolbox
# 2024.11.26 functions, on small synthetic multi-echo phantoms, for
# tests/fit_ppm_complex_te_medi_parity.rs.
#
# Three steps, because MATLAB runs where the licence is (UQ's Bunya, `module load matlab/R2023b`):
#
#   python3 scripts/fit_ppm_complex_te_medi_fixture.py inputs DIR      # writes DIR/case<k>_in.bin
#   matlab -batch "addpath('<MEDI_toolbox>/functions'); addpath('tests/data'); fit_ppm_complex_te_medi('DIR')"
#   python3 scripts/fit_ppm_complex_te_medi_fixture.py pack DIR tests/data/fit_ppm_complex_te_medi.bin
#
# It lives in scripts/, not next to the fixture, because the regenerate-fixtures workflow runs a
# tests/data/<name>.py and this one cannot run MATLAB.
#
# fit_ppm_complex_te_medi.m (next to this file) builds iField = mag .* exp(1i*phase) and runs
#   [p1, dp1, relres, p0, iter] = Fit_ppm_complex_TE(iField, TE);
#   [q1, dq1, qrelres, q0]      = Fit_ppm_complex(iField);
# The phantoms need only numpy; the fixture stores them, so the test never rebuilds them.
#
# What the phantoms exercise:
# - fields that wrap within the first echo spacing (up to ~±260 Hz), so the temporal unwrapping
#   of echoes 2 and 3 (lines 45-62) decides the start of the fit, including several turns on
#   echo 3 where its spacing is long;
# - complex Gaussian noise whose level grows along z (SNR from ~100 down to ~2), so the
#   Gauss-Newton iterations do work and the global stopping test sets the iteration count;
# - zero-magnitude voxels (MATLAB's angle(0) = 0, NaN normal-matrix inverse set to 0);
# - two uneven trains (the third spacing longer, then shorter, than the first) and an even one,
#   on which Fit_ppm_complex_TE and Fit_ppm_complex should agree.
#
# Layout (little-endian; volumes column-major, x fastest): number of cases (u32); per case:
# nx, ny, nz, n_echoes (u32), the echo times (f64, s); per echo the magnitude then the phase (f64);
# then Fit_ppm_complex_TE's p1, dp1, relres, p0 (f64 volumes, MATLAB's values and sign) and iter
# (u32); then a flag (u32): 1 if Fit_ppm_complex's p1, dp1, relres, p0 follow (the even case).
import struct, sys
import numpy as np

CASES = [
    ((10, 9, 7), (0.0030, 0.0075, 0.0150, 0.0195)),
    ((9, 8, 6), (0.004, 0.011, 0.013, 0.022, 0.030)),
    ((10, 9, 7), (0.004, 0.009, 0.014, 0.019)),
]


def phantom(dims, tes, seed):
    rng = np.random.default_rng(seed)
    nx, ny, nz = dims
    x, y, z = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny), np.linspace(-1, 1, nz), indexing="ij")
    field_hz = 180 * x - 120 * y + 60 * z + 80 * np.exp(-((x - 0.3) ** 2 + y ** 2) * 4)
    phi0 = 1.2 * x * y - 0.8 * z + 0.5
    s0 = 1.0 + 0.5 * (x > 0) + 0.25 * (y > 0.3)
    r2s = 25 + 20 * (z + 1)
    sigma = 0.01 + 0.25 * (z + 1) / 2
    mags, phases = [], []
    for t in tes:
        s = s0 * np.exp(-r2s * t) * np.exp(1j * (phi0 + 2 * np.pi * field_hz * t))
        s = s + sigma * (rng.standard_normal(dims) + 1j * rng.standard_normal(dims)) / np.sqrt(2)
        s[0, 0, :] = 0  # zero-magnitude voxels in every echo
        if t == tes[0]:
            s[-1, 1, 2] = 0  # and one voxel with a zero in the first echo only
        mags.append(np.abs(s))
        phases.append(np.angle(s))
    return mags, phases


def col(v):
    return np.asarray(v, dtype="<f8").ravel(order="F").tobytes()


def inputs(d):
    for k, (dims, tes) in enumerate(CASES):
        mags, phases = phantom(dims, tes, 100 + k)
        with open(f"{d}/case{k}_in.bin", "wb") as f:
            f.write(struct.pack("<4I", *dims, len(tes)))
            f.write(np.asarray(tes, dtype="<f8").tobytes())
            for m, p in zip(mags, phases):
                f.write(col(m))
                f.write(col(p))
    with open(f"{d}/ncases.txt", "w") as f:
        f.write(f"{len(CASES)}\n")


def pack(d, out):
    with open(out, "wb") as f:
        f.write(struct.pack("<I", len(CASES)))
        for k, (dims, tes) in enumerate(CASES):
            n = int(np.prod(dims))
            f.write(open(f"{d}/case{k}_in.bin", "rb").read())
            o = open(f"{d}/case{k}_out.bin", "rb").read()
            # p1, dp1, relres, p0 (f64), iter (f64 from MATLAB), flag (f64), then 4 more volumes
            vals = np.frombuffer(o, dtype="<f8")
            f.write(vals[: 4 * n].tobytes())
            f.write(struct.pack("<I", int(vals[4 * n])))
            flag = int(vals[4 * n + 1])
            f.write(struct.pack("<I", flag))
            if flag:
                f.write(vals[4 * n + 2: 8 * n + 2].tobytes())


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        inputs(sys.argv[2])
    elif sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3])
    else:
        sys.exit("usage: inputs DIR | pack DIR FIXTURE")
