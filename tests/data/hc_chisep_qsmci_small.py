# Generator of tests/data/hc_chisep_qsmci_small.bin: QSM-CI's hc-chisep-qsmci submission (the
# reference of separation::hc_chisep) on a small synthetic case, for tests/hc_chisep_qsmci_parity.rs.
#
# Original: ghcr.io/astewartau/qsm-ci/hc-chisep-qsmci@sha256:c04540cac2b7d885ffcfebb9d14d948a287375ec8676d8b4d04ecb81a9ac4662
# (v2, pinned in QSMxT/QSM-CI 1330f51), whose baked /opt/qsm-ci/recon.py is
# algorithms/hc-chisep-qsmci/recon.py at QSMxT/QSM-CI db79def (checked by hash below). Each run is
#
#   python -I /opt/qsm-ci/recon.py in out          (HCCHISEP_* as listed in RUNS)
#
# with one BLAS thread. recon.py reads its inputs as float32 and works in float32.
#
#   python3 tests/data/hc_chisep_qsmci_small.py tests/data/hc_chisep_qsmci_small.bin
#
# Needs numpy, nibabel and podman or docker (CONTAINER_ENGINE overrides; the regenerate-fixtures
# workflow runs it in Actions).
#
# machine-dependent: the white-matter runs use float32 BLAS (the grid search's matrix product), which
# rounds differently on other CPUs: regenerated on GitHub's runners they differ from the committed
# file by up to 4.3e-5 ppm (NRMSE up to 1.1e-4); the inputs and the closed-form run are identical.
#
# The case (24x24x12, B0 7 T, voxels 1 mm): a white-matter slab (x < 5) whose magnitude is the
# hollow-cylinder signal of recon.py (θ varying along y, MWF along z) times a mesoscopic decay,
# with R2' = R2'_hc(θ, MWF) + that decay and χ_total = χ+ − 0.038/0.12·MWF; the rest is grey
# matter with χ+ and |χ−| blobs, R2' = 137·B0/3·(χ+ + |χ−|) and a mono-exponential magnitude.
# Gaussian noise (seeded) on the magnitude. Eight echoes, 4 to 39 ms (the white-matter branch
# runs); the "short" runs give recon.py only the first five (4 to 24 ms, below its 30 ms span
# gate), so it returns the closed form, unless HCCHISEP_FORCE_WM=1 skips the gate.
#
# Layout (little-endian, column-major, every voxel): the mask (u8), χ_total (f32, ppm), R2'
# (f32, Hz), the 8 echoes' magnitude (f32, echo by echo), then for each run in RUNS χ+ and |χ−|
# (f32, ppm) as recon.py wrote them.
import hashlib, json, os, shutil, subprocess, sys, tempfile
import numpy as np, nibabel as nib

IMAGE = "ghcr.io/astewartau/qsm-ci/hc-chisep-qsmci@sha256:c04540cac2b7d885ffcfebb9d14d948a287375ec8676d8b4d04ecb81a9ac4662"
RECON_SHA256 = "ec7b5ccb0e3d7bb6aa995d83172d22ceb442d8b4bedefb3746c3db0ed385a736"  # db79def
# (name, echoes given to recon.py, HCCHISEP_* settings)
RUNS = [
    ("default", 8, []),
    ("drn0", 8, ["HCCHISEP_DRN=0"]),
    ("drp_auto", 8, ["HCCHISEP_DRP=auto"]),
    ("drp_auto_drn0", 8, ["HCCHISEP_DRP=auto", "HCCHISEP_DRN=0"]),
    ("short", 5, []),
    # The reference before db79def: self-calibrated Dr+, Dr− = 0, no gate.
    ("short_old", 5, ["HCCHISEP_DRP=auto", "HCCHISEP_DRN=0", "HCCHISEP_FORCE_WM=1"]),
]

DIMS = (24, 24, 12)
B0 = 7.0
TE = [0.004 + 0.005 * e for e in range(8)]

# recon.py's hollow-cylinder model (WM_HC_PARAMS, hc_compartment_freqs, hc_wm_signal,
# hc_wm_se_signal, hc_wm_r2prime), restated to build the white-matter signal.
GAMMA_BAR = 42.577e6
P = dict(chi_I=-0.06e-6, chi_A=-0.10e-6, E=0.02e-6, g=0.7, T2_M=10e-3, T2_A=64e-3, T2_E=48e-3, f_axon=0.55)


def hc_signal(te, theta, mwf):
    s2 = np.sin(theta) ** 2
    w0 = GAMMA_BAR * B0
    ln_term = 0.75 * P["chi_A"] * np.log(1.0 / P["g"]) * s2
    f_my = w0 * (P["chi_I"] * (2.0 / 3.0 - s2) / 2.0 + P["chi_A"] * (1.0 / 12.0 - 5.0 / 12.0 * s2) + ln_term + P["E"])
    f_ax = w0 * ln_term
    rest = 1.0 - mwf
    return (mwf * np.exp(-te / P["T2_M"]) * np.exp(2j * np.pi * f_my * te)
            + rest * P["f_axon"] * np.exp(-te / P["T2_A"]) * np.exp(2j * np.pi * f_ax * te)
            + rest * (1.0 - P["f_axon"]) * np.exp(-te / P["T2_E"]))


def se_signal(te, mwf):
    rest = 1.0 - mwf
    return mwf * np.exp(-te / P["T2_M"]) + rest * P["f_axon"] * np.exp(-te / P["T2_A"]) + rest * (1.0 - P["f_axon"]) * np.exp(-te / P["T2_E"])


def hc_r2prime(theta, mwf, tes):
    tes = np.asarray(tes)
    t = tes - tes.mean()
    acc = sum(np.log(np.maximum(np.abs(hc_signal(te, theta, mwf)) / np.maximum(se_signal(te, mwf), 1e-12), 1e-12)) * tc
              for te, tc in zip(tes, t))
    return np.maximum(-acc / (t ** 2).sum(), 0.0)


i, j, k = np.meshgrid(*[np.arange(v, dtype=float) for v in DIMS], indexing="ij")
c = [(v - 1) / 2 for v in DIMS]
blob = lambda a, b, d, r: np.exp(-((i - c[0] - a) ** 2 + (j - c[1] - b) ** 2 + (k - c[2] - d) ** 2) / r)
wm = i < 5
mask = (i + j + k >= 3).astype(np.uint8)
dr = 137.0 * B0 / 3.0

theta = np.deg2rad(10.0 + 70.0 * j / (DIMS[1] - 1))
mwf = 0.06 + 0.12 * k / (DIMS[2] - 1)
meso = 4.0 + 0.5 * j / 6.0
para = 0.04 + 0.08 * blob(4, -3, 1, 10) + 0.02 * np.cos(0.4 * j) ** 2
dia = 0.01 + 0.02 * blob(6, 4, -1, 8)
chi = np.where(wm, 0.004 - 0.038 / 0.12 * mwf, para - dia)
r2p = np.where(wm, hc_r2prime(theta, mwf, TE) + meso, dr * (para + dia))
s0 = 1000.0 * (1.0 + 0.1 * np.cos(0.2 * k))
mag = np.stack([s0 * np.where(wm, np.abs(hc_signal(t, theta, mwf)) * np.exp(-meso * t), np.exp(-(20.0 + r2p) * t))
                for t in TE], axis=3)
mag = mag + np.random.default_rng(7023).normal(0.0, 2.0, mag.shape)
chi, r2p, mag = (np.asarray(a * (mask[..., None] if a.ndim == 4 else mask), np.float32) for a in (chi, r2p, mag))


def run(work, env):
    engine = os.environ.get("CONTAINER_ENGINE") or shutil.which("podman") or "docker"
    user = ["--userns=keep-id"] if os.path.basename(engine) == "podman" else ["--user", f"{os.getuid()}:{os.getgid()}"]
    os.chmod(work, 0o777)
    envs = ["OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1", *env]
    check = f"echo '{RECON_SHA256}  /opt/qsm-ci/recon.py' | sha256sum -c --quiet"
    subprocess.run([engine, "run", "--rm", "--network", "none", *user, *sum((["-e", e] for e in envs), []),
                    "-v", f"{work}:/work", "-w", "/work", IMAGE, "sh", "-c",
                    f"{check} && python -I /opt/qsm-ci/recon.py in out"], check=True)


outs = []
for name, ne, env in RUNS:
    with tempfile.TemporaryDirectory() as w:
        os.makedirs(f"{w}/in"), os.makedirs(f"{w}/out")
        for nm, a in [("chimap", chi), ("r2prime", r2p), ("mask", mask), ("magnitude", mag[..., :ne])]:
            nib.save(nib.Nifti1Image(a, np.eye(4)), f"{w}/in/{nm}.nii.gz")
        json.dump({"B0": B0, "TE": TE[:ne]}, open(f"{w}/in/params.json", "w"))
        run(w, env)
        ld = lambda f: np.asarray(nib.load(f"{w}/out/{f}.nii.gz").dataobj, np.float32)
        xp, xn = ld("chi-para"), ld("chi-dia")
    print(name, "χ+", float(xp.mean()), "|χ−|", float(xn.mean()))
    outs += [xp, xn]

with open(sys.argv[1], "wb") as f:
    f.write(mask.ravel(order="F").tobytes())
    for a in (chi, r2p, *(mag[..., e] for e in range(len(TE))), *outs):
        f.write(a.ravel(order="F").astype("<f4").tobytes())
