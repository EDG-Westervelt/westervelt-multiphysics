"""Serial against 2 and 4 MPI ranks (acceptance (c) of the procedural rewrite): disk2d.py (LEVEL = 2, T = 1.5,
SNAP = 0.25; the ultrasound reaches the tip at about t = 1.1) and cube3d.py (N = 8, T = 0.5), otherwise the
parameters of the scripts (q = (3, 2), ultrasound on, uniform w0).

    source ../../activate_firedrake.sh
    python compare_mpi.py <work folder> > compare_mpi.txt       # about 6 min on 4 cores

The script writes copies of the two scripts with these parameter lines changed into <work folder>/<case>_np<r>/
(r = 1, 2, 4), runs each with mpiexec -n r and WESTERVELT_DATA = <that folder>/data (so every run has its own
checkpoint), and then compares, reading the checkpoints back in serial. History: max over the rows of
|a - b| / max |b| per column. Fields: per field u, v, C and snapshot, the relative difference of the L2 norm and
the largest difference at 40 random points divided by the largest |dof value| of the serial field; the maximum
over the snapshots (and where it occurs) and the value at T.
"""
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from firedrake import PointEvaluator, assemble, dx  # noqa: E402

from wcd.io import checkpoint_mesh, checkpoint_read, checkpoint_times, history_read, params_read  # noqa: E402

WORK = Path(sys.argv[1]).resolve()
CASES = {"disk": ("disk2d.py", {"LEVEL": "2", "T": "1.5", "SNAP": "0.25", "RTOL": "1e-12"}, "disk2d_us_on", 2),
         "cube": ("cube3d.py", {"N": "8", "T": "0.5", "RTOL": "1e-12"}, "cube3d_N8_us_on", 3)}   # RTOL: round-off
RANKS = (1, 2, 4)
COLS = ("mass", "tip_inflow", "C_max", "C_min", "v_max", "weight_min", "D_max")


def script_copy(name, folder, params):
    """A copy of the main script with the parameter lines NAME = ... replaced (as tests/conftest.py)."""
    text = (REPO / name).read_text()
    for key, value in params.items():
        text, count = re.subn(rf"^{re.escape(key)} = .*$", f"{key} = {value}", text, count=1, flags=re.MULTILINE)
        assert count == 1, key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)
    return folder / name


def run(path, ranks):
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1", WESTERVELT_DATA=str(path.parent / "data"))
    mpiexec = shutil.which("mpiexec") or "/opt/homebrew/bin/mpiexec"
    with open(path.parent / "stdout.txt", "w") as out:
        subprocess.run([mpiexec, "-n", str(ranks), sys.executable, str(path)], cwd=path.parent, env=env, stdout=out,
                       stderr=subprocess.STDOUT, check=True)


def points(dim, n=40, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        if dim == 2:
            p = rng.uniform(-0.9, 0.9, 2)
            if p @ p < 0.85 and not (abs(p[0]) < 0.25 and p[1] > 0.05):
                out.append(tuple(p))
        else:
            out.append(tuple(rng.uniform(0.05, 0.95, 3)))
    return out


def fields(ckpt, pts):
    mesh = checkpoint_mesh(ckpt)
    pe = PointEvaluator(mesh, pts, tolerance=1e-10)
    idx, _ = checkpoint_times(ckpt, "C")
    out = []
    for k in idx:
        f, t = checkpoint_read(ckpt, mesh, ["u", "v", "C"], k)
        out.append((t, {n: (math.sqrt(assemble(f[n] * f[n] * dx)), np.asarray(pe.evaluate(f[n])),
                            float(np.abs(f[n].dat.data_ro).max())) for n in ("u", "v", "C")}))
    return out


for case, (script, params, tag, dim) in CASES.items():
    for r in RANKS:
        run(script_copy(script, WORK / f"{case}_np{r}", params), r)

print("# Serial against 2 and 4 MPI ranks: compare_mpi.py (docstring) on the branch simplify")
for case, (script, params, tag, dim) in CASES.items():
    pts = points(dim)
    data = {r: (history_read(WORK / f"{case}_np{r}" / "results" / "demos" / tag / "history.csv"),
                params_read(WORK / f"{case}_np{r}" / "results" / "demos" / tag / "params.txt")) for r in RANKS}
    h1, p1 = data[1]
    F1 = fields(p1["checkpoint"], pts)
    print(f"\n## {case} ({script}, {', '.join(f'{k} = {v}' for k, v in params.items())}): serial run {p1['cells']} "
          f"cells, {len(F1)} snapshots, t = {F1[0][0]}..{F1[-1][0]}")
    for r in RANKS[1:]:
        hr, pr = data[r]
        assert pr["ranks"] == r
        hist = {c: float(np.abs(hr[c] - h1[c]).max() / max(np.abs(h1[c]).max(), 1e-300)) for c in COLS}
        print(f"{r} ranks, history: " + ", ".join(f"{c} {v:.1e}" for c, v in hist.items()))
        Fr = fields(pr["checkpoint"], pts)
        for n in ("u", "v", "C"):
            dn, dp = [], []
            for (t1, a), (tr, b) in zip(F1, Fr):
                assert t1 == tr
                if a[n][0] == 0.0:
                    continue
                dn.append((abs(b[n][0] - a[n][0]) / a[n][0], t1))
                dp.append((np.abs(b[n][1] - a[n][1]).max() / a[n][2], t1))
            mn, mp = max(dn), max(dp)
            print(f"   {n}: norm {mn[0]:.1e} (t = {mn[1]:.2f}), point values {mp[0]:.1e} (t = {mp[1]:.2f}); at T: "
                  f"norm {dn[-1][0]:.1e}, points {dp[-1][0]:.1e}")
        print(f"   wall time: serial {h1['secs'][-1]:.0f} s, {r} ranks {hr['secs'][-1]:.0f} s")
