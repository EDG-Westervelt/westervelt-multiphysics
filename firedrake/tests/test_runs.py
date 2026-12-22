"""The main scripts end to end on small meshes: disk2d.py and cube3d.py serially against stored history rows
(made by this code on macOS arm64, Firedrake 2026.4.3, PETSc 3.25.5, with the local penalty of 2026-11-02 and
RTOL = 1e-12; the tolerance 1e-9 allows for summation order and solver round-off, not for a change of the scheme) and on 2 MPI ranks against the serial run, the
overwrite guard, plot_run.py on a 2-rank run, mms.py on two meshes (the rates of the coupled scheme), and the
optional heat equation and radiation-force drifts: in the forms but without effect (the stored row again), in
mms.py (their rates) and in the figures of plot_run.py (the rise)."""
import math

import numpy as np
from conftest import rel_diff, run_script, script_copy
from firedrake import PointEvaluator, assemble, dx
from PIL import Image

from wcd.io import check_overwrite, checkpoint_mesh, checkpoint_read, checkpoint_times, history_read, params_read

# disk2d.py: catheter disk level 0, q = (2, 1), T = 1.5 (the ultrasound reaches the tip at about t = 1.1), M = 9
# (edg.rk4_dt; M > 3, so that a wrong Radau stage time shows)
DISK = {"LEVEL": "0", "Q_U, Q_C": "2, 1", "T": "1.5", "SNAP": "0.25", "PER_PERIOD": "2", "RTOL": "1e-12"}
DISK_REF = {"mass": 0.08580663529900057, "tip_inflow": 0.05065103789155481, "C_max": 0.9635121589218859,
            "v_max": 0.08795927893550001, "D_max": 0.016605252126279644}      # the history row at t = 1.5
# cube3d.py: N = 3, q = (2, 1), T = 0.2
CUBE = {"N": "3", "Q_U, Q_C": "2, 1", "T": "0.2", "SNAP": "0.05", "RTOL": "1e-12"}
CUBE_REF = {"mass": 0.0396030386022252, "tip_inflow": 0.3154975428357851, "C_max": 0.7736110251634993,
            "v_max": 0.0055393180347882475, "D_max": 0.25076710110726325}     # the history row at t = 0.2 (M = 3)
LOWER = {"errC": 1.8, "errCx": 0.9, "errCj": 0.8, "erru": 2.7, "errv": 1.8, "errux": 1.8, "errE": 1.8}
LOWER_HEAT = {"errC": 1.8, "errCx": 0.9, "errT": 1.8, "errTx": 0.9}


def run_case(script, params, folder, ranks):
    """Run a copy of the script in `folder` on `ranks` ranks; returns (run folder, history, params.txt)."""
    run_script(script_copy(script, folder, **params), ranks=ranks)
    out = next((folder / "results" / "demos").iterdir())
    return out, history_read(out / "history.csv"), params_read(out / "params.txt")


def end_fields(ckpt):
    """(t, ||u||, ||v||, ||C||, C at 12 points) of the last snapshot of a 2D checkpoint, read back in serial."""
    mesh = checkpoint_mesh(ckpt)
    f, t = checkpoint_read(ckpt, mesh, ["u", "v", "C"], checkpoint_times(ckpt, "C")[0][-1])
    return (t, [math.sqrt(assemble(g * g * dx)) for g in (f["u"], f["v"], f["C"])],
            np.asarray(PointEvaluator(mesh, [(0.05 * k - 0.3, -0.1 - 0.05 * k) for k in range(12)],
                                      tolerance=1e-10).evaluate(f["C"])))


def test_disk2d(tmp_path):
    """disk2d.py: the serial run against the stored row at T; a second start refuses to replace it; the 2-rank run
    against the serial one to round-off (history; fields at T read back in serial); plot_run.py on the 2-rank run."""
    (_, h1, p1), (out2, h2, p2) = (run_case("disk2d.py", DISK, tmp_path / f"np{n}", n) for n in (1, 2))
    assert (p1["ranks"], p2["ranks"]) == (1, 2) and abs(h1["t"][-1] - 1.5) < 1e-12
    for k, ref in DISK_REF.items():
        assert abs(h1[k][-1] - ref) <= 1e-9 * abs(ref), (k, h1[k][-1], ref)
    again = run_script(tmp_path / "np1" / "disk2d.py", check=False)
    assert again.returncode != 0 and "FileExistsError" in again.stderr
    check_overwrite([out2], True)                                         # OVERWRITE = True lets it through
    for k in ("mass", "tip_inflow", "C_max", "C_min", "v_max", "weight_min", "D_max"):
        assert rel_diff(h2[k], h1[k]) < 1e-9, (k, rel_diff(h2[k], h1[k]))
    (t1, n1, c1), (t2, n2, c2) = end_fields(p1["checkpoint"]), end_fields(p2["checkpoint"])
    assert t1 == t2 == 1.5 and rel_diff(n2, n1) < 1e-10 and rel_diff(c2, c1) < 1e-9
    run_script(script_copy("plot_run.py", tmp_path), args=[out2])
    for name in ("history.png", "snapshots.png", "animation.gif"):
        assert (out2 / name).stat().st_size > 1000, name


def test_cube3d(tmp_path):
    """cube3d.py: the serial run against the stored row at T; the 2-rank run against it to 1e-4 (the tetrahedral
    rules are not symmetric under the vertex renumbering of a partition: about 1e-6; a wrong assembly is larger)."""
    (_, h1, p1), (_, h2, p2) = (run_case("cube3d.py", CUBE, tmp_path / f"np{n}", n) for n in (1, 2))
    assert (p1["ranks"], p2["ranks"]) == (1, 2) and abs(h1["t"][-1] - 0.2) < 1e-12
    for k, ref in CUBE_REF.items():
        assert abs(h1[k][-1] - ref) <= 1e-9 * abs(ref), (k, h1[k][-1], ref)
        assert rel_diff(h2[k], h1[k]) < 1e-4, (k, rel_diff(h2[k], h1[k]))


def test_mms_rates(tmp_path):
    """mms.py, square, q = (2, 1), N = 8, 16, T = 0.2: the rates log2(e_8 / e_16) of the seven errors against
    the orders 2, 1, 1, 3, 2, 2, 2 (LOWER leaves room for these pre-asymptotic meshes), and in rates.md."""
    run_script(script_copy("mms.py", tmp_path, NS="[8, 16]", TAG='"test"'))
    e = history_read(tmp_path / "results" / "mms" / "test" / "errors.csv")
    assert list(e["N"]) == [8, 16]
    ls = (tmp_path / "results" / "mms" / "test" / "rates.md").read_text().splitlines()[-1].split("|")[2:-1]
    for (k, low), r in zip(LOWER.items(), ls):
        assert low < math.log2(e[k][0] / e[k][1]) and abs(math.log2(e[k][0] / e[k][1]) - float(r)) < 0.006, (k, r)


def test_options_without_effect(tmp_path):
    """disk2d.py with HEAT = True but RHO = 0 (no heat source: the rise stays 0 and D(0)/D(theta_a) = 1 exactly)
    and K_R = K_G = Constant(0.0) (fields, so that the drift terms are in the forms): the stored row of
    test_disk2d (the heat solve and the drift terms run and change nothing)."""
    _, h, _ = run_case("disk2d.py", dict(DISK, HEAT="True", RHO="0.0", K_R="Constant(0.0)", K_G="Constant(0.0)"),
                       tmp_path, 1)
    assert float(np.max(h["theta_max"])) == 0.0
    for k, ref in DISK_REF.items():
        assert abs(h[k][-1] - ref) <= 1e-9 * abs(ref), (k, h[k][-1], ref)


def test_heat_figures(tmp_path):
    """plot_run.py on runs with a real rise: the rise column and the hottest-point mark in 2D and 3D (the cube with
    CONST_MATERIAL). The mark must show in the last third of the snapshot figure, the rise column."""
    for script, params, names in (("disk2d.py", DISK, ("snapshots.png", "animation.gif")),
                                  ("cube3d.py", dict(CUBE, CONST_MATERIAL="(1.0, 1e-6)"),
                                   ("snapshots_x.png", "snapshots_z.png", "animation_3d.gif"))):
        folder = tmp_path / script.removesuffix(".py")
        out, h, _ = run_case(script, dict(params, HEAT="True"), folder, 1)
        assert float(np.max(h["theta_max"])) > 0.0
        run_script(script_copy("plot_run.py", folder), args=[out])
        for name in names:
            assert (out / name).stat().st_size > 1000, name
        rgb = np.asarray(Image.open(out / names[0]).convert("RGB"), dtype=int)
        cyan = np.abs(rgb - (0x22, 0xD3, 0xEE)).max(axis=2) < 30
        assert cyan[:, 2 * rgb.shape[1] // 3:].sum() > 0, names[0]


def test_mms_heat_radiation_rates(tmp_path):
    """mms.py, square, q = (2, 1), N = 8, 16, with the manufactured heat equation, D(theta) and both
    radiation-force drifts (K_R, K_G) on: the rates of the drug and temperature errors against 2, 1, 2, 1."""
    run_script(script_copy("mms.py", tmp_path, NS="[8, 16]", TAG='"test"', HEAT="True", **{"K_R, K_G": "0.002, 2e-4"}))
    e = history_read(tmp_path / "results" / "mms" / "test" / "errors.csv")
    for k, low in LOWER_HEAT.items():
        assert low < math.log2(e[k][0] / e[k][1]), (k, math.log2(e[k][0] / e[k][1]))
