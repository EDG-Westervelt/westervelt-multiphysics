"""The real-geometry demo: brain3d.py on the coarse mesh brain_h8.msh (q = (2, 1), one period) against stored history
rows and on 2 ranks against serial, plot_brain.py on it with a control, the coupling once the beam has reached the drug,
the drug budget and the SIPG penalty on flat cells (a drug run with 10 times the diffusion, which without
mesh.shape_factor blows up within 15 us), and its pieces: region_field, shape_factor, transducer_surface, the permeability
of darcy_w0."""
import math

import numpy as np
from conftest import rel_diff, run_script, script_copy
from firedrake import (Constant, FacetNormal, Function, FunctionSpace, SpatialCoordinate, VectorFunctionSpace, assemble,
                       conditional, dot, ds, lt)

from wcd.darcy import darcy_w0
from wcd.edg import edg_rhs, edg_setup
from wcd.io import history_read, params_read
from wcd.materials import region_field
from wcd.mesh import BRAIN_MESH, EXT, SRC, TIP, WALL, cube_mesh, load_brain_mesh, shape_factor
from wcd.source import transducer_surface

BRAIN = {"MESH": '"brain_h8.msh"', "Q_U, Q_C": "2, 1", "PERIODS": "1", "SNAP_STEPS": "15", "T_RAMP": "5.0e-6", "MEAN_FROM": "0",
         "RTOL": "1e-12", "TAG": '"test"'}
BRAIN_REF = {"mass": 7.362141974177958e-08, "mass_tumour": 3.191183391877705e-08, 
             "tip_inflow": 0.025880045656714618, "C_max": 0.47698262176479617, "p_max_MPa": 1.6442325142153196, 
             "D_gain_max": 1.0948871649788918, "theta_max": 0.0013332544667282525}  # the history row at T (made as in test_runs.py)


def run_brain(folder, ranks=1, **changes):
    run_script(script_copy("brain3d.py", folder, **dict(BRAIN, **changes)), ranks=ranks)
    out = folder / "results" / "demos" / "brain3d_test"
    return out, history_read(out / "history.csv"), params_read(out / "params.txt")


def test_brain(tmp_path):
    """The serial run against the stored row at T; 2 ranks against it; plot_brain.py on the 2-rank run; v at the window
    is the source amplitude in size, and the drug and the probes ran."""
    (_, h1, p1), (out2, h2, p2) = (run_brain(tmp_path / f"np{n}", n) for n in (1, 2))
    assert (p1["ranks"], p2["ranks"]) == (1, 2) and abs(h1["t_us"][-1] - 10.0) < 1e-9
    for k, ref in BRAIN_REF.items():
        assert abs(h1[k][-1] - ref) <= 1e-9 * abs(ref), (k, h1[k][-1], ref)
    for k in ("mass", "tip_inflow", "C_max", "p_max_MPa", "theta_max"):
        assert rel_diff(h2[k], h1[k]) < 1e-4, (k, rel_diff(h2[k], h1[k]))
    assert 0.1 < h1["p_max_MPa"][-1] < 3.0 and h1["weight_min"].min() > 0.99
    assert rel_diff(h1["mass_grey"] + h1["mass_white"] + h1["mass_tumour"], h1["mass"]) < 1e-12
    assert h1["p_pos_MPa"][-1] >= h1["p_max_MPa"][-1] * 0.9 and h1["energy_J"][-1] > 0.0 and h1["sz_mm"][-1] > 0.0
    assert history_read(out2 / "probes.csv")["t_us"].size == 30
    off, _, _ = run_brain(tmp_path / "off", ULTRASOUND="False", HEAT="False")
    run_script(script_copy("plot_brain.py", tmp_path, N_WIDE="40", N_ZOOM="30"), args=[out2, off])
    for name in ("history.png", "beam.png", "exposure.png", "probes.png", "animation.gif", "coverage.png",
                 "summary.txt"):
        assert (out2 / name).stat().st_size > 100, name
    assert "time to coverage" in (out2 / "summary.txt").read_text()


def test_brain_coupling(tmp_path):
    """Six periods, until the beam has reached the drug (about 42 us), against the control: D(v) lets the tip take in more
    drug and widens the cloud, and the sizes of D/D0 and of the rise show that the laws got their scales."""
    _, on, _ = run_brain(tmp_path / "on", 4, PERIODS="6", T_RAMP="2.0e-5")
    _, off, _ = run_brain(tmp_path / "off", ULTRASOUND="False", HEAT="False", PERIODS="6", T_RAMP="2.0e-5")
    assert on["mass"][-1] > 1.001 * off["mass"][-1], on["mass"][-1] / off["mass"][-1]
    assert 1.3 < on["D_gain_max"].max() < 8.0 and 0.01 < on["theta_max"][-1] < 5.0


def test_brain_drug_only(tmp_path):
    """No ultrasound, no heat, 10 times the diffusion: the concentration stays in range (the penalty on flat cells:
    the rate of the unstable modes without it is proportional to D) and the budget closes."""
    _, h, _ = run_brain(tmp_path, ULTRASOUND="False", HEAT="False", PERIODS="3", D_DRUG="(50.0, 53.3, 46.7)")
    assert h["C_max"].max() < 1.05 and h["C_min"].min() > -0.01, (h["C_max"].max(), h["C_min"].min())
    gap = abs(h["mass"][-1] - h["inflow_sum"][-1] + h["decay_sum"][-1]) / h["mass"][-1]
    assert gap < 1e-5, gap


def test_regions_and_shape():
    """region_field gives each tag its value; the shape factor is 1 on the Kuhn cells of the cube and above 1 on the
    flat cells of the brain mesh."""
    mesh = load_brain_mesh(BRAIN_MESH.replace("brain_tip_in_tumour_tets", "brain_h8"))
    f = region_field(mesh, {1: 1.0, 2: 2.0, 3: 3.0})
    assert sorted(set(np.round(f.dat.data_ro, 12))) == [1.0, 2.0, 3.0]
    assert shape_factor(mesh).dat.data_ro.max() > 1.5
    assert np.all(shape_factor(cube_mesh(4)).dat.data_ro == 1.0)


def test_region_coefficients_jump():
    """c, alpha as DG0 Functions give the same right-hand side as the same jump written with a conditional."""
    mesh = cube_mesh(4)
    z = SpatialCoordinate(mesh)[2]
    P0 = FunctionSpace(mesh, "DG", 0)
    jump = lambda a, b: conditional(lt(z, 0.5), a, b)     # noqa: E731
    cs = [(Function(P0).interpolate(jump(1.0, 1.2)), Function(P0).interpolate(jump(1e-3, 2e-3))),
          (jump(1.0, 1.2), jump(1e-3, 2e-3))]
    rhs = []
    for c, alpha in cs:
        E = edg_setup(mesh, 2, c, alpha, 0.1, {EXT: None, SRC: None}, (WALL, TIP), Constant(0.0))
        rng = np.random.default_rng(1)
        rhs.append(edg_rhs(E, rng.standard_normal(E.u.dat.data_ro.shape), rng.standard_normal(E.v.dat.data_ro.shape), 0.0))
    assert rel_diff(rhs[0][0], rhs[1][0]) < 1e-11 and rel_diff(rhs[0][1], rhs[1][1]) < 1e-11


def test_transducer_surface():
    """The datum at the cell midpoints against its formula: amplitude, flat middle, zero outside the ball, delays."""
    mesh = cube_mesh(8)
    t, centre, focus, R, amp, f = Constant(3.0), (0.5, 0.5, 0.0), (0.5, 0.5, 0.75), 0.3, 0.1, 4.0
    g = transducer_surface(mesh, t, Constant(1.0), 1.0, amp, f, 0.25, focus, centre, R, 1.0)
    P0 = FunctionSpace(mesh, "DG", 0)
    vals = Function(P0).interpolate(g).dat.data_ro
    X = Function(VectorFunctionSpace(mesh, "DG", 0)).interpolate(SpatialCoordinate(mesh)).dat.data_ro
    r4 = (((X - centre) ** 2).sum(axis=1) / R ** 2) ** 2
    chi = np.where(r4 < 1, np.exp(1 - 1 / np.maximum(1 - r4, 1e-14)), 0.0)
    s = 3.0 - (1.0 - np.linalg.norm(X - focus, axis=1))
    assert np.abs(vals - 2 * amp * chi * np.sin(2 * math.pi * f * s)).max() < 1e-12


def test_darcy_permeability():
    """A constant K changes nothing, the inflow is U_tip times the tip area, and a jump in K keeps div w0 = 0 and moves
    the outflow."""
    mesh = cube_mesh(4)
    n = FacetNormal(mesh)
    w_ref = darcy_w0(mesh, U_tip=0.1, degree=1)
    w_two = darcy_w0(mesh, U_tip=0.1, degree=1, K=Constant(2.0))
    assert rel_diff(w_two.dat.data_ro, w_ref.dat.data_ro) < 1e-10
    area = float(assemble(Constant(1.0) * ds(TIP, domain=mesh)))
    assert abs(float(assemble(dot(w_ref, n) * ds(TIP))) + 0.1 * area) < 1e-12
    z = SpatialCoordinate(mesh)[2]
    K = Function(FunctionSpace(mesh, "DG", 0)).interpolate(conditional(lt(z, 0.5), 0.1, 1.0))
    w_jump = darcy_w0(mesh, U_tip=0.1, degree=1, K=K)
    assert abs(float(assemble(dot(w_jump, n) * ds))) < 1e-12
    bottom = conditional(lt(z, 0.25), 1.0, 0.0)           # the flow avoids the less permeable half (K, not 1/K)
    assert float(assemble(bottom * dot(w_jump, n) * ds)) < 0.5 * float(assemble(bottom * dot(w_ref, n) * ds))
