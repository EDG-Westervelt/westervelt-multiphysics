"""The two-way switch (FEEDBACK of the scripts): c, alpha, beta = materials.thermal(value, slope, rise) with a copy
of the temperature rise, edg_setup(..., varying=(rise,)), and the copy assigned and edg_refresh called at the start
of every drug step. Checked: the refreshed kernel data equal those of a fresh setup at the new rise and the UFL
reference; at rise 0 the two-way scheme is the one-way one (2D and 3D); the RK4 step over a range of rises; the
sign guards; and a coupled run on the unit square (acoustics driven by the manufactured boundary data, manufactured
heat and drug data): slope 0 reproduces the one-way run, and the change made by the feedback is linear in the
slopes for small slopes."""
import numpy as np
import pytest
from conftest import rel_diff
from firedrake import Constant, Function, FunctionSpace, SpatialCoordinate, cos, sin

from wcd.edg import edg_refresh, edg_rhs, edg_rhs_reference, edg_setup, rk4_dt, rk4_step
from wcd.heat import heat_setup, heat_solver, set_theta
from wcd.manufactured import mms_problem, mms_time_steps
from wcd.materials import thermal
from wcd.mesh import cube_mesh, dg_family, square_mesh
from wcd.transport import RADAU_C, cd_setup, cd_solver, free_solver, radau_update, set_stage, solve_stage, stage_state

SLOPES = (0.01, -0.05, 0.05)          # relative change of c, alpha, beta per unit rise (large, so the effect shows)


def rise_field(mesh, q, k):
    """A DG_q rise of size about 1-3 (k changes the pattern)."""
    X = SpatialCoordinate(mesh)
    e = 2.0 + sin(k * X[0] + 0.3) * cos((k + 1) * X[1])
    if mesh.geometric_dimension == 3:
        e = e + 0.5 * cos(k * X[2])
    return Function(FunctionSpace(mesh, dg_family(mesh), q), name="theta").interpolate(e)


def acoustics(mesh, q_u, theta, slopes=SLOPES, a_floor=0.0):
    """The EDG struct with the manufactured material and boundary data (no volume forcing) and coefficients that
    follow theta (theta None: the one-way struct of the same material)."""
    t = Constant(0.0)
    P = mms_problem(mesh, q_u - 1, t, alpha=1e-3)
    if theta is None:
        return edg_setup(mesh, q_u, P.c, P.alpha, P.beta, P.abc, P.walls, t, a_floor=a_floor)
    s_c, s_a, s_b = slopes
    c, alpha, beta = thermal(P.c, s_c, theta), thermal(P.alpha, s_a, theta), thermal(P.beta, s_b, theta)
    return edg_setup(mesh, q_u, c, alpha, beta, P.abc, P.walls, t, a_floor=a_floor, varying=(theta,))


@pytest.mark.parametrize("dim", [2, 3])
def test_refresh_equals_setup(dim):
    """After theta changes, edg_refresh gives the right-hand side of a fresh setup at the new theta and of the UFL
    reference. Before the refresh only the exterior facet form (UFL, assembled per call) follows theta, the cached
    kernel data do not: the refresh changes the result."""
    mesh, q_u = (square_mesh(4), 3) if dim == 2 else (cube_mesh(2), 2)
    theta = rise_field(mesh, q_u - 1, 1.0)
    E = acoustics(mesh, q_u, theta)
    assert E.fv.one_sided
    rng, t = np.random.default_rng(3), 0.21
    U, V = 0.01 * rng.standard_normal(E.Vu.dim()), 0.1 * rng.standard_normal(E.Vv.dim())
    old = edg_rhs(E, U, V, t)
    theta.assign(rise_field(mesh, q_u - 1, 2.5))
    stale = edg_rhs(E, U, V, t)
    edg_refresh(E)
    new = edg_rhs(E, U, V, t)
    fresh = edg_rhs(acoustics(mesh, q_u, rise_field(mesh, q_u - 1, 2.5)), U, V, t)
    ref = edg_rhs_reference(E, U, V, t)
    for x, x_old, x_stale, x_fresh, x_ref in zip(new, old, stale, fresh, ref):
        assert rel_diff(x, x_fresh) < 1e-13
        assert rel_diff(x, x_ref) < 1e-12
        assert rel_diff(x, x_stale) > 1e-4 and rel_diff(x, x_old) > 1e-4


@pytest.mark.parametrize("dim", [2, 3])
def test_zero_rise_is_one_way(dim):
    """At rise 0 the two-way struct (one-sided faces from the restrictions of the continuous material) has the
    right-hand side of the one-way struct, on quadrilaterals and on tetrahedra."""
    mesh, q_u = (square_mesh(4), 3) if dim == 2 else (cube_mesh(3), 3)
    theta = Function(FunctionSpace(mesh, dg_family(mesh), q_u - 1), name="theta")
    E1, E2 = acoustics(mesh, q_u, None), acoustics(mesh, q_u, theta)
    assert not E1.fv.one_sided and E2.fv.one_sided and E2.fv.data is None
    rng, t = np.random.default_rng(5), 0.29
    U, V = 0.01 * rng.standard_normal(E1.Vu.dim()), 0.1 * rng.standard_normal(E1.Vv.dim())
    for x1, x2 in zip(edg_rhs(E1, U, V, t), edg_rhs(E2, U, V, t)):
        assert rel_diff(x2, x1) < 1e-12


def test_rk4_dt_over_rises():
    """rk4_dt(E, rise, rise_max) = the smaller step of the constant rises 0 and rise_max; theta is restored."""
    mesh = square_mesh(4)
    theta = rise_field(mesh, 1, 1.0)
    keep = theta.dat.data_ro.copy()
    E = acoustics(mesh, 2, theta, a_floor=0.9)
    dt = rk4_dt(E, rise=theta, rise_max=8.0)
    assert np.array_equal(theta.dat.data_ro, keep)
    steps = []
    for value in (0.0, 8.0):
        theta.assign(value)
        steps.append(rk4_dt(E))
    assert dt == min(steps) and steps[0] != steps[1]


@pytest.mark.parametrize("slopes, name", [(SLOPES, "alpha"), ((-0.05, 0.0, 0.0), "c")])
def test_refresh_guard(slopes, name):
    """A rise that makes alpha or c negative (1 - 0.05 * 30 < 0) stops the run at the refresh."""
    mesh = square_mesh(4)
    theta = rise_field(mesh, 1, 1.0)
    E = acoustics(mesh, 2, theta, slopes=slopes)
    theta.assign(30.0)
    with pytest.raises(RuntimeError, match=f"^{name} has the value"):
        edg_refresh(E)


def square_run(slopes, N=6, q=(2, 1), T=0.12, M=6):
    """Coupled run on the unit square: acoustics driven by the manufactured boundary data (no volume forcing),
    manufactured heat and drug data, the loop of mms.py; slopes None: one-way (the material as it is), else as
    the scripts: c, alpha, beta = thermal(., slope, rise_ac) with rise_ac = theta assigned and edg_refresh called at
    the start of every step. Returns U, V, C, theta."""
    q_u, q_C = q
    mesh, t = square_mesh(N), Constant(0.0)
    P = mms_problem(mesh, q_C, t, alpha=1e-3, heat=True)
    rise_ac = Function(FunctionSpace(mesh, dg_family(mesh), q_C), name="rise_acoustics")
    c, alpha, beta = P.c, P.alpha, P.beta
    if slopes is not None:
        s_c, s_a, s_b = slopes
        c, alpha, beta = thermal(c, s_c, rise_ac), thermal(alpha, s_a, rise_ac), thermal(beta, s_b, rise_ac)
    E = edg_setup(mesh, q_u, c, alpha, beta, P.abc, P.walls, t, varying=() if slopes is None else (rise_ac,))
    CD = cd_setup(E, q_C, P.D0, P.w0, P.gamma_D, P.k_w, P.k_C, P.tip_ids, C_in=P.C_in, f=P.f,
                  flux_data=P.flux_data, d_theta=P.d_theta)
    Ph = P.heat
    H = heat_setup(E, q_C, Ph.rho_cp, Ph.kappa, Ph.perf, Ph.q_fac, Ph.dirichlet_ids, g_D=Ph.g_D, f=Ph.f,
                   flux_data=Ph.flux_data)
    n_steps, dt_a = mms_time_steps(N, q_u, 1e-3, T=T, M=M)
    dt = M * dt_a
    stage_steps = [round(M * c_i) for c_i in RADAU_C]
    U, V = np.zeros_like(E.u.dat.data_ro), np.zeros_like(E.v.dat.data_ro)
    C = Function(CD.X, name="C").project(P.C_exact(Constant(0.0)))
    theta = Function(H.X, name="theta").project(P.theta_exact(Constant(0.0)))
    stages = [stage_state(E, H.X) for _ in RADAU_C]
    S, SH = cd_solver(CD, C, dt, stages), heat_solver(H, theta, dt, stages)
    for n in range(n_steps):
        t_n, j = n * dt, 0
        rise_ac.assign(theta)
        edg_refresh(E)                                    # nothing without varying Functions
        for i, m in enumerate(stage_steps):
            while j < m:
                U, V = rk4_step(E, U, V, t_n + j * dt_a, dt_a)
                j += 1
            set_stage(E, stages[i], U, V, t_n + m * dt_a)
        Yh = solve_stage(SH)
        set_theta(stages, theta, Yh, dt)
        theta.dat.data_wo[:] = radau_update(theta.dat.data_ro, Yh, dt)
        Y = solve_stage(S)
        C.dat.data_wo[:] = radau_update(C.dat.data_ro, Y, dt)
    out = (U, V, C.dat.data_ro.copy(), theta.dat.data_ro.copy())
    free_solver(S)
    free_solver(SH)
    return out


def test_square_two_way():
    """Slope 0 reproduces the one-way run to round-off; the feedback changes u, v, C and theta, and the change at
    slopes 2 s is twice that at s up to a term of second order in s. Measured (2026-11-11, N = 6, rises 2-4):
    slope-0 difference 3e-16, change 9e-4 (u), 1e-3 (v), 3e-4 (C), 9e-8 (theta: it sees the feedback only through
    v^2 in the small fixed source q_fac v^2), second-order part 0.3-1.5 % of the change."""
    one_way = square_run(None)
    zero = square_run((0.0, 0.0, 0.0))
    small = square_run(tuple(0.1 * s for s in SLOPES))
    double = square_run(tuple(0.2 * s for s in SLOPES))
    for k, (a, b, c, d, least) in enumerate(zip(one_way, zero, small, double, (1e-4, 1e-4, 3e-5, 1e-8))):
        assert rel_diff(b, a) < 1e-12
        d1, d2 = c - a, d - a
        size = float(np.abs(d1).max() / np.abs(a).max())
        assert size > least, f"field {k}: the feedback has no visible effect ({size:.2e})"
        assert float(np.abs(d2 - 2 * d1).max() / np.abs(d1).max()) < 0.05, f"field {k}: not linear in the slopes"
