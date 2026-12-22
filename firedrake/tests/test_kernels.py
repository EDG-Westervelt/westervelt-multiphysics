"""What a run cannot check by itself: the fused C kernel of edg_rhs (and rk4_step), u_t (the u-part of the EDG
right-hand side; its gradient drives the drug transport), the one-sided material values on faces, and the cell
bounds of D behind the drug penalty."""
import numpy as np
import pytest
from conftest import rel_diff
from firedrake import (Constant, FacetNormal, Function, FunctionSpace, SpatialCoordinate, UnitCubeMesh,
                       UnitSquareMesh, assemble, conditional, dot, dS, ds, grad, lt)

from wcd.edg import RK4_RADIUS, edg_rhs, edg_rhs_reference, edg_setup, rk4_dt, rk4_step, spectral_radius
from wcd.heat import stokes_einstein
from wcd.manufactured import mms_problem
from wcd.materials import face_values, regime_material
from wcd.mesh import EXT, SRC, TIP, WALL, cube_mesh, disk_mesh, square_mesh
from wcd.source import transducer_2d, transducer_3d
from wcd.transport import cd_setup, set_bounds, side_restrictor, stage_state


def with_ball(mesh, centre, r2):
    """Regime material plus a DG0 ball (a material jump on mesh faces, so the face values are one-sided)."""
    X = SpatialCoordinate(mesh)
    chi = Function(FunctionSpace(mesh, "DG", 0)).interpolate(
        conditional(lt(sum((X[i] - x0) ** 2 for i, x0 in enumerate(centre)), r2), 1.0, 0.0))
    c, alpha = regime_material(mesh)
    return c + 0.05 * chi, alpha + 1e-6 * chi, 0.1 + 0.05 * chi


def tumour_case(q_u):
    """Catheter disk (level 0, triangles) with a DG0 tumour, transducer on the arc."""
    mesh, t = disk_mesh(0), Constant(0.0)
    c, alpha, beta = with_ball(mesh, (0.0, -0.25), 0.09)
    g = transducer_2d(mesh, t, c, 1.0)
    return edg_setup(mesh, q_u, c, alpha, beta, {EXT: (g / (c * c), 0.0, 0.0)}, (WALL, TIP), t)


def cube_case(q_u):
    """Tagged cube N = 3 (tetrahedra) with a DG0 ball, transducer on SRC."""
    mesh, t = cube_mesh(3), Constant(0.0)
    c, alpha, beta = with_ball(mesh, (0.5, 0.5, 0.6), 0.0625)
    g = transducer_3d(mesh, t, c, 1.0, centre=(0.5, 0.5, 0.0), radius=0.3)
    return edg_setup(mesh, q_u, c, alpha, beta, {EXT: None, SRC: (g / (c * c), 0.0, 0.0)}, (WALL, TIP), t)


def mms_case(q_u):
    """Square N = 5 (quadrilaterals) with the manufactured data (continuous material)."""
    mesh, t = square_mesh(5), Constant(0.0)
    P = mms_problem(mesh, q_u - 1, t)
    return edg_setup(mesh, q_u, P.c, P.alpha, P.beta, P.abc, P.walls, t, mms=P.mms)


@pytest.mark.parametrize("case", [mms_case, tumour_case, cube_case])
def test_fused_kernel(case):
    """q_u = 3: edg_rhs (fused kernel) = edg_rhs_reference (UFL + Slate) on a random state at t = 0.37 (boundary
    data on), rk4_step = RK4 written out with the reference right-hand side, and edg_rhs = edg_rhs_reference again
    after theta, tau, lambda_u, lambda_v are set to distinct non-upwind values (read by the face kernel per call)."""
    E = case(3)
    assert E.fv.one_sided == (case is not mms_case)
    rng, t, dt = np.random.default_rng(7), 0.37, 1e-3
    U, V = 0.01 * rng.standard_normal(E.Vu.dim()), 0.1 * rng.standard_normal(E.Vv.dim())
    for x, x_ref in zip(edg_rhs(E, U, V, t), edg_rhs_reference(E, U, V, t)):
        assert rel_diff(x, x_ref) < 1e-12
    k1 = edg_rhs_reference(E, U, V, t)
    k2 = edg_rhs_reference(E, U + dt / 2 * k1[0], V + dt / 2 * k1[1], t + dt / 2)
    k3 = edg_rhs_reference(E, U + dt / 2 * k2[0], V + dt / 2 * k2[1], t + dt / 2)
    k4 = edg_rhs_reference(E, U + dt * k3[0], V + dt * k3[1], t + dt)
    for i, (x, x0) in enumerate(zip(rk4_step(E, U, V, t, dt), (U, V))):
        assert rel_diff(x, x0 + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])) < 1e-12
    for c, val in zip((E.theta, E.tau, E.lam_u, E.lam_v), (0.3, 0.7, 0.6, 1.3)):
        c.assign(val)
    for x, x_ref in zip(edg_rhs(E, U, V, t), edg_rhs_reference(E, U, V, t)):
        assert rel_diff(x, x_ref) < 1e-12


@pytest.mark.parametrize("dim, q_u", [(2, 3), (3, 2)])
def test_ut_consistency(dim, q_u):
    """For polynomials u in P_{q_u}, v in P_{q_v} with the absorbing data of that state (so v* = v on every face):
    u_t = v. With test_fused_kernel (u_t against its reference) this checks the velocity gradient grad(u_t)."""
    mesh = UnitSquareMesh(4, 4, quadrilateral=True) if dim == 2 else UnitCubeMesh(2, 2, 2)
    X = SpatialCoordinate(mesh)
    x, y, z = X[0], X[1], (X[2] if dim == 3 else 0.0)
    ue = 0.01 * (x + 2 * y - z + x * x - x * y + 0.5 * z * z + (x * x * y - y * y * z if q_u >= 3 else 0.0))
    ve = 0.05 * (1 + 0.3 * x - 0.2 * y + 0.1 * z + (0.4 * x * x - 0.1 * x * y + 0.2 * y * z if q_u >= 3 else 0.0))
    n = FacetNormal(mesh)
    data = (dot(grad(ue), n), dot(grad(ve), n), ve)
    c, alpha = regime_material(mesh)
    E = edg_setup(mesh, q_u, c, alpha + 1e-3, 0.1, {b: data for b in range(1, 2 * dim + 1)}, (), Constant(0.0))
    ut, _ = edg_rhs(E, Function(E.Vu).interpolate(ue).dat.data_ro, Function(E.Vv).interpolate(ve).dat.data_ro, 0.0)
    assert rel_diff(ut, Function(E.Vu).interpolate(ve).dat.data_ro) < 1e-13


def test_rk4_dt():
    """Catheter disk level 0, q_u = 2: spectral_radius (Arnoldi) against scipy's eigs on the linear operator; RK4 at
    RK4_RADIUS / rho stays bounded; rk4_dt; edg_rhs refuses a state whose mass weight is below a_floor."""
    from scipy.sparse.linalg import LinearOperator, eigs
    mesh = disk_mesh(0)
    c, alpha = regime_material(mesh)
    L = edg_setup(mesh, 2, c, alpha, 0.0, {EXT: None}, (WALL, TIP), Constant(0.0))
    E = edg_setup(mesh, 2, c, alpha, 0.1, {EXT: None}, (WALL, TIP), Constant(0.0), a_floor=0.9)
    nu, nv = L.Vu.dim(), L.Vv.dim()
    op = LinearOperator((nu + nv,) * 2, dtype=float, matvec=lambda x: np.concatenate(edg_rhs(L, x[:nu], x[nu:], 0.0)))
    rho = float(np.abs(eigs(op, k=4, which="LM", return_eigenvectors=False)).max())
    assert abs(spectral_radius(E) - rho) < 1e-3 * rho
    rng = np.random.default_rng(3)
    U, V, norms = rng.standard_normal(nu), rng.standard_normal(nv), []
    for _ in range(400):
        U, V = rk4_step(L, U, V, 0.0, RK4_RADIUS / rho)
        norms.append(np.linalg.norm(np.concatenate([U, V])))
    assert np.isfinite(norms[-1]) and norms[-1] < 2 * norms[199]
    assert abs(rk4_dt(E) - 0.81 * RK4_RADIUS / rho) < 1e-3 * RK4_RADIUS / rho
    with pytest.raises(RuntimeError, match="a_floor"):
        edg_rhs(E, np.zeros(nu), np.full(nv, 0.6), 0.0)          # weight 1 - 0.2 * 0.6 = 0.88 < 0.9


@pytest.mark.parametrize("dim", [2, 3])
def test_one_sided_values(dim):
    """A coefficient jumping at the mesh plane x = 1/2, given as a conditional of x: on every interior face the
    EDG face values (c^2, alpha) and the transport coefficients (e.g. D0) take the value of each side's own cell."""
    mesh = UnitSquareMesh(4, 4, quadrilateral=True) if dim == 2 else UnitCubeMesh(2, 2, 2)
    x = SpatialCoordinate(mesh)[0]
    jump = conditional(lt(x, 0.5), 1.0, 0.7)
    j0 = Function(FunctionSpace(mesh, "DG", 0)).interpolate(jump)
    fv = face_values(mesh, jump, 1e-4 * jump, Constant(1e-3), 2)
    assert fv.one_sided
    for k, (r, f) in enumerate([("+", j0 ** 2), ("-", j0 ** 2), ("+", 1e-4 * j0), ("-", 1e-4 * j0)]):
        assert float(assemble((fv.data[k]('+') - f(r)) ** 2 * dS)) < 1e-26 * float(assemble(f('+') ** 2 * dS))
    for r in ("+", "-"):
        assert float(assemble((side_restrictor(r, mesh)(jump) - j0(r)) ** 2 * dS)) < 1e-26
    assert float(assemble((side_restrictor(None, mesh)(jump) - j0) ** 2 * ds)) < 1e-26


def test_penalty_bounds():
    """set_bounds (serial): Dbar_K = max_K |D0| (1 + gamma_D (max_K |v|)^2) g(max_K |theta|), the maxima over the
    nodes of the cell (D0 a conditional field with a jump inside the domain, v and theta of both signs)."""
    E = cube_case(3)
    X = SpatialCoordinate(E.mesh)
    D0 = conditional(lt(X[0], 0.5), 0.01, 0.03)
    CD = cd_setup(E, 2, D0, (0.0, 0.0, -0.1), 300.0, 0.02, 0.05, (TIP,), d_theta=stokes_einstein)
    s = stage_state(E, CD.X)
    s.v.interpolate(0.2 * X[0] - 0.1 * X[1] * X[2] - 0.05)
    s.theta.interpolate(3.0 * X[2] - 1.0)
    set_bounds(CD, s)
    nodes = lambda f: f.dat.data_ro[f.function_space().cell_node_map().values]
    d0 = np.abs(nodes(Function(CD.X).interpolate(D0))).max(axis=1)
    vm, tm = np.abs(nodes(s.v)).max(axis=1), np.abs(nodes(s.theta)).max(axis=1)
    want = d0 * (1 + 300.0 * vm ** 2) * np.array([stokes_einstein(float(t)) for t in tm])
    got = s.Dbar.dat.data_ro[s.Dbar.function_space().cell_node_map().values[:, 0]]
    assert rel_diff(got, want) < 1e-12
