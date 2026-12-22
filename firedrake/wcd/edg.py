"""EDG scheme for the Westervelt equation (port of an earlier Julia implementation): setup, right-hand side,
classical RK4.

Unknowns u_h in DG_{q_u} (DQ on quadrilaterals), v_h = d_t u_h in DG_{q_v}, q_v = q_u - 1. Upwind flux
(theta = tau = lambda_u = lambda_v = 1), element 1 of a face from mesh.side_rule:
    v*  = theta v_1 + (1 - theta) v_2 - tau (c^2 [[grad u]] + alpha [[grad v]])
    F*  = (1 - theta)(c^2 grad u_1 + alpha grad v_1) + theta (c^2 grad u_2 + alpha grad v_2)
          - (c^2 lambda_u + alpha lambda_v) [[v]],
with one value of c^2, alpha per face point; where c or alpha jumps (materials.face_values) every cell
uses its own one-sided values, the penalty 1/2 (c^2_1 + c^2_2) lambda_u + 1/2 (alpha_1 + alpha_2) lambda_v.
v-equation: (M(v) v_t, phi) = -(c^2 grad u + alpha grad v, grad phi) + face terms (+ forcing), with
M(v) = 1 - 2 beta v (quadrature with q_high points per direction);
u-equation: (c^2 grad psi, grad u_t)_K = (c^2 grad psi, grad v)_K + sum_F <c^2 d_n psi, v* - v>_F,
mean(u_t) = mean(v) per cell.
Absorbing boundary (paper eq. (1.1b)): rho = eta (c^2 grad u + alpha grad v).n + gamma c sqrt(1 - 2 beta v) v,
gamma = 1/sqrt(2), eta = sqrt(1 - gamma^2), with data (gu, gv, g_v) entering rho_ex likewise. Rigid walls:
zero total normal flux, v* = v - (kappa/c)(c^2 grad u + alpha grad v).n with kappa = 1/2.

edg_rhs evaluates the right-hand side with the fused kernel of fused.py (four kernels per call: the cell and the
exterior facet forms, a hand-written interior facet kernel, the cell kernel with an element-local Chebyshev mass
solve); edg_rhs_reference with the plain UFL forms (assembly, Slate), for tests. The time of the data is the
Constant t given to edg_setup; edg_rhs assigns it. The material is read once at setup (c and alpha must not
depend on t). Two-way coupling: coefficients that depend on Functions changing during a run (the temperature
rise, materials.thermal) are declared with edg_setup(..., varying=(rise,)); after every change of those
Functions edg_refresh(E) reads the coefficients again (face values, quadrature values, the element inverses of
the u-equation). The faces then always carry one-sided values: the trace data of face_values where the material
jumps, else the restrictions of the coefficients (face_coefficients), which at rise 0 are the one-way point values.
Without varying Functions nothing of this enters and the scheme is the one-way one.

RK4 step (rk4_dt): safety * a_floor * RK4_RADIUS / rho, rho the spectral radius of the linear EDG operator
(beta = 0, homogeneous boundary data) on the mesh, spaces and material of E, from m Arnoldi steps. RK4_RADIUS is
the radius of the largest left half-disk in the stability region of classical RK4, so the bound holds whatever
the direction of the eigenvalues. The nonlinear weight a = 1 - 2 beta v_h scales the stiff eigenvalues by at most
1/a; edg_rhs raises when a < a_floor at a quadrature point (edg_setup), so the step stays valid along a run.
acoustic_dt is the older a-priori rule h_min/(10 c q_u^2), 4-6 times below the RK4 limit on the disk and cube
(notes 2026-10-27); mms.py keeps it so that the time error stays below the spatial error of its finest meshes.
"""
import math
from types import SimpleNamespace

import numpy as np
import ufl
from firedrake import (Constant, FacetNormal, Function, FunctionSpace, TestFunction, TestFunctions,
                       TrialFunction, TrialFunctions, VectorFunctionSpace, assemble, conditional, cos, div, dot,
                       dS, ds, dx, grad, inner, le, sin, sqrt)
from firedrake.slate import AssembledVector, Tensor
from mpi4py import MPI
from ufl.algorithms import expand_derivatives
from ufl.algorithms.analysis import extract_type

from .materials import as_coefficient, face_values
from .mesh import boundary_ids, dg_family, side1, side2, side_rule

# |R(z)| <= 1 for every z with Re z <= 0, |z| <= RK4_RADIUS, R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24 (the boundary
# of the stability region is nearest to 0 at arg z of about 122.6 degrees; 2.785 on the negative real axis)
RK4_RADIUS = 2.6156


def term(integrand, measure):
    """integrand * measure, or None if the integrand is the UFL Zero."""
    return None if isinstance(integrand, ufl.constantvalue.Zero) else integrand * measure


def total(*terms):
    live = [t for t in terms if t is not None]
    out = live[0]
    for t in live[1:]:
        out = out + t
    return out


def _is_zero(x):
    return (isinstance(x, (int, float)) and x == 0) or isinstance(x, ufl.constantvalue.Zero)


def face_coefficients(E):
    """(c^2 +, c^2 -, alpha +, alpha -) on the interior faces seen from the '+' and the '-' cell (one-sided faces
    only): the trace data of materials.face_values where the material jumps, else (two-way coupling with a
    continuous material) the restrictions of the coefficients themselves, exact for the jumps of a DG rise and
    equal to the one-way point values at rise 0."""
    if E.fv.data is not None:
        return tuple(E.fv.data[k]('+') for k in range(4))
    return E.c2('+'), E.c2('-'), E.alpha('+'), E.alpha('-')


def interior_vstar(E, u, v):
    """v* on the interior faces at the acoustic state (u, v) (the expression of the scheme)."""
    n, one, fv = E.n, E.one, E.fv
    if not fv.one_sided:
        c2f, alf = E.c2('+'), E.alpha('+')
        jg_u = dot(grad(u)('+'), n('+')) + dot(grad(u)('-'), n('-'))      # [[grad u]]
        jg_v = dot(grad(v)('+'), n('+')) + dot(grad(v)('-'), n('-'))      # [[grad v]]
        return E.theta * side1(one, v) + (1 - E.theta) * side2(one, v) - E.tau * (c2f * jg_u + alf * jg_v)
    cp, cm, ap, am = face_coefficients(E)
    J = (cp * dot(grad(u)('+'), n('+')) + cm * dot(grad(u)('-'), n('-'))
         + ap * dot(grad(v)('+'), n('+')) + am * dot(grad(v)('-'), n('-')))   # [[c^2 grad u]] + [[alpha grad v]]
    return E.theta * side1(one, v) + (1 - E.theta) * side2(one, v) - E.tau * J


def wall_rho(E, u, v):
    """rho = (c^2 grad u + alpha grad v).n on the rigid walls; v* = v - (kappa/c) rho there."""
    return E.c2 * dot(grad(u), E.n) + E.alpha * dot(grad(v), E.n)


def edg_setup(mesh, q_u, c, alpha, beta, abc, walls, t, mms=None, a_floor=0.0, varying=()):
    """Spaces, forms and kernel data of the EDG scheme (a struct E).

    c, alpha, beta: coefficients (materials.as_coefficient); abc: {boundary id: None (homogeneous) or
    (gu, gv, g_v)}: absorbing boundaries with data entering rho_ex = eta (c^2 gu + alpha gv) + gamma c
    sqrt(1 - 2 beta g_v) g_v; walls: ids of the rigid walls; t: the Constant time of the data; mms: None or
    (omega, Phi): the manufactured forcing of u = cos(omega t) Phi in the shifted variable u - Phi;
    a_floor: edg_rhs raises if the mass weight 1 - 2 beta v_h drops below it at a quadrature point (the step of
    rk4_dt assumes a >= a_floor; 0: only positivity is checked); varying: the Functions the coefficients depend
    on that change during the run (module docstring; call edg_refresh(E) after every change).
    Every exterior facet must carry an id, and every exterior id must be in exactly one of abc, walls (a
    facet without a condition would act as a wall with kappa = 0, an id in both would get both sets of terms)."""
    from .fused import fused_setup
    ext, a, w = set(boundary_ids(mesh)), set(abc), set(walls)
    area = assemble(Constant(1.0) * ds(domain=mesh))
    untagged = area - sum(assemble(Constant(1.0) * ds(b, domain=mesh)) for b in ext)
    if ext != a | w or a & w or abs(untagged) > 1e-10 * area:
        raise ValueError(f"every exterior facet needs an id (untagged measure {untagged:.3g}), and each exterior id "
                         f"{sorted(ext)} must be in exactly one of abc {sorted(a)}, walls {sorted(w)}")
    q_v = q_u - 1
    q_high = max(math.ceil(3 * q_v / 2) + 1, q_u + 1)
    if not 0.0 <= a_floor < 1.0:
        raise ValueError(f"a_floor must lie in [0, 1), not {a_floor}")
    E = SimpleNamespace(mesh=mesh, q_u=q_u, q_v=q_v, d_std=2 * q_u + 1, d_hi=2 * q_high - 1, t=t,
                        abc=dict(abc), walls=tuple(walls), mms=mms, a_floor=float(a_floor), varying=tuple(varying))
    fam = dg_family(mesh)
    E.Vu, E.Vv = FunctionSpace(mesh, fam, q_u), FunctionSpace(mesh, fam, q_v)
    E.W = E.Vu * FunctionSpace(mesh, fam, 0)
    E.u, E.v = Function(E.Vu, name="u"), Function(E.Vv, name="v")
    E.c, E.alpha, E.beta = (as_coefficient(x) for x in (c, alpha, beta))
    E.c2 = E.c * E.c
    coefficients = set(extract_type(E.c + E.alpha + E.beta, ufl.coefficient.Coefficient))
    if any(f not in coefficients for f in E.varying):
        raise ValueError("every Function in varying must enter c, alpha or beta")
    if E.varying and mms is not None:
        raise ValueError("the manufactured forcing is assembled once at setup: no varying coefficients with mms")
    E.theta, E.tau, E.lam_u, E.lam_v = (Constant(1.0) for _ in range(4))      # upwind
    gamma = 1.0 / math.sqrt(2.0)
    E.gamma, E.eta, E.kb = Constant(gamma), Constant(math.sqrt(1.0 - gamma ** 2)), Constant(2.0)
    E.kappa = Constant(0.5)
    E.n, E.one = FacetNormal(mesh), side_rule(mesh)
    E.fv = face_values(mesh, E.c, E.alpha, E.beta, q_u)
    if E.varying and not E.fv.one_sided:         # continuous material: one-sided faces from the restrictions
        E.fv = SimpleNamespace(one_sided=True, data=None)
    _forms(E)
    E.fused = fused_setup(E)
    return E


def edg_refresh(E):
    """Read the coefficients again after a change of the Functions in E.varying (edg_setup): the one-sided face
    values of a jumping material (into E.fv.data, which the forms read; a continuous material is read through its
    restrictions, face_coefficients), then the kernel data of the fused right-hand side; raises if c <= 0 or
    alpha < 0 at a quadrature point. Does nothing without varying Functions. The UFL forms (exterior faces, the
    drug traces) read the varying Functions directly, so a script changes them only where the acoustics, the heat
    source and the drug traces should all see the new values (the scripts: a copy of the rise, assigned and
    refreshed at the start of every drug step)."""
    if not E.varying:
        return
    from .fused import fused_refresh
    if E.fv.data is not None:
        face_values(E.mesh, E.c, E.alpha, E.beta, E.q_u, one_sided=True, out=E.fv.data)
    fused_refresh(E)


def _forms(E):
    """The UFL forms of the scheme (module docstring) into E: Lv_terms, Lu_terms (named terms), L_v, L_u,
    a_mass, a_u, face_check (positivity of the boundary weight), force_parts (manufactured forcing)."""
    u, v, n, one, fv = E.u, E.v, E.n, E.one, E.fv
    c, c2, alpha, beta = E.c, E.c2, E.alpha, E.beta
    theta, lam_u, lam_v = E.theta, E.lam_u, E.lam_v
    d_std, d_hi = E.d_std, E.d_hi
    phi = TestFunction(E.Vv)
    psi, mu = TestFunctions(E.W)
    E.phi = phi

    # manufactured forcing: u = cos(w t) Phi in the shifted variables, a combination of four fixed parts
    #   f = -w^2 ct Phi - 2 w^3 st ct beta Phi^2 + (1 - ct) Cdiv + w st Ddiv
    forcing, E.force_parts = None, None
    if E.mms is not None:
        omega, Phi = E.mms
        ct, st = cos(omega * E.t), sin(omega * E.t)
        Cdiv, Ddiv = div(c2 * grad(Phi)), div(alpha * grad(Phi))
        v_ex, vt_ex = -omega * st * Phi, -omega ** 2 * ct * Phi
        forcing = (1 - 2 * beta * v_ex) * vt_ex - ct * Cdiv + omega * st * Ddiv + Cdiv
        E.force_parts = [term(expand_derivatives(e) * phi, dx(degree=d_hi)) for e in (Phi, beta * Phi ** 2, Cdiv, Ddiv)]

    # interior faces
    E.v_star = v_star = interior_vstar(E, u, v)
    jv = v('+') * n('+') + v('-') * n('-')                             # [[v]]
    if not fv.one_sided:
        c2f, alf = c2('+'), alpha('+')
        gu_avg = (1 - theta) * side1(one, grad(u)) + theta * side2(one, grad(u))
        gv_avg = (1 - theta) * side1(one, grad(v)) + theta * side2(one, grad(v))
        F_star = c2f * gu_avg + alf * gv_avg - (c2f * lam_u + alf * lam_v) * jv
        dS_dv = alf * (dot(grad(phi)('+'), n('+')) * (v_star - v('+')) + dot(grad(phi)('-'), n('-')) * (v_star - v('-')))
        dS_u = c2f * (dot(grad(psi)('+'), n('+')) * (v_star - v('+')) + dot(grad(psi)('-'), n('-')) * (v_star - v('-')))
    else:
        cp, cm, ap, am = face_coefficients(E)
        c2_1, c2_2 = conditional(one, cp, cm), conditional(one, cm, cp)
        al_1, al_2 = conditional(one, ap, am), conditional(one, am, ap)
        G1 = c2_1 * side1(one, grad(u)) + al_1 * side1(one, grad(v))
        G2 = c2_2 * side2(one, grad(u)) + al_2 * side2(one, grad(v))
        pen = (0.5 * (cp + cm)) * lam_u + (0.5 * (ap + am)) * lam_v
        F_star = (1 - theta) * G1 + theta * G2 - pen * jv
        dS_dv = (ap * dot(grad(phi)('+'), n('+')) * (v_star - v('+')) + am * dot(grad(phi)('-'), n('-')) * (v_star - v('-')))
        dS_u = (cp * dot(grad(psi)('+'), n('+')) * (v_star - v('+')) + cm * dot(grad(psi)('-'), n('-')) * (v_star - v('-')))
    E.F_star = F_star
    dS_flux = phi('+') * dot(F_star, n('+')) + phi('-') * dot(F_star, n('-'))

    # absorbing boundaries (weight sqrt(1 - kb beta v), kb = 2) and the positivity check of the weight
    gamma, eta, kb = E.gamma, E.eta, E.kb
    qc = TestFunction(VectorFunctionSpace(E.mesh, dg_family(E.mesh), 0, dim=2))
    abc, checks = {}, []
    for bid, d in E.abc.items():
        gu, gv, g_v = (0.0, 0.0, 0.0) if d is None else d
        rho_num = eta * (c2 * dot(grad(u), n) + alpha * dot(grad(v), n)) + gamma * c * sqrt(1 - kb * beta * v) * v
        rho_ex = eta * (c2 * gu + alpha * gv) + gamma * c * sqrt(1 - kb * beta * g_v) * g_v
        rho_net = rho_num - rho_ex
        abc[bid] = (c2 * dot(grad(u), n) + alpha * dot(grad(v), n) - eta * rho_net,     # total normal flux
                    -gamma / (c * sqrt(1 - kb * beta * v)) * rho_net)                     # v* - v
        checks.append(term(conditional(le(1 - kb * beta * v, 0.0), 1.0, 0.0) * qc[0], ds(bid, degree=d_std)))
        if not _is_zero(g_v):
            checks.append(term(conditional(le(1 - kb * beta * g_v, 0.0), 1.0, 0.0) * qc[1], ds(bid, degree=d_std)))
    E.face_check = total(*checks) if checks else None
    dv_wall = -(E.kappa / c) * wall_rho(E, u, v)                     # v* - v on the rigid walls

    E.Lv_terms = {"vol": term(-(c2 * inner(grad(phi), grad(u)) + alpha * inner(grad(phi), grad(v))), dx(degree=d_std)),
                  "force": None if forcing is None else term(forcing * phi, dx(degree=d_hi)),
                  "dS_flux": term(dS_flux, dS(degree=d_std)), "dS_dv": term(dS_dv, dS(degree=d_std))}
    for bid, (F1, dvB) in abc.items():
        E.Lv_terms[f"ds_F1_{bid}"] = term(phi * F1, ds(bid, degree=d_std))
        E.Lv_terms[f"ds_dv_{bid}"] = term(alpha * dot(grad(phi), n) * dvB, ds(bid, degree=d_std))
    for bid in E.walls:
        E.Lv_terms[f"wall_dv_{bid}"] = term(alpha * dot(grad(phi), n) * dv_wall, ds(bid, degree=d_std))
    E.L_v = total(*E.Lv_terms.values())
    E.Lu_terms = {"vol": term(c2 * inner(grad(psi), grad(v)), dx(degree=d_std)), "dS": term(dS_u, dS(degree=d_std)),
                  "mean": term(v * mu, dx(degree=d_std))}
    for bid, (F1, dvB) in abc.items():
        E.Lu_terms[f"ds_{bid}"] = term(c2 * dot(grad(psi), n) * dvB, ds(bid, degree=d_std))
    for bid in E.walls:
        E.Lu_terms[f"wall_{bid}"] = term(c2 * dot(grad(psi), n) * dv_wall, ds(bid, degree=d_std))
    E.L_u = total(*E.Lu_terms.values())
    p = TrialFunction(E.Vv)
    E.a_mass = (1 - 2 * beta * v) * p * phi * dx(degree=d_hi)
    ut_, lam_ = TrialFunctions(E.W)
    E.a_u = (c2 * inner(grad(ut_), grad(psi)) + lam_ * psi + ut_ * mu) * dx(degree=d_std)


def check_face_weights(E, counts):
    """Raise if the assembled face_check shows a boundary point with 1 - 2 beta v_h <= 0 or 1 - 2 beta g <= 0."""
    c = np.asarray(counts)
    bad = np.array(c.reshape(-1, 2).max(axis=0) if c.size else np.zeros(2), dtype=float)
    E.mesh.comm.Allreduce(MPI.IN_PLACE, bad, op=MPI.MAX)
    if bad[0] > 0:
        raise RuntimeError("boundary weight 1 - 2 beta v_h <= 0 at a face point")
    if bad[1] > 0:
        raise RuntimeError("boundary weight 1 - 2 beta g <= 0 for the boundary data g")


def force_factors(omega, t):
    """Time factors of the four manufactured forcing parts at time t."""
    ct, st = math.cos(omega * t), math.sin(omega * t)
    return (-omega * omega * ct, -2.0 * omega ** 3 * st * ct, 1.0 - ct, omega * st)


def edg_rhs(E, U, V, t):
    """(u_t, v_t) at the state (U, V) (arrays of the owned dofs of E.Vu, E.Vv) and time t, with the fused
    kernel; new arrays. Writes U, V, t into E.u, E.v, E.t (the work storage the forms are built on)."""
    from .fused import fused_evaluate
    E.u.dat.data_wo[:] = U
    E.v.dat.data_wo[:] = V
    E.t.assign(t)
    fused_evaluate(E, t)
    return E.fused.ut.dat.data_ro.copy(), E.fused.vt.dat.data_ro.copy()


def edg_rhs_reference(E, U, V, t):
    """(u_t, v_t) as edg_rhs, from the plain forms: assembly of L_v and L_u, element-local solves by Slate
    (LU of the mass matrix, inverse of the u-equation matrix). For tests of the fused kernel."""
    E.u.dat.data_wo[:] = U
    E.v.dat.data_wo[:] = V
    E.t.assign(t)
    if E.face_check is not None:
        check_face_weights(E, assemble(E.face_check).dat.data_ro)
    b_v = assemble(E.L_v)
    vt = assemble(Tensor(E.a_mass).solve(AssembledVector(b_v)))
    b_u = assemble(E.L_u)
    w = Function(E.W)
    Ainv = assemble(Tensor(E.a_u).inv)
    with b_u.dat.vec_ro as bb, w.dat.vec_wo as xx:
        Ainv.petscmat.mult(bb, xx)
    return w.subfunctions[0].dat.data_ro.copy(), vt.dat.data_ro.copy()


def rk4_step(E, U, V, t, dt):
    """One classical RK4 step of the EDG system from (U, V) at time t; returns the new (U, V)."""
    k1u, k1v = edg_rhs(E, U, V, t)
    k2u, k2v = edg_rhs(E, U + 0.5 * dt * k1u, V + 0.5 * dt * k1v, t + 0.5 * dt)
    k3u, k3v = edg_rhs(E, U + 0.5 * dt * k2u, V + 0.5 * dt * k2v, t + 0.5 * dt)
    k4u, k4v = edg_rhs(E, U + dt * k3u, V + dt * k3v, t + dt)
    return (U + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u),
            V + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v))


def spectral_radius(E, m=60):
    """Spectral radius of the linear EDG operator on the mesh, spaces and material of E (beta = 0, homogeneous
    boundary data): the largest |Ritz value| of m Arnoldi steps (classical Gram-Schmidt twice, MPI inner
    products). The start vector is a hash of the dof coordinates, the same for any partition."""
    from firedrake import SpatialCoordinate
    L = edg_setup(E.mesh, E.q_u, E.c, E.alpha, 0.0, {b: None for b in E.abc}, E.walls, Constant(0.0))
    comm, fam = E.mesh.comm, dg_family(E.mesh)

    def hashed(V, shift):
        X = Function(VectorFunctionSpace(E.mesh, fam, V.ufl_element().degree())).interpolate(
            SpatialCoordinate(E.mesh)).dat.data_ro
        s = 43758.5453 * np.sin(X @ np.array([12.9898, 78.233, 37.719])[:X.shape[1]] + shift)
        return s - np.floor(s) - 0.5

    nu = len(L.u.dat.data_ro)
    x = np.concatenate([hashed(L.Vu, 0.0), hashed(L.Vv, 1.0)])
    Q = np.empty((m + 1, len(x)))
    H = np.zeros((m + 1, m))
    Q[0] = x / math.sqrt(comm.allreduce(float(x @ x)))
    for j in range(m):
        w = np.concatenate(edg_rhs(L, Q[j, :nu], Q[j, nu:], 0.0))
        for _ in range(2):
            h = comm.allreduce(Q[:j + 1] @ w)
            w -= h @ Q[:j + 1]
            H[:j + 1, j] += h
        H[j + 1, j] = math.sqrt(comm.allreduce(float(w @ w)))
        Q[j + 1] = w / H[j + 1, j]
    return float(np.abs(np.linalg.eigvals(H[:m, :m])).max())


def rk4_dt(E, safety=0.9, m=60, rise=None, rise_max=None):
    """Largest acoustic RK4 step: safety * E.a_floor * RK4_RADIUS / spectral_radius(E, m) (module docstring).
    Two-way coupling: with rise (a Function in E.varying) and rise_max, the spectral radius is the larger one of
    the constant states rise = 0 and rise = rise_max (rise is restored afterwards), for a run whose rise stays in
    [0, rise_max]: the scripts stop the run when the nodal rise exceeds rise_max; undershoots below 0 (DG, about
    1e-9 K in the brain run) and values between nodes are not checked. For the linear laws of materials.thermal
    every coefficient lies between its two end values; that the radius does too is assumed, not proved."""
    if E.a_floor <= 0.0:
        raise ValueError("rk4_dt needs a_floor > 0 in edg_setup (the smallest mass weight the step allows)")
    if rise is None:
        return safety * E.a_floor * RK4_RADIUS / spectral_radius(E, m)
    if not any(rise is f for f in E.varying) or rise_max is None or not rise_max > 0.0:
        raise ValueError("rk4_dt: rise must be a Function in E.varying and rise_max > 0")
    saved = rise.copy(deepcopy=True)
    rho = 0.0
    for value in (0.0, float(rise_max)):
        rise.assign(value)
        rho = max(rho, spectral_radius(E, m))
    rise.assign(saved)
    return safety * E.a_floor * RK4_RADIUS / rho


def acoustic_dt(h_min, q_u, alpha_max, c_max=1.0, dt_fac=10.0, visc_fac=0.1):
    """A-priori RK4 step: min(h_min/(dt_fac c_max q_u^2), visc_fac h_min^2/(alpha_max q_u^4)) (empirical bound;
    the second part covers the strong damping while alpha/h_min stays below about 0.7 for q_u = 3). Used by
    mms.py; the scripts use rk4_dt (module docstring)."""
    dt_wave = h_min / (dt_fac * c_max * q_u ** 2)
    if alpha_max <= 0.0:
        return dt_wave
    return min(dt_wave, visc_fac * h_min ** 2 / (alpha_max * q_u ** 4))
