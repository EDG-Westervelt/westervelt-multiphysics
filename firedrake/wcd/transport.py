"""Drug transport: SIPG with upwind convection (tex Sec. 2.2), coupled to the EDG acoustics through the
coefficients D = D0(x) (1 + gamma_D s^2) g(vartheta) and w = w0(x) - k_w xi - k_r s gu - k_g s xi, evaluated on
acoustic traces (s the trace of v, xi of grad v, gu of grad u), and the implicit Radau IIA (2 stages) time
step whose stage times lie on the acoustic RK4 grid. Optional parts (cd_setup), all off by default:
- g(vartheta): the temperature factor of D (heat.stokes_einstein) at the stage temperature rise of heat.py;
- -k_r v grad u: the absorption (Eckart) radiation force as a local Darcy drift. Its period mean is (k_r/rho) I
  along the energy flux I = <p u_p> = -rho <v grad u> (p = rho v, u_p = -grad u); for a forward plane wave
  -v grad u = (v^2/c) e at every instant. Physical value k_r = chi (K/mu) rho alpha omega^2/c^4 (the factor of
  the heat source, heat.heat_factor), chi <= 1 the share of the force on the pore fluid: about 2.5e-13 (grey
  matter) to 3.8e-12 (white matter) s^2/m^2 in brain, so negligible unless scaled up. A local proxy: the
  pressure response of the true Darcy streaming (a divergence-free projection) is left out;
- -k_g v grad v = -(k_g/2) grad(v^2): the Gor'kov (monopole) drift of drug CARRIERS (nanoparticles, liposomes,
  droplets; either sign), k_g = (D0/(k_B T)) rho V_p f_eff/c^2; for a dissolved drug negligible. As a drift of
  the fluid it would be wrong (a gradient, taken up by the mean pressure).
Both are instantaneous; the drug step resolves the period, so it sees their period means up to the time
discretisation and a second-order correlation drift of relative size about |w|/(2c).

For C, psi in X_h = DG_{q_C}:  (d_t C, psi) + a_SIP(C, psi) + b_up(C, psi) + (k_C C, psi) = l(psi),
    a_SIP = sum_K int D_h grad C.grad psi + sum_Fint int eta_F [[C]].[[psi]]
            - sum_Fint int ({{D* grad C}}_theta.[[psi]] + {{D* grad psi}}_theta.[[C]])
            - sum_Ftip int ((D* grad C.n) psi + (D* grad psi.n) C - eta_F C psi)
    b_up  = - sum_K int C w_h.grad psi + sum_Fint int C^up w*.[[psi]] + sum_Ftip int (w*.n)^+ C psi
    l     = int f psi + sum_Ftip int (eta_F C_in psi - (D* grad psi.n) C_in - (w*.n)^- C_in psi) - sum int g_N psi,
eta_F = eta_fac q_C (q_C + 1) Dbar_F/h_F (mesh.facet_size) with the local size Dbar_F of D: on an interior face
the larger of the two cell values Dbar_K, on a tip face that of its cell, where
    Dbar_K = max_K D0 (1 + gamma_D (max_K |v_h|)^2) g(max_K |vartheta_h|)
at the acoustic stage state (maxima over the nodes of the cell, g increasing: a nodal estimate of the cell maximum of
D, not a bound: the nodes of DG lie inside the cell, and D* on faces uses v*; measured, D/Dbar reaches 1.2 on the
disk (level 3) and 1.9 in cells, 1.4 on faces of the cube (N = 8), which the factor eta_fac = ETA_FAC covers on these
meshes: the smallest coercive factor was 1.7 on the disk and 3.6 on the cube, set by the cells where D = D0, i.e.
by the mesh shape; set_bounds computes it before every stage solve
(cd_solver); {{q}}_theta with the EDG
theta and element 1 of mesh.side_rule, C^up by the sign of w*.n. Wall and exterior boundary: zero total flux (w C - D grad C).n = 0, no terms (g_N: flux
data of the manufactured solutions only). Quadrature: operator 2 q_C + 2 q_v, data 2 q_C + 6, every tip
term max of both. Material fields D0, w0 take their one-sided limits on faces: fields with a conditional
are evaluated 2^-40 inside the cell (materials.inside_value), other fields are restricted as they are.

Acoustic traces (traces), at an acoustic state (u, v) with u_t the u-part of the EDG right-hand side at
that state (edg.edg_rhs):
    cell        D_h = D(v_h), w_h = w(v_h, grad(u_t), grad(u_h))
    interior    v* of the EDG scheme, (grad v)^{*,i} = grad(u_t)_i and (grad u)^{*,i} = grad(u_h)_i from each
                cell (no penalty term); D^{*,i} = D_i(v*), w* = {{w_i(v*, (grad v)^{*,i}, (grad u)^{*,i})}}_theta
    tip         v* = v - (kappa/c)(c^2 grad u + alpha grad v).n of the rigid wall,
                (grad v)^* = g - (g.n) n with g = grad(u_t) from inside (natural trace, g_v = 0 on the rigid
                catheter) and (grad u)^* = G - (G.n) n with G = grad(u_h), so w*.n = w0.n
NOTE: the paper uses grad_h v_h in the cell and (grad v)_i - (lambda_v^F/alpha_i)[[v]] on interior
faces; the code uses grad(u_t) instead (u_t has degree q_u: the EDG u-equation makes it the lift of v_h with
the scheme's own traces v*), which restores the convergence orders of C.

Radau IIA stage system (cd_stage_system), stage unknowns Y_i = sum_j A_ij K_j (C_n + dt Y_i is the stage
value at t_n + c_i dt, c = (1/3, 1)):
    sum_j (A^{-1})_ij (Y_j, psi_i) + dt a_i(Y_i, psi_i) = l_i(psi_i) - a_i(C_n, psi_i),   i = 1, 2,
    C_{n+1} = C_n + dt sum_i b_i K_i,  K = A^{-1} Y,
with a_i, l_i at the acoustic state and the time of stage i. Linear solver (STAGE_SOLVER): GMRES(100), right
preconditioning, rtol 1e-12 (the scripts pass their RTOL), atol 0, at most 400 iterations, additive Schwarz
(overlap 2) with ILU(0) on every subdomain (in serial ILU(0) of the whole matrix; ILU(1) breaks down on fine
high-order meshes); initial guess the previous Y, replaced by zero when it is worse than
zero; a failed solve raises.
"""
from types import MappingProxyType, SimpleNamespace

import numpy as np
import petsctools
import ufl
from firedrake import (READ, RW, Cofunction, Constant, Function, FunctionSpace, MixedFunctionSpace, TestFunctions,
                       TrialFunctions, as_vector, assemble, conditional, dot, dS, ds, dx, grad, max_value, min_value,
                       par_loop)
from firedrake.assemble import get_assembler
from firedrake.exceptions import ConvergenceError
from firedrake.petsc import PETSc
from ufl.algorithms import extract_type

from .edg import edg_rhs, interior_vstar, wall_rho
from .materials import as_coefficient, inside_value, is_spatially_constant
from .mesh import dg_family, facet_size

RADAU_A = np.array([[5 / 12, -1 / 12], [3 / 4, 1 / 4]])
RADAU_B = (3 / 4, 1 / 4)
RADAU_C = (1 / 3, 1.0)
ETA_FAC = 10.0                       # penalty factor eta_fac of eta_F (module docstring)
STAGE_SOLVER = MappingProxyType({    # the one stage solver (read-only; module docstring)
    "ksp_type": "gmres", "ksp_pc_side": "right", "ksp_rtol": 1e-12, "ksp_atol": 0.0, "ksp_max_it": 400,
    "ksp_gmres_restart": 100, "ksp_initial_guess_nonzero": True, "pc_type": "asm", "pc_asm_overlap": 2,
    "sub_pc_type": "ilu", "sub_pc_factor_levels": 0})


def _radau_inverse():
    Ainv = np.linalg.inv(RADAU_A)
    Ainv[np.abs(Ainv) < 1e-12 * np.abs(Ainv).max()] = 0.0
    return Ainv


# ---------------------------------------------------------------------------------------------------- traces
def stage_state(E, theta_space=None):
    """Storage of one acoustic stage: u, v, u_t (Functions), its time t (Constant), the temperature rise theta
    (a Function of theta_space, set by heat.set_theta; None without heat) and the traces tr built on them."""
    P0 = FunctionSpace(E.mesh, dg_family(E.mesh), 0)
    s = SimpleNamespace(u=Function(E.Vu, name="u_stage"), v=Function(E.Vv, name="v_stage"),
                        ut=Function(E.Vu, name="ut_stage"), t=Constant(0.0),
                        theta=None if theta_space is None else Function(theta_space, name="theta_stage"),
                        vmax=Function(P0), thmax=Function(P0), Dbar=Function(P0, name="Dbar"))
    s.Dbar.dat.data_wo_with_halos[:] = np.nan            # forms assembled before set_bounds fail instead of eta_F = 0
    s.tr = traces(E, s.u, s.v, s.ut, s.theta)
    s.tr.Dbar = s.Dbar
    return s


def cell_max(f, out):
    """out (a DG0 Function) = the largest |nodal value| of f in every cell (owned and halo cells)."""
    out.dat.zero()
    par_loop(("{[i]: 0 <= i < A.dofs}", "B[0] = fmax(B[0], fabs(A[i]))"), dx, {"A": (f, READ), "B": (out, RW)})


def set_bounds(CD, s):
    """The cell values Dbar_K of the penalty at the stage state s (module docstring)."""
    cell_max(s.v, s.vmax)
    D = CD.D0bar * (1 + CD.gamma_D * s.vmax * s.vmax)
    if CD.d_theta is not None:
        cell_max(s.theta, s.thmax)
        D = D * CD.d_theta(s.thmax)
    s.Dbar.interpolate(D)


def set_stage(E, s, U, V, t):
    """Fill the stage storage s with the acoustic state (U, V) (owned dof arrays) at time t and the u-part
    u_t of the EDG right-hand side there (one extra right-hand side per stage)."""
    s.u.dat.data_wo[:] = U
    s.v.dat.data_wo[:] = V
    s.t.assign(t)
    s.ut.dat.data_wo[:] = edg_rhs(E, U, V, t)[0]


def traces(E, u, v, ut, theta=None):
    """The acoustic traces of the transport coefficients (module docstring) at the state (u, v) with the
    u-part u_t of the EDG right-hand side at that state, as UFL expressions; theta: the temperature rise of the
    stage (one-sided on faces, like the material fields), or None."""
    g, G = grad(ut), grad(u)
    return SimpleNamespace(v=v, theta=theta, grad_cell=g, grad_u=G, v_star=interior_vstar(E, u, v),
                           grad_star={"+": g('+'), "-": g('-')}, grad_u_star={"+": G('+'), "-": G('-')},
                           tip={bid: (v - (E.kappa / E.c) * wall_rho(E, u, v), g - dot(g, E.n) * E.n,
                                      G - dot(G, E.n) * E.n) for bid in E.walls})


def side_restrictor(r, mesh):
    """The limit of a material field on a face from the cell with restriction r ('+', '-'), or from inside
    the domain (r None): unchanged if constant, 2^-40 inside the cell if it has a conditional, else restricted."""
    def side(e):
        if is_spatially_constant(e):
            return e
        if extract_type(e, ufl.classes.Conditional):
            return inside_value(e, mesh, r)
        return e if r is None else e(r)
    return side


# ---------------------------------------------------------------------------------------------------- forms
def cd_setup(E, q_C, D0, w0, gamma_D, k_w, k_C, tip_ids, C_in=None, f=None, flux_data=None, d_theta=None,
             k_r=0.0, k_g=0.0, eta_fac=ETA_FAC, shape=None):
    """The transport problem (a struct CD). D0 scalar field, w0 vector field (tuple of numbers, UFL vector,
    Function); C_in, f: functions of a time Constant returning UFL expressions (None: zero); flux_data
    {boundary id: function t -> g_N} (manufactured solutions only); tip_ids must be rigid walls of E; d_theta:
    the factor of D in the temperature rise (UFL -> UFL, e.g. heat.stokes_einstein; None: no temperature, the
    stages need no temperature then); k_r, k_g: the radiation-force terms of w (module docstring; numbers or
    fields, a number 0 leaves the term out of the forms); eta_fac: the penalty factor; shape: None or a DG0
    field >= 1 that multiplies Dbar_K of the penalty (mesh.shape_factor, flat cells)."""
    mesh = E.mesh
    if any(b not in E.walls for b in tip_ids):
        raise ValueError("the tip ids must be rigid walls of the acoustic problem")
    if not hasattr(w0, "ufl_shape"):
        w0 = as_vector([Constant(float(x)) for x in w0])
    CD = SimpleNamespace(E=E, mesh=mesh, q_C=q_C, X=FunctionSpace(mesh, dg_family(mesh), q_C),
                         D0=as_coefficient(D0), w0=w0, gamma_D=Constant(float(gamma_D)),
                         k_w=Constant(float(k_w)), k_C=as_coefficient(k_C),
                         pen=Constant(float(eta_fac) * q_C * (q_C + 1)),
                         tip_ids=tuple(tip_ids), C_in=C_in, f=f, flux_data=dict(flux_data or {}),
                         degree=2 * q_C + 2 * E.q_v, load_degree=2 * q_C + 6, n=E.n, d_theta=d_theta,
                         k_r=_term(k_r), k_g=_term(k_g))
    CD.tip_degree = max(CD.degree, CD.load_degree)
    CD.D0bar = Function(FunctionSpace(mesh, dg_family(mesh), 0))      # max of |D0| over the nodes of DG_{q_C}
    cell_max(Function(CD.X).interpolate(CD.D0), CD.D0bar)
    if shape is not None:
        CD.D0bar.interpolate(CD.D0bar * shape)
    CD.om_p = conditional(E.one, E.theta, 1 - E.theta)               # weight of the '+' trace in {{.}}_theta
    CD.om_m = 1 - CD.om_p
    return CD


def law_D(CD, s, side=lambda e: e, theta=None):
    D = side(CD.D0) * (1 + CD.gamma_D * s * s)
    if CD.d_theta is None:
        return D
    if theta is None:
        raise ValueError("cd_setup(..., d_theta=...) needs stages with a temperature (stage_state(E, theta_space))")
    return D * CD.d_theta(side(theta))


def law_w(CD, s, xi, gu, side=lambda e: e):
    w = side(CD.w0) - CD.k_w * xi
    if CD.k_r is not None:
        w = w - side(CD.k_r) * s * gu
    if CD.k_g is not None:
        w = w - side(CD.k_g) * s * xi
    return w


def _term(k):
    """None for a number 0 (the term is left out), else the coefficient."""
    return None if isinstance(k, (int, float)) and k == 0 else as_coefficient(k)


def coefficients(CD, tr):
    """D, w in the cells, D*_+, D*_-, w* on interior faces, (D*, w*) on the tip faces."""
    sp, sm, inside = (side_restrictor(r, CD.mesh) for r in ("+", "-", None))
    return SimpleNamespace(
        D=law_D(CD, tr.v, theta=tr.theta), w=law_w(CD, tr.v, tr.grad_cell, tr.grad_u),
        D_face={"+": law_D(CD, tr.v_star, sp, tr.theta), "-": law_D(CD, tr.v_star, sm, tr.theta)},
        w_face=(CD.om_p * law_w(CD, tr.v_star, tr.grad_star["+"], tr.grad_u_star["+"], sp)
                + CD.om_m * law_w(CD, tr.v_star, tr.grad_star["-"], tr.grad_u_star["-"], sm)),
        tip={bid: (law_D(CD, tr.tip[bid][0], inside, tr.theta),
                   law_w(CD, tr.tip[bid][0], tr.tip[bid][1], tr.tip[bid][2], inside))
             for bid in CD.tip_ids})


def penalty(CD, tr):
    """(eta_F on interior faces, eta_F on tip faces) at the traces tr (module docstring)."""
    Db = tr.Dbar
    return (CD.pen * max_value(Db('+'), Db('-')) / facet_size(CD.mesh, "+"), CD.pen * Db / facet_size(CD.mesh))


def bilinear(CD, C, psi, tr):
    """a_SIP(C, psi) + b_up(C, psi) + (k_C C, psi) at the acoustic traces tr (C any UFL expression in X_h)."""
    co = coefficients(CD, tr)
    (eta_int, eta), n, d = penalty(CD, tr), CD.n, CD.degree
    a = (dot(co.D * grad(C), grad(psi)) - C * dot(co.w, grad(psi)) + CD.k_C * C * psi) * dx(degree=d)
    jC = C('+') * n('+') + C('-') * n('-')
    jpsi = psi('+') * n('+') + psi('-') * n('-')
    Dp, Dm = co.D_face["+"], co.D_face["-"]
    avg_DgC = CD.om_p * (Dp * grad(C)('+')) + CD.om_m * (Dm * grad(C)('-'))
    avg_Dgpsi = CD.om_p * (Dp * grad(psi)('+')) + CD.om_m * (Dm * grad(psi)('-'))
    wn = dot(co.w_face, n('+'))
    Cup_wn = max_value(wn, 0.0) * C('+') + min_value(wn, 0.0) * C('-')
    a += (eta_int * dot(jC, jpsi) - dot(avg_DgC, jpsi) - dot(avg_Dgpsi, jC) + Cup_wn * (psi('+') - psi('-'))) * dS(degree=d)
    for bid, (Dt, wt) in co.tip.items():
        a += (-dot(Dt * grad(C), n) * psi - dot(Dt * grad(psi), n) * C + eta * C * psi
              + max_value(dot(wt, n), 0.0) * C * psi) * ds(bid, degree=CD.tip_degree)
    return a


def load(CD, psi, tr, t):
    """l(psi) at the time Constant t and the traces tr; None if identically zero."""
    n, eta, dl = CD.n, penalty(CD, tr)[1], CD.load_degree
    terms = []
    if CD.f is not None:
        terms.append(CD.f(t) * psi * dx(degree=dl))
    if CD.C_in is not None:
        co = coefficients(CD, tr)
        Cin = CD.C_in(t)
        for bid, (Dt, wt) in co.tip.items():
            terms.append((eta * Cin * psi - dot(Dt * grad(psi), n) * Cin - min_value(dot(wt, n), 0.0) * Cin * psi)
                         * ds(bid, degree=CD.tip_degree))
    for bid, g in CD.flux_data.items():
        terms.append(-g(t) * psi * ds(bid, degree=dl))
    if not terms:
        return None
    out = terms[0]
    for x in terms[1:]:
        out = out + x
    return out


def cd_stage_system(CD, C, dt, stages):
    """(a, L): the bilinear and linear forms of the Radau IIA stage system for Y = (Y_1, Y_2) (module
    docstring) from C_n = C, the step dt and the two stages (each with traces tr and time Constant t)."""
    Ainv = _radau_inverse()
    Z = MixedFunctionSpace([CD.X, CD.X])
    Yt, Psi = list(TrialFunctions(Z)), list(TestFunctions(Z))
    dtc = Constant(dt)
    a, L = 0, 0
    for i in range(2):
        for j in range(2):
            if Ainv[i, j] != 0.0:
                a = a + float(Ainv[i, j]) * (Yt[j] * Psi[i] * dx(degree=2 * CD.q_C))
        a = a + dtc * bilinear(CD, Yt[i], Psi[i], stages[i].tr)
        li = load(CD, Psi[i], stages[i].tr, stages[i].t)
        L = L - bilinear(CD, C, Psi[i], stages[i].tr)
        if li is not None:
            L = L + li
    return a, L


# ---------------------------------------------------------------------------------------------------- solver
def stage_solver(a, L, fixed=False, parameters=STAGE_SOLVER, prefix="cd_", update=None):
    """Storage and KSP of the stage system (module docstring): Y (the stage unknowns, zero at first), J, b,
    its (the iterations of every solve, appended by solve_stage). fixed: J does not change in time (the heat
    equation), so solve_stage assembles it and sets up the preconditioner (or factorisation) only once;
    parameters, prefix: the PETSc options and their prefix (heat.HEAT_SOLVER, "heat_"); update: called at the
    start of every solve (cd_solver: the penalty bounds)."""
    Z = a.arguments()[0].function_space()
    S = SimpleNamespace(Y=Function(Z, name="stage_unknowns"), b=Cofunction(Z.dual()), its=[], fixed=fixed,
                        ready=False, asm_J=get_assembler(a, mat_type="aij"), asm_b=get_assembler(L), update=update)
    S.J = S.asm_J.allocate()
    S.comm = Z.mesh().comm
    S.ksp = PETSc.KSP().create(comm=S.comm)
    S.ksp.setOperators(S.J.petscmat)
    petsctools.attach_options(S.ksp, parameters=dict(parameters), options_prefix=prefix)
    petsctools.set_from_options(S.ksp)
    S.r = S.J.petscmat.createVecLeft()
    return S


def solve_stage(S):
    """Assemble J (only the first time if S.fixed) and b at the current stage states and solve J Y = b;
    returns new arrays (Y_1, Y_2) of the owned dofs. The solution is also kept in S.Y: it is the initial guess
    of the next call (replaced by zero when ||b - J Y|| > ||b||), and the iteration count is appended to
    S.its. Raises ConvergenceError if GMRES fails."""
    if S.update is not None:
        S.update()
    if not (S.fixed and S.ready):
        S.asm_J.assemble(tensor=S.J)
    S.asm_b.assemble(tensor=S.b)
    with petsctools.inserted_options(S.ksp):
        if not (S.fixed and S.ready):
            S.ksp.setOperators(S.J.petscmat)
            S.ksp.setUp()
            S.ksp.setUpOnBlocks()
            S.ready = True
        with S.b.dat.vec_ro as bv, S.Y.dat.vec as yv:
            S.J.petscmat.mult(yv, S.r)
            S.r.aypx(-1.0, bv)
            if S.r.norm() > bv.norm():                     # a guess worse than zero
                yv.zeroEntries()
            S.ksp.solve(bv, yv)
    if S.ksp.getConvergedReason() < 0:
        raise ConvergenceError(f"stage solve failed: reason {S.ksp.getConvergedReason()} after "
                               f"{S.ksp.getIterationNumber()} iterations")
    S.its.append(S.ksp.getIterationNumber())
    return tuple(y.dat.data_ro.copy() for y in S.Y.subfunctions)


def free_solver(S):
    """Destroy the PETSc objects of a stage solver now: in parallel petsc4py defers their destruction until
    PETSc.garbage_cleanup, so solvers dropped in a loop (mms.py: one per mesh) would otherwise accumulate."""
    S.ksp.destroy()
    S.J.petscmat.destroy()
    S.r.destroy()
    PETSc.garbage_cleanup(S.comm)


def cd_solver(CD, C, dt, stages, rtol=None, max_it=None):
    """The stage solver of the drug (cd_stage_system, STAGE_SOLVER with ksp_rtol = rtol and ksp_max_it = max_it if
    given) that sets the penalty values of the stages (set_bounds) now (for integrals before the first solve, e.g.
    tip_outflux) and before every solve."""
    parameters = dict(STAGE_SOLVER)
    if rtol is not None:
        parameters["ksp_rtol"] = rtol
    if max_it is not None:
        parameters["ksp_max_it"] = max_it
    update = lambda: [set_bounds(CD, s) for s in stages]               # noqa: E731
    update()
    return stage_solver(*cd_stage_system(CD, C, dt, stages), parameters=parameters, update=update)


def radau_update(C, Y, dt):
    """C_{n+1} = C_n + dt sum_i b_i K_i with K = A^{-1} Y (C: array of the owned dofs; Y = (Y_1, Y_2))."""
    Ainv = _radau_inverse()
    K = [sum(Ainv[i, j] * Y[j] for j in range(2) if Ainv[i, j] != 0.0) for i in range(2)]
    return C + sum(dt * bi * Ki for bi, Ki in zip(RADAU_B, K))


# ---------------------------------------------------------------------------------------------------- integrals
def drug_mass(CD, C):
    """int C_h (global)."""
    return float(assemble(C * dx(degree=2 * CD.q_C)))


def tip_outflux(CD, C, tr, t):
    """Outward total numerical drug flux through the tip (a 0-form): with psi = 1 the scheme gives
    d/dt int C = -tip_outflux - int k_C C + int f - int g_N."""
    co = coefficients(CD, tr)
    n, eta = CD.n, penalty(CD, tr)[1]
    out = 0
    for bid, (Dt, wt) in co.tip.items():
        wn = dot(wt, n)
        out = out + (max_value(wn, 0.0) * C - dot(Dt * grad(C), n) + eta * C) * ds(bid, degree=CD.tip_degree)
        if CD.C_in is not None:
            Cin = CD.C_in(t)
            out = out + (min_value(wn, 0.0) * Cin - eta * Cin) * ds(bid, degree=CD.tip_degree)
    return out
