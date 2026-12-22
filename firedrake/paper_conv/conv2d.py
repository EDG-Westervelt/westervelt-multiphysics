"""2D convergence test of the semi-discrete EDG--IPDG scheme of the accompanying manuscript (in preparation;
equation numbers below refer to it).

Written directly from the manuscript (it does not use the wcd package): EDG (2.4) with the fluxes (2.12) on interior
faces, the absorbing fluxes (2.14) on Gamma_A and the reflecting fluxes (2.16) on Gamma_R, the IPDG heat scheme
(2.5)-(2.6), and the drug scheme (2.10)-(2.11). The coefficients c, alpha, beta are evaluated at theta_h in the
cells and on the interior faces (one-sided values) and at theta_b on the physical boundary; D_h = D(theta_h, v_h),
b_h = b(theta_h, v_h, grad_h v_h). Runs before 2026-12-09, mostly with b_h = b(theta_h, v_h, grad_h u_h-dot), are in
results/old/, as are the runs of 2026-12-09 (*_mms1209) with the earlier manufactured solution (u with wavenumbers
2 pi, 1.5 pi and frequency 2 sqrt(2) pi; theta and C with wavenumber pi).

Domain: unit square, N x N quadrilaterals, tensor-product polynomials (DQ). Boundary ids of UnitSquareMesh:
1 (x = 0), 2 (x = 1), 3 (y = 0) form Gamma_A (the outer boundary, absorbing); 4 (y = 1) is Gamma_R = Gamma_D (the
catheter tip: reflecting for the acoustics, prescribed concentration for the drug). The heat equation has the
Dirichlet condition theta = theta_b = 0 on the whole boundary.

Manufactured solution with right-hand sides f_v, f_theta, f_C added to the v-, heat and drug equations, the
absorbing data g on Gamma_A, C_b = C on Gamma_D and the total drug flux j = (b C - D grad C).n of the exact solution
on Gamma_A (zero in the model, a load term here). The exact u has zero normal derivative on Gamma_R, so that the
reflecting condition is homogeneous, as in the model.

Time integration of (u_h, v_h, theta_h) with dt = h/(10 q_u^2) (as in the EDG paper), final time T: the additive
Runge-Kutta method ARK4(3)6L[2]SA of Kennedy and Carpenter (2003, order 4), implicit (ESDIRK) for the heat diffusion
kappa L theta_h, which is linear with a constant matrix, and explicit for everything else, so that dt does not depend
on kappa. With --explicit-heat: classical RK4 for all of (u_h, v_h, theta_h), with the parabolic step bound of the
IPDG heat operator in addition (the runs before 2026-12-06). The drug equation, which is linear in C_h and does not
act back, with the two-stage Radau IIA method (order 3, L-stable) on steps of 3 dt, whose stage times t_n + dt and
t_n + 3 dt are step ends (the drug penalty eta_0/h is not scaled by D and is too stiff for an explicit step).
Initial data: the projections of Section 3 (elementwise H^1-projection of u, L^2-projection of v, elliptic
projection of theta associated with L) and the L^2-projection of C.

    source ../activate_firedrake.sh
    python conv2d.py 4 3 4 4 16 23 32          # (q_u, q_v, q_theta, q_C), then the meshes N (h = 1/N)
    python conv2d.py 4 3 4 4 64 --dt-factor 0.5   # time-step check
    python conv2d.py 3 2 3 3 32 --kappa 1e-3 --D0 1e-3   # heat diffusivity, drug diffusion scale (default 1, 1)

Output: results/q<q_u><q_v><q_theta><q_C>_k<kappa>_D<D0>[_dt<factor>][_mu<mu1><mu2>][_rk4]/N<N>.csv, one per mesh
(so that meshes can run in parallel); rates.py collects them and computes the rates.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from firedrake import (COMM_WORLD, Cofunction, Constant, FacetNormal, Function, FunctionSpace, SpatialCoordinate,
                       TestFunction, TestFunctions, TrialFunction, TrialFunctions, UnitSquareMesh, as_vector,
                       assemble, avg, conditional, cos, div, dot, dS, ds, dx, ge, grad, inner, jump, max_value,
                       min_value, pi, sin, solve, sqrt)
from firedrake.assemble import get_assembler
from firedrake.petsc import PETSc
from firedrake.slate import AssembledVector, Tensor

# === parameters ===========================================================================================
_ap = argparse.ArgumentParser()
_ap.add_argument("degrees", type=int, nargs=4, metavar="q", help="q_u q_v q_theta q_C")
_ap.add_argument("meshes", type=int, nargs="+", metavar="N", help="meshes, h = 1/N")
_ap.add_argument("--dt-factor", type=float, default=1.0, help="time step = factor * h / (10 q_u^2); 1 in the paper")
_ap.add_argument("--mu", type=float, nargs=2, default=(1.0, 1.0), metavar=("MU1", "MU2"), help="heat source weights; 1 1 in the paper")
_ap.add_argument("--kappa", type=float, default=1.0, help="heat diffusivity; 1 in the paper")
_ap.add_argument("--D0", type=float, default=1.0, help="drug diffusion scale, D = D0 (1 + 0.1 s + 0.01 r^2); 1 in the paper")
_ap.add_argument("--explicit-heat", action="store_true", help="classical RK4 for the heat equation too")
_args = _ap.parse_args()
QU, QV, QT, QC = _args.degrees
DT_FACTOR = _args.dt_factor
NS = _args.meshes
T = 0.1                                   # final time
CHI, TAU, LAM_U, LAM_V = 1.0, 1.0, 1.0, 1.0   # interior EDG flux (2.12): upwind
SIGMA = 0.0                               # absorbing boundary flux (2.14)
ETA0 = 10.0 * QT * (QT + 1)               # IPDG penalty eta_0 (heat and drug)
KAPPA, THETA_B = _args.kappa, 0.0         # heat: diffusivity, boundary/arterial temperature
MU1, MU2 = _args.mu                       # heat source Q(theta)(mu_1 u^2 + mu_2 v^2)
D0, K_C = _args.D0, 0.1                       # drug: diffusion scale, reaction coefficient
GA, GR = (1, 2, 3), 4                     # Gamma_A ids, Gamma_R = Gamma_D id
EXPLICIT = _args.explicit_heat
TAG = (f"q{QU}{QV}{QT}{QC}_k{KAPPA:g}_D{D0:g}" + ("" if DT_FACTOR == 1.0 else f"_dt{DT_FACTOR:g}")
       + ("" if tuple(_args.mu) == (1.0, 1.0) else f"_mu{_args.mu[0]:g}{_args.mu[1]:g}")
       + ("_rk4" if EXPLICIT else ""))
OUT = Path(__file__).resolve().parent / "results" / TAG
# === end of parameters ====================================================================================

# ARK4(3)6L[2]SA (Kennedy, Carpenter, Appl. Numer. Math. 44 (2003)): explicit ARK_AE, ESDIRK ARK_AI (gamma = 1/4),
# common weights ARK_B and nodes ARK_C; order 4 (order conditions and coupling conditions checked to 1e-16)
ARK_C = np.array([0, 1 / 2, 83 / 250, 31 / 50, 17 / 20, 1])
ARK_B = np.array([82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4])
ARK_AI = np.zeros((6, 6))
ARK_AI[1, :2] = [1 / 4, 1 / 4]
ARK_AI[2, :3] = [8611 / 62500, -1743 / 31250, 1 / 4]
ARK_AI[3, :4] = [5012029 / 34652500, -654441 / 2922500, 174375 / 388108, 1 / 4]
ARK_AI[4, :5] = [15267082809 / 155376265600, -71443401 / 120774400, 730878875 / 902184768, 2285395 / 8070912, 1 / 4]
ARK_AI[5, :] = [*ARK_B[:5], 1 / 4]
ARK_AE = np.zeros((6, 6))
ARK_AE[1, 0] = 1 / 2
ARK_AE[2, :2] = [13861 / 62500, 6889 / 62500]
ARK_AE[3, :3] = [-116923316275 / 2393684061468, -2731218467317 / 15368042101831, 9408046702089 / 11113171139209]
ARK_AE[4, :4] = [-451086348788 / 2902428689909, -2682348792572 / 7519795681897, 12662868775082 / 11960479115383,
                 3355817975965 / 11060851509271]
ARK_AE[5, :5] = [647845179188 / 3216320057751, 73281519250 / 8382639484533, 552539513391 / 3454668386233,
                 3354512671639 / 8306763924573, 4040 / 17871]


def c_(s):
    return 1.0 + 0.1 * s


def alpha_(s):
    return 1e-5 * (1.0 + 0.1 * s)


def beta_(s):
    return 1e-4 * (1.0 + 0.1 * s)


def nu_(s):
    return 1.0 + 0.1 * s


def Q_(s):
    return 0.1 * (1.0 + 0.1 * s)


def D_(s, r):
    return D0 * (1.0 + 0.1 * s + 0.01 * r * r)


def b_(s, r, p):
    return (1.0 + 0.1 * s) * as_vector((0.2, 0.1)) + 0.01 * r * as_vector((1.0, 0.0)) + 1e-3 * p


def exact(x, t):
    """u, v = u_t, v_t, theta, theta_t, C, C_t of the manufactured solution (UFL, t a Constant)."""
    om = pi / math.sqrt(2.0)
    Phi = sin(0.5 * pi * x[0] + 0.5) * cos(0.5 * pi * (1.0 - x[1]))   # d_y Phi = 0 on y = 1
    u = cos(om * t) * Phi
    v = -om * sin(om * t) * Phi
    vt = -om * om * cos(om * t) * Phi
    S = sin(2 * pi * x[0]) * sin(2 * pi * x[1])                           # theta = theta_b = 0 on the boundary
    th = (1.0 + 0.5 * sin(2 * pi * t)) * S
    tht = pi * cos(2 * pi * t) * S
    G = 1.0 + 0.5 * sin(2 * pi * x[0]) * cos(2 * pi * x[1])
    C = (1.0 + 0.5 * sin(3.0 * t)) * G
    Ct = 1.5 * cos(3.0 * t) * G
    return u, v, vt, th, tht, C, Ct


def run(N):
    mesh = UnitSquareMesh(N, N, quadrilateral=True)
    x, n = SpatialCoordinate(mesh), FacetNormal(mesh)
    h = Constant(1.0 / N)
    qd = 2 * QU + 4                                     # quadrature degree of the scheme
    qf = 2 * QU + 8                                     # quadrature degree of data and errors
    dxq, dsq, dSq = dx(degree=qd), ds(degree=qd), dS(degree=qd)
    dsA = ds(GA, degree=qd)
    dsR = ds(GR, degree=qd)

    Vu, Vv = FunctionSpace(mesh, "DQ", QU), FunctionSpace(mesh, "DQ", QV)
    Vt, Vc, P0 = FunctionSpace(mesh, "DQ", QT), FunctionSpace(mesh, "DQ", QC), FunctionSpace(mesh, "DQ", 0)
    W = Vu * P0
    u, v, th, C = Function(Vu), Function(Vv), Function(Vt), Function(Vc)
    ut = Function(Vu)                                   # u_h-dot from the EDG u-equation
    tc = Constant(0.0)
    ue, ve, vte, the, thte, Ce, Cte = exact(x, tc)

    # ---- coefficients
    ch, alh, beh = c_(th), alpha_(th), beta_(th)
    cb, alb, beb = c_(THETA_B), alpha_(THETA_B), beta_(THETA_B)
    ch2 = ch * ch

    # ---- manufactured data
    f_v = (1 - 2 * beta_(the) * ve) * vte - div(c_(the) ** 2 * grad(ue)) - div(alpha_(the) * grad(ve))
    f_t = thte - KAPPA * div(grad(the)) + nu_(the) * (the - THETA_B) - Q_(the) * (MU1 * ue ** 2 + MU2 * ve ** 2)
    flux_C = b_(the, ve, grad(ve)) * Ce - D_(the, ve) * grad(Ce)
    f_C = Cte + div(flux_C) + K_C * Ce
    g = cb * sqrt(1 - 2 * beb * ve) * ve + dot(cb ** 2 * grad(ue) + alb * grad(ve), n)     # on Gamma_A
    j_C = dot(flux_C, n)                                                                  # on Gamma_A

    # ---- interior EDG fluxes (2.12), element 1 = '+'
    jv = jump(v, n)
    J = (ch2("+") * dot(grad(u)("+"), n("+")) + ch2("-") * dot(grad(u)("-"), n("-"))
         + alh("+") * dot(grad(v)("+"), n("+")) + alh("-") * dot(grad(v)("-"), n("-")))
    vstar = CHI * v("+") + (1 - CHI) * v("-") - TAU * J
    Fu = (1 - CHI) * ch2("+") * grad(u)("+") + CHI * ch2("-") * grad(u)("-") - LAM_U * jv
    Fv = (1 - CHI) * alh("+") * grad(v)("+") + CHI * alh("-") * grad(v)("-") - LAM_V * jv
    Fs = Fu + Fv
    # ---- absorbing fluxes (2.14) on Gamma_A; the reflecting fluxes (2.16) on Gamma_R contribute nothing
    flux_n = dot(cb ** 2 * grad(u) + alb * grad(v), n)
    sq = sqrt(1 - 2 * beb * v)
    res = flux_n + cb * sq * v - g                     # rho(u_h, v_h) - g
    dvA = -(1 - SIGMA) / (2 * cb * sq) * res           # v* - v_h on Gamma_A
    FnA = flux_n - (1 + SIGMA) / 2 * res               # (c_b^2 grad u_h)*.n + (alpha_b grad v_h)*.n on Gamma_A

    # ---- EDG v-equation (2.4b)
    phi = TestFunction(Vv)
    L_v = (-(ch2 * inner(grad(phi), grad(u)) + alh * inner(grad(phi), grad(v))) * dxq
           + (phi("+") * dot(Fs, n("+")) + phi("-") * dot(Fs, n("-"))
              + alh("+") * dot(grad(phi)("+"), n("+")) * (vstar - v("+"))
              + alh("-") * dot(grad(phi)("-"), n("-")) * (vstar - v("-"))) * dSq
           + (phi * FnA + alb * dot(grad(phi), n) * dvA) * dsA
           + f_v * phi * dx(degree=qf))
    p = TrialFunction(Vv)
    a_mass = (1 - 2 * beh * v) * p * phi * dxq

    # ---- EDG u-equation (2.4a) with the mean condition (2.4c)
    psi, mu = TestFunctions(W)
    w_, lam_ = TrialFunctions(W)
    a_u = (ch2 * inner(grad(w_), grad(psi)) + lam_ * psi + w_ * mu) * dxq
    L_u = ((ch2 * inner(grad(psi), grad(v)) + v * mu) * dxq
           + (ch2("+") * dot(grad(psi)("+"), n("+")) * (vstar - v("+"))
              + ch2("-") * dot(grad(psi)("-"), n("-")) * (vstar - v("-"))) * dSq
           + cb ** 2 * dot(grad(psi), n) * dvA * dsA)

    # ---- IPDG heat (2.5)-(2.6)
    eta = ETA0 / h

    def L_form(a, b):
        return (KAPPA * inner(grad(a), grad(b)) * dxq
                - KAPPA * (dot(grad(a), n) * b + dot(grad(b), n) * a - eta * a * b) * dsq
                - KAPPA * (inner(avg(grad(a)), jump(b, n)) + inner(avg(grad(b)), jump(a, n))
                           - eta * inner(jump(a, n), jump(b, n))) * dSq)

    pt = TestFunction(Vt)
    L_t_src = ((Q_(th) * (MU1 * u ** 2 + MU2 * v ** 2) - nu_(th) * (th - THETA_B)) * pt * dxq
               + KAPPA * Constant(THETA_B) * (eta * pt - dot(grad(pt), n)) * dsq
               + f_t * pt * dx(degree=qf))
    L_t = -L_form(th, pt) + L_t_src if EXPLICIT else L_t_src     # IMEX: kappa L theta_h is the implicit part

    # ---- drug (2.10)-(2.11): K_C (C, phi) + B(C; phi) = data(phi), assembled at a given state
    Dh = D_(th, v)
    bh = b_(th, v, grad(v))
    Cc, pc = TrialFunction(Vc), TestFunction(Vc)
    bavg_n = dot(avg(bh), n("+"))
    up = conditional(ge(bavg_n, 0.0), 1.0, 0.0)          # C^up = C_1 if {b_h}.n_1 >= 0, element 1 = '+'
    C_up = up * Cc("+") + (1 - up) * Cc("-")
    avgDgC = 0.5 * (Dh("+") * grad(Cc)("+") + Dh("-") * grad(Cc)("-"))
    avgDgP = 0.5 * (Dh("+") * grad(pc)("+") + Dh("-") * grad(pc)("-"))
    bn = dot(bh, n)
    a_C = (K_C * Cc * pc * dxq + inner(Dh * grad(Cc) - bh * Cc, grad(pc)) * dxq
           - (inner(avgDgC, jump(pc, n)) + inner(avgDgP, jump(Cc, n))
              - inner(eta * jump(Cc, n) + C_up * avg(bh), jump(pc, n))) * dSq
           - (Dh * dot(grad(Cc), n) * pc + Dh * dot(grad(pc), n) * Cc - (eta + max_value(bn, 0.0)) * Cc * pc) * dsR)
    F_C = (Ce * ((eta - min_value(bn, 0.0)) * pc - Dh * dot(grad(pc), n)) * dsR
           + f_C * pc * dx(degree=qf)
           - j_C * pc * ds(GA, degree=qf))

    # ---- constant DG mass inverses of the heat and drug equations
    def mass_inverse(V):
        a, b = TrialFunction(V), TestFunction(V)
        return assemble(Tensor(a * b * dxq).inv).petscmat

    Mt_inv = mass_inverse(Vt)

    def to_csr(A):
        ip, ix, val = A.petscmat.getValuesCSR()
        return sp.csr_matrix((val, ix, ip), shape=A.petscmat.getSize())

    Mc = to_csr(assemble(Cc * pc * dxq, mat_type="aij"))

    # assemblers are built once (the UFL preprocessing is then not repeated at every right-hand side)
    bu, bv, bt = Cofunction(W.dual()), Cofunction(Vv.dual()), Cofunction(Vt.dual())
    asm_Lu, asm_Lv, asm_Lt = get_assembler(L_u), get_assembler(L_v), get_assembler(L_t)
    tht_tr = TrialFunction(Vt)
    M_t = assemble(tht_tr * pt * dxq, mat_type="aij").petscmat          # heat mass matrix
    K_t = assemble(L_form(tht_tr, pt), mat_type="aij").petscmat         # heat diffusion kappa L (constant)
    asm_u = get_assembler(Tensor(a_u).solve(AssembledVector(bu)))          # element-local solves
    asm_vt = get_assembler(Tensor(a_mass).solve(AssembledVector(bv)))      # element-local solves
    asm_aC, asm_FC = get_assembler(a_C, mat_type="aij"), get_assembler(F_C)
    A_C, F_Cv = asm_aC.allocate(), Cofunction(Vc.dual())           # assembled in place (no new matrix per call)

    wsol = Function(W)
    vt_f, tht_f = Function(Vv), Function(Vt)

    def set_state(U, V, TH, t):
        u.dat.data_wo[:] = U
        v.dat.data_wo[:] = V
        th.dat.data_wo[:] = TH
        tc.assign(t)

    def solve_ut():
        """u_h-dot from the EDG u-equation (element-local solves, matrix with c(theta_h)) into ut."""
        asm_Lu.assemble(tensor=bu)
        asm_u.assemble(tensor=wsol)
        ut.assign(wsol.subfunctions[0])

    def rhs(state, t):
        set_state(*state, t)
        solve_ut()
        asm_Lv.assemble(tensor=bv)
        asm_vt.assemble(tensor=vt_f)
        asm_Lt.assemble(tensor=bt)
        with bt.dat.vec_ro as bb, tht_f.dat.vec_wo as xx:
            Mt_inv.mult(bb, xx)
        return (ut.dat.data_ro.copy(), vt_f.dat.data_ro.copy(), tht_f.dat.data_ro.copy())

    def drug_operator(state, t):
        """(A, F) of the drug equation M C' = F - A C at the acoustic-thermal state at time t."""
        set_state(*state, t)
        asm_aC.assemble(tensor=A_C)
        asm_FC.assemble(tensor=F_Cv)
        return to_csr(A_C), F_Cv.dat.data_ro.copy()

    def sparse_solve(K, r):
        """K x = r by a sparse LU factorization (MUMPS)."""
        A = PETSc.Mat().createAIJ(size=K.shape, csr=(K.indptr, K.indices, K.data), comm=PETSc.COMM_SELF)
        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp.setOperators(A)
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        x, b = A.createVecs()
        b.setArray(r)
        ksp.solve(b, x)
        out = x.getArray().copy()
        for o in (ksp, A, x, b):
            o.destroy()
        return out

    # ---- initial data: projections of Section 3 and Theorem 5.4
    tc.assign(0.0)
    zu, zl = TrialFunctions(W)
    psi0, mu0 = TestFunctions(W)
    w0 = Function(W)
    solve((inner(grad(zu), grad(psi0)) + zl * psi0 + zu * mu0) * dxq
          == (inner(grad(ue), grad(psi0)) + ue * mu0) * dx(degree=qf), w0)
    u.assign(w0.subfunctions[0])
    pv, qv = TrialFunction(Vv), TestFunction(Vv)
    solve(pv * qv * dxq == ve * qv * dx(degree=qf), v)
    ptt, qt = TrialFunction(Vt), TestFunction(Vt)
    solve(L_form(ptt, qt) == L_form(the, qt), th)       # elliptic projection (exact theta: no quadrature issue)
    pcc, qcc = TrialFunction(Vc), TestFunction(Vc)
    solve(pcc * qcc * dxq == Ce * qcc * dx(degree=qf), C)

    # ---- ARK (or RK4) for (u, v, theta), Radau IIA (2 stages, c = 1/3, 1) for C on steps of 3 steps
    # wave bound h/(10 q_u^2) as in the EDG paper; with explicit RK4 for the heat equation also the parabolic bound
    # of the IPDG heat operator (largest eigenvalue about 5 kappa eta_0 (q_theta+1)^2 / h^2, RK4 limit 2.785 / lambda)
    dt_max = DT_FACTOR / N / (10.0 * QU ** 2)
    if EXPLICIT:
        dt_max = min(dt_max, DT_FACTOR * (1.0 / N) ** 2 / (4.0 * KAPPA * ETA0 * (QT + 1) ** 2))
    nsteps = 3 * math.ceil(T / (3 * dt_max))
    dt = T / nsteps
    dtC = 3 * dt
    S = [u.dat.data_ro.copy(), v.dat.data_ro.copy(), th.dat.data_ro.copy()]
    Cn = C.dat.data_ro.copy()
    t = 0.0

    def rk4(S, t):
        k1 = rhs(S, t)
        k2 = rhs([s + 0.5 * dt * k for s, k in zip(S, k1)], t + 0.5 * dt)
        k3 = rhs([s + 0.5 * dt * k for s, k in zip(S, k2)], t + 0.5 * dt)
        k4 = rhs([s + dt * k for s, k in zip(S, k3)], t + dt)
        return [s + dt / 6.0 * (a + 2 * b + 2 * c + d) for s, a, b, c, d in zip(S, k1, k2, k3, k4)]

    # ARK4(3)6L[2]SA: (M_t + gamma dt K_t) is factorized once (gamma = 1/4)
    G = M_t.duplicate(copy=True)
    G.axpy(ARK_AI[1, 1] * dt, K_t)
    ksp_t = PETSc.KSP().create(comm=PETSc.COMM_SELF)
    ksp_t.setOperators(G)
    ksp_t.setType("preonly")
    ksp_t.getPC().setType("lu")
    ksp_t.getPC().setFactorSolverType("mumps")
    xa, xb = G.createVecs()

    def heat_implicit(T_):
        """-M_t^{-1} K_t theta: the implicit heat tendency."""
        xa.setArray(T_)
        K_t.mult(xa, xb)
        Mt_inv.mult(xb, xa)
        return -xa.getArray().copy()

    def heat_stage(r):
        """theta with (M_t + gamma dt K_t) theta = M_t r."""
        xa.setArray(r)
        M_t.mult(xa, xb)
        ksp_t.solve(xb, xa)
        return xa.getArray().copy()

    def ark(S, t):
        kE, kI = [], []
        for i in range(6):
            if i == 0:
                Y = S
            else:
                Y = [S[0] + dt * sum(ARK_AE[i, j] * kE[j][0] for j in range(i)),
                     S[1] + dt * sum(ARK_AE[i, j] * kE[j][1] for j in range(i)),
                     heat_stage(S[2] + dt * sum(ARK_AE[i, j] * kE[j][2] + ARK_AI[i, j] * kI[j] for j in range(i)))]
            kE.append(rhs(Y, t + ARK_C[i] * dt))
            kI.append(heat_implicit(Y[2]))
        return [S[0] + dt * sum(ARK_B[i] * kE[i][0] for i in range(6)),
                S[1] + dt * sum(ARK_B[i] * kE[i][1] for i in range(6)),
                S[2] + dt * sum(ARK_B[i] * (kE[i][2] + kI[i]) for i in range(6))]

    step = rk4 if EXPLICIT else ark

    for _ in range(nsteps // 3):
        S = step(S, t)
        A1, F1 = drug_operator(S, t + dt)                  # stage time t_n + dtC/3
        S = step(S, t + dt)
        S = step(S, t + 2 * dt)
        A2, F2 = drug_operator(S, t + 3 * dt)              # stage time t_n + dtC
        # M K_i = F_i - A_i (C_n + dtC sum_j a_ij K_j), a = [[5/12, -1/12], [3/4, 1/4]]
        K = sp.bmat([[Mc + dtC * 5 / 12 * A1, -dtC / 12 * A1], [dtC * 3 / 4 * A2, Mc + dtC / 4 * A2]], format="csr")
        rhsK = np.concatenate([F1 - A1 @ Cn, F2 - A2 @ Cn])
        Ks = sparse_solve(K.tocsr(), rhsK)
        m = Cn.size
        Cn = Cn + dtC * (0.75 * Ks[:m] + 0.25 * Ks[m:])
        t += dtC
    for o in (ksp_t, G, xa, xb, M_t, K_t):
        o.destroy()
    u.dat.data_wo[:], v.dat.data_wo[:], th.dat.data_wo[:] = S
    C.dat.data_wo[:] = Cn
    tc.assign(t)

    # ---- errors at T
    def l2(e):
        return math.sqrt(assemble(e ** 2 * dx(degree=qf)))

    def l2g(e):
        return math.sqrt(assemble(inner(grad(e), grad(e)) * dx(degree=qf)))

    et = th - the
    dg_t = math.sqrt(l2(et) ** 2 + l2g(et) ** 2
                     + assemble(ETA0 / h * (inner(jump(et, n), jump(et, n)) * dS(degree=qf)
                                            + et ** 2 * ds(degree=qf))))
    err = dict(N=N, h=1.0 / N, steps=nsteps,
               eu=l2(u - ue), eux=l2g(u - ue), ev=l2(v - ve), et=l2(et), etdg=dg_t,
               eC=l2(C - Ce), eCx=l2g(C - Ce))
    return err


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["eu", "eux", "ev", "et", "etdg", "eC", "eCx"]
    for N in NS:
        t0 = time.perf_counter()
        r = run(N)
        r["seconds"] = round(time.perf_counter() - t0, 1)
        with open(OUT / f"N{N}.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["N", "h", "steps", *keys, "seconds"])
            wr.writeheader()
            wr.writerow(r)
        if COMM_WORLD.rank == 0:
            print(f"{TAG} N {N}: " + ", ".join(f"{k} {r[k]:.3e}" for k in keys) + f"  ({r['seconds']} s)", flush=True)
