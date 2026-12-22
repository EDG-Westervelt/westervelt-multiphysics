"""Pennes heat equation: the EDG acoustics heat the tissue, the temperature enters the drug diffusion
(transport.law_D through cd_setup(..., d_theta=stokes_einstein)). One-way by default; two-way when the acoustic
coefficients are built with materials.thermal from the rise Function used here (edg_setup(..., varying=(rise,)),
edg.edg_refresh after every heat step; the scripts' FEEDBACK). q_fac may then depend on the rise as well: it is in
the load, which is assembled at every step with the rise of the step start.

Unknown: the temperature rise vartheta = theta - theta_a above the arterial (and initial) temperature theta_a,
    rho_cp vartheta_t - div(kappa grad vartheta) + perf vartheta = Q + f,     Q = q_fac v^2,
with perf = w_b rho_b c_b (Pennes perfusion) and the acoustic heat source at the acoustic stage state (v the
EDG v_h, instantaneous: no period average; transport.stage_state). For the code's potential form (p = rho v,
attenuation alpha omega^2/(2 c^3)) the physical factor is q_fac = rho alpha omega^2/c^4 (heat_factor): for a
monochromatic plane wave its period mean is 2 alpha_att I, the absorbed power (the exact dissipation of the
alpha term is (rho alpha/c^2) |grad v|^2; both agree in the period mean of a plane wave, not in standing waves).
f: manufactured forcing only.

For psi in Xh = DG_q (the space of the drug):
    a(T, psi) = sum_K int (kappa grad T.grad psi + perf T psi) + sum_Fint int (eta_F [[T]].[[psi]]
                - {{kappa grad T}}.[[psi]] - {{kappa grad psi}}.[[T]]) + sum_Fdir int (eta_F T psi
                - kappa grad T.n psi - kappa grad psi.n T),
    l(psi) = int (Q + f) psi + sum_Fdir int (eta_F g_D psi - kappa grad psi.n g_D) - sum_Fneu int g_N psi,
SIPG with plain averages, eta_F = eta_fac q (q + 1) kappa_F/h_F (mesh.facet_size), kappa_F the larger one-sided
value of kappa on an interior face, the inside value on a Dirichlet face (eta_fac = transport.ETA_FAC by default).
Boundary: vartheta = g_D (default 0) on the
Dirichlet ids, the flux -kappa grad vartheta.n = g_N (default 0: insulated) on all others. Time step: the Radau
IIA stage system of transport.cd_stage_system with the mass rho_cp, at the same stage times (t_n + dt/3, t_n + dt);
the stage values vartheta_n + dt Y_i are the temperatures of the drug stages (set_theta). The stage matrix does not
change in time: heat_solver assembles it and sets up the preconditioner once, and every step only assembles the
right-hand side and solves (HEAT_SOLVER: the drug's GMRES + ASM/ILU(0); an LU factorisation was about 1.5 times
faster per step on the N = 16 cube at RTOL 1e-8, 0.13 against 0.19 s, but needed 25 GB and does not scale to the
brain mesh).
"""
import math
import numbers
from types import SimpleNamespace

import ufl

from firedrake import (Constant, FunctionSpace, MixedFunctionSpace, TestFunctions, TrialFunctions, dot, dS, ds, dx, grad,
                       max_value)

from .materials import as_coefficient
from .mesh import dg_family, facet_size
from .transport import ETA_FAC, STAGE_SOLVER, _radau_inverse, _term, side_restrictor, stage_solver

KELVIN = 273.15
VOGEL_B, VOGEL_C = 247.8, 140.0     # water viscosity mu = A 10^(B/(T - C)), T in K (Vogel; within about 2.5 %, 0-100 C)
HEAT_SOLVER = STAGE_SOLVER


def heat_factor(rho, alpha, c, omega):
    """q_fac = rho alpha omega^2/c^4 of Q = q_fac v^2 (module docstring); alpha, c: numbers or UFL fields."""
    return rho * alpha * omega ** 2 / c ** 4


def stokes_einstein(rise, theta_a=37.0):
    """D(theta)/D(theta_a) = (T/T_a) mu(T_a)/mu(T) (Stokes-Einstein with the Vogel viscosity of water, T = theta
    + 273.15 K, theta = theta_a + rise): about +2.3 %/K at 37 C; exactly 1 at rise = 0 (written in the rise); a
    number for a number, UFL for UFL."""
    exp = math.exp if isinstance(rise, numbers.Real) else ufl.exp
    Ta = theta_a + KELVIN
    return (1 + rise / Ta) * exp(math.log(10.0) * VOGEL_B * rise / ((Ta - VOGEL_C) * (Ta - VOGEL_C + rise)))


def heat_setup(E, q, rho_cp, kappa, perf, q_fac, dirichlet_ids, g_D=None, f=None, flux_data=None, eta_fac=ETA_FAC,
               shape=None):
    """The heat problem (a struct H) on the mesh of the EDG struct E: degree q, coefficients rho_cp, kappa, perf
    (numbers or UFL fields fixed in time: heat_solver assembles the stage matrix once), q_fac of the source (a number
    0 or a UFL Zero leaves the source out); g_D, f: functions of a time Constant returning UFL expressions (None:
    zero); flux_data {boundary id: function t -> g_N} (manufactured solutions only); eta_fac: the penalty factor
    (module docstring); shape: None or a DG0 field >= 1 that multiplies kappa in the penalty (mesh.shape_factor)."""
    mesh = E.mesh
    H = SimpleNamespace(mesh=mesh, q=q, X=FunctionSpace(mesh, dg_family(mesh), q), rho_cp=as_coefficient(rho_cp),
                        kappa=as_coefficient(kappa), perf=as_coefficient(perf), q_fac=_term(q_fac),
                        pen=Constant(float(eta_fac) * q * (q + 1)), dirichlet_ids=tuple(dirichlet_ids), g_D=g_D, f=f,
                        flux_data=dict(flux_data or {}), degree=2 * q + 2, load_degree=q + 2 * E.q_v + 2, n=E.n)
    kp, km, kb = (side_restrictor(r, mesh)(H.kappa) for r in ("+", "-", None))
    if shape is not None:
        kp, km, kb = kp * shape("+"), km * shape("-"), kb * shape
    H.eta = H.pen * kb / facet_size(mesh)
    H.eta_int = H.pen * max_value(kp, km) / facet_size(mesh, "+")
    return H


def bilinear(H, T, psi):
    """a(T, psi) (module docstring)."""
    n, k, d = H.n, H.kappa, H.degree
    kp, km, kb = (side_restrictor(r, H.mesh)(k) for r in ("+", "-", None))
    a = (k * dot(grad(T), grad(psi)) + H.perf * T * psi) * dx(degree=d)
    jT = T('+') * n('+') + T('-') * n('-')
    jpsi = psi('+') * n('+') + psi('-') * n('-')
    avg_kgT = 0.5 * (kp * grad(T)('+') + km * grad(T)('-'))
    avg_kgpsi = 0.5 * (kp * grad(psi)('+') + km * grad(psi)('-'))
    a += (H.eta_int * dot(jT, jpsi) - dot(avg_kgT, jpsi) - dot(avg_kgpsi, jT)) * dS(degree=d)
    for bid in H.dirichlet_ids:
        a += (H.eta * T * psi - kb * dot(grad(T), n) * psi - kb * dot(grad(psi), n) * T) * ds(bid, degree=d)
    return a


def load(H, psi, stage):
    """l(psi) at the acoustic stage state `stage` (its v and time Constant t); 0 if it has no terms (q_fac
    left out and no data)."""
    n, dl = H.n, H.load_degree
    kb = side_restrictor(None, H.mesh)(H.kappa)
    L = 0
    if H.q_fac is not None and not isinstance(H.q_fac, ufl.constantvalue.Zero):
        L += H.q_fac * stage.v * stage.v * psi * dx(degree=dl)
    if H.f is not None:
        L += H.f(stage.t) * psi * dx(degree=dl)
    if H.g_D is not None:
        g = H.g_D(stage.t)
        for bid in H.dirichlet_ids:
            L += (H.eta * g * psi - kb * dot(grad(psi), n) * g) * ds(bid, degree=dl)
    for bid, gN in H.flux_data.items():
        L += -gN(stage.t) * psi * ds(bid, degree=dl)
    return L


def heat_stage_system(H, theta, dt, stages):
    """(a, L): the Radau IIA stage system for Y = (Y_1, Y_2) from vartheta_n = theta, the step dt and the two
    acoustic stages (transport.stage_state), as transport.cd_stage_system with the mass rho_cp."""
    Ainv = _radau_inverse()
    Z = MixedFunctionSpace([H.X, H.X])
    Yt, Psi = list(TrialFunctions(Z)), list(TestFunctions(Z))
    dtc = Constant(dt)
    a, L = 0, 0
    for i in range(2):
        for j in range(2):
            if Ainv[i, j] != 0.0:
                a = a + float(Ainv[i, j]) * (H.rho_cp * Yt[j] * Psi[i] * dx(degree=H.degree))
        a = a + dtc * bilinear(H, Yt[i], Psi[i])
        L = L + load(H, Psi[i], stages[i]) - bilinear(H, theta, Psi[i])
    return a, L


def heat_solver(H, theta, dt, stages, rtol=None):
    """The stage solver of the heat equation (transport.stage_solver with J fixed and HEAT_SOLVER, ksp_rtol = rtol
    if given)."""
    parameters = HEAT_SOLVER if rtol is None else dict(HEAT_SOLVER, ksp_rtol=rtol)
    return stage_solver(*heat_stage_system(H, theta, dt, stages), fixed=True, parameters=parameters, prefix="heat_")


def set_theta(stages, theta, Y, dt):
    """The stage temperatures vartheta_n + dt Y_i into the drug stages (stage.theta; arrays of owned dofs)."""
    for s, y in zip(stages, Y):
        s.theta.dat.data_wo[:] = theta.dat.data_ro + dt * y
