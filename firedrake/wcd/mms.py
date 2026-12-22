"""Manufactured solutions of the coupled problem on the unit square (2D, mesh.square_mesh; the problem of
WesterveltCD.mms_problem of the Julia code) and the unit cube (3D, mesh.cube_mesh), error norms, rates.

Acoustics: u = cos(omega t) Phi, advanced as u - Phi from the zero state (edg_setup(..., mms=(omega, Phi))).
    square  Phi = cos(2 pi x) sin(2 pi y + pi/2), omega = 2 pi sqrt(2), c = 1 + 0.1 cos(pi x) cos(pi y)
    cube    Phi = cos(pi (x + 0.2)) cos(1.2 pi y - 0.3) cos(1.1 pi (1 - z)), omega = pi sqrt(1 + 1.2^2 + 1.1^2),
            c = 1 + 0.1 cos(pi x) cos(pi y) cos(pi z)
constant alpha (default 1e-9, small alpha only), beta = 0.017; grad Phi.n = 0 on the top side/face, so
WALL and TIP are rigid walls (and the natural tip trace has g_v = 0); ABC with manufactured data on EXT (and SRC).
Transport: C = (1 + 0.5 sin(3 t)) S(x),
    square  S = 1.2 + 0.5 sin(1.5 pi x + 0.3) cos(pi y) + 0.3 y^2
    cube    S = 1.2 + 0.5 sin(1.5 pi x + 0.3) cos(pi y) cos(pi z - 0.4) + 0.3 z^2,
D = D0 (1 + 0.3 x)(1 + gamma_D v^2), D0 = 0.02, gamma_D = 0.06; w = w0 - k_w grad v, w0 = (0.2, -0.3) (cube
(0.2, 0.1, -0.3)), k_w = 0.007; k_C = 0.5; f = C_t + div(w C) - div(D grad C) + k_C C with the exact v;
C_in = C on the tip, total flux g_N = (w C - D grad C).n on WALL, EXT (and SRC); eta0 = eta_fac q_C (q_C + 1)
d_max with d_max = 0.02 (1 + 0.3)(1 + gamma_D omega^2).
Time steps (mms_time_steps): dt_a = T/(n_C M), n_C = ceil(T/(M dt0)), dt0 = acoustic_dt(1/N, q_u, alpha,
c_max = 1.1). Rates: least-squares slope of log(error) against log(h), h = 1/N (meshes N = 15..25 in 2D).
"""
import math
from types import SimpleNamespace

import numpy as np
from firedrake import (Constant, FacetNormal, Function, SpatialCoordinate, as_vector, assemble, cos, dS, div, dot,
                       ds, dx, grad, inner, sin, sqrt)

from .edg import acoustic_dt
from .mesh import EXT, SRC, TIP, WALL, boundary_ids

PI = math.pi


def mms_problem(mesh, q_C, t, alpha=1e-9, k_w=0.007, gamma_D=0.06, eta_fac=10.0):
    """The data of the manufactured problem of the mesh dimension (module docstring) as a struct: acoustic
    (c, alpha, beta, abc, walls, mms, omega, Phi), transport (D0, w0, gamma_D, k_w, k_C, eta0, tip_ids,
    C_in, f, flux_data) and the exact concentration C_exact(t) (t a Constant). t: the acoustic time
    Constant (edg_setup); the transport data are functions of their own time Constant."""
    X = SpatialCoordinate(mesh)
    n = FacetNormal(mesh)
    have = set(boundary_ids(mesh))
    if mesh.geometric_dimension == 2:
        x, y = X[0], X[1]
        omega = 2 * PI * math.sqrt(2.0)
        Phi = cos(2 * PI * x) * sin(2 * PI * y + PI / 2)
        c = 1 + 0.1 * cos(PI * x) * cos(PI * y)
        w0 = (0.2, -0.3)
        absorbing, walls, flux_ids = (EXT,), (WALL, TIP), (EXT, WALL)

        def C_exact(s):
            S = 1.2 + 0.5 * sin(1.5 * PI * x + 0.3) * cos(PI * y) + 0.3 * y ** 2
            return (1 + 0.5 * sin(3 * s)) * S, 1.5 * cos(3 * s) * S
    else:
        x, y, z = X[0], X[1], X[2]
        kx, ky, kz = 1.0, 1.2, 1.1
        omega = PI * math.sqrt(kx * kx + ky * ky + kz * kz)
        Phi = cos(kx * PI * (x + 0.2)) * cos(ky * PI * y - 0.3) * cos(kz * PI * (1 - z))
        c = 1 + 0.1 * cos(PI * x) * cos(PI * y) * cos(PI * z)
        w0 = (0.2, 0.1, -0.3)
        absorbing, walls, flux_ids = (EXT, SRC), (WALL, TIP), (EXT, SRC, WALL)

        def C_exact(s):
            S = 1.2 + 0.5 * sin(1.5 * PI * x + 0.3) * cos(PI * y) * cos(PI * z - 0.4) + 0.3 * z ** 2
            return (1 + 0.5 * sin(3 * s)) * S, 1.5 * cos(3 * s) * S
    ct, st = cos(omega * t), sin(omega * t)
    gPhi_n = dot(grad(Phi), n)
    abc = {b: ((ct - 1.0) * gPhi_n, -omega * st * gPhi_n, -omega * st * Phi) for b in absorbing if b in have}
    D0 = 0.02 * (1 + 0.3 * x)
    w0v = as_vector([Constant(w) for w in w0])
    gD, kw, k_C = Constant(float(gamma_D)), Constant(float(k_w)), 0.5

    def exact(s):
        v, gv = -omega * sin(omega * s) * Phi, -omega * sin(omega * s) * grad(Phi)
        C, Ct = C_exact(s)
        return C, Ct, w0v - kw * gv, D0 * (1 + gD * v * v)

    def f(s):
        C, Ct, w, D = exact(s)
        return Ct + div(w * C) - div(D * grad(C)) + k_C * C

    def g_N(s):
        C, _, w, D = exact(s)
        return dot(w * C - D * grad(C), n)

    d_max = 0.02 * (1 + 0.3) * (1 + gamma_D * omega ** 2)
    return SimpleNamespace(c=c, alpha=alpha, beta=0.017, abc=abc, walls=tuple(b for b in walls if b in have),
                           mms=(omega, Phi), omega=omega, Phi=Phi, D0=D0, w0=w0v, gamma_D=gamma_D, k_w=k_w, k_C=k_C,
                           eta0=eta_fac * q_C * (q_C + 1) * d_max, tip_ids=(TIP,), C_in=lambda s: exact(s)[0], f=f,
                           flux_data={b: g_N for b in flux_ids if b in have}, C_exact=lambda s: C_exact(s)[0])


def mms_time_steps(N, q_u, alpha, T=0.2, M=6, dt_fac=10.0):
    """(n_C, dt_a): n_C CD steps of dt_C = M dt_a = T/n_C (module docstring; h = 1/N)."""
    dt0 = acoustic_dt(1.0 / N, q_u, alpha, c_max=1.1, dt_fac=dt_fac)
    n_C = math.ceil(T / (M * dt0))
    return n_C, T / (n_C * M)


def acoustic_errors(E, U, V, T, degree):
    """erru, errv, errux, errE at time T for the shifted variables (u - Phi against (cos(omega T) - 1) Phi,
    v against -omega sin(omega T) Phi; errE^2 = int 1/2 c^2 |grad e_u|^2 + 1/2 e_v^2)."""
    omega, Phi = E.mms
    u, v = Function(E.Vu), Function(E.Vv)
    u.dat.data_wo[:] = U
    v.dat.data_wo[:] = V
    cT, sT = math.cos(omega * T), math.sin(omega * T)
    e_u = u - (cT - 1.0) * Phi
    ge_u = grad(u) - (cT - 1.0) * grad(Phi)
    e_v = v - (-omega * sT * Phi)
    q = dx(degree=degree)
    return {"erru": float(sqrt(assemble(e_u ** 2 * q))), "errv": float(sqrt(assemble(e_v ** 2 * q))),
            "errux": float(sqrt(assemble(inner(ge_u, ge_u) * q))),
            "errE": float(sqrt(assemble((0.5 * E.c2 * inner(ge_u, ge_u) + 0.5 * e_v ** 2) * q)))}


def c_errors(CD, C_h, C, degree=None):
    """errC = ||C_h - C||, errCx = ||grad_h (C_h - C)||, errCj = (sum_Fint eta ||[[C_h]]||^2 + sum_tip eta
    ||C_h - C||^2)^(1/2), with the exact C (UFL) at the same time."""
    d = 2 * CD.q_C + 8 if degree is None else degree
    e = C_h - C
    n = CD.n
    jC = C_h('+') * n('+') + C_h('-') * n('-')
    jmp = assemble(CD.eta_int * inner(jC, jC) * dS(degree=d))
    for bid in CD.tip_ids:
        jmp += assemble(CD.eta * e * e * ds(bid, degree=d))
    return {"errC": math.sqrt(assemble(e * e * dx(degree=d))),
            "errCx": math.sqrt(assemble(inner(grad(e), grad(e)) * dx(degree=d))), "errCj": math.sqrt(jmp)}


def ls_rate(h, e):
    """Least-squares slope of log(e) against log(h) (the rate of the EDG v4 paper)."""
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])
