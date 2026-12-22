"""The fused EDG right-hand side (internal; called by edg.edg_setup and edg.edg_rhs).

Same scheme and quadrature as the forms of edg.py. One evaluation runs four kernels:
1. the cell part of the v-equation, -(c^2 grad phi.grad u + alpha grad phi.grad v), with c^2 and alpha read
   at the quadrature points; the manufactured forcing is four precomputed load vectors combined with their
   time factors in kernel 3;
2. one facet form with the exterior face terms of both equations, tested with a 2-vector Psi in V_u (Psi[0]: the
   v-equation terms, restricted to V_v by I^T in kernel 3; Psi[1]: the u-equation terms);
2b. one hand-written C kernel per interior facet (_face_code) with the interior face terms (edg.py: dS_flux,
   dS_dv, dS), the same rule as the forms (make_quadrature of the reference facet, degree d_std). Per side r the
   normal-derivative rows of the V_v and V_u bases (reference gradients . K_r n_r), the traces v_r and
   g_r = (c^2 grad u + alpha grad v)_r . n_r; per point J = g_+ + g_-, v*, the penalty and
   F*.n_+ = w_+ g_+ - w_- g_- - pen (v_+ - v_-) ((w_+, w_-) = (1 - theta, theta) if '+' is element 1), the
   v-equation tested in V_v, the u-equation in V_u, into bfv, bfu. Per facet K n of both sides, the facet scale,
   the side flag and c^2, alpha of both cells at the points (continuous material: the '+' point values on both
   sides; one-sided: edg.face_coefficients) come from one batched one-point TSFC assembly at setup (_face_data);
   theta, tau, lambda_u, lambda_v from their Constants on every call;
3. one generated C kernel per cell: R_v = b_cell + I^T B_0 + bfv (I the prolongation V_v -> V_u), the element
   solve M(v_h) v_t = R_v by Chebyshev iteration (Saad Alg. 12.1; preconditioner the constant-weight mass
   M0, per-cell bounds [min, max](1 - 2 beta v) over the quadrature points, a-priori step count for the
   tolerance 1e-14, no inner products; sum factorisation on quadrilaterals), and u_t = I v + (A^{-1})_uu (B_1 + bfu)
   (A the element matrix of the u-equation with the mean-value constraint; its (u,u) inverse block computed
   once per cell in C). Raises if 1 - 2 beta v_h <= 0 at a quadrature point, or below E.a_floor (edg_setup).
Requirements: affine triangles, quadrilaterals or tetrahedra (hexahedra and mixed meshes would need TSFC's facet
orientation), V_v a subspace of V_u (q_v = q_u - 1), c and alpha independent of the data time t (the interior
face values are read at setup, and again by fused_refresh when E.varying Functions changed: edg.edg_refresh),
interior face terms on all interior facets (no dS(id)).
"""
import math
import warnings
from types import SimpleNamespace

import numpy as np
from finat.element_factory import as_fiat_cell
from finat.point_set import PointSet
from finat.quadrature import QuadratureRule, make_quadrature
from finat.ufl import FiniteElement, TensorElement
from firedrake import (Cofunction, Function, FunctionSpace, JacobianDeterminant, JacobianInverse, TensorFunctionSpace,
                       TestFunction, VectorFunctionSpace, as_vector, assemble, conditional, dot, dS, grad, inner, dx)
from firedrake.assemble import get_assembler
from mpi4py import MPI
from pyop2 import op2
from ufl import replace
from ufl.algorithms.analysis import extract_type

from .edg import check_face_weights, face_coefficients, force_factors, term, total
from .materials import is_spatially_constant, quadrature_function
from .mesh import dg_family

CHEB_MAX_STEPS = 100000
TOL = 1e-14


def _carr(name, a):
    a = np.asarray(a, dtype=float).ravel()
    return f"static const double {name}[{a.size}] = {{{','.join(repr(float(x)) for x in a)}}};\n"


def _rule_weights(rule):
    """Weights of a FInAT rule, flattened like its points (tensor rules: Kronecker)."""
    if hasattr(rule, "factors"):
        W = np.asarray(rule.factors[0].weights, dtype=float)
        for f in rule.factors[1:]:
            W = np.kron(W, np.asarray(f.weights, dtype=float))
        return W
    return np.asarray(rule.weights, dtype=float)


def _prolongation(ev, eu, pts):
    """I with phi_v = sum_j I[j, i] psi_j (the V_v basis in the V_u basis), exact since V_v is in V_u."""
    key = (0,) * (np.asarray(pts).shape[1] if np.asarray(pts).ndim == 2 else 1)
    Ev, Eu = ev.tabulate(0, pts)[key].T, eu.tabulate(0, pts)[key].T
    I, *_ = np.linalg.lstsq(Eu, Ev, rcond=None)
    if np.abs(Eu @ I - Ev).max() > 1e-11:
        raise RuntimeError("V_v is not contained in V_u")
    return I


def _tp_helpers(A, m, n):
    """y = A x A^T (fwd, n x n -> m x m) and x = A^T y A (bwd) for a 1D matrix A (m x n)."""
    return f"""
static inline void tp_fwd_{A}(const double *restrict x, double *restrict y, double *restrict T)
{{
  for (int p = 0; p < {m}; p++) for (int b = 0; b < {n}; b++) {{ double s = 0.0;
    for (int a = 0; a < {n}; a++) s += {A}[p*{n}+a]*x[a*{n}+b]; T[p*{n}+b] = s; }}
  for (int p = 0; p < {m}; p++) for (int q = 0; q < {m}; q++) {{ double s = 0.0;
    for (int b = 0; b < {n}; b++) s += T[p*{n}+b]*{A}[q*{n}+b]; y[p*{m}+q] = s; }}
}}
static inline void tp_bwd_{A}(const double *restrict y, double *restrict x, double *restrict T)
{{
  for (int a = 0; a < {n}; a++) for (int q = 0; q < {m}; q++) {{ double s = 0.0;
    for (int p = 0; p < {m}; p++) s += {A}[p*{n}+a]*y[p*{m}+q]; T[a*{m}+q] = s; }}
  for (int a = 0; a < {n}; a++) for (int b = 0; b < {n}; b++) {{ double s = 0.0;
    for (int q = 0; q < {m}; q++) s += T[a*{m}+q]*{A}[q*{n}+b]; x[a*{n}+b] = s; }}
}}
"""


def _dense_helpers(A, m, n):
    """y = A x (fwd, n -> m) and x = A^T y (bwd) for a dense matrix A (m x n)."""
    return f"""
static inline void dn_fwd_{A}(const double *restrict x, double *restrict y)
{{
  for (int p = 0; p < {m}; p++) {{ double s = 0.0;
    for (int i = 0; i < {n}; i++) s += {A}[p*{n}+i]*x[i]; y[p] = s; }}
}}
static inline void dn_bwd_{A}(const double *restrict y, double *restrict x)
{{
  for (int i = 0; i < {n}; i++) x[i] = 0.0;
  for (int p = 0; p < {m}; p++) {{ const double yp = y[p];
    for (int i = 0; i < {n}; i++) x[i] += {A}[p*{n}+i]*yp; }}
}}
"""


def _inverse_code(PHI, DU, W, nq, nu, gdim):
    """C kernel: per cell the packed upper triangle of the (u,u) block of A_e^{-1}, A_e the element matrix
    of int c^2 grad(u_t).grad(psi) + lambda psi + u_t mu (multiplier row/column on the reference cell;
    Gauss-Jordan elimination with partial pivoting)."""
    n = nu + 1
    dn, gn, ln = ("DXU", "DYU", "DZU")[:gdim], ("gx", "gy", "gz")[:gdim], ("a", "b", "e")[:gdim]
    code = ("#include <math.h>\n" + _carr("WS", W) + "".join(_carr(dn[i], DU[i]) for i in range(gdim))
            + _carr("BREF", PHI.T @ W))
    g_decl = ", ".join(f"{g}[{nq * nu}]" for g in gn)
    g_load = ", ".join(f"{ln[i]} = {dn[i]}[q*{nu}+i]" for i in range(gdim))
    g_set = " ".join(f"{gn[k]}[q*{nu}+i] = " + " + ".join(f"K[{i * gdim + k}]*{ln[i]}" for i in range(gdim))
                     + ";" for k in range(gdim))
    g_dot = " + ".join(f"{g}[q*{nu}+i]*{g}[q*{nu}+j]" for g in gn)
    return code + f"""
void edg_ainv(double *restrict Ap, const double *restrict K, const double *restrict Jinv,
              const double *restrict c2)
{{
  /* physical gradients grad psi = K^T grad_ref psi, K = J^{{-1}} (row-major) */
  double {g_decl}, A[{n * n}], X[{n * n}];
  const double det = 1.0/Jinv[0];
  for (int q = 0; q < {nq}; q++) for (int i = 0; i < {nu}; i++) {{
    const double {g_load};
    {g_set} }}
  for (int i = 0; i < {nu}; i++) for (int j = i; j < {nu}; j++) {{
    double s = 0.0;
    for (int q = 0; q < {nq}; q++)
      s += WS[q]*c2[q]*({g_dot});
    A[i*{n}+j] = det*s; A[j*{n}+i] = det*s; }}
  for (int i = 0; i < {nu}; i++) {{ A[i*{n}+{nu}] = BREF[i]; A[{nu}*{n}+i] = BREF[i]; }}
  A[{nu}*{n}+{nu}] = 0.0;
  /* X = A^{{-1}}: Gauss-Jordan with partial pivoting */
  for (int i = 0; i < {n * n}; i++) X[i] = 0.0;
  for (int i = 0; i < {n}; i++) X[i*{n}+i] = 1.0;
  for (int k = 0; k < {n}; k++) {{
    int p = k; double amax = fabs(A[k*{n}+k]);
    for (int i = k + 1; i < {n}; i++) if (fabs(A[i*{n}+k]) > amax) {{ amax = fabs(A[i*{n}+k]); p = i; }}
    if (p != k) for (int j = 0; j < {n}; j++) {{
      double t = A[k*{n}+j]; A[k*{n}+j] = A[p*{n}+j]; A[p*{n}+j] = t;
      t = X[k*{n}+j]; X[k*{n}+j] = X[p*{n}+j]; X[p*{n}+j] = t; }}
    const double d = 1.0/A[k*{n}+k];
    for (int j = 0; j < {n}; j++) {{ A[k*{n}+j] *= d; X[k*{n}+j] *= d; }}
    for (int i = 0; i < {n}; i++) if (i != k) {{
      const double l = A[i*{n}+k];
      if (l != 0.0) for (int j = 0; j < {n}; j++) {{ A[i*{n}+j] -= l*A[k*{n}+j]; X[i*{n}+j] -= l*X[k*{n}+j]; }} }}
  }}
  {{ int m = 0;
    for (int i = 0; i < {nu}; i++) for (int j = i; j < {nu}; j++) Ap[m++] = X[i*{n}+j]; }}
}}
"""


def _tsfc_round(t):
    """TSFC's rounding of literal tables (gem.optimise.literal_rounding: entries within 1e-15 of a one-decimal
    number become that number), so that the face tables equal TSFC's."""
    t = np.asarray(t, dtype=float)
    one = np.round(t, 1)
    one[one == 0] = 0.0
    return np.where(np.abs(t - one) < np.finfo(float).resolution, one, t)


def _face_tables(fiat_el, cell, pts):
    """Basis values B[f, q, i] and reference gradients D[f, q, d, i] at the facet rule points pts mapped into the
    reference cell through local facet f (FIAT entity transform; as TSFC, no permutation on these cells)."""
    td = cell.get_spatial_dimension()
    tabs = [fiat_el.tabulate(1, pts, entity=(td - 1, f)) for f in range(len(cell.get_topology()[td - 1]))]
    B = np.array([_tsfc_round(t[(0,) * td].T) for t in tabs])
    D = np.array([[_tsfc_round(t[tuple(int(j == d) for j in range(td))].T) for d in range(td)] for t in tabs])
    return B, D.transpose(0, 2, 1, 3)


def _face_code(E, pts, W):
    """C kernel of step 2b (module docstring), per interior facet; per-facet data G as built by _face_data."""
    cell = as_fiat_cell(E.mesh.ufl_cell())
    td = cell.get_spatial_dimension()
    PV, DV = _face_tables(E.Vv.finat_element.fiat_equivalent, cell, pts)
    DU = _face_tables(E.Vu.finat_element.fiat_equivalent, cell, pts)[1]
    nq, nv, nu = PV.shape[1], PV.shape[2], DU.shape[3]

    def dn(tab, n, i):
        return " + ".join(f"K[{d}]*{tab}[(q*{td} + {d})*{n} + {i}]" for d in range(td))
    return ("#include <stdint.h>\n" + _carr("FW", W) + _carr("FPV", PV) + _carr("FDV", DV) + _carr("FDU", DU) + f"""
/* FW: facet rule weights; per local facet f and point q: FPV[f][q][i] V_v values, FDV[f][q][d][i] V_v and
   FDU[f][q][d][j] V_u reference gradients */
void edg_face(double *restrict bfv, double *restrict bfu, const double *restrict u, const double *restrict v,
              const double *restrict G, const double *restrict fl, const uint32_t *restrict lf)
{{
  /* G = [K n ('+'), K n ('-'), detJF, side flag, per point (c2+, c2-, alpha+, alpha-)], fl = (theta, tau,
     lambda_u, lambda_v); side r = 0 ('+'), 1 ('-'): dofs r*n.. of u, v, bfv, bfu, local facet lf[r] */
  const double th = fl[0], tau = fl[1], lu = fl[2], lv = fl[3], detJF = G[{2 * td}];
  const int s = G[{2 * td + 1}] != 0.0;
  const double *restrict coef = G + {2 * td + 2};
  double dnv[2][{nq * nv}], dnu[2][{nq * nu}], vq[2][{nq}], gq[2][{nq}];
  /* d_n rows of the bases (reused by the tests), traces v_r, g_r = c2_r d_n u_r + alpha_r d_n v_r (basis loops
     unrolled up to 64: on tetrahedra clang otherwise leaves scalar remainders, 14 % slower at q_u = 3) */
  for (int r = 0; r < 2; r++) {{
    const double *restrict K = G + r*{td}, *restrict vd = v + r*{nv}, *restrict ud = u + r*{nu};
    const double *restrict pv = FPV + lf[r]*{nq * nv}, *restrict dv = FDV + lf[r]*{nq * td * nv};
    const double *restrict du = FDU + lf[r]*{nq * td * nu};
    for (int q = 0; q < {nq}; q++) {{
      double *restrict rv = dnv[r] + q*{nv}, *restrict ru = dnu[r] + q*{nu};
      double vr = 0.0, dvn = 0.0, dun = 0.0;
#pragma GCC unroll 64
      for (int i = 0; i < {nv}; i++) {{
        const double t = {dn("dv", nv, "i")}; rv[i] = t; vr += pv[q*{nv} + i]*vd[i]; dvn += t*vd[i]; }}
#pragma GCC unroll 64
      for (int j = 0; j < {nu}; j++) {{
        const double t = {dn("du", nu, "j")}; ru[j] = t; dun += t*ud[j]; }}
      vq[r][q] = vr; gq[r][q] = coef[4*q + r]*dun + coef[4*q + 2 + r]*dvn;
    }}
  }}
  /* per point: weights of the test rows phi_+ (wv; phi_-: -wv), d_n phi_r (wdv), d_n psi_r (wdu), w = w_q detJF */
  double wv[{nq}], wdv[2][{nq}], wdu[2][{nq}];
  for (int q = 0; q < {nq}; q++) {{
    const double vp = vq[0][q], vm = vq[1][q], gp = gq[0][q], gm = gq[1][q];
    const double wp = s ? 1.0 - th : th, wm = s ? th : 1.0 - th;
    const double vs = th*(s ? vp : vm) + (1.0 - th)*(s ? vm : vp) - tau*(gp + gm);
    const double pen = 0.5*(coef[4*q] + coef[4*q + 1])*lu + 0.5*(coef[4*q + 2] + coef[4*q + 3])*lv;
    const double w = FW[q]*detJF, dp = w*(vs - vp), dm = w*(vs - vm);
    wv[q] = w*(wp*gp - wm*gm - pen*(vp - vm));
    wdv[0][q] = coef[4*q + 2]*dp; wdv[1][q] = coef[4*q + 3]*dm;
    wdu[0][q] = coef[4*q]*dp; wdu[1][q] = coef[4*q + 1]*dm;
  }}
  /* tests: v-equation in V_v (two FMAs per entry), u-equation in V_u */
  for (int r = 0; r < 2; r++) {{
    const double *restrict pv = FPV + lf[r]*{nq * nv};
    double *restrict ov = bfv + r*{nv}, *restrict ou = bfu + r*{nu};
    for (int q = 0; q < {nq}; q++) {{
      const double sv = r ? -wv[q] : wv[q], sdv = wdv[r][q], sdu = wdu[r][q];
      const double *restrict p = pv + q*{nv}, *restrict d = dnv[r] + q*{nv}, *restrict e = dnu[r] + q*{nu};
#pragma GCC unroll 64
      for (int i = 0; i < {nv}; i++) {{ ov[i] += sv*p[i]; ov[i] += sdv*d[i]; }}
#pragma GCC unroll 64
      for (int j = 0; j < {nu}; j++) ou[j] += sdu*e[j];
    }}
  }}
}}
""")


def _face_data(E, pts):
    """Per owned interior facet (rows in the order of mesh.interior_facets.set): [K n ('+'), K n ('-') (K = J^{-1},
    tdim each), detJF ('+', TSFC's facet scale), side flag (1: '+' is element 1), per rule point (c2+, c2-,
    alpha+, alpha-)], as TSFC evaluates them in the face forms: one assembly with one one-point integral per rule
    point into a vector HDiv Trace P0 space, divided by the facet scale (the component of 1)."""
    mesh = E.mesh
    td, nq = mesh.topological_dimension, len(pts)
    Kn = dot(JacobianInverse(mesh), E.n)
    head = [Kn[d]('+') for d in range(td)] + [Kn[d]('-') for d in range(td)] + [conditional(E.one, 1.0, 0.0)]
    coef = list(face_coefficients(E)) if E.fv.one_sided else [E.c2('+'), E.alpha('+')]
    nh, nc = len(head), len(coef)
    T = VectorFunctionSpace(mesh, "HDiv Trace", 0, dim=nh + nq * (nc + 1))
    w = TestFunction(T)
    forms = []
    for q, xi in enumerate(pts):
        o = nh + q * (nc + 1)
        e = w[o]('+') + sum(ck * w[o + 1 + k]('+') for k, ck in enumerate(coef))
        if q == 0:
            e = e + sum(hk * w[k]('+') for k, hk in enumerate(head))
        forms.append(e * dS(scheme=QuadratureRule(PointSet(np.asarray([xi])), np.array([1.0]))))
    with warnings.catch_warnings():         # UFL's note on the QuadratureRule metadata (harmless)
        warnings.filterwarnings("ignore", message="Applying str")
        b = np.asarray(assemble(total(*forms)).dat.data_ro).reshape(-1, nh + nq * (nc + 1))
    IF = mesh.interior_facets
    nown = IF.set.size
    m = T.interior_facet_node_map().values[:nown]
    lf = IF.local_facet_dat.data_ro[:nown]
    node = m[np.arange(nown), lf[:, 0]]
    if not np.array_equal(node, m[np.arange(nown), m.shape[1] // 2 + lf[:, 1]]) or (nown and node.max() >= len(b)):
        raise RuntimeError("interior facet trace dofs: '+' and '-' cells disagree, or an owned facet has a halo dof")
    b = b[node]
    s0 = b[:, nh]
    G = np.empty((nown, 2 * td + 2 + 4 * nq))
    G[:, :2 * td] = b[:, :2 * td] / s0[:, None]
    G[:, 2 * td] = s0
    G[:, 2 * td + 1] = b[:, 2 * td] > 0.5 * s0
    for q in range(nq):
        o = nh + q * (nc + 1)
        vals = b[:, o + 1:o + 1 + nc] / b[:, o][:, None]
        G[:, 2 * td + 2 + 4 * q:2 * td + 6 + 4 * q] = vals if nc == 4 else vals[:, [0, 0, 1, 1]]
    return G


def _kernel_code(E, rule, nv, nu, force):
    """C kernel of step 3 (module docstring): R_v, Chebyshev mass solve, u_t."""
    W = _rule_weights(rule)
    fiat_v, fiat_u = E.Vv.finat_element.fiat_equivalent, E.Vu.finat_element.fiat_equivalent
    pts = rule.point_set.points
    Phi = fiat_v.tabulate(0, pts)[(0,) * np.asarray(pts).shape[1]].T          # (nq, nv), basis at the points
    nq = Phi.shape[0]
    M0 = Phi.T @ (W[:, None] * Phi)
    I = _prolongation(fiat_v, fiat_u, pts)                                     # (nu, nv)
    # sum factorisation on quadrilaterals, when the 1D factors reproduce the 2D tables
    fv_, fu_ = (getattr(V.finat_element, "product", None) for V in (E.Vv, E.Vu))
    PA = I1 = None
    if fv_ is not None and fu_ is not None and hasattr(rule, "factors") and len(rule.factors) == 2:
        tv = [f.fiat_equivalent for f in fv_.factors]
        tu = [f.fiat_equivalent for f in fu_.factors]
        m1 = [np.asarray(r.point_set.points) for r in rule.factors]
        A0, A1 = tv[0].tabulate(0, m1[0])[(0,)].T, tv[1].tabulate(0, m1[1])[(0,)].T
        J0, J1 = _prolongation(tv[0], tu[0], m1[0]), _prolongation(tv[1], tu[1], m1[1])
        if (np.array_equal(A0, A1) and np.abs(np.kron(A0, A1) - Phi).max() == 0.0
                and np.abs(J0 - J1).max() < 1e-14 and np.abs(np.kron(J0, J1) - I).max() < 1e-12):
            PA, I1 = A0, J0
    code = "#include <math.h>\n" + _carr("W", W)
    T = 1
    if PA is not None:
        m, n1 = PA.shape
        code += _carr("PA", PA) + _carr("PU", I1) + _tp_helpers("PA", m, n1) + _tp_helpers("PU", *I1.shape)
        T = max(m * n1, I1.shape[0] * I1.shape[1])
        prol, restr = "tp_fwd_PU(v, z, T);", "tp_bwd_PU(z, r, T);"
        evq, evqT = "tp_fwd_PA({x}, y, T);", "tp_bwd_PA(y, {x}, T);"
    else:
        code += _carr("PHI", Phi) + _carr("IU", I) + _dense_helpers("PHI", nq, nv) + _dense_helpers("IU", nu, nv)
        prol, restr = "dn_fwd_IU(v, z);", "dn_bwd_IU(z, r);"
        evq, evqT = "dn_fwd_PHI({x}, y);", "dn_bwd_PHI(y, {x});"
    if np.abs(M0 - np.diag(np.diag(M0))).max() <= 1e-13 * np.abs(np.diag(M0)).max():
        code += _carr("DINV", 1.0 / np.diag(M0))
        pre = f"for (int i = 0; i < {nv}; i++) {{z}}[i] = DINV[i]*{{r}}[i];"
    else:
        code += _carr("M0I", np.linalg.inv(M0)) + _dense_helpers("M0I", nv, nv)
        pre = "dn_fwd_M0I({r}, {z});"
    decl = ["double *restrict out_v", "double *restrict ut", "const double *restrict bc"]
    if force:
        decl += ["const double *restrict F", "const double *restrict th"]
    decl += ["const double *restrict B", "const double *restrict bfv", "const double *restrict bfu",
             "const double *restrict v", "const double *restrict b2", "const double *restrict Jinv",
             "double *restrict gmin", "double *restrict stats", "const double *restrict Ap"]
    fline = ("" if not force else
             "    b += th[0]*F[4*i]; b += th[1]*F[4*i+1]; b += th[2]*F[4*i+2]; b += th[3]*F[4*i+3];\n")
    apply_M = f"""{evq.format(x="d")}
    for (int q = 0; q < {nq}; q++) y[q] *= cq[q];
    {evqT.format(x="Md")}"""
    L = math.acosh(1.0 / TOL)
    return code + f"""
void edg_fused({", ".join(decl)})
{{
  double r[{nv}], z[{max(nu, nv)}], T[{T}], bu[{nu}];
  (void)T;
  /* R_v = b_cell + sum_k theta_k F_k + I^T B[:,0] (exterior faces) + bfv (interior faces, kernel 2b) */
  for (int j = 0; j < {nu}; j++) z[j] = B[2*j];
  {restr}
  for (int i = 0; i < {nv}; i++) {{
    double b = bc[i] + bfv[i];
{fline}    r[i] += b; }}
  /* u_t = I v + (A^{{-1}})_uu bu, bu = B[:,1] + bfu (exterior + interior faces), packed upper triangle */
  for (int j = 0; j < {nu}; j++) bu[j] = B[2*j+1] + bfu[j];
  {prol}
  for (int i = 0; i < {nu}; i++) ut[i] = z[i];
  {{ int k = 0;
    for (int i = 0; i < {nu}; i++) {{
      const double bi = bu[i]; double s = Ap[k++]*bi;
      for (int j = i + 1; j < {nu}; j++) {{ const double a = Ap[k++]; s += a*bu[j]; ut[j] += a*bi; }}
      ut[i] += s; }} }}

  /* weights (1 - 2 beta v) W at the quadrature points, per-cell bounds */
  double y[{nq}], cq[{nq}], x[{nv}], d[{nv}], Md[{nv}], zz[{nv}];
  (void)d; (void)Md; (void)zz;
  double amin = 1e300, amax = -1e300;
  {evq.format(x="v")}
  for (int q = 0; q < {nq}; q++) {{ const double a = 1.0 - b2[q]*y[q];
    amin = a < amin ? a : amin; amax = a > amax ? a : amax; cq[q] = a*W[q]; }}
  if (amin < gmin[0]) gmin[0] = amin;

  /* Chebyshev iteration (Saad, Alg. 12.1), x0 = 0; n steps reduce the residual by
     1/cosh(n acosh(theta/delta)) <= tol, no inner products */
  for (int i = 0; i < {nv}; i++) x[i] = 0.0;
  if (amin <= 0.0) {{ stats[2] += 1.0; }}
  else {{
    const double theta = 0.5*(amax + amin);
    double delta = 0.5*(amax - amin);
    if (delta < 1e-15*theta) delta = 1e-15*theta;
    const double s1 = theta/delta;
    const double nreal = ceil({L!r}/acosh(s1));
    int nst = nreal < 1.0 ? 1 : (int)nreal;
    if (nreal > {CHEB_MAX_STEPS}) {{ stats[1] += 1.0; nst = 1; }}
    stats[0] += nst - 1;
    double rho = 1.0/s1;
    {pre.format(r="r", z="zz")}
    for (int i = 0; i < {nv}; i++) d[i] = zz[i]/theta;
    for (int st = 1; st <= nst; st++) {{
      for (int i = 0; i < {nv}; i++) x[i] += d[i];
      if (st == nst) break;
      {apply_M}
      for (int i = 0; i < {nv}; i++) r[i] -= Md[i];
      {pre.format(r="r", z="zz")}
      const double rhon = 1.0/(2.0*s1 - rho);
      const double c1 = rhon*rho, c2 = 2.0*rhon/delta;
      for (int i = 0; i < {nv}; i++) d[i] = c1*d[i] + c2*zz[i];
      rho = rhon;
    }}
  }}

  const double ji = Jinv[0];
  for (int i = 0; i < {nv}; i++) out_v[i] = ji*x[i];
}}
"""


def fused_setup(E):
    """Kernel data of the fused right-hand side of the EDG struct E (module docstring)."""
    mesh = E.mesh
    gdim = mesh.geometric_dimension
    # requirements of kernel 2b (module docstring; affine cells are checked below)
    if mesh.ufl_cell().cellname not in ("triangle", "quadrilateral", "tetrahedron"):
        raise ValueError("the fused right-hand side needs triangles, quadrilaterals or tetrahedra")
    if extract_type(E.c2 + E.alpha, type(E.t)) & {E.t}:
        raise ValueError("c and alpha must not depend on the data time t (their face values are read once at setup)")
    for k, t in (("dS_flux", E.Lv_terms["dS_flux"]), ("dS_dv", E.Lv_terms["dS_dv"]), ("dS", E.Lu_terms["dS"])):
        for itg in t.integrals() if t is not None else ():
            if (itg.integral_type() != "interior_facet" or itg.subdomain_id() not in ("everywhere", "otherwise")
                    or itg.metadata().get("quadrature_degree") != E.d_std):
                raise ValueError(f"interior face term {k}: the face kernel needs dS(degree=d_std) on every facet")
    F = SimpleNamespace()
    # coefficients at the quadrature points (spatially constant ones are used as they are); requad: the
    # quadrature Functions with their expressions, interpolated again by fused_refresh
    c2q = E.c2 if is_spatially_constant(E.c2) else quadrature_function(E.c2, mesh, E.d_std, name="c2_q")
    alq = E.alpha if is_spatially_constant(E.alpha) else quadrature_function(E.alpha, mesh, E.d_std, name="alpha_q")
    F.b2 = quadrature_function(2 * E.beta, mesh, E.d_hi, name="two_beta_q")
    F.c2_std = c2q if isinstance(c2q, Function) else quadrature_function(E.c2, mesh, E.d_std, name="c2_std")
    F.requad = [(f, e) for f, e in ((c2q, E.c2), (alq, E.alpha), (F.b2, 2 * E.beta)) if isinstance(f, Function)]
    if F.c2_std is not c2q:
        F.requad.append((F.c2_std, E.c2))
    if E.varying and not is_spatially_constant(E.c):     # for the sign check of fused_refresh only
        F.requad.append((quadrature_function(E.c, mesh, E.d_std, name="c_q"), E.c))

    # 1. cell part of the v-equation
    phi = TestFunction(E.Vv)
    F.b_cell = Cofunction(E.Vv.dual())
    F.cell_asm = get_assembler(term(-(c2q * inner(grad(phi), grad(E.u)) + alq * inner(grad(phi), grad(E.v))),
                                    dx(degree=E.d_std)))
    F.Fdat = F.theta = None
    if E.force_parts is not None:
        F.Fdat = Function(VectorFunctionSpace(mesh, dg_family(mesh), E.q_v, dim=4), name="force_parts")
        for k, fm in enumerate(E.force_parts):
            F.Fdat.dat.data_wo[:, k] = 0.0 if fm is None else assemble(fm).dat.data_ro
        F.theta = op2.Global(4, [0.0] * 4, dtype=float, comm=mesh.comm)

    # 2. the exterior face terms of both equations in one form (none: F.B stays zero)
    VV = VectorFunctionSpace(mesh, dg_family(mesh), E.q_u, dim=2)
    Psi = TestFunction(VV)
    ext = [replace(t, {E.L_v.arguments()[0]: Psi[0]}) for k, t in E.Lv_terms.items()
           if t is not None and k not in ("vol", "force", "dS_flux", "dS_dv")]
    ext += [replace(t, {E.L_u.arguments()[0]: as_vector((Psi[1], 0))}) for k, t in E.Lu_terms.items()
            if t is not None and k not in ("vol", "mean", "dS")]
    F.B = Cofunction(VV.dual())
    F.B.dat.zero()
    F.facet_asm = get_assembler(total(*ext)) if ext else None

    # 2b. the interior face terms: hand-written kernel over the interior facets
    cell = as_fiat_cell(mesh.ufl_cell())
    frule = make_quadrature(cell.construct_subcomplex(cell.get_spatial_dimension() - 1), E.d_std)
    fpts = np.asarray(frule.point_set.points, dtype=float)
    IF = mesh.interior_facets
    F.fpts = fpts
    G = _face_data(E, fpts)
    F.face_data = op2.Dat(op2.DataSet(IF.set, G.shape[1]), dtype=float, name="face_data")
    F.face_data.data[:] = G
    F.flux = op2.Global(4, [1.0] * 4, dtype=float, comm=mesh.comm)
    F.bfv, F.bfu = Function(E.Vv, name="b_face_v"), Function(E.Vu, name="b_face_u")
    F.face_code = _face_code(E, fpts, np.asarray(frule.weights, dtype=float))
    F.face_kernel = op2.ParLoop(op2.Kernel(F.face_code, "edg_face"), IF.set,
                                F.bfv.dat(op2.INC, E.Vv.interior_facet_node_map()),
                                F.bfu.dat(op2.INC, E.Vu.interior_facet_node_map()),
                                E.u.dat(op2.READ, E.Vu.interior_facet_node_map()),
                                E.v.dat(op2.READ, E.Vv.interior_facet_node_map()),
                                F.face_data(op2.READ), F.flux(op2.READ), IF.local_facet_dat(op2.READ))
    F.face_asm = F.face_counts = None
    if E.face_check is not None:
        F.face_counts = Cofunction(E.face_check.arguments()[0].function_space().dual())
        F.face_asm = get_assembler(E.face_check)

    # affine cells only: |det J| and J^{-1} constant on every cell
    Qhi = F.b2.function_space()
    rule = Qhi.finat_element._rule
    nq = len(_rule_weights(rule))
    detq = Function(Qhi).interpolate(abs(JacobianDeterminant(mesh))).dat.data_ro.reshape(-1, nq)
    spread = (detq.max(axis=1) - detq.min(axis=1)) / detq.max(axis=1)
    QK = FunctionSpace(mesh, TensorElement(FiniteElement("Quadrature", mesh.ufl_cell(), degree=E.d_hi,
                                                         quad_scheme="default"), shape=(gdim, gdim)))
    Kq = Function(QK).interpolate(JacobianInverse(mesh)).dat.data_ro.reshape(-1, nq, gdim * gdim)
    if Kq.size:
        spread = np.maximum(spread, np.abs(Kq - Kq[:, :1, :]).max(axis=(1, 2)) / np.abs(Kq).max(axis=(1, 2)))
    if mesh.comm.allreduce(float(spread.max()) if spread.size else 0.0, op=MPI.MAX) > 1e-12:
        raise ValueError("the fused right-hand side needs affine cells (constant Jacobian)")
    Q0 = FunctionSpace(mesh, "DG", 0)
    F.Jinv = Function(Q0, name="inverse_det_J")
    F.Jinv.dat.data_wo[:] = 1.0 / detq[:, 0]

    # element inverses of the u-equation (once)
    Qs = F.c2_std.function_space()
    rs = Qs.finat_element._rule
    ps = np.asarray(rs.point_set.points)
    tab = E.Vu.finat_element.fiat_equivalent.tabulate(1, ps)
    PHI = tab[(0,) * gdim].T
    DU = [tab[tuple(int(j == i) for j in range(gdim))].T for i in range(gdim)]
    nqs, nu = PHI.shape
    F.Kmat = Function(TensorFunctionSpace(mesh, "DG", 0), name="inverse_jacobian").interpolate(JacobianInverse(mesh))
    F.Apack = Function(VectorFunctionSpace(mesh, "DG", 0, dim=nu * (nu + 1) // 2), name="Ainv_uu_packed")
    F.ainv = op2.ParLoop(op2.Kernel(_inverse_code(PHI, DU, _rule_weights(rs), nqs, nu, gdim), "edg_ainv"),
                         mesh.cell_set,
                         F.Apack.dat(op2.WRITE, F.Apack.function_space().cell_node_map()),
                         F.Kmat.dat(op2.READ, F.Kmat.function_space().cell_node_map()),
                         F.Jinv.dat(op2.READ, Q0.cell_node_map()),
                         F.c2_std.dat(op2.READ, Qs.cell_node_map()))
    F.ainv()

    # 3. the cell kernel: mass solve and u_t
    nv = E.Vv.cell_node_map().arity
    F.code = _kernel_code(E, rule, nv, nu, F.Fdat is not None)
    F.gmin = op2.Global(1, [1e300], dtype=float, comm=mesh.comm)
    F.stats = op2.Global(3, [0.0, 0.0, 0.0], dtype=float, comm=mesh.comm)
    F.ut, F.vt = Function(E.Vu, name="u_t"), Function(E.Vv, name="v_t")
    cmv, cmu = E.Vv.cell_node_map(), E.Vu.cell_node_map()
    args = [F.vt.dat(op2.WRITE, cmv), F.ut.dat(op2.WRITE, cmu), F.b_cell.dat(op2.READ, cmv)]
    if F.Fdat is not None:
        args += [F.Fdat.dat(op2.READ, F.Fdat.function_space().cell_node_map()), F.theta(op2.READ)]
    args += [F.B.dat(op2.READ, VV.cell_node_map()), F.bfv.dat(op2.READ, cmv), F.bfu.dat(op2.READ, cmu),
             E.v.dat(op2.READ, cmv), F.b2.dat(op2.READ, Qhi.cell_node_map()),
             F.Jinv.dat(op2.READ, Q0.cell_node_map()), F.gmin(op2.MIN), F.stats(op2.INC),
             F.Apack.dat(op2.READ, F.Apack.function_space().cell_node_map())]
    F.kernel = op2.ParLoop(op2.Kernel(F.code, "edg_fused"), mesh.cell_set, *args)
    return F


def fused_refresh(E):
    """The kernel data that depend on the coefficients, read again (edg.edg_refresh): the quadrature values of
    c^2, alpha, 2 beta, the face data of kernel 2b (from face_coefficients, refreshed before) and the element
    inverses of the u-equation; raises if c <= 0 or alpha < 0 at a quadrature point."""
    F, comm = E.fused, E.mesh.comm
    for f, e in F.requad:
        f.interpolate(e)
        if e is E.c or e is E.alpha:
            d = f.dat.data_ro
            low = comm.allreduce(float(d.min()) if d.size else math.inf, op=MPI.MIN)
            if low < 0.0 or (low == 0.0 and e is E.c):
                raise RuntimeError(f"{'c' if e is E.c else 'alpha'} has the value {low:.3e} at a quadrature point "
                                   "(the temperature law left its range)")
    F.face_data.data[:] = _face_data(E, F.fpts)
    F.ainv()


def fused_evaluate(E, t):
    """The right-hand side at the state in E.u, E.v and the time t (= E.t), into E.fused.ut, E.fused.vt."""
    F = E.fused
    if F.face_asm is not None:
        F.face_asm.assemble(tensor=F.face_counts)
        check_face_weights(E, F.face_counts.dat.data_ro)
    F.cell_asm.assemble(tensor=F.b_cell)
    if F.theta is not None:
        F.theta.data[:] = [th if fm is not None else 0.0
                           for th, fm in zip(force_factors(E.mms[0], t), E.force_parts)]
    if F.facet_asm is not None:
        F.facet_asm.assemble(tensor=F.B)
    F.bfv.dat.zero()
    F.bfu.dat.zero()
    F.flux.data[:] = [c.dat.data_ro[0] for c in (E.theta, E.tau, E.lam_u, E.lam_v)]    # float(c): 0.1 ms in UFL
    F.face_kernel()
    F.gmin.data[0] = 1e300
    F.stats.data[:] = 0.0
    F.kernel()
    min_weight = float(F.gmin.data_ro[0])
    _, over, bad = (float(s) for s in F.stats.data_ro)
    if min_weight <= 0.0 or bad > 0:
        raise RuntimeError(f"mass matrix not positive definite: min of 1 - 2 beta v_h is {min_weight:.3e}")
    if min_weight < E.a_floor:
        raise RuntimeError(f"min of 1 - 2 beta v_h is {min_weight:.4f}, below a_floor = {E.a_floor} assumed by the "
                           "RK4 step (edg.rk4_dt): lower a_floor in the script")
    if over > 0:
        raise RuntimeError(f"Chebyshev mass solve would need more than {CHEB_MAX_STEPS} steps on {int(over)} cells")
