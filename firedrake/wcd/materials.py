"""Material coefficients: the regime material, coefficients in any form, their values at quadrature
points, and their one-sided values on faces (material jumps).

A coefficient (c, alpha, beta of the acoustics, D0, w0 of the transport) is a number (becomes a
Constant), a Constant, a UFL expression of the coordinates (conditional() for piecewise definitions), or a
Function (e.g. DG0 data of a tumour). thermal(value, slope, rise) makes one depend on the temperature rise
(two-way coupling; the rise is a Function that changes during the run, edg.edg_refresh).

One-sided face values. c, alpha, beta may jump across mesh faces; each cell then needs the limit of a
coefficient from inside it. For an expression of the coordinates the '+' and '-' restrictions at a face
point are the same number, so the limits are taken at the face point shifted by FACE_SHIFT = 2^-40 along
the normal into each cell (x - delta n('+') for the '+' cell, x - delta n('-') for the '-' cell, x - delta n
on the boundary); Functions keep their traces. Where both shifted values agree with the point value to
JUMP_TOL = 1e-8 (relative, plus 1e-8 times the largest finite shifted value) the point value is used on
both sides, so continuous coefficients keep their point values. face_values computes this at the nodes of
an "HDiv Trace" space of degree q_u: in 2D the nodes are the q_u + 1 Gauss-Legendre points of the EDG face
rule; in 3D (triangle faces) the projection is integrated with a rule whose points are the trace nodes
(node_rule), so the stored values are point values at the nodes and the face forms read them as their
P_{q_u} interpolant. If c or alpha jumps somewhere (one_sided), the EDG face terms use these values
(edg.edg_setup); otherwise one value per face point. A coefficient that jumps on the boundary line itself
is refused (the boundary terms use point values).
"""
import math
import numbers
import warnings
from types import SimpleNamespace

import numpy as np
import ufl
from finat.point_set import PointSet
from finat.quadrature import QuadratureRule
from finat.ufl import FiniteElement, VectorElement
from firedrake import (Constant, FacetNormal, Function, FunctionSpace, SpatialCoordinate, TestFunction, as_vector,
                       assemble, dS, ds, sin)
from mpi4py import MPI
from ufl import replace
from ufl.algorithms.analysis import extract_type
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.algorithms.apply_derivatives import apply_derivatives
from ufl.geometry import GeometricCellQuantity
from ufl.geometry import SpatialCoordinate as _UFLSpatialCoordinate

FACE_SHIFT = 2.0 ** -40
JUMP_TOL = 1e-8


def regime_material(mesh):
    """c = 1 + 0.1 p, alpha = 1e-6 + 1e-7 p with p = sin(2 pi x) sin(2 pi y) (3D: times sin(2 pi z))."""
    X = SpatialCoordinate(mesh)
    p = sin(2 * math.pi * X[0]) * sin(2 * math.pi * X[1])
    if mesh.geometric_dimension == 3:
        p = p * sin(2 * math.pi * X[2])
    return 1 + 0.1 * p, 1e-6 + 1e-7 * p


def region_field(mesh, values):
    """The piecewise constant (DG0) Function with the value values[tag] on the cells of each tag of the mesh."""
    f = Function(FunctionSpace(mesh, "DG", 0))
    for tag, value in values.items():
        f.interpolate(Constant(float(value)), subset=mesh.cell_subset(tag))
    return f


def as_coefficient(value):
    """UFL expression of a coefficient given in any of the forms of the module docstring."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return Constant(float(value))
    if isinstance(value, ufl.core.expr.Expr):
        return value
    raise TypeError(f"unsupported coefficient {value!r}")


def thermal(value, slope, rise):
    """value (1 + slope rise): a coefficient at the temperature rise `rise` (a Function: two-way coupling,
    edg.edg_setup(..., varying=(rise,))), equal to value at rise = 0, so the material of a run without heat is
    the reference state of this law; value, slope: numbers or fields (region_field), slope the relative change
    per unit rise."""
    return as_coefficient(value) * (1 + as_coefficient(slope) * rise)


def _has_function(e):
    return any(isinstance(c, Function) for c in extract_type(e, ufl.coefficient.Coefficient))


def is_spatially_constant(e):
    """True if e depends on neither the coordinates nor any Function (Constants only)."""
    return not extract_type(e, _UFLSpatialCoordinate) and not _has_function(e)


def quadrature_function(expr, mesh, degree, name=None):
    """expr at the points of the cell rule of the given degree, as a Quadrature-element Function."""
    Q = FunctionSpace(mesh, FiniteElement("Quadrature", mesh.ufl_cell(), degree=degree, quad_scheme="default"))
    return Function(Q, name=name).interpolate(expr)


# ---------------------------------------------------------------------------------------------------- face values
def _lowered(e):
    """e with compound operators lowered and derivatives applied (coordinates as terminals)."""
    return apply_derivatives(apply_algebra_lowering(e))


def _shifted(e, mesh):
    """The lowered expression e at the face point moved FACE_SHIFT along -n (into the cell of the
    restriction, or into the domain on the boundary)."""
    x, n = SpatialCoordinate(mesh), FacetNormal(mesh)
    es = replace(e, {x: x - FACE_SHIFT * n, mesh.coordinates: x - FACE_SHIFT * n})
    if any(c is mesh.coordinates for c in extract_type(e, ufl.coefficient.Coefficient)):
        es = _lowered(es)
    return es


def inside_value(e, mesh, r=None):
    """The limit of e on a face from the cell with restriction r ('+', '-'), or for r None from inside the
    domain on a boundary face: e at the face point moved FACE_SHIFT into that cell."""
    es = _shifted(_lowered(e), mesh)
    return es if r is None else es(r)


def node_rule(T):
    """FInAT rule on the reference facet whose points are the nodes of the trace space T (equal weights)."""
    (dg,) = T.finat_element.fiat_equivalent.dg_elements.values()
    pts = np.array([next(iter(ell.pt_dict)) for ell in dg.dual_basis()])
    return QuadratureRule(PointSet(pts), np.full(len(pts), 1.0 / len(pts)))


def side_values(f0, fp, fm, interior, exterior, comm):
    """(side_p, side_m) of one quantity from its point values f0 and the values fp, fm shifted into the '+'
    and the '-' cell (arrays at the trace nodes): f0 on both sides if it is finite and both shifted values
    agree with it to |a - b| <= JUMP_TOL (max(|a|, |b|) + max|shifted|), the shifted values otherwise."""
    shifted = np.concatenate([fp[interior], fm[interior], fp[exterior]])
    fin = np.abs(shifted[np.isfinite(shifted)])
    s = JUMP_TOL * comm.allreduce(float(fin.max()) if fin.size else 0.0, op=MPI.MAX)
    with np.errstate(invalid="ignore", over="ignore"):
        def near(a, b):
            return np.abs(a - b) <= JUMP_TOL * np.maximum(np.abs(a), np.abs(b)) + s
        keep = np.isfinite(f0) & near(fp, f0) & (near(fm, f0) | exterior)
    side_p = np.where(keep, f0, fp)
    return side_p, np.where(exterior, side_p, np.where(keep, f0, fm))


def face_values(mesh, c, alpha, beta, q_u, one_sided=False, out=None):
    """One-sided values of c^2 and alpha on the interior faces (module docstring). Returns a struct with
    one_sided (c or alpha jumps across some face, or the argument one_sided is True; the same on every rank)
    and data (one_sided only): a Function of the vector trace space with the components c2+, c2-, alpha+,
    alpha- (seen from the '+' and the '-' cell of a face; read with data[k]('+')). one_sided=True keeps the
    one-sided data even where nothing jumps yet (coefficients that change during a run, edg.edg_refresh);
    out: the data Function to overwrite (else a new one)."""
    quantities = [c, alpha, beta]
    varies = [not is_spatially_constant(e) or bool(extract_type(e, GeometricCellQuantity)) for e in quantities]
    if not any(varies) and not one_sided:
        return SimpleNamespace(one_sided=False, data=None)
    trace = FiniteElement("HDiv Trace", mesh.ufl_cell(), q_u)
    if mesh.topological_dimension == 3:
        rule = node_rule(FunctionSpace(mesh, trace))
        dSm, dsm = dS(scheme=rule), ds(scheme=rule)
    else:
        dSm, dsm = dS(degree=2 * q_u + 1), ds(degree=2 * q_u + 1)
    # projection onto the trace space: components 0, 1 integrate 1 over interior and boundary faces (the
    # diagonal facet mass), then per quantity its point value (Functions only; the others are interpolated
    # node by node below, so that Inf or NaN on an interface line stays at its node), its value shifted
    # into the '+' and into the '-' cell (boundary: into the domain)
    pure = [k for k, e in enumerate(quantities) if not _has_function(e)]
    w = TestFunction(FunctionSpace(mesh, VectorElement(trace, dim=2 + 3 * len(quantities))))
    lint, lext = w[0]('+'), w[1]
    for k, e in enumerate(quantities):
        e = _lowered(e)
        es = _shifted(e, mesh)
        j = 2 + 3 * k
        if k not in pure:
            lint = lint + e('+') * w[j]('+')
            lext = lext + e * w[j]
        lint = lint + es('+') * w[j + 1]('+') + es('-') * w[j + 2]('+')
        lext = lext + es * w[j + 1]
    with warnings.catch_warnings():         # UFL's note on the QuadratureRule metadata of node_rule (harmless)
        warnings.filterwarnings("ignore", message="Applying str")
        b = np.asarray(assemble(lint * dSm + lext * dsm).dat.data_ro)
    interior, exterior = b[:, 0] != 0.0, b[:, 1] != 0.0
    mass = b[:, 0] + b[:, 1]
    vals = b[:, 2:] / np.where(mass != 0.0, mass, 1.0)[:, None]
    if pure:
        f0 = Function(FunctionSpace(mesh, VectorElement(trace, dim=len(pure))))
        f0.interpolate(as_vector([_lowered(quantities[k]) for k in pure]))
        f0 = np.asarray(f0.dat.data_ro).reshape(len(vals), len(pure))      # explicit: a rank may own no dofs
        for i, k in enumerate(pure):
            vals[:, 3 * k] = f0[:, i]
    sides, bnd = [], False
    for k in range(3):
        f0 = vals[:, 3 * k]
        sides.append(side_values(f0, vals[:, 3 * k + 1], vals[:, 3 * k + 2], interior, exterior, mesh.comm))
        with np.errstate(invalid="ignore"):
            bnd = bnd or bool(np.any(exterior & ~(sides[k][0] == f0)))
    (cp, cm), (ap, am) = sides[0], sides[1]
    c2p, c2m = cp * cp, cm * cm
    with np.errstate(invalid="ignore"):
        jumps = bool(np.any(interior & ~((c2p == c2m) & (ap == am))))
    flags = np.array([jumps, bnd], dtype=np.int64)
    mesh.comm.Allreduce(MPI.IN_PLACE, flags, op=MPI.MAX)
    jumps, bnd = bool(flags[0]), bool(flags[1])
    if bnd:
        raise NotImplementedError("a coefficient jumps on the boundary line itself; the boundary terms "
                                  "(and the transducer datum g/c^2) need its point values there")
    if not jumps and not one_sided:
        return SimpleNamespace(one_sided=False, data=None)
    data = Function(FunctionSpace(mesh, VectorElement(trace, dim=4)), name="face_values") if out is None else out
    d = data.dat.data_wo
    for k, val in enumerate((c2p, c2m, ap, am)):
        d[:, k] = val
    return SimpleNamespace(one_sided=True, data=data)
