"""Background velocity w0 from a steady Darcy flow driven by the catheter (2D and 3D).

The catheter infuses fluid through its tip into the tissue (porous medium, porosity 1, permeability K: a positive
field, only its ratios matter since the flow is driven by the flux, or 1). With the potential Pi (w0 = -K grad Pi):
    div(K grad Pi) = 0 in Omega,  K dPi/dn = U_tip on the tip,  dPi/dn = 0 on the wall,  Pi = 0 on the rest (EXT, SRC),
so w0.n = -U_tip on the tip (inflow at speed U_tip). Mixed method: w in RT_k with the flux conditions
imposed as boundary values, Pi in DG_{k-1}; div w0 = 0 in every cell. k = q_C + 1 in the drivers. On the
catheter disk the tip corners are re-entrant: |w0| ~ r^{-1/3} there (bounded on each mesh only).
"""
import numpy as np
from firedrake import (Constant, DirichletBC, FacetNormal, Function, FunctionSpace, TestFunctions, TrialFunctions,
                       as_vector, assemble, div, dot, ds, dx, inner, solve)

from .mesh import TIP, WALL, boundary_ids


def flat_normal(mesh, bid, tol=1e-12):
    """The outward unit normal of the boundary id bid, which must be flat."""
    n = FacetNormal(mesh)
    gdim = mesh.geometric_dimension
    area = float(assemble(Constant(1.0) * ds(bid, domain=mesh)))
    m = np.array([float(assemble(n[i] * ds(bid))) for i in range(gdim)]) / area
    m[np.abs(m) < 1e-12] = 0.0                        # rounding of the integrals: an axis normal is exact
    m /= np.linalg.norm(m)
    nm = Constant(tuple(m))
    if float(assemble(inner(n - nm, n - nm) * ds(bid))) / area > tol ** 2:
        raise ValueError(f"boundary {bid} is not flat")
    return m


def darcy_w0(mesh, U_tip=0.1, degree=3, tip_ids=(TIP,), wall_ids=(WALL,), K=None):
    """w0 in RT_degree (module docstring): w0.n = -U_tip on the (flat) tip, 0 on the wall, Pi = 0 elsewhere.
    Ids the mesh does not have are skipped. One direct (MUMPS) solve."""
    have = set(boundary_ids(mesh))
    gdim = mesh.geometric_dimension
    V = FunctionSpace(mesh, "RT", degree)
    W = V * FunctionSpace(mesh, "DG", degree - 1)
    w, Pi = TrialFunctions(W)
    tau, r = TestFunctions(W)
    a = ((dot(w, tau) if K is None else dot(w, tau) / K) - Pi * div(tau) - div(w) * r) * dx
    L = inner(Constant((0.0,) * gdim), tau) * dx
    bcs = ([DirichletBC(W.sub(0), as_vector(tuple(-float(U_tip) * flat_normal(mesh, b))), b) for b in tip_ids if b in have]
           + [DirichletBC(W.sub(0), as_vector((0.0,) * gdim), b) for b in wall_ids if b in have])
    sol = Function(W)
    solve(a == L, sol, bcs=bcs, solver_parameters={"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu",
                                                   "pc_factor_mat_solver_type": "mumps"})
    return Function(V, name="w0").assign(sol.subfunctions[0])
