"""Meshes, boundary ids and the side rule on interior faces.

Boundary ids (Gmsh physical groups = Firedrake ds ids), the same on every mesh:
    EXT  = 1  exterior boundary: absorbing (ABC), zero total drug flux
    WALL = 2  catheter wall: rigid (reflecting), zero total drug flux
    TIP  = 3  catheter tip: rigid (reflecting), C = C_in
    SRC  = 4  3D only: the transducer window (absorbing, carries the source datum)

Catheter disk: the unit disk minus the notch {|x| < A, y >= B} (A = 0.2, B = 0.1); EXT the arc, WALL
x = -A, x = A, TIP y = B. Gmsh triangles of size h0, then uniform refinements (level k: k refinements).
Unit square: the Cartesian N x N quadrilateral grid; EXT y = 0, x = 0, x = 1; TIP y = 1, k1/N <= x <= k2/N
(square_tip, provisional rule: the mesh lines nearest to 0.4 and 0.6); WALL the rest of y = 1.
Unit cube: N^3 cubes, 6 Kuhn tetrahedra each; TIP z = 1, k1/N <= x, y <= k2/N (cube_tip), WALL the rest of
z = 1, SRC the faces of z = 0 that meet the disc of radius src_radius around (0.5, 0.5), EXT the rest.
Tagged Gmsh meshes (load_tagged_mesh, e.g. the brain model): physical tags mapped to these ids.

Side rule (element 1 of an interior face, the theta-weighted side of the EDG fluxes): element 1 is the
cell whose outward normal n satisfies n.d1 > eps, or |n.d1| <= eps and n.d2 > eps, or (3D) also
|n.d2| <= eps and n.d3 > 0; 2D: d1 = (1, 1), d2 = (1, -1); 3D: d1 = (1, 1, 1), d2 = (1, -1, 0),
d3 = (1, 1, -2). The rule is geometric, so it does not depend on the cell numbering or the partition.

Mesh files are written by rank 0 (then all ranks read them); an error on rank 0 ends the job through
PyOP2's excepthook (MPI Abort).
"""
import math
import os

import numpy as np
from firedrake import (And, FacetNormal, Function, FunctionSpace, MaxCellEdgeLength, Mesh, MinCellEdgeLength, Or,
                       as_vector, conditional, dot, gt, le, max_value, sqrt)
from mpi4py import MPI
from ufl.geometry import FacetJacobian

from . import DATA

EXT, WALL, TIP, SRC = 1, 2, 3, 4
MESH_DIR = str(DATA / "meshes")
A, B = 0.2, 0.1                      # catheter half-width, tip height
H = math.sqrt(1.0 - A * A)           # where the catheter wall meets the circle


def _write_on_rank0(comm, write, path):
    """write(tmp) on rank 0, then rename tmp -> path (no partial file is ever read); all ranks wait."""
    if comm.rank == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}.msh"
        write(tmp)
        os.replace(tmp, path)
    comm.barrier()
    return path


# ---------------------------------------------------------------------------------------------------- disk
def disk_mesh(level, h0=0.2, comm=MPI.COMM_WORLD, outdir=MESH_DIR):
    """The catheter disk of the given refinement level, written anew on every call (Gmsh, file
    catheter_disk_h<h0>_L<level>.msh): Gmsh triangles of size h0, then `level` uniform refinements."""
    def write(path):
        import gmsh
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("catheter_disk")
            occ = gmsh.model.occ
            O = occ.addPoint(0.0, 0.0, 0.0)
            pA, pB = occ.addPoint(-A, B, 0.0), occ.addPoint(A, B, 0.0)
            pC, pD = occ.addPoint(A, H, 0.0), occ.addPoint(-A, H, 0.0)
            pS = occ.addPoint(0.0, -1.0, 0.0)                     # splits the arc (each arc < pi)
            tip = occ.addLine(pA, pB)
            right_wall, left_wall = occ.addLine(pB, pC), occ.addLine(pD, pA)
            arc1, arc2 = occ.addCircleArc(pC, O, pS), occ.addCircleArc(pS, O, pD)
            surf = occ.addPlaneSurface([occ.addCurveLoop([tip, right_wall, arc1, arc2, left_wall])])
            occ.remove([(0, O)])
            occ.synchronize()
            gmsh.model.addPhysicalGroup(1, [arc1, arc2], EXT, name="ext")
            gmsh.model.addPhysicalGroup(1, [right_wall, left_wall], WALL, name="wall")
            gmsh.model.addPhysicalGroup(1, [tip], TIP, name="tip")
            gmsh.model.addPhysicalGroup(2, [surf], 1, name="domain")
            gmsh.option.setNumber("Mesh.MeshSizeMax", h0)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.7 * h0)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.model.mesh.generate(2)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
            for _ in range(level):
                gmsh.model.mesh.refine()                          # new arc nodes on the circle
            gmsh.write(path)
        finally:
            gmsh.finalize()
    return Mesh(_write_on_rank0(comm, write, os.path.join(outdir, f"catheter_disk_h{h0:g}_L{level}.msh")), comm=comm)


def _write_gmsh22(path, nodes, cells, faces, ids):
    """A Gmsh 2.2 ASCII file: quadrilaterals with boundary lines (2D) or tetrahedra with boundary triangles
    (3D, 4 nodes per cell either way: decided by the face size), faces with physical ids, cells with id 1."""
    dim = faces.shape[1]                                  # 2 nodes per face: 2D, 3: 3D
    ftype, ctype = (1, 3) if dim == 2 else (2, 4)
    names = {EXT: "ext", WALL: "wall", TIP: "tip", SRC: "src"}
    used = sorted({int(i) for i in ids})
    with open(path, "w") as fh:
        fh.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n{len(used) + 1}\n")
        fh.write("".join(f'{dim - 1} {i} "{names[i]}"\n' for i in used))
        fh.write(f'{dim} 1 "domain"\n$EndPhysicalNames\n$Nodes\n{len(nodes)}\n')
        fh.write("".join(f"{k + 1} {x:.17g} {y:.17g} {z:.17g}\n" for k, (x, y, z) in enumerate(nodes)))
        fh.write(f"$EndNodes\n$Elements\n{len(faces) + len(cells)}\n")
        fh.write("".join(f"{k + 1} {ftype} 2 {i} {i} " + " ".join(str(a) for a in f) + "\n"
                         for k, (f, i) in enumerate(zip(faces + 1, ids))))
        fh.write("".join(f"{k + 1 + len(faces)} {ctype} 2 1 1 " + " ".join(str(a) for a in c) + "\n"
                         for k, c in enumerate(cells + 1)))
        fh.write("$EndElements\n")


# ---------------------------------------------------------------------------------------------------- square
def square_tip(N):
    """(k1, k2): the tip y = 1, k1/N <= x <= k2/N between the mesh lines nearest to 0.4 and 0.6
    (provisional rule; its length changes with N)."""
    k1 = round(2 * N / 5)
    return k1, N - k1


def square_mesh(N, comm=MPI.COMM_WORLD, outdir=MESH_DIR):
    """The N x N quadrilateral mesh of the unit square with EXT, WALL, TIP (module docstring), nodes exactly
    at (i/N, j/N), written as a Gmsh 2.2 file unit_square_N<N>.msh."""
    k1, k2 = square_tip(N)

    def write(path):
        g = np.arange(N + 1, dtype=float) / N
        X, Y = np.meshgrid(g, g)                          # node (i, j) has number j (N + 1) + i
        nodes = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
        num = lambda i, j: j * (N + 1) + i                # noqa: E731
        i, j = (a.ravel() for a in np.meshgrid(np.arange(N), np.arange(N)))
        cells = np.column_stack([num(i, j), num(i + 1, j), num(i + 1, j + 1), num(i, j + 1)])   # counterclockwise
        r = np.arange(N)
        faces = np.concatenate([np.column_stack([num(r, 0), num(r + 1, 0)]), np.column_stack([num(N, r), num(N, r + 1)]),
                                np.column_stack([num(r + 1, N), num(r, N)]), np.column_stack([num(0, r + 1), num(0, r)])])
        top = np.where((r >= k1) & (r + 1 <= k2), TIP, WALL)
        ids = np.concatenate([np.full(2 * N, EXT), top, np.full(N, EXT)])
        _write_gmsh22(path, nodes, cells, faces, ids)
    return Mesh(_write_on_rank0(comm, write, os.path.join(outdir, f"unit_square_N{N}.msh")), comm=comm)


# ---------------------------------------------------------------------------------------------------- cube
def cube_tip(N):
    """(k1, k2) of the tip z = 1, k1/N <= x, y <= k2/N: square_tip(N), or where its lines coincide
    (N = 1, 2, 4) k1 = (N - 1) // 2, k2 = N - k1."""
    k1, k2 = square_tip(N)
    if k2 <= k1:
        k1 = (N - 1) // 2
        k2 = N - k1
    return k1, k2


def kuhn_cells(N):
    """(nodes, cells) of the N x N x N Kuhn subdivision of (0,1)^3 (positive Jacobians)."""
    n1 = N + 1
    g = np.arange(n1, dtype=float) / N
    nodes = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    ijk = np.stack(np.meshgrid(*(np.arange(N),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    num = lambda v: (v[:, 0] * n1 + v[:, 1]) * n1 + v[:, 2]                 # noqa: E731
    cells = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        path = [ijk.copy()]
        for ax in perm:                                   # walk from (i, j, k) to (i+1, j+1, k+1)
            v = path[-1].copy()
            v[:, ax] += 1
            path.append(v)
        cells.append(np.stack([num(v) for v in path], axis=1))
    cells = np.concatenate(cells)
    X = nodes[cells]
    det = np.linalg.det(np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1))
    neg = det < 0
    cells[neg, 2], cells[neg, 3] = cells[neg, 3].copy(), cells[neg, 2].copy()
    return nodes, cells


def _disc_distance(P, c):
    """Distance in the plane from the point c to each triangle P (n x 3 x 2); 0 inside."""
    c = np.asarray(c, dtype=float)
    d = np.full(len(P), np.inf)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        e = P[:, b] - P[:, a]
        s = np.clip(np.einsum("ij,ij->i", c - P[:, a], e) / np.einsum("ij,ij->i", e, e), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P[:, a] + s[:, None] * e - c, axis=1))
    cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]               # noqa: E731
    s = [np.sign(cross(P[:, (i + 1) % 3] - P[:, i], c - P[:, i])) for i in range(3)]
    inside = ((s[0] >= 0) & (s[1] >= 0) & (s[2] >= 0)) | ((s[0] <= 0) & (s[1] <= 0) & (s[2] <= 0))
    d[inside] = 0.0
    return d


def cube_mesh(N, src_radius=0.3, comm=MPI.COMM_WORLD, outdir=MESH_DIR):
    """The tagged cube (module docstring) as a Gmsh 2.2 file cube_N<N>[_src<r>].msh."""
    k1, k2 = cube_tip(N)
    sfx = "" if src_radius == 0.3 else f"_src{src_radius:g}"

    def write(path):
        nodes, cells = kuhn_cells(N)
        tri = np.concatenate([cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]])
        _, first, count = np.unique(np.sort(tri, axis=1), axis=0, return_index=True, return_counts=True)
        faces = tri[first[count == 1]]
        I = np.rint(nodes[faces] * N).astype(np.int64)    # integer grid coordinates
        ids = np.full(len(faces), EXT, dtype=np.int64)
        top = np.all(I[:, :, 2] == N, axis=1)
        patch = ((I[:, :, 0].min(axis=1) >= k1) & (I[:, :, 0].max(axis=1) <= k2)
                 & (I[:, :, 1].min(axis=1) >= k1) & (I[:, :, 1].max(axis=1) <= k2))
        ids[top] = WALL
        ids[top & patch] = TIP
        bottom = np.flatnonzero(np.all(I[:, :, 2] == 0, axis=1))
        ids[bottom[_disc_distance(nodes[faces[bottom]][:, :, :2], (0.5, 0.5)) < src_radius]] = SRC
        _write_gmsh22(path, nodes, cells, faces, ids)
    return Mesh(_write_on_rank0(comm, write, os.path.join(outdir, f"cube_N{N}{sfx}.msh")), comm=comm)


# ---------------------------------------------------------------------------------------------------- tagged meshes
BRAIN_MESH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          "geometry", "brain_lambride2022", "mesh", "brain_tip_in_tumour_tets.msh")


def boundary_ids(mesh):
    """Sorted facet ids carried by exterior faces (tags of interior surfaces are left out)."""
    from firedrake.cython import dmcommon
    ef, dm, label = mesh.exterior_facets, mesh.topology_dm, dmcommon.FACE_SETS_LABEL
    local = set()
    if dm.hasLabel(label):
        ext = np.asarray(ef.facets)
        for b in ef.unique_markers:
            b = int(b)
            if dm.getStratumSize(label, b) and np.intersect1d(ext, dm.getStratumIS(label, b).indices).size:
                local.add(b)
    return sorted(set().union(*mesh.comm.allgather(local)))


def load_tagged_mesh(path, facet_map=None, require=(EXT, WALL, TIP), comm=MPI.COMM_WORLD, outdir=MESH_DIR):
    """A tetrahedral Gmsh mesh with its surface tags mapped to the ids of the code (facet_map {file tag:
    id}; tags not in the map are kept). A non-identity map writes a retagged copy (rank 0, Gmsh API).
    Raises unless every id of `require` is carried by exterior faces."""
    from ufl import tetrahedron
    src = str(path)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"tagged mesh {src} not found")
    facet_map = dict(facet_map or {})
    if any(k != v for k, v in facet_map.items()):
        stem = os.path.splitext(os.path.basename(src))[0]

        def write(out):
            import gmsh
            gmsh.initialize()
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.open(src)
                tagged = {e for _, g in gmsh.model.getPhysicalGroups(3)
                          for e in gmsh.model.getEntitiesForPhysicalGroup(3, g)}
                loose = [e for _, e in gmsh.model.getEntities(3)
                         if e not in tagged and any(len(c) for c in gmsh.model.mesh.getElements(3, e)[1])]
                if loose:
                    raise ValueError(f"{src}: volumes {loose} have no physical group (Mesh.SaveAll = 0 drops them)")
                groups = [(dim, tag, list(gmsh.model.getEntitiesForPhysicalGroup(dim, tag)),
                           gmsh.model.getPhysicalName(dim, tag)) for dim, tag in gmsh.model.getPhysicalGroups()]
                gmsh.model.removePhysicalGroups()
                merged = {}
                for dim, tag, ents, name in groups:
                    new = facet_map.get(tag, tag) if dim == 2 else tag
                    merged.setdefault((dim, new), [[], name])[0].extend(ents)
                for (dim, new), (ents, name) in merged.items():
                    gmsh.model.addPhysicalGroup(dim, sorted(set(ents)), new, name=name)
                gmsh.option.setNumber("Mesh.SaveAll", 0)
                gmsh.write(out)
            finally:
                gmsh.finalize()
        tag = "_".join(f"{k}-{v}" for k, v in sorted(facet_map.items()))
        src = _write_on_rank0(comm, write, os.path.join(outdir, f"{stem}_retagged_{tag}.msh"))
    mesh = Mesh(src, comm=comm)
    if mesh.ufl_cell() != tetrahedron:
        raise NotImplementedError(f"{path}: only tetrahedral meshes are supported")
    missing = set(require) - set(boundary_ids(mesh))
    if missing:
        raise ValueError(f"{path}: boundary ids {sorted(missing)} missing on the exterior faces")
    return mesh


def load_brain_mesh(path=BRAIN_MESH, comm=MPI.COMM_WORLD):
    """The tip-in-tumour brain model (mm; volumes GRAY 1, WHITE 2, TUMOUR 3; surfaces BRAIN_SURFACE 1 -> EXT,
    WALL 2, TIP 3, interior surfaces GW 10 and TUMOUR_SURFACE 11 kept). Only the loader."""
    return load_tagged_mesh(path, facet_map={1: EXT, 2: WALL, 3: TIP}, comm=comm)


# ---------------------------------------------------------------------------------------------------- helpers
def mesh_sizes(mesh):
    """(h_min, h_max): the shortest and the longest cell edge, over every rank."""
    Q0 = FunctionSpace(mesh, "DG", 0)
    lo = Function(Q0).interpolate(MinCellEdgeLength(mesh)).dat.data_ro
    hi = Function(Q0).interpolate(MaxCellEdgeLength(mesh)).dat.data_ro
    return (mesh.comm.allreduce(float(lo.min()) if lo.size else np.inf, op=MPI.MIN),
            mesh.comm.allreduce(float(hi.max()) if hi.size else -np.inf, op=MPI.MAX))


def num_cells(mesh):
    """The global number of cells."""
    return int(mesh.comm.allreduce(mesh.cell_set.size, op=MPI.SUM))


def shape_factor(mesh, r_ok=8.0):
    """The DG0 Function s_K = max(1, R_K/r_ok) on a tetrahedral mesh, R_K = max over the faces F of K of h_F |F|/|K|
    (h_F = facet_size): the trace inequality of K scales with |F|/|K|, so the SIPG penalties, written with h_F, need a
    factor proportional to R_K on flat cells. R_K is 4.9 on a regular tetrahedron, 7.35 on the Kuhn cells of the cube,
    where the penalty factor 10 of transport.ETA_FAC has a margin of 2.8 (smallest coercive factor 3.6), so r_ok = 8 keeps
    that margin on every cell. On the brain meshes without it the drug blows up (growth rate proportional to D)."""
    coords, P0 = mesh.coordinates, FunctionSpace(mesh, "DG", 0)
    P = coords.dat.data_ro_with_halos[coords.function_space().cell_node_map().values_with_halo]     # cells x 4 x 3
    vol = np.abs(np.einsum("ij,ij->i", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))) / 6.0
    R = np.zeros(len(P))
    for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        area = 0.5 * np.linalg.norm(np.cross(P[:, b] - P[:, a], P[:, c] - P[:, a]), axis=1)
        h = np.max([np.linalg.norm(P[:, i] - P[:, j], axis=1) for i, j in ((a, b), (a, c), (b, c))], axis=0)
        R = np.maximum(R, h * area / vol)
    s = Function(P0)
    s.dat.data_with_halos[P0.cell_node_map().values_with_halo[:, 0]] = np.maximum(1.0, R / r_ok)
    return s


def dg_family(mesh):
    """'DQ' on quadrilaterals (tensor Q_q), 'DG' on triangles and tetrahedra (P_q)."""
    return "DG" if mesh.ufl_cell().cellname in ("triangle", "tetrahedron") else "DQ"


def side_rule(mesh, tie_eps=1e-10):
    """UFL condition 'the + cell of an interior face is element 1' (module docstring)."""
    n = FacetNormal(mesh)
    if mesh.geometric_dimension == 3:
        s1, s2, s3 = (sum(n('+')[i] * d[i] for i in range(3)) for d in ((1.0, 1.0, 1.0), (1.0, -1.0, 0.0),
                                                                         (1.0, 1.0, -2.0)))
        return Or(gt(s1, tie_eps), And(le(abs(s1), tie_eps), Or(gt(s2, tie_eps), And(le(abs(s2), tie_eps), gt(s3, 0.0)))))
    s = n('+')[0] * 1.0 + n('+')[1] * 1.0                   # n.d, d = (1, 1)
    s_perp = n('+')[0] * 1.0 - n('+')[1] * 1.0              # n.d_perp, d_perp = (1, -1)
    return Or(gt(s, tie_eps), And(le(abs(s), tie_eps), gt(s_perp, 0.0)))


def side1(one, w):
    """Trace of w from element 1 (one = side_rule(mesh))."""
    return conditional(one, w('+'), w('-'))


def side2(one, w):
    """Trace of w from element 2."""
    return conditional(one, w('-'), w('+'))


def facet_size(mesh, r=None):
    """h_F of the transport penalty: the edge length in 2D (FacetArea), the longest edge of the triangle
    in 3D (from the facet Jacobian; MaxFacetEdgeLength does not compile in TSFC); r: restriction."""
    from firedrake import FacetArea
    if mesh.geometric_dimension == 2:
        return FacetArea(mesh)
    J = FacetJacobian(mesh)
    if r is not None:
        J = J(r)
    e0 = as_vector([J[i, 0] for i in range(3)])
    e1 = as_vector([J[i, 1] for i in range(3)])
    e2 = e1 - e0
    return sqrt(max_value(max_value(dot(e0, e0), dot(e1, e1)), dot(e2, e2)))
