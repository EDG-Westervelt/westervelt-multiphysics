"""Tetrahedral Gmsh mesh of the tissue of the tip-in-tumour brain model (Figshare 19425656, file labelled "outside"),
with the catheter removed (a hole in the tissue, as the notch of our 2D catheter disk), no boundary layers.

Input: the boundary triangles of the COMSOL mesh (mesh_tip_outside.npz from read_mphbin.py; conforming, 29 COMSOL
boundaries). The 5 boundaries (0, 4) (catheter outside the brain) are dropped; the other 24 become discrete Gmsh
surfaces (one per COMSOL boundary; Gmsh builds their curves and points with createTopology); the COMSOL volume
elements (incl. the boundary-layer prisms) are not used. Volumes from surface loops:

    GRAY   = 1  bounded by brain surface (0,1), gray-white interface (1,2), catheter wall (4,1)
    WHITE  = 2  bounded by brain surface (0,2), (1,2), tumour surface (3,2), catheter wall (4,2)
    TUMOUR = 3  bounded by (3,2), catheter wall (4,3) (lateral) and the tip (4,3) (bottom cap z = 73.5 mm)

Surface physical groups (Firedrake ds / dS ids):

    BRAIN_SURFACE  = 1   exterior: (0,1) and (0,2)                                ds(1)
    WALL           = 2   catheter lateral sides in the tissue: (4,1), (4,2), (4,3) ds(2)
    TIP            = 3   catheter bottom cap, z = 73.5 mm, r <= 1.5 mm             ds(3)
    GW             = 10  gray-white interface (1,2), interior                     dS(10)
    TUMOUR_SURFACE = 11  tumour surface (3,2), interior (minus the catheter hole)  dS(11)

Units: MILLIMETRES (the COMSOL file is in metres; coordinates are multiplied by 1e3 here).

Surfaces, mode 'keep' (default): the brain surface and the gray-white interface keep the COMSOL surfaces exactly
(which are crinkly: median 13-15 deg between neighbouring facets, up to 89 deg), refined by conforming
longest-edge bisection until no edge is longer than s_max (COMSOL: median edge 8.4 mm on the brain surface, up to
16.5 mm); they and the curves where they meet anything else keep this triangulation. The tumour surface, the
catheter wall and the tip get a parametrization (createGeometry) and are remeshed with the size field, and their
new nodes are then put on the exact sphere (tumour) and cylinder (catheter) of the COMSOL CAD model (the COMSOL
vertices lie on them to 1e-4 mm). Mode 'remesh': all surfaces are reparametrized and remeshed (no bisection, no
projection); this smooths the crinkly surfaces (areas 1-3 % smaller, see the README).

Two Gmsh models: stage 1 meshes the surfaces (and projects); stage 2 takes these triangles as discrete surfaces
WITHOUT parametrization (kept as they are) and meshes the volumes. (generate(3) on the stage-1 model would remesh
the parametrized surfaces again: Gmsh's mesh status does not count discrete entities, and the projection would be
lost.)

Size field (analytic, Gmsh size callback): h = min(h_bulk, h_fine + g max(d - 1 mm, 0), h_tip + g max(d_tip -
0.5 mm, 0)) with g = 0.25, d the distance to the tumour ball (0 inside it) or to the catheter solid (cylinder
r = 1.5 mm about x = 10, y = 25 mm, z >= 73.5 mm), whichever is smaller, and d_tip the distance to the tip disc;
so h = h_fine in the tumour and within 1 mm of it and of the catheter, h_tip on and near the tip disc (its rim
circle then has about 2 pi 1.5/h_tip segments, which sets the tip area), growing to h_bulk away from them. Gmsh's
edges come out about 1.3 h long (h_bulk = 3 mm: median edge 3.9 mm in the bulk).
2D: Frontal-Delaunay; 3D: Delaunay, then Gmsh and Netgen optimisation. Output: Gmsh 4.1 binary, only the
elements of the physical groups (the tets and their tagged triangles).

Usage: python -I remesh_brain.py <mesh_tip_outside.npz> <out.msh> [mode = keep|remesh] [h_bulk = 3.0]
       [h_fine = 1.0] [h_tip = 0.5] [s_max = 4.5]
"""
import sys
import time
import numpy as np
import gmsh

GRAY, WHITE, TUMOUR = 1, 2, 3
BRAIN_SURFACE, WALL, TIP, GW, TUMOUR_SURFACE = 1, 2, 3, 10, 11
TUMOUR_C, TUMOUR_R = np.array([10.0, 25.0, 70.0]), 6.0          # mm
CATH_X, CATH_Y, CATH_R, CATH_Z0 = 10.0, 25.0, 1.5, 73.5           # mm
Z_CUT = TUMOUR_C[2] + np.sqrt(TUMOUR_R**2 - CATH_R**2)           # where the catheter wall meets the tumour sphere
GROWTH = 0.25

src, out = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else 'keep'
H_BULK = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
H_FINE = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
H_TIP = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
S_MAX = float(sys.argv[7]) if len(sys.argv) > 7 else 4.5
assert MODE in ('keep', 'remesh'), MODE

m = np.load(src)
X = m['points'] * 1e3                                              # m -> mm
tri, ent, ud = m['tri'], m['tri_entity'], m['tri_updown']
pairs = {int(b): tuple(sorted(map(int, ud[ent == b][0]))) for b in np.unique(ent)}
for b in pairs:
    assert len({tuple(sorted(p)) for p in ud[ent == b].tolist()}) == 1
tip = [b for b, p in pairs.items() if p == (3, 4) and np.ptp(X[tri[ent == b]][..., 2]) < 1e-9]
assert len(tip) == 1, tip
tip = tip[0]
group = {}                                                         # COMSOL boundary -> surface physical group
for b, p in pairs.items():
    if p == (0, 4):
        continue                                                   # catheter outside the brain: dropped
    group[b] = (BRAIN_SURFACE if p in ((0, 1), (0, 2)) else GW if p == (1, 2) else
                TUMOUR_SURFACE if p == (2, 3) else TIP if b == tip else WALL)
volume_of = {GRAY: [b for b in group if GRAY in pairs[b]], WHITE: [b for b in group if WHITE in pairs[b]],
             TUMOUR: [b for b in group if TUMOUR in pairs[b]]}
remeshed = [b for b in group if MODE == 'remesh' or group[b] in (WALL, TIP, TUMOUR_SURFACE)]


def refine_long_edges(X, T, E_of, l_max):
    """Conforming longest-edge bisection (the terminal-edge rule of Rivara's LEPP algorithm): bisect, all at once,
    every edge longer than l_max that is the longest edge (ties broken by edge number) of all its triangles, split
    each of these triangles in two through the midpoint, and repeat until no edge is longer than l_max. The new
    nodes are edge midpoints, so the surfaces do not change; minimum angles at most halve."""
    while True:
        ed = np.sort(np.stack([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]], 1), 2)   # edge k: opposite corner k
        uniq, inv = np.unique(ed.reshape(-1, 2), axis=0, return_inverse=True)
        inv = inv.reshape(-1, 3)
        L = np.linalg.norm(X[uniq[:, 1]] - X[uniq[:, 0]], axis=1)
        if L.max() <= l_max:
            return X, T, E_of
        rank = np.empty(len(L), int); rank[np.lexsort((np.arange(len(L)), L))] = np.arange(len(L))
        k = np.argmax(rank[inv], 1); le = inv[np.arange(len(T)), k]          # longest edge of each triangle
        terminal = np.bincount(le, minlength=len(L)) == np.bincount(inv.ravel(), minlength=len(L))
        cut = terminal & (L > l_max)
        mid = np.full(len(L), -1); mid[cut] = len(X) + np.arange(cut.sum())
        X = np.vstack([X, X[uniq[cut]].mean(1)])
        s = cut[le]
        R = T[s][np.arange(s.sum())[:, None], (k[s][:, None] + np.arange(3)) % 3]   # corner opposite the cut first
        mm = mid[le[s]]
        T = np.concatenate([T[~s], np.stack([R[:, 0], R[:, 1], mm], 1), np.stack([R[:, 0], mm, R[:, 2]], 1)])
        E_of = np.concatenate([E_of[~s], E_of[s], E_of[s]])


keep = np.isin(ent, list(group))
T, E_of = tri[keep], ent[keep]
if MODE == 'keep':
    n0 = len(T)
    X, T, E_of = refine_long_edges(X, T, E_of, S_MAX)
    print(f'longest-edge bisection to edges <= {S_MAX} mm: {n0} -> {len(T)} COMSOL surface triangles')


def size(x, y, z):
    r = np.hypot(x - CATH_X, y - CATH_Y)
    d_t = max(np.sqrt((x - TUMOUR_C[0])**2 + (y - TUMOUR_C[1])**2 + (z - TUMOUR_C[2])**2) - TUMOUR_R, 0.0)
    d_c = np.hypot(max(r - CATH_R, 0.0), max(CATH_Z0 - z, 0.0))
    d_tip = np.hypot(max(r - CATH_R, 0.0), z - CATH_Z0)
    return min(H_BULK, H_FINE + GROWTH * max(min(d_t, d_c) - 1.0, 0.0), H_TIP + GROWTH * max(d_tip - 0.5, 0.0))


def add_surfaces(T, E_of, X):
    """One discrete surface per COMSOL boundary b (tag b + 1) with the triangles T[E_of == b] (0-based ids into X);
    Gmsh then builds the curves and points (createTopology)."""
    assigned = np.zeros(len(X), bool)
    for b in sorted(group):
        Tb = T[E_of == b]
        gmsh.model.addDiscreteEntity(2, b + 1)
        new = np.unique(Tb); new = new[~assigned[new]]; assigned[new] = True
        if len(new):
            gmsh.model.mesh.addNodes(2, b + 1, (new + 1).tolist(), X[new].ravel().tolist())
        gmsh.model.mesh.addElementsByType(b + 1, 2, [], (Tb + 1).ravel().tolist())
    gmsh.model.mesh.createTopology()
    assert sorted(t for _, t in gmsh.model.getEntities(2)) == sorted(b + 1 for b in group), 'surfaces were split'


gmsh.initialize(['remesh_brain'])
gmsh.option.setNumber('General.Terminal', 1)
for k, v in {'Mesh.MeshSizeExtendFromBoundary': 0, 'Mesh.MeshSizeFromPoints': 0, 'Mesh.MeshSizeFromCurvature': 0,
             'Mesh.Algorithm': 6, 'Mesh.Algorithm3D': 1, 'Mesh.Optimize': 1, 'Mesh.OptimizeNetgen': 1,
             'Mesh.ElementOrder': 1, 'Mesh.SaveAll': 0, 'Mesh.MshFileVersion': 4.1, 'Mesh.Binary': 1}.items():
    gmsh.option.setNumber(k, v)
t0 = time.time()

# --- stage 1: the surface mesh --------------------------------------------------------------------------------------
gmsh.model.add('brain_surfaces')
add_surfaces(T, E_of, X)
rem_s = {b + 1 for b in remeshed}
rem_c = [c for _, c in gmsh.model.getEntities(1) if set(gmsh.model.getAdjacencies(1, c)[0]) <= rem_s]
gmsh.model.mesh.createGeometry([(1, c) for c in rem_c] + [(2, s) for s in sorted(rem_s)])
gmsh.model.geo.synchronize()   # needed: without it mode remesh gave 349k surface triangles instead of 32k
gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: size(x, y, z))
gmsh.model.mesh.generate(2)
nt, xyz, _ = gmsh.model.mesh.getNodes()
P = np.zeros((int(nt.max()) + 1, 3)); P[nt.astype(np.int64)] = xyz.reshape(-1, 3)
tris = {}
for b in group:
    et, _, en = gmsh.model.mesh.getElements(2, b + 1)
    assert list(et) == [2]
    tris[b] = en[0].reshape(-1, 3).astype(np.int64) - 1                # 0-based ids into P[1:]
P = P[1:]

if MODE == 'keep':        # put the new tumour / catheter surface nodes on the exact sphere and cylinder
    def normal(Q):
        n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); return n / np.linalg.norm(n, axis=1)[:, None]

    target = {}
    for dim, ents in ((2, sorted(rem_s)), (1, rem_c)):
        for e in ents:
            g = {group[s - 1] for s in ({e} if dim == 2 else gmsh.model.getAdjacencies(1, e)[0])}
            for n in gmsh.model.mesh.getNodes(dim, e, includeBoundary=False)[0].astype(np.int64) - 1:
                p = P[n].copy()
                if WALL in g:                                       # cylinder r = 1.5 mm (also its seams and rims)
                    p[:2] = [CATH_X, CATH_Y] + CATH_R * (p[:2] - [CATH_X, CATH_Y]) / np.hypot(p[0] - CATH_X,
                                                                                            p[1] - CATH_Y)
                    if TUMOUR_SURFACE in g:
                        p[2] = Z_CUT                                # circle where the catheter enters the tumour
                    if TIP in g:
                        p[2] = CATH_Z0                              # rim of the tip disc
                elif TUMOUR_SURFACE in g:
                    p = TUMOUR_C + TUMOUR_R * (p - TUMOUR_C) / np.linalg.norm(p - TUMOUR_C)
                target[int(n)] = p                                  # tip interior nodes: planar already, unchanged
    moved = np.array(sorted(target)); Pn = P.copy(); Pn[moved] = [target[n] for n in moved]
    Tr = np.concatenate([tris[s - 1] for s in rem_s])
    turn = np.einsum('ij,ij->i', normal(P[Tr]), normal(Pn[Tr]))
    assert turn.min() > 0.5, f'projection turns a surface triangle by up to {np.degrees(np.arccos(turn.min())):.0f} deg'
    disp = np.linalg.norm(Pn[moved] - P[moved], axis=1)
    print(f'projection: {len(moved)} surface nodes onto the exact sphere / cylinder, move max {disp.max():.4f} mm, '
          f'median {np.median(disp):.4f} mm; largest turn of a triangle normal '
          f'{np.degrees(np.arccos(min(turn.min(), 1))):.1f} deg')
    P = Pn
print(f'surface mesh: {sum(len(t) for t in tris.values())} triangles ({time.time() - t0:.1f} s)')

# --- stage 2: the volume mesh on these surface triangles (discrete surfaces without parametrization: kept as they
# are; generate(3) on the stage-1 model would remesh the parametrized surfaces and lose the projection) -------------
gmsh.model.add('brain_tip_in_tumour')
E2 = np.concatenate([np.full(len(tris[b]), b) for b in sorted(group)])
add_surfaces(np.concatenate([tris[b] for b in sorted(group)]), E2, P)
for v in (GRAY, WHITE, TUMOUR):
    loop = gmsh.model.geo.addSurfaceLoop([b + 1 for b in volume_of[v]])
    gmsh.model.geo.addVolume([loop], v)
gmsh.model.geo.synchronize()
for v, name in ((GRAY, 'GRAY'), (WHITE, 'WHITE'), (TUMOUR, 'TUMOUR')):
    gmsh.model.addPhysicalGroup(3, [v], v, name)
for g, name in ((BRAIN_SURFACE, 'BRAIN_SURFACE'), (WALL, 'WALL'), (TIP, 'TIP'), (GW, 'GW'),
                (TUMOUR_SURFACE, 'TUMOUR_SURFACE')):
    gmsh.model.addPhysicalGroup(2, [b + 1 for b in group if group[b] == g], g, name)
gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: size(x, y, z))
gmsh.model.mesh.generate(3)
print(f'meshed in {time.time() - t0:.1f} s')
types, tags, conn = gmsh.model.mesh.getElements(3)
assert list(types) == [4], f'element types {types}: tetrahedra only expected'

for qual in ('minSICN', 'gamma'):
    q = gmsh.model.mesh.getElementQualities(tags[0], qual)
    print(f'{qual}: min {q.min():.4f}, 1% {np.percentile(q, 1):.4f}, median {np.median(q):.4f}, '
          f'count < 0.1: {(q < 0.1).sum()}, < 0.2: {(q < 0.2).sum()}')
print(f'mode {MODE}: {len(tags[0])} tetrahedra, {len(gmsh.model.mesh.getNodes()[0])} nodes; h_bulk {H_BULK} mm, '
      f'h_fine {H_FINE} mm, h_tip {H_TIP} mm')
gmsh.write(out)
print('wrote', out)
gmsh.finalize()
