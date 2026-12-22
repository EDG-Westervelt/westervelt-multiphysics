"""Load the re-meshed brain (remesh_brain.py) in Firedrake and check it: cell type, numbers of cells and vertices, the
tags Firedrake sees, the volume of each volume tag and the area of each surface tag (ds for the exterior tags, dS for
the interior interfaces) against the COMSOL mesh, edge lengths and a quality measure, and the shortest edge h_min
that sets the explicit acoustic step (wcd/coupled.py acoustic_dt: dt_wave = h_min/(10 c q_u^2)) against the COMSOL
mesh with its boundary layers. New mesh in mm; the COMSOL npz in m (converted to mm here).
Usage (Firedrake env): python check_brain_mesh.py <brain_tip_in_tumour_tets.msh> <mesh_tip_outside.npz>"""
import sys
import numpy as np
from firedrake import Constant, Mesh, assemble, dS, ds, dx

GRAY, WHITE, TUMOUR = 1, 2, 3
BRAIN_SURFACE, WALL, TIP, GW, TUMOUR_SURFACE = 1, 2, 3, 10, 11
TET_EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def tet_measures(P):
    """Edge lengths (n, 6), volume, inradius r = 3V/S, circumradius R and radius ratio 3r/R (1 = regular tet)."""
    L = np.stack([np.linalg.norm(P[:, j] - P[:, i], axis=1) for i, j in TET_EDGES], 1)
    a, b, c = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]
    V = np.abs(np.einsum('ij,ij->i', a, np.cross(b, c))) / 6
    S = sum(np.linalg.norm(np.cross(P[:, j] - P[:, i], P[:, k] - P[:, i]), axis=1) / 2
            for i, j, k in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
    r = 3 * V / S
    # circumradius: |a|^2 (b x c) + |b|^2 (c x a) + |c|^2 (a x b) = 12 V (centre - P0)
    num = (np.sum(a * a, 1)[:, None] * np.cross(b, c) + np.sum(b * b, 1)[:, None] * np.cross(c, a)
           + np.sum(c * c, 1)[:, None] * np.cross(a, b))
    R = np.linalg.norm(num, axis=1) / (12 * V)
    return L, V, r, R, 3 * r / R


mesh = Mesh(sys.argv[1])
cm = np.load(sys.argv[2]); Xc = cm['points'] * 1e3
print(f'cell: {mesh.ufl_cell()}, gdim {mesh.geometric_dimension}, {mesh.num_cells()} cells, {mesh.num_vertices()} vertices')
dm = mesh.topology_dm
print('cell tags (Cell Sets)', sorted(dm.getLabelIdIS('Cell Sets').indices.tolist()),
      '| facet tags (Face Sets)', sorted(dm.getLabelIdIS('Face Sets').indices.tolist()))

# --- volumes (COMSOL domains 1..3 do not contain the catheter: it was its own domain 4) ---------------------------
def comsol_volume(d):
    v = 0.0
    for t in ('tet', 'prism', 'hex', 'pyr'):
        from scipy.spatial import ConvexHull
        for e in cm[t][cm[t + '_entity'] == d]:
            P = Xc[e]
            v += abs(np.linalg.det(P[1:] - P[0])) / 6 if t == 'tet' else ConvexHull(P).volume
    return v


one = Constant(1.0)
print('\nvolume tag        new [cm^3]    COMSOL [cm^3]   rel. diff')
vol_tot = 0.0
for v, name in ((GRAY, 'GRAY'), (WHITE, 'WHITE'), (TUMOUR, 'TUMOUR')):
    a = assemble(one * dx(v, domain=mesh)) / 1e3; b = comsol_volume(v) / 1e3; vol_tot += a
    print(f'{name:8s} {v:2d}   {a:12.4f}   {b:12.4f}   {(a - b) / b:+.3%}')
print(f'all        {assemble(one * dx(domain=mesh)) / 1e3:12.4f} (sum of tags {vol_tot:.4f})'
      f'; catheter (COMSOL domain 4, removed) {comsol_volume(4) / 1e3:.4f}')
r_t, r_c = 6.0, 1.5
z_cut = 70 + np.sqrt(r_t**2 - r_c**2); h_c = 70 + r_t - z_cut       # catheter meets the sphere at z_cut; cap height
v_in = np.pi * r_c**2 * (z_cut - 73.5) + np.pi * h_c**2 * (3 * r_t - h_c) / 3   # catheter part inside the ball
print(f'exact tumour (ball r = 6 mm minus the catheter part {v_in:.3f} mm^3): {(4 / 3 * np.pi * r_t**3 - v_in) / 1e3:.4f} cm^3')

# --- surface areas --------------------------------------------------------------------------------------------------
tri, ent, ud = cm['tri'], cm['tri_entity'], cm['tri_updown']
area_c = {}
for b in np.unique(ent):
    P = Xc[tri[ent == b]]; area_c[int(b)] = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2
pair = {int(b): tuple(sorted(map(int, ud[ent == b][0]))) for b in np.unique(ent)}
tip_b = [b for b in pair if pair[b] == (3, 4) and np.ptp(Xc[tri[ent == b]][..., 2]) < 1e-9][0]
groups = {BRAIN_SURFACE: [b for b in pair if pair[b] in ((0, 1), (0, 2))],
          WALL: [b for b in pair if pair[b] in ((1, 4), (2, 4), (3, 4)) and b != tip_b], TIP: [tip_b],
          GW: [b for b in pair if pair[b] == (1, 2)], TUMOUR_SURFACE: [b for b in pair if pair[b] == (2, 3)]}
exact = {TIP: np.pi * 1.5**2, TUMOUR_SURFACE: 4 * np.pi * 36 - 2 * np.pi * 6 * h_c}
print('\nsurface tag              measure   new [cm^2]   COMSOL [cm^2]   rel. diff   exact [cm^2]')
for g, name in ((BRAIN_SURFACE, 'BRAIN_SURFACE'), (WALL, 'WALL'), (TIP, 'TIP'), (GW, 'GW'),
                (TUMOUR_SURFACE, 'TUMOUR_SURFACE')):
    meas = 'ds' if g < 10 else 'dS'
    a = assemble(one * (ds(g, domain=mesh) if g < 10 else dS(g, domain=mesh))) / 100
    b = sum(area_c[k] for k in groups[g]) / 100
    ex = f'{exact[g] / 100:.5f}' if g in exact else '-'
    print(f'{name:14s} {g:2d}       {meas}   {a:11.5f}   {b:11.5f}   {(a - b) / b:+8.3%}   {ex}')
print(f'all ds {assemble(one * ds(domain=mesh)) / 100:.5f} = ds(1)+ds(2)+ds(3) '
      f'{sum(assemble(one * ds(g, domain=mesh)) for g in (1, 2, 3)) / 100:.5f}; ds on interior tags '
      f'{assemble(one * ds(10, domain=mesh)) + assemble(one * ds(11, domain=mesh)):.3g}, dS on exterior tags '
      f'{sum(assemble(one * dS(g, domain=mesh)) for g in (1, 2, 3)):.3g} (these two checks make Firedrake warn\n'
      "'Subdomain (...) is empty' five times, as they should)")

# --- edges, quality, h_min --------------------------------------------------------------------------------------
X = mesh.coordinates.dat.data_ro
cells = mesh.coordinates.cell_node_map().values
L, V, r, R, q = tet_measures(X[cells])
E = np.unique(np.sort(np.concatenate([cells[:, [i, j]] for i, j in TET_EDGES]), 1), axis=0)
Le = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1)
print(f'\nnew mesh: {len(E)} edges, length min {Le.min():.4f} / 1% {np.percentile(Le, 1):.4f} / median {np.median(Le):.4f}'
      f' / max {Le.max():.4f} mm')
print(f'radius ratio 3 r_in/R_circ: min {q.min():.4f}, 1% {np.percentile(q, 1):.4f}, median {np.median(q):.4f};'
      f' cells with ratio < 0.1: {(q < 0.1).sum()}, < 0.2: {(q < 0.2).sum()}')
print(f'inradius min {r.min():.4f} mm, cell volume min {V.min():.4g} mm^3')
cen = X[cells].mean(1)
d_t = np.maximum(np.linalg.norm(cen - [10, 25, 70], axis=1) - 6, 0)
d_c = np.hypot(np.maximum(np.hypot(cen[:, 0] - 10, cen[:, 1] - 25) - 1.5, 0), np.maximum(73.5 - cen[:, 2], 0))
far = np.minimum(d_t, d_c) > 15
near = np.minimum(d_t, d_c) < 1
print(f'median cell edge: in the bulk (> 15 mm from tumour/catheter) {np.median(L[far]):.3f} mm, '
      f'near (< 1 mm, incl. the tumour) {np.median(L[near]):.3f} mm')

# COMSOL mesh: shortest edges per element type (prism and hex edges listed from the lexicographic corner order)
EDG = {'tet': TET_EDGES, 'prism': [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)],
       'pyr': [(0, 1), (1, 3), (3, 2), (2, 0), (0, 4), (1, 4), (2, 4), (3, 4)],
       'hex': [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]}
hc = {}
for t, ed in EDG.items():
    P = Xc[cm[t]]
    Lt = np.stack([np.linalg.norm(P[:, j] - P[:, i], axis=1) for i, j in ed], 1)
    hc[t] = Lt.min()
    print(f'COMSOL {t:5s}: {len(P):6d} elements, shortest edge {Lt.min():.4f} mm, median of per-element min '
          f'{np.median(Lt.min(1)):.4f} mm')
_, _, rc, _, qc = tet_measures(Xc[cm['tet']])
print(f'COMSOL tets: inradius min {rc.min():.4f} mm, radius ratio min {qc.min():.4f}')
hmin_c = min(hc.values())
print(f'\nh_min (shortest edge, the h_min of acoustic_dt): new {Le.min():.4f} mm, COMSOL {hmin_c:.4f} mm '
      f'(tets only {hc["tet"]:.4f} mm) -> explicit acoustic step about {Le.min() / hmin_c:.1f} times larger '
      f'({Le.min() / hc["tet"]:.1f} times vs the COMSOL tets alone); inradius: new {r.min():.4f}, COMSOL tets {rc.min():.4f} mm')
