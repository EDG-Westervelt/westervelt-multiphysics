"""3D cut-away picture of the tetrahedral re-mesh (remesh_brain.py), as render3d.py for the COMSOL mesh: keep the tets
with centroid x <= X0 and draw every face of them that is not shared by two kept tets (the brain surface, the
catheter hole and the cut surface), coloured by volume tag; faces on the catheter wall (WALL = 2) and the tip
(TIP = 3) are coloured as such. Coordinates in mm.
Usage: python -I render_tets.py <brain_tip_in_tumour_tets.msh> <out.png> [X0 in mm, default 10] [zoom]
'zoom' keeps only a block around the tumour and the catheter tip (|y - 25| <= 12, 58 <= z <= 86, x >= -2 mm)."""
import sys
import numpy as np
import gmsh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

COL = {1: '#7d7398', 2: '#cdb88a', 3: '#c0392b', 'wall': '#1f4e8c', 'tip': '#f1c40f'}
NAMES = {1: 'gray matter (GRAY = 1)', 2: 'white matter (WHITE = 2)', 3: 'tumour (TUMOUR = 3)',
         'wall': 'catheter wall (WALL = 2)', 'tip': 'catheter tip (TIP = 3)'}
FACES = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]

gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0); gmsh.open(sys.argv[1])
nt, xyz, _ = gmsh.model.mesh.getNodes()
X = np.zeros((int(nt.max()) + 1, 3)); X[nt.astype(np.int64)] = xyz.reshape(-1, 3)
cells, dom = [], []
for v in (1, 2, 3):
    for e in gmsh.model.getEntitiesForPhysicalGroup(3, v):
        C = gmsh.model.mesh.getElements(3, e)[2][0].reshape(-1, 4).astype(np.int64); cells.append(C); dom += [v] * len(C)
cells, dom = np.concatenate(cells), np.array(dom)
special = {}
for g, name in ((2, 'wall'), (3, 'tip')):
    for e in gmsh.model.getEntitiesForPhysicalGroup(2, g):
        for t in gmsh.model.mesh.getElements(2, e)[2][0].reshape(-1, 3).astype(np.int64):
            special[tuple(sorted(t))] = name
gmsh.finalize()

X0 = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
ZOOM = len(sys.argv) > 4 and sys.argv[4] == 'zoom'
cen = X[cells].mean(1); keep = cen[:, 0] <= X0
if ZOOM:
    keep &= (np.abs(cen[:, 1] - 25) <= 12) & (cen[:, 2] >= 58) & (cen[:, 2] <= 86) & (cen[:, 0] >= -2)
F = np.concatenate([cells[keep][:, list(f)] for f in FACES])
D = np.tile(dom[keep], 4)
key = np.sort(F, 1)
_, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
once = first[count == 1]
polys, cols = [], []
light = np.array([0.55, 0.35, 0.75]); light /= np.linalg.norm(light)
for i in once:
    P = X[F[i]]
    n = np.cross(P[1] - P[0], P[2] - P[0]); n /= (np.linalg.norm(n) + 1e-30)
    shade = 0.62 + 0.38 * abs(np.dot(n, light))
    c = COL[special.get(tuple(key[i]), D[i])]
    polys.append(P); cols.append(tuple(np.clip(np.array(to_rgb(c)) * shade, 0, 1)))
print('faces drawn', len(polys))
fig = plt.figure(figsize=(11, 10))
ax = fig.add_subplot(projection='3d')
ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.45),
                                     linewidths=(0.15 if ZOOM else 0.08)))
lo, hi = X[cells.ravel()].min(0), X[cells.ravel()].max(0); c = (lo + hi) / 2; r = (hi - lo).max() / 2 * 0.82
if ZOOM:
    c = np.array([4.0, 25.0, 72.0]); r = 15.0
ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=(22 if ZOOM else 14), azim=(35 if ZOOM else 28)); ax.set_axis_off()
ax.legend(handles=[Patch(color=COL[d], label=NAMES[d]) for d in NAMES], loc='upper left', fontsize=11, frameon=False)
nv = len(np.unique(cells))
ax.set_title('Tetrahedral re-mesh (Gmsh, no boundary layers) of the brain model of Lambride et al. (2022), '
             'catheter tip in the tumour\n' + ('zoom: block of tissue around the tumour and the catheter tip; ' if ZOOM else '') +
             f'catheter removed (a hole); cut at x = {X0:g} mm through the catheter axis\n'
             f'{nv} vertices, {len(cells)} tetrahedra; h about 1 mm near the tumour and the catheter '
             '(0.5 mm at the tip), median edge 3.9 mm in the bulk', fontsize=10)
fig.subplots_adjust(left=0, right=1, top=0.93, bottom=0)
fig.savefig(sys.argv[2], dpi=170); print('saved', sys.argv[2])
