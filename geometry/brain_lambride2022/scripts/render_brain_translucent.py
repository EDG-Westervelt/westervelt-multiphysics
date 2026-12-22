"""Translucent 3D view of the re-meshed brain (tip in the tumour): brain surface and gray-white interface
transparent, tumour (red) and catheter (blue) opaque; two viewpoints. The catheter part outside the brain,
which is not in the tissue mesh, is taken from the COMSOL surfaces (domain 4 against the outside).
Usage: python -I render_brain_translucent.py <tets.msh> <comsol mesh_tip_outside.npz> <out.png>"""
import sys
import numpy as np
import meshio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch

m = meshio.read(sys.argv[1]); P = m.points                                   # mm
tris = {}
for blk, tags in zip(m.cells, m.cell_data['gmsh:physical']):
    if blk.type == 'triangle':
        for t in np.unique(tags):
            tris.setdefault(int(t), []).append(blk.data[tags == t])
tris = {k: np.concatenate(v) for k, v in tris.items()}
c = np.load(sys.argv[2]); X = c['points'] * 1e3
ud = c['tri_updown']; out_cath = c['tri'][((ud[:, 0] == 0) & (ud[:, 1] == 4)) | ((ud[:, 0] == 4) & (ud[:, 1] == 0))]

# (triangles in mm, colour, alpha): brain surface, gray-white interface, tumour, catheter wall + tip + outside part
layers = [(P[tris[1]], '#8e86a8', 0.10), (P[tris[10]], '#d9c48f', 0.07),
          (P[tris[11]], '#c0392b', 1.0), (P[tris[2]], '#1f4e8c', 1.0), (P[tris[3]], '#1f4e8c', 1.0),
          (X[out_cath], '#1f4e8c', 1.0)]
light = np.array([0.4, -0.5, 0.75]); light /= np.linalg.norm(light)
polys, cols = [], []
for T, col, al in layers:
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30
    sh = 0.55 + 0.45 * np.abs(n @ light)
    rgb = np.clip(np.array(to_rgb(col))[None, :] * sh[:, None], 0, 1)
    polys.extend(T); cols.extend(np.c_[rgb, np.full(len(T), al)])
cols = np.array(cols)
lo, hi = P.min(0), P.max(0); ctr = (lo + hi) / 2; r = (hi - lo).max() / 2 * 0.78
fig = plt.figure(figsize=(16, 6.6))
for i, (elev, azim, title) in enumerate([(12, -100, 'view along the y axis (both hemispheres)'), (28, -38, 'oblique view')]):
    ax = fig.add_subplot(1, 2, i + 1, projection='3d')
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors='none'))
    ax.set_xlim(ctr[0] - r, ctr[0] + r); ax.set_ylim(ctr[1] - r, ctr[1] + r); ax.set_zlim(ctr[2] - r, ctr[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.3); ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
    ax.set_title(title, fontsize=12)
fig.legend(handles=[Patch(color='#8e86a8', alpha=0.5, label='brain surface (transparent)'),
                    Patch(color='#d9c48f', alpha=0.6, label='gray-white matter interface (transparent)'),
                    Patch(color='#c0392b', label='tumour (sphere, r = 6 mm)'), Patch(color='#1f4e8c', label='catheter (r = 1.5 mm)')],
           loc='lower center', ncol=4, fontsize=11, frameon=False)
fig.suptitle('Brain model of Lambride et al. (2022), catheter tip in the tumour: re-meshed tetrahedral geometry '
             f'({sum(len(b.data) for b in m.cells if b.type == "tetra")} tetrahedra, mm)', fontsize=12)
fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0.06, wspace=0.0)
fig.savefig(sys.argv[3], dpi=150); print('saved', sys.argv[3])
