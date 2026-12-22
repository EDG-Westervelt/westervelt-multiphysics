"""Export the surfaces of the re-meshed brain (and the catheter part outside the brain from the COMSOL file) to a
MATLAB .mat file for matlab/plot_brain_3d.m. Units mm; triangle indices 1-based.
Usage: python -I export_surfaces_mat.py <tets.msh> <comsol mesh_tip_outside.npz> <out.mat>"""
import sys
import numpy as np
import meshio
from scipy.io import savemat

m = meshio.read(sys.argv[1]); P = m.points
tris = {}
for blk, tags in zip(m.cells, m.cell_data['gmsh:physical']):
    if blk.type == 'triangle':
        for t in np.unique(tags):
            tris.setdefault(int(t), []).append(blk.data[tags == t])
tris = {k: np.concatenate(v) for k, v in tris.items()}
c = np.load(sys.argv[2]); X = c['points'] * 1e3
ud = c['tri_updown']
sel = ((ud[:, 0] == 0) & (ud[:, 1] == 4)) | ((ud[:, 0] == 4) & (ud[:, 1] == 0))
T = c['tri'][sel]; used = np.unique(T); remap = -np.ones(len(X), int); remap[used] = np.arange(len(used))
savemat(sys.argv[3], {
    'V': P.astype(float),                                   # vertices of the tissue mesh [mm]
    'F_brain': tris[1] + 1, 'F_gw': tris[10] + 1, 'F_tumour': tris[11] + 1,
    'F_wall': tris[2] + 1, 'F_tip': tris[3] + 1,
    'V_cath_out': X[used], 'F_cath_out': remap[T] + 1,      # catheter outside the brain (COMSOL surfaces)
    'n_tets': np.array([[sum(len(b.data) for b in m.cells if b.type == 'tetra')]]),
}, do_compression=True)
print('saved', sys.argv[3], {k: len(v) for k, v in tris.items()}, 'catheter outside', len(T))
