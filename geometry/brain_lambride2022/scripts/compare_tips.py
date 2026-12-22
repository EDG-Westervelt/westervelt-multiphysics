"""Catheter tip in the two Figshare files of Lambride et al. (2022): sections through the catheter axis.
Usage: python -I compare_tips.py <inside-labelled.npz> <outside-labelled.npz> <out.png>"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.spatial import ConvexHull

COL = {1: '#b9b3c9', 2: '#efe7d2', 3: '#d1495b', 4: '#3d5a80'}
NAMES = {1: 'gray matter', 2: 'white matter', 3: 'tumour', 4: 'catheter'}


def section(m, X, axis, value):
    other = [k for k in range(3) if k != axis]; polys, doms = [], []
    for t in ('tet', 'prism', 'hex', 'pyr'):
        E, D = m[t], m[t + '_entity']; s = X[E][:, :, axis] - value
        cut = (s.min(1) < 0) & (s.max(1) > 0)
        for e, d in zip(E[cut], D[cut]):
            P = X[e]; sv = P[:, axis] - value; pts = []
            for i in range(len(e)):
                for j in range(i + 1, len(e)):
                    if sv[i] * sv[j] < 0:
                        a = sv[i] / (sv[i] - sv[j]); pts.append((P[i] + a * (P[j] - P[i]))[other])
            pts = np.unique(np.round(np.array(pts), 9), axis=0)
            if len(pts) >= 3:
                try:
                    h = ConvexHull(pts); polys.append(pts[h.vertices]); doms.append(d)
                except Exception:
                    pass
    return polys, doms


def zrange(m, X, dom):
    z = []
    for t in ('tet', 'prism', 'hex', 'pyr'):
        sel = m[t + '_entity'] == dom
        if sel.any():
            z.append(X[m[t][sel]][:, :, 2].ravel())
    z = np.concatenate(z); return z.min(), z.max()


fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
for ax, path, label in zip(axes, sys.argv[1:3], ['"Catheter tip inside tumour" (19425653)', '"Catheter tip outside tumour" (19425656)']):
    m = np.load(path); X = m['points'] * 1e3
    nvol = sum(len(m[t]) for t in ('tet', 'prism', 'hex', 'pyr'))
    tlo, thi = zrange(m, X, 3); clo, chi = zrange(m, X, 4)
    polys, doms = section(m, X, 0, 10.03)
    ax.add_collection(PolyCollection(polys, facecolors=[COL[d] for d in doms], edgecolors='k', linewidths=0.2))
    ax.set_xlim(13, 37); ax.set_ylim(58, 84); ax.set_aspect('equal'); ax.set_xlabel('y [mm]'); ax.set_ylabel('z [mm]')
    ax.axhline(thi, color='k', lw=0.7, ls=':'); ax.axhline(clo, color='#3d5a80', lw=0.9, ls='--')
    where = 'inside' if clo < thi else 'outside'
    ax.set_title(f'Figshare label: {label}\nmesh: {len(X)} vertices, {nvol} volume elements\n'
                 f'catheter tip z = {clo:.1f} mm, tumour top z = {thi:.1f} mm  ->  tip {where} the tumour', fontsize=9)
for d in NAMES:
    axes[1].plot([], [], 's', color=COL[d], ms=9, label=NAMES[d])
axes[1].legend(loc='lower right', fontsize=8, framealpha=0.9)
fig.suptitle('Section x = 10.03 mm through the catheter axis (tumour centre (10, 25, 70) mm, radius 6 mm)', fontsize=11)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=160); print('saved', sys.argv[3])
