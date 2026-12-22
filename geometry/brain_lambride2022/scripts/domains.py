"""Volume, bounding box and centroid of each domain of the parsed mesh; boundaries and their neighbours.
Usage: python -I domains.py <mesh.npz>"""
import sys
import numpy as np
from scipy.spatial import ConvexHull
m = np.load(sys.argv[1]); X = m['points']
vol = {}; lo = {}; hi = {}; cen = {}
for t in ('tet', 'hex', 'prism', 'pyr'):
    E, D = m[t], m[t + '_entity']
    for e, d in zip(E, D):
        P = X[e]
        v = ConvexHull(P).volume if t != 'tet' else abs(np.linalg.det(P[1:] - P[0])) / 6
        vol[d] = vol.get(d, 0) + v
        cen[d] = cen.get(d, 0) + v * P.mean(0)
        lo[d] = np.minimum(lo.get(d, P.min(0)), P.min(0)); hi[d] = np.maximum(hi.get(d, P.max(0)), P.max(0))
for d in sorted(vol):
    n = {t: int((m[t + '_entity'] == d).sum()) for t in ('tet', 'hex', 'prism', 'pyr')}
    print(f'domain {d}: volume {vol[d]*1e6:9.3f} cm^3, centroid {(cen[d]/vol[d]*1e3).round(1)} mm, box {(lo[d]*1e3).round(1)} .. {(hi[d]*1e3).round(1)} mm, elements {n}')
ud = m['tri_updown']; ent = m['tri_entity']
for bnd in np.unique(ent):
    s = ud[ent == bnd]
    pairs = sorted(set(map(tuple, s.tolist())))
    area = sum(np.linalg.norm(np.cross(X[t[1]] - X[t[0]], X[t[2]] - X[t[0]])) / 2 for t in m['tri'][ent == bnd])
    print(f'boundary {bnd:2d}: {int((ent == bnd).sum()):5d} triangles, area {area*1e4:8.3f} cm^2, up/down {pairs}')
