"""Linear prediction of the beam of brain3d.py, to hold against its beam.png: the Rayleigh integral over the real brain
surface in a homogeneous medium, the window and delays of wcd/source.py (transducer_surface), obliquity factor cos,
surface normals pointing out of the brain. Serial, needs gmsh, reads the parameters of brain3d.py:

    python nots/rayleigh.py ../geometry/brain_lambride2022/mesh/brain_h15.msh

Prints the amplitude gain (pressure over P_SOURCE) at the focus, its peak on the beam axis and the transverse profile.
"""
import ast
import sys
from pathlib import Path

import gmsh
import numpy as np

src = (Path(__file__).resolve().parent.parent / "brain3d.py").read_text()
par = {line.split("=")[0].strip(): ast.literal_eval(line.split("=", 1)[1].split("#")[0].strip()) for line in src.splitlines()
       if line.split("=")[0].strip() in ("FREQ", "WINDOW", "RADIUS", "FOCUS", "C_REF")}
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.open(sys.argv[1])
tags, xyz, _ = gmsh.model.mesh.getNodes()
X = np.zeros((int(tags.max()) + 1, 3))
X[tags.astype(int)] = xyz.reshape(-1, 3) * 1e-3
tri = np.concatenate([np.asarray(gmsh.model.mesh.getElements(2, e)[2][0], dtype=int).reshape(-1, 3)
                      for e in gmsh.model.getEntitiesForPhysicalGroup(2, 1)])
gmsh.finalize()
P = X[tri]
cen = P.mean(axis=1)
nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
area = 0.5 * np.linalg.norm(nrm, axis=1)
nrm /= 2 * area[:, None]
nrm *= np.sign(((cen - X[np.unique(tri)].mean(axis=0)) * nrm).sum(axis=1))[:, None]
F, W, k = np.array(par["FOCUS"]), np.array(par["WINDOW"]), 2 * np.pi * par["FREQ"] / par["C_REF"]
d = np.linalg.norm(cen - W, axis=1)
m = d < par["RADIUS"]
chi = np.exp(1 - 1 / (1 - (d[m] / par["RADIUS"]) ** 4))
RF = np.linalg.norm(cen[m] - F, axis=1)


def gain(q, oblique=lambda c: c, a=0.0):
    """|p(q)|/P_SOURCE: (k/2 pi) |int chi f(cos) e^{ik (R_F - R) - a R}/R dS|: f(cos) = cos, or 2 cos/(1 + cos), the
    obliquity of the absorbing datum (F + c v = g) on a tilted face; a the attenuation (Np/m)."""
    R = np.linalg.norm(cen[m] - q, axis=1)
    cos = np.clip((nrm[m] * (cen[m] - q)).sum(axis=1) / R, 0.0, None)
    return k / (2 * np.pi) * abs(np.sum(chi * area[m] * oblique(cos) * np.exp(1j * k * (RF - R) - a * R) / R))


axis = (W - F) / np.linalg.norm(W - F)
s = np.arange(-0.03, 0.0401, 0.005)
along = [gain(F + a * axis) for a in s]
side = np.cross(axis, [0.0, 0.0, 1.0])
print(f"window: {area[m].sum() * 1e4:.1f} cm^2, {m.sum()} surface triangles, distances to the focus {RF.min() * 1e3:.0f}..{RF.max() * 1e3:.0f} mm")
print(f"gain at the focus {gain(F):.2f}; with 2 cos/(1 + cos) {gain(F, lambda c: 2 * c / (1 + c)):.2f}, and attenuation 0.8 Np/m "
      f"{gain(F, lambda c: 2 * c / (1 + c), 0.8):.2f}; on the axis {max(along):.2f} at {s[int(np.argmax(along))] * 1e3:+.0f} mm towards the window")
print("across the beam at 0, 4, 8, 12, 16 mm:", np.round([gain(F + a * side) for a in (0, 0.004, 0.008, 0.012, 0.016)], 2))
