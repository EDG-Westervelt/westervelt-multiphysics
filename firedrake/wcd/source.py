"""Transducer source on the absorbing boundary (zero initial data):

    g(t, x) = 2 c(x) A chi(x) ramp(t - tau(x)) sin(omega (t - tau(x))),   omega = 2 pi f,

entered as the ABC datum (gu, gv, g_v) = (g / c^2, 0, 0) (edg.edg_setup), so that g = 2 c v_in injects an
incoming wave of velocity amplitude about A. ramp is a C-infinity start-up from 0 to 1 over t_ramp,
tau(x) = (D_max - |x - F|)/c_ref the focusing delays towards the focus F (waves from every source point reach
F in phase in a homogeneous medium of speed c_ref; D_max the largest distance from the window to F).
2D: chi a C-infinity bump in x on [x_lo, x_hi], restricted to y < 0 (the bottom of the arc of the catheter
disk). 3D: chi(x) = exp(1 - 1/(1 - r^2/R^2)) for r < R, r the in-plane distance from the window centre (the
disc of radius R in the plane through `centre` with normal `normal`). On a curved boundary (transducer_surface) the
window is a ball instead: chi(x) = exp(1 - 1/(1 - (r/R)^4)), flat in the middle, r = |x - centre|, centre a boundary
point; chi vanishes outside the ball, so g can be the datum of the whole boundary id.
"""
import math

import numpy as np
from firedrake import SpatialCoordinate, conditional, exp, gt, lt, max_value, sin, sqrt


def smooth_step(z):
    """C-infinity step: 0 for z <= 0, 1 for z >= 1 (UFL)."""
    e0 = exp(-1.0 / max_value(z, 1e-14))
    e1 = exp(-1.0 / max_value(1.0 - z, 1e-14))
    return conditional(lt(z, 0.0), 0.0, conditional(gt(z, 1.0), 1.0, e0 / (e0 + e1)))


def transducer_2d(mesh, t, c, c_ref, amp=0.1, freq=4.0, t_ramp=0.25, focus=(0.0, -0.15), x_lo=-0.4, x_hi=0.4):
    """g on the arc of the catheter disk (module docstring); t a Constant, c the sound speed (UFL or number)."""
    x, y = SpatialCoordinate(mesh)
    xm, hw = 0.5 * (x_lo + x_hi), 0.5 * (x_hi - x_lo)
    xi2 = ((x - xm) / hw) ** 2
    window = conditional(lt(xi2, 1.0), exp(1.0 - 1.0 / max_value(1.0 - xi2, 1e-14)), 0.0)
    chi = conditional(lt(y, 0.0), window, 0.0)
    xs = np.linspace(x_lo, x_hi, 401)
    ys = -np.sqrt(1.0 - xs ** 2)
    dmax = float(np.max(np.hypot(xs - focus[0], ys - focus[1])))
    s = t - (dmax - sqrt((x - focus[0]) ** 2 + (y - focus[1]) ** 2)) / c_ref
    return 2.0 * c * amp * chi * smooth_step(s / t_ramp) * sin(2 * math.pi * freq * s)


def transducer_3d(mesh, t, c, c_ref, amp=0.1, freq=4.0, t_ramp=0.25, focus=(0.5, 0.5, 0.75), centre=(0.5, 0.5, 0.0),
                  radius=0.3, normal=(0.0, 0.0, 1.0)):
    """g on a disc window (module docstring; on the cube: the window SRC on z = 0)."""
    centre, nrm = np.asarray(centre, dtype=float), np.asarray(normal, dtype=float)
    nrm = nrm / np.linalg.norm(nrm)
    X = SpatialCoordinate(mesh)
    d = [X[i] - centre[i] for i in range(3)]
    dn = sum(d[i] * nrm[i] for i in range(3))
    r2 = (sum(di * di for di in d) - dn * dn) / radius ** 2                  # (in-plane radius / R)^2
    chi = conditional(lt(r2, 1.0), exp(1.0 - 1.0 / max_value(1.0 - r2, 1e-14)), 0.0)
    a = centre - np.asarray(focus, dtype=float)
    an = float(a @ nrm)
    d_max = math.sqrt(an ** 2 + (float(np.linalg.norm(a - an * nrm)) + radius) ** 2)
    s = t - (d_max - sqrt(sum((X[i] - focus[i]) ** 2 for i in range(3)))) / c_ref
    return 2.0 * c * amp * chi * smooth_step(s / t_ramp) * sin(2 * math.pi * freq * s)


def transducer_surface(mesh, t, c, c_ref, amp, freq, t_ramp, focus, centre, radius, d_max):
    """g on a curved boundary (module docstring); d_max: an upper bound of |x - focus| on the window, so that no
    delay is negative (every point starts from rest)."""
    X = SpatialCoordinate(mesh)
    r4 = (sum((X[i] - centre[i]) ** 2 for i in range(3)) / radius ** 2) ** 2
    chi = conditional(lt(r4, 1.0), exp(1.0 - 1.0 / max_value(1.0 - r4, 1e-14)), 0.0)
    s = t - (d_max - sqrt(sum((X[i] - focus[i]) ** 2 for i in range(3)))) / c_ref
    return 2.0 * c * amp * chi * smooth_step(s / t_ramp) * sin(2 * math.pi * freq * s)
