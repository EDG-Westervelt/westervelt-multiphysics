"""Standard figures of a run of disk2d.py or cube3d.py, in serial (a parallel run is read back from its
checkpoint with one rank):

    python plot_run.py results/demos/disk2d_us_on
    python plot_run.py results/demos/cube3d_N8_us_on

Reads <run>/params.txt, <run>/history.csv and the checkpoint named in params.txt; writes into <run>/:
    history.png          drug mass, tip inflow, max D_h, max |v_h| (and max temperature rise) against t
    2D  snapshots.png    v and C at four times
        animation.gif    v and C at every snapshot
    3D  snapshots_x.png  v and C at four times on the slice x = 1/2 (through the tip centre, the source centre
                         and the focus), snapshots_z.png on the slice z = focus height
        animation_3d.gif v and C at every snapshot on the cube cut open along the beam axis x = y = 1/2
Colour scales: v symmetric, +-max |v| over all sampled snapshots; C on [0, C_in] = [0, 1].
A HEAT run gets a third column or panel, the temperature rise theta on [0, its largest nodal value over all
snapshots], with the hottest point of each time marked (the largest nodal value in the whole domain, theta_max of
history.csv; none before the rise starts). On the 3D slices the dot is that point projected onto the slice.
"""
import sys
from pathlib import Path

import numpy as np
from firedrake import Function, SpatialCoordinate, VectorFunctionSpace

from wcd.io import checkpoint_mesh, checkpoint_read, checkpoint_times, history_read, params_read, say
from wcd.mesh import cube_tip
from wcd.plots import (animation, animation_3d, cube_outline, cutaway_sampler, disk_outline, field_sampler,
                        history_figure, hot_mark, sample, slice_plane, snapshots_figure)

# === parameters ===========================================================================================
TIMES = None             # times of the snapshot figures (None: the snapshots nearest to T/4, T/2, 3T/4, T)
REFINE = 6               # 2D: sample points per cell edge (Gouraud shading in between)
FPS, DPI = 10, 90        # frames per second and resolution of the 2D animation
FPS_3D, DPI_3D = 6, 90   # the same for the 3D animation
CUT_N = 40               # 3D animation: sample cells per unit length on each face of the cut-open cube
CMAP_THETA = "inferno"   # colour map of the temperature rise
# === end of parameters ====================================================================================

run = Path(sys.argv[1])
p = params_read(run / "params.txt")
ckpt = p["checkpoint"]
mesh = checkpoint_mesh(ckpt)
indices, times = checkpoint_times(ckpt, "C")
T = times[-1]
picks = sorted({int(np.argmin(np.abs(np.array(times) - s))) for s in (TIMES or (T / 4, T / 2, 3 * T / 4, T))})
say(f"{run.name}: {len(times)} snapshots, t = {times[0]:g} .. {T:g}; figures at t = "
    + ", ".join(f"{times[i]:g}" for i in picks))

history_figure(history_read(run / "history.csv"), run / "history.png")

heat = bool(p.get("HEAT"))
names = ["v", "C"] + (["theta"] if heat else [])
hot, nodes = [], None                                    # per snapshot: hottest node, its theta


def track(theta):
    """Add the hottest point of this snapshot to hot."""
    global nodes
    if nodes is None:
        V = VectorFunctionSpace(mesh, theta.function_space().ufl_element())
        nodes = np.array(Function(V).interpolate(SpatialCoordinate(mesh)).dat.data_ro)
    i = int(np.argmax(theta.dat.data_ro))
    hot.append((nodes[i], float(theta.dat.data_ro[i])))


def hot_marks(which, drop=None):
    """mark for the figures: hot_mark in the rise column (the last) at the snapshots `which`, the coordinate drop
    of the point removed (a 3D slice)."""
    tlim = max(th for _, th in hot)

    def mark(ax, j, i):
        point, th = hot[which[i]]
        if j == 2 and th > 1e-3 * tlim:
            hot_mark(ax, point if drop is None else np.delete(point, drop), th)
    return mark


if mesh.geometric_dimension == 2:
    # ---- 2D: sample v and C of every snapshot on the refined cells
    Sm = field_sampler(mesh, refine=REFINE)
    v_s, C_s, T_s = [], [], []
    for k in indices:
        f, _ = checkpoint_read(ckpt, mesh, names, k)
        v_s.append(sample(Sm, f["v"]))
        C_s.append(sample(Sm, f["C"]))
        if heat:
            T_s.append(sample(Sm, f["theta"]))
            track(f["theta"])
    vlim = max(float(np.abs(x).max()) for x in v_s) or 1.0
    tlim = (max(th for _, th in hot) or 1.0) if heat else None
    outline = lambda ax: disk_outline(ax, p["FOCUS"])            # noqa: E731
    snapshots_figure(Sm, [times[i] for i in picks], [("v", [v_s[i] for i in picks], "RdBu_r", -vlim, vlim),
                                                     ("C", [C_s[i] for i in picks], "viridis", 0.0, 1.0)]
                     + ([("rise", [T_s[i] for i in picks], CMAP_THETA, 0.0, tlim)] if heat else []),
                     run / "snapshots.png", outline, mark=hot_marks(picks) if heat else None)
    animation(Sm, times, [("v", v_s, "RdBu_r", -vlim, vlim), ("C", C_s, "viridis", 0.0, 1.0)]
              + ([("rise", T_s, CMAP_THETA, 0.0, tlim)] if heat else []), run / "animation.gif",
              fps=FPS, dpi=DPI, decorate=outline, mark=hot_marks(range(len(times))) if heat else None)
    say(f"wrote history.png, snapshots.png, animation.gif in {run} (v on +-{vlim:.3g})")
else:
    # ---- 3D: sample v and C of every snapshot on the slices x = 1/2, z = focus height and the cut-open cube
    N, focus, radius = p["N"], p["FOCUS"], p["SRC_RADIUS"]
    k1, k2 = cube_tip(N)
    tip = (k1 / N, k2 / N)
    x0, z0 = slice_plane(0.5, N), slice_plane(focus[2], N)
    samplers = {"x": field_sampler(mesh, axis=0, value=x0), "z": field_sampler(mesh, axis=2, value=z0),
                "cut": cutaway_sampler(mesh, N, n=CUT_N)}
    vals = {(name, s): [] for name in names for s in samplers}
    for k in indices:
        f, _ = checkpoint_read(ckpt, mesh, names, k)
        for (name, s), out in vals.items():
            out.append(sample(samplers[s], f[name]))
        if heat:
            track(f["theta"])
    vlim = max(float(np.nanmax(np.abs(x))) for s in samplers for x in vals["v", s]) or 1.0
    tlim = (max(th for _, th in hot) or 1.0) if heat else None
    for s, axis, value in (("x", 0, x0), ("z", 2, z0)):
        where = f"{'xyz'[axis]} = {value:.4g}"
        snapshots_figure(samplers[s], [times[i] for i in picks],
                         [(f"v, {where}", [vals["v", s][i] for i in picks], "RdBu_r", -vlim, vlim),
                          (f"C, {where}", [vals["C", s][i] for i in picks], "viridis", 0.0, 1.0)]
                         + ([(f"rise, {where}", [vals["theta", s][i] for i in picks], CMAP_THETA, 0.0, tlim)]
                            if heat else []),
                         run / f"snapshots_{s}.png", lambda ax, a=axis, v=value: cube_outline(ax, a, v, tip, radius, focus),
                         mark=hot_marks(picks, axis) if heat else None)
    animation_3d(samplers["cut"], times, [("acoustic velocity v", vals["v", "cut"], "RdBu_r", -vlim, vlim),
                                          ("drug concentration C", vals["C", "cut"], "viridis", 0.0, 1.0)]
                 + ([("temperature rise (K)", vals["theta", "cut"], CMAP_THETA, 0.0, tlim)] if heat else []),
                 run / "animation_3d.gif", tip, focus,
                 title=f"{run.name}: cube cut open along the beam axis x = y = 1/2 (tip red, focus dot; transducer "
                       "disc on the bottom face)", fps=FPS_3D, dpi=DPI_3D,
                 mark=hot_marks(range(len(times))) if heat else None)
    say(f"wrote history.png, snapshots_x.png, snapshots_z.png, animation_3d.gif in {run} "
        f"(v on +-{vlim:.3g})")
