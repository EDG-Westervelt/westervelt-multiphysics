"""Standard figures (serial; a parallel run is read back from its checkpoint in serial).

Fields are drawn from samples taken by a sampler of the mesh (one sampler serves every Function on it):
    2D        every cell refined `refine` times (firedrake's FunctionPlotter, as firedrake.pyplot.tripcolor),
              drawn with Gouraud shading (field_sampler);
    3D slice  a regular n x n grid on the plane x_axis = value (field_sampler; PointEvaluator, points outside
              the mesh NaN); on a plane of mesh faces x = k/N, slice_plane moves the plane 1e-3/N into the
              cells on one side (else the jumps of the DG fields between the two cells show as lines);
    3D cut    the cube cut open along the beam axis x = y = 1/2 (cutaway_sampler): the quarter column
              x > 1/2, y < 1/2 removed; the cut faces x = 1/2, y = 1/2 and the outer faces y = 0, x = 1, z = 1
              sampled at the centres of n cells per unit length.
Animations (write_animation): the frames are rendered in full colour and written as a GIF with ONE adaptive
256-colour palette (octree) taken from all frames and Floyd-Steinberg dithering (a palette per frame without
dithering bands the colour maps).
"""
import math
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from .manufactured import ls_rate  # noqa: E402

LABELS = {"mass": "drug mass  int C", "tip_inflow": "tip inflow (numerical flux)", "D_max": "max D_h",
          "v_max": "max |v_h|", "C_max": "max C_h", "its": "GMRES iterations per solve",
          "theta_max": "max temperature rise (K)"}


# ---------------------------------------------------------------------------------------------------- samplers
def field_sampler(mesh, axis=0, value=0.5, n=161, refine=10):
    """A sampler of the Functions on mesh: in 2D every cell refined `refine` times, in 3D an n x n grid on the
    plane x_axis = value inside the bounding box."""
    if mesh.geometric_dimension == 2:
        from firedrake.pyplot.mpl import FunctionPlotter
        plotter = FunctionPlotter(mesh, refine)
        return SimpleNamespace(dim=2, plotter=plotter, tri=plotter.triangulation)
    from firedrake import PointEvaluator
    X = np.asarray(mesh.coordinates.dat.data_ro)
    box = [(float(X[:, i].min()), float(X[:, i].max())) for i in range(3)]
    others = [i for i in range(3) if i != axis]
    s, t = np.linspace(*box[others[0]], n), np.linspace(*box[others[1]], n)
    S, T = np.meshgrid(s, t)
    P = np.empty((S.size, 3))
    P[:, axis], P[:, others[0]], P[:, others[1]] = value, S.ravel(), T.ravel()
    return SimpleNamespace(dim=3, pe=PointEvaluator(mesh, P, tolerance=1e-10, missing_points_behaviour="ignore"),
                           shape=(n, n), extent=(s[0], s[-1], t[0], t[-1]), labels=["xyz"[i] for i in others])


def slice_plane(x, N):
    """x, or x moved 1e-3/N into the cells (x - 1e-3/N for x = 1) if x is a plane of mesh faces k/N."""
    k = round(x * N)
    if abs(x * N - k) > 1e-9:
        return x
    return x + 1e-3 / N if k < N else x - 1e-3 / N


def cutaway_sampler(mesh, N, n=40):
    """The sampler of the cube cut open along the beam axis (module docstring): the quadrilaterals, their
    shading and the sample points (cut faces 1e-3/N inside the remaining cells, outer faces 1e-9 inside)."""
    from firedrake import PointEvaluator
    d, e = 1e-3 / N, 1e-9

    def face(fix, val, ra, rb, inner):
        o = [i for i in range(3) if i != fix]
        na, nb = max(1, round(n * (ra[1] - ra[0]))), max(1, round(n * (rb[1] - rb[0])))
        A, B = np.linspace(*ra, na + 1), np.linspace(*rb, nb + 1)
        quads, pts = [], []
        for i in range(na):
            for j in range(nb):
                q = np.zeros((4, 3))
                q[:, fix] = val
                q[:, o[0]] = [A[i], A[i + 1], A[i + 1], A[i]]
                q[:, o[1]] = [B[j], B[j], B[j + 1], B[j + 1]]
                c = q.mean(axis=0)
                c[fix] = inner
                quads.append(q)
                pts.append(c)
        return quads, pts

    faces = [face(1, 0.0, (0, 0.5), (0, 1), e),              # outer face y = 0, x < 1/2
             face(0, 0.5, (0, 0.5), (0, 1), 0.5 - d),        # cut face x = 1/2 (cells x < 1/2)
             face(1, 0.5, (0.5, 1), (0, 1), 0.5 + d),        # cut face y = 1/2 (cells y > 1/2)
             face(0, 1.0, (0.5, 1), (0, 1), 1 - e)]          # outer face x = 1, y > 1/2
    top_q, top_p = face(2, 1.0, (0, 1), (0, 1), 1 - e)       # top face z = 1 without the removed quarter
    keep = [k for k, c in enumerate(top_p) if not (c[0] > 0.5 and c[1] < 0.5)]
    faces.append(([top_q[k] for k in keep], [top_p[k] for k in keep]))
    light = np.concatenate([np.full(len(f[0]), s) for f, s in zip(faces, (0.80, 0.92, 0.80, 0.92, 1.0))])
    pts = np.array([c for f in faces for c in f[1]])
    return SimpleNamespace(dim=3, pe=PointEvaluator(mesh, pts, tolerance=1e-10, missing_points_behaviour="ignore"),
                           shape=(len(pts),), quads=[q for f in faces for q in f[0]], light=light)


def sample(Sm, f):
    """The values of the Function f at the sample points of Sm."""
    if Sm.dim == 2:
        return np.array(Sm.plotter(f), dtype=float)
    return np.asarray(Sm.pe.evaluate(f), dtype=float).reshape(Sm.shape)


# ---------------------------------------------------------------------------------------------------- drawing
def draw(ax, Sm, vals, cmap, lo, hi, title=""):
    """Draw sampled values (2D, or a 3D slice) on ax (no colour bar)."""
    if Sm.dim == 2:
        im = ax.tripcolor(Sm.tri, vals, cmap=cmap, vmin=lo, vmax=hi, shading="gouraud")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        im = ax.imshow(vals, origin="lower", extent=Sm.extent, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xlabel(Sm.labels[0])
        ax.set_ylabel(Sm.labels[1])
    ax.set_title(title, fontsize=9)
    return im


def disk_outline(ax, focus, x_lo=-0.4, x_hi=0.4):
    """Catheter disk: arc (black), catheter wall (grey), tip (red), transducer window (green), focus (+)."""
    from .mesh import A, B, H
    th = np.linspace(np.arcsin(A) + np.pi / 2, 2 * np.pi + np.pi / 2 - np.arcsin(A), 400)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.6)
    ax.plot([-A, -A, A, A], [H, B, B, H], color="0.2", lw=1.6)
    ax.plot([-A, A], [B, B], color="tab:red", lw=2.2)
    xs = np.linspace(x_lo, x_hi, 60)
    ax.plot(xs, -np.sqrt(1 - xs ** 2), color="tab:green", lw=3.0, alpha=0.7, solid_capstyle="butt")
    ax.plot([focus[0]], [focus[1]], "k+", ms=8)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)


def cube_outline(ax, axis, value, tip, src_radius, focus):
    """On the slice x = value (axis 0; axes y, z): cube, tip (red), source window (green); on z = value (axis
    2; axes x, y): cube, tip patch (red dashed, on z = 1), source disc (green dashed, on z = 0); the focus (+)
    if it lies within 0.25 of the plane. tip = (t1, t2): the tip t1 <= x, y <= t2 on z = 1."""
    t1, t2 = tip
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="0.2", lw=1.0)
    if axis == 0:
        ax.plot([t1, t2], [1, 1], color="tab:red", lw=3.0, solid_capstyle="butt")
        half = math.sqrt(max(src_radius ** 2 - (value - 0.5) ** 2, 0.0))
        ax.plot([0.5 - half, 0.5 + half], [0, 0], color="tab:green", lw=3.0, alpha=0.8, solid_capstyle="butt")
        f = (focus[1], focus[2])
    else:
        ax.plot([t1, t2, t2, t1, t1], [t1, t1, t2, t2, t1], color="tab:red", lw=1.2, ls="--")
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(0.5 + src_radius * np.cos(th), 0.5 + src_radius * np.sin(th), color="tab:green", lw=1.2, ls="--")
        f = (focus[0], focus[1])
    if abs(focus[axis] - value) < 0.25:
        ax.plot([f[0]], [f[1]], "k+", ms=8)


def draw_cutaway(ax, Sm, vals, cmap, lo, hi, title, tip, focus):
    """The cube cut open (cutaway_sampler Sm) coloured by vals on a 3D axes, with the edges, the tip (red)
    and the focus (dot)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cols = plt.get_cmap(cmap)(Normalize(lo, hi)(np.nan_to_num(vals)))
    cols[:, :3] *= Sm.light[:, None]
    ax.add_collection3d(Poly3DCollection(Sm.quads, facecolors=cols, edgecolors=cols, linewidths=0.35))
    edges = [((0, 0, 0), (0.5, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 1)), ((0, 1, 0), (1, 1, 0)),
             ((1, 1, 0), (1, 0.5, 0)), ((0, 0, 1), (0.5, 0, 1)), ((0.5, 0, 1), (0.5, 0.5, 1)),
             ((0.5, 0.5, 1), (1, 0.5, 1)), ((1, 0.5, 1), (1, 1, 1)), ((1, 1, 1), (0, 1, 1)), ((0, 1, 1), (0, 0, 1)),
             ((0.5, 0, 0), (0.5, 0, 1)), ((1, 0.5, 0), (1, 0.5, 1)), ((1, 1, 0), (1, 1, 1)), ((0, 1, 0), (0, 1, 1)),
             ((0.5, 0, 0), (0.5, 0.5, 0)), ((0.5, 0.5, 0), (1, 0.5, 0)), ((0.5, 0.5, 0), (0.5, 0.5, 1))]
    for P0, P1 in edges:
        ax.plot(*zip(P0, P1), color="0.15", lw=0.7)
    t1, t2 = tip
    ax.plot([t1, 0.5, 0.5, t2, t2, t1, t1], [t1, t1, 0.5, 0.5, t2, t2, t1], [1.001] * 7, color="tab:red", lw=2.0)
    ax.scatter([focus[0]], [focus[1]], [focus[2]], color="k", s=14, depthshade=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1), zoom=1.08)
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11)


def hot_mark(ax, point, value):
    """The hottest point on ax, a dot labelled with its temperature above everything else: point = (x, y) on 2D
    axes, (x, y, z) on 3D axes (where the faces of draw_cutaway stay above the edges, as without the mark)."""
    dot = dict(s=46, color="#22d3ee", edgecolors="k", linewidths=1.0, zorder=10)
    text = dict(fontsize=9, color="w", zorder=10,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="0.1", edgecolor="#22d3ee", alpha=0.85))
    if len(point) == 3:
        ax.computed_zorder = False
        for line in ax.lines:
            line.set_zorder(0)
        ax.scatter(*([x] for x in point), depthshade=False, **dot)
        ax.text(point[0] + 0.06, point[1], point[2] + 0.06, f"max {value:.3g} K", **text)
    else:
        ax.scatter(*([x] for x in point), **dot)
        ax.annotate(f"max {value:.3g} K", point, xytext=(8, 8), textcoords="offset points", **text)


# ---------------------------------------------------------------------------------------------------- figures
def snapshots_figure(Sm, times, columns, out, decorate=None, mark=None):
    """Rows = times, columns = (name, list of sampled values per time, cmap, lo, hi); decorate(ax) draws the
    outlines, mark(ax, j, i) what belongs to column j at time i."""
    fig, axes = plt.subplots(len(times), len(columns), figsize=(4.2 * len(columns), 3.8 * len(times)), squeeze=False,
                             layout="constrained")
    for j, (name, vals, cmap, lo, hi) in enumerate(columns):
        for i, t in enumerate(times):
            im = draw(axes[i, j], Sm, vals[i], cmap, lo, hi, f"{name}, t = {t:.3g}")
            if decorate is not None:
                decorate(axes[i, j])
            if mark is not None:
                mark(axes[i, j], j, i)
        fig.colorbar(im, ax=axes[:, j].tolist(), shrink=0.6)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def history_figure(hist, out, keys=("mass", "tip_inflow", "D_max", "v_max", "theta_max")):
    """Time histories (a dict of arrays with the key t) in one row of panels (the keys present in hist)."""
    keys = [k for k in keys if k in hist]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.0 * len(keys), 3.2), squeeze=False)
    for ax, k in zip(axes[0], keys):
        ax.plot(hist["t"], hist[k], "-")
        ax.set_xlabel("t")
        ax.set_title(LABELS.get(k, k), fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def render(fig, draw_frame, n):
    """The RGB arrays of the figure after draw_frame(k), k = 0, ..., n - 1."""
    rgb = []
    for k in range(n):
        draw_frame(k)
        fig.canvas.draw()
        rgb.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    return rgb


def write_animation(rgb, out, fps):
    """The frames rgb as a GIF (one octree palette of all frames, Floyd-Steinberg dithering)."""
    from PIL import Image
    ms = int(round(1000 / fps))
    step = max(1, len(rgb) // 12)
    pal = Image.fromarray(np.concatenate([f[::2, ::2] for f in rgb[::step]], axis=0)).quantize(
        colors=256, method=Image.Quantize.FASTOCTREE)
    gif = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for f in rgb]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=ms, loop=0, disposal=1)


def animation(Sm, times, columns, out, fps=10, dpi=90, decorate=None, mark=None):
    """A GIF of 2D fields or 3D slices: one frame per time, the panels of `columns` (as snapshots_figure)."""
    fig, axes = plt.subplots(1, len(columns), figsize=(4.6 * len(columns), 4.2), squeeze=False, dpi=dpi)
    axes = axes[0]
    for ax, (_, _, cmap, lo, hi) in zip(axes, columns):
        fig.colorbar(ScalarMappable(norm=Normalize(lo, hi), cmap=cmap), ax=ax, fraction=0.046, pad=0.02)

    def frame(k):
        for j, (ax, (name, vals, cmap, lo, hi)) in enumerate(zip(axes, columns)):
            ax.clear()
            draw(ax, Sm, vals[k], cmap, lo, hi, f"{name}, t = {times[k]:.3f}")
            if decorate is not None:
                decorate(ax)
            if mark is not None:
                mark(ax, j, k)

    write_animation(render(fig, frame, len(times)), out, fps)
    plt.close(fig)


def animation_3d(Sm, times, columns, out, tip, focus, title="", fps=6, dpi=90, mark=None):
    """The GIF of the cube cut open (cutaway_sampler Sm), panels and mark as in animation."""
    fig = plt.figure(figsize=(5.4 * len(columns), 5.8), dpi=dpi)
    axes = [fig.add_subplot(1, len(columns), i + 1, projection="3d") for i in range(len(columns))]
    for ax, (_, _, cmap, lo, hi) in zip(axes, columns):
        fig.colorbar(ScalarMappable(norm=Normalize(lo, hi), cmap=cmap), ax=ax, shrink=0.62, pad=0.0)
    fig.subplots_adjust(left=0.0, right=0.97, bottom=0.02, top=0.9, wspace=0.02)
    fig.suptitle(title, fontsize=10)

    def frame(k):
        for j, (ax, (name, vals, cmap, lo, hi)) in enumerate(zip(axes, columns)):
            ax.clear()
            draw_cutaway(ax, Sm, vals[k], cmap, lo, hi, f"{name}, t = {times[k]:.2f}", tip, focus)
            if mark is not None:
                mark(ax, j, k)

    write_animation(render(fig, frame, len(times)), out, fps)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- MMS
def mms_table(rows, keys=("errC", "errCx", "errCj", "erru", "errv", "errux", "errE")):
    """Markdown table of the errors per mesh and the least-squares rates (rows: dicts with N and the errors)."""
    h = [1.0 / r["N"] for r in rows]
    lines = ["| N | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    lines += [f"| {r['N']} | " + " | ".join(f"{r[k]:.4e}" for k in keys) + " |" for r in rows]
    if len(rows) > 1:
        lines.append("| LS rate | " + " | ".join(f"{ls_rate(h, [r[k] for r in rows]):.2f}" for k in keys) + " |")
    return "\n".join(lines) + "\n"


def mms_figure(rows, out, keys=("errC", "errCx", "errCj", "erru", "errv")):
    """Errors against h = 1/N, log-log, with the least-squares rates in the legend (two meshes or more)."""
    h = np.array([1.0 / r["N"] for r in rows])
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for k in keys:
        e = np.array([r[k] for r in rows])
        ax.loglog(h, e, "o-", ms=3, label=f"{k} ({ls_rate(h, e):.2f})" if len(rows) > 1 else k)
    ax.set_xlabel("h = 1/N")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
