"""Figures and the summary of a run of brain3d.py, in serial (a parallel run is read back from its checkpoint):

    python plot_brain.py results/demos/brain3d_h15_on_heat [results/demos/brain3d_h15_off]

The optional second run is the control (ULTRASOUND = False) on the same mesh. Writes into the first run folder:
    history.png     mass, tumour mass, tip inflow, peak pressure, D/D0, rise, GMRES iterations against t
    beam.png        the RMS pressure rho sqrt(mean v^2) on the planes y = focus and z = focus, with its peak
    exposure.png    the exposure auc = int C dt on the plane y = focus
    probes.png      the pressure at the probes against t, and its spectrum over the last ten periods at the focus
    animation.gif   pressure, log10 C, rise at every snapshot on the plane y = focus, which holds the beam axis and the catheter;
                    the hottest point marked, projected onto the plane; with a control: v | C with the contours C = 0.1 of both
                    runs | C - C control | rise
    coverage.png    with a control: V(c*) on and off, the fraction of the tumour reached, spread and centroid
    summary.txt     the numbers, among them the time to coverage (the first time V(t) of the run reaches the V(T) of the
                    control) and the drug budget mass - inflow + decay
Lines on the fields: the grey-white interface (grey), the tumour (black), the catheter (white), the focus (cross).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from firedrake import Constant, Function, PointEvaluator, SpatialCoordinate, VectorFunctionSpace, assemble, conditional, dx, ge

from wcd.io import Checkpoint, history_read, params_read, say
from wcd.materials import region_field
from wcd.plots import draw, history_figure, hot_mark, plt, render, sample, write_animation

# === parameters ===========================================================================================
N_WIDE = 260             # samples across the whole brain
N_ZOOM = 180             # samples across the window around the tumour
ZOOM = 0.060             # half width of that window (m)
LOG_C = -3.0             # the drug is drawn as log10 C on [LOG_C, 0]
FPS, DPI = 8, 90         # frames per second and resolution of the animation
CMAP_THETA = "inferno"   # colour map of the temperature rise
# === end of parameters ====================================================================================

run = Path(sys.argv[1])
control = Path(sys.argv[2]) if len(sys.argv) > 2 else None
p = params_read(run / "params.txt")
L0, RHO, C0 = p["L0"], p["RHO"], p["C0"]
focus = np.array(p["FOCUS"])
mm = lambda x: np.asarray(x) * 1e3                                 # noqa: E731
ckpt = p["checkpoint"]
store = Checkpoint(ckpt)                                           # open once: opening costs minutes on brain_h15
mesh = store.mesh
indices, times = store.times("C")
times_us = 1e6 * np.array(times)
heat, ultrasound = bool(p.get("HEAT")), bool(p.get("ULTRASOUND"))
h = history_read(run / "history.csv")
h["t"] = h["t_us"]


def plane(m, axis, ranges, n):
    """A sampler on the plane x_axis = focus[axis] of the mesh m, ranges in m for the two other coordinates."""
    others = [i for i in range(3) if i != axis]
    s, t = (np.linspace(a, b, n) for a, b in ranges)
    S, T = np.meshgrid(s, t)
    P = np.empty((S.size, 3))
    P[:, axis], P[:, others[0]], P[:, others[1]] = focus[axis], S.ravel(), T.ravel()
    return SimpleNamespace(dim=3, pe=PointEvaluator(m, P / L0, tolerance=1e-10, missing_points_behaviour="ignore"),
                           shape=(n, n), extent=(*mm(ranges[0]), *mm(ranges[1])), S=mm(S), T=mm(T), others=others,
                           axis=axis, labels=[f"{'xyz'[i]} (mm)" for i in others])


box = L0 * np.asarray(mesh.coordinates.dat.data_ro)
box = [(float(box[:, i].min()), float(box[:, i].max())) for i in range(3)]
zoom = [(max(focus[i] - ZOOM, box[i][0]), min(focus[i] + ZOOM, box[i][1])) for i in (0, 2)]
wide_y = plane(mesh, 1, (box[0], box[2]), N_WIDE)
wide_z = plane(mesh, 2, (box[0], box[1]), N_WIDE)
near = plane(mesh, 1, zoom, N_ZOOM)
tissue = region_field(mesh, {1: 1.0, 2: 2.0, 3: 3.0})


def outline(Sm):
    """The function that draws the lines of the module docstring on a plane."""
    reg = sample(Sm, tissue)
    inside = np.where(np.isnan(reg), 0.0, 1.0)

    def lines(ax):
        ax.contour(Sm.S, Sm.T, inside, levels=[0.5], colors="0.15", linewidths=0.7)
        ax.contour(Sm.S, Sm.T, np.nan_to_num(reg), levels=[1.5], colors="0.45", linewidths=0.4)
        ax.contour(Sm.S, Sm.T, np.nan_to_num(reg), levels=[2.5], colors="k", linewidths=0.8)
        ax.plot(*mm(focus[Sm.others]), "+", color="k", ms=7, mew=1.0)
        if Sm.axis == 1:
            x0, r, z0 = mm(focus[0]), 1.5, 73.5
            ax.plot([x0 - r, x0 - r, x0 + r, x0 + r], [ax.get_ylim()[1], z0, z0, ax.get_ylim()[1]], color="w", lw=1.0)
    return lines


decorate = {id(Sm): outline(Sm) for Sm in (wide_y, wide_z, near)}
history_figure(h, run / "history.png", keys=("mass", "mass_tumour", "tip_inflow", "p_max_MPa", "D_gain_max", "theta_max", "its"))
lines = [f"{run.name}: {p['cells']} tetrahedra, {p['ranks']} ranks, T = {p['T_s'] * 1e6:.0f} us, dt_a = {p['dt_a_s']:.3e} s, "
         f"M = {p['M']}, {h['secs'][-1]:.0f} s"]

# ---- the beam: RMS pressure from the mean of v^2
try:                                                     # absent if the run was killed or stopped before MEAN_FROM
    v2 = store.read(["v2mean"], store.times("v2mean")[0][-1])[0]["v2mean"] if ultrasound else None
except RuntimeError:
    v2 = None
if v2 is not None:
    rms = [RHO * np.sqrt(np.maximum(sample(Sm, v2), 0.0)) / 1e6 for Sm in (wide_y, wide_z)]
    top = float(np.nanmax(rms[0]))
    nodes = Function(VectorFunctionSpace(mesh, v2.function_space().ufl_element())).interpolate(SpatialCoordinate(mesh)).dat.data_ro
    i = int(np.argmax(v2.dat.data_ro))
    peak = nodes[i] * L0
    at_focus = float(np.asarray(PointEvaluator(mesh, [tuple(focus / L0)], tolerance=1e-8).evaluate(v2)).ravel()[0])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    for ax, Sm, vals, name in zip(axes, (wide_y, wide_z), rms, ("y", "z")):
        im = draw(ax, Sm, vals, "magma", 0.0, top, f"RMS pressure (MPa), {name} = {mm(focus['xyz'.index(name)]):.0f} mm")
        decorate[id(Sm)](ax)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8)
    fig.savefig(run / "beam.png", dpi=120)
    plt.close(fig)
    lines += [f"mean v^2 at the focus {at_focus:.4g} m^4/s^4 (V2_FOCUS = {p['V2_FOCUS']:.4g}); amplitude gain there "
              f"{2 ** 0.5 * RHO * at_focus ** 0.5 / p['P_SOURCE']:.3f} (nots/rayleigh.py), RMS {RHO * at_focus ** 0.5 / 1e6:.3f} MPa, "
              f"peak RMS {RHO * float(v2.dat.data_ro[i]) ** 0.5 / 1e6:.3f} MPa at ({', '.join(f'{a:.1f}' for a in mm(peak))}) mm, "
              f"{np.linalg.norm(peak - focus) * 1e3:.1f} mm from the focus"]
    # the beam as a dose: intensity rho <v^2>/c (c = C0 here), the -6 dB volume, the D gain of the mean law
    top2 = float(v2.dat.data_ro[i])
    one, vt_ = Constant(1.0), p["tumour_volume_m3"]
    inside = conditional(ge(v2, 0.25 * top2), one, 0.0)
    gain = 1 + p["gamma_D"] * v2
    lines += [f"intensity {RHO * top2 / C0 / 1e4:.1f} W/cm^2 at the peak, {RHO * float(assemble(v2 * dx(3))) * L0 ** 3 / vt_ / C0 / 1e4:.1f} "
              f"W/cm^2 mean in the tumour; -6 dB volume {float(assemble(inside * dx)) * L0 ** 3 * 1e6:.2f} cm^3, of the tumour "
              f"{float(assemble(inside * dx(3))) * L0 ** 3 / vt_:.3f} inside it; mean D/D0 in the tumour "
              f"{float(assemble(gain * dx(3))) * L0 ** 3 / vt_:.3f}, volume with mean D/D0 >= 1.5 "
              f"{float(assemble(conditional(ge(gain, 1.5), one, 0.0) * dx)) * L0 ** 3 * 1e6:.2f} cm^3"]

# ---- probes: time series and spectrum at the focus
if (run / "probes.csv").exists():
    pr = history_read(run / "probes.csv")
    t = pr["t_us"]
    keys = [k for k in pr if k.startswith("p")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for k, name in zip(keys, ("focus", "by the tip", "before the focus", "behind the focus")):
        axes[0].plot(t, pr[k], lw=0.7, label=name)
    axes[0].set_xlabel("t (us)")
    axes[0].set_ylabel("p (MPa)")
    axes[0].legend(fontsize=8)
    per_period = p["PER_PERIOD"]
    n = max(1, min(10, p["PERIODS"] // 2)) * per_period
    a = np.abs(np.fft.rfft(pr[keys[0]][-n:] * np.hanning(n)))
    freq = np.fft.rfftfreq(n, d=(t[1] - t[0]) * 1e-6) / p["FREQ"]
    axes[1].semilogy(freq, a / a.max() + 1e-12)
    axes[1].set_xlim(0, 6)
    axes[1].set_ylim(1e-4, 2)
    axes[1].set_xlabel("frequency / f")
    axes[1].set_title("spectrum at the focus", fontsize=10)
    fig.savefig(run / "probes.png", dpi=120)
    plt.close(fig)
    names_p = ("focus", "tip", "before", "behind")
    for k, name in zip(keys, names_p):
        a = np.abs(np.fft.rfft(pr[k][-n:] * np.hanning(n)))
        harm = [a[int(np.argmin(np.abs(freq - m)))] for m in (1, 2, 3)]
        lines += [f"probe {name}: amplitude {np.abs(pr[k][-n:]).max():.3f} MPa = gain {np.abs(pr[k][-n:]).max() * 1e6 / p['P_SOURCE']:.3f}; "
                  f"2f/f {harm[1] / harm[0]:.3f}, 3f/f {harm[2] / harm[0]:.3f}"]
    if p["PERIODS"] >= 30:                               # steady? the peak at the focus, periods 20-30 against the last 10
        early = np.abs(pr[keys[0]][20 * per_period:30 * per_period]).max()
        lines += [f"focus amplitude, last 10 periods over periods 20-30: {np.abs(pr[keys[0]][-10 * per_period:]).max() / early:.4f}"]

# ---- fields of every snapshot
names = ["v", "C"] + (["theta"] if heat else [])
v_s, C_s, T_s, hot, nodes = [], [], [], [], None
for k in indices:
    f, _ = store.read(names, k)
    v_s.append(sample(wide_y, f["v"]) * RHO * C0 ** 2 / 1e6)     # the checkpoint holds v in code units: p in MPa
    C_s.append(sample(near, f["C"]))
    if heat:
        T_s.append(sample(wide_y, f["theta"]))
        th = f["theta"]
        if nodes is None:
            nodes = np.array(Function(VectorFunctionSpace(mesh, th.function_space().ufl_element())).interpolate(
                SpatialCoordinate(mesh)).dat.data_ro) * L0
        i = int(np.argmax(th.dat.data_ro))
        hot.append((nodes[i], float(th.dat.data_ro[i])))
plim = max(float(np.nanmax(np.abs(x))) for x in v_s) or 1.0
tlim = (max(a for _, a in hot) or 1.0) if heat else 1.0
Coff = []
if control is not None:
    q = params_read(control / "params.txt")
    off = Checkpoint(q["checkpoint"])
    mesh_off = off.mesh
    idx_off, _ = off.times("C")
    if len(idx_off) != len(indices):
        raise ValueError("the control has other snapshots")
    near_off = plane(mesh_off, 1, zoom, N_ZOOM)
    for k in idx_off:
        Coff.append(sample(near_off, off.read(["C"], k)[0]["C"]))
    off.close()


def panels(k):
    """(sampler, values, colour map, lo, hi, title) of the panels of snapshot k."""
    logC = np.log10(np.maximum(C_s[k], 10.0 ** LOG_C))
    out = [(wide_y, v_s[k], "RdBu_r", -plim, plim, "pressure (MPa)"), (near, logC, "viridis", LOG_C, 0.0, "log10 C")]
    if control is not None:
        d = max(float(np.nanmax(np.abs(a - b))) for a, b in zip(C_s, Coff)) or 1.0
        out.append((near, C_s[k] - Coff[k], "RdBu_r", -d, d, "C - C control"))
    if heat:
        out.append((wide_y, T_s[k], CMAP_THETA, 0.0, tlim, "rise (K)"))
    return out


def paint(ax, panel, k):
    Sm, vals, cmap, lo, hi, title = panel
    im = draw(ax, Sm, vals, cmap, lo, hi, f"{title}, t = {times_us[k]:.0f} us")
    decorate[id(Sm)](ax)
    if title == "log10 C" and control is not None:
        ax.contour(Sm.S, Sm.T, np.nan_to_num(Coff[k]), levels=[0.1], colors="w", linewidths=0.9, linestyles="--")
        ax.contour(Sm.S, Sm.T, np.nan_to_num(C_s[k]), levels=[0.1], colors="w", linewidths=0.9)
    if title == "rise (K)" and hot[k][1] > 1e-3 * tlim:
        hot_mark(ax, mm(np.delete(hot[k][0], Sm.axis)), hot[k][1])
    return im


exposure = sample(near, store.read(["auc"], store.times("auc")[0][-1])[0]["auc"]) * 1e6
store.close()
fig, ax = plt.subplots(figsize=(5.0, 4.4), layout="constrained")
fig.colorbar(draw(ax, near, exposure, "viridis", 0.0, float(np.nanmax(exposure)) or 1.0, "exposure int C dt (us)"), ax=ax)
decorate[id(near)](ax)
fig.savefig(run / "exposure.png", dpi=120)
plt.close(fig)

n_col = len(panels(0))
fig, axes = plt.subplots(1, n_col, figsize=(4.0 * n_col, 3.9), squeeze=False, dpi=DPI, layout="constrained")


def frame(k):
    for ax, panel in zip(axes[0], panels(k)):
        ax.clear()
        paint(ax, panel, k)


write_animation(render(fig, frame, len(indices)), run / "animation.gif", FPS)
plt.close(fig)

# ---- numbers
gap = (h["mass"][-1] - h["inflow_sum"][-1] + h["decay_sum"][-1]) / max(h["mass"][-1], 1e-300)
tail = h["t_us"] >= h["t_us"][-1] - 10e6 / p["FREQ"]
lines += [f"at T: mass {h['mass'][-1]:.5e} m^3, in the tumour {h['mass_tumour'][-1]:.5e}; budget (mass - inflow + decay)/mass {gap:.2e}",
          f"smallest C over the last 10 periods {h['C_min'][tail].min():.3e}: claim V(c*) only for c* above "
          f"{3 * abs(h['C_min'][tail].min()):.3f}",
          f"mass by region: grey {h['mass_grey'][-1]:.4e}, white {h['mass_white'][-1]:.4e}, tumour {h['mass_tumour'][-1]:.4e} "
          f"({h['mass_tumour'][-1] / max(h['mass'][-1], 1e-300):.3f} of all); negative part {h['mass_negative'][-1]:.3e}",
          f"tumour: C in [{h['C_tumour_min'][-1]:.4f}, {h['C_tumour_max'][-1]:.4f}], mean {h['mass_tumour'][-1] / p['tumour_volume_m3']:.4f}, "
          f"exposure {np.trapezoid(h['mass_tumour'], h['t_us']) / p['tumour_volume_m3']:.2f} us; mean C on the brain surface {h['C_surface'][-1]:.3e}",
          f"C in [{h['C_min'].min():.3e}, {h['C_max'].max():.4f}]; peak pressure +{h['p_pos_MPa'][-1]:.3f} / -{h['p_neg_MPa'][-1]:.3f} MPa, "
          f"MI {h['p_neg_MPa'][-1] / (p['FREQ'] / 1e6) ** 0.5:.1f}; acoustic energy at T {h['energy_J'][-1]:.4g} J; smallest weight "
          f"{h['weight_min'].min():.4f}, largest D/D0 {h['D_gain_max'].max():.3f}",
          f"cloud: spread about the tip {h['rms_mm'][-1]:.2f} mm, along the beam {h['sx_mm'][-1]:.2f}, across {h['sy_mm'][-1]:.2f}, along the "
          f"catheter {h['sz_mm'][-1]:.2f} mm; centroid ({h['x_mm'][-1]:.2f}, {h['y_mm'][-1]:.2f}, {h['z_mm'][-1]:.2f}) mm"]
vt = p["tumour_volume_m3"]
for k in [k for k in h if k.startswith("Vt_")]:
    full = np.flatnonzero(h[k] >= 0.9 * vt)
    lines += [f"c* = {k[3:]}: equivalent radius {(3 * h['V_' + k[3:]][-1] / (4 * np.pi)) ** (1 / 3) * 1e3:.1f} mm; 90 % of the tumour at "
              f"t = {h['t_us'][full[0]] if full.size else float('nan'):.0f} us"]
if heat:
    i = int(np.argmax(h["theta_max"]))
    lines += [f"rise {h['theta_max'][-1]:.3f} K at T, {h['theta_max'][i]:.3f} K at most, at ({h['hot_x_mm'][i]:.1f}, "
              f"{h['hot_y_mm'][i]:.1f}, {h['hot_z_mm'][i]:.1f}) mm, t = {h['t_us'][i]:.0f} us; mean in the tumour "
              f"{h['theta_tumour'][-1]:.3f} K, largest {h['theta_tumour_max'][-1]:.3f} K; mean in grey {h['theta_grey'][-1]:.3f} K, white "
              f"{h['theta_white'][-1]:.3f} K; smallest {h['theta_min'].min():.2e} K"]
    for k in [k for k in h if k.startswith("Vth_") and "tumour" not in k]:
        lines += [f"rise >= {k[4:]} K: {1e6 * h[k][-1]:.2f} cm^3, of the tumour {h['Vth_tumour_' + k[4:]][-1] / vt:.3f}"]
if control is not None:
    g = history_read(control / "history.csv")
    stars = [k[2:] for k in h if k.startswith("V_")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), layout="constrained")
    for j, s in enumerate(stars):
        col = f"C{j}"
        axes[0].plot(h["t_us"], 1e6 * h[f"V_{s}"], color=col, label=f"c* = {s}")
        axes[0].plot(g["t_us"], 1e6 * g[f"V_{s}"], "--", color=col)
        axes[1].plot(h["t_us"], h[f"Vt_{s}"] / vt, color=col)
        axes[1].plot(g["t_us"], g[f"Vt_{s}"] / vt, "--", color=col)
        reach = np.flatnonzero(h[f"V_{s}"] >= g[f"V_{s}"][-1])
        t_star = h["t_us"][reach[0]] if reach.size else float("nan")
        lines += [f"c* = {s}: V {1e6 * h[f'V_{s}'][-1]:.3f} / {1e6 * g[f'V_{s}'][-1]:.3f} cm^3 (ratio "
                  f"{h[f'V_{s}'][-1] / max(g[f'V_{s}'][-1], 1e-300):.3f}), tumour reached {h[f'Vt_{s}'][-1] / vt:.3f} / "
                  f"{g[f'Vt_{s}'][-1] / vt:.3f}, time to coverage {t_star:.0f} of {h['t_us'][-1]:.0f} us"]
    axes[0].set_title("V(c*) (cm^3): solid with ultrasound, dashed control", fontsize=10)
    axes[1].set_title("fraction of the tumour with C >= c*", fontsize=10)
    axes[2].plot(h["t_us"], h["rms_mm"], label="spread")
    axes[2].plot(g["t_us"], g["rms_mm"], "--", color="C0")
    axes[2].set_title("spread about the tip (mm)", fontsize=10)
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("t (us)")
        ax.grid(alpha=0.3)
    fig.savefig(run / "coverage.png", dpi=120)
    plt.close(fig)
    lines += [f"mass {h['mass'][-1] / g['mass'][-1]:.4f} of the control; spread {h['rms_mm'][-1] / g['rms_mm'][-1]:.3f} of the "
              f"control; centroid moved ({h['x_mm'][-1] - g['x_mm'][-1]:.3f}, {h['y_mm'][-1] - g['y_mm'][-1]:.3f}, "
              f"{h['z_mm'][-1] - g['z_mm'][-1]:.3f}) mm"]
(run / "summary.txt").write_text("\n".join(lines) + "\n")
say("\n".join(lines))
