"""3D figures of a run of brain3d.py from the grids of plot_brain3d.py, with VTK alone (no Firedrake): on NOTS under
pvbatch (ParaView module, offscreen), on a laptop with any Python that has vtk:

    render_brain3d.py <checkpoint folder>/grid3d results/demos/brain3d_h15_on_heat [--gif-only] [--combo-only]

Writes into the results folder (the second argument):
    drug3d.gif     the surface C = C_STAR around the tumour (red) and the catheter (grey): the control on the left, the
                   run on the right, at every snapshot; drug3d.png its last frame
    beam3d.gif     the pressure surfaces p = +P_ISO (red) and -P_ISO (blue) in the brain (faint), with the transducer
                   window (green), the tumour and the catheter, at every snapshot
    beam_rms3d.png the -6 dB region of the beam (RMS pressure >= half its peak), its peak (black dot)
    heat3d.gif     the surfaces rise = THETA_ISO and the hottest point (cyan dot, labelled), at every snapshot;
                   heat3d.png its last frame
    combo3d.gif    drug and ultrasound in one picture: the surface C = C_STAR, the tumour and the catheter, the control on
                   the left; on the right the run with the pressure on the plane through the beam axis, at every
                   snapshot; combo3d.png its last frame
With --combo-only just combo3d. The frames go to frames/ in the grid folder as PNG files; the GIFs are made from them
with Pillow, here if this Python has it, else by a second call with --gif-only from a Python that has it (the Firedrake
environment).
"""
import sys
from pathlib import Path

import numpy as np

# === parameters ===========================================================================================
C_STAR = 0.1             # the drug surface (as the contours C = 0.1 of plot_brain.py)
P_ISO = 4.0              # the pressure surfaces p = +-P_ISO (MPa): above the 2.5 MPa at the window, so the converging fronts show
THETA_ISO = (1.0, 5.0, 10.0)            # the rise surfaces (K)
P_PLANE = 12.0           # combo3d: the pressure (MPa) at the ends of the colour bar, above the largest |p| of the run
PLANE_ALPHA = 0.9        # and the opacity of the plane there: linear in |p|, so over white the plane has the colours of the bar
BRAIN_ALPHA = 0.14       # combo3d: opacity of the brain surface, the background of both panels
COMBO_SIZE = (1600, 800) # pixels of a frame of combo3d: two square panels, each with the whole brain
SIZE = (1280, 720)       # pixels of a frame
FPS = 8                  # frames per second of the GIFs
VIEW = (0.35, -1.0, 0.40)               # direction from the scene to the camera: the beam axis (x) runs across, z up
# === end of parameters ====================================================================================

GREY, RED, BLUE, CYAN, GREEN, ORANGE = "#b8b8b8", "#c0392b", "#1f77b4", "#22d3ee", "#2ca02c", "#f28e2b"
INFERNO = ("#f57d15", "#d44842", "#932667")       # rise surfaces, low to high
DRUG, TUMOUR, BRAIN = "#e8a33d", "#6a3d9a", "#a8a8a8"    # combo3d (gold, purple, grey): red and blue are the pressure there


def rgb(hexcolor):
    return tuple(int(hexcolor[i:i + 2], 16) / 255 for i in (1, 3, 5))


def write_gif(frames, out, fps=FPS):
    """PNG frames as one GIF (one octree palette of all frames, Floyd-Steinberg dithering; as wcd.plots.write_animation)."""
    from PIL import Image
    rgb_ = [np.asarray(Image.open(f).convert("RGB")) for f in frames]
    step = max(1, len(rgb_) // 12)
    pal = Image.fromarray(np.concatenate([f[::2, ::2] for f in rgb_[::step]], axis=0)).quantize(
        colors=256, method=Image.Quantize.FASTOCTREE)
    gif = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for f in rgb_]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=int(round(1000 / fps)), loop=0, disposal=1)


def gifs(data, out, only=None):
    """The GIFs and last-frame PNGs from the PNG frames of every animation (or just of the animation `only`)."""
    import shutil
    if not (data / "frames").is_dir():
        print(f"no frames in {data}: nothing to make", flush=True)
        return
    for d in sorted((data / "frames").iterdir()) if only is None else [data / "frames" / only]:
        frames = sorted(d.glob("*.png"))
        if frames:
            write_gif(frames, out / f"{d.name}.gif")
            shutil.copy(frames[-1], out / f"{d.name}.png")
            print(f"{d.name}.gif: {len(frames)} frames", flush=True)


def render(data, out, combo_only=False):
    import vtkmodules.vtkRenderingFreeType  # noqa: F401  (text)
    import vtkmodules.vtkRenderingOpenGL2   # noqa: F401  (the render window of the platform)
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR, vtkLookupTable, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D, vtkPolyDataNormals
    from vtkmodules.vtkFiltersSources import vtkPlaneSource, vtkSphereSource
    from vtkmodules.vtkIOImage import vtkPNGWriter
    from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
    from vtkmodules.vtkRenderingCore import (vtkActor, vtkBillboardTextActor3D, vtkPolyDataMapper, vtkRenderer,
                                             vtkRenderWindow, vtkTextActor, vtkWindowToImageFilter)

    g = np.load(data / "grids.npz")
    s = np.load(data / "surfaces.npz")
    times = g["times_us"]

    def image(a, which, fill=0.0):
        """vtkImageData of the array a (z, y, x) on the grid `which` (mm), NaN -> fill."""
        img = vtkImageData()
        nz, ny, nx = a.shape
        img.SetDimensions(nx, ny, nz)
        img.SetOrigin(*map(float, g[f"{which}_origin"]))
        img.SetSpacing(*([float(g[f"{which}_spacing"])] * 3))
        arr = numpy_to_vtk(np.nan_to_num(np.asarray(a, dtype=np.float32), nan=fill).ravel(), deep=True)
        arr.SetName("f")
        img.GetPointData().SetScalars(arr)
        return img

    def filled(a):
        """The array a (z, y, x) with the NaN nodes next to the mesh, in particular in the catheter (at most 3 grid nodes from
        its wall), set from their finite neighbours: with 0 there the surface C = C_STAR would follow the catheter wall."""
        a = np.array(a, dtype=np.float32)
        for _ in range(4):
            nan = np.isnan(a)
            value, known = np.nan_to_num(a), (~nan).astype(np.float32)
            total = sum(np.roll(value, s_, ax) for ax in range(3) for s_ in (-1, 1))
            count = sum(np.roll(known, s_, ax) for ax in range(3) for s_ in (-1, 1))
            fill = nan & (count > 0)
            a[fill] = total[fill] / count[fill]
        return a

    def iso(img, value):
        fe = vtkFlyingEdges3D()
        fe.SetInputData(img)
        fe.SetValue(0, value)
        fe.ComputeNormalsOn()
        fe.Update()
        return fe.GetOutput()

    def polydata(points, tri):
        pd, P, cells = vtkPolyData(), vtkPoints(), vtkCellArray()
        P.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True))
        offsets = numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(tri) + 1, 3, dtype=np.int64), deep=True)
        cells.SetData(offsets, numpy_to_vtkIdTypeArray(np.ascontiguousarray(tri, dtype=np.int64).ravel(), deep=True))
        pd.SetPoints(P)
        pd.SetPolys(cells)
        nf = vtkPolyDataNormals()                      # the facets come in any orientation: make it consistent
        nf.SetInputData(pd)
        nf.ConsistencyOn()
        nf.SplittingOff()
        nf.Update()
        return nf.GetOutput()

    def actor(pd, color, opacity=1.0):
        m = vtkPolyDataMapper()
        m.SetInputData(pd)
        m.ScalarVisibilityOff()
        a = vtkActor()
        a.SetMapper(m)
        a.GetProperty().SetColor(*rgb(color))
        a.GetProperty().SetOpacity(opacity)
        a.GetProperty().SetSpecular(0.2)
        return a

    def text(ren, s_, x, y, size=18, color="#333333"):
        t = vtkTextActor()
        t.SetInput(s_)
        t.GetTextProperty().SetFontSize(size)
        t.GetTextProperty().SetColor(*rgb(color))
        t.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        t.SetPosition(x, y)
        ren.AddViewProp(t)
        return t

    def new_window():
        """The offscreen render window: EGL where VTK has it (the ParaView module on NOTS, whose VTK 9.3 would make an
        X window by default and fail without an X server), else the platform's own (macOS)."""
        try:
            from vtkmodules.vtkRenderingOpenGL2 import vtkEGLRenderWindow
        except ImportError:
            return vtkRenderWindow()
        return vtkEGLRenderWindow()

    def window(viewports, overlay=False, size=SIZE):
        """An offscreen render window with one renderer per viewport (x0, x1), depth peeling for the translucent
        surfaces, all renderers on one camera; with overlay also a renderer on top (layer 1, same camera), whose props
        are never hidden by the surfaces."""
        rw = new_window()
        rw.SetOffScreenRendering(True)
        rw.SetSize(*size)
        rw.SetAlphaBitPlanes(True)
        rw.SetMultiSamples(0)
        rw.SetNumberOfLayers(2 if overlay else 1)
        rens = []
        for x0, x1 in viewports:
            r = vtkRenderer()
            r.SetViewport(x0, 0.0, x1, 1.0)
            r.SetBackground(1.0, 1.0, 1.0)
            r.SetUseDepthPeeling(True)
            r.SetMaximumNumberOfPeels(12)
            r.SetOcclusionRatio(0.0)
            if rens:
                r.SetActiveCamera(rens[0].GetActiveCamera())
            rw.AddRenderer(r)
            rens.append(r)
        if overlay:
            top = vtkRenderer()
            top.SetLayer(1)
            top.SetActiveCamera(rens[0].GetActiveCamera())
            rw.AddRenderer(top)
            return rw, rens, top
        return rw, rens

    def aim(ren, center, half, zoom=1.0):
        cam = ren.GetActiveCamera()
        d = np.array(VIEW) / np.linalg.norm(VIEW)
        cam.SetFocalPoint(*center)
        cam.SetPosition(*(np.asarray(center) + 500.0 * d))
        cam.SetViewUp(0.0, 0.0, 1.0)
        ren.ResetCamera(*[c + sgn * h for c, h in zip(center, half) for sgn in (-1, 1)])
        cam.Zoom(zoom)

    def snap(rw, rens, path):
        for r in rens:                                 # not the overlay: its few props would clip the scene
            r.ResetCameraClippingRange()
        rw.Render()
        w2i = vtkWindowToImageFilter()
        w2i.SetInput(rw)
        w2i.ReadFrontBufferOff()
        w2i.Update()
        png = vtkPNGWriter()
        png.SetFileName(str(path))
        png.SetInputData(w2i.GetOutput())
        png.Write()

    def frames_dir(name):
        d = data / "frames" / name
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.png"):
            f.unlink()
        return d

    # the static scene: catheter, tumour, brain surface with the transducer window
    catheter = [polydata(s["wall_points"], s["wall_triangles"]), polydata(s["tip_points"], s["tip_triangles"])]
    tumour = polydata(s["tumour_points"], s["tumour_triangles"])
    bp, bt = s["brain_points"], s["brain_triangles"]
    in_window = np.linalg.norm(bp[bt].mean(axis=1) - g["window"], axis=1) < float(g["radius"])
    shell, patch = polydata(bp, bt[~in_window]), polydata(bp, bt[in_window])
    focus = np.asarray(g["focus"], dtype=float)

    def statics(ren, brain=True, tumour_color=RED):
        for pd in catheter:
            ren.AddActor(actor(pd, GREY))
        ren.AddActor(actor(tumour, tumour_color))
        if brain:
            ren.AddActor(actor(shell, "#d0d0d0", 0.07))
            ren.AddActor(actor(patch, GREEN, 0.45))

    lo = np.asarray(g["wide_origin"], dtype=float)
    hi = lo + float(g["wide_spacing"]) * (np.asarray(g["wide_shape"])[::-1] - 1)
    brain_center, brain_half = 0.5 * (lo + hi), 0.5 * (hi - lo)

    C = np.load(data / "C.npy", mmap_mode="r")
    has_off = (data / "C_off.npy").exists()
    Coff = np.load(data / "C_off.npy", mmap_mode="r") if has_off else None
    labels = ["without ultrasound", "with ultrasound"] if has_off else ["with ultrasound"]

    def combo(p):
        """Drug and ultrasound in one picture, inside the whole brain: C = C_STAR around the tumour, the control on the left;
        on the right the run with the pressure on the plane y = const through the beam axis, opacity growing with |p|."""
        rw, rens = window([(0.0, 0.5), (0.5, 1.0)] if has_off else [(0.0, 1.0)], size=COMBO_SIZE)
        drug = []
        for r, lab in zip(rens, labels):
            statics(r, brain=False, tumour_color=TUMOUR)
            a = actor(vtkPolyData(), DRUG, 0.38)
            r.AddActor(a)
            drug.append(a)
            text(r, lab, 0.03, 0.92, 22)
        stamp = text(rens[0], "", 0.03, 0.86, 18)
        text(rens[0], f"gold: drug concentration C = {C_STAR:g} (catheter tip: 1)", 0.03, 0.08, 16)
        text(rens[0], "purple: tumour   grey: catheter, brain surface", 0.03, 0.03, 16)
        text(rens[-1], "green: transducer window", 0.03, 0.03, 16)
        text(rens[-1], "pressure on the plane through the beam axis (MPa)", 0.45, 0.10, 14)
        if has_off:                                    # no transducer in the control
            rens[0].AddActor(actor(polydata(bp, bt), BRAIN, BRAIN_ALPHA))
        rens[-1].AddActor(actor(shell, BRAIN, BRAIN_ALPHA))
        rens[-1].AddActor(actor(patch, GREEN, 0.25))

        k = int(round((focus[1] - lo[1]) / float(g["wide_spacing"])))          # the beam axis runs along x through the focus
        y = lo[1] + k * float(g["wide_spacing"])
        nz, _, nx = p.shape[1:]
        ps = vtkPlaneSource()                          # its points: x fastest, then z, as p[j][:, k, :].ravel()
        ps.SetOrigin(lo[0], y, lo[2])
        ps.SetPoint1(hi[0], y, lo[2])
        ps.SetPoint2(lo[0], y, hi[2])
        ps.SetXResolution(nx - 1)
        ps.SetYResolution(nz - 1)
        ps.Update()
        sheet = vtkPolyData()
        sheet.ShallowCopy(ps.GetOutput())
        plane = actor(sheet, "#ffffff")
        plane.GetMapper().ScalarVisibilityOn()
        plane.GetMapper().SetColorModeToDirectScalars()
        plane.GetProperty().LightingOff()
        plane.ForceTranslucentOn()
        rens[-1].AddActor(plane)

        white, warm, cool = np.ones(3), np.array(rgb(RED)), np.array(rgb(BLUE))
        inside = np.isfinite(np.asarray(p[0][:, k, :], dtype=np.float32)).astype(np.float32)
        for _ in range(2):                             # the staircase of the grid at the brain surface, softened
            inside = sum(np.roll(np.roll(inside, i, 0), m, 1) for i in (-1, 0, 1) for m in (-1, 0, 1)) / 9.0

        def paint(slice_):
            t = np.clip(np.nan_to_num(np.asarray(slice_, dtype=np.float32)) / P_PLANE, -1.0, 1.0)
            rgba = np.dstack([np.where(t[..., None] >= 0.0, warm, cool), PLANE_ALPHA * np.abs(t) * inside])
            arr = numpy_to_vtk((255 * rgba).astype(np.uint8).reshape(-1, 4), deep=True, array_type=VTK_UNSIGNED_CHAR)
            arr.SetName("rgba")
            sheet.GetPointData().SetScalars(arr)
            sheet.Modified()

        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(255)
        lut.SetRange(-P_PLANE, P_PLANE)
        lut.Build()
        for i in range(255):
            t = (i - 127) / 127
            lut.SetTableValue(i, *(white + PLANE_ALPHA * abs(t) * ((warm if t >= 0.0 else cool) - white)), 1.0)
        bar = vtkScalarBarActor()
        bar.SetLookupTable(lut)
        bar.SetOrientationToHorizontal()
        bar.SetNumberOfLabels(5)
        bar.SetLabelFormat("%.0f")
        tp = bar.GetLabelTextProperty()
        tp.SetColor(*rgb("#333333"))
        tp.SetFontSize(14)
        tp.ShadowOff()
        tp.BoldOff()
        tp.ItalicOff()
        bar.UnconstrainedFontSizeOn()
        bar.SetPosition(0.45, 0.015)
        bar.SetWidth(0.50)
        bar.SetHeight(0.10)
        rens[-1].AddViewProp(bar)

        aim(rens[0], brain_center, brain_half, 1.45)
        d = frames_dir("combo3d")
        for j in range(len(times)):
            for a, f in zip(drug, ([Coff[j]] if has_off else []) + [C[j]]):
                a.GetMapper().SetInputData(iso(image(filled(f), "near"), C_STAR))
            paint(p[j][:, k, :])
            stamp.SetInput(f"t = {times[j]:.0f} us")
            snap(rw, rens, d / f"{j:04d}.png")
        print(f"combo3d: {len(times)} frames", flush=True)

    if (data / "p.npy").exists():
        combo(np.load(data / "p.npy", mmap_mode="r"))
    if combo_only:
        return

    # ---- drug: C = C_STAR, control | run
    rw, rens = window([(0.0, 0.5), (0.5, 1.0)] if has_off else [(0.0, 1.0)])
    surf_actors, stamps = [], []
    for r, lab in zip(rens, labels):
        statics(r, brain=False)
        a = actor(vtkPolyData(), BLUE, 0.35)
        r.AddActor(a)
        surf_actors.append(a)
        text(r, lab, 0.03, 0.92, 22)
        stamps.append(text(r, "", 0.03, 0.86, 18))
    text(rens[0], f"blue: C = {C_STAR:g}   red: tumour   grey: catheter", 0.03, 0.03, 16)
    aim(rens[0], focus, [20.0, 20.0, 20.0], 1.25)
    d = frames_dir("drug3d")
    for j in range(len(times)):
        fields = ([Coff[j]] if has_off else []) + [C[j]]
        for a, f in zip(surf_actors, fields):
            a.GetMapper().SetInputData(iso(image(filled(f), "near"), C_STAR))
        for t in stamps:
            t.SetInput(f"t = {times[j]:.0f} us")
        snap(rw, rens, d / f"{j:04d}.png")
    print(f"drug3d: {len(times)} frames", flush=True)

    # ---- beam: p = +-P_ISO
    if (data / "p.npy").exists():
        p = np.load(data / "p.npy", mmap_mode="r")
        rw, (ren,) = window([(0.0, 1.0)])
        statics(ren)
        pos, neg = actor(vtkPolyData(), RED, 0.55), actor(vtkPolyData(), BLUE, 0.55)
        ren.AddActor(pos)
        ren.AddActor(neg)
        text(ren, f"pressure surfaces p = +{P_ISO:g} MPa (red), -{P_ISO:g} MPa (blue); transducer window green", 0.02, 0.94, 18)
        stamp = text(ren, "", 0.02, 0.89, 18)
        aim(ren, brain_center, brain_half, 1.15)
        d = frames_dir("beam3d")
        for j in range(len(times)):
            img = image(p[j], "wide")
            pos.GetMapper().SetInputData(iso(img, P_ISO))
            neg.GetMapper().SetInputData(iso(img, -P_ISO))
            stamp.SetInput(f"t = {times[j]:.0f} us")
            snap(rw, [ren], d / f"{j:04d}.png")
        print(f"beam3d: {len(times)} frames", flush=True)

    # ---- the -6 dB region of the RMS pressure at T
    if "prms" in g.files:
        prms = g["prms"]
        top = float(np.nanmax(prms))
        k = np.unravel_index(int(np.nanargmax(prms)), prms.shape)
        peak = lo + float(g["wide_spacing"]) * np.array(k[::-1], dtype=float)
        rw, (ren,) = window([(0.0, 1.0)])
        statics(ren)
        ren.AddActor(actor(iso(image(prms, "wide"), 0.5 * top), ORANGE, 0.45))
        dot = vtkSphereSource()
        dot.SetCenter(*peak)
        dot.SetRadius(1.5)
        dot.SetThetaResolution(24)
        dot.SetPhiResolution(24)
        dot.Update()
        ren.AddActor(actor(dot.GetOutput(), "#111111"))
        text(ren, f"RMS pressure >= {0.5 * top:.2f} MPa (half its peak {top:.2f} MPa, black dot): the -6 dB region", 0.02, 0.94, 18)
        aim(ren, brain_center, brain_half, 1.15)
        snap(rw, [ren], out / "beam_rms3d.png")
        print("beam_rms3d.png", flush=True)

    # ---- heat: rise = THETA_ISO and the hottest point
    if (data / "theta.npy").exists():
        th = np.load(data / "theta.npy", mmap_mode="r")
        rw, (ren,), top = window([(0.0, 1.0)], overlay=True)
        statics(ren)
        levels = [actor(vtkPolyData(), c, o) for c, o in zip(INFERNO, (0.25, 0.4, 0.8))]
        for a in levels:
            ren.AddActor(a)
        sphere = vtkSphereSource()
        sphere.SetRadius(1.5)
        sphere.SetThetaResolution(24)
        sphere.SetPhiResolution(24)
        hot = actor(vtkPolyData(), CYAN)
        top.AddActor(hot)
        label = vtkBillboardTextActor3D()
        tp = label.GetTextProperty()
        tp.SetFontSize(18)
        tp.SetColor(1.0, 1.0, 1.0)
        tp.SetBackgroundColor(0.1, 0.1, 0.1)
        tp.SetBackgroundOpacity(0.85)
        tp.SetFrame(True)
        tp.SetFrameColor(*rgb(CYAN))
        top.AddActor(label)
        text(ren, "rise surfaces " + ", ".join(f"{v:g}" for v in THETA_ISO) + " K; hottest point cyan", 0.02, 0.94, 18)
        stamp = text(ren, "", 0.02, 0.89, 18)
        center = 0.5 * (focus + np.asarray(g["window"], dtype=float))
        aim(ren, center, [0.5 * abs(g["window"][0] - focus[0]) + 20.0, 30.0, 30.0], 1.0)
        d = frames_dir("heat3d")
        hot_mm, hot_K, top = g["hot_mm"], g["hot_K"], float(np.max(g["hot_K"]))
        for j in range(len(times)):
            img = image(th[j], "wide")
            for a, v in zip(levels, THETA_ISO):
                a.GetMapper().SetInputData(iso(img, v) if hot_K[j] > v else vtkPolyData())
            on = hot_K[j] > 1e-3 * top
            sphere.SetCenter(*hot_mm[j])
            sphere.Update()
            hot.GetMapper().SetInputData(sphere.GetOutput() if on else vtkPolyData())
            label.SetInput(f"max {hot_K[j]:.3g} K" if on else "")
            label.SetPosition(*(hot_mm[j] + np.array([2.5, 0.0, 2.5])))
            stamp.SetInput(f"t = {times[j]:.0f} us")
            snap(rw, [ren], d / f"{j:04d}.png")
        print(f"heat3d: {len(times)} frames", flush=True)


if __name__ == "__main__":
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    only = "combo3d" if "--combo-only" in sys.argv else None
    if "--gif-only" not in sys.argv:
        render(data, out, combo_only=only is not None)
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("no Pillow here: make the GIFs with render_brain3d.py ... --gif-only from a Python that has it", flush=True)
    else:
        gifs(data, out, only)
