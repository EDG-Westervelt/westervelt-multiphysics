"""3D data of a run of brain3d.py for render_brain3d.py, in serial (the run is read back from its checkpoint):

    python plot_brain3d.py results/demos/brain3d_h15_on_heat [results/demos/brain3d_h15_off]

The optional second run is the control (ULTRASOUND = False) on the same mesh. The fields are sampled on two uniform
grids: wide, the bounding box of the brain (spacing H_WIDE), and near, a cube of half width NEAR around the focus
(spacing H_NEAR). Writes into grid3d/ next to the checkpoint (not into the results folder: about 3 GB on brain_h15):
    grids.npz      for each grid its origin and spacing (mm) and shape (z, y, x), and the region on it (0 outside,
                   1 grey, 2 white, 3 tumour); the snapshot times (us); FOCUS, WINDOW, RADIUS (mm); the hottest point
                   (mm) and its rise (K) at every snapshot; prms, the RMS pressure (MPa) from the mean of v^2, on the
                   wide grid, and exposure, auc = int C dt (us) at T, on the near grid
    p.npy, theta.npy   pressure (MPa) and rise (K) at every snapshot on the wide grid, shape (snapshots, z, y, x)
    C.npy, C_off.npy   the concentration of the run and of the control at every snapshot on the near grid
    surfaces.npz   the marked surfaces of the mesh as triangles (mm): brain (EXT), wall and tip (the catheter),
                   tumour (TUMOUR_SURFACE 11 of the mesh file)
Fields are float16 (enough for surfaces), NaN outside the brain; x runs fastest, as in VTK image data.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from firedrake import Function, PointEvaluator, SpatialCoordinate, VectorFunctionSpace

from wcd.io import Checkpoint, params_read, say
from wcd.materials import region_field
from wcd.mesh import EXT, TIP, WALL

# === parameters ===========================================================================================
H_WIDE = 1.0e-3          # spacing of the grid over the whole brain (m)
H_NEAR = 0.5e-3          # spacing of the grid around the tumour (m)
NEAR = 0.035             # half width of that grid (m)
TUMOUR_SURFACE = 11      # interior facet marker of the tumour surface in the mesh file (wcd.mesh.load_brain_mesh)
# === end of parameters ====================================================================================

t_start = time.perf_counter()
run = Path(sys.argv[1])
control = Path(sys.argv[2]) if len(sys.argv) > 2 else None
p = params_read(run / "params.txt")
L0, RHO, C0 = p["L0"], p["RHO"], p["C0"]
focus = np.array(p["FOCUS"])
out = Path(p["checkpoint"]).parent / "grid3d"
out.mkdir(parents=True, exist_ok=True)
store = Checkpoint(p["checkpoint"])                    # open once: opening costs minutes on brain_h15
mesh = store.mesh
if mesh.comm.size > 1:
    raise SystemExit("plot_brain3d.py runs in serial")
indices, times = store.times("C")
heat, ultrasound = bool(p.get("HEAT")), bool(p.get("ULTRASOUND"))
say(f"{run.name}: {len(indices)} snapshots, checkpoint read in {time.perf_counter() - t_start:.0f} s")


def grid(lo, hi, h, m):
    """The uniform grid with spacing h over the box [lo, hi] (m) and its point evaluator on the mesh m."""
    axes = [np.arange(a, b + 0.5 * h, h) for a, b in zip(lo, hi)]
    Z, Y, X = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    pe = PointEvaluator(m, P / L0, tolerance=1e-10, missing_points_behaviour="ignore")
    return SimpleNamespace(origin=1e3 * np.array([a[0] for a in axes]), spacing=1e3 * h, shape=Z.shape, pe=pe)


def sample(G, f):
    return np.asarray(G.pe.evaluate(f), dtype=float).reshape(G.shape)


def region_on(G, m):
    reg = sample(G, region_field(m, {1: 1.0, 2: 2.0, 3: 3.0}))
    return np.rint(np.nan_to_num(reg)).astype(np.uint8)


box = L0 * np.asarray(mesh.coordinates.dat.data_ro)
lo, hi = box.min(axis=0), box.max(axis=0)
wide = grid(lo, hi, H_WIDE, mesh)
near = grid(np.maximum(focus - NEAR, lo), np.minimum(focus + NEAR, hi), H_NEAR, mesh)
say(f"grids: wide {wide.shape}, near {near.shape} (z, y, x); located in {time.perf_counter() - t_start:.0f} s")
meta = dict(times_us=1e6 * np.array(times), focus=1e3 * focus, window=1e3 * np.array(p["WINDOW"]), radius=1e3 * p["RADIUS"],
            wide_origin=wide.origin, wide_spacing=wide.spacing, wide_shape=wide.shape, wide_region=region_on(wide, mesh),
            near_origin=near.origin, near_spacing=near.spacing, near_shape=near.shape, near_region=region_on(near, mesh))

# ---- the marked surfaces: facet i of a tetrahedron is the one opposite its vertex i
cn = mesh.coordinates.function_space().cell_node_map().values
Xmm = 1e3 * L0 * np.asarray(mesh.coordinates.dat.data_ro)


def triangles(facets, marker):
    idx = facets.subset(marker).indices
    cells = np.asarray(facets.facet_cell)[idx].reshape(len(idx), -1)[:, 0]
    local = np.asarray(facets.local_facet_dat.data_ro)[idx].reshape(len(idx), -1)[:, 0]
    keep = np.ones((len(idx), 4), dtype=bool)
    keep[np.arange(len(idx)), local] = False
    tri = cn[cells][keep].reshape(-1, 3)
    nodes, tri = np.unique(tri, return_inverse=True)
    return Xmm[nodes], tri.reshape(-1, 3)


surf = {}
for name, facets, marker in (("brain", mesh.exterior_facets, EXT), ("wall", mesh.exterior_facets, WALL),
                             ("tip", mesh.exterior_facets, TIP), ("tumour", mesh.interior_facets, TUMOUR_SURFACE)):
    surf[f"{name}_points"], surf[f"{name}_triangles"] = triangles(facets, marker)
np.savez(out / "surfaces.npz", **surf)
say("surfaces: " + ", ".join(f"{k[:-10]} {len(v)}" for k, v in surf.items() if k.endswith("_triangles")) + " triangles")

# ---- fields at T: the RMS pressure and the exposure
if ultrasound:
    try:                                                 # absent if the run stopped before MEAN_FROM
        v2 = store.read(["v2mean"], store.times("v2mean")[0][-1])[0]["v2mean"]
        meta["prms"] = (RHO * np.sqrt(np.maximum(sample(wide, v2), 0.0)) / 1e6).astype(np.float32)
    except RuntimeError:
        pass
meta["exposure"] = (1e6 * sample(near, store.read(["auc"], store.times("auc")[0][-1])[0]["auc"])).astype(np.float32)

# ---- every snapshot
n = len(indices)
mm = lambda name, G: np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=np.float16, shape=(n, *G.shape))  # noqa: E731
P_ = mm("p", wide) if ultrasound else None
T_ = mm("theta", wide) if heat else None
C_ = mm("C", near)
names = ["C"] + (["v"] if ultrasound else []) + (["theta"] if heat else [])
hot_x, hot_v, nodes = np.zeros((n, 3)), np.zeros(n), None
for j, k in enumerate(indices):
    f, _ = store.read(names, k)
    C_[j] = sample(near, f["C"])
    if ultrasound:
        P_[j] = sample(wide, f["v"]) * RHO * C0 ** 2 / 1e6        # the checkpoint holds v in code units: p in MPa
    if heat:
        th = f["theta"]
        T_[j] = sample(wide, th)
        if nodes is None:
            nodes = 1e3 * L0 * np.array(Function(VectorFunctionSpace(mesh, th.function_space().ufl_element())).interpolate(
                SpatialCoordinate(mesh)).dat.data_ro)
        i = int(np.argmax(th.dat.data_ro))
        hot_x[j], hot_v[j] = nodes[i], float(th.dat.data_ro[i])
    if j % 10 == 0 or j == n - 1:
        say(f"snapshot {j + 1}/{n}, t = {meta['times_us'][j]:.0f} us ({time.perf_counter() - t_start:.0f} s)")
store.close()
meta.update(hot_mm=hot_x, hot_K=hot_v)
for a in (P_, T_, C_):
    if a is not None:
        a.flush()

if control is not None:
    q = params_read(control / "params.txt")
    off = Checkpoint(q["checkpoint"])
    idx_off, _ = off.times("C")
    if len(idx_off) != n:
        raise ValueError("the control has other snapshots")
    near_off = grid(np.maximum(focus - NEAR, lo), np.minimum(focus + NEAR, hi), H_NEAR, off.mesh)
    Coff = mm("C_off", near)
    for j, k in enumerate(idx_off):
        Coff[j] = sample(near_off, off.read(["C"], k)[0]["C"])
    Coff.flush()
    off.close()
np.savez(out / "grids.npz", **meta)
say(f"done in {time.perf_counter() - t_start:.0f} s: {out}")
