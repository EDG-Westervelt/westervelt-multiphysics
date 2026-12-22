"""Coupled Westervelt + drug transport + Pennes heat on a real brain (Lambride et al. 2022: grey matter, white matter, a
spherical tumour, a catheter through it, ../geometry/brain_lambride2022): the forward solver on real geometry. A
transducer on the side of the brain focuses ultrasound onto the tumour while the catheter infuses the drug.

    source activate_firedrake.sh
    mpiexec -n 8 python brain3d.py                # on NOTS: nots/brain.sbatch
    python plot_brain.py results/demos/brain3d_<TAG> [results/demos/brain3d_<control TAG>]

Scales: those of Example 3 of Careaga, Nikolic, Said-Houari (JNS 2025). Real geometry and acoustic coefficients at 100 kHz
(wavelength 15.5 mm), source amplitude g0/k = 2.5 MPa, T = 500 us = 50 periods; transport far above real values so that
it acts within those 50 periods: D0 = 5 m^2/s (real: 1.5e-10), background speed 10 m/s (here the Darcy flow at the tumour
surface); heat with real heat capacity, conductivity and perfusion and the source of JNS, which is zeta rho = 2086 times the
physical one (it lacks the factor 1/rho). All three equations resolve the acoustic period; nothing is averaged over it. The
terms without a counterpart in JNS (D gain, elimination) are set relative to these scales.

Units: the parameter block is in SI. The EDG upwind parameters (lambda_u = tau = 1 in edg.py) are meant for c about 1:
in SI they would be about c times too large (measured here: a step 1600 times smaller). So the code runs in units with
length L0 and speed C0 (time T0 = L0/C0, v in units C0^2: v is then the acoustic Mach number p/(rho C0^2)), and
everything is converted below; history.csv and probes.csv are in SI again.

Output as in cube3d.py: results/demos/brain3d_<TAG>/{params.txt, history.csv, probes.csv} and
$WESTERVELT_DATA/multiphysics/runs/brain3d_<TAG>/fields.h5 (v, C, theta at every snapshot, w0 once; at the end the time
mean v2mean of v^2 and the exposure auc = int C dt; u is left out, it would be 40 % of the file). history.csv, one row per
snapshot: drug mass per region, the budget of every step (inflow_sum, decay_sum: running trapezoid sums; the snapshots alone
alias the oscillating inflow), V(c*) of the brain and of the tumour, C range in the brain and the tumour, the negative mass, C on
the brain surface, centroid and spreads (x is the beam axis, z the catheter axis); peak positive and negative pressure so far,
acoustic energy, D/D0; rise per region, V(theta*), hottest point; iterations, time. probes.csv: p at PROBES at every drug step.

Mesh: load_brain_mesh; EXT brain surface (absorbing, the transducer datum is zero outside its window), WALL and TIP the
rigid catheter. Acoustics: EDG with c, alpha, beta constant per region, RK4. Drug: as cube3d.py, with w0 the Darcy flow
of wcd/darcy.py (permeability per region, RT_1) and D0, k_C per region; porosity 1. Heat: wcd/heat.py, rise 0 on the
brain surface, insulated catheter. Flat cells get a larger SIPG penalty (mesh.shape_factor). ULTRASOUND = False skips
the acoustics altogether (v = 0: the control run (w0, D0) of the ablation). FEEDBACK (needs HEAT and ULTRASOUND): two-way
coupling as in disk2d.py, c, b (alpha) and k (beta) of every region follow the rise by materials.thermal, in the acoustics
and in the heat source, through a copy of the rise assigned and refreshed at the start of every drug step; FEEDBACK = False
leaves the material and the code path as they were.
"""
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
from firedrake import (COMM_WORLD, Constant, Function, FunctionSpace, PointEvaluator, SpatialCoordinate, VectorFunctionSpace,
                       assemble, conditional, dot, ds, dx, ge, grad, min_value)
from firedrake.petsc import garbage_cleanup

from wcd import DATA
from wcd.darcy import darcy_w0
from wcd.edg import edg_refresh, edg_setup, rk4_dt, rk4_step
from wcd.heat import heat_setup, heat_solver, set_theta, stokes_einstein
from wcd.io import Checkpoint, check_overwrite, gmax, gmin, history_write, params_write, peak_memory, say
from wcd.materials import region_field, thermal
from wcd.mesh import BRAIN_MESH, EXT, TIP, WALL, dg_family, load_brain_mesh, mesh_sizes, num_cells, shape_factor
from wcd.source import smooth_step, transducer_surface
from wcd.transport import (RADAU_C, cd_setup, cd_solver, drug_mass, radau_update, set_stage, solve_stage, stage_state,
                           tip_outflux)

# === parameters ===========================================================================================
MESH = "brain_h15.msh"   # file in ../geometry/brain_lambride2022/mesh
ULTRASOUND = True        # False: no acoustics, v = 0 (the control run)
HEAT = True              # Pennes equation (False: no heat solve, D independent of it)
FEEDBACK = False         # two-way coupling: c, b, k depend on the rise (needs HEAT and ULTRASOUND; see the heat block)
TAG = "h15_on_heat"      # name of the run
OVERWRITE = False        # True: replace the output of an earlier run with the same TAG
Q_U, Q_C = 3, 2          # polynomial degrees of u (v: Q_U - 1) and of C and theta
PERIODS = 50             # length of the run in acoustic periods (T = 500 us)
SNAP_STEPS = 12          # drug steps between snapshots (0.4 periods: v does not alias to a standing picture)
PER_PERIOD = 30          # drug steps per acoustic period
RTOL = 1e-8              # relative tolerance of the drug and heat stage solves
L0 = 0.1                 # code units: length (m)
C0 = 1550.0              # and speed (m/s)
# tissue tables, in the order grey matter, white matter, tumour (literature values; sources in the top-level README)
C_SOUND = (1550.0, 1560.0, 1545.0)      # sound speed (m/s)
B_DIFF = (1.159e-2, 1.774e-2, 1.150e-2)  # sound diffusivity at 100 kHz (m^2/s): b(1 MHz) f^(1.05 - 2)
BETA_K = (1.92e-6, 1.95e-6, 1.89e-6)    # k = (1 + B/(2A))/c^2 (s^2/m^2)
RHO = 1043.0             # density of all regions (kg/m^3)
# transducer, on the brain surface (m); a window of radius 40 mm: 5 wavelengths across, Rayleigh gain 3.7
FREQ = 1.0e5             # frequency (Hz)
P_SOURCE = 2.5e6         # pressure amplitude at the middle of the window (Pa): g0/k of JNS
WINDOW = (0.05803, 0.025, 0.070)        # middle of the window: where the beam axis leaves the brain
RADIUS = 0.040           # radius of the window (ball around WINDOW)
FOCUS = (0.010, 0.025, 0.070)           # focus of the delays: the tumour centre
D_MAX = 0.0667           # delays tau = (D_MAX - |x - focus|)/C_REF: above the largest distance on every mesh, so that all
                         # meshes start the same wave (checked below)
T_RAMP = 2.0e-5          # smooth start-up over two periods (s)
C_REF = 1550.0           # sound speed of the delays (m/s)
A_FLOOR = 0.9            # smallest mass weight 1 - 2 k v the RK4 step allows (the run stops below it)
# drug: values of the run, JNS scale
D_DRUG = (5.0, 5.33, 4.67)              # diffusion D0 (m^2/s): 5 of JNS in grey matter, the tissue ratios of the literature values
K_ELIM = (734.0, 734.0, 3024.0)         # elimination k_C (1/s), no counterpart in JNS: k_C T = 0.37, 1.5
K_HYD = (2.0e-14, 2.0e-13, 2.0e-13)     # hydraulic conductivity (m^2/(Pa s)): only the ratios matter
U_TIP = 650.0            # speed through the tip (m/s): the Darcy flow is about 10 m/s (v0 of JNS) at the tumour surface
T_RAMP_C = 2.0e-5        # tip concentration C_in = 1 after a smooth ramp over T_RAMP_C (s, code time)
# laws of the ultrasound on the drug, D = D0 (1 + gamma v^2) g(theta), w = w0 - k_w grad v: the effect comes from D
V2_FOCUS = 3.93e7        # period mean of v^2 at the focus (m^4/s^4): the Rayleigh value, replaced after the calibration
GAIN_D = 2.5             # D/D0 in the period mean at the focus
WIND = 0.0               # off. Otherwise w -= k_r v grad u with this drift (m/s) for a plane wave of the mean V2_FOCUS
K_W = 7.0e-6             # k_w (s): open; JNS has k_D rho = 1.04e-3 s
# heat: real coefficients, the source of JNS
Q_GAIN = 2086.0          # the source over the physical one: zeta rho = 2 x 1043
RHO_CP = (3.86e6, 3.73e6, 3.85e6)       # volumetric heat capacity (J/(m^3 K))
KAPPA_TH = (0.55, 0.48, 0.55)           # thermal conductivity (W/(m K))
PERF = (4.45e4, 1.29e4, 6.46e4)         # perfusion w_b rho_b c_b (W/(m^3 K))
S_C, S_ALPHA, S_BETA = 7.5e-4, -1.0e-2, 2.0e-3   # FEEDBACK: relative change of c, b, k per K, all regions (grey matter
                         # near 37 C, literature values)
THETA_MAX = 40.0         # FEEDBACK: largest rise the RK4 step allows (K; the run stops above)
# output
CSTAR = (0.01, 0.03, 0.1, 0.3)          # thresholds of the volumes V(c*)
THETA_STAR = (1.0, 5.0)                 # thresholds of the heated volumes (K)
PROBES = ((0.010, 0.025, 0.070), (0.010, 0.025, 0.0725), (0.034, 0.025, 0.070), (-0.020, 0.025, 0.070))
MEAN_FROM = 10           # v2mean: the mean of v^2 from this period on (the beam is steady from period 10)
# === end of parameters ====================================================================================

t_start = time.perf_counter()
comm = COMM_WORLD
outdir = Path(__file__).resolve().parent / "results" / "demos" / f"brain3d_{TAG}"
ckpt = DATA / "runs" / f"brain3d_{TAG}" / "fields.h5"
check_overwrite([outdir, ckpt], OVERWRITE)
assert PERIODS * PER_PERIOD % SNAP_STEPS == 0, "SNAP_STEPS must divide the number of drug steps"
assert not FEEDBACK or (HEAT and ULTRASOUND), "FEEDBACK needs HEAT and ULTRASOUND"
T0 = L0 / C0                                             # time unit (s)
to_code = lambda x: tuple(a / L0 for a in x)             # noqa: E731

# ---- mesh (mm in the file) and regions
mesh = load_brain_mesh(os.path.join(os.path.dirname(BRAIN_MESH), MESH))
mesh.coordinates.dat.data_with_halos[:] *= 1e-3 / L0
h_min, h_max = mesh_sizes(mesh)


def regions(values, scale=1.0):
    """The DG0 field with the values (grey matter, white matter, tumour) times scale."""
    return region_field(mesh, {tag: scale * v for tag, v in zip((1, 2, 3), values)})


shape = shape_factor(mesh)

# ---- acoustics: code units; the transducer datum on the whole brain surface (zero outside the window)
c, alpha, beta = regions(C_SOUND, 1 / C0), regions(B_DIFF, 1 / (C0 * L0)), regions(BETA_K, C0 ** 2)
rise_ac = None
if FEEDBACK:                                             # the rise the coefficients read: theta at the start of a step
    rise_ac = Function(FunctionSpace(mesh, dg_family(mesh), Q_C), name="rise_acoustics")
    c, alpha, beta = thermal(c, S_C, rise_ac), thermal(alpha, S_ALPHA, rise_ac), thermal(beta, S_BETA, rise_ac)
window, focus = np.array(to_code(WINDOW)), np.array(to_code(FOCUS))
X = np.asarray(mesh.coordinates.dat.data_ro)
near = X[np.linalg.norm(X - window, axis=1) < RADIUS / L0]
d_far = gmax(comm, np.linalg.norm(near - focus, axis=1))  # the largest distance from the window to the focus
assert d_far <= D_MAX / L0, f"D_MAX below the largest distance {d_far * L0} m: a delay would be negative"
amp = P_SOURCE / (RHO * C0 ** 2) if ULTRASOUND else 0.0
t_data = Constant(0.0)
g = transducer_surface(mesh, t_data, c, C_REF / C0, amp, FREQ * T0, T_RAMP / T0, tuple(focus), tuple(window), RADIUS / L0,
                       D_MAX / L0)
E = edg_setup(mesh, Q_U, c, alpha, beta, {EXT: (g / (c * c), 0.0, 0.0)}, (WALL, TIP), t_data, a_floor=A_FLOOR,
              varying=(rise_ac,) if FEEDBACK else ())

# ---- drug: code units, D' = D/(C0 L0), k' = k T0, w' = w/C0; gamma' = gamma C0^4, k_r' = k_r C0^2, k_w' = k_w/T0
gamma = (GAIN_D - 1.0) / V2_FOCUS
k_r = WIND * C_REF / V2_FOCUS
w0 = darcy_w0(mesh, U_tip=U_TIP / C0, degree=1, K=regions(K_HYD, 1 / max(K_HYD)))
garbage_cleanup(mesh)                                    # MUMPS factors of the Darcy solve: not needed any more
D0 = regions(D_DRUG, 1 / (C0 * L0))
CD = cd_setup(E, Q_C, D0, w0, gamma * C0 ** 4, K_W / T0, regions(K_ELIM, T0), (TIP,),
              C_in=lambda s: smooth_step(s / (T_RAMP_C / T0)), d_theta=stokes_einstein if HEAT else None,
              k_r=k_r * C0 ** 2, shape=shape)

# ---- heat: x in L0, t in T0, W/m^3 kept: rho_cp' = rho_cp/T0, kappa' = kappa/L0^2, Q in W/m^3 from v' = v/C0^2
if HEAT:
    b_si, c_si = regions(B_DIFF), regions(C_SOUND)
    if FEEDBACK:
        b_si, c_si = thermal(b_si, S_ALPHA, rise_ac), thermal(c_si, S_C, rise_ac)
    q_fac = Q_GAIN * RHO * b_si * (2 * math.pi * FREQ) ** 2 / c_si ** 4 * C0 ** 4
    H = heat_setup(E, Q_C, regions(RHO_CP, 1 / T0), regions(KAPPA_TH, 1 / L0 ** 2), regions(PERF), q_fac, (EXT,), shape=shape)

# ---- time steps as in cube3d.py
dt = 1.0 / (FREQ * T0 * PER_PERIOD)
n_steps = PERIODS * PER_PERIOD
dt_a_max = (rk4_dt(E, rise=rise_ac, rise_max=THETA_MAX) if FEEDBACK else rk4_dt(E)) if ULTRASOUND else dt
M = 3 * math.ceil(dt / (3 * dt_a_max) - 1e-12)
dt_a = dt / M
stage_steps = [round(M * c_i) for c_i in RADAU_C]

# ---- unknowns
U, V = np.zeros_like(E.u.dat.data_ro), np.zeros_like(E.v.dat.data_ro)
C = Function(CD.X, name="C")
stages = [stage_state(E, H.X if HEAT else None) for _ in RADAU_C]
S = cd_solver(CD, C, dt, stages, rtol=RTOL, max_it=3000)  # D = 5 m^2/s: many more iterations than the 400 of the toy runs
if HEAT:
    theta = Function(H.X, name="theta")
    SH = heat_solver(H, theta, dt, stages, rtol=RTOL)

# ---- output: everything below in SI (mass: C times volume in m^3)
vol = L0 ** 3
x = SpatialCoordinate(mesh)
tip = np.array(to_code((FOCUS[0], FOCUS[1], 0.0735)))
v_out, v2, auc = Function(E.Vv, name="v"), Function(E.Vv, name="v2mean"), Function(CD.X, name="auc")
bv = Function(E.Vv) if FEEDBACK else None                # k(rise) v at the nodes (weight_min of a two-way run)
D_h = Function(CD.X)
inflow = -tip_outflux(CD, C, stages[1].tr, stages[1].t)
decay = CD.k_C * C * dx(degree=2 * Q_C)
one = Constant(1.0)
vol_all = [conditional(ge(C, s), one, 0.0) * dx(degree=2 * Q_C) for s in CSTAR]
vol_tum = [conditional(ge(C, s), one, 0.0) * dx(3, degree=2 * Q_C) for s in CSTAR]
first_moment = [C * x[i] * dx(degree=2 * Q_C + 1) for i in range(3)]
squares = [C * x[i] ** 2 * dx(degree=2 * Q_C + 2) for i in range(3)]
second_moment = C * dot(x - Constant(tuple(tip)), x - Constant(tuple(tip))) * dx(degree=2 * Q_C + 2)
mass_region = [C * dx(tag, degree=2 * Q_C) for tag in (1, 2, 3)]
negative = min_value(C, 0.0) * dx(degree=2 * Q_C)
surface_C, surface_area = C * ds(EXT, degree=2 * Q_C), float(assemble(one * ds(EXT, domain=mesh)))
in_tumour = Function(CD.X).interpolate(region_field(mesh, {1: 0.0, 2: 0.0, 3: 1.0})).dat.data_ro > 0.5
energy = 0.5 * (stages[1].v ** 2 / c ** 2 + dot(grad(stages[1].u), grad(stages[1].u))) * dx(degree=2 * Q_U)
probe = PointEvaluator(mesh, [to_code(p) for p in PROBES], tolerance=1e-8) if ULTRASOUND else None
nodes = Function(VectorFunctionSpace(mesh, "DG", Q_C)).interpolate(x).dat.data_ro if HEAT else None
region_volume = [float(assemble(one * dx(tag, domain=mesh))) * vol for tag in (1, 2, 3)]
tumour_volume = region_volume[2]
source_files = [Path(__file__)] + sorted((Path(__file__).resolve().parent / "wcd").glob("*.py"))
params_write(outdir / "params.txt", __file__, dict(
    ranks=comm.size, cells=num_cells(mesh), h_min_mm=h_min * L0 * 1e3, h_max_mm=h_max * L0 * 1e3, dt_s=dt * T0, M=M,
    dt_a_s=dt_a * T0, dt_a_max_s=dt_a_max * T0, T_s=n_steps * dt * T0, d_far_mm=d_far * L0 * 1e3,
    dofs_u=E.Vu.dim(), dofs_v=E.Vv.dim(), dofs_C=CD.X.dim(), shape_max=gmax(comm, shape.dat.data_ro), gamma_D=gamma,
    k_r=k_r, tumour_volume_m3=tumour_volume, code_md5=hashlib.md5(b"".join(f.read_bytes() for f in source_files)).hexdigest(),
    checkpoint=str(ckpt)))
store = Checkpoint(ckpt, mesh)                           # open for the whole run: reopening costs minutes on brain_h15
store.write([w0], 0, 0.0)
say(f"brain3d_{TAG}: {MESH}, {num_cells(mesh)} tetrahedra, h {h_min * L0 * 1e3:.3f}..{h_max * L0 * 1e3:.2f} mm; q_u {Q_U}, "
    f"q_C {Q_C}; dofs u, v, C {E.Vu.dim()}, {E.Vv.dim()}, {CD.X.dim()}; {n_steps} drug steps of {dt * T0:.3e} s, M {M}, "
    f"dt_a {dt_a * T0:.3e} s; {'ultrasound' if ULTRASOUND else 'no ultrasound'}; {'heat; ' if HEAT else ''}{comm.size} rank(s)")


def row(t_n, inflow_sum, decay_sum):
    """The history row at code time t_n."""
    m = drug_mass(CD, C)
    D_h.interpolate((1 + CD.gamma_D * stages[1].v ** 2) * (stokes_einstein(stages[1].theta) if HEAT else 1))
    grey, white, tumour = (float(assemble(f)) * vol for f in mass_region)
    C_tum = C.dat.data_ro[in_tumour]
    to_MPa = RHO * C0 ** 2 / 1e6
    kv_max = (gmax(comm, np.abs(bv.interpolate(E.beta * v_out).dat.data_ro)) if FEEDBACK     # max |k v| (code units)
              else gmax(comm, np.abs(V)) * max(BETA_K) * C0 ** 2)
    r = dict(t_us=t_n * T0 * 1e6, mass=m * vol, mass_grey=grey, mass_white=white, mass_tumour=tumour,
             mass_negative=float(assemble(negative)) * vol, tip_inflow=inflow_now * vol / T0, inflow_sum=inflow_sum * vol,
             decay_sum=decay_sum * vol, C_max=gmax(comm, C.dat.data_ro), C_min=gmin(comm, C.dat.data_ro),
             C_tumour_max=gmax(comm, C_tum), C_tumour_min=gmin(comm, C_tum), C_surface=float(assemble(surface_C)) / surface_area,
             p_max_MPa=gmax(comm, np.abs(V)) * to_MPa, p_pos_MPa=p_pos * to_MPa, p_neg_MPa=p_neg * to_MPa,
             energy_J=float(assemble(energy)) * RHO * C0 ** 2 * vol, weight_min=1 - 2 * kv_max,
             D_gain_max=gmax(comm, D_h.dat.data_ro))
    for s, a, b in zip(CSTAR, vol_all, vol_tum):
        r[f"V_{s}"] = float(assemble(a)) * vol
        r[f"Vt_{s}"] = float(assemble(b)) * vol
    if m > 0.0:
        cm = [float(assemble(f)) / m * L0 * 1e3 for f in first_moment]
        sd = [math.sqrt(max(float(assemble(f)) / m * (L0 * 1e3) ** 2 - a ** 2, 0.0)) for f, a in zip(squares, cm)]
        r.update(x_mm=cm[0], y_mm=cm[1], z_mm=cm[2], sx_mm=sd[0], sy_mm=sd[1], sz_mm=sd[2],
                 rms_mm=math.sqrt(max(float(assemble(second_moment)) / m, 0.0)) * L0 * 1e3)
    else:
        r.update(x_mm=0.0, y_mm=0.0, z_mm=0.0, sx_mm=0.0, sy_mm=0.0, sz_mm=0.0, rms_mm=0.0)
    if HEAT:
        th = theta.dat.data_ro
        i = int(np.argmax(th)) if th.size else -1
        best = max(comm.allgather((float(th[i]), tuple(nodes[i] * L0 * 1e3)) if th.size else (-np.inf, (0.0, 0.0, 0.0))))
        means = [float(assemble(theta * dx(tag, degree=2 * Q_C))) * vol / v for tag, v in zip((1, 2, 3), region_volume)]
        r.update(theta_max=best[0], theta_min=gmin(comm, th), theta_grey=means[0], theta_white=means[1], theta_tumour=means[2],
                 theta_tumour_max=gmax(comm, th[in_tumour]), hot_x_mm=best[1][0], hot_y_mm=best[1][1], hot_z_mm=best[1][2],
                 its_heat=float(np.mean(SH.its[-SNAP_STEPS:])) if SH.its else 0.0)
        for s in THETA_STAR:
            r[f"Vth_{s}"] = float(assemble(conditional(ge(theta, s), one, 0.0) * dx(degree=2 * Q_C))) * vol
            r[f"Vth_tumour_{s}"] = float(assemble(conditional(ge(theta, s), one, 0.0) * dx(3, degree=2 * Q_C))) * vol
    r.update(its=float(np.mean(S.its[-SNAP_STEPS:])) if S.its else 0.0, secs=gmax(comm, [time.perf_counter() - t_start]))
    return r


# ---- time loop
hist, probes, secs_ac, secs_heat, secs_cd = [], [], 0.0, 0.0, 0.0
inflow_now, inflow_sum, decay_sum = float(assemble(inflow)), 0.0, 0.0
n_mean, p_pos, p_neg = 0, 0.0, 0.0
for n in range(n_steps + 1):
    t_n = n * dt
    if n % SNAP_STEPS == 0:
        v_out.dat.data_wo[:] = V
        store.write([v_out, C] + ([theta] if HEAT else []), n // SNAP_STEPS, t_n * T0)
        hist.append(row(t_n, inflow_sum, decay_sum))
        history_write(outdir / "history.csv", hist, comm)
        if probes:
            history_write(outdir / "probes.csv", probes, comm)
        r = hist[-1]
        say(f"t={r['t_us']:.1f} us mass={r['mass']:.4e} Cmax={r['C_max']:.3f} Cmin={r['C_min']:.2e} pmax={r['p_max_MPa']:.3f} MPa "
            f"Dgain={r['D_gain_max']:.2f}{' rise={:.3f}'.format(r['theta_max']) if HEAT else ''} "
            f"its={r['its']:.1f} ({r['secs']:.0f} s)")
    if n == n_steps:
        break
    t0 = time.perf_counter()
    if FEEDBACK:                                         # two-way: everything in this step at the rise of its start
        rise_ac.assign(theta)
        edg_refresh(E)
    if ULTRASOUND:                                       # RK4 from t_n to the stage times
        j = 0
        for i, m in enumerate(stage_steps):
            while j < m:
                U, V = rk4_step(E, U, V, t_n + j * dt_a, dt_a)
                j += 1
            set_stage(E, stages[i], U, V, t_n + m * dt_a)
    else:                                                # no acoustics: only the stage times move
        for s, c_i in zip(stages, RADAU_C):
            s.t.assign(t_n + c_i * dt)
    t1 = time.perf_counter()
    if HEAT:
        Yh = solve_stage(SH)
        set_theta(stages, theta, Yh, dt)
        theta.dat.data_wo[:] = radau_update(theta.dat.data_ro, Yh, dt)
        if FEEDBACK and gmax(comm, theta.dat.data_ro) > THETA_MAX:
            raise RuntimeError(f"rise above THETA_MAX = {THETA_MAX} K: the RK4 step no longer holds")
    t2 = time.perf_counter()
    Y = solve_stage(S)
    decay_old = float(assemble(decay))
    C.dat.data_wo[:] = radau_update(C.dat.data_ro, Y, dt)
    secs_ac, secs_heat, secs_cd = secs_ac + t1 - t0, secs_heat + t2 - t1, secs_cd + time.perf_counter() - t2
    # budget: running trapezoid sums of the inflow and of the decay; v^2 mean and the probes
    inflow_new = float(assemble(inflow))
    inflow_sum += 0.5 * dt * (inflow_now + inflow_new)
    decay_sum += 0.5 * dt * (decay_old + float(assemble(decay)))
    inflow_now = inflow_new
    auc.dat.data_wo[:] += dt * T0 * C.dat.data_ro
    if ULTRASOUND:
        p_pos, p_neg = max(p_pos, gmax(comm, V)), max(p_neg, -gmin(comm, V))
        if n >= MEAN_FROM * PER_PERIOD:
            v2.dat.data_wo[:] += V * V
            n_mean += 1
        pv = np.asarray(probe.evaluate(stages[1].v), dtype=float) * C0 ** 2 * RHO / 1e6
        probes.append(dict(t_us=(t_n + dt) * T0 * 1e6, **{f"p{i}_MPa": float(a) for i, a in enumerate(pv)}))

if ULTRASOUND and n_mean:                                # the mean of v^2 in SI, at time T
    v2.dat.data_wo[:] *= C0 ** 4 / n_mean
    store.write([v2], 0, n_steps * dt * T0)               # index 0: a new field at index k gets k + 1 chunks, which
store.write([auc], 0, n_steps * dt * T0)                 # parallel HDF5 allocates and fills with zeros at once
store.close()
say(f"done in {gmax(comm, [time.perf_counter() - t_start]):.0f} s (acoustics {gmax(comm, [secs_ac]):.0f} s, drug "
    f"{gmax(comm, [secs_cd]):.0f} s{f', heat {gmax(comm, [secs_heat]):.0f} s' if HEAT else ''}; GMRES iterations per solve: drug "
    f"mean {np.mean(S.its):.1f}, max {max(S.its)}{f'; heat mean {np.mean(SH.its):.1f}, max {max(SH.its)}' if HEAT else ''}; peak "
    f"memory {peak_memory(comm)[0]:.1f} GB in all, {peak_memory(comm)[1]:.2f} GB per rank at most); results in {outdir}, "
    f"checkpoint {ckpt}")
