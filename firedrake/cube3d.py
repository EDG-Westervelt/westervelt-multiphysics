"""Coupled Westervelt + drug transport on the tagged unit cube (3D), the large-diffusion example: a disc
transducer on the bottom face focuses ultrasound towards the catheter tip on the top face, and the drug
diffuses about one acoustic wavelength per period (D0 = c^2/f with c = 1, f = 4).

    source activate_firedrake.sh
    python cube3d.py                              # or: mpiexec -n 4 python cube3d.py
    python plot_run.py results/demos/cube3d_N8_us_on    # figures (serial, also for a parallel run)

A run is changed by editing the parameter block below (no command-line options). Output:
    results/demos/cube3d_<TAG>/params.txt    the parameter block as written below, and the derived quantities
    results/demos/cube3d_<TAG>/history.csv   one row per snapshot (drug mass, tip inflow, C range, max |v|, ...)
    $WESTERVELT_DATA/multiphysics/runs/cube3d_<TAG>/fields.h5
                                       HDF5 checkpoint of u, v, C at every snapshot; every rank writes its
                                       part, any number of ranks can read it (plot_run.py: one)
WESTERVELT_DATA defaults to ~/westervelt_firedrake_data, outside the repository. The run stops at once if
results/demos/cube3d_<TAG> or its checkpoint exists (the output of an earlier run): give an edited run its own TAG,
or set OVERWRITE = True to replace it.

Domain: (0, 1)^3, N^3 cubes of 6 tetrahedra; tip (TIP) on z = 1 between the mesh lines nearest to 0.4 and
0.6, rigid wall (WALL) on the rest of z = 1, the transducer window (SRC) on z = 0 where the faces meet the
disc of radius SRC_RADIUS around (0.5, 0.5, 0), absorbing elsewhere (EXT).
Acoustics: EDG (q_u, q_v = q_u - 1, upwind flux), c = 1 + 0.1 p, alpha = 1e-6 + 1e-7 p,
p = sin(2 pi x) sin(2 pi y) sin(2 pi z) (or the constants CONST_MATERIAL); absorbing boundary EXT and SRC
(SRC carries the transducer datum, focusing delays towards FOCUS); classical RK4 with dt_a = dt/M.
Drug: SIPG with upwind convection (q_C; penalty from the cell bounds of D, wcd/transport.py),
D = D0 (1 + gamma_D v^2), w = w0 - k_w grad(u_t), C = C_in on the
tip, zero total flux elsewhere; Radau IIA (2 stages) with step dt, stage times on the acoustic grid.
Options, off by default: the radiation-force drifts w -= K_R v grad u (absorption, along the energy flux) and
w -= K_G v grad(u_t) (Gor'kov, drug carriers) (wcd/transport.py); HEAT: the Pennes equation for the temperature
rise with the source RHO alpha omega^2 v^2/c^4 and the factor D(theta)/D(theta_a) (Stokes-Einstein) in D
(wcd/heat.py). FEEDBACK (needs HEAT): two-way coupling, c, alpha, beta follow the rise by the linear laws of
materials.thermal (equal to the material above at rise 0; FEEDBACK = False leaves the material and the code path
as they were), in the acoustics and in the heat source. They read a copy of the rise, assigned at the start of
every CD step and refreshed there (edg.edg_refresh): the acoustics, the heat source and the drug traces of a step
all use the rise at its start (lagged one CD step). The RK4 step holds for rises in [0, THETA_MAX]; the run stops
above. With HEAT the checkpoint also holds theta (the rise) and the history theta_max.
NOTE: the code uses grad(u_t) (u_t the u-part of the EDG right-hand side) where the paper has the broken
gradient of v_h (wcd/transport.py). On tetrahedra a parallel run differs from the serial one by about
1e-5 in u, v for q_u = 3 (the cell rules of degree 7 are not symmetric under a permutation of the vertices).
"""
import math
import time
from pathlib import Path

import numpy as np
from firedrake import COMM_WORLD, Constant, Function, FunctionSpace, assemble

from wcd import DATA
from wcd.darcy import darcy_w0
from wcd.edg import edg_refresh, edg_setup, rk4_dt, rk4_step
from wcd.heat import heat_factor, heat_setup, heat_solver, set_theta, stokes_einstein
from wcd.io import (check_overwrite, checkpoint_create, checkpoint_write, gmax, gmin, history_write, params_write,
                    peak_memory, say)
from wcd.materials import regime_material, thermal
from wcd.mesh import EXT, SRC, TIP, WALL, cube_mesh, cube_tip, dg_family, mesh_sizes, num_cells
from wcd.source import smooth_step, transducer_3d
from wcd.transport import (RADAU_C, cd_setup, cd_solver, drug_mass, radau_update, set_stage, solve_stage,
                            stage_state, tip_outflux)

# === parameters ===========================================================================================
ULTRASOUND = True        # transducer on (amplitude AMP) or off (amplitude 0: the control run)
W0 = "uniform"           # background velocity w0: "uniform" (0, 0, -U_TIP) or "darcy" (Darcy flow out of the tip)
N = 8                    # cells per direction (6 N^3 tetrahedra)
FEEDBACK = False         # two-way coupling: c, alpha, beta depend on the rise (needs HEAT; see the heat block)
TAG = (f"N{N}_" + ("darcy" if W0 == "darcy" else "us") + ("_on" if ULTRASOUND else "_off")
       + ("_twoway" if FEEDBACK else ""))                                       # name of the run
OVERWRITE = False        # True: replace the output of an earlier run with the same TAG
Q_U, Q_C = 3, 2          # polynomial degrees of u (v: Q_U - 1) and of C (f = 4 needs Q_U = 3 on N = 8)
T = 2.0                  # final time (8 acoustic periods)
SNAP = 0.05              # time between snapshots (checkpoint, history row); a multiple of the CD step
PER_PERIOD = 60          # CD steps per acoustic period: dt = 1/(FREQ PER_PERIOD)
RTOL = 1e-8              # relative tolerance of the drug and heat stage solves (GMRES; mms.py: 1e-12)
# acoustics
BETA = 0.1               # nonlinearity: mass weight 1 - 2 BETA v
AMP = 0.1                # transducer velocity amplitude
FREQ = 4.0               # frequency (period 0.25, wavelength about 0.25)
T_RAMP = 0.25            # smooth start-up of the transducer over T_RAMP
SRC_RADIUS = 0.4         # radius of the transducer disc on z = 0, centre (0.5, 0.5, 0)
FOCUS = (0.5, 0.5, 0.6)  # focus of the delays
C_REF = 1.0              # sound speed of the delays
A_FLOOR = 0.9            # smallest mass weight 1 - 2 BETA v the RK4 step allows (the run stops below it)
CONST_MATERIAL = None    # None: c, alpha of regime_material; (c, alpha): these constants instead
# drug transport
D0 = 0.25                # diffusion D = D0 (1 + GAMMA_D v^2)
GAMMA_D = 100.0
U_TIP = 0.1              # speed of the background flow into the tissue through the tip (both kinds of w0)
K_W = 0.02               # w = w0 - K_W grad(u_t)
K_R = 0.0                # w -= K_R v grad u: absorption radiation force, local Darcy drift (wcd/transport.py)
K_G = 0.0                # w -= K_G v grad(u_t): Gor'kov drift of drug carriers, either sign (wcd/transport.py)
K_C = 0.05               # decay rate
T_RAMP_C = 0.2           # tip concentration C_in = 1 after a smooth ramp over T_RAMP_C
# heat (the acoustics heat the tissue; the rise enters the drug diffusion and, with FEEDBACK, the acoustics; wcd/heat.py)
HEAT = False             # Pennes equation for the temperature rise (False: no heat solve, D independent of it)
RHO = 1.0                # density in the heat source Q = RHO alpha omega^2 v^2 / c^4 (omega = 2 pi FREQ)
RHO_CP = 5e-7            # volumetric heat capacity
KAPPA_TH = 7e-8          # thermal conductivity
PERF = 1e-6              # perfusion w_b rho_b c_b (perfusion length sqrt(KAPPA_TH/PERF), time RHO_CP/PERF)
S_C, S_ALPHA, S_BETA = 7.5e-4, -1.0e-2, 2.0e-3   # FEEDBACK: relative change of c, alpha, beta per unit rise (brain
                         # near 37 C per K, literature values)
THETA_MAX = 10.0         # FEEDBACK: largest rise the RK4 step allows (the run stops above)
# === end of parameters ====================================================================================
assert W0 in ("uniform", "darcy"), f"W0 must be 'uniform' or 'darcy', not {W0!r}"
assert HEAT or not FEEDBACK, "FEEDBACK needs HEAT"

t_start = time.perf_counter()
comm = COMM_WORLD
outdir = Path(__file__).resolve().parent / "results" / "demos" / f"cube3d_{TAG}"
datadir = DATA / "runs" / f"cube3d_{TAG}"
ckpt = datadir / "fields.h5"
check_overwrite([outdir, ckpt], OVERWRITE)

# ---- mesh and material
mesh = cube_mesh(N, src_radius=SRC_RADIUS)
h_min, h_max = mesh_sizes(mesh)
c, alpha = regime_material(mesh)
if CONST_MATERIAL:
    c, alpha = CONST_MATERIAL
beta, rise_ac = BETA, None
if FEEDBACK:                                             # the rise the coefficients read: theta at the start of a step
    rise_ac = Function(FunctionSpace(mesh, dg_family(mesh), Q_C), name="rise_acoustics")
    c, alpha, beta = thermal(c, S_C, rise_ac), thermal(alpha, S_ALPHA, rise_ac), thermal(BETA, S_BETA, rise_ac)

# ---- acoustics: transducer datum g on SRC (entered as g/c^2), homogeneous absorbing EXT, rigid wall and tip
t_data = Constant(0.0)                                   # the time of the boundary data (set by edg_rhs)
g = transducer_3d(mesh, t_data, c, C_REF, amp=AMP if ULTRASOUND else 0.0, freq=FREQ, t_ramp=T_RAMP, focus=FOCUS,
                  centre=(0.5, 0.5, 0.0), radius=SRC_RADIUS)
E = edg_setup(mesh, Q_U, c, alpha, beta, {EXT: None, SRC: (g / (c * c), 0.0, 0.0)}, (WALL, TIP), t_data,
              a_floor=A_FLOOR, varying=(rise_ac,) if FEEDBACK else ())

# ---- drug transport
w0 = (0.0, 0.0, -U_TIP) if W0 == "uniform" else darcy_w0(mesh, U_tip=U_TIP, degree=Q_C + 1)
CD = cd_setup(E, Q_C, D0, w0, GAMMA_D, K_W, K_C, (TIP,), C_in=lambda s: smooth_step(s / T_RAMP_C),
              d_theta=stokes_einstein if HEAT else None, k_r=K_R, k_g=K_G)

# ---- heat: Dirichlet rise 0 on EXT, SRC, insulated wall and tip; source at the acoustic stage states
H = heat_setup(E, Q_C, RHO_CP, KAPPA_TH, PERF, heat_factor(RHO, alpha, c, 2 * math.pi * FREQ),
               (EXT, SRC)) if HEAT else None

# ---- time steps: dt = P/PER_PERIOD; M acoustic steps per CD step, the smallest multiple of 3 (the Radau
#      stage time t_n + dt/3 is an acoustic step) with dt/M below the RK4 step of wcd.edg.rk4_dt (measured
#      stability limit of the linear EDG operator on this mesh and material, valid while the weight >= A_FLOOR;
#      FEEDBACK: the smaller step of the rises 0 and THETA_MAX)
dt = 1.0 / (FREQ * PER_PERIOD)
dt_a_max = rk4_dt(E, rise=rise_ac, rise_max=THETA_MAX) if FEEDBACK else rk4_dt(E)
M = 3 * math.ceil(dt / (3 * dt_a_max) - 1e-12)
dt_a = dt / M
n_steps, per_snap = round(T / dt), round(SNAP / dt)
assert abs(n_steps * dt - T) < 1e-9 * T and abs(per_snap * dt - SNAP) < 1e-9 * SNAP and n_steps % per_snap == 0, \
    "dt must divide SNAP and SNAP must divide T"
stage_steps = [round(M * c_i) for c_i in RADAU_C]      # acoustic steps from t_n to the stage times: M/3, M

# ---- unknowns: U, V the owned dofs of u, v (zero initial state), C = 0, and the two acoustic stage states
U, V = np.zeros_like(E.u.dat.data_ro), np.zeros_like(E.v.dat.data_ro)
C = Function(CD.X, name="C")
stages = [stage_state(E, H.X if HEAT else None) for _ in RADAU_C]
S = cd_solver(CD, C, dt, stages, rtol=RTOL)             # GMRES + ASM/ILU(0), the penalty bounds of every step
if HEAT:                                                 # the temperature rise (0 at t = 0) and its stage system
    theta = Function(H.X, name="theta")
    SH = heat_solver(H, theta, dt, stages, rtol=RTOL)

# ---- output: params.txt, checkpoint with the mesh, diagnostics at the step end (stage 2 = t_n + dt)
u_out, v_out = Function(E.Vu, name="u"), Function(E.Vv, name="v")
D_h = Function(CD.X)                                     # D at the step end, for its nodal maximum
bv = Function(E.Vv) if FEEDBACK else None                # beta(rise) v at the nodes (weight_min of a two-way run)
inflow = -tip_outflux(CD, C, stages[1].tr, stages[1].t)  # drug inflow through the tip (numerical flux)
k1, k2 = cube_tip(N)
params_write(outdir / "params.txt", __file__, dict(
    ranks=comm.size, cells=num_cells(mesh), h_min=h_min, h_max=h_max, tip=f"{k1}/{N}..{k2}/{N}", dt=dt,
    dt_a_max=dt_a_max, M=M, dt_a=dt_a, dofs_u=E.Vu.dim(), dofs_v=E.Vv.dim(), dofs_C=CD.X.dim(),
    **({"perfusion_length": (KAPPA_TH / PERF) ** 0.5, "perfusion_time": RHO_CP / PERF} if HEAT else {}), checkpoint=str(ckpt)))
checkpoint_create(ckpt, mesh)
say(f"cube3d_{TAG}: N {N}, {num_cells(mesh)} tetrahedra, tip {k1}/{N}..{k2}/{N}; q_u {Q_U}, q_C {Q_C}; dofs u, v, C "
    f"{E.Vu.dim()}, {E.Vv.dim()}, {CD.X.dim()}; dt {dt:.6e}, M {M}, dt_a {dt_a:.6e}; w0 {W0}; "
    f"{'ultrasound' if ULTRASOUND else 'no ultrasound'}; {'heat; ' if HEAT else ''}{comm.size} rank(s)")

# ---- time loop
hist, secs_ac, secs_heat, secs_cd = [], 0.0, 0.0, 0.0
for n in range(n_steps + 1):
    t_n = n * dt
    if n % per_snap == 0:                                # snapshot: checkpoint, history row, progress line
        u_out.dat.data_wo[:] = U
        v_out.dat.data_wo[:] = V
        checkpoint_write(ckpt, [u_out, v_out, C] + ([theta] if HEAT else []), n // per_snap, t_n)
        D_h.interpolate(D0 * (1 + GAMMA_D * stages[1].v ** 2) * (stokes_einstein(stages[1].theta) if HEAT else 1))
        its = S.its[-per_snap:]                          # GMRES iterations since the last snapshot
        hist.append(dict(t=t_n, mass=drug_mass(CD, C), tip_inflow=float(assemble(inflow)),
                         C_max=gmax(comm, C.dat.data_ro), C_min=gmin(comm, C.dat.data_ro), v_max=gmax(comm, np.abs(V)),
                         weight_min=1 - 2 * (gmax(comm, bv.interpolate(E.beta * v_out).dat.data_ro) if FEEDBACK
                                             else BETA * gmax(comm, V)), D_max=gmax(comm, D_h.dat.data_ro),
                         **({"theta_max": gmax(comm, theta.dat.data_ro),
                             "its_heat": float(np.mean(SH.its[-per_snap:])) if SH.its else 0.0} if HEAT else {}),
                         its=float(np.mean(its)) if its else 0.0, secs=gmax(comm, [time.perf_counter() - t_start])))
        history_write(outdir / "history.csv", hist, comm)
        r = hist[-1]
        say(f"t={t_n:.3f} mass={r['mass']:.4e} inflow={r['tip_inflow']:.3e} Cmax={r['C_max']:.3f} "
            f"Cmin={r['C_min']:.2e} vmax={r['v_max']:.3f} Dmax={r['D_max']:.3e} its={r['its']:.1f} ({r['secs']:.0f} s)")
    if n == n_steps:
        break
    # acoustics: RK4 from t_n to the stage times t_n + dt/3 and t_n + dt; at each, the stage state (u, v, u_t)
    t0 = time.perf_counter()
    if FEEDBACK:                                         # two-way: everything in this step at the rise of its start
        rise_ac.assign(theta)
        edg_refresh(E)
    j = 0
    for i, m in enumerate(stage_steps):
        while j < m:
            U, V = rk4_step(E, U, V, t_n + j * dt_a, dt_a)
            j += 1
        set_stage(E, stages[i], U, V, t_n + m * dt_a)
    t1 = time.perf_counter()
    # heat: the stage temperatures (the drug stages use them), then vartheta_{n+1}
    if HEAT:
        Yh = solve_stage(SH)
        set_theta(stages, theta, Yh, dt)
        theta.dat.data_wo[:] = radau_update(theta.dat.data_ro, Yh, dt)
        if FEEDBACK and gmax(comm, theta.dat.data_ro) > THETA_MAX:
            raise RuntimeError(f"rise above THETA_MAX = {THETA_MAX}: the RK4 step no longer holds")
    t2 = time.perf_counter()
    # drug: solve the stage system, then C_{n+1} = C_n + dt sum_i b_i K_i
    Y = solve_stage(S)
    C.dat.data_wo[:] = radau_update(C.dat.data_ro, Y, dt)
    secs_ac, secs_heat, secs_cd = secs_ac + t1 - t0, secs_heat + t2 - t1, secs_cd + time.perf_counter() - t2

say(f"done in {gmax(comm, [time.perf_counter() - t_start]):.0f} s (acoustics {gmax(comm, [secs_ac]):.0f} s, "
    f"drug {gmax(comm, [secs_cd]):.0f} s{f', heat {gmax(comm, [secs_heat]):.0f} s' if HEAT else ''}; GMRES iterations "
    f"per solve: drug mean {np.mean(S.its):.1f}, max {max(S.its)}"
    f"{f'; heat mean {np.mean(SH.its):.1f}, max {max(SH.its)}' if HEAT else ''}; peak memory "
    f"{peak_memory(comm)[0]:.1f} GB in all, {peak_memory(comm)[1]:.2f} GB per rank at most); "
    f"results in {outdir}, checkpoint {ckpt}")
