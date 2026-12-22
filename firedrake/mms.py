"""Convergence study of the coupled scheme with a manufactured solution: the unit square (2D, the meshes
N = 15, ..., 25 of the EDG paper and the problem of the Julia code WesterveltCD.mms_problem) or the unit
cube (3D, small N). Errors at the final time and least-squares rates (slope of log(error) against log(h),
h = 1/N).

    source activate_firedrake.sh
    python mms.py                       # or: mpiexec -n 4 python mms.py

A study is changed by editing the parameter block below (no command-line options). Output in
results/mms/<TAG>/: params.txt (the parameter block as written below), errors.csv (one row per mesh, written
after every mesh), rates.md (errors and least-squares rates), convergence.png. The study stops at once if
results/mms/<TAG> exists (an earlier study): give an edited study its own TAG, or set OVERWRITE = True.

The manufactured problem (wcd/manufactured.py): u = cos(omega t) Phi with absorbing data on the exterior sides
(faces) and rigid walls on the top side (face), which holds the tip y = 1 (z = 1) between the mesh lines
nearest to 0.4 and 0.6 (provisional rule: the tip length changes with N); C = (1 + 0.5 sin(3 t)) S(x) with
the forcing f, C_in = C on the tip and the total flux of C on the rest of the boundary. Steps:
dt0 = acoustic_dt(1/N, Q_U, ALPHA, c_max = 1.1, DT_FAC), n_C = ceil(T/(M dt0)) CD steps of dt = T/n_C, M
acoustic RK4 steps of dt_a = dt/M per CD step (M a multiple of 3: the Radau stage time t_n + dt/3).
Errors: erru, errv, errux = ||grad(u_h - u)||, errE (energy) of the acoustics; errC = ||C_h - C||,
errCx = ||grad_h(C_h - C)||, errCj (jumps and tip mismatch weighted with the fixed eta0/h_F of
wcd/manufactured.py, not with the scheme's local penalty); with HEAT the manufactured
temperature rise (wcd/manufactured.py), solved before the drug in every step as in disk2d.py, and errT =
||theta_h - theta||, errTx = ||grad_h(theta_h - theta)||.
NOTE: the transport coefficients use grad(u_t) where the paper has the broken gradient of v_h
(wcd/transport.py).
"""
import time
from pathlib import Path

import numpy as np
from firedrake import COMM_WORLD, Constant, Function

from wcd.edg import edg_setup, rk4_step
from wcd.heat import heat_setup, heat_solver, set_theta
from wcd.io import check_overwrite, gmax, history_write, params_write, say
from wcd.mesh import cube_mesh, num_cells, square_mesh
from wcd.manufactured import acoustic_errors, c_errors, ls_rate, mms_problem, mms_time_steps
from wcd.plots import mms_figure, mms_table
from wcd.transport import (RADAU_C, cd_setup, cd_solver, free_solver, radau_update, set_stage, solve_stage,
                           stage_state)

# === parameters ===========================================================================================
CASE = "square"          # "square": unit square, N x N quadrilaterals (2D); "cube": unit cube, 6 N^3 tetrahedra (3D)
Q_U, Q_C = 2, 1          # polynomial degrees of u (v: Q_U - 1) and of C
NS = list(range(15, 26)) if CASE == "square" else [2, 3, 4, 6]   # the meshes, h = 1/N
TAG = f"{CASE}_qu{Q_U}qc{Q_C}"                                   # name of the study
OVERWRITE = False        # True: replace the output of an earlier study with the same TAG
T = 0.2                  # final time
M = 6                    # acoustic RK4 steps per CD step (a multiple of 3)
DT_FAC = 10.0            # CFL factor of the RK4 bound h/(DT_FAC c_max q_u^2)
ALPHA = 1e-9             # constant attenuation (small alpha only)
K_W = 0.007              # w = w0 - K_W grad(u_t) (0: no velocity coupling)
GAMMA_D = 0.06           # D = D0 (1 + GAMMA_D v^2)
ETA_FAC = 10.0           # penalty factor of the drug and heat (transport.py, heat.py)
HEAT = False             # the manufactured heat equation (degree Q_C) and D(theta) in the drug
K_R, K_G = 0.0, 0.0      # radiation-force drifts w -= K_R v grad u + K_G v grad v (0: left out of the forms)
# === end of parameters ====================================================================================
assert CASE in ("square", "cube"), f"CASE must be 'square' or 'cube', not {CASE!r}"
assert M > 0 and M % 3 == 0, "M must be a positive multiple of 3 (the Radau stage time t_n + dt/3 is an acoustic step)"

comm = COMM_WORLD
outdir = Path(__file__).resolve().parent / "results" / "mms" / TAG
check_overwrite([outdir], OVERWRITE)
params_write(outdir / "params.txt", __file__, dict(ranks=comm.size))
say(f"mms_{TAG}: {CASE}, q_u {Q_U}, q_C {Q_C}, N = {', '.join(map(str, NS))}, T {T}, M {M}; {comm.size} rank(s)")

rows = []
for N in NS:
    t_start = time.perf_counter()
    # ---- mesh, manufactured problem, EDG acoustics and drug transport
    mesh = square_mesh(N) if CASE == "square" else cube_mesh(N)
    t_data = Constant(0.0)                               # the time of the acoustic data (set by edg_rhs)
    P = mms_problem(mesh, Q_C, t_data, alpha=ALPHA, k_w=K_W, gamma_D=GAMMA_D, eta_fac=ETA_FAC, heat=HEAT, k_r=K_R,
                    k_g=K_G)
    E = edg_setup(mesh, Q_U, P.c, P.alpha, P.beta, P.abc, P.walls, t_data, mms=P.mms)
    CD = cd_setup(E, Q_C, P.D0, P.w0, P.gamma_D, P.k_w, P.k_C, P.tip_ids, C_in=P.C_in, f=P.f,
                  flux_data=P.flux_data, d_theta=P.d_theta, k_r=P.k_r, k_g=P.k_g, eta_fac=ETA_FAC)
    if HEAT:
        Ph = P.heat
        H = heat_setup(E, Q_C, Ph.rho_cp, Ph.kappa, Ph.perf, Ph.q_fac, Ph.dirichlet_ids, g_D=Ph.g_D, f=Ph.f,
                       flux_data=Ph.flux_data, eta_fac=ETA_FAC)

    # ---- time steps, unknowns (u - Phi = 0, v = 0 and C = C(0) projected at t = 0), stage system
    n_steps, dt_a = mms_time_steps(N, Q_U, ALPHA, T=T, M=M, dt_fac=DT_FAC)
    dt = M * dt_a
    stage_steps = [round(M * c_i) for c_i in RADAU_C]  # acoustic steps from t_n to the stage times: M/3, M
    U, V = np.zeros_like(E.u.dat.data_ro), np.zeros_like(E.v.dat.data_ro)
    C = Function(CD.X, name="C").project(P.C_exact(Constant(0.0)))
    stages = [stage_state(E, H.X if HEAT else None) for _ in RADAU_C]
    S = cd_solver(CD, C, dt, stages)
    if HEAT:
        theta = Function(H.X, name="theta").project(P.theta_exact(Constant(0.0)))
        SH = heat_solver(H, theta, dt, stages)

    # ---- time loop (as in disk2d.py)
    for n in range(n_steps):
        t_n = n * dt
        j = 0
        for i, m in enumerate(stage_steps):
            while j < m:
                U, V = rk4_step(E, U, V, t_n + j * dt_a, dt_a)
                j += 1
            set_stage(E, stages[i], U, V, t_n + m * dt_a)
        if HEAT:
            Yh = solve_stage(SH)
            set_theta(stages, theta, Yh, dt)
            theta.dat.data_wo[:] = radau_update(theta.dat.data_ro, Yh, dt)
        Y = solve_stage(S)
        C.dat.data_wo[:] = radau_update(C.dat.data_ro, Y, dt)

    # ---- errors at the final time
    t_end = n_steps * dt
    err = acoustic_errors(E, U, V, t_end, degree=2 * Q_U + 8)
    err.update(c_errors(CD, C, P.C_exact(Constant(t_end)), P.eta0))
    if HEAT:
        e = c_errors(CD, theta, P.theta_exact(Constant(t_end)), P.eta0)
        err.update(errT=e["errC"], errTx=e["errCx"])
    rows.append(dict(N=N, h=1.0 / N, cells=num_cells(mesh), n_steps=n_steps, dt_a=dt_a, **err,
                     its=float(np.mean(S.its)), secs=gmax(comm, [time.perf_counter() - t_start])))
    history_write(outdir / "errors.csv", rows, comm)
    for solver in ([S, SH] if HEAT else [S]):            # the solvers of this mesh (parallel: else kept until the end)
        free_solver(solver)
    say(f"N={N:3d} cells={rows[-1]['cells']} steps={n_steps} " + " ".join(f"{k}={err[k]:.4e}" for k in err)
        + f" its={rows[-1]['its']:.1f} ({rows[-1]['secs']:.0f} s)")

# ---- least-squares rates, table and figure
keys = ("errC", "errCx", "errCj", "erru", "errv", "errux", "errE") + (("errT", "errTx") if HEAT else ())
if len(rows) > 1:
    say(f"mms_{TAG}: least-squares rates over N = {NS[0]}..{NS[-1]}: "
        + ", ".join(f"{k} {ls_rate([r['h'] for r in rows], [r[k] for r in rows]):.2f}" for k in keys))
if comm.rank == 0:
    (outdir / "rates.md").write_text(f"# mms_{TAG}: errors at T = {T} and least-squares rates\n\n" + mms_table(rows, keys))
    mms_figure(rows, outdir / "convergence.png")
say(f"results in {outdir}")
