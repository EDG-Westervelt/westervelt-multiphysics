# Architecture

The design is a functional core with an imperative shell. `wcd/` holds plain functions, each doing one
thing and returning its result. The main scripts call these functions from top to bottom and own the time
loop. There are no classes with methods. Data passes as `types.SimpleNamespace` structs (like a MATLAB
struct) and as NumPy arrays of the dofs owned by the rank.

State is held only in the structs that the script owns and passes in; some library functions update them
in place, and their docstrings say so:
- `edg_rhs(E, U, V, t)` writes `U`, `V`, `t` into the work Functions `E.u`, `E.v` and the data time `E.t`
  (the forms are built on them) and returns new arrays;
- `set_stage(E, s, U, V, t)` fills the stage struct `s` (u, v, u_t, t), on which the stage forms are built;
- `heat.set_theta(stages, theta, Y, dt)` writes the stage temperatures `s.theta` (inputs of the drug forms);
- `set_bounds(CD, s)` writes the cell bounds `s.vmax`, `s.thmax`, `s.Dbar` (the drug penalty; `cd_solver` calls it);
- `edg_refresh(E)` (two-way coupling) rewrites `E.fv.data` and the coefficient data of the fused kernel (quadrature
  values, face data, element inverses) from the current values of the Functions in `E.varying`; the scripts call it
  at the start of every drug step after assigning the acoustic copy of the rise;
- `rk4_dt(E, rise=..., rise_max=...)` assigns the rise temporarily and restores it;
- `solve_stage(S)` keeps the last stage solution in `S.Y`, the initial guess of the next solve (replaced by
  zero when `||b - J Y|| > ||b||`), appends the iteration count to `S.its`, and
  returns new arrays. With `S.fixed` (the heat equation) it assembles J and sets up the preconditioner only on
  the first call (`S.ready`): the coefficients of a fixed system must not change in time. `S.update` (if set) is
  called first: the drug's `cd_solver` uses it to recompute the cell bounds of D behind the penalty.

There are no caches apart from the preconditioner of a fixed stage system and the coefficient data of the fused
kernel (read at setup; with varying coefficients refreshed by `edg_refresh`), and no module-level variables that
change: `STAGE_SOLVER` and `heat.HEAT_SOLVER` (the same solver options) are read-only, `ETA_FAC` is the penalty
factor, and the meshes are written anew by every run.

## Data flow

```
parameters (top of the script)
  -> mesh        disk_mesh(level) | square_mesh(N) | cube_mesh(N) | load_tagged_mesh(path)       wcd/mesh.py
  -> material    regime_material(mesh) -> (c, alpha) | mms_problem(mesh, ...) -> P              wcd/materials.py, wcd/manufactured.py
  -> EDG         E = edg_setup(mesh, q_u, c, alpha, beta, abc, walls, t[, varying=(theta,)])    wcd/edg.py (+ wcd/fused.py)
                 (u_t, v_t) = edg_rhs(E, U, V, t)           fused C kernel
                 (U, V) = rk4_step(E, U, V, t, dt_a)
  -> traces      s = stage_state(E[, H.X]);  set_stage(E, s, U, V, t)   u, v, u_t = edg_rhs(...)[0] at the stage   wcd/transport.py
                 s.tr = traces(E, u, v, u_t, theta): v, grad(u_t), grad(u) in the cell, v* and one-sided grad(u_t),
                 grad(u) on faces, tip traces; the stage temperature rise s.theta (with heat); s.Dbar (DG0, the
                 cell bound of D, set_bounds) -> the penalty
  -> heat        H = heat_setup(E, q, rho_cp, kappa, perf, q_fac, dirichlet_ids)  (optional)    wcd/heat.py
                 SH = heat_solver(H, theta, dt, stages, rtol)    stage_solver with J fixed: assembled, preconditioned once
                 Yh = solve_stage(SH);  set_theta(stages, theta, Yh, dt);  theta = radau_update(theta, Yh, dt)
                 two-way (FEEDBACK): c, alpha, beta = thermal(value, slope, theta); edg_refresh(E) after the update
  -> drug        CD = cd_setup(E, q_C, D0, w0, gamma_D, k_w, k_C, tip_ids, C_in, f, d_theta, k_r, k_g)
                 S = cd_solver(CD, C, dt, stages, rtol)    cd_stage_system (Radau IIA forms in Y = (Y_1, Y_2)) +
                     stage_solver, with set_bounds of both stages before every solve
                 Y = solve_stage(S);  C = radau_update(C, Y, dt)
  -> time loop   in the script: RK4 to t_n + dt/3 -> set_stage(stage 1) -> RK4 to t_n + dt -> set_stage(stage 2)
                 -> (heat stages) -> solve_stage -> radau_update; every SNAP: checkpoint_write, history row
  -> io/plots    checkpoint_* (HDF5, every rank), history_write (rank 0), params_write; plot_run.py (serial)
```

The forms are built once, before the loop, on the stage storage `stages[i]`. Each step fills these
Functions and reassembles. All time dependence of the acoustic data goes through the Constant `t` that
`edg_rhs` assigns. The drug data take the stage time `s.t`.

## Files

| file | contents |
|---|---|
| `disk2d.py` | 2D catheter disk: transducer on the arc, drug from the tip (uniform or Darcy w0, ultrasound on/off) |
| `cube3d.py` | 3D tagged unit cube, the large-diffusion example (disc transducer on z = 0, tip on z = 1) |
| `mms.py` | manufactured solution on the square (N = 15..25) or the cube; errors, least-squares rates |
| `brain3d.py`, `plot_brain.py` | the real-geometry demo in SI parameters and code units (c about 1), its figures and summary; `nots/README.md` |
| `plot_run.py` | `python plot_run.py <run folder>`: history, snapshots, animation from the checkpoint (serial), with the rise for a HEAT run |
| `wcd/__init__.py` | package map and `DATA` (= `$WESTERVELT_DATA/multiphysics`) |
| `wcd/mesh.py` | catheter disk (Gmsh), square and cube (own Gmsh 2.2 writer), all written anew on every call; tagged/brain loader; ids EXT 1, WALL 2, TIP 3, SRC 4; side rule; facet size h_F; mesh_sizes, num_cells |
| `wcd/materials.py` | regime material, `as_coefficient`, `thermal` (a coefficient of the rise, two-way coupling), quadrature-point functions, one-sided face values (FACE_SHIFT 2^-40; 3D node rule) |
| `wcd/source.py` | `smooth_step`, `transducer_2d` (arc window), `transducer_3d` (disc window), focusing delays |
| `wcd/edg.py` | `edg_setup`, `edg_refresh` (coefficients read again after a change of the rise), `edg_rhs` (fused), `edg_rhs_reference` (UFL + Slate, for tests), `rk4_step`, `rk4_dt` and `spectral_radius` (measured RK4 step of the scripts; two-way: over the rises 0 and THETA_MAX), `acoustic_dt` (a-priori step of `mms.py`), `interior_vstar`, `wall_rho` |
| `wcd/fused.py` | the fused kernel of `edg_rhs`: cell form, exterior facet form, hand-written interior facet kernel (face data read at setup, and again by `fused_refresh`), cell kernel with the Chebyshev element mass solve; element inverses in C (internal) |
| `wcd/darcy.py` | `darcy_w0`: Darcy background velocity (RT_k mixed method), 2D and 3D |
| `wcd/transport.py` | `stage_state`, `set_stage`, `traces`, `cell_max`, `set_bounds`; `cd_setup`, `penalty`, `bilinear`, `load`; `cd_stage_system`, `stage_solver`, `solve_stage`, `cd_solver`, `radau_update`; `drug_mass`, `tip_outflux`; the optional D(theta) and radiation-force drifts |
| `wcd/heat.py` | Pennes equation for the temperature rise: `heat_setup`, `bilinear`, `load`, `heat_stage_system`, `heat_solver` (the drug's GMRES + ASM/ILU(0), set up once), `set_theta`; `heat_factor` (rho alpha omega^2/c^4), `stokes_einstein` (the temperature factor of D) |
| `wcd/manufactured.py` | `mms_problem` (square or cube), `mms_time_steps`, `acoustic_errors`, `c_errors`, `ls_rate` |
| `wcd/io.py` | `say`, `gmax`, `gmin`; `check_overwrite` (a run never silently replaces an earlier one); `checkpoint_create/write/mesh/read/times`; `history_write/read`; `params_write/read` |
| `wcd/plots.py` | samplers (2D refined cells, 3D slices, cut-open cube), `hot_mark` (hottest point of the rise), `snapshots_figure`, `history_figure`, `animation`, `animation_3d`, `mms_table`, `mms_figure` |
| `tests/` | pytest suite: `test_kernels.py`, `test_runs.py`, `test_checks.py`, `test_feedback.py` (two-way switch), helpers in `conftest.py` |
| `results/` | `demos/<case>_<tag>/` (disk2d.py, cube3d.py), `mms/<tag>/` (mms.py), `validation/`: `compare_mpi.py` (serial against MPI) |

## Structs

- **E** (`edg_setup`), the acoustic problem:
  - `mesh`, `q_u`, `q_v`, `d_std`, `d_hi` (quadrature degrees), `t` (data time), `abc` {id: data}, `walls`, `mms`;
  - spaces `Vu`, `Vv`, `W` and the work Functions `u`, `v`;
  - coefficients `c`, `c2`, `alpha`, `beta`; flux constants `theta`, `tau`, `lam_u`, `lam_v` (all 1, upwind);
    boundary constants `gamma`, `eta`, `kb`, `kappa`;
  - `n`, `one` (side rule), `fv` (face values: `one_sided`, `data`);
  - forms `L_v`, `L_u`, `Lv_terms`, `Lu_terms`, `a_mass`, `a_u`, `v_star`, `F_star`, `face_check`, `force_parts`;
  - `fused`, the kernel data. Its outputs are the Functions `ut`, `vt`; its other fields are internal.
- **s** (`stage_state`), one acoustic stage: Functions `u`, `v`, `ut` (= u_t), Constant `t`, `theta` (the stage
  temperature rise, a Function of the heat space, or None), the DG0 Functions `vmax`, `thmax`, `Dbar` (set_bounds),
  and `tr`, the traces built on them.
- **tr** (`traces`): `v`, `theta`, `Dbar`, `grad_cell` = grad(u_t), `grad_u` = grad(u), `v_star`, `grad_star` and
  `grad_u_star` {'+', '-'} (one-sided), `tip` {id: (v*, natural traces of grad(u_t) and of grad(u))}.
- **H** (`heat_setup`): `mesh`, `q`, `X` = DG_q; `rho_cp`, `kappa`, `perf`, `q_fac`, `pen` (= eta_fac q (q + 1)),
  `dirichlet_ids`, `g_D`, `f`, `flux_data`; penalties `eta` (Dirichlet faces), `eta_int` (from the larger one-sided kappa); quadrature degrees `degree`, `load_degree`; `n`.
- **CD** (`cd_setup`), the drug problem:
  - `E`, `mesh`, `q_C`, `X` = DG_{q_C};
  - data `D0`, `w0`, `gamma_D`, `k_w`, `k_C`, `tip_ids`, `C_in`, `f`, `flux_data`; options `d_theta` (the
    factor of D in the rise, or None), `k_r`, `k_g` (None when left out);
  - quadrature degrees `degree`, `load_degree`, `tip_degree`;
  - penalty factor `pen` = eta_fac q_C (q_C + 1) and `D0bar` (DG0, the cell maximum of |D0|), so that
    `penalty(CD, tr)` = pen max(Dbar+, Dbar-)/h_F on interior faces, pen Dbar/h_F on the tip; theta weights
    `om_p`, `om_m`; and `n`.
- **co** (`coefficients(CD, tr)`): `D`, `w` in the cell; `D_face` {'+', '-'} and `w_face` on interior faces; `tip` {id: (D*, w*)}.
- **S** (`stage_solver`): `Y` (stage unknowns, a mixed Function: the last solution and the next initial guess),
  `J`, `b`, `ksp`, `its` (iterations per solve), the assemblers `asm_J`, `asm_b`, the residual work vector `r`,
  `fixed`, `ready` (a fixed J is assembled and its preconditioner set up only once) and `update` (called before
  every solve, or None).
- **P** (`mms_problem`): acoustic data `c`, `alpha`, `beta`, `abc`, `walls`, `mms`, `omega`, `Phi`; drug data
  `D0`, `w0`, `gamma_D`, `k_w`, `k_C`, `k_r`, `k_g`, `d_theta`, `eta0` (the fixed weight of errCj), `tip_ids`, `C_in`, `f`, `flux_data`; the heat
  data `heat` (None without heat); and `C_exact(t)`, `theta_exact(t)`.
- **Sm** (`field_sampler`, `cutaway_sampler`): `dim`, and then either the 2D `plotter`/`tri`, or the 3D
  `pe` (PointEvaluator) with `shape`, `extent`, `labels` (slice) or `quads`, `light` (cut-open cube).

## Parallel

Every function works on any number of ranks. Arrays such as `U`, `V`, `C.dat.data` are the owned dofs of
the rank. Global numbers come from `gmax`, `gmin` and assembled integrals. Checkpoints are written
collectively, with every rank writing its own part, and can be read with any number of ranks. The history
CSV, `params.txt` and printed lines come from rank 0. `check_overwrite` looks for an earlier run on rank 0
and raises on every rank. Meshes are written by rank 0 (to a temporary file, then renamed, so runs started at
the same time never read a partial file) and then read by all ranks.
