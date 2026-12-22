# Westervelt + drug transport + Pennes heat in Firedrake

Firedrake code for the coupled scheme: EDG for the Westervelt equation, SIPG with upwind convection for the drug
concentration, and SIPG for the Pennes heat equation. It runs in 2D and 3D, serially or with MPI. The code is
procedural, like MATLAB or Julia scripts. Each case has one main script with its parameters at the top. The library
`wcd/` contains only plain functions, and data passes between them as plain structs. `ARCHITECTURE.md` describes the
data flow.

## What is computed

Acoustics, with v = u_t and boundaries EXT (absorbing, carries the transducer data), WALL and TIP (rigid):

    (1 - 2 beta v) v_t - div(c^2 grad u + alpha grad v) = 0,    u_t = v.

Drug transport, with C = C_in on the catheter tip and zero total flux (w C - D grad C).n = 0 on WALL and EXT:

    C_t + div(w C - D grad C) + k_C C = f,    D = D0 (1 + gamma_D v^2),    w = w0 - k_w grad v.

The background velocity w0 is either uniform or the Darcy flow out of the tip (`wcd/darcy.py`).

Options, off by default (a zero coefficient or `HEAT = False` leaves them out of the forms):
- **Radiation-force drifts** (`wcd/transport.py`): `w -= k_r v grad u` (the absorption, or Eckart, radiation
  force as a local Darcy drift; its period mean is `(k_r/rho) I` along the energy flux; for a forward plane wave
  `-v grad u = (v^2/c) e`) and `w -= k_g v grad v` (the Gor'kov drift of drug carriers, either sign). Physical
  values in brain: `k_r = chi (K/mu) rho alpha omega^2/c^4`, about 2.5e-13 (grey matter) to 3.8e-12 (white
  matter) s^2/m^2, so negligible unless scaled up.
- **Heat** (`wcd/heat.py`): the Pennes equation for the temperature rise vartheta,

      rho_cp vartheta_t - div(kappa grad vartheta) + perf vartheta = Q,    Q = (rho alpha omega^2/c^4) v^2,

  instantaneous (no period mean; for a monochromatic plane wave its mean is 2 alpha_att I), SIPG in DG_{q_C},
  Radau IIA at the drug stage times (the stage matrix is fixed: assembled and preconditioned once), vartheta = 0 on
  the absorbing boundaries, insulated walls and tip. One-way by default: the temperature enters only the drug:
  D gets the factor D(theta)/D(theta_a) of Stokes-Einstein with the viscosity of water (about +2.3 %/K at 37 C).
- **Two-way coupling** (`FEEDBACK = True` in `disk2d.py`, `cube3d.py`, `brain3d.py`; needs the heat): c, alpha
  and beta follow the rise by `materials.thermal`, value (1 + slope vartheta), equal to the one-way material at
  vartheta = 0, in the acoustics and in the heat source. They read a copy `rise_ac` of the rise:
  `edg_setup(..., varying=(rise_ac,))` keeps one-sided face values (the restrictions of a continuous material, the
  trace data of a jumping one), and at the start of every drug step the script assigns `rise_ac = theta` and calls
  `edg_refresh(E)`, so the acoustics, the heat source and the drug traces of a step all use the rise at its start
  (lagged by one drug step). The RK4 step is the smaller one of the rises 0 and THETA_MAX
  (`rk4_dt(E, rise=rise_ac, rise_max=THETA_MAX)`); a run stops when the nodal rise exceeds THETA_MAX. With
  `FEEDBACK = False` the scripts pass the material unchanged and `varying = ()`, so the one-way code path runs;
  `tests/test_feedback.py` checks that the two-way path at rise 0 is the one-way scheme (2D and 3D) and at slope 0
  the one-way run (square) to round-off.

## Discretisation

- **Acoustics.** EDG with u_h in DG_{q_u} and v_h in DG_{q_u - 1}, the upwind flux, an absorbing boundary
  (sigma_ab = 0) and rigid walls with kappa = 1/2. Classical RK4 with step dt_a below the measured stability limit
  (`rk4_dt`: 60 Arnoldi steps on the linear EDG operator of the run's mesh and material). The right-hand side is
  evaluated by fused kernels: a hand-written loop over the interior faces and a C kernel per cell that does an
  element-local Chebyshev mass solve.
- **Drug.** SIPG + upwind in DG_{q_C}. D and w are evaluated on the acoustic traces. Material fields take
  one-sided values on faces. The penalty is local: eta_F = 10 q_C (q_C + 1) Dbar_F/h_F, where Dbar_F is the larger
  of the two cell values Dbar_K = max_K D0 (1 + gamma_D (max_K |v_h|)^2) g(max_K |vartheta_h|) (maxima over the
  nodes of the cell) at the stage state; the heat equation takes the larger one-sided kappa.
- **Time stepping of the drug and the heat.** Radau IIA with 2 stages and step dt = M dt_a. The stage times
  t_n + dt/3 and t_n + dt lie on the acoustic grid, so M is a multiple of 3 and no interpolation is needed.
- **Velocity gradient.** Let u_t be the u-part of the EDG right-hand side at the same acoustic state. It is defined
  per cell K by `(c^2 grad phi, grad u_t)_K = (c^2 grad phi, grad v_h)_K + sum_F <c^2 d_n phi, v* - v_h>_F` with
  `mean_K(u_t) = mean_K(v_h)`, and it has degree q_u. The drug uses grad(u_t) in the cell (`w_h = w0 - k_w grad(u_t)`),
  one-sided on interior faces, and as the tangential trace on the tip (so `w*.n = w0.n`). Each drug stage costs one
  extra EDG right-hand side; the construction keeps the convergence orders of C optimal.
- **Linear solver.** The drug and the heat equation use the same stage solver: GMRES(100) with right
  preconditioning, atol 0, at most 400 iterations, additive Schwarz with overlap 2 and ILU(0) on every subdomain
  (in serial ILU(0) of the whole matrix). The relative tolerance is `RTOL` in the demo scripts (1e-8) and 1e-12
  in `mms.py`. The drug's preconditioner is rebuilt at every step; the heat's matrix is fixed, so it is set up
  once. A failed solve raises.
- **Penalty and coercivity.** The analysis uses one global eta_F = eta0/h_F with eta0 >= C (d*)^2/d_* (d*, d_* the
  bounds of D). The code takes the local size of D on each face, so no bound of |v_h| or of the rise has to be
  guessed. Measured coercivity (inertia of the symmetric part): the smallest coercive factor in place of 10 is 1.7
  on the disk (level 3) and 3.6 on the cube (N = 8, tetrahedra), set by the mesh shape, not by D. Flat cells of the
  brain mesh get a larger penalty (`mesh.shape_factor`).

The acoustic interior penalty is `(c^2 lambda_u + alpha lambda_v)[[v_h]]`.

## Environment

Firedrake 2026.4.3 with PETSc 3.25.5 (HDF5), Open MPI; install Firedrake as described at
https://www.firedrakeproject.org/install.html, then

```bash
cd firedrake
source activate_firedrake.sh    # activates $FIREDRAKE_VENV (default ~/venv-firedrake), OMP_NUM_THREADS=1
```

Versions are in `INSTALLED_VERSIONS.txt` (the full package list of the cluster install in `nots/constraints.txt`).
Heavy data (meshes, checkpoints) go to `$WESTERVELT_DATA/multiphysics`, which defaults to
`~/westervelt_firedrake_data/multiphysics`, outside the repository. Every run writes its mesh anew (through a
temporary file and a rename), so several runs can start at the same time.

## How to run

To change a run, edit the parameter block at the top of the script (between `# === parameters` and
`# === end of parameters`). The scripts take no command-line options.

A run never silently replaces an earlier one. If `results/demos/<case>_<tag>/` (`results/mms/<tag>/` for `mms.py`)
or the checkpoint of the run already exists, the script stops at once with `FileExistsError`. Give an edited run its
own `TAG`, or set `OVERWRITE = True`. The stored runs in `results/demos/` and `results/mms/` count as earlier runs.

```bash
python disk2d.py                    # 2D catheter disk, level 3, q = (3, 2), T = 4 (16 periods)
python cube3d.py                    # 3D tagged unit cube, N = 8, q = (3, 2), T = 2, large diffusion
python mms.py                       # manufactured solution: square N = 15..25 (CASE = "cube": N = 2, 3, 4, 6)
mpiexec -n 4 python disk2d.py       # the same scripts on any number of MPI ranks
mpiexec -n 8 python cube3d.py
mpiexec -n 2 python mms.py
python plot_run.py results/demos/disk2d_us_on      # figures of a run (serial, also for a parallel run)
python plot_run.py results/demos/cube3d_N8_us_on
mpiexec -n 8 python brain3d.py      # the real brain (mesh in ../geometry/brain_lambride2022/mesh)
python plot_brain.py results/demos/brain3d_<TAG> results/demos/brain3d_<control TAG>
```

- `disk2d.py`, `cube3d.py`: `ULTRASOUND = True/False` (False sets the transducer amplitude to 0, the control
  run) and `W0 = "uniform"/"darcy"`. The run tag is built from them: `us_on`, `us_off`, `darcy_on`,
  `darcy_off` (3D: prefixed by `N8_`). The fields are in the HDF5 checkpoint, and `plot_run.py` makes the
  figures from it. `A_FLOOR` (0.9) is the smallest mass weight 1 - 2 beta v_h the step allows; the run stops if
  the weight drops below it.
- Options: `K_R`, `K_G` (the radiation-force drifts, default 0); `HEAT` with `RHO`, `RHO_CP`, `KAPPA_TH`, `PERF`;
  `FEEDBACK` (two-way coupling); `RTOL` (1e-8), the relative tolerance of the drug and heat stage solves.
- `cube3d.py`: `CONST_MATERIAL` (default None: `regime_material`), constants (c, alpha) instead of that material.
- `mms.py`: `CASE`, `Q_U, Q_C`, `NS`, `T`, `M`, `ALPHA` (small, default 1e-9), `K_W` (0 gives the control
  study without velocity coupling), `GAMMA_D`, `ETA_FAC`, `HEAT` (the manufactured heat equation and D(theta);
  errors errT, errTx), `K_R, K_G`.
- `brain3d.py`: the real-geometry demo; its scales, parameters and the cluster scripts are described in
  `nots/README.md`. The default mesh `brain_h15.msh` (1.73 M tetrahedra) is made by
  `../geometry/brain_lambride2022/scripts/remesh_brain.py`; `brain_h8.msh` and `brain_tip_in_tumour_tets.msh`
  are included.
- `paper_conv/conv2d.py`: the 2D convergence test of the fully coupled semi-discrete scheme (Westervelt, Pennes
  and drug with temperature-dependent coefficients), written directly from the equations without the `wcd`
  package; `paper_conv/rates.py` prints the errors and rates of its stored results.
- Wall times (local penalty, RTOL 1e-8): `disk2d.py` on 4 ranks 93-129 s; `cube3d.py` on 8 ranks 43-49 s; the
  N = 16 heat cube 1187 s on 8 ranks; the brain demo (1.73 M tetrahedra) 42 000 s on 384 ranks.

## Where results go

| what | where |
|---|---|
| parameters | `results/demos/<case>_<tag>/params.txt`: the script's parameter block word for word, then the derived values (ranks, cells, h, dt, M, dt_a, dofs, with HEAT perfusion_length and perfusion_time, checkpoint path) |
| history | `results/demos/<case>_<tag>/history.csv`, one row per snapshot: t, mass, tip_inflow, C_max, C_min, v_max, weight_min, D_max, (theta_max and its_heat with HEAT), its, secs. Rank 0 writes it from globally reduced values |
| fields | `$WESTERVELT_DATA/multiphysics/runs/<case>_<tag>/fields.h5`, a Firedrake `CheckpointFile` holding the mesh and u, v, C (and the rise theta with HEAT) at every snapshot. Every rank writes its own part, and the file can be read with any number of ranks |
| figures | `plot_run.py` writes into the run folder. 2D: `history.png`, `snapshots.png`, `animation.gif`. 3D: `history.png`, `snapshots_x.png`, `snapshots_z.png`, `animation_3d.gif`. A HEAT run adds a column with the rise and the hottest point of each time, labelled with its temperature |
| MMS | `results/mms/<tag>/`: `params.txt`, `errors.csv` (written after every mesh), `rates.md` (least-squares rates), `convergence.png` |
| validation | `results/validation/compare_mpi.py` (serial against 2 and 4 ranks; makes and runs its own copies of the scripts) |

Animations are not versioned; `plot_run.py` (2D, cube) and `plot_brain3d.py`, `render_brain3d.py` (brain, ParaView
`pvbatch`) make them again from the checkpoint.

## Tests

```bash
python -m pytest tests/test_kernels.py tests/test_runs.py tests/test_checks.py tests/test_feedback.py tests/test_brain.py   # about 10 min (some on 2 or 4 ranks)
```

One test for each thing that can break (helpers in `conftest.py`):
- `test_kernels.py`: what a run cannot check by itself. The fused kernel of `edg_rhs` against the UFL/Slate
  reference and `rk4_step` against RK4 written out (square MMS, disk with a DG0 tumour, cube with a DG0 ball;
  q_u = 3); u_t = v for polynomial states (2D, 3D); one-sided values of a jumping coefficient on faces (EDG
  face values and transport coefficients, 2D and 3D); the cell values Dbar_K of the drug penalty (set_bounds).
- `test_runs.py`: `disk2d.py` and `cube3d.py` (small copies, RTOL 1e-12) against stored history rows and on 2
  ranks against the serial run, the overwrite guard, `plot_run.py` on the 2-rank output, and `mms.py` rates on N = 8, 16; the
  heat equation switched on with a zero source against the stored row, and `mms.py` rates with heat and both
  radiation-force drifts on.
- `test_brain.py`: `brain3d.py` on the coarse brain mesh against a stored row and on 2 ranks, `plot_brain.py` with a control,
  the coupling once the beam has reached the drug, the SIPG penalty on flat cells (100 times the diffusion), the budget;
  `region_field`, `shape_factor`, `transducer_surface`, the permeability of `darcy_w0`.
- `test_checks.py`: the input checks (boundary ids in `edg_setup`, untagged volumes in `load_tagged_mesh`,
  W0, CASE and T in the scripts).
- `test_feedback.py`: the two-way switch. `edg_refresh` against a fresh setup and the UFL reference (square, cube);
  rise 0 against the one-way scheme (square, cube); `rk4_dt` over the rises; the sign guards of c and alpha; a
  coupled run on the square (slope 0 = one-way run, the feedback linear in the slopes).

## Results

- **MMS** (`results/mms/*`). Square, N = 15..25, least-squares rates:

  | (q_u, q_C) | errC | errCx | errCj | erru / errv |
  |---|---|---|---|---|
  | (2, 1) | 2.02 | 1.01 | 0.97 | 3.11 / 2.06 |
  | (3, 2) | 3.02 | 2.01 | 2.09 | 3.94 / 2.66 |
  | (4, 3) | 4.02 | 3.01 | 2.92 | 4.33 / 4.07 |

  Cube (pre-asymptotic, N = 2..6): (2, 1) errC 1.70, errCx 0.72, errCj 1.02; (3, 2) 2.73, 1.80, 1.92. With heat and
  both drifts (`results/mms/square_heat_rad_*`): theta 1.98 / 2.99 / 3.99 (L2), 1.00 / 2.00 / 3.00 (H1).
- **Fully coupled convergence test** (`paper_conv/`, square, N = 15..30, degrees q_u = q_v + 1 = q_theta = q_C):
  least-squares rates of the L2 errors of u, v, theta, C and of grad u, grad C, and the DG error of theta, are within
  0.08 of the optimal orders for (3, 2, 3, 3), (4, 3, 4, 4) and (5, 4, 5, 5), except the L2 error of u for (5, 4, 5, 5)
  (5.26 instead of 6), whose errors reach 1e-13 on the finest meshes.
- **Cross-check.** On the square MMS the code agrees with an independent Julia implementation of the scheme to
  absolute differences of at most 1.8e-14 (relative 3.4e-11 for (2, 1) and (3, 2)); the rates agree to 4 decimals.
- **Serial against MPI** (`results/validation/compare_mpi.txt`).
  - 2D: history to 4.1e-13, fields to 4.3e-13.
  - 3D: C to 3.4e-10, u and v to 1.4e-6. This is not round-off: the tetrahedral quadrature rules of degree 7
    and up are not symmetric under a permutation of the vertices, and the partition renumbers the vertices.
- **The coupled cube with heat** (`results/demos/cube3d_N16_us_on_heat`, with the controls `cube3d_N16_us_on` and
  `cube3d_N16_us_off`): all three equations (Westervelt, drug, Pennes). N = 16, T = 4, beta = 1, constant material
  (c = 1, alpha = 1e-6), D0 = 5e-3, gamma_D = 300, focus 0.25 below the tip, uniform w0 and K_W = 0.02.
  - Drug mass at T: 4.5569e-2 (`us_on_heat`), 4.5352e-2 (`us_on`), 3.6981e-2 (`us_off`): ultrasound +22.64 %, heat
    +0.479 %, both +23.22 %.
  - Rise: theta_max 1.35 at T, 1.44 at most.
- **Demos** (`disk2d_*`, `cube3d_N8_*`): ultrasound gain of the drug mass at T, disk uniform w0 +16.47 %, disk Darcy
  w0 +16.93 %, cube N = 8 +7.97 % (the cube at N = 8 is too coarse to resolve the effect reliably).
- **Real brain** (`results/demos/brain3d_h15_on_heat` against the control `brain3d_h15_off`; one-way coupling,
  `summary.txt`): 1.73 M tetrahedra, 384 ranks. Volume with C >= 0.1 at T: 16.5 cm^3 against 1.27 cm^3 without
  ultrasound (13 times); tumour covered at C >= 0.1: 100 % against 76 %; drug mass 2.2 times the control; peak rise
  18.8 K. The scales are those of Example 3 of Careaga, Nikolic, Said-Houari (JNS 2025), not clinical values
  (`nots/README.md`).

## Files

```
disk2d.py, cube3d.py, mms.py   main scripts (parameters -> mesh -> spaces -> forms -> time loop -> output)
brain3d.py, plot_brain.py      the real-geometry demo and its figures and summary
plot_brain3d.py, render_brain3d.py   3D figures and animations of a brain run (grids; ParaView pvbatch)
plot_run.py                    standard figures of one run (serial)
paper_conv/                    2D convergence test of the fully coupled scheme, its results and rates
nots/                          install, jobs and upload list for the Rice NOTS cluster (Slurm)
wcd/                           library of plain functions (one line per file in ARCHITECTURE.md)
tests/                         pytest suite
results/demos/                 params, histories, figures of the demos
results/mms/                   MMS tables (errors.csv, rates.md, convergence.png)
results/validation/            serial against MPI
activate_firedrake.sh, INSTALLED_VERSIONS.txt   environment
```
