# Ultrasound-enhanced drug delivery in the brain: a Westervelt–Pennes–transport solver

High-order discontinuous Galerkin solver, written in [Firedrake](https://www.firedrakeproject.org), for a coupled
multiphysics model of focused ultrasound and convection-enhanced drug delivery (CED). Three PDEs are solved together:
nonlinear acoustics, bioheat and drug transport. The solver runs in 2D and 3D, serially or with MPI. It has been run on a
real brain geometry with 1.7 million tetrahedra on 384 cores.

<p align="center">
  <img src="media/brain_drug_ultrasound.gif" width="100%" alt="Drug infusion in a brain without (left) and with (right) focused ultrasound">
</p>

*Real brain geometry (grey and white matter, a tumour, an infusion catheter). Gold: the drug iso-surface C = 0.1 as the
catheter infuses the drug. Left: infusion alone. Right: a 100 kHz transducer (green window) focuses ultrasound on the
tumour; the colours show the pressure on the plane through the beam axis. With ultrasound, the region with C ≥ 0.1 is
13 times larger at the end of the run and covers the whole tumour (76 % without).*

## The model

Acoustic potential $u$ (Westervelt equation), temperature rise $\vartheta$ (Pennes bioheat equation) and drug
concentration $C$ (convection–diffusion–reaction):

```math
(1 - 2\beta u_t)\,u_{tt} - \nabla\cdot\left(c^2 \nabla u + \alpha \nabla u_t\right) = 0,
```

```math
\rho c_p\,\vartheta_t - \nabla\cdot(\kappa\nabla\vartheta) + \mathrm{perf}\,\vartheta = \frac{\rho\,\alpha\,\omega^2}{c^4}\,u_t^2,
```

```math
C_t + \nabla\cdot(\mathbf{w}\,C - D\,\nabla C) + k_C\,C = 0,
```

with the drug diffusivity and velocity

```math
D = D_0\,(1 + \gamma_D u_t^2)\,g(\vartheta), \qquad \mathbf{w} = \mathbf{w}_0 - k_w \nabla u_t .
```

- **Ultrasound → drug:** the acoustic field raises the diffusivity $D$ and adds a drift to the velocity $\mathbf{w}$.
- **Ultrasound → heat:** absorbed acoustic energy is the heat source.
- **Heat → drug:** $D$ follows the temperature (Stokes–Einstein).
- **Heat → ultrasound (two-way coupling):** with `FEEDBACK = True`, the sound speed $c$, the diffusivity of sound
  $\alpha$ and the nonlinearity $\beta$ follow the temperature rise, refreshed at every drug step.
- $\mathbf{w}_0$ is uniform or the Darcy flow out of the catheter tip; the tip infuses the drug ($C = 1$).

## Numerical methods

- **Acoustics:** energy-based discontinuous Galerkin (EDG) method with upwind fluxes, absorbing and rigid
  boundaries, explicit RK4 with a time step set by the measured stability limit of the discrete operator, and
  hand-written fused C kernels for the right-hand side.
- **Heat and drug:** symmetric interior penalty DG (SIPG), upwind convection, a local penalty that follows the
  ultrasound-enhanced diffusivity, and 2-stage Radau IIA in time on the acoustic time grid.
- **Solvers:** GMRES with additive Schwarz / ILU(0) preconditioning (PETSc); MPI-parallel throughout, with parallel
  HDF5 checkpoints.
- **Verification:** manufactured solutions with optimal convergence orders in 2D (polynomial degrees up to 5), a
  cross-check against an independent Julia implementation (differences ≤ 1.8e-14), serial against MPI runs, and a
  pytest suite (fused kernels, the coupled runs, the two-way coupling, the brain run).

## Gallery

<p align="center">
  <img src="media/brain_heating.gif" width="70%" alt="Temperature rise in the brain">
</p>

*Ultrasound heating in the brain: surfaces of the temperature rise 1, 5 and 10 K; the cyan dot tracks the hottest point.*

<p align="center">
  <img src="media/cube_three_fields.gif" width="100%" alt="Acoustics, drug and temperature on a cube">
</p>

*All three equations on a cube cut open along the beam axis: acoustic velocity, drug concentration (contours C = 0.1
with and without ultrasound), their difference, and the temperature rise with its hottest point.*

<p align="center">
  <img src="media/disk_catheter.gif" width="70%" alt="2D catheter disk">
</p>

*2D catheter model: the focused acoustic field (left) and the drug concentration (right).*

## Real-brain run

| | |
|---|---|
| geometry | MRI-derived brain with a spherical tumour and a catheter (Lambride et al. 2022), re-meshed with Gmsh |
| mesh | 1.73 M tetrahedra; polynomial degree 3 for the acoustic potential, 2 for the drug and the temperature |
| run | 500 µs of physical time (50 periods at 100 kHz), 42 000 s on 384 cores (Rice NOTS cluster, Slurm) |
| result | region with C ≥ 0.1: 16.5 cm³ with ultrasound, 1.27 cm³ without; drug mass 2.2 times the control |

The run uses one-way coupling (temperature → drug). The two-way switch was added afterwards and is tested on the 2D
and 3D test problems. The scales of the run follow Example 3 of Careaga, Nikolić and Said-Houari (2025):
transport and heating are scaled up so that they act within 50 acoustic periods. The run shows what the solver does
on real geometry; its numbers are not clinical predictions. Details: [`firedrake/nots/README.md`](firedrake/nots/README.md).

## Repository layout

```
firedrake/                     the solver
  wcd/                         library of plain functions: EDG acoustics, transport, heat, Darcy flow, meshes, I/O
  disk2d.py, cube3d.py         2D and 3D demos (ultrasound on/off, heat, two-way coupling)
  brain3d.py                   the real-brain run; plot_brain*.py, render_brain3d.py make its figures
  mms.py, paper_conv/          convergence tests with manufactured solutions
  tests/                       pytest suite
  nots/                        Slurm scripts and install notes for the Rice NOTS cluster
  results/                     parameters, histories, figures and convergence tables of the stored runs
geometry/brain_lambride2022/   reader for the COMSOL brain model, Gmsh re-mesh, the coarse meshes
media/                         the animations above
```

## Quick start

Install Firedrake 2026.4.3 ([instructions](https://www.firedrakeproject.org/install.html)), then

```bash
cd firedrake
source activate_firedrake.sh            # set FIREDRAKE_VENV to your Firedrake virtual environment
python disk2d.py                        # 2D demo, a few minutes
mpiexec -n 4 python disk2d.py           # the same on 4 MPI ranks
python plot_run.py results/demos/disk2d_us_on
python -m pytest tests/test_kernels.py tests/test_runs.py tests/test_checks.py tests/test_feedback.py tests/test_brain.py
```

More in [`firedrake/README.md`](firedrake/README.md).

## Data and parameter sources

- **Brain geometry:** C. Lambride, V. Vavourakis, T. Stylianopoulos, *Convection-Enhanced Delivery In Silico Study
  for Brain Cancer Treatment*, Front. Bioeng. Biotechnol. 10 (2022) 867552. COMSOL models on Figshare
  ([10.6084/m9.figshare.19425656](https://doi.org/10.6084/m9.figshare.19425656.v1)), CC BY 4.0. The re-meshed files in
  `geometry/brain_lambride2022/mesh/` are derived from them; the source models are not included.
- **Tissue parameters:** Zhan, Rodriguez y Baena, Dini (2019) and Zhan, Wang (2018) (drug boundary conditions and
  elimination); Lambride et al. (2022) (hydraulic conductivity); Fernandes et al. (2025) (B/A, sound speed,
  attenuation); Strowitzki et al. (2007) (white-matter attenuation); Zhang et al. (2014) and Waqar et al. (2021)
  (perfusion of grey and white matter, glioblastoma); Varatharaj et al. (2019) (elimination in healthy tissue);
  Syková, Nicholson (2008) (diffusion ratios); the IT'IS tissue database (density, heat capacity, conductivity).
- **Scales of the demo:** Careaga, Nikolić, Said-Houari, J. Nonlinear Sci. (2025), Example 3.

## Author

Yiwei Wang, Department of Computational Applied Mathematics and Operations Research, Rice University.
A manuscript with the error analysis of the scheme is in preparation.

## License

The code is released under the MIT License (`LICENSE`). The brain meshes in `geometry/brain_lambride2022/mesh/` are
derived from the CC BY 4.0 models of Lambride et al. (2022) and keep that license.
