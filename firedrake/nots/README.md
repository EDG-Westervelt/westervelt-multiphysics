# The real-geometry demo on NOTS

What it shows: the forward solver of the coupled model (Westervelt, drug transport, one-way Pennes) on a real brain: grey and
white matter, a tumour, a catheter (Lambride et al. 2022). A transducer on the side of the brain focuses 100 kHz ultrasound
onto the tumour while the catheter infuses the drug. It claims no clinical numbers: the scales are chosen in the manner of
Careaga, Nikolic, Said-Houari (JNS 2025), not real two-scale time.

## Scales

The scales of Example 3 of JNS, on real geometry:

| | JNS | this run |
|---|---|---|
| frequency, length of the run | 100 kHz, 50 periods = 500 us | the same |
| acoustic coefficients | tissue (liver) | tissue (brain) |
| source amplitude | g0/k = 2.5 MPa | 2.5 MPa at the middle of the window |
| diffusion D0 | 5 m^2/s | 5 m^2/s in grey matter, tissue ratios elsewhere |
| background speed | 10 m/s, uniform | Darcy flow out of the tip, 10 m/s at the tumour surface |
| heat | real heat capacity, conductivity, perfusion; source without the factor 1/rho, zeta rho = 2086 times physical | the same |
| time step | 10 per period | 30 per period |

Not from JNS: the tip is Dirichlet C = 1 (JNS: an inflow flux); the D gain and the elimination have no counterpart there and are set
relative to these scales. w = w0 - k_w grad v, with k_w open (7e-6 s here, JNS 1.04e-3 s): the effect of the ultrasound is meant to
come from D. Nothing is averaged over a period.

The code runs in units with c about 1 (L0 = 0.1 m, C0 = 1550 m/s): in SI the EDG upwind parameters are about c times too large,
which shrank the RK4 step 1600 times on the brain mesh. brain3d.py converts; its parameter block and its output are SI.

## What goes up (133 MB; bash firedrake/nots/upload.sh from the project folder)

    /projects/<group>/<netid>/westervelt/            $CODE: kept, no job I/O
        firedrake/brain3d.py                     the run
        firedrake/plot_brain.py                  figures and summary of a run
        firedrake/cube3d.py disk2d.py mms.py plot_run.py    for the tests
        firedrake/wcd/*.py                       the solver
        firedrake/tests/{conftest,test_kernels,test_runs,test_checks,test_brain}.py
        firedrake/nots/
            README.md                            this file
            env.sh                               modules, paths, caches, MPI-IO locks
            install.sbatch                       Firedrake 2026.4.3 + PETSc 3.25.5, once
            firedrake-configure, constraints.txt the helper and the exact versions of the Mac
            check.sbatch                         T0
            brain.sbatch, case.py                a run with parameter lines changed
            plot.sbatch                          figures on a node
            plot3d.sbatch                        3D figures: plot_brain3d.py (grids), render_brain3d.py (pvbatch)
            rayleigh.py                          linear prediction of the beam
        geometry/brain_lambride2022/mesh/        brain_h8.msh (tests), brain_tip_in_tumour_tets.msh (h3), brain_h2.msh,
                                                 brain_h15.msh (the demo)
    /projects/<group>/<netid>/firedrake-2026.4.3/     $FD_ROOT: PETSc, venv (made by install.sbatch)
    /scratch/<netid>/westervelt/                   $WORK: job I/O, purged, no backup: code/ (copy of $CODE at each job), data/
                                                 (checkpoints), tmp/
    /tmp/<netid>-cache-<job>/                      PyOP2 and TSFC caches, on the local disk of each node (see env.sh): each job compiles anew

Not uploaded: results and the COMSOL sources. Back to the Mac (nots/fetch.sh): params.txt, history.csv,
probes.csv, figures, summary.txt. Checkpoints stay on scratch, which is purged after 14 days (CRC may delete earlier) and has no backup:
copy the ones to keep to /storage/hpc/work/<group>/<netid> (CRC's $WORK: 2 TB per group, no purge, no backup, login nodes only).

## Parameters

All values with their units are in the block at the top of brain3d.py; acoustic and thermal tissue values are literature
values (sources in the top-level README). GAIN_D, K_W and K_ELIM are choices with no measurement behind them.

After T2 set from summary.txt: V2_FOCUS (gamma follows it). It stays fixed for T3 to T6, so that the meshes are compared with
the same laws.

## What one forward run keeps

Fields in fields.h5: v, C, theta at every snapshot (126); w0; at the end v2mean (mean of v^2) and auc (int C dt), stored at index 0
with time T (a first save at index k makes parallel HDF5 allocate and zero k + 1 chunks). On brain_h15 that is
about 0.8 GB per snapshot, 100 GB in all (the control about a quarter). The file stays open for the whole run (wcd.io.Checkpoint) and is
flushed after each snapshot: a run that exited after 6 snapshots without closing it was read back whole (2026-11-07); a kill in the
middle of a write was not tested.

history.csv, every snapshot:
- drug amount: mass, mass_grey, mass_white, mass_tumour, mass_negative (the undershoot), inflow_sum, decay_sum, tip_inflow;
- coverage: V_c and Vt_c at c* = 0.01, 0.03, 0.1, 0.3 (brain, tumour);
- concentration: C_max, C_min, C_tumour_max, C_tumour_min, C_surface (mean on the brain surface);
- shape: x_mm, y_mm, z_mm (centroid), sx_mm, sy_mm, sz_mm (spreads: x beam axis, z catheter axis), rms_mm (about the tip);
- acoustics: p_max_MPa, p_pos_MPa, p_neg_MPa (peaks so far), energy_J, weight_min, D_gain_max;
- heat: theta_max and its place, theta_min, theta_grey, theta_white, theta_tumour, theta_tumour_max, Vth and Vth_tumour at 1, 5 K;
- solver: its, its_heat, secs.

probes.csv: pressure at the focus, by the tip, before and behind the focus, at every drug step.

summary.txt, derived: focus gain, peak of the beam and its distance from the focus, intensity at the peak and in the tumour, -6 dB volume
and the share of the tumour in it, mean D/D0 in the tumour, harmonics at each probe, steadiness, MI; budget gap, share of the drug in the
tumour, tumour exposure, equivalent radius of V(c*), time to 90 % of the tumour; with a control: V ratios, time to coverage, shift of
the centroid, spread ratio.

## Cost

Measured on the Mac (M4 Pro, 8 ranks, brain_tip_in_tumour_tets.msh, q = (3, 2), first period): acoustics 599 s, drug 145 s, heat 48 s
per period, 24 GB. Projected for brain_h15.msh (1.73M cells, 7 times as many; M = 84 acoustic steps per drug step, 126000 in all)
on 4 nodes, a NOTS core taken as 0.7 of an M4 core: 4 to 6 h; 10 h if the acoustics are bound by memory bandwidth. Not yet measured.

Measured on NOTS, brain_h15.msh, 4 nodes, 384 ranks (2026-11-07): setup up to the checkpoint 4.4 min; creating fields.h5 with the mesh
80 to 215 s; the first snapshot 40 s, then 10 to 19 s each (about 30 min for 126); memory 72 GB per node in the setup. Serial read
(the plot job): opening with the mesh 104 s, then about 4 s per snapshot. Reopening the file for each snapshot, as the first version
did, cost 140 to 230 s per snapshot. Fees: about 0.62 dollars per node-hour (billing 192 per node).

## Jobs

From $CODE/firedrake on NOTS, after install.sbatch. nots/check.sbatch is the optional test of an install. The runs (4 nodes; the control
starts 30 minutes later, so that a failure in the setup costs one run, and the figures follow):

    a=$(sbatch --parsable --job-name=h15on --nodes=4 --time=16:00:00 nots/brain.sbatch TAG=h15_on_heat MESH=brain_h15.msh)
    b=$(sbatch --parsable --job-name=h15off --nodes=4 --time=6:00:00 --dependency=after:$a+30 nots/brain.sbatch TAG=h15_off MESH=brain_h15.msh ULTRASOUND=False HEAT=False)
    sbatch --dependency=afterany:$a:$b nots/plot.sbatch h15_on_heat h15_off
    sbatch --dependency=afterany:$a:$b nots/plot3d.sbatch h15_on_heat h15_off
    sbatch nots/plot3d.sbatch h15_on_heat h15_off combo     # only combo3d (drug + ultrasound in one picture), from the grids already sampled

afterany, not afterok: on 2026-11-07 both runs ended FAILED 63:0 after their done line (rank 192 exited with PETSc code 63 at
shutdown, data intact), which left an afterok job pending for ever. Check the done line, not the exit code.

Look at summary.txt: budget gap about 1e-6, C in (-0.1, 1.1), focus gain near 3.7 to 3.9 (nots/rayleigh.py), peak of the beam near 11 mm from the
focus. A second mesh (brain_h2.msh) would show the mesh error; not run so far.

What this does not show: agreement with an experiment; a Rayleigh integral in a homogeneous medium is the only independent check of
the beam, and the budget only checks book-keeping. There is no restart: a run that dies is lost, its snapshots stay readable.

The log is brain-<job>.out in $CODE/firedrake (the copy under $WORK/code is made at the start and stays empty). The header line comes after
the checkpoint is created, about 10 minutes into the job. A run with no header after 30 minutes is stuck, not slow. An exception inside an
assembly hangs in frozen_halo.__exit__ (a collective) before the traceback prints. py-spy dump on the ranks shows where (tools in
$WORK/tools); ranks in nfs4_retry_setlk wait on an NFS file lock. On 2026-11-06 the hang was a Stale file handle from caches on /scratch
(now on /tmp); on 2026-11-07 the mesh went into fields.h5 at 80 kB/s because OMPIO locked the whole file for every operation (now range
locks, OMPI_MCA_fs_ufs_lock_algorithm=3 in env.sh).
