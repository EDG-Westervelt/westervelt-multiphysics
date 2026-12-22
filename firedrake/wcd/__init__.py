"""Coupled Westervelt (EDG) + drug transport (SIPG with upwind convection) in Firedrake, 2D and 3D,
serial and parallel. A library of plain functions; the main scripts (disk2d.py, cube3d.py, mms.py) call
them from top to bottom.

    mesh          meshes (catheter disk, unit square, tagged cube, tagged Gmsh files), boundary ids, side rule
    materials     regime material, one-sided face values of c, alpha, beta, values inside a cell
    source        transducer boundary data (2D arc window, 3D disc window)
    edg           EDG acoustics: edg_setup, edg_refresh, edg_rhs (fused kernel), edg_rhs_reference (UFL), rk4_step
    fused         the fused C kernel of edg_rhs (internal)
    darcy         Darcy background velocity w0
    transport     traces, cd_setup, cd_stage_system (Radau IIA), stage solver, drug integrals; D(theta), radiation drifts
    heat          Pennes heat equation (temperature rise, source from v^2), Stokes-Einstein factor of D; one-way, or
                  two-way with materials.thermal coefficients and edg.edg_refresh
    manufactured  manufactured solutions (square, cube), error norms, least-squares rates
    io            HDF5 checkpoints, history CSV, params.txt, printing on rank 0
    plots         standard figures of a run (2D fields, 3D slices, the cube cut open, animations), MMS table and figure

DATA = $WESTERVELT_DATA/multiphysics (WESTERVELT_DATA defaults to ~/westervelt_firedrake_data, outside the
repository): meshes in DATA/meshes, the checkpoints of the runs of disk2d.py and cube3d.py in DATA/runs/<case>_<tag>/.
"""
import os
from pathlib import Path

DATA = Path(os.environ.get("WESTERVELT_DATA", Path.home() / "westervelt_firedrake_data")) / "multiphysics"
