#!/bin/bash
# T0: is the install right? From $CODE/firedrake: sbatch nots/check.sbatch
# Part 1: MPI through srun. Part 2: the test suite with the stored rows of macOS, its files on scratch (parallel HDF5 on
# VAST). If only the disk2d rows differ, compare the cell count of the Gmsh mesh with the Mac first: it is remade here.
#SBATCH --job-name=check
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --threads-per-core=1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=check-%j.out
source nots/env.sh          # before set -u: Lmod reads unset variables
set -uo pipefail
code_to_scratch
srun --mpi=pmix python -c "
from mpi4py import MPI; import h5py, petsc4py, firedrake
c = MPI.COMM_WORLD
print(c.rank, c.size, MPI.Get_library_version().split(',')[0], h5py.get_config().mpi, flush=True)" || exit 1
mkdir -p "$WORK/tmp"
WESTERVELT_MPIEXEC="srun --mpi=pmix --exact" python -m pytest tests/test_kernels.py tests/test_runs.py tests/test_checks.py \
    tests/test_feedback.py tests/test_brain.py -q --basetemp="$WORK/tmp/pytest-$SLURM_JOB_ID"
