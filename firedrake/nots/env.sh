# The environment of every NOTS job and of an interactive shell there: source nots/env.sh
# (`module load` must not sit in a pipeline: that runs it in a subshell.)
module purge
module load GCC/14.2.0 OpenMPI/5.0.7 OpenBLAS/0.3.29 Python/3.13.1 CMake/3.31.3 Bison/3.8.2 flex/2.6.4 \
    git/2.49.0 make Autotools pkgconf/2.3.0 Perl UnZip      # the compute nodes have no git and few build tools of their own

export NETID=${NETID:-$USER}                          # your NOTS user name
export GROUP=${GROUP:-your_group}                     # your project group under /projects
export CODE=/projects/$GROUP/$NETID/westervelt          # the upload (nots/upload.sh); kept, no job I/O here
export FD_ROOT=/projects/$GROUP/$NETID/firedrake-2026.4.3  # PETSc 3.25.5 and the venv (nots/install.sbatch)
export WORK=/scratch/$NETID/westervelt                # job I/O: purged, no backup
export WESTERVELT_DATA=$WORK/data                     # checkpoints
export PETSC_DIR=$FD_ROOT/petsc PETSC_ARCH=arch-firedrake-default
# Caches on the local disk of each node: /scratch is NFS and PyOP2 compiles once per node, so with a shared cache the nodes replace
# each other's files. A read then fails with "Stale file handle" on some ranks, which hang in frozen_halo.__exit__ with no traceback.
export FD_CACHE=/tmp/$NETID-cache-${SLURM_JOB_ID:-shell}
export PYOP2_CACHE_DIR=$FD_CACHE/pyop2 FIREDRAKE_TSFC_KERNEL_CACHE_DIR=$FD_CACHE/tsfc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE                    # VAST scratch
# OMPIO locks the whole file for every MPI-IO operation on NFS, and NFSv4 polls a contended lock with a backoff up to 30 s: the
# mesh of brain_h15 went into fields.h5 at 80 kB/s. Range locks (3) remove the contention; no locks (1) broke H5Fclose.
export OMPI_MCA_fs_ufs_lock_algorithm=3
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
unset PETSC_OPTIONS
export LIBRARY_PATH=$FD_ROOT/lib:${LIBRARY_PATH:-}      # libmunge.so, for libtool links against OpenMPI (install.sbatch)
# the gmsh wheel needs libGLU, which the system lacks and no GCC 14 module has (only disk2d.py and the tests use gmsh)
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:/opt/apps/software/libGLU/9.0.3-GCCcore-13.3.0/lib:/opt/apps/software/libglvnd/1.7.0-GCCcore-13.3.0/lib
# OpenMPI 5.0.7 has PMIx 5, Slurm's plugin PMIx 3: if the first srun prints PMIX errors, uncomment this
# export PMIX_MCA_gds=hash
if [ -f "$FD_ROOT/venv/bin/activate" ]; then . "$FD_ROOT/venv/bin/activate"; fi

# code_to_scratch: the upload into $WORK/code, keeping results; jobs run there (the output path follows the script)
code_to_scratch() {
    mkdir -p "$WORK/code" "$WESTERVELT_DATA"
    rsync -a --exclude results "$CODE/" "$WORK/code/"
    export PYTHONPATH=$WORK/code/firedrake
    cd "$WORK/code/firedrake"
}
