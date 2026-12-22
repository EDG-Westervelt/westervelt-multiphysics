#!/bin/bash
# Firedrake 2026.4.3 with its PETSc 3.25.5 into $FD_ROOT, once. From $CODE/firedrake: sbatch nots/install.sbatch
# (the PyOP2 kernels of wcd/fused.py need this version; compiled with -march=native on a Sapphire Rapids node.)
# Needs internet on the node (PETSc downloads its packages, pip): the net test of nots/README.md comes first. Without it
# fetch by hand on the login node (git clone; ./configure --with-packages-download-dir=DIR; pip download) and build here;
# never compile on the login node, it is Cascade Lake.
#SBATCH --job-name=fd-install
#SBATCH --partition=commons
#SBATCH --constraint=sapphirerapids
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --threads-per-core=1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=install-%j.out
source nots/env.sh          # before set -u: Lmod reads unset variables
set -euo pipefail
mkdir -p "$FD_ROOT/lib"
ln -sf /usr/lib64/libmunge.so.2 "$FD_ROOT/lib/libmunge.so"   # the nodes have the library but no libmunge.so to link with
cp nots/firedrake-configure nots/constraints.txt "$FD_ROOT/"
cd "$FD_ROOT"
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
pip install --upgrade pip
CONF="python3 firedrake-configure --no-package-manager"
[ -d petsc ] || git clone --depth 1 --branch "$($CONF --show-petsc-version)" https://gitlab.com/petsc/petsc.git petsc
# without NetCDF: it only serves Exodus meshes, and libtool in PnetCDF's configure follows OpenMPI's .la files to libraries
# that the nodes have without their link names (-lmunge, -lzstd)
OPTS=$($CONF --show-petsc-configure-options | sed -e 's/--download-pnetcdf//' -e 's/--download-netcdf//')
(cd petsc && eval "./configure --with-make-np=32 --with-mpiexec='srun --mpi=pmix' $OPTS" && make PETSC_DIR="$PWD" PETSC_ARCH=$PETSC_ARCH all)
export $($CONF --show-env | sed "s#=$PWD#=$FD_ROOT#g")
pip install --no-binary h5py,mpi4py 'firedrake[check]==2026.4.3' matplotlib pillow pytest gmsh -c constraints.txt
python -c "import gmsh" || echo GMSH_IMPORT_FAILED
firedrake-check --mpiexec "srun --mpi=pmix -n"
pip freeze > freeze.txt
echo INSTALL_DONE
