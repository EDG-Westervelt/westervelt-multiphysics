#!/bin/bash
# One run of brain3d.py. From $CODE/firedrake, parameter lines as arguments (nots/case.py):
#     sbatch --nodes=2 --time=12:00:00 nots/brain.sbatch TAG=h15_on_heat MESH=brain_h15.msh
#SBATCH --job-name=brain
#SBATCH --partition=commons
#SBATCH --constraint=sapphirerapids
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=96
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=brain-%j.out
source nots/env.sh          # before set -u: Lmod reads unset variables
set -euo pipefail
code_to_scratch
script=$(python nots/case.py "$@")
srun --mpi=pmix python "$script"
