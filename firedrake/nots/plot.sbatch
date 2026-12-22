#!/bin/bash
# Figures and summary of a run, one rank. From $CODE/firedrake: sbatch nots/plot.sbatch h15_on_heat [h15_off]
#SBATCH --job-name=plot
#SBATCH --partition=commons
#SBATCH --constraint=sapphirerapids
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=plot-%j.out
source nots/env.sh          # before set -u: Lmod reads unset variables
set -euo pipefail
code_to_scratch
python plot_brain.py results/demos/brain3d_$1 ${2:+results/demos/brain3d_$2}
