#!/bin/bash
# 3D figures of a run, one task: plot_brain3d.py samples the checkpoints on grids (Firedrake, serial), render_brain3d.py
# draws them offscreen with pvbatch of the ParaView module (EGL, Mesa on the CPU), then the GIFs (Pillow of the venv).
# From $CODE/firedrake:  sbatch nots/plot3d.sbatch h15_on_heat [h15_off [combo]]    (combo: draw only combo3d again)
#SBATCH --job-name=plot3d
#SBATCH --partition=commons
#SBATCH --constraint=sapphirerapids
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --threads-per-core=1
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=plot3d-%j.out
source nots/env.sh          # before set -u: Lmod reads unset variables
set -euo pipefail
code_to_scratch
run=results/demos/brain3d_$1
ckpt=$(sed -n "s/^checkpoint = '\(.*\)'$/\1/p" "$run/params.txt")  # not through Python: PETSc prints its warnings on stdout
grid=$(dirname "$ckpt")/grid3d
if [ "$grid/grids.npz" -nt "$ckpt" ]; then              # sampled after the run: only draw again
    echo "grids of $(date -r "$grid/grids.npz") kept"
else
    python plot_brain3d.py "$run" ${2:+results/demos/brain3d_$2}
fi
flag=${3:+--combo-only}
if [ -n "$flag" ]; then                                 # no frames or figures of an earlier job can mix in
    rm -rf "$grid/frames/combo3d"; rm -f "$run"/combo3d.{gif,png}
else
    rm -rf "$grid/frames"; rm -f "$run"/{drug3d,beam3d,heat3d,combo3d}.{gif,png} "$run/beam_rms3d.png"
fi
rc=0
(   # ParaView brings its own toolchain and Python (numpy from its SciPy-bundle on PYTHONPATH): leave the venv first
    set +u
    deactivate
    unset PYTHONPATH DISPLAY
    module purge
    module load GCC/13.3.0 OpenMPI/5.0.3 ParaView/5.13.2
    export LP_NUM_THREADS=$SLURM_CPUS_PER_TASK          # Mesa llvmpipe threads
    srun --mpi=pmix -n 1 pvbatch --force-offscreen-rendering render_brain3d.py "$grid" "$run" $flag
) || rc=$?
if [ $rc -eq 0 ]; then
    python render_brain3d.py "$grid" "$run" --gif-only $flag  # Pillow of the venv (the ParaView Python has none)
else
    echo "pvbatch failed ($rc): the grids in $grid can be drawn elsewhere with render_brain3d.py"
fi
ls -la "$run"
exit $rc
