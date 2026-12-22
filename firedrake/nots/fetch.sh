#!/bin/bash
# From the Mac, in firedrake/: bash nots/fetch.sh  : params, histories, figures of the brain runs and the job logs, no checkpoints.
set -euo pipefail
NETID=${NETID:-$USER}; GROUP=${GROUP:-your_group}          # your NOTS user name and project group
rsync -av --include='brain3d_*/***' --exclude='*' nots:/scratch/$NETID/westervelt/code/firedrake/results/demos/ results/demos/
rsync -av --include='brain-*.out' --include='plot-*.out' --include='plot3d-*.out' --exclude='*' nots:/projects/$GROUP/$NETID/westervelt/firedrake/ results/demos/logs/   # the job logs
