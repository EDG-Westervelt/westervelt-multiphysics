#!/bin/bash
# From the Mac, in the project folder (the parent of firedrake/): bash firedrake/nots/upload.sh
# Sends what nots/manifest.txt lists to $CODE on NOTS (over the ssh alias nots); about 145 MB.
set -euo pipefail
NETID=${NETID:-$USER}; GROUP=${GROUP:-your_group}          # your NOTS user name and project group
ssh nots "mkdir -p /projects/$GROUP/$NETID/westervelt"
rsync -av --files-from=firedrake/nots/manifest.txt ./ nots:/projects/$GROUP/$NETID/westervelt/
