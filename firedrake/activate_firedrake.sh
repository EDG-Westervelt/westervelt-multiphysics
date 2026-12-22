# Activate the Python environment of this project (bash or zsh):
#     source activate_firedrake.sh
# FIREDRAKE_VENV is the virtual environment made by the Firedrake installer (default ~/venv-firedrake).
. "${FIREDRAKE_VENV:-$HOME/venv-firedrake}/bin/activate"
export OMP_NUM_THREADS=1
