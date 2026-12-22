"""Shared helpers of the tests (plain functions). Run: source activate_firedrake.sh; python -m pytest
tests/test_kernels.py tests/test_runs.py tests/test_checks.py tests/test_feedback.py tests/test_brain.py (some on 2 MPI
ranks). The
script tests run copies of the scripts with some parameter lines changed (script_copy) in a temporary folder with
its own WESTERVELT_DATA (run_script)."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def pytest_configure(config):
    # NumPy 2.5 deprecates setting the shape of an array, which PyOP2 does on every data access
    config.addinivalue_line("filterwarnings", "ignore:Setting the shape on a NumPy array:DeprecationWarning")


def rel_diff(a, b):
    """max |a - b| / max |b| (the absolute difference if b is zero)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d, s = float(np.abs(a - b).max()), float(np.abs(b).max())
    return d / s if s > 0 else d


def script_copy(name, folder, **params):
    """A copy of the script `name` in `folder` with the lines `NAME = ...` replaced by `NAME = value` (value:
    Python source; a key may name several targets, e.g. "Q_U, Q_C")."""
    text = (REPO / name).read_text()
    for key, value in params.items():
        text, count = re.subn(rf"^{re.escape(key)} = .*$", f"{key} = {value}", text, count=1, flags=re.M)
        assert count == 1, f"parameter line '{key} = ...' not found in {name}"
    Path(folder).mkdir(parents=True, exist_ok=True)
    path = Path(folder) / name
    path.write_text(text)
    return path


def run_script(path, ranks=1, args=(), check=True):
    """Run a script copy (serially or with mpiexec -n ranks) in its folder, with the repository on PYTHONPATH and
    WESTERVELT_DATA = <folder>/data; returns the CompletedProcess (check: fail the test on a nonzero exit)."""
    path = Path(path)
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1", WESTERVELT_DATA=str(path.parent / "data"))
    cmd = [sys.executable, str(path), *map(str, args)]
    if ranks > 1:                                         # WESTERVELT_MPIEXEC: the launcher of a cluster (nots/check.sbatch)
        launcher = os.environ.get("WESTERVELT_MPIEXEC") or shutil.which("mpiexec") or "/opt/homebrew/bin/mpiexec"
        cmd = launcher.split() + ["-n", str(ranks)] + cmd
    out = subprocess.run(cmd, cwd=path.parent, env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0 or not check, f"{' '.join(cmd)} failed:\n{out.stdout[-3000:]}\n{out.stderr[-3000:]}"
    return out
