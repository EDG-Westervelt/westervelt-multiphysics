"""Output with Firedrake's own parallel facilities.

Snapshots: one HDF5 CheckpointFile per run (the mesh once, then the named Functions with a time index k
and the time t); every rank writes its own part, and the file can be read back with any number of ranks
(in particular in serial for the figures). Checkpoint keeps the file open for a whole run or reader, which large
meshes need (its docstring has the cost). History: a CSV written by rank 0 from values the caller has
reduced over all ranks (gmax, gmin, assembled integrals). Parameters: params.txt, the parameter block of the
main script as written there plus the derived quantities of the run (params_write, params_read). A run does
not replace the output of an earlier run unless asked to (check_overwrite).
"""
import ast
import csv
import os
from pathlib import Path

import numpy as np
from firedrake import CheckpointFile
from mpi4py import MPI


def say(*args, comm=MPI.COMM_WORLD):
    """print on rank 0 only (flushed)."""
    if comm.rank == 0:
        print(*args, flush=True)


def gmax(comm, a):
    """max over all ranks of the owned array a."""
    a = np.asarray(a)
    return comm.allreduce(float(a.max()) if a.size else -np.inf, op=MPI.MAX)


def gmin(comm, a):
    """min over all ranks of the owned array a."""
    a = np.asarray(a)
    return comm.allreduce(float(a.min()) if a.size else np.inf, op=MPI.MIN)


def peak_memory(comm=MPI.COMM_WORLD):
    """(sum, max) over the ranks of the peak resident memory of each rank process so far, in GB (ru_maxrss: bytes
    on macOS, KiB on Linux)."""
    import resource
    import sys
    gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    return comm.allreduce(gb), comm.allreduce(gb, op=MPI.MAX)


def check_overwrite(paths, overwrite, comm=MPI.COMM_WORLD):
    """Raise FileExistsError on every rank if one of the paths exists (checked on rank 0) and overwrite is
    False: a run must not silently replace the results folder or the checkpoint of an earlier run."""
    found = comm.bcast([str(p) for p in paths if os.path.exists(p)] if comm.rank == 0 else None, root=0)
    if found and not overwrite:
        raise FileExistsError("an earlier run exists: " + ", ".join(found)
                              + "; change TAG or set OVERWRITE = True in the parameter block")


def checkpoint_create(path, mesh):
    """A new checkpoint file holding the mesh (collective)."""
    if mesh.comm.rank == 0:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mesh.comm.barrier()
    with CheckpointFile(str(path), "w", comm=mesh.comm) as f:
        f.save_mesh(mesh)


def checkpoint_write(path, fields, k, t):
    """Append the Functions `fields` (named; on the saved mesh) as time index k at time t (collective)."""
    comm = fields[0].function_space().mesh().comm
    with CheckpointFile(str(path), "a", comm=comm) as f:
        for fn in fields:
            f.save_function(fn, idx=k, timestepping_info={"time": float(t)})


def checkpoint_mesh(path, comm=MPI.COMM_WORLD):
    """The mesh of a checkpoint file (any number of ranks); pass it to checkpoint_read."""
    with CheckpointFile(str(path), "r", comm=comm) as f:
        return f.load_mesh()


def checkpoint_read(path, mesh, names, k):
    """({name: Function}, t) of time index k of a checkpoint file, on the mesh of checkpoint_mesh."""
    with CheckpointFile(str(path), "r", comm=mesh.comm) as f:
        out = {name: f.load_function(mesh, name, idx=k) for name in names}
        hist = f.get_timestepping_history(mesh, names[0])
    return out, float(np.asarray(hist["time"])[[int(i) for i in hist["index"]].index(k)])


def checkpoint_times(path, name, comm=MPI.COMM_WORLD):
    """(indices, times) stored for the Function `name`."""
    with CheckpointFile(str(path), "r", comm=comm) as f:
        hist = f.get_timestepping_history(f.load_mesh(), name)
    return [int(i) for i in hist["index"]], [float(x) for x in hist["time"]]


class Checkpoint:
    """A checkpoint file kept open for a whole run or a whole reader (collective). The functions above open the file
    at every call; on large meshes that costs: on brain_h15.msh (1.7M cells) at 384 ranks on NFS, the first save of the
    fields in an open CheckpointFile took 140 to 230 s, the next save in the same open file 13 s.

    Checkpoint(path, mesh) creates the file with the mesh; write(fields, k, t) saves the Functions as time index k at
    time t and flushes the file, so that a run that dies leaves the snapshots written so far readable; close() at the
    end. Checkpoint(path) opens a file read-only: mesh, times(name) and read(names, k) as checkpoint_mesh,
    checkpoint_times and checkpoint_read."""

    def __init__(self, path, mesh=None, comm=MPI.COMM_WORLD):
        self.path = str(path)
        if mesh is None:
            self.file = CheckpointFile(self.path, "r", comm=comm)
            self.mesh = self.file.load_mesh()
        else:
            if mesh.comm.rank == 0:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            mesh.comm.barrier()
            self.file, self.mesh = CheckpointFile(self.path, "w", comm=mesh.comm), mesh
            self.file.save_mesh(mesh)
            self.file.h5pyfile.flush()

    def write(self, fields, k, t):
        for fn in fields:
            self.file.save_function(fn, idx=k, timestepping_info={"time": float(t)})
        self.file.h5pyfile.flush()

    def times(self, name):
        hist = self.file.get_timestepping_history(self.mesh, name)
        return [int(i) for i in hist["index"]], [float(x) for x in hist["time"]]

    def read(self, names, k):
        out = {name: self.file.load_function(self.mesh, name, idx=k) for name in names}
        indices, times = self.times(names[0])
        return out, times[indices.index(k)]

    def close(self):
        self.file.close()


def history_write(path, rows, comm=MPI.COMM_WORLD):
    """The rows (dicts with the same keys) as a CSV file, written by rank 0."""
    if comm.rank == 0 and rows:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    comm.barrier()


def history_read(path):
    """The rows of a history CSV as a dict of float arrays."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def params_write(path, script, derived, comm=MPI.COMM_WORLD):
    """params.txt of a run, written by rank 0: the lines of the script from '# === parameters' to
    '# === end of parameters' as they stand there, then the derived quantities {name: value}."""
    if comm.rank == 0:
        lines = Path(script).read_text().splitlines()
        i = next(k for k, s in enumerate(lines) if s.startswith("# === parameters"))
        j = next(k for k, s in enumerate(lines) if s.startswith("# === end of parameters"))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(f"# {os.path.basename(script)}\n" + "\n".join(lines[i:j + 1]) + "\n# === derived\n")
            fh.write("".join(f"{k} = {v!r}\n" for k, v in derived.items()))
    comm.barrier()


def params_read(path):
    """{name: value} of the lines 'name = value  # comment' of a params.txt (values as Python literals where
    possible, else the text)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        name, eq, value = line.partition("=")
        if not eq or line.lstrip().startswith("#"):
            continue
        value = value.split("#")[0].strip()
        try:
            out[name.strip()] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[name.strip()] = value
    return out
