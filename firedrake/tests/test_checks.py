"""The input checks that stop a configuration which would otherwise give a wrong result silently: the boundary
ids of edg_setup, the parameter blocks of the main scripts, and volumes without a physical group in a Gmsh file."""
import gmsh
import pytest
from conftest import run_script, script_copy
from firedrake import Constant, Mesh, UnitSquareMesh

from wcd.edg import edg_setup
from wcd.mesh import load_tagged_mesh


def gmsh_file(path, dim, tag_all):
    """dim 2: the unit square, sides 1-3 tagged, side 4 only if tag_all. dim 3: the unit cube with a ball inside,
    the outer faces tagged 7, the ball tagged only if tag_all (Mesh.SaveAll keeps its cells). Returns (path, cells)."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        if dim == 2:
            gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            gmsh.model.occ.synchronize()
            for k, (_, side) in enumerate(gmsh.model.getEntities(1)[:4 if tag_all else 3]):
                gmsh.model.addPhysicalGroup(1, [side], k + 1)
            gmsh.model.addPhysicalGroup(2, [1], 1)
        else:
            gmsh.model.occ.fragment([(3, gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1))],
                                    [(3, gmsh.model.occ.addSphere(0.5, 0.5, 0.5, 0.2))])
            gmsh.model.occ.synchronize()
            outer, ball = sorted((t for _, t in gmsh.model.getEntities(3)), key=lambda t: -gmsh.model.occ.getMass(3, t))
            faces = [t for _, t in gmsh.model.getBoundary([(3, outer)], oriented=False)
                     if abs(gmsh.model.occ.getMass(2, t) - 1) < 1e-9]
            gmsh.model.addPhysicalGroup(3, [outer], 1)
            gmsh.model.addPhysicalGroup(2, faces, 7)
            if tag_all:
                gmsh.model.addPhysicalGroup(3, [ball], 2)
            gmsh.option.setNumber("Mesh.SaveAll", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
        gmsh.model.mesh.generate(dim)
        gmsh.write(str(path))
        return str(path), sum(len(t) for t in gmsh.model.mesh.getElements(dim)[1])
    finally:
        gmsh.finalize()


def test_boundary_ids(tmp_path):
    """edg_setup refuses an exterior id missing from abc/walls, an id in both, and exterior facets without an id
    (each would silently change the boundary condition)."""
    setup = lambda mesh, abc, walls: edg_setup(mesh, 2, 1.0, 1e-9, 0.0, dict.fromkeys(abc), walls, Constant(0.0))
    square = UnitSquareMesh(2, 2, quadrilateral=True)
    setup(square, (1, 2), (3, 4))
    for abc, walls in (((1, 2), (3,)), ((1, 2), (2, 3, 4))):
        with pytest.raises(ValueError):
            setup(square, abc, walls)
    with pytest.raises(ValueError, match="untagged measure"):
        setup(Mesh(gmsh_file(tmp_path / "square.msh", 2, False)[0]), (1,), (2, 3))


def test_untagged_volume(tmp_path):
    """load_tagged_mesh with a facet map (the file is rewritten) refuses a Gmsh file with a volume that has cells
    but no physical group; with the volume tagged it keeps every cell."""
    with pytest.raises(ValueError, match="no physical group"):
        load_tagged_mesh(gmsh_file(tmp_path / "loose.msh", 3, False)[0], {7: 1}, require=(1,), outdir=tmp_path)
    path, cells = gmsh_file(tmp_path / "tagged.msh", 3, True)
    assert load_tagged_mesh(path, {7: 1}, require=(1,), outdir=tmp_path).num_cells() == cells


@pytest.mark.parametrize("script, params", [("disk2d.py", {"W0": '"Darcy"'}), ("mms.py", {"CASE": '"disk"'}),
                                            ("disk2d.py", {"LEVEL": "0", "T": "0.101"})])
def test_script_inputs(tmp_path, script, params):
    """A typo in W0 or CASE, or a T that SNAP does not divide, stops the script before it writes a result."""
    out = run_script(script_copy(script, tmp_path, **params), check=False)
    assert out.returncode != 0 and "AssertionError" in out.stderr, out.stderr[-2000:]
    assert not (tmp_path / "results").exists()
