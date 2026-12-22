# COMSOL brain + catheter model of Lambride et al. (2022), read without COMSOL

Source: C. Lambride, V. Vavourakis, T. Stylianopoulos, "Convection-Enhanced Delivery In Silico Study for Brain
Cancer Treatment", Front. Bioeng. Biotechnol. 10 (2022) 867552, https://doi.org/10.3389/fbioe.2022.867552.
Dataset author: Vasileios Vavourakis (2022). License: Creative Commons Attribution 4.0 International. The model
uses MRI-derived healthy brain anatomy with an added spherical tumour and catheter; it is not the Zhan (2018)
patient-specific geometry and contains no ultrasound model.

The usable output is `mesh/brain_tip_in_tumour_tets.msh`, the default of `load_brain_mesh` in
`firedrake/wcd/mesh.py` (BRAIN_MESH). Together with the finer `mesh/brain_h15.msh` it is used by `firedrake/brain3d.py`.

## Contents

| path | what |
|---|---|
| `source/fig19425656_tip_in_tumour.mph` (not in this repository: download it) | Figshare 19425656, https://doi.org/10.6084/m9.figshare.19425656.v1 (direct: https://ndownloader.figshare.com/files/34515179), labelled "Catheter tip outside tumour" but the tip is 2.5 mm INSIDE the tumour (see below). 14313288 bytes, md5 3e28717ba609c4eeb9996fa703ebc614 (matches Figshare). The paper's baseline and the source of the re-mesh |
| `source/fig19425656_tip_in_tumour_comsol_mesh.npz` (not in this repository) | its COMSOL mesh read by `scripts/read_mphbin.py` (points in metres; per element type the elements, the geometric entity index and, for triangles, the up/down domains) |
| `source/fig19425653_tip_above_tumour.mph` (not in this repository: download it) | Figshare 19425653, https://doi.org/10.6084/m9.figshare.19425653.v1 (direct: https://ndownloader.figshare.com/files/34515176), labelled "Catheter tip inside tumour" but the tip is 1 mm ABOVE the tumour. 13306710 bytes, md5 96218e28a7100b535e5f3b7d915f55aa (matches Figshare). First retrieved 2026-09-23 |
| `source/fig19425653_tip_above_tumour_comsol_mesh.npz` (not in this repository) | its COMSOL mesh |
| `mesh/brain_tip_in_tumour_tets.msh` | tetrahedral re-mesh of the tip-in-tumour tissue for Firedrake (last sections); run summary `mesh/remesh_brain.txt`, Firedrake check `mesh/check_brain_mesh.txt` |
| `mesh/brain_h8.msh` | the same model, coarse, for the tests; `brain_h2.msh` and `brain_h15.msh` (39 and 85 MB, not in this repository) are made by `scripts/remesh_brain.py` with the arguments in the section "Meshes of the NOTS demo"; run summary `mesh/remesh_demo.txt` |
| `scripts/` | `read_mphbin.py` (the reader; the byte layout is in its docstring), `domains.py` (volumes and boundaries), `compare_tips.py` (label check), `remesh_brain.py`, `check_brain_mesh.py`, `render_tets.py`, `render_brain_translucent.py`, `export_surfaces_mat.py` |
| `figures/` | `compare_catheter_tips.png`, `brain_tets_cutaway.png`, `brain_tets_zoom.png`, `brain_translucent_3d.png` |

The `.mph` files are zip archives (COMSOL 5.6.0.401; physics Brinkman + Transport of Diluted Species;
`dmodel.xml` model history, `geometry1/2.mphbin`, `mesh1.mphbin`, tiny `solution*.mphbin` = no stored solution).
They were not opened or run in COMSOL.

Reading a file (any Python with NumPy; `-I` because the data is downloaded):

    unzip -o source/fig19425656_tip_in_tumour.mph mesh1.mphbin -d /tmp/brain19425656
    python -I scripts/read_mphbin.py /tmp/brain19425656/mesh1.mphbin source/fig19425656_tip_in_tumour_comsol_mesh.npz

## What the mesh contains

File 19425653 (tip above the tumour): 13870 vertices; 61354 volume elements (52770 tetrahedra, 8482 prisms,
40 hexahedra, 62 pyramids: boundary layers around the tumour and the catheter); 6365 boundary triangles in 25
boundaries; 42 edges; 24 vertices. The paper quotes 88,530 elements; that is the mesh of the other file.

| domain | volume | meaning |
|---|---|---|
| 1 | 615.9 cm^3 | gray matter (outer shell) |
| 2 | 759.6 cm^3 | white matter |
| 3 | 0.884 cm^3 | tumour: sphere, centre (10, 25, 70) mm, radius 6 mm |
| 4 | 0.223 cm^3 | catheter: cylinder, axis x = 10, y = 25 mm, radius 1.5 mm, z = 77 .. 112 mm |

Brain bounding box about 133 x 168 x 137 mm (coordinates in metres in the file).

## Finding: the two Figshare labels are swapped

| Figshare label | mesh | catheter tip | tumour top | catheter-tumour interface |
|---|---|---|---|---|
| "inside" (19425653) | 13870 vertices, 61354 volume elements | z = 77.0 mm | z = 76.0 mm | none: tip 1 mm ABOVE the tumour |
| "outside" (19425656) | 22621 vertices, 88530 volume elements | z = 73.5 mm | z = 75.8 mm (cut by the catheter) | yes (5 boundaries): tip 2.5 mm INSIDE |

So the file labelled "outside" holds the catheter-in-tumour geometry and vice versa. Its 88530 volume elements
(67610 tets, 20610 prisms, 216 hexahedra, 94 pyramids) are exactly the count quoted in the paper, i.e. the paper's
baseline case (tip in the tumour) is the file labelled "outside". The local file names follow the real geometry.
Figure: `figures/compare_catheter_tips.png` (`scripts/compare_tips.py`). Brain, tumour (centre (10, 25, 70) mm,
radius 6 mm) and catheter axis are the same in both; the catheter top is at z = 112 and 113.5 mm.

## 3D pictures and Firedrake check (2026-10-25)

- The tip-in-tumour COMSOL mesh (file 19425656) cut at x = 10.03 mm, every exposed element face drawn with its
  edges (not in this repository). Element faces use COMSOL's lexicographic corner order for prisms, hexahedra and pyramids, confirmed by
  comparing face-based volumes with convex-hull volumes (median ratio 0.99 / 0.98 for hex / pyramid; a cyclic
  order gives 0.08 / 0.04).
- Firedrake 2026.4.3 cannot use the mixed mesh: a Gmsh file with one pyramid and one tet loads
  lazily as a 'tetrahedron' mesh and fails as soon as the coordinates are built; the same shape split into tets works
  (volume exact).
- Element sizes: tet edges 0.08 .. 17.8 mm (median 2.9 mm); boundary-layer prisms only 0.014 .. ~0.1 mm thick
  (median 0.08 mm, base/height up to 40). For an explicit wave solver these layers would set a time step about
  200 times smaller than the bulk mesh needs, so the geometry was re-meshed (next section) rather than split.

## Tetrahedral re-mesh for Firedrake (2026-10-25)

`mesh/brain_tip_in_tumour_tets.msh` (Gmsh 4.1 binary, 12.8 MB, made by `scripts/remesh_brain.py` in 10.7 s): the
tissue of the tip-in-tumour model (file 19425656), tetrahedra only, no boundary layers, the catheter removed (a
hole in the tissue, like the notch of our 2D catheter disk). **Units: millimetres** (the COMSOL file is in metres;
multiply `mesh.coordinates` by 1e-3 in Firedrake for metres). Tags (Gmsh physical groups = Firedrake ids):

| tag | id | Firedrake | what (COMSOL up/down domains) |
|---|---|---|---|
| GRAY | 1 | dx(1) | gray matter |
| WHITE | 2 | dx(2) | white matter |
| TUMOUR | 3 | dx(3) | tumour (minus the catheter part) |
| BRAIN_SURFACE | 1 | ds(1) | exterior: (0,1) and (0,2) (the 23.7 cm^2 where white matter reaches the surface, at the base) |
| WALL | 2 | ds(2) | catheter lateral sides in the tissue: (4,1), (4,2), (4,3) lateral |
| TIP | 3 | ds(3) | catheter bottom cap, z = 73.5 mm, r <= 1.5 mm (COMSOL boundary 9) |
| GW | 10 | dS(10) | gray-white interface (1,2) |
| TUMOUR_SURFACE | 11 | dS(11) | tumour surface (3,2) minus the catheter hole |

The catheter outside the brain, (0,4), is dropped. How (details in the script docstring):

- The 24 remaining COMSOL boundaries become discrete Gmsh surfaces (Gmsh builds the curves and points from them);
  the COMSOL volume elements are not used.
- Brain surface and gray-white interface: exactly the COMSOL triangles (crinkly surfaces: median 13 and 15 deg
  between neighbouring facets, up to 77 and 89 deg), refined by conforming longest-edge bisection until no edge is
  longer than 4.5 mm (all surfaces: 7851 -> 42777 triangles). Their curves keep this triangulation too.
- Tumour surface, catheter wall and tip: reparametrized and remeshed with the size field; the new nodes are then
  projected onto the exact sphere (r = 6 mm about (10, 25, 70) mm) and cylinder (r = 1.5 mm about x = 10,
  y = 25 mm) of the COMSOL CAD model (1068 nodes; move at most 0.147 mm, median 0.037 mm). The volumes are
  meshed afterwards on these projected surface triangles, so no tet is distorted by the projection.
- Size field: 1 mm in the tumour and within 1 mm of it and of the catheter, 0.5 mm at the tip disc (its rim has 20
  segments; with 1 mm there, in a first trial, the tip area was 3.5 % below COMSOL's), growing by 0.25 mm per mm
  to h_bulk = 3 mm (Gmsh's edges come out about 1.3 h long). 3D: Delaunay, then Gmsh and Netgen optimisation.
- Not bit-reproducible: Gmsh's remeshing of the parametrized discrete surfaces changes slightly from run to run
  (two runs: 247180 and 247196 tets). All numbers here are for the stored file, so keep this exact file.

Firedrake 2026.4.3 (serial) loads it as a tetrahedron mesh with 247180 cells and 47613 vertices, Cell Sets
[1, 2, 3] and Face Sets [1, 2, 3, 10, 11]; ds(10), ds(11) and dS(1..3) are 0 (the exterior and interior tags are
where they should be). Volumes and areas (`mesh/check_brain_mesh.txt`):

| tag | new mesh | COMSOL | new vs COMSOL | exact shape |
|---|---|---|---|---|
| GRAY dx(1) | 615.806 cm^3 | 615.809 cm^3 | -0.000 % | |
| WHITE dx(2) | 758.941 cm^3 | 758.960 cm^3 | -0.002 % | |
| TUMOUR dx(3) | 0.8794 cm^3 | 0.8711 cm^3 | +0.95 % | 0.8878 (ball minus catheter) |
| BRAIN_SURFACE ds(1) | 707.785 cm^2 | 707.785 cm^2 | 0.000 % | |
| WALL ds(2) | 3.0242 cm^2 | 2.9926 cm^2 | +1.06 % | |
| TIP ds(3) | 0.06953 cm^2 | 0.06988 cm^2 | -0.50 % | 0.07069 (disc) |
| GW dS(10) | 686.647 cm^2 | 686.647 cm^2 | 0.000 % | |
| TUMOUR_SURFACE dS(11) | 4.4317 cm^2 | 4.4041 cm^2 | +0.63 % | 4.4521 (sphere minus cap) |

The COMSOL domains 1-3 never contained the catheter (its own domain 4, 0.258 cm^3), so their volumes compare
directly. The brain surface and the gray-white interface are COMSOL's exactly; the tumour, WALL and TIP differ
because our nodes lie on the exact sphere and cylinder while COMSOL's facets are chords of them (COMSOL's tumour
is 1.9 % below the exact volume, ours 0.9 %); the catheter hole is therefore slightly wider than COMSOL's (total
volume 1375.627 vs 1375.640 cm^3).

Mesh: edges 0.2345 (min) / 0.92 (1 %) / 3.80 (median) / 7.35 (max) mm; median edge 3.90 mm in the bulk (> 15 mm
from tumour and catheter) and 1.15 mm within 1 mm of them. Quality, radius ratio 3 r_in/R_circ (1 for a regular
tet; equal to Gmsh's gamma): min 0.085, 1 % quantile 0.49, median 0.84; 1 tet below 0.1, 18 below 0.2, the worst
in the thin wedges where the gray-white interface meets the catheter wall or the brain surface at a sharp angle.
Gmsh minSICN min 0.236.

Acoustic step (2026-10-25, the a-priori rule of that time, h_min = the shortest edge, dt_wave =
h_min/(10 c q_u^2)): new mesh h_min = 0.2345 mm (near the circle where the catheter enters the tumour; next
0.264 mm at the gray-white interface by the catheter, 0.285 mm at the tip rim); COMSOL: 0.0138 mm (the
boundary-layer prisms; its tets alone 0.0774 mm). So the step is about 17 times larger than on the COMSOL mesh (3.0
times vs its tets alone); e.g. c = 1.5 mm/us, q_u = 2: dt_wave = 3.9 ns instead of 0.23 ns. Smallest inradius:
0.049 mm (COMSOL tets 0.0056 mm). The demo scripts now use the measured RK4 limit (`rk4_dt` in
`firedrake/wcd/edg.py`), which has not been measured on this mesh.

Variant `remesh` (all surfaces remeshed, no bisection, no projection; a scratch run at the same sizes, not kept):
251245 tets, 47676 vertices, radius ratio min 0.092, h_min 0.207 mm, but it smooths the crinkly surfaces:
BRAIN_SURFACE -1.0 %, GW -2.3 %, WALL -2.0 %, TIP -1.4 %, TUMOUR_SURFACE -0.6 %, volumes GRAY -0.012 %,
WHITE -0.14 %, TUMOUR -0.94 % vs COMSOL. Hence the default `keep`.

Figures `figures/brain_tets_cutaway.png` and `figures/brain_tets_zoom.png` (`scripts/render_tets.py`): the tets
with centroid x <= 10 mm (cut through the catheter axis), WALL faces blue, TIP faces yellow.

Run (from this folder; `-I` because the data is downloaded):

    python -I scripts/remesh_brain.py source/fig19425656_tip_in_tumour_comsol_mesh.npz mesh/brain_tip_in_tumour_tets.msh
        # optional: [keep|remesh] [h_bulk = 3] [h_fine = 1] [h_tip = 0.5] [s_max = 4.5] (mm)
    python -I scripts/check_brain_mesh.py mesh/brain_tip_in_tumour_tets.msh source/fig19425656_tip_in_tumour_comsol_mesh.npz
    python -I scripts/render_tets.py mesh/brain_tip_in_tumour_tets.msh figures/brain_tets_cutaway.png 10
    python -I scripts/render_tets.py mesh/brain_tip_in_tumour_tets.msh figures/brain_tets_zoom.png 10 zoom

## Meshes of the NOTS demo (2026-11-06)

`firedrake/brain3d.py` runs at 100 kHz (wavelength 15.5 mm), where `brain_tip_in_tumour_tets.msh` has only 4 bulk edges per
wavelength. Three more files come from the same script, mode `keep`, same tags and units (mm), with `remesh_brain.py`
arguments h_bulk, h_fine, h_tip, s_max. They are not bit-reproducible: keep these files.

| file | arguments | tets | bulk edge | edges per wavelength | near the tumour | use |
|---|---|---|---|---|---|---|
| `brain_h8.msh` | 8, 2.5, 1, 8 | 40664 | | | | tests only |
| `brain_tip_in_tumour_tets.msh` | 3, 1, 0.5, 4.5 | 247180 | 3.88 mm | 4 | 1.14 mm | coarse level |
| `brain_h2.msh` | 2, 0.8, 0.5, 3 | 783681 | 2.58 mm | 6 | 0.98 mm | middle level |
| `brain_h15.msh` | 1.5, 0.7, 0.5, 2.2 | 1730051 | 1.97 mm | 8 | 0.87 mm | the demo |

Refining the bulk does not cost acoustic steps: the step is set by the flat cells where the gray-white interface meets the
catheter (radius ratio about 0.08 on every level, inradius 0.04-0.05 mm), which the size field does not reach. Measured with
`rk4_dt` in code units (c about 1; firedrake/brain3d.py): 8.8 ns (this mesh) and 9.2 ns (`brain_h2.msh`) for q_u = 2, 4.6 ns
for q_u = 3 on this mesh, at the smallest mass weight 0.9.

## Not done

No conversion of the COMSOL mixed mesh itself to Gmsh/Firedrake (needs the COMSOL node order of prisms, hexahedra
and pyramids; the re-mesh above replaces it); the trailing per-boundary geometry data of `mesh1.mphbin` (144250
bytes) and the B-rep files are not read. Since 2026-11-06 the re-meshes run in parallel in `firedrake/brain3d.py`.
