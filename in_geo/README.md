# Input files for cylindrical hexahedral FSGe meshes
This folder contains mesh configuration files with different element sizes. All meshes contain a fluid and a solid mesh with a matching conforming interface and all the surfaces to apply boundary conditions in `svFSIplus`. The meshes are structured tetrahedral.

### Mesh parameters
- `f_out` name of output folder
- `r_inner` solid inner radius (= fluid radius)
- `r_outer` solid outer radius
- `height` vessel length
- `n_seg` number of cylinder segments: 1 (full, used), 4 (quarter, not used recently)
- `n_axi` number of axial elements
- `n_cir` number of circumferential elements
- `n_rad_gr` number of solid radial elements (CMMe can become unstable for `n_rad_gr>1` and `KsKi>0`)
- `n_rad_tran` number of transition elements in fluid "spider" mesh between quadratic core and circumferential elements
- `exp` exponent for axial mesh refinement in the middle
- `boundary` optional fluid boundary layer `{"n": N, "thickness": t}`: the outermost N fluid layers are spaced
  uniformly (t/N each) in a ring of thickness t inside the wall; requires `n_rad_tran - N >= n_cir/4`
  (`n_seg` 1). Solid mesh and wall nodes are unchanged.
- `quad` convert to quadratic elements (not used, requires [additional code](https://github.com/vvedula22/useful_codes/tree/master/gambitToVTK) for conversion)
### Boundary-layer presets (mesh refinement study, 2026-11-20)
- `fsg_full_coarse_bl20.json`: coarse + `n_rad_tran` 12, 4 layers in 0.08 mm -> 20 um wall cells
- `fsg_full_coarse_bl10.json`: coarse + `n_rad_tran` 14, 6 layers in 0.06 mm -> 10 um wall cells
- `fsg_full_medium_bl10.json`: medium + `n_rad_tran` 22, 6 layers in 0.06 mm -> 10 um wall cells
(coarse: 54 um, medium: 27 um uniform radial spacing, no boundary layer)

### Fine mesh M6 (mesh refinement study, 2026-11-28)
- `fsg_full_fine_r647.json`: `fsg_full_fine.json` (medium x2 in every direction: n_axi 80, n_cir 128,
  n_rad_tran 32, no BL; wall cell 13.0-13.5 um) with `r_inner` 0.647 like M1-M5 (the original fine
  preset has 0.64678), so the evolved geometry maps onto the same wall. Study label M6.

### Very fine mesh (not run, 2026-11-28)
- `fsg_full_very_fine_r647.json`: `fsg_full_very_fine.json` (n_axi 1000, n_cir 400, n_rad_tran 100, no BL,
  uniform axial spacing 15 um; wall cell ~4.3 um; ~50 M fluid cells) with `r_inner` 0.647 like M1-M6.
  Not run: needs ~32-48 nodes (multi-node MPI with the container does not work yet).

### Fine x2 mesh M7 (mesh refinement study, 2026-11-28)
- `fsg_full_fine2_r647.json`: M6 x2 in every direction (n_axi 160, n_cir 256, n_rad_tran 64, axial grading
  exp 2, no BL; ~3.3 M fluid cells, wall cell ~6.7 um), `r_inner` 0.647. Study label M7. Run with the
  _wall reduction template (no per-step VTUs).
