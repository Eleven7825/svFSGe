# PETSc linear solver configuration files
The tangential stiffness matrix of the CMMe material has the following properties:
- Stage 1, pre-loading: major and minor symmetries
- Stage 2, G&R: minor symmetries only

This can make Stage 2 challenging to solve since most GMRES+preconditioner setups are targeted towards symmetric problems. FSGe thus relies on the [MUMPS](https://mumps-solver.org/index.php) parallel direct solver, integrated via PETSc.
## gmres_bjacobi.inp (fluid)
GMRES(100) + block-Jacobi/ILU(0), rtol 1e-6, max 500 its. Same preconditioner as `bcgs.inp`, but GMRES
minimizes the residual monotonically and cannot hit BiCGStab's near-breakdown (seen 2026-11-21 in a medium-mesh
FSG run: one BiCGStab solve returned a residual 1.6e4x its initial value, NaN followed). Used by
`in_svfsi_plus/pulsatile_full_osi_sensing_10x_gmres.xml` (which also raises the fluid Max_iterations 10 -> 20).
Note: svFSI's `<LS type=...>` in the XML is overridden by `-ksp_type` here.
