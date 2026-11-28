"""WSS on the unrolled theta-z wall grid over the last (periodic) cycle of each
fluid-only case, for the 4-panel quiver animation.

Same pipeline as svFSGe/compute_wss_quiver.py: wall mask from the cycle-mean
|WSS| > 1e-4, structured (z, theta) grid off the UNDEFORMED reference mesh,
end-cap rings dropped, components in post.py's tangent basis
    u = WSS . axi_hat = WSS_z
    v = WSS . cir_hat = WSS_x cos(theta) - WSS_y sin(theta)
    mag = full 3-D |WSS| (incl. the small radial part)
Stored on the native grid (interpolation to a uniform arrow grid is done by
the plotting script), periodic column NOT yet appended.

Writes <case>/wss_grid_lastcycle.npz: uz (n_z,), theta_deg (n_t,),
u, v, mag (50, n_z, n_t), t (50,) time within cycle.
Run inside fsg-dev:  python3 extract_wss_quiver.py
"""
import os
import re

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n

REF = os.environ.get('FOC_REF', ('/svFSGe/partitioned_pulsatile_uber_robin_vanilla_10xhr_ksKi0.2_2026-10-27_14-19-59.737209'
       '/mesh_tube_fsi/fluid/mesh-complete.mesh.vtu'))  # reference fluid mesh (medium: FOC_REF)
CASES = ['c1_steady_avgwss', 'c2_pulsatile1x_avgwss',
         'c3_pulsatile10x_avgwss', 'c4_pulsatile10x_ksKi']
if os.environ.get('FOC_CASES'):          # e.g. FOC_CASES=c4_pulsatile10x_ksKi
    CASES = os.environ['FOC_CASES'].split(',')
SPC = 50


def read(fn):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(fn)
    r.Update()
    return r.GetOutput()


ref = v2n(read(REF).GetPoints().GetData())

for c in CASES:
    xml = open(f'{c}/in_svfsi/fluid.xml').read()
    dt = float(re.search(r'<Time_step_size>\s*([\d.eE+-]+)', xml).group(1))
    n = len([f for f in os.listdir(f'{c}/pulsatile') if f.startswith('pulsatile_')])
    wss = np.array([v2n(read(f'{c}/pulsatile/pulsatile_{k:03d}.vtu').GetPointData().GetArray('WSS'))
                    for k in range(n - SPC + 1, n + 1)])                     # (50, N, 3)
    wall = np.linalg.norm(wss, axis=2).mean(axis=0) > 1e-4
    wall_idx = np.nonzero(wall)[0]
    p = ref[wall]
    th = (np.arctan2(p[:, 0], p[:, 1]) + 2 * np.pi) % (2 * np.pi)
    z = p[:, 2]
    zr = np.round(z, 6)
    interior = (z > zr.min() + 1e-6) & (z < zr.max() - 1e-6)
    uz = np.unique(zr[interior])
    grid = []
    for zz in uz:
        m = interior & (np.abs(z - zz) < 1e-4)
        grid.append(np.nonzero(m)[0][np.argsort(th[m])])
    grid = np.array(grid)                                                   # (n_z, n_t)
    thg = th[grid[0]]
    W = wss[:, wall_idx][:, grid]                                           # (50, n_z, n_t, 3)
    u = W[..., 2]
    v = W[..., 0] * np.cos(thg) - W[..., 1] * np.sin(thg)
    mag = np.linalg.norm(W, axis=-1)
    np.savez(f'{c}/wss_grid_lastcycle.npz', uz=uz, theta_deg=np.degrees(thg),
             u=u, v=v, mag=mag, t=np.arange(1, SPC + 1) * dt)
    print(f'{c}: wall {wall.sum()} nodes, grid {grid.shape}, |WSS| range '
          f'[{mag.min():.4g}, {mag.max():.4g}], min u {u.min():.4g}')
