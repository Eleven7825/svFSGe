"""Full-diameter axial-velocity profiles at z = Z over the last (periodic)
cycle of each fluid-only case, for the Womersley slide.

Node selection follows plot_womersley_profiles.py exactly: reference-mesh
nodes on the cross-section z == Z, the diameter along theta = 0 / pi
(theta = atan2(x, y), i.e. the y axis at x = 0), center node once.
Position is taken from the DEFORMED node coordinates (the run's fluid.vtu),
so the profile spans the actual wall-to-wall chord at this section.

Writes <case>/profile_z<Z>.npz with
    y      deformed y of each node along the diameter (sorted)
    vz     (50, n) axial velocity at each step of the last cycle
    t      (50,)  time within cycle, t[k] = (k+1) * dt  (t[-1] = T)
Run inside fsg-dev:  python3 extract_profiles.py [Z]
"""
import os
import sys

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n

Z = float(sys.argv[1]) if len(sys.argv) > 1 else 7.5
REF = os.environ.get('FOC_REF', ('/svFSGe/partitioned_pulsatile_uber_robin_vanilla_10xhr_ksKi0.2_2026-10-27_14-19-59.737209'
       '/mesh_tube_fsi/fluid/mesh-complete.mesh.vtu'))  # reference fluid mesh (medium: FOC_REF)
CASES = ['c1_steady_avgwss', 'c2_pulsatile1x_avgwss',
         'c3_pulsatile10x_avgwss', 'c4_pulsatile10x_ksKi']
if os.environ.get('FOC_CASES'):          # e.g. FOC_CASES=c4_pulsatile10x_ksKi
    CASES = os.environ['FOC_CASES'].split(',')
SPC = 50
ANGLE_TOL = 2e-3


def read(fn):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(fn)
    r.Update()
    return r.GetOutput()


ref = v2n(read(REF).GetPoints().GetData())
cross = np.nonzero(np.abs(ref[:, 2] - Z) < 1e-4)[0]
x, y = ref[cross, 0], ref[cross, 1]
r = np.hypot(x, y)
th = (np.arctan2(x, y) + 2 * np.pi) % (2 * np.pi)
center = r < 1e-6
on = lambda a: (~center) & (np.abs(((th - a + np.pi) % (2 * np.pi)) - np.pi) < ANGLE_TOL)
idx = np.concatenate([cross[on(np.pi)], [cross[center][0]], cross[on(0.0)]])
print(f'z={Z}: {len(cross)} section nodes, {len(idx)} on the y-diameter')

for c in CASES:
    import re
    xml = open(f'{c}/in_svfsi/fluid.xml').read()
    dt = float(re.search(r'<Time_step_size>\s*([\d.eE+-]+)', xml).group(1))
    n = len([f for f in os.listdir(f'{c}/pulsatile') if f.startswith('pulsatile_')])
    yd = v2n(read(f'{c}/fluid.vtu').GetPoints().GetData())[idx]
    assert np.abs(yd[:, 0]).max() < 1e-3, 'diameter nodes left the x=0 plane'
    order = np.argsort(yd[:, 1])
    vz = np.array([v2n(read(f'{c}/pulsatile/pulsatile_{k:03d}.vtu')
                       .GetPointData().GetArray('Velocity'))[idx][order, 2]
                   for k in range(n - SPC + 1, n + 1)])
    t = np.arange(1, SPC + 1) * dt
    np.savez(f'{c}/profile_z{Z:.2f}.npz', y=yd[order, 1], vz=vz, t=t)
    print(f'{c}: chord y in [{yd[:, 1].min():.4f}, {yd[:, 1].max():.4f}] '
          f'(D = {np.ptp(yd[:, 1]):.4f}), vz range [{vz.min():.1f}, {vz.max():.1f}] mm/s, '
          f'min centerline {vz[:, len(idx) // 2].min():.1f}')
