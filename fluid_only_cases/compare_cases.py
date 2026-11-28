"""Validate the standalone fluid-only runs.

1. Periodicity: last cycle vs the one before (same run), per phase.
2. Re-runs (c2, c4) vs the existing coupled-run outputs at matching phase
   (step numbers are multiples of 50 = steps_per_cycle in both, so step
   offset k within the cycle is the same flow phase).

Metric: relative L2 difference ||a-b|| / ||b|| of the WSS and Velocity
fields over all nodes, max over the 50 phases of the cycle.
Run inside fsg-dev:  python3 compare_cases.py
"""
import os
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n

C = '/svFSGe/fluid_only_cases'
RUNS = {
    'c2_pulsatile1x_avgwss': '/svFSGe/partitioned_pulsatile_uber_robin_averaged_wss_2026-09-26_21-33-30.617851/pulsatile/pulsatile_{:d}.vtu',
    'c4_pulsatile10x_ksKi': '/svFSGe/partitioned_pulsatile_uber_robin_vanilla_10xhr_ksKi0.2_2026-10-27_14-19-59.737209/pulsatile/pulsatile_{:d}.vtu',
}
LAST_EXISTING = {'c2_pulsatile1x_avgwss': 4400, 'c4_pulsatile10x_ksKi': 3000}
SPC = 50


def load(fn):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(fn)
    r.Update()
    pd = r.GetOutput().GetPointData()
    return {k: v2n(pd.GetArray(k)) for k in ['WSS', 'Velocity']}


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def own(case, step):
    return os.path.join(C, case, 'pulsatile', f'pulsatile_{step:03d}.vtu')


def cycle_diff(fa, fb):
    out = {'WSS': [], 'Velocity': []}
    for k in range(1, SPC + 1):
        a, b = load(fa(k)), load(fb(k))
        for f in out:
            out[f].append(rel(a[f], b[f]))
    return {f: max(v) for f, v in out.items()}


for case in ['c1_steady_avgwss', 'c2_pulsatile1x_avgwss',
             'c3_pulsatile10x_avgwss', 'c4_pulsatile10x_ksKi']:
    n = len([f for f in os.listdir(os.path.join(C, case, 'pulsatile'))
             if f.startswith('pulsatile_') and f.endswith('.vtu')])
    last = n  # files are pulsatile_001 .. pulsatile_<n>
    d = cycle_diff(lambda k: own(case, last - SPC + k), lambda k: own(case, last - 2 * SPC + k))
    print(f'{case}: {n} steps; last cycle vs previous: '
          f'max rel diff WSS {d["WSS"]:.2e}, Velocity {d["Velocity"]:.2e}')
    if case in RUNS:
        e = LAST_EXISTING[case]
        d = cycle_diff(lambda k: own(case, last - SPC + k),
                       lambda k: RUNS[case].format(e - SPC + k))
        print(f'    vs existing coupled run (steps {e - SPC + 1}-{e}): '
              f'max rel diff WSS {d["WSS"]:.2e}, Velocity {d["Velocity"]:.2e}')
