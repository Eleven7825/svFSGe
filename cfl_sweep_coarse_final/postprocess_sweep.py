import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n
import numpy as np
import json

SWEEP_ROOT = '/svFSGe/cfl_sweep_coarse_final'

configs = {
    'steps_200': 400,
    'steps_100': 200,
    'steps_50': 100,
    'steps_25': 50,
    'steps_10': 20,
    'steps_5': 10,
}

def read_wss(path):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    ug = r.GetOutput()
    wss = v2n(ug.GetPointData().GetArray('WSS'))
    velo = v2n(ug.GetPointData().GetArray('Velocity'))
    return wss, velo

results = {}
wall_mask_ref = None

for name, nsteps in configs.items():
    start = nsteps // 2 + 1
    end = nsteps
    files = [f'{SWEEP_ROOT}/{name}/pulsatile/pulsatile_{i:03d}.vtu' for i in range(start, end + 1)]

    wss_series = []
    velo_max_series = []
    for f in files:
        wss, velo = read_wss(f)
        wss_series.append(wss)
        velo_max_series.append(np.linalg.norm(velo, axis=1).max())

    wss_series = np.array(wss_series)  # (n_last_cycle_steps, n_points, 3)
    mag = np.linalg.norm(wss_series, axis=2)  # (n_steps, n_points)

    if wall_mask_ref is None:
        # determine wall nodes from the LAST file of the finest run (shared mesh across all configs)
        wall_mask_ref = mag[-1] > 1e-10
    wall_mask = mag[-1] > 1e-10  # per-run mask (should match wall_mask_ref since same mesh)

    tawss_p = mag.mean(axis=0)          # per-point real TAWSS
    amp_p = mag.max(axis=0) - mag.min(axis=0)  # per-point true amplitude

    results[name] = {
        'nsteps_total': nsteps,
        'n_last_cycle_samples': len(files),
        'wall_node_count': int(wall_mask.sum()),
        'tawss_mean': float(tawss_p[wall_mask].mean()),
        'tawss_max': float(tawss_p[wall_mask].max()),
        'amp_mean': float(amp_p[wall_mask].mean()),
        'amp_max': float(amp_p[wall_mask].max()),
        'peak_velocity_over_cycle': float(max(velo_max_series)),
        'tawss_p': tawss_p,      # keep full arrays for pointwise comparison
        'amp_p': amp_p,
        'wall_mask': wall_mask,
    }
    print(f"{name}: wall_nodes={wall_mask.sum()} TAWSS_mean={results[name]['tawss_mean']:.6f} "
          f"amp_mean={results[name]['amp_mean']:.6f} peak_vel={results[name]['peak_velocity_over_cycle']:.2f}")

# pointwise comparison against the finest resolution (steps_200)
ref = results['steps_200']
ref_mask = ref['wall_mask']
print('\n--- Pointwise relative error vs steps_200 (finest) ---')
summary_rows = []
for name in configs:
    if name == 'steps_200':
        continue
    r = results[name]
    common_mask = ref_mask & r['wall_mask']
    tawss_rel_err = np.abs(r['tawss_p'][common_mask] - ref['tawss_p'][common_mask]) / (ref['tawss_p'][common_mask] + 1e-30)
    amp_rel_err = np.abs(r['amp_p'][common_mask] - ref['amp_p'][common_mask]) / (ref['amp_p'][common_mask] + 1e-30)
    row = {
        'name': name,
        'tawss_mean_rel_err_pct': float(np.mean(tawss_rel_err) * 100),
        'tawss_max_rel_err_pct': float(np.max(tawss_rel_err) * 100),
        'amp_mean_rel_err_pct': float(np.mean(amp_rel_err) * 100),
        'amp_max_rel_err_pct': float(np.max(amp_rel_err) * 100),
    }
    summary_rows.append(row)
    print(f"{name}: TAWSS mean_err={row['tawss_mean_rel_err_pct']:.2f}% max_err={row['tawss_max_rel_err_pct']:.2f}%  "
          f"AMP mean_err={row['amp_mean_rel_err_pct']:.2f}% max_err={row['amp_max_rel_err_pct']:.2f}%")

# save a compact JSON summary (without the big arrays)
out = {}
for name, r in results.items():
    out[name] = {k: v for k, v in r.items() if k not in ('tawss_p', 'amp_p', 'wall_mask')}
out['pointwise_vs_steps_200'] = summary_rows
with open(f'{SWEEP_ROOT}/sweep_summary.json', 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved summary to {SWEEP_ROOT}/sweep_summary.json")
