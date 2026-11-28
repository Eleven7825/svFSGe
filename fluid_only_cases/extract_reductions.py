#!/usr/bin/env python3
"""Wall indices from svFSI's on-the-fly reductions (no per-step VTUs needed).

    python3 extract_reductions.py <case_dir> [--compare]      (inside the svFSI container: needs vtk)

Reads <case>/pulsatile/{tawss,osi,transwss}_reduction.vtu, written by the <Add_reduction> blocks of
in_svfsi_plus/pulsatile_full_accumulator_10x_wall.xml (build_case.py --tmpl ...) over the last 50-step
cycle: TAWSS = mean|tau| (Field WSS, magnitude mode), OSI (Field OSI), TransWSS = mean|tau . e_perp|
(Field TransWSS, dimensional; svFSI face normals). nTransWSS = TransWSS / TAWSS.

Writes
  <case>/wall_averages_red.json     same layout as extract_wall_averages.py's wall_averages.json
                                     (surface averages with the same 2x2-Gauss nodal weights, node means,
                                     area fractions), from the reductions
  <case>/wall_reductions.npz        per interface node: x, y, z (deformed), GlobalNodeID, tawss_pa, osi,
                                     ntranswss, transwss_pa
--compare: also recompute every quantity from the last 50 per-step VTUs exactly as
extract_wall_averages.py does, and print max |difference| per field and the surface averages of both
(validation; needs the per-step files, i.e. Increment_in_saving_VTK_files 1).
"""
import json
import os
import sys

import numpy as np
import scipy.spatial
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_wall_averages import PA, SPC, area_fraction, rd, wall_geometry   # noqa: E402


def reduction(case, name, X):
    """Values of <name>_reduction.vtu at the wall points X (matched by coordinates)."""
    g = rd(os.path.join(case, 'pulsatile', f'{name}_reduction.vtu'))
    P = v2n(g.GetPoints().GetData())
    arr = g.GetPointData().GetArray({'tawss': 'WSS_reduction', 'osi': 'OSI_reduction',
                                     'transwss': 'TransWSS_reduction'}[name])
    v = v2n(arr)
    d, i = scipy.spatial.cKDTree(P).query(X)
    # reduction VTUs store coordinates in single precision (~5e-7 mm off); wall node spacing is >= 10 um
    assert d.max() < 1e-5, f'{name}: wall point match distance {d.max()}'
    assert len(np.unique(i)) == len(X), f'{name}: wall points not matched one-to-one'
    return v[i].reshape(len(X), -1)[:, 0]


def from_steps(case, X, gid, nrm):
    """extract_wall_averages.py's per-step computation (last SPC files)."""
    vol = rd(os.path.join(case, 'fluid.vtu'))
    vg = v2n(vol.GetPointData().GetArray('GlobalNodeID'))
    g2l = np.full(vg.max() + 1, -1); g2l[vg] = np.arange(len(vg))
    idx = g2l[gid]
    files = sorted((f for f in os.listdir(os.path.join(case, 'pulsatile')) if f.startswith('pulsatile_')),
                   key=lambda f: int(f.split('_')[1].split('.')[0]))[-SPC:]
    W = np.array([v2n(rd(os.path.join(case, 'pulsatile', f)).GetPointData().GetArray('WSS'))[idx] for f in files])
    mom = np.linalg.norm(W, axis=2).mean(axis=0)
    tm = W.mean(axis=0); tmm = np.linalg.norm(tm, axis=1)
    ok = mom > 1e-12
    osi = np.where(ok, 0.5 * (1 - tmm / np.where(ok, mom, 1)), 0.0)
    nperp = np.cross(nrm, tm / np.where(tmm < 1e-12, 1.0, tmm)[:, None])
    trans_pa = np.abs(np.einsum('tnc,nc->tn', W, nperp)).mean(axis=0)
    return {'TAWSS [Pa]': PA * mom, '2·OSI': 2 * osi,
            'nTransWSS': np.where(ok, trans_pa / np.where(ok, mom, 1), 0.0), 'TransWSS [Pa]': PA * trans_pa}, files


def summary(fields, w, X, Q):
    A = w.sum()
    return {'surface_avg': {k: float((w * v).sum() / A) for k, v in fields.items()},
            'node_mean': {k: float(v.mean()) for k, v in fields.items()},
            'area_frac': {'2·OSI>0.2': float(area_fraction(X, Q, fields['2·OSI'], 0.2)),
                          'nTransWSS>0.2': float(area_fraction(X, Q, fields['nTransWSS'], 0.2))}}


def main():
    case = sys.argv[1]
    X, gid, Q, w, nrm = wall_geometry(case)
    tawss = reduction(case, 'tawss', X)
    osi = reduction(case, 'osi', X)
    trans = reduction(case, 'transwss', X)
    ok = tawss > 1e-12
    F = {'TAWSS [Pa]': PA * tawss, '2·OSI': 2 * osi,
         'nTransWSS': np.where(ok, trans / np.where(ok, tawss, 1), 0.0), 'TransWSS [Pa]': PA * trans}
    out = {'case': case, 'source': 'svFSI <Add_reduction> (pulsatile/*_reduction.vtu)',
           'n_wall_nodes': int(len(X)), 'wall_area_mm2': float(w.sum()), **summary(F, w, X, Q)}
    json.dump(out, open(os.path.join(case, 'wall_averages_red.json'), 'w'), indent=1)
    np.savez(os.path.join(case, 'wall_reductions.npz'), x=X[:, 0], y=X[:, 1], z=X[:, 2], GlobalNodeID=gid,
             tawss_pa=F['TAWSS [Pa]'], osi=osi, ntranswss=F['nTransWSS'], transwss_pa=F['TransWSS [Pa]'])
    print(f'{case}: wall_averages_red.json, wall_reductions.npz ({len(X)} wall nodes)')
    if '--compare' in sys.argv:
        S, files = from_steps(case, X, gid, nrm)
        ref = summary(S, w, X, Q)
        print(f'per-step reference: {files[0]} .. {files[-1]}')
        print(f"{'quantity':15s} {'max|diff|':>10s} {'max of field':>12s} {'rel':>9s} | {'surface avg red':>15s} {'per-step':>10s} {'diff %':>8s}")
        for k in F:
            dmax = np.abs(F[k] - S[k]).max(); fmax = np.abs(S[k]).max()
            a, b = out['surface_avg'][k], ref['surface_avg'][k]
            print(f'{k:15s} {dmax:10.3e} {fmax:12.4g} {dmax / fmax:9.2e} | {a:15.6f} {b:10.6f} {100 * (a - b) / b:+8.4f}')
        j = np.argmax(np.abs(F['nTransWSS'] - S['nTransWSS']))
        print(f'largest nTransWSS diff at node z = {X[j, 2]:.3f}, TAWSS {S["TAWSS [Pa]"][j]:.4g} Pa: '
              f'red {F["nTransWSS"][j]:.4f} vs per-step {S["nTransWSS"][j]:.4f}')


if __name__ == '__main__':
    main()
