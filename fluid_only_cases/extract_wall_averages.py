#!/usr/bin/env python3
"""Surface-averaged wall quantities over the last (periodic) cycle of fluid-only cases.

    python3 extract_wall_averages.py <case_dir> [...]      (inside the svFSI container: needs vtk)
Writes <case_dir>/wall_averages.json.

Per wall node (same definitions as extract_osi_transwss.py, but on the DEFORMED wall of each case):
  TAWSS     = <|tau|>                                   [Pa]
  OSI       = 0.5 (1 - |<tau>| / <|tau|>)               (reported as 2*OSI, range 0..1)
  nTransWSS = <|tau . n_perp|> / <|tau|>,  n_perp = n x <tau>/|<tau>|, n = outward wall normal
  TransWSS  = <|tau . n_perp|>                         [Pa]  (= nTransWSS * TAWSS)
<.> = time average over one cycle. The samples are uniform in time and the signal is periodic, so the
trapezoid rule over the closed cycle equals the arithmetic mean of the 50 samples (spectrally accurate
for periodic data).

Surface average  f_bar = (1/A) * integral_wall f dA, evaluated with the finite-element interpolant:
each wall quad (interface.vtp, deformed coordinates) is a bilinear element; 2x2 Gauss quadrature of
N_i |J| gives nodal weights w_i = integral N_i dA, so integral f dA = sum_i w_i f_i (exact for the
bilinear interpolant of f on the bilinear surface up to the |J| variation, which 2x2 Gauss
integrates exactly for parallelogram quads). A = sum_i w_i. The unweighted node mean is also stored
for comparison. Wall normal n at a node = area-weighted average of the adjacent quad normals.
Also writes area fractions with proper area weights: A(2*OSI > 0.2)/A and A(nTransWSS > 0.2)/A,
using the interpolant (sub-sampled 8x8 per quad).
"""
import json
import os
import sys

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n

SPC = 50
PA = 1000.0                       # kg/(mm s^2) -> Pa
G = 1 / np.sqrt(3)
GP = [(-G, -G), (G, -G), (G, G), (-G, G)]           # 2x2 Gauss points, weight 1 each


def rd(fn):
    r = vtk.vtkXMLUnstructuredGridReader() if fn.endswith('.vtu') else vtk.vtkXMLPolyDataReader()
    r.SetFileName(fn); r.Update(); return r.GetOutput()


def shape(xi, eta):
    N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    return N, dxi, deta


def wall_geometry(case):
    s = rd(os.path.join(case, 'interface.vtp'))
    X = v2n(s.GetPoints().GetData()).astype(float)
    gid = v2n(s.GetPointData().GetArray('GlobalNodeID'))
    Q = v2n(s.GetPolys().GetConnectivityArray()).reshape(s.GetNumberOfCells(), -1)
    assert Q.shape[1] == 4, 'expects quad wall elements'
    w = np.zeros(len(X)); nrm = np.zeros((len(X), 3))
    cen = X[Q].mean(axis=1); cen[:, 2] = 0.0                   # outward = away from the tube axis
    for xi, eta in GP:
        N, dxi, deta = shape(xi, eta)
        a = np.einsum('k,qkc->qc', dxi, X[Q]); b = np.einsum('k,qkc->qc', deta, X[Q])
        cr = np.cross(a, b); J = np.linalg.norm(cr, axis=1)
        cr *= np.sign(np.einsum('qc,qc->q', cr, cen))[:, None]
        for k in range(4):
            np.add.at(w, Q[:, k], N[k] * J)
            np.add.at(nrm, Q[:, k], N[k] * cr)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    return X, gid, Q, w, nrm


def area_fraction(X, Q, f, thr, ns=8):
    """A(f > thr)/A with f bilinear on each bilinear quad, midpoint sub-sampling ns x ns."""
    t = (np.arange(ns) + 0.5) / ns * 2 - 1
    num = den = 0.0
    for xi in t:
        for eta in t:
            N, dxi, deta = shape(xi, eta)
            J = np.linalg.norm(np.cross(np.einsum('k,qkc->qc', dxi, X[Q]), np.einsum('k,qkc->qc', deta, X[Q])), axis=1)
            fv = f[Q] @ N
            num += J[fv > thr].sum(); den += J.sum()
    return num / den


def main():
    for case in sys.argv[1:]:
        X, gid, Q, w, nrm = wall_geometry(case)
        vol = rd(os.path.join(case, 'fluid.vtu'))
        vg = v2n(vol.GetPointData().GetArray('GlobalNodeID'))
        g2l = np.full(vg.max() + 1, -1); g2l[vg] = np.arange(len(vg))
        idx = g2l[gid]
        files = sorted((f for f in os.listdir(os.path.join(case, 'pulsatile')) if f.startswith('pulsatile_')),
                       key=lambda f: int(f.split('_')[1].split('.')[0]))
        last = files[-SPC:]
        W = np.array([v2n(rd(os.path.join(case, 'pulsatile', f)).GetPointData().GetArray('WSS'))[idx] for f in last])
        mag = np.linalg.norm(W, axis=2)
        mom = mag.mean(axis=0)                                   # <|tau|>
        tau_mean = W.mean(axis=0)
        tmm = np.linalg.norm(tau_mean, axis=1)
        ok = mom > 1e-12
        osi = np.where(ok, 0.5 * (1 - tmm / np.where(ok, mom, 1)), 0.0)
        tdir = tau_mean / np.where(tmm < 1e-12, 1.0, tmm)[:, None]
        nperp = np.cross(nrm, tdir)
        trans = np.where(ok, np.abs(np.einsum('tnc,nc->tn', W, nperp)).mean(axis=0) / np.where(ok, mom, 1), 0.0)
        A = w.sum()
        fields = {'TAWSS [Pa]': PA * mom, '2·OSI': 2 * osi, 'nTransWSS': trans, 'TransWSS [Pa]': PA * trans * mom}
        out = {'case': case, 'n_wall_nodes': int(len(X)), 'wall_area_mm2': float(A),
               'surface_avg': {k: float((w * v).sum() / A) for k, v in fields.items()},
               'node_mean': {k: float(v.mean()) for k, v in fields.items()},
               'area_frac': {'2·OSI>0.2': float(area_fraction(X, Q, 2 * osi, 0.2)),
                             'nTransWSS>0.2': float(area_fraction(X, Q, trans, 0.2))}}
        json.dump(out, open(os.path.join(case, 'wall_averages.json'), 'w'), indent=1)
        sa = out['surface_avg']; nm = out['node_mean']
        print(f"{case}: A = {A:.3f} mm2 | surface avg: TAWSS {sa['TAWSS [Pa]']:.4f} Pa, 2OSI {sa['2·OSI']:.5f}, "
              f"nTransWSS {sa['nTransWSS']:.5f} | node mean: {nm['TAWSS [Pa]']:.4f}, {nm['2·OSI']:.5f}, {nm['nTransWSS']:.5f}")


if __name__ == '__main__':
    main()
