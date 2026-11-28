#!/usr/bin/env python3
"""aTransWSS: transverse WSS relative to the endothelial alignment direction carried by the wall
(instead of TransWSS's mean-WSS direction), over the last (periodic) cycle of fluid-only cases.

    FOC_REF=<reference fluid mesh-complete.mesh.vtu> python3 extract_atranswss.py <case_dir> [...]
    (inside the svFSI container: needs vtk, scipy)

Per wall node, with <.> = mean over the last 50 steps:
  a          = alignment direction: undeformed it is the tube axis e_z; it is carried with the wall,
               a = F e_z / |F e_z|. Discretely: deformed position of the next minus the previous node
               on the same undeformed theta line (one-sided at the ends) = image of the axial material line.
  n          = deformed wall normal from the same discrete surface: (circumferential chord) x a.
  e_perp     = n x a (unit; in the deformed tangent plane, perpendicular to a).
  aTransWSS  = <|tau . e_perp|>                       (model units; x1000 = Pa)
  naTransWSS = aTransWSS / <|tau|>  in [0, 1]          (|WSS|-weighted mean |sin| of the WSS-to-alignment angle)
Signs of a, n, e_perp do not matter (absolute value).
Differs from TransWSS (n x <tau>/|<tau>|): a steady WSS at an angle to the cells gives aTransWSS > 0 but
TransWSS = 0. Both vanish on the symmetry plane theta = 0/180 of these geometries (mirror symmetry: no
circumferential WSS there at any instant), so that zero is physical, not an artefact of either definition.

Wall nodes and theta exactly as extract_osi_transwss.py (reference radius, theta = atan2(x, y), 0 = top).
Writes <case>/atranswss_lastcycle.npz (z, theta_deg on the reference mesh, natranswss, atranswss, tawss) and
<case>/atranswss_averages.json (surface averages over the deformed wall, 2x2 Gauss weights of
extract_wall_averages.py).
"""
import json
import os
import sys

import numpy as np
import scipy.spatial
import vtk
from vtk.util.numpy_support import vtk_to_numpy as v2n

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_wall_averages import wall_geometry   # noqa: E402

SPC = 50
PA = 1000.0


def read(fn):
    r = vtk.vtkXMLUnstructuredGridReader(); r.SetFileName(fn); r.Update(); return r.GetOutput()


def neighbours(key_line, key_pos, periodic):
    """For nodes grouped into lines by key_line (rounded), ordered by key_pos: index of previous / next
    node on the same line (periodic: wraps around; else one-sided at the ends -> the node itself)."""
    prev = np.empty(len(key_line), int); nxt = np.empty(len(key_line), int)
    for k in np.unique(key_line):
        idx = np.where(key_line == k)[0]
        idx = idx[np.argsort(key_pos[idx])]
        p = np.roll(idx, 1); q = np.roll(idx, -1)
        if not periodic:
            p[0] = idx[0]; q[-1] = idx[-1]
        prev[idx] = p; nxt[idx] = q
    return prev, nxt


def main():
    ref = v2n(read(os.environ['FOC_REF']).GetPoints().GetData()).astype(float)
    for case in sys.argv[1:]:
        x = v2n(read(os.path.join(case, 'fluid.vtu')).GetPoints().GetData()).astype(float)   # deformed, same order
        files = sorted((f for f in os.listdir(os.path.join(case, 'pulsatile')) if f.startswith('pulsatile_')),
                       key=lambda f: int(f.split('_')[1].split('.')[0]))[-SPC:]
        W = np.array([v2n(read(os.path.join(case, 'pulsatile', f)).GetPointData().GetArray('WSS')) for f in files])
        mag = np.linalg.norm(W, axis=2)
        r_ref = np.hypot(ref[:, 0], ref[:, 1])
        wall = np.where((mag.mean(axis=0) > 1e-6) & (np.abs(r_ref - r_ref.max()) < 1e-6 * max(1.0, r_ref.max())))[0]
        P, X, w = ref[wall], x[wall], W[:, wall]
        th = (np.arctan2(P[:, 0], P[:, 1]) + 2 * np.pi) % (2 * np.pi)
        # axial material lines: same undeformed theta, ordered by undeformed z; rings: same z, ordered by theta
        ap, an = neighbours(np.round(np.degrees(th), 4), P[:, 2], periodic=False)
        cp, cn = neighbours(np.round(P[:, 2], 6), th, periodic=True)
        a = X[an] - X[ap]; a /= np.linalg.norm(a, axis=1)[:, None]
        c = X[cn] - X[cp]
        n = np.cross(c, a); n /= np.linalg.norm(n, axis=1)[:, None]
        ep = np.cross(n, a); ep /= np.linalg.norm(ep, axis=1)[:, None]
        tawss = np.linalg.norm(w, axis=2).mean(axis=0)
        atr = np.abs(np.einsum('tnc,nc->tn', w, ep)).mean(axis=0)
        natr = np.where(tawss > 1e-12, atr / np.where(tawss > 1e-12, tawss, 1.0), 0.0)
        np.savez(os.path.join(case, 'atranswss_lastcycle.npz'), z=P[:, 2], theta_deg=np.degrees(th),
                 natranswss=natr, atranswss=atr, tawss=tawss)
        # surface averages on the deformed wall (interface.vtp nodes matched to the fluid wall nodes)
        Xi, gid, Q, wt, _ = wall_geometry(case)
        d, j = scipy.spatial.cKDTree(X).query(Xi)
        assert d.max() < 1e-6, f'{case}: interface/fluid wall match distance {d.max()}'
        A = wt.sum()
        out = {'case': case, 'definition': 'aTransWSS = <|tau . (n x a)|>, a = F e_z / |F e_z|; naTransWSS = aTransWSS/TAWSS',
               'surface_avg': {'aTransWSS [Pa]': float((wt * PA * atr[j]).sum() / A),
                               'naTransWSS': float((wt * natr[j]).sum() / A)},
               'node_mean': {'aTransWSS [Pa]': float(PA * atr.mean()), 'naTransWSS': float(natr.mean())}}
        json.dump(out, open(os.path.join(case, 'atranswss_averages.json'), 'w'), indent=1)
        print(f"{case}: wall {len(wall)}, naTransWSS [{natr.min():.3f}, {natr.max():.3f}], "
              f"surface avg naTransWSS {out['surface_avg']['naTransWSS']:.4f}, aTransWSS {out['surface_avg']['aTransWSS [Pa]']:.4f} Pa")


if __name__ == '__main__':
    main()
