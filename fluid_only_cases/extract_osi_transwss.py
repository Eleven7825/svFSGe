"""OSI and TransWSS fraction per wall node over the last (periodic) cycle of each
fluid-only case. Definitions and wall mask identical to svFSGe's
compute_osi_rollout.py / compute_transwss_rollout.py:

  OSI       = 0.5 * (1 - |<tau>| / <|tau|>)                 (He & Ku 1996)
  TransWSS  = <|tau . n_perp|> / <|tau|>,  n_perp = n x <tau>/|<tau>|,
              n = radial normal (sin th, cos th, 0)          (Peiffer 2013 style,
              normalized "fraction" as used by the ksKi mechanism)
  wall      = nodes on the reference wall radius with cycle-mean |WSS| > 1e-6
              (radius test added 2026-11-20: the WSS test alone also caught the first
              interior node ring, which carries spurious near-zero WSS)
  theta     = atan2(x, y) on the UNDEFORMED reference mesh (0 = +y = top of insult)

One cycle (last 50 steps) instead of the scripts' last 100 frames (= 2 cycles
of a periodic solution, same averages).
Writes <case>/osi_transwss_lastcycle.npz: z, theta_deg (0..360), osi, transwss (normalized),
tawss = <|tau|> (model units; x1000 = Pa). Dimensional TransWSS = transwss * tawss.
Run inside fsg-dev:  python3 extract_osi_transwss.py
"""
import os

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
    n = len([f for f in os.listdir(f'{c}/pulsatile') if f.startswith('pulsatile_')])
    W = np.array([v2n(read(f'{c}/pulsatile/pulsatile_{k:03d}.vtu').GetPointData().GetArray('WSS'))
                  for k in range(n - SPC + 1, n + 1)])                 # (50, N, 3)
    mag = np.linalg.norm(W, axis=2)
    # wall = nodes ON the reference wall radius (with nonzero WSS). The |WSS| > 1e-6 test alone
    # also caught the first ring of fluid nodes one cell inside the wall, where svFSI writes a
    # tiny spurious WSS (~0.01 Pa vs ~5 Pa on the wall); their OSI/TransWSS are ratios of noise
    # and contaminated maps, maxima and areas, differently on every mesh (fixed 2026-11-20).
    r_ref = np.hypot(ref[:, 0], ref[:, 1])
    wall = (mag.mean(axis=0) > 1e-6) & (np.abs(r_ref - r_ref.max()) < 1e-6 * max(1.0, r_ref.max()))
    p = ref[wall]
    w = W[:, wall]
    th = (np.arctan2(p[:, 0], p[:, 1]) + 2 * np.pi) % (2 * np.pi)
    tau_mean = w.mean(axis=0)
    tmm = np.linalg.norm(tau_mean, axis=1)
    mom = np.linalg.norm(w, axis=2).mean(axis=0)
    osi = np.nan_to_num(np.where(mom > 1e-12, 0.5 * (1 - tmm / mom), 0.0))
    nrm = np.stack([np.sin(th), np.cos(th), np.zeros_like(th)], axis=1)
    tdir = tau_mean / np.where(tmm < 1e-12, 1.0, tmm)[:, None]
    nperp = np.cross(nrm, tdir)
    trans = np.nan_to_num(np.abs(np.einsum('tnc,nc->tn', w, nperp)).mean(axis=0) / mom)
    np.savez(f'{c}/osi_transwss_lastcycle.npz', z=p[:, 2], theta_deg=np.degrees(th),
             osi=osi, transwss=trans, tawss=mom)        # tawss = <|tau|> [kg/(mm s^2)]; TransWSS = transwss * tawss
    print(f'{c}: wall {wall.sum()}, OSI [{osi.min():.3e}, {osi.max():.4f}], '
          f'TransWSS [{trans.min():.3e}, {trans.max():.4f}]')
