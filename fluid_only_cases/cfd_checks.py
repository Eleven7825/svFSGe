#!/usr/bin/env python3
"""Standard CFD sanity checks for svFSI fluid runs (fluid-only refinement cases and FSG logs).

    python3 cfd_checks.py <case_dir> [...]            # case_dir holds fluid.log, in_svfsi/fluid.xml,
                                                      # start.vtp, end.vtp, interface.vtp, pulsatile/
    python3 cfd_checks.py --log-only <svFSI log> ...  # Newton / linear-solver checks only

svFSI log line (output.cpp / pic.cpp):
  NS <time step>-<Newton it>[s] <wall time>  [dB Ri/R1 Ri/R0 R/Ri]  [lsIt lsdB %t]
    dB    = 20 log10(Ri/R1); '!' brackets if > 20 dB (residual grew 10x vs the step's 1st iteration)
    Ri/R1 = Newton residual / residual at the first iteration of this time step
    Ri/R0 = Newton residual / R0, the residual of the very first iteration of the whole run
    R/Ri  = linear solver final / initial residual for this Newton iteration's solve
    lsIt  = linear-solver (KSP) iterations, lsdB = 10 ln(R/Ri), %t = % of the iteration's time in KSP
    second bracket '!' = KSP did not converge (KSPConvergedReason <= 0: max_it hit or breakdown)
    's'   = results of this time step were saved (VTU/restart output), NOT a convergence flag: runs that save
            every step show it on every step's last line, runs without per-step output almost never.
            svFSI moves on when Ri/R0 <= tol or Ri/R1 <= tol (after Min_iterations) OR when Max_iterations is
            reached -- in that case the step is accepted UNCONVERGED, silently.
"""
import glob
import os
import re
import sys

import numpy as np

LINE = re.compile(r'^ NS (\d+)-(\d+)(s?)\s+(\S+)\s+([\[!])\s*(-?\d+) (\S+) (\S+) (\S+)\s*[\]!]\s+([\[!])\s*(-?\d+) (-?\d+) (-?\d+)\s*[\]!]')


def xml_val(xml, tag, default=None):
    m = re.search(rf'<{tag}>\s*([^<]+?)\s*</{tag}>', xml)
    return m.group(1) if m else default


def parse_log(fn, tol, max_it, ls_max=1000):
    steps = {}
    with open(fn, errors='replace') as f:
        for ln in f:
            m = LINE.match(ln)
            if not m:
                continue
            ts, it = int(m.group(1)), int(m.group(2))
            rec = dict(it=it, acc=m.group(3) == 's', grow=m.group(5) == '!', r1=float(m.group(7)),
                       r0=float(m.group(8)), lsr=float(m.group(9)), lsfail=m.group(10) == '!',
                       lsit=int(m.group(11)))
            steps.setdefault(ts, []).append(rec)
    n_it, unconv, lsfail, lsmax, grow, nan = [], [], 0, 0, 0, []
    ls_its = []
    for ts, recs in steps.items():
        last = recs[-1]
        n_it.append(last['it'])
        conv = (last['r0'] <= tol) or (last['r1'] <= tol)
        if last['it'] >= max_it and not conv:          # hit Max_iterations without reaching the tolerance
            unconv.append((ts, last['it'], last['r0']))
        for r in recs:
            lsfail += r['lsfail']
            lsmax += r['lsit'] >= ls_max
            grow += r['grow']
            ls_its.append(r['lsit'])
            if not np.isfinite(r['r0']) or not np.isfinite(r['lsr']):
                nan.append(ts)
    n_it = np.array(n_it)
    return dict(n_steps=len(steps), it_mean=n_it.mean() if len(n_it) else 0, it_max=n_it.max() if len(n_it) else 0,
                at_max=int((n_it >= max_it).sum()), unconv=unconv, lsfail=lsfail, lsmax=lsmax,
                ls_max_seen=max(ls_its) if ls_its else 0, ls_mean=np.mean(ls_its) if ls_its else 0,
                grow=grow, nan=sorted(set(nan)), n_ls=len(ls_its))


# ---------------------------------------------------------------- field checks (need vtk)
def field_checks(case, dt, spc):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy as v2n

    def rd(fn):
        r = vtk.vtkXMLUnstructuredGridReader() if fn.endswith('.vtu') else vtk.vtkXMLPolyDataReader()
        r.SetFileName(fn); r.Update(); return r.GetOutput()

    vol = rd(os.path.join(case, 'fluid.vtu'))
    gid = v2n(vol.GetPointData().GetArray('GlobalNodeID'))
    g2l = np.full(gid.max() + 1, -1); g2l[gid] = np.arange(len(gid))
    X = v2n(vol.GetPoints().GetData())
    ctr = X.mean(axis=0)

    def face(name):
        s = rd(os.path.join(case, name))
        p = v2n(s.GetPoints().GetData())
        idx = g2l[v2n(s.GetPointData().GetArray('GlobalNodeID'))]
        q = v2n(s.GetPolys().GetConnectivityArray()).reshape(s.GetNumberOfCells(), -1)  # tri or quad
        a, b, c = p[q[:, 0]], p[q[:, 1]], p[q[:, 2]]
        d = p[q[:, 3]] if q.shape[1] == 4 else a
        n2 = np.cross(c - a, d - b) / 2 if q.shape[1] == 4 else np.cross(b - a, c - a) / 2  # area-weighted normal
        cen = p[q].mean(axis=1)
        tri = q
        out = np.sign(np.einsum('ij,ij->i', n2, cen - ctr)) if name == 'interface.vtp' else \
            np.sign(np.dot(n2.sum(0), p.mean(0) - ctr))
        n2 = n2 * (out[:, None] if np.ndim(out) else out)
        return idx[tri], n2, np.linalg.norm(n2, axis=1)

    faces = {k: face(k + '.vtp') for k in ('start', 'end', 'interface')}

    # min edge length per cell (linear hex: VTK node order 0-3 bottom, 4-7 top; or tet)
    cells = v2n(vol.GetCells().GetConnectivityArray()).reshape(vol.GetNumberOfCells(), -1)
    P = X[cells]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)] \
        if cells.shape[1] == 8 else [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    h = np.min([np.linalg.norm(P[:, i] - P[:, j], axis=1) for i, j in edges], axis=0)

    files = sorted(glob.glob(os.path.join(case, 'pulsatile', 'pulsatile_*.vtu')),
                   key=lambda f: int(re.findall(r'_(\d+)\.vtu', f)[0]))
    nst = int(re.findall(r'_(\d+)\.vtu', files[-1])[0])
    last = [f for f in files if int(re.findall(r'_(\d+)\.vtu', f)[0]) > nst - spc]
    prev = [f for f in files if nst - 2 * spc < int(re.findall(r'_(\d+)\.vtu', f)[0]) <= nst - spc]

    def flux(u, k):
        tri, n2, A = faces[k]
        un = np.einsum('ij,ij->i', u[tri].mean(axis=1), n2)
        return un.sum(), A[un < 0].sum() / A.sum(), un

    rows = []
    wall_nodes = np.unique(faces['interface'][0])
    per = []
    for fl, fp in zip(last, prev):
        g = rd(fl)
        u = v2n(g.GetPointData().GetArray('Velocity'))
        q_in, _, _ = flux(u, 'start'); q_out, back, _ = flux(u, 'end'); q_w, _, _ = flux(u, 'interface')
        # directional CFL: max over cell edges e of |u_cell . e| dt / |e|^2 (flow-aligned spacing)
        uc = u[cells].mean(axis=1)
        cfl = np.max([np.abs(np.einsum('ij,ij->i', uc, P[:, j] - P[:, i])) * dt /
                      np.einsum('ij,ij->i', P[:, j] - P[:, i], P[:, j] - P[:, i]) for i, j in edges], axis=0)
        rows.append((q_in, q_out, q_w, back, cfl.max(), np.percentile(cfl, 99), np.linalg.norm(u, axis=1).max()))
        w1 = v2n(g.GetPointData().GetArray('WSS'))[wall_nodes]
        w0 = v2n(rd(fp).GetPointData().GetArray('WSS'))[wall_nodes]
        per.append(np.linalg.norm(w1 - w0) / max(np.linalg.norm(w1), 1e-30))
    R = np.array(rows)
    imb = np.abs(R[:, 0] + R[:, 1]) / np.abs(R[:, 0]).max()
    return dict(q_in_mean=R[:, 0].mean(), q_in_peak=np.abs(R[:, 0]).max(), u_peak=R[:, 6].max(), imb_max=imb.max(), wall_leak=np.abs(R[:, 2]).max() / np.abs(R[:, 0]).max(),
                back_max=R[:, 3].max(), back_steps=int((R[:, 3] > 0.01).sum()), n_cyc=len(R),
                cfl_max=R[:, 4].max(), cfl_p99=R[:, 5].max(), h_min=h.min(), h_med=np.median(h),
                per_wss=max(per) if per else np.nan, per_wss_mean=np.mean(per) if per else np.nan)


def main():
    args = sys.argv[1:]
    log_only = '--log-only' in args
    args = [a for a in args if a != '--log-only']
    for case in args:
        if log_only:
            L = parse_log(case, 1e-6, 10)
            name = case
        else:
            xml = open(os.path.join(case, 'in_svfsi', 'fluid.xml')).read()
            fx = xml.split('<Add_equation type="fluid"')[1]
            tol, max_it = float(xml_val(fx, 'Tolerance')), int(xml_val(fx, 'Max_iterations'))
            L = parse_log(os.path.join(case, 'fluid.log'), tol, max_it)
            name = case
        print(f'== {name}')
        print(f'  Newton: {L["n_steps"]} steps, iterations mean {L["it_mean"]:.1f} max {L["it_max"]}, '
              f'{L["at_max"]} steps reached Max_iterations, {len(L["unconv"])} accepted UNCONVERGED'
              + (f' (worst Ri/R0 {max(u[2] for u in L["unconv"]):.2e} at step '
                 f'{max(L["unconv"], key=lambda u: u[2])[0]})' if L['unconv'] else ''))
        print(f'  Linear: {L["n_ls"]} solves, lsIt mean {L["ls_mean"]:.0f} max {L["ls_max_seen"]}, '
              f'{L["lsmax"]} hit max_it (1000), {L["lsfail"]} not converged (! bracket), '
              f'{L["grow"]} residual-growth (>20 dB) iterations, NaN steps: {L["nan"][:5] or "none"}')
        if not log_only:
            dt = float(xml_val(xml, 'Time_step_size'))
            F = field_checks(case, dt, 50)
            print(f'  Last cycle ({F["n_cyc"]} steps): mean inflow {abs(F["q_in_mean"]):.0f} mm3/s, '
                  f'peak {F["q_in_peak"]:.0f} mm3/s, peak |u| {F["u_peak"]:.0f} mm/s, mass imbalance max {100 * F["imb_max"]:.2f} % of peak inflow, wall flux {100 * F["wall_leak"]:.1e} %')
            print(f'  Outlet backflow: max {100 * F["back_max"]:.1f} % of outlet area, '
                  f'{F["back_steps"]} steps with >1 %')
            print(f'  CFL (flow-aligned): max {F["cfl_max"]:.2f}, 99th pct {F["cfl_p99"]:.2f}  (h min {1e3 * F["h_min"]:.1f} um, '
                  f'median {1e3 * F["h_med"]:.0f} um, dt {dt * 1e3:.3f} ms)')
            print(f'  Periodicity (wall WSS, last vs previous cycle, same phase): max rel diff '
                  f'{100 * F["per_wss"]:.2f} %, mean {100 * F["per_wss_mean"]:.2f} %')


if __name__ == '__main__':
    main()
