"""Build a standalone fluid-only svFSI case on an evolved (G&R) geometry.

Mirrors svfsi.py's set_fluid(): the reference fluid mesh and its start/end/
interface faces are warped by the converged tube Displacement (nearest-point
map tube -> fluid, as svfsi.map_ids does) and written as fluid.vtu,
start.vtp, end.vtp, interface.vtp next to an in_svfsi/fluid.xml derived from
in_svfsi_plus/pulsatile_full_accumulator[_10x].xml.

Differences from the in-loop fluid solve (deliberate, for a standalone run):
  * Continue_previous_simulation = 0 (start from rest) and N cycles so the
    flow reaches a periodic state; reductions use the last 50-step cycle.
  * flow=steady: inflow is a constant equal to the pulsatile waveform's mean.

Run inside the fsg-dev container (needs vtk, scipy):
    python3 build_case.py --tube <tube_XXX.vtu> --flow {steady,1x,10x}
                          --cycles N --out <case_dir>
"""
import argparse
import os
import re
import shutil

import numpy as np
import scipy.spatial
import vtk
from vtk.util.numpy_support import numpy_to_vtk as n2v
from vtk.util.numpy_support import vtk_to_numpy as v2n

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # /svFSGe
# Reference mesh: identical (md5) fluid mesh for all fsg_full_coarse runs; the
# averaged-WSS run folder was trimmed, so take faces/tube from the ksKi0.2 run.
REF = os.path.join(ROOT, 'partitioned_pulsatile_uber_robin_vanilla_10xhr_ksKi0.2_2026-10-27_14-19-59.737209')
IN_SVFSI = os.path.join(ROOT, 'in_svfsi_plus')
STEPS_PER_CYCLE = 50
P0 = 13.9868  # outlet pressure, p0 * p_vec[t] with fmax = 1 (all loads)


def read(fn):
    r = vtk.vtkXMLUnstructuredGridReader() if fn.endswith('.vtu') else vtk.vtkXMLPolyDataReader()
    r.SetFileName(fn)
    r.Update()
    return r.GetOutput()


def write(fn, geo):
    w = vtk.vtkXMLUnstructuredGridWriter() if fn.endswith('.vtu') else vtk.vtkXMLPolyDataWriter()
    w.SetFileName(fn)
    w.SetInputData(geo)
    w.Write()


def warp(geo, disp):
    arr = n2v(disp)
    arr.SetName('Displacement')
    geo.GetPointData().AddArray(arr)
    geo.GetPointData().SetActiveVectors('Displacement')
    w = vtk.vtkWarpVector()
    w.SetInputData(geo)
    w.Update()
    return w.GetOutput()


def interp_disp(p_src, d_src, p_dst, r_in):
    """Displacement of one tube mesh's nodes (refinement study: coarse G&R geometry) on the nodes
    of another tube mesh (medium CFD mesh), smooth: the wall displacement (nodes at the reference
    inner radius r_in, a structured z x theta grid) is fitted with a theta-periodic bicubic spline
    in cylindrical components (u_r, u_theta, u_z); it passes exactly through the source wall nodes.
    Fluid-interior nodes get the wall value at their (theta, z) scaled by r / r_in (only the wall
    shape matters for the flow; this keeps the mesh smooth and the centreline fixed); nodes
    outside the wall (solid layer, unused by the fluid case) get the wall value.
    Replaces a Delaunay-linear interpolation whose irregular kinks put spurious WSS ripples on the
    finer mesh (2026-11-20)."""
    from scipy.interpolate import RectBivariateSpline

    def cyl(p):
        return np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 0], p[:, 1]), p[:, 2]   # theta 0 = +y

    r_s, th_s, z_s = cyl(p_src)
    wall = np.abs(r_s - r_in) < 1e-6 * max(1.0, r_in)
    zs, ths = np.round(z_s[wall], 9), np.round(th_s[wall], 9)
    zg, tg = np.unique(zs), np.unique(ths)
    assert wall.sum() == len(zg) * len(tg), 'source wall nodes are not a structured z x theta grid'
    iz, it = np.searchsorted(zg, zs), np.searchsorted(tg, ths)
    th_w = th_s[wall]
    d = d_src[wall]
    comps = np.c_[d[:, 0] * np.sin(th_w) + d[:, 1] * np.cos(th_w),                 # u_r
                  d[:, 0] * np.cos(th_w) - d[:, 1] * np.sin(th_w),                 # u_theta
                  d[:, 2]]                                                         # u_z
    grid = np.zeros((len(zg), len(tg), 3))
    grid[iz, it] = comps
    pad = 4                                                                        # periodic padding in theta
    tp = np.r_[tg[-pad:] - 2 * np.pi, tg, tg[:pad] + 2 * np.pi]
    gp = np.concatenate([grid[:, -pad:], grid, grid[:, :pad]], axis=1)
    spl = [RectBivariateSpline(zg, tp, gp[:, :, k], kx=3, ky=3, s=0) for k in range(3)]

    r_d, th_d, z_d = cyl(p_dst)
    ur, ut, uz = (sp.ev(z_d, th_d) for sp in spl)
    scale = np.clip(r_d / r_in, 0.0, 1.0)
    ur, ut, uz = ur * scale, ut * scale, uz * scale
    out = np.c_[ur * np.sin(th_d) + ut * np.cos(th_d), ur * np.cos(th_d) - ut * np.sin(th_d), uz]
    on_src = np.abs(np.hypot(p_dst[:, 0], p_dst[:, 1]) - r_in) < 1e-6 * max(1.0, r_in)
    print(f'spline-interpolated displacement onto {len(p_dst)} nodes ({on_src.sum()} wall nodes) from a '
          f'{len(zg)} x {len(tg)} wall grid; max |u| src wall {np.linalg.norm(d, axis=1).max():.4f} '
          f'dst wall {np.linalg.norm(out[on_src], axis=1).max():.4f}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tube', required=True)
    ap.add_argument('--flow', required=True, choices=['steady', '1x', '10x'])
    ap.add_argument('--cycles', type=int, default=6)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmpl', default=None,
                    help='svFSI XML template in in_svfsi_plus/ (default: pulsatile_full_accumulator[_10x].xml; '
                         'pulsatile_full_accumulator_10x_wall.xml adds TAWSS/OSI/TransWSS reductions)')
    ap.add_argument('--save-every', type=int, default=None,
                    help='Increment_in_saving_VTK_files (default: template value, 1 = every step); with the '
                         '_wall template the wall indices come from the reductions, so e.g. 50 saves one VTU per cycle')
    ap.add_argument('--restart-every', type=int, default=None,
                    help='Increment_in_saving_restart_files (default: template value, 1); large meshes: e.g. 50')
    ap.add_argument('--ref', default=REF,
                    help='run folder whose mesh_tube_fsi/ + in_petsc/ define the reference '
                         'mesh (default: the coarse ksKi0.2 run; use the medium run for medium)')
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, 'in_svfsi'), exist_ok=True)

    # --- geometry --------------------------------------------------------
    tube = read(a.tube)
    ref_tube = read(os.path.join(a.ref, 'mesh_tube_fsi', 'tube.vtu'))
    p_tube = v2n(tube.GetPoints().GetData())
    p_ref = v2n(ref_tube.GetPoints().GetData())
    disp = v2n(tube.GetPointData().GetArray('Displacement'))
    if p_tube.shape == p_ref.shape and np.abs(p_tube - p_ref).max() < 1e-10:
        print('tube is on the reference mesh: displacement used as is')
    else:
        # geometry from another mesh (refinement study: coarse G&R geometry, medium CFD mesh)
        fl = v2n(read(os.path.join(a.ref, 'mesh_tube_fsi', 'fluid', 'mesh-complete.mesh.vtu')).GetPoints().GetData())
        r_in = np.hypot(fl[:, 0], fl[:, 1]).max()                      # reference inner wall radius
        disp = interp_disp(p_tube, disp, p_ref, r_in)
        p_tube = p_ref
    tree = scipy.spatial.KDTree(p_tube)

    fdir = os.path.join(a.ref, 'mesh_tube_fsi', 'fluid')
    parts = {'fluid.vtu': os.path.join(fdir, 'mesh-complete.mesh.vtu')}
    for s in ['start', 'end', 'interface']:
        parts[s + '.vtp'] = os.path.join(fdir, 'mesh-surfaces', s + '.vtp')
    for name, src in parts.items():
        geo = read(src)
        dist, idx = tree.query(v2n(geo.GetPoints().GetData()))
        assert dist.max() < 1e-8, f'{name}: point map distance {dist.max()}'
        write(os.path.join(a.out, name), warp(geo, disp[idx]))

    # --- inputs ----------------------------------------------------------
    shutil.copytree(os.path.join(a.ref, 'in_petsc'), os.path.join(a.out, 'in_petsc'),
                    dirs_exist_ok=True)
    with open(os.path.join(a.out, 'steady_pressure.dat'), 'w') as f:
        f.write(f'2 1\n0.0 {P0}\n9999999.0 {P0}\n')

    tmpl = a.tmpl or ('pulsatile_full_accumulator_10x.xml' if a.flow == '10x' else 'pulsatile_full_accumulator.xml')
    flow_file = 'pulsatile_flow_10x.dat' if a.flow == '10x' else 'pulsatile_flow.dat'
    shutil.copy(os.path.join(IN_SVFSI, flow_file), a.out)
    xml = open(os.path.join(IN_SVFSI, tmpl)).read()

    n_steps = a.cycles * STEPS_PER_CYCLE
    xml = re.sub(r'<Continue_previous_simulation>\s*\d+\s*<',
                 '<Continue_previous_simulation> 0 <', xml)
    for tag in ['Number_of_time_steps', 'Number_of_new_time_steps']:
        xml = re.sub(rf'<{tag}>\s*\d+\s*</{tag}>', f'<{tag}> {n_steps} </{tag}>', xml)

    if a.save_every:
        xml, k = re.subn(r'<Increment_in_saving_VTK_files>\s*\d+\s*<',
                         f'<Increment_in_saving_VTK_files> {a.save_every} <', xml)
        assert k == 1, 'Increment_in_saving_VTK_files not found in template'

    if a.restart_every:
        xml, k = re.subn(r'<Increment_in_saving_restart_files>\s*\d+\s*<',
                         f'<Increment_in_saving_restart_files> {a.restart_every} <', xml)
        assert k == 1, 'Increment_in_saving_restart_files not found in template'

    if a.flow == 'steady':
        d = np.loadtxt(os.path.join(IN_SVFSI, flow_file), skiprows=1)
        q_mean = np.trapz(d[:, 1], d[:, 0]) / d[-1, 0]
        old = (f'<Temporal_values_file_path> {flow_file} </Temporal_values_file_path>\n'
               '      <Time_dependence> Unsteady </Time_dependence>')
        assert old in xml, 'inflow BC block not found in template'
        xml = xml.replace(old, f'<Time_dependence> Steady </Time_dependence>\n'
                               f'      <Value> {q_mean:.6f} </Value>')
        print(f'steady inflow = waveform mean = {q_mean:.6f}')

    with open(os.path.join(a.out, 'in_svfsi', 'fluid.xml'), 'w') as f:
        f.write(xml)
    print(f'built {a.out}: tube={a.tube} flow={a.flow} steps={n_steps}')


if __name__ == '__main__':
    main()
