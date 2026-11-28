"""Render the last solid_out_*.vtu of a partitioned run to a PNG using a ParaView state.

Usage:
    pvpython scripts/render_paraview_snapshot.py <run_dir> [state.pvsm]

The state defaults to paraview_visualize.pvsm at the repo root. Its reader is
re-pointed at <run_dir>/partitioned/solid_out_*.vtu, and the image is saved to
<run_dir>/paraview_visualize.png.
"""
import sys
import glob
import os
from paraview.simple import *

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

run_dir = sys.argv[1]
state = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO_ROOT, 'paraview_visualize.pvsm')

LoadState(state)

reader = None
for name, src in GetSources().items():
    if src.__class__.__name__ == 'XMLUnstructuredGridReader':
        reader = src
        break
if reader is None:
    raise RuntimeError('No XMLUnstructuredGridReader found in state')

files = sorted(glob.glob(os.path.join(run_dir, 'partitioned', 'solid_out_*.vtu')))
if not files:
    raise RuntimeError(f'No solid_out_*.vtu files found under {run_dir}/partitioned')
print(f'Found {len(files)} files, last: {files[-1]}')

reader.FileName = files
reader.UpdatePipeline()

view = GetActiveView()
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
scene.GoToLast()
Render(view)

out_path = os.path.join(run_dir, 'paraview_visualize.png')
SaveScreenshot(out_path, view)
print(f'Saved: {out_path}')
