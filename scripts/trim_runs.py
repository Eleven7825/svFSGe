#!/usr/bin/env python3
"""Trim old svFSGe run folders: drop per-time-step fluid output, keep results.

    python3 scripts/trim_runs.py 'partitioned_2026-0[2-6]-*'            # dry run (default)
    python3 scripts/trim_runs.py 'partitioned_2026-0[2-6]-*' --apply    # actually delete
    python3 scripts/trim_runs.py <glob> --keep-last 100

Only the fluid output folders are touched: immediate subfolders named in --dirs (default
pulsatile, steady) that contain numbered svFSI restart files (stFile_<N>.bin). Solid / mesh
per-pass outputs (gr_restart/, mesh/) are small and kept. In each fluid folder it deletes
  * every numbered restart file stFile_<N>.bin   (stFile_last.bin is kept)
  * numbered time-step results <prefix>_<N>.vtu/.vtp except the last --keep-last (default 100
    = 2 cycles x 50 steps, enough to recompute OSI / TransWSS)
Everything else is kept: partitioned/ (converged tubes, per-pass outputs), partitioned.json,
logs (histor.dat, B_NS_*.txt), inputs, meshes, archive/, post/.
Run from the svFSGe root (globs are relative to it). Prints per-run and total space freed.
"""
import argparse
import glob
import os
import re

STFILE = re.compile(r'^stFile_(\d+)\.bin$')
STEP = re.compile(r'^(.+)_(\d+)\.(vtu|vtp)$')


def fmt(b):
    return f'{b / 1024 ** 3:8.1f} GiB'


def trim_dir(d, keep_last, apply):
    names = os.listdir(d)
    doomed = [n for n in names if STFILE.match(n)]
    by_prefix = {}
    for n in names:
        m = STEP.match(n)
        if m:
            by_prefix.setdefault((m.group(1), m.group(3)), []).append((int(m.group(2)), n))
    kept_steps = 0
    for files in by_prefix.values():
        files.sort()
        doomed += [n for _, n in files[:-keep_last]] if len(files) > keep_last else []
        kept_steps += min(len(files), keep_last)
    size = 0
    for n in doomed:
        p = os.path.join(d, n)
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            continue
        # hard-linked files (e.g. stFile_last.bin <-> last stFile_N) only free space once
        size += st.st_size if st.st_nlink == 1 else 0
        if apply:
            os.remove(p)
    return len(doomed), size, kept_steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pattern', help="run-folder glob, e.g. 'partitioned_2026-0[2-6]-*' (quote it)")
    ap.add_argument('--keep-last', type=int, default=100)
    ap.add_argument('--apply', action='store_true', help='delete (default: dry run)')
    ap.add_argument('--dirs', default='pulsatile,steady', help='fluid output subfolder names')
    a = ap.parse_args()
    runs = sorted(r for r in glob.glob(a.pattern) if os.path.isdir(r))
    if not runs:
        raise SystemExit(f'no run folders match {a.pattern!r}')
    print(('APPLYING' if a.apply else 'DRY RUN (nothing deleted; add --apply)') +
          f': {len(runs)} run folders, keep last {a.keep_last} time steps per fluid output folder\n')
    total_n = total_b = 0
    for r in runs:
        n_run = b_run = 0
        dirs = []
        for sub in sorted(os.listdir(r)):
            if sub not in a.dirs.split(','):
                continue
            d = os.path.join(r, sub)
            if os.path.isdir(d) and not os.path.islink(d) and any(STFILE.match(f) for f in os.listdir(d)):
                n, b, k = trim_dir(d, a.keep_last, a.apply)
                n_run += n; b_run += b
                dirs.append(f'{sub}/ ({n} files, kept {k} steps)')
        total_n += n_run; total_b += b_run
        print(f'{fmt(b_run)}  {r}  ' + ('; '.join(dirs) if dirs else '(no fluid output folder)'))
    print(f'\n{fmt(total_b)}  total, {total_n} files ' + ('deleted' if a.apply else 'would be deleted'))


if __name__ == '__main__':
    main()
