#!/usr/bin/env python3
"""Fluid Newton/linear-solver stats per G&R load from an svFSGe FSG slurm log.
    python3 newton_by_load.py slurm-<job>.out [...]
Fluid NS lines are assigned to the coupling pass whose '[uber_robin] t<T> n<N>' line follows them.
'steps@max' = time steps that used Max_iterations (10); 'unconv' = of those, accepted without
Ri/R0 or Ri/R1 <= 1e-6; 'ls!' = linear solves flagged not converged."""
import re, sys
LINE = re.compile(r'^ NS (\d+)-(\d+)(s?)\s+\S+\s+[\[!]\s*-?\d+ (\S+) (\S+) \S+\s*[\]!]\s+([\[!])\s*(\d+)')
PASS = re.compile(r'\[uber_robin\S*\] t(\d+) n(\d+)')
MAXIT, TOL = 10, 1e-6
for fn in sys.argv[1:]:
    loads, cur, last = {}, {}, None
    def close(t):
        L = loads.setdefault(t, dict(passes=0, steps=0, its=0, itmax=0, atmax=0, unconv=0, ls=0, lsmax=0))
        L['passes'] += 1
        for ts, (it, r1, r0, acc) in cur.items():
            L['steps'] += 1; L['its'] += it; L['itmax'] = max(L['itmax'], it)
            L['atmax'] += it >= MAXIT
            L['unconv'] += acc and not (r0 <= TOL or r1 <= TOL)
        cur.clear()
    lsf = lsm = 0
    for ln in open(fn, errors='replace'):
        m = LINE.match(ln)
        if m:
            cur[int(m.group(1))] = (int(m.group(2)), float(m.group(4)), float(m.group(5)), m.group(3) == 's')
            lsf += m.group(6) == '!'; lsm = max(lsm, int(m.group(7)))
            continue
        p = PASS.search(ln)
        if p and cur:
            t = int(p.group(1)); close(t)
            loads[t]['ls'] += lsf; loads[t]['lsmax'] = max(loads[t]['lsmax'], lsm); lsf = lsm = 0
    if cur:
        close('crash'); loads['crash']['ls'] += lsf; loads['crash']['lsmax'] = lsm
    print(f'== {fn}')
    print('  load passes  steps  mean_it  max_it  steps@max  unconv  ls!  max_lsIt')
    for t, L in loads.items():
        print(f'  {str(t):>5} {L["passes"]:5d} {L["steps"]:6d} {L["its"] / max(L["steps"], 1):8.2f} {L["itmax"]:7d} '
              f'{L["atmax"]:9d} {L["unconv"]:7d} {L["ls"]:4d} {L["lsmax"]:9d}')
