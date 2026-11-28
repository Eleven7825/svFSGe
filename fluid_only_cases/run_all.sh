#!/usr/bin/env bash
# Fluid-only svFSI runs on evolved geometries (progress report 2026-11-11).
#   c1  averaged-WSS geometry (load 10)   steady inflow = pulsatile mean
#   c2  averaged-WSS geometry (load 10)   pulsatile, standard hr  (re-run of existing case)
#   c3  averaged-WSS geometry (load 10)   pulsatile, 10x hr
#   c4  ksKi0.2 10x hr geometry (load 10) pulsatile, 10x hr       (re-run of existing case)
# Each pulsatile case: 6 cycles x 50 steps from rest; steady: 2 x 50 steps.
# Host path /home/shiyi/dockers/svFSGe == container /svFSGe.
set -euo pipefail
cd "$(dirname "$0")"
C=/svFSGe/fluid_only_cases
A=/svFSGe/partitioned_pulsatile_uber_robin_averaged_wss_2026-09-26_21-33-30.617851/converged/tube_010.vtu
K=/svFSGe/partitioned_pulsatile_uber_robin_vanilla_10xhr_ksKi0.2_2026-10-27_14-19-59.737209/partitioned/converged/tube_010.vtu
NP=${NP:-4}

build() {  # name tube flow cycles
  rm -rf "$1"
  docker exec -w $C fsg-dev python3 build_case.py --tube "$2" --flow "$3" --cycles "$4" --out "$1"
}
run() {  # name
  local t0=$(date +%s)
  docker exec -w "$C/$1" fsg-dev bash -lc \
    "mpiexec -np $NP /svfsi/svFSI-build/bin/svFSI in_svfsi/fluid.xml > fluid.log 2>&1" \
    && echo "$1 done in $(( $(date +%s) - t0 )) s" || { echo "$1 FAILED (see $1/fluid.log)"; return 1; }
}

build c1_steady_avgwss       $A steady 2
build c2_pulsatile1x_avgwss  $A 1x     6
build c3_pulsatile10x_avgwss $A 10x    6
build c4_pulsatile10x_ksKi   $K 10x    6

# stale OpenMPI shm segments (see svfsi_docker.sh); nothing else runs in fsg-dev
docker exec fsg-dev bash -lc 'rm -f /dev/shm/sm_segment.* /dev/shm/vader_* 2>/dev/null' || true

run c1_steady_avgwss & run c3_pulsatile10x_avgwss & wait
run c2_pulsatile1x_avgwss & run c4_pulsatile10x_ksKi & wait
echo ALL DONE
