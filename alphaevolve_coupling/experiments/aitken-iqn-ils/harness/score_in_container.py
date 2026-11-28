#!/usr/bin/env python3
"""Scores one AlphaEvolve aitken-iqn-ils evaluation from on-disk artifacts
left by run_in_container.py. Robust to that process having been killed by
a timeout mid-run: reads whatever partial state exists rather than
requiring a clean finish.

Runs inside the fsg-dev container (needs meshio/vtk to read the VTU
files, which are only guaranteed present there).

    python3 score_in_container.py --workdir <dir> --result <result.json path>

This is a fork of experiments/coupling-schedule/harness/score_in_container.py
with ONE deliberate change to the score combination (everything else --
stability/accuracy/efficiency computation, the reference VTU comparison,
the atol/rtol calibration -- is identical): this experiment's seed is
already prog-uber-robin (the previous round's winner, accuracy=0.8080), so
matching its accuracy is no longer itself a differentiator -- what's being
searched for now is a CHEAPER way to reach that same accuracy bar, not a
more accurate one. Accordingly:

  - accuracy < UBER_ROBIN_ACCURACY  -> score = 0.0 (hard gate, not graded:
    a candidate that regresses accuracy below the established baseline is
    not a genuine improvement, no matter how cheap or stable it is).
  - accuracy >= UBER_ROBIN_ACCURACY -> score = efficiency alone (stability
    still implicitly gates efficiency to 0 unless s_final == 1.0 exactly,
    same as before -- see efficiency_score's caller).

UBER_ROBIN_ACCURACY = 0.8080 is prog-uber-robin's own recorded accuracy
(results/exp-steadfast-bullfinch/programs.json, breakdown insight:
"accuracy=0.8080"), the only precision that run's own scoring emitted (an
f"{accuracy:.4f}" format string -- the actual float has more digits than
were ever recorded). ACCURACY_EPS below absorbs exactly that rounding: a
candidate implementing the literal same algorithm should never fail the
gate purely because the stored threshold was truncated to 4 decimals.
"""
import argparse
import glob
import json
import math
import os

REFERENCE_VTU = "/svFSGe/test_reference/vanilla_tolfinal_n10/tube_010.vtu"
ATOL = RTOL = 1.0e-8   # Displacement CI tolerance, scripts/compare_results.py
CMIN, CMAX = 3, 200     # efficiency cost-curve endpoints (fluid-solve count)

UBER_ROBIN_ACCURACY = 0.8080   # prog-uber-robin's own recorded accuracy -- the bar
ACCURACY_EPS = 5.0e-5           # half the rounding unit of that 4-decimal record


def find_f_out(workdir):
    """fsg.py writes into <workdir>/<config name>_<timestamp>/, created
    fresh by FSG.__init__. There is exactly one such subdirectory per
    evaluation (one config.json per run); if none exists, the run never
    got far enough to instantiate FSG at all."""
    candidates = [d for d in glob.glob(os.path.join(workdir, "*")) if os.path.isdir(d)]
    candidates = [d for d in candidates
                  if os.path.isdir(os.path.join(d, "partitioned"))
                  or os.path.isfile(os.path.join(d, "weak_omega_history.json"))]
    return sorted(candidates)[-1] if candidates else None


def load_s_final(f_out):
    if f_out is None:
        return 0.0
    hist_path = os.path.join(f_out, "weak_omega_history.json")
    if not os.path.isfile(hist_path):
        return 0.0
    with open(hist_path) as f:
        history = json.load(f)
    if not history:
        return 0.0
    return float(history[-1].get("s", 0.0))


def count_fluid_solves(f_out):
    if f_out is None:
        return 0
    return len(glob.glob(os.path.join(f_out, "partitioned", "fluid_*.log")))


def latest_converged_vtu(f_out):
    if f_out is None:
        return None
    matches = sorted(glob.glob(os.path.join(f_out, "partitioned", "converged", "tube_*.vtu")))
    return matches[-1] if matches else None


def displacement_accuracy(test_vtu_path):
    import meshio
    import numpy as np

    ref_disp = meshio.read(REFERENCE_VTU).point_data["Displacement"].astype(float).flatten()
    test_disp = meshio.read(test_vtu_path).point_data["Displacement"].astype(float).flatten()
    if test_disp.shape != ref_disp.shape:
        raise ValueError(f"shape mismatch: test={test_disp.shape} ref={ref_disp.shape}")

    ref_abs = np.abs(ref_disp)
    denom = ATOL + RTOL * ref_abs

    def mean_err(diff):
        return float(np.mean(np.maximum(0.0, (diff - ATOL - RTOL * ref_abs) / denom)))

    err = mean_err(np.abs(test_disp - ref_disp))

    # calibrate k from the same reference data: a uniform 5% relative
    # error (diff == 0.05*|ref|) should score exp(-k*err5) == 0.65
    err5 = mean_err(0.05 * ref_abs)
    k = -math.log(0.65) / err5 if err5 > 0 else 0.0

    return math.exp(-k * err)


def efficiency_score(cost):
    if cost <= 0:
        return 0.0
    raw = 1.0 - math.log(cost / CMIN) / math.log(CMAX / CMIN)
    return max(0.0, min(raw, 1.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    f_out = find_f_out(args.workdir)

    s_final = load_s_final(f_out)
    stability = max(0.0, min(s_final, 1.0))

    fluid_count = count_fluid_solves(f_out)
    full_insult_reached = abs(s_final - 1.0) < 1e-9
    efficiency = efficiency_score(fluid_count) if full_insult_reached else 0.0

    insights = []
    vtu_path = latest_converged_vtu(f_out)
    if vtu_path is not None:
        try:
            accuracy = displacement_accuracy(vtu_path)
        except Exception as exc:
            accuracy = 0.0
            insights.append({"label": "accuracy_error", "text": str(exc)})
    else:
        accuracy = 0.0
        insights.append({"label": "no_state",
                          "text": "no converged tube_*.vtu found; run failed before "
                                   "completing any load step"})

    accuracy_gate_passed = accuracy >= (UBER_ROBIN_ACCURACY - ACCURACY_EPS)
    overall = efficiency if accuracy_gate_passed else 0.0

    insights.append({
        "label": "breakdown",
        "text": (f"s_final={s_final:.4f} stability={stability:.4f} "
                 f"accuracy={accuracy:.4f} accuracy_gate_passed={accuracy_gate_passed} "
                 f"(bar={UBER_ROBIN_ACCURACY:.4f}) fluid_solves={fluid_count} "
                 f"efficiency={efficiency:.4f} full_insult_reached={full_insult_reached} "
                 f"score={overall:.4f}"),
    })

    with open(args.result, "w") as f:
        json.dump({"score": overall, "insights": insights}, f, indent=2)


if __name__ == "__main__":
    main()
