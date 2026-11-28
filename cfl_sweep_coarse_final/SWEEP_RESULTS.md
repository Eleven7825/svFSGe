# Pulsatile timestep sweep — coarse mesh, final geometry

Standalone `svFSI` runs (no `fsg.py`), same solver settings as
`in_svfsi_plus/pulsatile_full.xml`, same fixed final (fully G&R-loaded)
coarse-mesh geometry for all runs. Only `Time_step_size` /
`Number_of_time_steps` varied, keeping the cardiac period fixed at 0.952 s
and 2 cycles total. WSS statistics computed over the last cycle only.

## Results

| steps/cycle | total timesteps | peak velocity (mm/s) | TAWSS mean error vs. steps_200 | amplitude mean error vs. steps_200 |
|---|---|---|---|---|
| 200 (baseline) | 400 | 2086.40 | — | — |
| 100 | 200 | 2086.40 | 0.00% | 0.10% |
| 50 | 100 | 2086.40 | 0.03% | 0.19% |
| 25 | 50 | 2052.91 (−1.6%) | 0.19% | 2.56% |
| 10 | 20 | 1867.53 (−10.5%) | 0.12% | 6.87% |
| 5 | 10 | 1786.03 (−14.4%) | 11.27% | 13.35% |

(Errors are pointwise-mean relative error against the steps_200 baseline,
same coarse mesh so node correspondence is exact across all runs.)

## Takeaway

- **`magnitude` (real TAWSS, mean-then-magnitude)** is robust down to
  **10 steps/cycle** (20× fewer than current 200) with <0.4% error. Breaks
  down only at 5 steps/cycle (~11% error, waveform aliasing).
- **`amplitude` (peak-to-peak of `‖WSS‖`)** is far more sensitive since it
  depends on sampling the true systolic peak. Safe down to **50
  steps/cycle** (4× fewer, <0.2% error); noticeable drift at 25
  steps/cycle (~2.6% error, and peak velocity itself already undershot by
  1.6% there); unreliable below that.

## Files

- `setup_sweep.py` — builds the six step-count configs from the final
  geometry + shared XML template
- `postprocess_sweep.py` — computes TAWSS/amplitude per point over the
  last cycle and the relative-error comparison above
- `plot_sweep.py` — generates `sweep_error_vs_steps.png`
- `sweep_summary.json` — full numeric results
