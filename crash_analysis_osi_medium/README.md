# 2·OSI mechanosensing runs: coarse vs medium mesh

Status as of 2026-11-21. Covers every 2·OSI-sensing FSG run (`ksKi0.2`, 10× pulsatile flow,
`uber_robin` = "Inexact Continuation" coupling, 10 G&R loads), what settings each used, how it ended,
and how the fluid solver behaved.

## Common setup

| | |
|---|---|
| Config | `in_sim/partitioned_pulsatile_uber_robin_10xhr_ksKi0.2_osi_sens_scale<s>[_medium][suffix].json` |
| K_s | K_s = 1/(2 s): `scale1` = 0.5, `scale0.5` = 1, `scale0.25` = 2, `scale0.1` = 5 |
| Coupling | 10 loads; loads 1–9: 2 Aitken passes (`n_max_mid` 2, `tol_mid` 1e-4); final load: up to `n_max_final` passes to `tol_final_sub` 2e-5; ω₀ = ω_min = 0.1 |
| Fluid | svFSI, 2 cycles × 50 steps per call (dt = 1.904 ms), `Max_iterations` 10, `Tolerance` 1e-6, BiCGStab + block-Jacobi/ILU (`in_petsc/bcgs.inp`, rtol 1e-6, max 1000 its) |
| Meshes | coarse `fsg_full_coarse.json` (4 fluid procs); medium `fsg_full_medium.json` (16 fluid procs), 2× in every direction |

## Runs and outcomes

"Final load" = load 10. Residual = coupling `mean|r|` at the last pass (target 2e-5).

### Coarse mesh (reference, all converged)

| K_s | Run folder (date) | IQN switch | ω cap | Final load | Outcome |
|---|---|---|---|---|---|
| 0.5 | `osi_sens_scale1_2026-10-27_16-02-14` | pass 6 | none | 14 passes, 6.9e-6 | ✅ converged |
| 1 | `osi_sens_scale0.5_2026-11-02_15-09-13` | pass 6 | none | 15 passes, 7.6e-6 | ✅ converged |
| 2 | `osi_sens_scale0.25_2026-11-03_16-44-15` | pass 6 | none | 25 passes, 9.0e-6 | ✅ converged |
| 5 | `osi_sens_scale0.1_2026-11-03_16-59-59` | pass 6 | none | 16 passes, 7.5e-6 | ✅ converged |

### Medium mesh

| Round | Job | K_s | IQN switch | ω cap (final load) | Pass limit | Final load | Outcome |
|---|---|---|---|---|---|---|---|
| 1 original (11-19) | 33910471 | 0.5 | 6 | none | 30 | — | ❌ died at startup (concurrent mesh-generation race, since fixed) |
| | 33910472 | 1 | 6 | none | 30 | — | ⏱ 8 h time limit hit at load 9 |
| | 33910473 | 2 | 6 | none | 30 | 6 passes, 1.6e-2 | ❌ "solid failed" at pass 6 |
| | 33910474 | 5 | 6 | none | 30 | 3 passes, 1.0e-2 | ❌ "solid failed" at pass 3 |
| 2 cap (11-20 a) | 34059479–82 | all | 6 | 0.3 | 30 | — | ❌ killed: project storage quota full (not a solver failure) |
| 3 cap rerun (11-20 b) | 34085751 | 0.5 | 6 | 0.3 | 30 | 12 passes, 5.8e-6 | ✅ **converged** |
| | 34085752 | 1 | 6 | 0.3 | 30 | 9 passes | ❌ "solid failed" at pass 9 (**fluid failed first**, see below) |
| | 34085753 | 2 | 6 | 0.3 | 30 | 8 passes, 6.9e-3 | ❌ "solid failed" at pass 8 (genuine solid failure) |
| | 34085754 | 5 | 6 | 0.3 | 30 | 9 passes | ❌ fluid blew up (NaN) at pass 8, solid failed at pass 9 |
| 4 no IQN (11-21) | 34097255 | 1 | off (1000) | 0.3 | 30 | 30 passes, 7.5e-3 | ⚠️ pass limit; residual falling ~4 %/pass, far from target |
| | 34097256 | 2 | off | 0.3 | 30 | 16 passes, 6.7e-3 → NaN | ❌ fluid linear-solver breakdown → NaN at pass 16 |
| | 34097257 | 5 | off | 0.3 | 30 | 30 passes, 1.1e-4 | ⚠️ pass limit; 5× above target, falling ~13 %/pass (≈12 more passes) |
| 5 (running) | 34148824 | 1 | off | **0.5** | **50** | — | ⏳ running |

**Caution:** when the pass limit is reached the run is accepted anyway. It writes `tube_010.vtu`
and `uber_robin_history.json` records `converged: True`. Jobs 34097255 and 34097257 look finished
on disk but **did not converge**.

## Fluid solver behaviour

Reading svFSI log lines: `NS <step>-<it>[s]  <time>  [dB Ri/R1 Ri/R0 R/Ri]  [lsIt lsdB %t]`.
Ri/R0 is the Newton residual relative to the run's first residual. A `!` in the first bracket means
the residual grew more than 20 dB within the step; a `!` in the second means the linear solve did not
converge. `s` means the step was accepted. **svFSI also accepts a step that reaches Max_iterations
(10) without converging, with no warning.**

Tools: `fluid_only_cases/cfd_checks.py --log-only <log>` (whole run) and
`fluid_only_cases/newton_by_load.py <log>` (per load). Before the `python3 -u` fix (rounds 1 and
earlier, and the coarse runs), coupling lines were buffered to the end of the log, so only whole-run
totals are available for those runs.

### Whole run

| Run | Fluid steps | Newton its mean / max | Steps needing 10 its | Accepted unconverged | Linear `!` | Max lsIt |
|---|---|---|---|---|---|---|
| coarse K_s 0.5 | 3300 | 3.46 / 6 | 0 | 0 | 0 | 77 |
| coarse K_s 1 | 3400 | 3.52 / 6 | 0 | 0 | 0 | 77 |
| coarse K_s 2 | 4400 | 4.00 / 9 | 0 | 0 | 0 | 77 |
| coarse K_s 5 | 3500 | 4.06 / 9 | 0 | 0 | 0 | 78 |
| med r1 K_s 1 (timeout) | 3542 | 3.75 / 9 | 0 | 0 | 1 | 119 |
| med r1 K_s 2 | 2600 | 3.79 / 10 | 16 | 0 | 0 | 119 |
| med r1 K_s 5 | 2300 | 3.89 / 10 | 16 | 0 | 0 | 119 |
| med r3 K_s 0.5 ✅ | 3100 | ≤ 3.56 / 6 | 0 | 0 | 0 | 119 |
| med r3 K_s 1 | 2900 | – / 10 | 77 | **76** | 1 | 560 |
| med r3 K_s 2 | 2800 | – / 10 | 9 | 0 | 1 | 112 |
| med r3 K_s 5 | 2800 | – / 10 | 124 | **89** | **896** | 1000 |
| med r4 K_s 1 | 4900 | – / 9 | 0 | 0 | 1 | 179 |
| med r4 K_s 2 | 3600 | 3.9 / 10 | 37 | **1** | **108** | 1000 |
| med r4 K_s 5 | 4900 | 4.2 / 10 | 120 | 0 | 0 | 119 |

### Patterns

1. **Loads 1–9 are clean on every run.** Steps average 3.4–3.9 Newton iterations and none reach 10.
   The hardest step grows with load and with K_s: for K_s = 5 the worst step needs 6 iterations up
   to load 6, then 8–9 from load 7. On the coarse mesh no step ever needed 10 and no linear solve
   failed.
2. **On the medium mesh the final load sits at the fluid solver's limit.** In K_s = 2 and 5, 4 steps
   per fluid call need exactly 10 iterations. These are the peak-acceleration steps 6–9 of the
   cycle, and they converge on the last allowed iteration.
3. **Failures that the log calls "solid failed", traced pass by pass at the final load:**
   - *r3 K_s 1 (IQN on):* passes 0–8 are fine (max 7–8 its). At pass 9, the first after the IQN
     updates, 76 of 100 steps were accepted unconverged from step 1 (Ri/R0 up to 120). There were
     no linear failures, so Newton itself stalled. The likely cause is that the IQN-updated geometry
     was too distorted for the fluid. The solid then failed on the bad loads.
   - *r3 K_s 5 (IQN on):* at pass 8 the fluid blew up (896 linear failures, Ri/R0 up to 1e144,
     NaN). The solid solve at pass 9 then failed on NaN input.
   - *r4 K_s 2 (IQN off):* converging smoothly (0.11 → 6.7e-3), with 4 steps per call at 10 its
     from pass 7. At pass 16, step 6 had a single BiCGStab breakdown (residual ×1.6e4 after
     8 iterations). Newton exploded, the step was accepted at Max_iterations with Ri/R0 = 3.8e63,
     and NaN WSS followed. Nothing in pass 15 warned of it.
   - *r3 K_s 2 (IQN on):* the fluid was fine (all steps converged). This one is a genuine solid
     failure.
4. **IQN on vs off.** With IQN switched on at pass 6, three of four medium runs crashed shortly
   after the switch: two through the fluid, one in the solid. With IQN off nothing crashed through
   the coupling itself, but convergence with ω capped at 0.3 is slow, and K_s = 2 still died from
   the linear-solver breakdown.

## CFD-only cross-check (frozen geometries, same fluid settings)

`fluid_only_cases/cfd_checks.py` on 10 pulsatile CFD-only runs (medium, bl20, bl10, medbl10; cases
c3/c4) found 0 unconverged steps, at most 8 Newton iterations, and 0 linear failures. The exception
is the 1× flow case c2 (dt 19 ms), which had 5 BiCGStab breakdowns that Newton recovered from, so the
breakdown mode does occur outside FSG too. Other checks:

- mass is conserved to within 0.03 %;
- the last two cycles match to machine precision;
- about 90 % of the outlet area has backflow during 10–11 low-flow steps per cycle (from the
  waveform; there is no outlet backflow stabilization);
- the CFL number in the flow direction is 20–120 (maximum).

## Inflow BC (confirmed intended)

The inlet BC prescribes the **centerline velocity**: `pulsatile_flow_10x.dat` values are peak velocities
in mm/s (peak |u| = 2086 mm/s against a file maximum of 2087), with a parabolic profile and no `<Impose_flux>`.
This is intentional (confirmed 2026-11-21). The resulting flow rate is (A_inlet/2) × value, about
317 mm³/s on average, and it varies slightly with each geometry's inlet area (c4 gets about 4 % less flow than c3).

## Open items / proposed next steps

1. Fluid robustness, for new runs only:
   - switch the fluid linear solver from BiCGStab to GMRES with block-Jacobi/ILU (restart 100,
     max 500 its);
   - raise the fluid `Max_iterations` from 10 to 20;
   - make svFSGe mark a pass as failed when any fluid step is accepted unconverged, instead of
     passing garbage WSS to the solid.
2. K_s = 5: rerun with ω cap 0.5 and a 50-pass limit. It was close to converging.
3. K_s = 2: rerun with the fluid fixes from item 1.
4. K_s = 1: wait for job 34148824 (cap 0.5, 50 passes). It uses the old fluid settings, so it is
   still exposed to the same fluid failures.
