# Fluid-Structure-Growth Coupling via Two Black-Box Primitives (Round 2: beat uber-robin's cost at its own accuracy)

## Problem Statement

svFSGe partitions a fluid-structure-growth (FSG) aneurysm simulation into
alternating fluid (blood flow, "F") and solid (vessel wall growth &
remodeling, "S") solves, coupled at the fluid-solid interface. The solid
side grows toward a target pathology (a localized elastin knock-down, "the
insult") as a ramp fraction `s` goes from 0 (ungrown) to 1 (fully grown,
the real production target) is applied.

`run_coupling(fsg, t_start, i_start)` builds its own schedule by calling
two black-box primitives, `F()` and `S(s)`, in whatever pattern, order, or
frequency it decides:

  - `F()` -- one fluid(+mesh) solve on the current wall.
  - `S(s)` -- one solid solve, applying ramp fraction `s` directly (`s`
    drives the material model's internal blending of every growth-related
    property, not just the insult magnitude -- it's the single lever for
    "how grown is the wall at this step").

Neither takes any other argument; all the bookkeeping (call counters,
mesh-warp timing, load-curve extension) is handled for you. What's being
optimized is **the arrangement of F/S calls and the `s` schedule**.

**Input:** a live `FSG` instance (`fsg`) already configured with the
target spacial insult profile (`fsg.p["gr_insult"]`)
and a generous step-count safety cap (`fsg.p["nloads"]`, currently 80 --
you don't have to use all of it, and going past it just clamps rather than
crashing). The mesh, solver invocation, and all file I/O are fixed
infrastructure, already wrapped by F/S -- never call `fsg.step(...)`
directly, and never touch the C++ solver internals.

**Output:** none returned directly. The function's effect is (a)
advancing `fsg`'s internal state via `F()`/`S(s)` calls and (b) writing
`weak_omega_history.json` incrementally (one entry per successful `S(s)`
call, including the `s` used) -- this file is how scoring recovers
progress even if the process is killed by the timeout mid-run.

## This round starts from the PREVIOUS round's winner, not from scratch

This is a second AlphaEvolve round on the same problem. The first round
(seed: one `F()`+`S(s)` per step over the real 80-step curve, plain
inter-step Aitken relaxation) evolved through several generations into
**prog-uber-robin**: compress to a 10-step schedule, and at each step
sub-iterate `F()`+`S(s_t)` at a FIXED `s_t` to a local fixed point (Aitken
Δ² relaxation, reset every step) before advancing -- 2 sub-iteration
passes for intermediate steps, 6 for the final step. That is this
experiment's `initial_program.py` verbatim. Its recorded breakdown:
`accuracy=0.8080, fluid_solves=25, efficiency=0.4951, stability=1.0`.

**The bar to clear this round is that same accuracy (0.8080), not zero.**
See Evaluation below -- accuracy is now a hard gate rather than a graded
component. This is deliberate: the previous round showed genuine
algorithmic gains are available in the schedule and the sub-iteration
solver, but easy wins (fewer sub-iteration passes, a coarser step count)
trade accuracy away instead of finding a REAL efficiency improvement.
Explore call patterns, extrapolation, relaxation schemes, and step counts
freely -- just don't buy speed by quietly regressing accuracy below what's
already been proven achievable.

## Formal Specification

**Variables:**

- Ramp fraction s ∈ [0, 1], chosen freely at each `S(s)` call (0 = ungrown
  prestress, 1 = true full load -- the real production target)
- Call pattern: any sequence of `F()`/`S(s)` calls, in any order, any
  count
- Interface displacement history used for any relaxation/acceleration
  scheme you choose to keep or replace

**Objective:** reach s = 1.0 without failing, matching or exceeding
prog-uber-robin's accuracy (0.8080) at the true full-load endpoint, while
minimizing the number of `F()` calls performed.

**Constraints:**

1. Every solve must go through `F()`/`S(s)` -- no direct solver
   invocation.
2. On any solver failure (`F()`/`S(s)` returning `True`), call
   `fsg._save_failure_case(t, i)` and return.
3. `weak_omega_history.json` must be written after every successful
   `S(s)` call, not only at the end.
4. Never rewrite `fsg.p["gr_insult"]` -- the target pathology is fixed;
   `s` is the only thing you control.

## Evaluation

**Accuracy is now a hard gate, not a weighted component.** Everything
else about how accuracy/stability/efficiency are individually computed is
unchanged from the previous round:

- **Accuracy** compares the run's last successfully converged state
  (`partitioned/converged/tube_*.vtu`, highest step number) against a
  tight-tolerance ground-truth reference reaching the SAME final target
  (`test_reference/vanilla_tolfinal_n10`) via `exp(-k*err)` with the CI's
  own `atol=rtol=1e-8` tolerance formula (`k` calibrated so a uniform 5%
  relative error scores 0.65).

- **If accuracy < 0.8080 (prog-uber-robin's own accuracy): score = 0.**
  No partial credit -- a cheaper or "more stable" schedule that sacrifices
  accuracy below the already-proven bar is not a real improvement here.

- **If accuracy >= 0.8080: score = efficiency alone.** Efficiency is 0
  unless `s_final == 1.0` exactly (no credit for an incomplete run, same
  as before), otherwise a log-scaled function of the number of `F()`
  calls performed (`cost`, counted from `partitioned/fluid_*.log`):
  `score = min(1 - log(cost/c_min) / log(c_max/c_min), 1)` with
  `c_min = 3`, `c_max = 200`. Once past the accuracy bar, cheaper is
  strictly better and accuracy no longer differentiates further --
  99.9% accuracy scores exactly the same as 81% once both clear 0.8080.

**Timeout:** 30 minutes per evaluation.

## Suggested Direction: IQN-ILS (not a mandate -- one idea among many)

prog-uber-robin's sub-iteration loop uses Aitken Δ² relaxation, which
resets its history every step and only ever looks at the immediately
preceding residual. **IQN-ILS** (Interface Quasi-Newton with Inverse
Least-Squares, aka the multi-vector generalization of Aitken) instead
builds a small history of PAST displacement/residual differences and
solves a least-squares problem to pick a relaxation direction informed by
several past iterations at once, not just the last one -- in principle
converging in fewer sub-iteration passes per step than Aitken once it has
a couple of vectors of history to work with. svFSGe already has a fully
worked, validated implementation of this exact algorithm (`fsg.py`'s
`coup_step_iqn_ils`, using `utilities.py`'s `QRfiltering_mod`) -- but only
for the fixed, non-evolvable production coupling loop (`fsg.main()`,
sub-iterating directly on `fsg.step(...)` outside the F()/S(s) primitive
abstraction entirely). It is NOT wired up for this F()/S(s) calling
convention or the compressed 10-step schedule's sub-iteration structure,
so using it here means re-deriving the relevant steps inside
`run_coupling` yourself, not calling existing code.

One natural pattern (not required -- restructure however you judge
best): keep Aitken for the first 1-2 sub-iteration passes per step (IQN-
ILS needs at least one difference vector of history before it can do
anything at all), then switch to IQN-ILS for the remaining passes,
particularly at the expensive final step where prog-uber-robin currently
spends 6 passes to hit its tight tolerance. A prior hand-coded attempt at
exactly this direction crashed (solid solve hit a negative Jacobian) when
seeded with only 2 Aitken passes' worth of history (a single difference
vector is thin for a quasi-Newton step) -- worth keeping in mind when
deciding how much Aitken warm-up to use before trusting IQN-ILS, and
worth having a fallback (e.g. revert to Aitken, or retry with damping) if
an IQN-ILS step's residual gets WORSE instead of better.

**Pseudocode** (per coupling sub-iteration `k`, at a fixed load step with
target ramp fraction `s_t`; `x` = the interface solid displacement vector
fed into `S`, `d(x)` = the corresponding output of one `S(s_t)` call):

```
# State carried across sub-iterations within one load step (reset when
# the step changes, exactly like the existing Aitken omega reset):
#   V, W          lists of history column-vectors, initially empty
#   res_prev      previous residual r_{k-1}, initially None
#   out_prev      previous raw output d(x_{k-1}), initially None

r_k      = d(x_k) - x_k                       # current residual
out_k    = d(x_k)                             # current raw S() output

if res_prev is not None:                      # have >=1 prior iterate
    V.append(r_k - res_prev)                  # ΔR_k
    W.append(out_k - out_prev)                # ΔD_k  (NOT Δx_k)

if len(V) == 0:
    # not enough history yet -- fall back to Aitken (or plain relaxation)
    x_next = aitken_update(x_k, r_k, ...)
else:
    Q, R, V, W = qr_filter(V, W, eps)         # drop near-linearly-dependent
                                               # columns of V (modified
                                               # Gram-Schmidt: project out
                                               # prior Q columns, drop a
                                               # column if its remaining
                                               # norm < eps * original norm,
                                               # dropping the same column
                                               # from W too)
    c      = solve_triangular(R, Q.T @ (-r_k))  # least-squares coefficients
    x_next = out_k + W @ c                      # quasi-Newton update

res_prev, out_prev = r_k, out_k
```

Notes on the pieces above (all standard IQN-ILS, see e.g. Degroote et al.
for the derivation this mirrors):

- `V`'s columns are differences of consecutive RESIDUALS; `W`'s columns
  are differences of consecutive raw SOLVER OUTPUTS (not the relaxed
  inputs) -- this pairing is what makes `W @ c` a valid correction to add
  to the current output.
- The QR filter exists purely for numerical robustness (near-collinear
  history columns make the least-squares solve ill-conditioned) -- it is
  not optional in practice once the history has more than 2-3 vectors,
  but a small fixed history cap (e.g. keep only the last 4-6 vectors) is
  a reasonable simplification if a full QR filter feels like overkill.
- History should not span across load steps with very different `s_t` --
  either reset `V`/`W` at the start of each new step (simplest, closest
  to how Aitken already resets `omega` every step), or gate reuse on some
  similarity check. Reusing history blindly across steps is a plausible
  source of the "worse, not better" failure mode mentioned above.

## Solution Guidance

**Known approaches (prior art from round 1, already tried and scored):**

- prog-uber-robin (this round's seed): 10-step schedule, per-step Aitken
  sub-iteration, 2 passes intermediate / 6 passes final. accuracy=0.8080,
  fluid_solves=25.
- Linear/quadratic (Lagrange) extrapolation warm-starting each step from
  the previous steps' converged states, instead of always starting cold
  from the last committed displacement.
- Graded per-step sub-iteration tolerance (loose early steps, tight only
  at the final step) instead of a flat tolerance throughout.
- Persisting the Aitken `omega` across steps instead of resetting it to
  `omega0` every step.
- IQN-ILS for the sub-iteration solve itself (see above) -- NOT tried in
  the F()/S(s) calling convention yet; the closest prior attempt was a
  hand-modification directly in `fsg.py` (not through this harness) and
  crashed from too little warm-up history, not from the algorithm itself
  being wrong.

**What makes a good solution:**

- Matches or exceeds accuracy=0.8080 (hard requirement -- see Evaluation).
- Uses fewer `F()` calls than prog-uber-robin's 25 to get there.
- Fails gracefully (a solid-solve divergence should be caught and either
  retried with more conservative relaxation or reported via
  `fsg._save_failure_case`, not left to crash the whole run).

**Common pitfalls:**

- Cutting sub-iteration passes or step count to save `F()` calls without
  checking accuracy first: this scores exactly 0 now, not a small
  accuracy penalty -- there is no partial credit for "cheaper but wrong."
- Trusting a quasi-Newton (IQN-ILS-style) update with too little history
  (fewer than ~2 difference vectors) -- the previous hand-coded attempt
  at this diverged for exactly this reason.
- Forgetting to write `weak_omega_history.json` after *every* successful
  `S(s)` call (not just the last) makes the run unscoreable if it's
  killed by the timeout partway through.
- `s` must be applied via `S(s)`'s own mechanism (a dynamically-extended
  load curve) -- never touch `fsg.p["gr_insult"]` or the ramp mechanism
  directly.
