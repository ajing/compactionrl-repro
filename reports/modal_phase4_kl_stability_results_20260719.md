# Modal phase 4: actor-reference-KL stability result

Date: 2026-07-19

## Result

The preregistered `KL loss coefficient = 0.01`, `k3` actor-only reference-KL
control **does not pass** the phase-4 gate. It consistently produces shorter,
less repetitive, less inventive summaries, but the stability gain is purchased
with a material and seed-sensitive loss of long-horizon capability. The locked
phase-4 test split remains unopened.

This is an engineering ablation for the slime integration. It is not a
disclosed GLM-5 CompactRL setting.

## Protocol integrity

Both seed pairs used the preregistered 20-update schedule: 12 critic-only
updates followed by eight actor-phase batches, batch size 24, actor LR `1e-6`,
critic LR `3e-6`, two critic optimizer steps per batch, and the same SFT
iteration-9 warm start. Each no-KL/KL pair consumed the same 480 logical tasks
in the same order. Exact trajectories matched through update 12 and diverged
only after the first actor update, as expected.

All four runs completed 40 critic updates. Every audited actor batch matched
the report-faithful cross-trajectory GAE and returns to within `7.1e-7`. The KL
actor objective matched `policy_gradient + 0.01 * k3` on every KL actor update;
the largest residual was `4.4e-9`.

## Dev results

The common SFT baseline is 29/60 exact (`48.3%`), summary milestone recall
`53.2%`, invention `2.1%`, repetition `8.3%`, and 82.4 mean summary tokens.

| Seed pair | Arm | Exact | Recall | Invention | Repetition | Mean summary tokens |
|---|---:|---:|---:|---:|---:|---:|
| 73/79 | no KL | 28/60 (46.7%) | 56.0% | 5.2% | 18.8% | 105.9 |
| 73/79 | KL 0.01 | 25/60 (41.7%) | 49.2% | 1.0% | 11.5% | 94.1 |
| 83/89 | no KL | 52/60 (86.7%) | 94.0% | 3.1% | 9.4% | 70.2 |
| 83/89 | KL 0.01 | 39/60 (65.0%) | 70.6% | 0.0% | 3.1% | 61.6 |

Pair 1 failed both arms' SFT-relative capability gates; KL also missed the
paired recall limit by 1.75 points. Pair 2 passed both arms' SFT-relative gates,
but KL regressed against no-KL by 21.7 exact-match points and 23.4 recall
points. In pair 2 the no-KL improvement over SFT was 23 improved tasks, zero
regressions (exact McNemar `p = 2.38e-7`). KL versus no-KL was two improvements
and 15 regressions (`p = 0.00235`).

The repeatable KL effect is therefore narrower than the original hypothesis:

- invention improved by 4.2 and 3.1 points in the two pairs;
- repetition improved by 7.3 and 6.3 points;
- mean summary length fell by 11.8 and 8.5 tokens;
- exact match fell by 5.0 and 21.7 points;
- milestone recall fell by 6.7 and 23.4 points.

The predeclared policy required every gate to pass in both seed pairs before
opening test. That condition is false, so no phase-4 test checkpoint was
evaluated.

## What happened to the value function

Nothing in the KL arm changed value targets or critic training. Both arms:

1. compute per-token GAE inside each compact segment;
2. propagate later-trajectory credit with the report's cross-trajectory
   correction and length-adaptive lambda;
3. set scalar critic targets to `return = advantage + value` on every
   critic-enabled generated token;
4. train summary values even when an actor summary mask would be zero;
5. run the critic twice on every batch, including zero-reward batches.

Only the actor loss received the reference `k3` term. Value clipping remained
zero in all four runs. The critic maximum gradient norms were 12.74--16.86.
The KL actor itself was not uniformly calmer: its maximum actor gradient rose
from 2.33 in pair 1 to 11.69 in pair 2, versus 1.59 and 1.46 for no-KL.

Thus the capability regression cannot be attributed to a changed value target
or skipped failure-batch critic learning. It is an actor-objective effect under
the audited implementation.

## Actor-signal diagnostic and next experiment

The current raw-reward gate operates at batch granularity. Once a batch has one
success, every trajectory still contributes its GAE to the actor. Across the
actual actor updates, zero-reward trajectories supplied the following share of
absolute actor advantage mass:

| Seed pair | no KL | KL 0.01 |
|---|---:|---:|
| 73/79 | 40.3% | 41.0% |
| 83/89 | 30.4% | 26.0% |

Absolute advantage mass is only a scalar proxy for policy-loss signal, not an
exact parameter-gradient decomposition. Still, the effect is large enough to
motivate a preregistered phase-5 actor-only ablation: compute GAE/returns for
all trajectories as before, preserve the critic path, preserve actor loss
normalization, but zero actor advantages for zero raw-reward logical
trajectories inside a reward-bearing batch. This is deliberately separate from
the report-faithful default.

## Evidence

- Protocol: `configs/phase4_kl_stability.json`
- Pair gates: `results/modal/phase4_kl_stability_20260719/pair1_gate.json` and
  `results/modal/phase4_kl_stability_20260719/pair2_gate.json`
- Pair-2 task-stream proof:
  `results/modal/phase4_kl_stability_20260719/pair2_kl001_run/rollout_stream_comparison.json`
- Training/value/GAE evidence: the four `pair*_run` directories under
  `results/modal/phase4_kl_stability_20260719`
- Isolated dev traces and metrics: the four `pair*_dev` directories under the
  same root

