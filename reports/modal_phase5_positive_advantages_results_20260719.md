# Modal phase 5: actor-only positive-trajectory advantage result

Date: 2026-07-19

## Result

The positive-trajectory actor-advantage control **does not pass** the full
preregistered phase-5 protocol. Pair 1 passes every training, dev, and paired
gate and favors the control. Pair 2 receives no positive task reward in any of
its eight actor-phase batches, so neither arm performs an actor update. The
second pair therefore cannot exercise or audit the intervention and exactly
reproduces the SFT actor on dev. The locked phase-5 test split remains
unopened.

The pair-1 result is encouraging but is not a two-seed replication. The
positive-trajectory mask remains a slime-compatible engineering ablation, not
a disclosed GLM-5 CompactRL setting and not the report-faithful default.

## Protocol integrity

Both pairs use the preregistered 20-update schedule: 12 critic-only updates,
eight actor-phase batches, batch size 24, actor LR `1e-6`, critic LR `3e-6`,
two critic optimizer steps per update, no actor reference KL, deterministic
rollout/training, and the same SFT iteration-9 warm start. Within each pair,
both arms have the same clean source commit/tree hash, fixed seeds, and the
same 480 logical task IDs in the same order.

Pair 1 trajectories match through update 12 and diverge only after actor
intervention, as expected. Pair 2 has no actor updates, so the stronger check
passes: all 20 updates, all 480 logical tasks, all outcomes, and all trajectory
hashes match exactly.

## Dev results

The common fresh SFT baseline is 19/60 exact (`31.7%`), summary milestone
recall `48.5%`, invention `5.0%`, repetition `21.0%`, and 93.0 mean summary
tokens.

| Seed pair | Arm | Actor updates | Exact | Recall | Invention | Repetition | Mean summary tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| 97/101 | batch gate | 6 | 42/60 (70.0%) | 86.9% | 6.0% | 13.0% | 70.6 |
| 97/101 | positive advantages | 7 | 44/60 (73.3%) | 92.3% | 2.0% | 10.0% | 66.4 |
| 103/107 | batch gate | 0 | 19/60 (31.7%) | 48.5% | 5.0% | 21.0% | 93.0 |
| 103/107 | positive advantages | 0 | 19/60 (31.7%) | 48.5% | 5.0% | 21.0% | 93.0 |

Pair 1 passes all preregistered checks. Against its matched batch-gate arm,
the positive-advantages arm improves exact match by 3.33 points and milestone
recall by 5.38 points, reduces invention by 4 points and repetition by 3
points, and uses 4.22 fewer summary tokens. The recall improvement clears the
predeclared five-point paired-improvement gate by 0.38 points. Against SFT,
the two arms improve exact match by 38.3 and 41.7 points and recall by 38.5 and
43.8 points.

Pair 2 fails by design rather than by runtime error. All seven successes in
its 480-rollout stream occur during the first 12 critic-only batches. Updates
12--19 contain zero positive logical rollouts, so the raw-reward batch gate
correctly skips all eight actor updates in both arms. The saved iteration-19
actors consequently produce the same 19 correct and 41 incorrect dev tasks as
SFT, with no improved or regressed task IDs. Both dev evaluations have zero
invalid commands, truncations, and early submits.

Because the preregistration requires both seed pairs to pass, the overall
protocol fails and no phase-5 locked-test checkpoint is evaluated.

## What changed in the actor

The candidate first computes the same report-faithful GAE and returns as the
baseline. It then zeros only actor-role advantages belonging to zero-raw-reward
logical trajectories inside a reward-bearing batch. It does not change actor
loss masks or their denominator.

The pair-1 remote audit observes two positive and 22 zero-reward trajectories
in update 19. All zero-reward policy-token advantages are zero after the
actor-only hook, while the numerical GAE/return reconstruction still matches
to `5.45e-7`. Across all pair-1 actor dumps, zero-reward trajectories account
for `45.75%` of absolute actor advantage mass in the batch-gate arm and exactly
`0%` in the candidate.

Pair 2 has no actor train dump because the batch gate admits no actor update.
That absence is expected and is explicitly covered by the final skip audit;
it is also why pair 2 cannot satisfy the candidate-mask audit requirement.

## What happened to the value function

The intervention does not alter the value function. Both arms in both pairs:

1. compute local per-token GAE inside every generated segment;
2. apply the cross-trajectory correction before any actor-only masking;
3. keep `return = advantage + value` for every critic-enabled token;
4. preserve summary critic masks and targets, including failed trajectories;
5. run two critic optimizer steps on every batch, including actor-skipped
   all-zero-reward batches.

All four runs complete exactly 40 critic updates. Pair 1's general GAE audit
matches advantages and returns to `7.98e-7` in the control and `5.45e-7` in
the candidate. Pair 2's two arms have identical critic diagnostics: maximum
gradient norm `6.851`, final gradient norm `0.159`, final value loss
`1.16e-5`, and zero value-clip fraction. The actor has zero optimizer updates
there, while the critic continues learning on all eight failed actor-phase
batches.

This clean separation is the main value-function conclusion: raw reward gates
actor optimization, not GAE construction, return construction, or critic
training. Zeroing failure-trajectory actor advantages is a post-GAE actor-only
operation.

## Interpretation and next experiment

Pair 1 supplies causal evidence that the actor-only mask can improve this
long-horizon task without degrading summary stability. Pair 2 supplies no
counterevidence about the mask because it never activates. It instead exposes
a small-scale scheduling failure: consuming a fixed deterministic stream
during critic-only warmup can leave no reward-bearing batches for the short
actor phase.

A follow-up must be preregistered on a fresh train/dev namespace and guarantee
actor-learning opportunity without inspecting dev or test outcomes. Reasonable
options are a longer actor phase, a larger rollout batch, or a train-only
collection schedule that separates critic warmup consumption from the actor
stream. The current locked test must remain closed; changing the schedule and
reusing it would turn a failed confirmatory protocol into post-hoc selection.

## Evidence

- Protocol: `configs/phase5_positive_advantages.json`
- Pair gates: `results/modal/phase5_positive_advantages_20260719/pair1_gate.json`
  and `results/modal/phase5_positive_advantages_20260719/pair2_gate.json`
- Training/value/audit evidence: the four `pair*_run` directories under
  `results/modal/phase5_positive_advantages_20260719`
- Dev traces and metrics: the four `pair*_dev` directories under the same root
- Strong pair-2 stream proof:
  `results/modal/phase5_positive_advantages_20260719/pair2_positive_run/rollout_stream_comparison.json`

