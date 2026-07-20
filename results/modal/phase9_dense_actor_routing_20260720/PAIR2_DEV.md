# Phase 9 Pair 2 dev gate

Pair 2 used training seed 193, rollout seed 197, deterministic dev rollout
seed 42, and the preregistered 60-task `synthetic_phase9` ordered-plan dev
split. Both checkpoints were iteration 35. The locked test split was not
opened.

## Results

| arm | exact | micro milestone recall | mean summary tokens | invented plan-token rate | repeated plan-token rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen SFT | 25/60 (0.4167) | 0.4793 | 79.18 | 0.0440 | 0.1319 |
| signed batch-gate control | 0/60 (0.0000) | 0.0000 | 3.03 | 0.0000 | 0.0000 |
| positive-advantage actor routing | 55/60 (0.9167) | 0.9959 | 138.75 | 0.4022 | 0.9457 |

The candidate improved exact match over SFT by 0.5000 and micro milestone
recall by 0.5166. Against the matched signed control, it improved exact match
by 0.9167, micro milestone recall by 0.9959, and mean summary tokens by
135.72. The paired SFT comparison recorded 32 improved and two regressed tasks
(two-sided exact McNemar p = `6.94e-8`). All arms had zero invalid commands,
truncations, and early submissions.

## Gate decision

`pair2_gate.json` is **failed** only on the same two preregistered quality
guardrails as Pair 1:

- invented plan-token rate increased by 0.3582 versus the allowed maximum
  increase of 0.05;
- repeated plan-token rate increased by 0.8138 versus the allowed maximum
  increase of 0.20.

All training, schedule, reward-fidelity, value/GAE, actor-routing, matched
stream, and cross-arm tensor-intervention checks passed. The update-12
intervention preserves 5,584 critic-enabled tokens and 3,731.00 absolute
return mass from the 46 trajectories removed only from the actor objective.

Pair 2 independently reproduces the mechanism and the quality failure: actor
masking prevents dense signed collapse and restores the long-horizon task,
but threshold-zero admission reinforces repetitive and invented summary
tokens. Since both candidate pairs fail the quality guardrails, the phase-9
locked test remains closed.
