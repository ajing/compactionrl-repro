# Modal phase 7: scalar summary-fidelity reward result

Date: 2026-07-19

## Result

The phase-7 candidate does not pass the preregistered two-pair dev gate.
Multiplying terminal task correctness by minimum observed-summary plan-token
F1 preserves the long-horizon capability gain, but it does not reliably reduce
summary invention or repetition. Pair 1 loses four exact matches to its
control; pair 2 gains four. Neither pair achieves the required ten-point
invention-or-repetition reduction, and both candidates exceed the
SFT-relative invention and repetition limits.

This is a reward-design failure, not evidence of a broken scalar value path.
Every run completes the scheduled critic updates. Independent reconstruction
matches every shaped reward, every compact sibling shares its logical
rollout's scalar return, and the final GAE/return audits agree numerically.
The candidate critics reach final on-policy explained variance of `0.813` and
`0.795` while fitting the fractional shaped return.

The phase-7 locked test remains unopened. These results validate a
slime-compatible scalar-reward intervention and reject this particular reward;
they are not a disclosed GLM-5 CompactRL recipe or a GLM-scale reproduction.

## Protocol integrity

Both pairs use the preregistered `synthetic_phase7` namespace, common SFT
iteration-9 warm start, 36 updates, 48 logical rollouts per update, 12
critic-only updates, actor LR `1e-6`, critic LR `3e-6`, two critic steps per
batch, no reference KL, and a 2048-token dynamic microbatch cap. The fixed
training/rollout seeds are `137/139` and `149/151`.

The matched arms in each pair use the same clean source tree and consume all
1,728 task IDs in the same order. Their trajectories may diverge after an
actor update; the common-random-number contract fixes task exposure and
request seeding, not actions sampled from policies that have become different.
All runs use train SHA256
`f61bfc678c35e262a426684dc65490fa8d334c34fae232cfe7fd23518d6e5b18`.

The control reward is `R = y`, where `y` is terminal exact match. For each
sampled summary, phase 7 computes plan-token precision and recall against only
the milestones observed at that boundary. The candidate uses

```text
q = minimum F1 across the logical rollout's sampled summaries
R = y * q
```

Repeated occurrences, invented tokens, and future milestones lower precision;
missing observed milestones lower recall. The resulting scalar is shared by
all execution and summary siblings. No critic architecture, GAE equation,
actor/critic mask, or optimizer schedule changes between arms.

## Training and reward audit

| Seed pair | Arm | Task successes | Positive shaped | Actor updates | Critic updates | Final-batch exact |
|---|---|---:|---:|---:|---:|---:|
| 137/139 | terminal control | 319 | 319 | 23 | 72 | 33/48 |
| 137/139 | fidelity reward | 267 | 260 | 22 | 72 | 26/48 |
| 149/151 | terminal control | 355 | 355 | 24 | 72 | 28/48 |
| 149/151 | fidelity reward | 375 | 371 | 24 | 72 | 31/48 |

The reward auditor reconstructs all 1,728 logical rollouts in each candidate.
Pair 1 contains 2,705 summary segments and 151 nontrivially shaped positive
returns; pair 2 contains 2,714 summary segments and 257. Both audits report
zero reconstruction or sibling-sharing errors. Final cross-trajectory GAE and
return maximum errors are `5.08e-7` and `6.37e-7`, far below the `5e-5`
tolerance.

## Dev results

The fresh phase-7 SFT baseline is 24/60 exact (`40.0%`), summary milestone
recall `51.3%`, invention `9.0%`, repetition `15.7%`, and 68.2 mean summary
tokens. Every RL evaluation has zero invalid commands, truncations, and early
submits.

| Seed pair | Arm | Exact | Recall | Invention | Repetition | Mean summary tokens |
|---|---|---:|---:|---:|---:|---:|
| baseline | SFT | 24/60 (40.0%) | 51.3% | 9.0% | 15.7% | 68.2 |
| 137/139 | terminal control | 55/60 (91.7%) | 100.0% | 15.2% | 97.8% | 112.2 |
| 137/139 | fidelity reward | 51/60 (85.0%) | 98.8% | 16.3% | 95.7% | 125.5 |
| 149/151 | terminal control | 48/60 (80.0%) | 93.0% | 14.3% | 98.9% | 126.7 |
| 149/151 | fidelity reward | 52/60 (86.7%) | 99.6% | 23.7% | 100.0% | 139.3 |

Against SFT, the candidates improve exact match by 45.0 and 46.7 points and
recall by 47.5 and 48.3 points. The capability gain is therefore retained.
However, invention rises by 7.3 and 14.7 points, repetition rises by 79.9 and
84.3 points, and both violate their preregistered maxima.

The direct candidate-minus-control comparisons are inconsistent on capability
and consistently fail the quality objective:

| Seed pair | Exact delta | Recall delta | Best quality reduction | Summary-token delta | Gate |
|---|---:|---:|---:|---:|---|
| 137/139 | -6.67 points | -1.21 points | +2.17 points | +13.23 | fail |
| 149/151 | +6.67 points | +6.57 points | -1.10 points | +12.67 | fail |

Pair 1 has one candidate improvement and five regressions versus control
(`p=0.21875`). Pair 2 has ten improvements and six regressions (`p=0.4545`).
Neither small paired comparison establishes a capability difference, but the
predeclared gate does not require significance: pair 1 crosses the five-point
non-inferiority boundary, and both pairs miss the summary-quality target.

## What happened to the value function

The value function is doing the intended CompactRL job: it estimates the
expected shared scalar return at every critic-enabled sampled token. Local
per-segment GAE is followed by the cross-trajectory distance correction,
`return = advantage + value` is retained, and failed trajectories remain
critic training data. Summary and execution tokens receive the same logical
outcome but different token-state values; observations and copied prompt
tokens remain masked.

| Seed pair | Arm | First actor-batch EV | Final actor-batch EV | Final mean reward | Final mean value |
|---|---|---:|---:|---:|---:|
| 137/139 | terminal control | 0.184 | 0.651 | 0.612 | 0.582 |
| 137/139 | fidelity reward | 0.157 | 0.813 | 0.356 | 0.377 |
| 149/151 | terminal control | 0.212 | 0.746 | 0.505 | 0.511 |
| 149/151 | fidelity reward | 0.217 | 0.795 | 0.383 | 0.453 |

These are on-policy batch diagnostics, not a held-out critic benchmark. They
do show that the candidate critic learns the new fractional target. Altering
the critic mask, deleting failed trajectories, or replacing the scalar head is
not supported by the observed failure.

The objective has a sharper problem. Under `R = y * q`, every failed task has
terminal return zero regardless of whether its summaries are faithful or
degenerate. In pair 1, only 267 of 1,728 training rollouts succeed; in pair 2,
375 succeed. Most rollout targets therefore contain no direct ordering over
summary quality. Successful but imperfect trajectories provide some shaping,
but the signal is sparse and endogenous to task success. A well-fit critic
cannot recover a quality preference absent from the supplied return.

## Next causal intervention

The clean next candidate is a dense failure-quality cost on a fresh namespace:

```text
R_dense = y + q - 1
```

For successful tasks this is exactly the phase-7 return `q`; for failed tasks
it is `q - 1`, which distinguishes a faithful failure (`0`) from a degenerate
failure (approaching `-1`). The scalar critic, sibling sharing, cross-trajectory
GAE, masks, and optimizer schedule can remain unchanged. This should be treated
as a new preregistered engineering ablation with fresh train/dev/test IDs,
explicit negative-return audits, and a matched terminal-reward control—not as
a post-hoc re-read of phase-7 dev.

## Evidence

- Protocol: `configs/phase7_fidelity_reward.json`
- Pair gates: `results/modal/phase7_fidelity_reward_20260719/pair1_gate.json`
  and `results/modal/phase7_fidelity_reward_20260719/pair2_gate.json`
- Training, critic, reward-reconstruction, stream, and numerical audits: the
  four `pair*_run` directories under
  `results/modal/phase7_fidelity_reward_20260719`
- Deterministic dev traces and paired comparisons: the four `pair*_dev`
  directories under the same root
