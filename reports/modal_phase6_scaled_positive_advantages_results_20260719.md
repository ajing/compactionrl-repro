# Modal phase 6: scaled positive-trajectory advantage result

Date: 2026-07-19

## Result

Phase 6 answers two different questions.

First, the scaled CompactRL setup **does learn the synthetic long-horizon
task**. All four RL actors improve exact match over the common SFT baseline by
48.3--60.0 points and summary milestone recall by 45.7--51.6 points. Every run
completes the planned critic schedule, exercises the actor intervention, and
passes the remote GAE, return, mask, gradient, and checkpoint audits.

Second, actor-only positive-trajectory advantage masking **does not replicate
as an improvement**. It loses to its matched batch-gate control in both seed
pairs: 50 versus 55 exact matches in pair 1 and 48 versus 52 in pair 2. Both
pairs fail the preregistered quality guardrails because scaled terminal-reward
training produces highly repetitive and more inventive summaries. The phase-6
locked test therefore remains unopened.

This separates a successful CompactRL learning/wiring result from a failed
engineering ablation and an exposed reward-design problem. Positive-trajectory
masking is not a disclosed GLM-5 CompactRL setting, and these small-model
synthetic results are not a GLM-scale reproduction claim.

## Protocol integrity

Both pairs used the preregistered fresh `phase6` train/dev namespace, the same
SFT iteration-9 warm start, 36 updates, 48 logical rollouts per update, 12
critic-only updates, 24 actor-phase batches, actor LR `1e-6`, critic LR
`3e-6`, no reference KL, and two critic optimizer steps per batch. Each
matched pair consumed all 1728 train task IDs in the same order. Trajectories
match through the first actor update and then diverge as expected from the
different actor objectives.

The first pair-1 attempt hit an A10 memory limit before any trained dev
evaluation. Both arms were discarded and restarted with the pre-dev
infrastructure amendment from a 4096- to 2048-token dynamic microbatch cap.
The logical batch, data order, objectives, GAE, returns, masks, and optimizer
schedule did not change.

The two successful pairs used training/rollout seeds `109/113` and `127/131`.
All four runs used the exact preregistered train SHA256
`84fe72a19291028a84b10670fcd9f51d4ef1e42e8180cc325f91e67b5e7af9e6`.

## Training and intervention audit

| Seed pair | Arm | Reward-bearing actor batches | Actor updates | Critic updates | Zero-reward share of absolute actor advantage |
|---|---|---:|---:|---:|---:|
| 109/113 | batch gate | 24/24 | 24 | 72 | 40.26% |
| 109/113 | positive advantages | 24/24 | 24 | 72 | 0.00% |
| 127/131 | batch gate | 23/24 | 23 | 72 | 36.74% |
| 127/131 | positive advantages | 24/24 | 24 | 72 | 0.00% |

The opportunity failure from phase 5 is gone: every arm clears the minimum of
six actor updates by a wide margin. The candidate audit confirms that GAE and
returns are first constructed for every trajectory, after which only actor
advantages from zero-raw-reward logical trajectories become zero. The critic
masks, critic advantages, returns, actor loss masks, enabled-token denominator,
and critic optimizer schedule remain unchanged.

## Dev results

The fresh SFT baseline is 19/60 exact (`31.7%`), milestone recall `48.4%`,
invention `3.2%`, repetition `12.9%`, and 73.1 mean summary tokens.

| Seed pair | Arm | Exact | Recall | Invention | Repetition | Mean summary tokens |
|---|---|---:|---:|---:|---:|---:|
| baseline | SFT | 19/60 (31.7%) | 48.4% | 3.2% | 12.9% | 73.1 |
| 109/113 | batch gate | 55/60 (91.7%) | 100.0% | 11.5% | 97.9% | 156.8 |
| 109/113 | positive advantages | 50/60 (83.3%) | 96.1% | 18.8% | 97.9% | 148.5 |
| 127/131 | batch gate | 52/60 (86.7%) | 96.4% | 18.9% | 100.0% | 148.3 |
| 127/131 | positive advantages | 48/60 (80.0%) | 94.0% | 18.9% | 98.9% | 148.3 |

Every RL evaluation has zero invalid commands, truncations, and early submits.
Against SFT, the four exact-match comparisons contain 32--37 improved tasks
and one to five regressions; their exact paired McNemar p-values range from
`2.84e-10` to `2.43e-6`. This is strong evidence that the trained policy—not
an evaluator crash or malformed output—causes the long-horizon capability
gain on this fixed synthetic dev set.

The positive mask nevertheless moves in the wrong direction. Pair 1 has four
improvements and nine regressions versus its control (exact `p = 0.267`), and
pair 2 has two improvements and six regressions (`p = 0.289`). The individual
paired differences are not statistically decisive at 60 tasks, but the effect
direction is unfavorable in both preselected pairs and neither pair passes the
preregistered gate.

Pair 1 fails seven checks: both arms exceed SFT-relative invention and
repetition limits, while the candidate exceeds paired exact and invention
regression limits and does not improve exact or recall. Pair 2 fails six: both
arms again exceed the two SFT-relative quality limits; the candidate regresses
exact by 6.67 points and again supplies no required capability improvement.

Because the protocol requires every check in both pairs, no phase-6 test task
was evaluated. The phase-5 locked test also remains closed and is not reused.

## What happened to the value function

The scalar critic remains report-faithful and is not trajectory-masked by the
candidate. For every generated segment the integration computes local
per-token GAE, applies the cross-trajectory correction, keeps
`return = advantage + value`, and trains all critic-enabled execution and
summary tokens. Failed trajectories remain critic training data, and every
arm completes exactly 72 critic optimizer steps.

The actor-batch value explained variance changes as follows:

| Seed pair | Arm | First actor batch | Final actor batch |
|---|---|---:|---:|
| 109/113 | batch gate | 0.301 | 0.751 |
| 109/113 | positive advantages | 0.301 | 0.821 |
| 127/131 | batch gate | 0.244 | 0.758 |
| 127/131 | positive advantages | 0.244 | 0.574 |

These are on-policy batch diagnostics rather than a held-out value benchmark,
but they show that the critic receives and fits a nontrivial return signal.
The lower final candidate value fit in pair 2 cannot explain the summary
failure by itself: all four actors exhibit severe repetition, including the
pair-1 candidate with the highest final explained variance.

The critic estimates expected return under the reward actually supplied. Here
that return is terminal ordered-plan correctness. It does not independently
know that an invented or repeated summary is undesirable. If repetition is
neutral or helpful for terminal exact match, a well-fit critic can assign it
high value. Advantage estimation improves credit assignment for the specified
objective; it cannot repair an omitted objective.

Accordingly, changing GAE targets or deleting failed trajectories from critic
training is not supported by this result. The next intervention should modify
the reward or impose an explicit summary-quality constraint while preserving
the scalar critic and cross-trajectory return construction, then compare it
against the current batch-gate control on a fresh namespace.

## Evidence

- Protocol: `configs/phase6_scaled_positive_advantages.json`
- Pair gates: `results/modal/phase6_scaled_positive_advantages_20260719/pair1_gate.json`
  and `results/modal/phase6_scaled_positive_advantages_20260719/pair2_gate.json`
- Training, value, actor-advantage, and remote numerical audits: the four
  `pair*_run` directories under
  `results/modal/phase6_scaled_positive_advantages_20260719`
- Deterministic dev traces, summary metrics, and paired comparisons: the four
  `pair*_dev` directories under the same root
