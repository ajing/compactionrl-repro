# Modal phase 9: dense actor-routing results

Date: 2026-07-20  
Decision: mechanism replicated; candidate rejected; locked test closed

## Result

Phase 9 cleanly isolates an actor-objective failure from the CompactRL value
function. In two preregistered seed pairs, post-GAE masking of nonpositive
logical trajectories prevents the collapse caused by using their signed
advantages in PPO. It produces large held-out ordered-plan gains, while the
same failed trajectories and their dense return targets remain in critic
training.

The intervention is not a successful final recipe. Both candidates violate
the frozen invention and repetition guardrails. No phase-9 test result was
opened or used.

## Frozen comparison

Both arms restart from grammar-SFT iteration 9 and share data, deterministic
task streams, seeds, rollout batches, reward `R = y + q - 1`, scalar critic,
value masks, report-local and cross-trajectory GAE, two critic steps per
batch, optimizer settings, and checkpoints. The only intervention is:

- signed control: retain every actor advantage after a positive trajectory
  admits the batch;
- candidate: after returns are computed, zero actor advantages belonging to
  logical trajectories with `R <= 0`.

The candidate does not threshold returns or critic data.

## Training replication

| pair | arm | successes / 1,728 | final batch | actor updates | critic updates | mean shaped reward |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 (`181/191`) | signed | 81 | 4/48 | 21 | 72 | -0.8707 |
| 1 (`181/191`) | positive routing | 279 | 23/48 | 22 | 72 | -0.6109 |
| 2 (`193/197`) | signed | 42 | 0/48 | 10 | 72 | -0.9317 |
| 2 (`193/197`) | positive routing | 312 | 23/48 | 23 | 72 | -0.5759 |

Every arm completed its 36 updates and 72 critic steps. Reward audits
reconstruct all 6,912 logical rollout rewards across the four runs. Actor
batch and final schedule audits pass, including Pair 2 signed update 35 where
zero eligible trajectories correctly skip the actor while retaining the
critic update and both final role checkpoints.

## Direct value-function evidence

The two causal cross-arm audits operate on trajectory-identical batches before
the policies diverge:

| pair / update | positive trajectories | actor-masked trajectories | control absolute advantage mass removed | candidate critic tokens preserved | candidate absolute return mass preserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 13 | 4 | 44 | 1,173.47 | 4,816 | 3,320.82 |
| 2 / 12 | 2 | 46 | 1,486.04 | 5,584 | 3,731.00 |

For each audit, task IDs, sampled trajectories, raw and shaped rewards, value
predictions, returns, and actor loss masks match before routing. Candidate
advantages on positive trajectories are unchanged. Only the nonpositive
actor advantages become zero; their return targets and critic masks remain.

This is the current CompactRL value treatment in the repository: one scalar
value head predicts the shared dense task return at every trainable execution
and summary response token; local GAE plus source-lambda cross-trajectory
correction constructs returns before actor routing; every logical trajectory
regresses the critic. The experiment changes actor credit assignment, not the
value function.

## Held-out dev

All evaluations use the frozen 60-task `synthetic_phase9` dev split and rollout
seed 42.

| pair | arm | exact | micro recall | mean summary tokens | invention | repetition |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | frozen SFT | 25/60 | 0.4793 | 79.18 | 0.0440 | 0.1319 |
| 1 | signed | 5/60 | 0.1116 | 13.23 | 0.0110 | 0.0110 |
| 1 | positive routing | 51/60 | 0.9592 | 135.40 | 0.1848 | 0.9891 |
| 2 | signed | 0/60 | 0.0000 | 3.03 | 0.0000 | 0.0000 |
| 2 | positive routing | 55/60 | 0.9959 | 138.75 | 0.4022 | 0.9457 |

The second candidate improves 32 tasks and regresses two versus SFT
(`p = 6.94e-8`), and improves 55 with no regressions versus its matched signed
control (`p = 5.55e-17`). Pair 1 and Pair 2 nevertheless fail exactly the same
two candidate-vs-SFT checks: invention and repetition.

## Decision and next experiment

Phase 9 establishes a replicated causal result: a failure-aware critic can
use negative trajectories without sending those same trajectories into the
actor as broad unlikelihood updates. It does not establish an acceptable
policy. Threshold-zero actor admission rewards any task-successful summary,
including summaries whose minimum plan-token fidelity is imperfect.

The preregistered Phase 10 comparison therefore keeps the value side fixed and
changes actor admission only: `R > 0` versus `R > 0.999`, where the latter
requires task success and perfect minimum sampled-summary F1. Every
below-threshold trajectory remains critic data. This threshold is an
engineering ablation in the pinned slime integration, not a disclosed GLM-5
setting.

## Evidence map

- protocol: `configs/phase9_dense_actor_routing.json`
- Pair 1: `results/modal/phase9_dense_actor_routing_20260720/PAIR1_TRAINING.md`
  and `PAIR1_DEV.md`
- Pair 2: `results/modal/phase9_dense_actor_routing_20260720/PAIR2_TRAINING.md`
  and `PAIR2_DEV.md`
- machine gates: `pair1_gate.json` and `pair2_gate.json`
- raw manifests, curves, value diagnostics, reward audits, E2E audits,
  intervention audits, evaluations, and traces are retained under the same
  result directory.
