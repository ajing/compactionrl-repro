# Phase 8 pair 1 training evidence

Both arms used source commit `0eb02258b08f438ca8a4fedf778dd3d8f5beb4af`,
the same clean source tree, training seed 163, rollout seed 167, 36 updates,
48 logical rollouts per update, 12 critic-only updates, actor LR `1e-6`, and
critic LR `3e-6`.

## Runs

- control: `20260719T221144Z_0eb02258b08f_full_planphase8gated_s163`
- dense candidate: `20260719T221136Z_0eb02258b08f_full_planphase8dense_s163`

The stream comparison found identical task IDs at every update: 1,728 matched
logical tasks across 36 updates.  Trajectories and outcomes diverged after the
policies started updating, as expected for different rewards.

## Training outcome

| Metric | Control | Dense candidate |
| --- | ---: | ---: |
| Task successes | 400 | 53 |
| Mean exact match | 23.148% | 3.067% |
| Final-batch exact match | 70.833% | 6.250% |
| Mean shaped reward | 0.2315 | -0.9087 |
| Positive shaped trajectories | 400 | 51 |
| Zero shaped trajectories | 1,328 | 2 |
| Negative shaped trajectories | 0 | 1,675 |
| Actor updates | 23 | 17 |
| Critic updates | 72 | 72 |
| Final value explained variance | 0.5617 | 0.0320 |
| Final value estimate | 0.6222 | -0.9962 |
| Final return | 0.6463 | -0.9174 |

The dense reward implementation passed its complete reward audit: all 1,728
logical rollouts compacted, 2,701 summary segments were reconstructed without
errors, the only observed mode was `ordered_plan_dense_failure_fidelity`, and
the reward range was exactly `[-1, 1]`.

Both final E2E audits passed all checks.  The maximum recomputed GAE/return
errors were `1.0962e-6` for control and `1.6434e-6` for the candidate.  Actor and
critic gradients were finite and nonzero, 72 configured critic updates were
observed in each arm, and final checkpoints were written.

The candidate therefore passes the preregistered training-integrity gate but
shows a severe optimization failure: the reward distribution becomes nearly a
constant `-1`, the critic learns that level, and the policy never enters the
control arm's success-improvement regime.  The frozen dev evaluation is still
required to measure the resulting policy rather than inferring held-out
performance from training data.
