# Phase 8 pair 2 training evidence

Both arms used source commit `262a2be69b1ec34dbfe54d45cd13f29aebadf686`,
the same clean source tree, training seed 173, rollout seed 179, 36 updates,
48 logical rollouts per update, 12 critic-only updates, actor LR `1e-6`, and
critic LR `3e-6`.

## Runs

- control: `20260719T232417Z_262a2be69b1e_full_planphase8gated_s173`
- dense candidate: `20260719T232416Z_262a2be69b1e_full_planphase8dense_s173`

The stream comparison found identical task IDs in identical order at every
update: 1,728 matched logical tasks across 36 updates. Reward metadata,
trajectories, and outcomes differ as expected under the two scalar objectives.

## Training outcome

| Metric | Control | Dense candidate |
| --- | ---: | ---: |
| Task successes | 234 | 54 |
| Mean exact match | 13.542% | 3.125% |
| Final-batch exact match | 50.000% | 8.333% |
| Mean shaped reward | 0.1354 | -0.9072 |
| Positive shaped trajectories | 234 | 51 |
| Zero shaped trajectories | 1,494 | 4 |
| Negative shaped trajectories | 0 | 1,673 |
| Actor updates | 22 | 16 |
| Critic updates | 72 | 72 |
| Final value explained variance | 0.7457 | 0.1157 |
| Final value estimate | 0.3913 | -0.8860 |
| Final return | 0.4414 | -0.8327 |

The candidate reward audit reconstructed all 1,728 compacted logical
rollouts and 2,701 summary segments without errors. The observed reward mode
was exclusively `ordered_plan_dense_failure_fidelity`, with rewards spanning
the required `[-1, 1]` range.

Both final E2E audits passed every numerical and systems check. Maximum
recomputed GAE/return error was `6.9827e-7` for control and `1.1889e-6` for
the candidate. Actor and critic gradients were finite and nonzero, the two
arms completed exactly 72 critic updates, and both final checkpoints were
written.

Pair 2 independently reproduces Pair 1's training failure. The control enters
a clear capability-improvement regime, while the dense candidate stays near
its initial success rate and supplies a return close to `-1` on almost every
trajectory. The candidate critic follows that changed target: its final mean
value is negative and close to its final mean return. This is evidence that
the critic is learning the supplied dense objective, not evidence that a
different value-head architecture or mask is required.

