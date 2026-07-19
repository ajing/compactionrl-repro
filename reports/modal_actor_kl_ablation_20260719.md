# CompactRL actor reference-KL ablation

Date: 2026-07-19

## Outcome

Adding an actor-only `0.01` k3 reference-KL loss partially recovered protocol stability relative to the `critic_lr=1e-6, KL=0` continuation, but did not improve held-out long-horizon capability.

The deterministic dev-60 score rose from 13/60 to 14/60, with five task improvements and four regressions (`p=1.0`). Invalid commands fell from 36.4% to 22.0%, and truncation fell from 65.0% to 41.7%. However, the checkpoint only tied the frozen base model at 14/60, early-fact memory fell from 2/20 to 1/20, and ordered-plan remained 0/20.

The narrow conclusion is that small reference KL is mechanically active and directionally reduces policy/protocol drift. It is not evidence that CompactRL learned better summary memory.

## Experiment contract

The KL and no-KL arms resume the same seed-23 iteration-51 actor and critic checkpoint. Both use actor LR `2e-6`, critic LR `1e-6`, reported-local CompactRL targets, two critic updates per actor update, global batch size 8, and a 2,048-token dynamic packing budget.

The candidate adds only:

```text
--use-kl-loss --kl-loss-coef 0.01 --kl-loss-type k3
```

The frozen reference is the converted base Qwen2.5-0.5B-Instruct checkpoint. This KL term is added to the actor loss; reward, GAE, returns, and critic targets are unchanged. The GLM-5 report does not disclose this coefficient, so it is an engineering ablation rather than a reproduction setting.

The run used 4×A10G and completed in 894.0 seconds. All 64 sampled task IDs match the no-KL arm in order. Only one of eight stochastic outcome vectors matches, so the training comparison controls the task stream, not exact temperature-1 trajectories.

## Runtime verification

The live run `20260719T015442Z_b5e04b64d81a_full_s23` passed all 12 E2E gates:

- 8 actor updates at `2e-6`, each with a recorded KL loss;
- 16 critic updates at `1e-6`;
- mean and maximum k3 KL estimates of `0.007845` and `0.026251`;
- cross-trajectory GAE parity within `4.79e-7`;
- trainable summary tokens and masked observation tokens;
- separate actor and critic iteration-59 checkpoints.

## Optimization diagnostics

Compared with the same `critic_lr=1e-6` continuation without KL:

| Metric | KL 0 | KL 0.01 | Change |
|---|---:|---:|---:|
| Mean actor gradient norm | 2.484 | 2.296 | -7.6% |
| Maximum actor gradient norm | 3.958 | 3.929 | -0.8% |
| Mean rollout/train log-prob difference | 0.01885 | 0.01684 | -10.7% |
| Mean critic gradient norm | 47.932 | 69.815 | +45.7% |
| Mean critic value loss | 0.04715 | 0.06113 | +29.7% |
| Mean value explained variance | 0.3481 | 0.3888 | +0.0407 |
| Mean compaction-boundary value gap | 0.1815 | 0.1700 | -6.3% |

The actor moved in the intended direction, but the critic did not become uniformly more stable. Because stochastic trajectories differ, the critic deltas cannot be attributed solely to KL.

## Deterministic dev-60

| Metric | Base | Critic `3e-6` | Critic `1e-6`, KL 0 | Critic `1e-6`, KL 0.01 |
|---|---:|---:|---:|---:|
| Exact match | 14/60 | 12/60 | 13/60 | 14/60 |
| Early fact | 2/20 | 2/20 | 2/20 | 1/20 |
| Latest update | 12/20 | 10/20 | 11/20 | 13/20 |
| Ordered plan | 0/20 | 0/20 | 0/20 | 0/20 |
| Invalid command rate | 19.0% | 0.0% | 36.4% | 22.0% |
| Truncated task rate | 30.0% | 0.0% | 65.0% | 41.7% |

Paired exact-match comparisons for KL 0.01 are:

- versus KL 0 / critic `1e-6`: 5 improved, 4 regressed, `p=1.0`;
- versus critic `3e-6`: 5 improved, 3 regressed, `p=0.7265625`;
- versus base: 5 improved, 5 regressed, `p=1.0`;
- versus seed 17: 5 improved, 11 regressed, `p=0.210113525390625`.

The gains are concentrated in latest-update tasks, while early-fact memory regresses. This does not pass the intended long-horizon capability gate.

## Decision

Do not promote KL `0.01` to the default. Keep the reproduction default at zero and retain this as a demonstrated slime-compatible stability control.

The next dose-response arm should use KL `0.05` with the same iteration-51 source checkpoint and critic LR. A stronger coefficient tests whether the remaining protocol drift is under-regularization; it must still be rejected if early-fact and ordered-plan capability do not improve.

## Evidence

Machine-readable manifests, full task rows, audit, value diagnostics, task-stream comparison, and paired comparisons are under `results/modal/kl_ablation_20260719/`.

Training run: <https://modal.com/apps/ajing/main/ap-cE4uvgT26lfhyyquFe2RNF>

Evaluation run: <https://modal.com/apps/ajing/main/ap-hQAlSfvVo4bzJJdGFI6CHL>
