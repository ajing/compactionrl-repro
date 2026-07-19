# CompactRL seed replication and checkpoint-resume report

Date: 2026-07-19

## Outcome

The CompactRL integration now trains, resumes, checkpoints, and evaluates end to end with independently owned actor and critic states. The positive held-out result from seed 17 did not replicate on seed 23.

This is evidence that the implementation changes long-horizon policy behavior, but it is not evidence of a stable capability improvement. Across the two trained seeds, the descriptive mean is 16/60 (26.7%) versus the base model's 14/60 (23.3%); two seeds are not enough to make an inferential claim.

## Repaired seed-23 continuation

The original seed-23 run, `20260718T222227Z_85f2bb994f04_full_s23`, stopped after rollout 51 with 50 critic-only rollouts and two actor updates. It contained distinct actor and critic iteration-51 checkpoints.

Two failed continuation attempts exposed separate infrastructure constraints:

1. `20260719T002201Z_c89776e45fe8_full_s23` loaded the actor checkpoint but rejected the extended 52-to-60 scheduler horizon. The runner now uses Megatron's optimizer-scheduler override when resuming to a longer target horizon.
2. `20260719T002546Z_3b262169233f_full_s23` loaded both role-specific checkpoints and reached actor training, but a 4,096-token dynamic microbatch exceeded the 22 GB A10 worker memory. The runner now exposes the per-GPU dynamic token budget.

The repaired continuation, `20260719T003328Z_1dc563d2e749_full_s23`, resumed at rollout 52 with a 2,048-token per-GPU budget and completed through rollout 59 in 581.59 seconds. Its artifact audit passed all 12 gates:

- actor and critic iteration-59 checkpoint trackers exist in separate directories;
- all eight requested compact logical rollouts were observed;
- summary tokens are trainable and observation tokens are masked;
- cross-trajectory GAE matches the reference calculation with maximum error `7.435e-7`;
- all 16 expected critic updates occurred;
- final actor and critic gradient norms were nonzero (`1.1540` and `25.0287`).

## Deterministic dev-60 replication

All three evaluations use the same ordered 60-task dev set, one sample per task, temperature 0, and top-p 1.

| Metric | Base | CompactRL seed 17 | CompactRL seed 23 |
|---|---:|---:|---:|
| Exact match | 14/60 (23.3%) | 20/60 (33.3%) | 12/60 (20.0%) |
| Early fact | 2/20 | 8/20 | 2/20 |
| Latest update | 12/20 | 12/20 | 10/20 |
| Ordered plan | 0/20 | 0/20 | 0/20 |
| Invalid command rate | 19.0% | 26.0% | 0.0% |
| Truncated task rate | 30.0% | 46.7% | 0.0% |
| Mean compactions/task | 1.90 | 2.18 | 1.42 |
| Mean summary tokens/task | 94.3 | 93.9 | 50.8 |

Against base, seed 17 improved eight tasks and regressed two (exact two-sided McNemar `p=0.109375`). Seed 23 improved three and regressed five (`p=0.7265625`). Seed 23 was 8/60 below seed 17; their direct paired comparison has two improvements and ten regressions (`p=0.03857421875`).

Seed 23 nevertheless eliminated invalid commands and truncation on this fixed evaluation. Thus exact-match capability and protocol reliability moved in different directions; neither should be used as a proxy for the other.

## Value-function diagnosis

The critic is the leading source of instability in the current configuration:

- actor-phase critic gradient norms are measured before the configured global-norm clip and reached roughly 188 on seed 23;
- rollout-level value explained variance oscillated from `-0.1148` to `0.7086` over only eight resumed steps;
- seed 17 also showed unstable explained variance, including `-1.088` during its actor phase;
- advantages are currently not normalized;
- the report-faithful critic uses `reported_local` targets, two critic updates per actor update, critic LR `3e-6`, value clip `0.2`, and gradient clip `1.0`.

The next controlled experiment should resume the same seed-23 iteration-51 actor and critic checkpoint, preserve the sampled task stream and actor LR, and change only critic LR from `3e-6` to `1e-6`. This directly tests whether a less aggressive value update reduces oscillation and seed sensitivity without changing the CompactRL objective or masking semantics.

## Evidence files

Machine-readable evaluation rows, paired comparisons, and the consolidated summary are under `results/modal/replication_20260719/`. The Modal training and evaluation volume paths are embedded in those artifacts so the source rollouts remain traceable.
