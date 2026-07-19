# CompactRL actor reference-KL dose response

Date: 2026-07-19

## Outcome

Actor-only k3 reference KL at coefficient `0.05` produced the first positive held-out long-horizon memory signal in the scaled LLM experiment. The checkpoint scored 21/60 on deterministic dev-60, including 12/20 `early_fact` tasks whose answer must survive compaction. The matched no-KL continuation scored 13/60 and 2/20 respectively. The paired comparison is 10 improvements versus 2 regressions (`p=0.03857421875`), while invalid commands fell from 36.4% to 18.2% and truncation fell from 65.0% to 28.3%.

This is a positive candidate result, not yet replicated proof of CompactRL capability. Versus KL `0.01`, the comparison is 13 improvements versus 6 regressions (`p=0.1671`); versus the frozen base it is 11 versus 4 (`p=0.1185`); and versus the prior positive seed-17 checkpoint it is 7 versus 6 (`p=1.0`). Ordered-plan remains 0/20. Training task IDs are controlled, but temperature-1 trajectories are not driven by common random numbers.

## Experiment contract

KL `0`, `0.01`, and `0.05` resume the same seed-23 iteration-51 actor and critic checkpoint. All use actor LR `2e-6`, critic LR `1e-6`, reported-local CompactRL targets, two critic updates per actor update, global batch size 8, and a 2,048-token dynamic packing budget.

The new arm changes only the actor objective:

```text
--use-kl-loss --kl-loss-coef 0.05 --kl-loss-type k3
```

The critic explicitly disables KL. Reward, cross-trajectory GAE, returns, and value targets are unchanged. The frozen reference is the converted base Qwen2.5-0.5B-Instruct checkpoint. GLM-5 does not disclose this coefficient, so this remains a slime-compatible engineering ablation rather than a report-reported reproduction setting.

The run used 4×A10G and completed in 997.5 seconds. The deterministic 60-task evaluation completed in 235.1 seconds.

## Runtime and objective verification

Run `20260719T022130Z_18bbd3764544_full_s23` passed all 12 E2E gates:

- 8 actor updates at `2e-6` and 16 critic updates at `1e-6`;
- mean and maximum k3 KL estimates of `0.004766` and `0.009520`;
- all eight actor losses satisfy `loss = pg_loss + 0.05 * kl_loss` within maximum residual `1.05e-8`;
- cross-trajectory GAE parity within `1.01e-6`;
- trainable summary tokens and masked execution-observation tokens;
- separate actor and critic iteration-59 checkpoints.

The mean weighted KL contribution is `2.38e-4`, about 3.04× the KL `0.01` arm even though its sampled mean k3 estimate is lower. This confirms the stronger penalty was mechanically active.

## Optimization dose response

| Metric | KL 0 | KL 0.01 | KL 0.05 |
|---|---:|---:|---:|
| Mean actor gradient norm | 2.484 | 2.296 | 2.485 |
| Maximum actor gradient norm | 3.958 | 3.929 | 5.444 |
| Mean rollout/train log-prob difference | 0.01885 | 0.01684 | 0.01934 |
| Mean k3 KL estimate | n/a | 0.007845 | 0.004766 |
| Mean weighted KL contribution | 0 | 0.0000784 | 0.0002383 |
| Mean critic gradient norm | 47.932 | 69.815 | 41.511 |
| Mean critic value loss | 0.04715 | 0.06113 | 0.04818 |
| Mean value explained variance | 0.3481 | 0.3888 | 0.3755 |
| Mean compaction-boundary value gap | 0.1815 | 0.1700 | 0.1799 |

The optimizer diagnostics are finite and healthy, but not monotonic in KL coefficient. Because all eight KL `0.01` and `0.05` outcome vectors differ despite identical task IDs, critic and trajectory-level deltas cannot be causally assigned to the coefficient alone.

## Deterministic dev-60

| Metric | Base | KL 0 | KL 0.01 | KL 0.05 |
|---|---:|---:|---:|---:|
| Exact match | 14/60 | 13/60 | 14/60 | **21/60** |
| Early fact | 2/20 | 2/20 | 1/20 | **12/20** |
| Latest update | 12/20 | 11/20 | 13/20 | 9/20 |
| Ordered plan | 0/20 | 0/20 | 0/20 | 0/20 |
| Invalid command rate | 19.0% | 36.4% | 22.0% | **18.2%** |
| Truncated task rate | 30.0% | 65.0% | 41.7% | **28.3%** |

The important shift is task composition, not only aggregate score. Relative to no KL, all ten newly solved tasks are `early_fact`; the two regressions are `latest_update`. This is consistent with better preservation of an early answer across one or more compactions, while it does not solve ordered multi-step planning.

## Decision

Keep KL `0` as the paper-reproduction default because the GLM-5 report does not specify a reference-KL coefficient. Promote KL `0.05` to the leading engineering candidate for the long-horizon experiment.

The next gate is reproducibility, not a larger coefficient. Add deterministic per-sample common-random-number seeds to the slime/SGLang rollout path, then repeat KL `0` versus `0.05` from a shared checkpoint and replicate the positive arm under a second training seed. The result should only graduate to a capability claim if the early-fact advantage survives those controls.

## Evidence

Machine-readable manifests, full task rows, audit, objective parity, value diagnostics, task-stream comparison, and paired comparisons are under `results/modal/kl_dose_response_20260719/`.

Training run: <https://modal.com/apps/ajing/main/ap-GYhk3Z3xwCTyTDWCWQHT1k>

Evaluation run: <https://modal.com/apps/ajing/main/ap-OkBXc5pseWFyUVIMV5yyTP>
