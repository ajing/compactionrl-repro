# CompactRL critic learning-rate ablation

Date: 2026-07-19

## Outcome

Reducing the resumed critic learning rate from `3e-6` to `1e-6` made value fitting and the coupled actor update substantially more stable, but it did **not** establish a held-out capability improvement.

The lower-LR checkpoint scored 13/60 on the deterministic dev set versus 12/60 for the `3e-6` continuation. The paired change was three improvements and two regressions (`p=1.0`), while invalid commands rose from 0% to 36.4% and truncated tasks rose from 0% to 65%. The one-task gain is noise, not a result to promote.

## Controlled continuation

Both arms resume the same seed-23 iteration-51 actor and critic checkpoint:

`/results/runs/20260718T222227Z_85f2bb994f04_full_s23`

The actor LR (`2e-6`), task stream, batch size, token budget, model, seed, actor/critic masks, reported-local value targets, and update counts are held fixed. Only the critic LR changes. Each arm runs rollouts 52 through 59 on 4×A10G: one actor, one critic, and two rollout GPUs.

All 64 task IDs match in the same order. Because rollouts sample at temperature 1, only two of eight per-update outcome vectors match. This is a task-stream-controlled comparison, not a bitwise trajectory-controlled comparison.

## Resume correctness

The first attempted ablation exposed a Megatron resume trap. `--override-opt-param-scheduler` updates the restored scheduler's configured maximum LR, but the loaded optimizer param groups retain their checkpoint `max_lr`, which the scheduler reads preferentially.

The integration now installs a standard slime pre-train hook on resumed runs. It synchronizes only default optimizer param groups to the requested role LR, preserves model weights, Adam moments, and scheduler progress, and leaves custom parameter groups untouched. Runtime logs verify:

- 16/16 critic updates at exactly `3e-6` in the baseline arm;
- 16/16 critic updates at exactly `1e-6` in the candidate arm;
- 8/8 actor updates at exactly `2e-6` in both arms.

## Optimization diagnostics

All gradient norms below are measured before the configured global-norm clip of 1.0.

| Metric | Critic LR `3e-6` | Critic LR `1e-6` | Change |
|---|---:|---:|---:|
| Mean critic gradient norm | 80.186 | 47.932 | -40.2% |
| Maximum critic gradient norm | 188.082 | 81.456 | -56.7% |
| Mean critic value loss | 0.09501 | 0.04715 | -50.4% |
| Mean value explained variance | 0.2652 | 0.3481 | +0.0829 |
| Mean compaction-boundary value gap | 0.1549 | 0.1815 | +17.1% (worse) |
| Mean actor gradient norm | 3.840 | 2.484 | -35.3% |
| Maximum actor gradient norm | 9.534 | 3.958 | -58.5% |
| Maximum rollout/train log-prob difference | 0.02938 | 0.02422 | -17.6% |

The E2E artifact audit passed all 12 gates for the `1e-6` arm. It observed all 16 expected critic updates, reconstructed cross-trajectory GAE within `4.83e-7`, found finite nonzero actor and critic gradients, and verified separate iteration-59 checkpoints.

This result supports a narrow conclusion: the value optimizer was too aggressive for this small continuation, and reducing its LR attenuates both critic and downstream actor gradient excursions. It does not solve compaction-boundary calibration, and lower fit loss alone is not a capability metric.

## Deterministic dev-60

| Metric | Base model | Seed 17 | Seed 23, critic `3e-6` | Seed 23, critic `1e-6` |
|---|---:|---:|---:|---:|
| Exact match | 14/60 | 20/60 | 12/60 | 13/60 |
| Early fact | 2/20 | 8/20 | 2/20 | 2/20 |
| Latest update | 12/20 | 12/20 | 10/20 | 11/20 |
| Ordered plan | 0/20 | 0/20 | 0/20 | 0/20 |
| Invalid command rate | 19.0% | 26.0% | 0.0% | 36.4% |
| Truncated task rate | 30.0% | 46.7% | 0.0% | 65.0% |

Direct paired comparisons for the `1e-6` checkpoint are:

- versus `3e-6`: 3 improved, 2 regressed, exact McNemar `p=1.0`;
- versus base: 2 improved, 3 regressed, exact McNemar `p=1.0`;
- versus seed 17: 0 improved, 7 regressed, exact McNemar `p=0.015625`.

The lower critic LR therefore does not rescue the seed replication. More importantly, exact match and protocol reliability move independently: a nominal one-task gain can coexist with a large rise in invalid actions and context exhaustion.

## Decision and next gate

Keep `3e-6` as the report-faithful default. Retain `1e-6` as an explicit stabilization ablation rather than promoting it.

The next controlled run should keep the `1e-6` critic and add a small actor-only reference KL loss. This directly targets policy drift while leaving CompactRL rewards, value targets, and critic training unchanged. The GLM-5 report does not disclose this coefficient, so it must be labeled an engineering ablation rather than part of the reproduction claim.

## Evidence

Machine-readable manifests, audits, parsed diagnostics, full deterministic task rows, and paired comparisons are under `results/modal/value_lr_ablation_20260719/`.

Modal deployment: <https://modal.com/apps/ajing/main/deployed/compactionrl-slime-e2e>
