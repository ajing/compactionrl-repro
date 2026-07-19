# CompactRL deterministic second-seed KL replication

Date: 2026-07-19

## Outcome

The no-KL CompactRL continuation now has positive held-out evidence on a
second model seed. Seed 17 scores 29/60 on deterministic dev-60 versus 14/60
for frozen Qwen2.5-0.5B-Instruct, with 17 paired improvements, two regressions,
and exact McNemar `p=0.0007286`. It retains 13/20 early facts and 16/20 latest
updates, compared with 2/20 and 12/20 for the frozen base.

Together with the controlled seed-23 result of 26/60 versus 14/60
(`+15/-3`, `p=0.00754`), this passes the planned second-model-seed gate for
the synthetic early-fact/latest-update task. The claim remains deliberately
narrow: both seeds score 0/20 on ordered-plan, both continuations inherit
their respective 60-update source training runs, and the same fixed dev set is
used throughout. This is replicated synthetic long-horizon retention, not a
GLM-scale or general agent-planning result.

Actor reference KL `0.05` is not a stable winner. On seed 17 it scores 32/60
versus 29/60 for no KL, but the direct paired comparison is only `+6/-3` with
`p=0.5078`. On seed 23 the same coefficient scored 19/60 versus 26/60. The
effect therefore changes sign across model seeds (`+3`, then `-7`), while no
KL is much more stable (`29/60` and `26/60`). Keep KL `0` as the default.

## Controlled experiment contract

Both arms resume the same seed-17 iteration-59 actor and critic:

```text
/results/runs/20260718T230112Z_85f2bb994f04_full_s17
```

They process the same 64 logical tasks in the same order over updates 60-67.
Both use actor LR `2e-6`, critic LR `1e-6`, two critic updates per actor update,
reported-local CompactRL value targets, stable SGLang request seeds from
rollout seed `42`, and the pinned slime Megatron reproducibility recipe:

```text
--sglang-enable-deterministic-inference
--deterministic-mode
NCCL_ALGO=Ring
NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_DEVICE_MAX_CONNECTIONS=1
```

The only objective difference is the actor-only k3 reference term:

```text
KL 0.00: no reference-KL term
KL 0.05: loss = pg_loss + 0.05 * k3_kl_loss
```

Both manifests record source commit `c5b75adb07b5...`, a clean worktree, and
identical mounted-source hash
`cc7d1c3ac67c14462b2469aa04e37499d0d321049ae151781b19511a43da966d`.

## Exact pre-objective parity

Update 60 provides an unusually strong control. Before either optimizer has
taken an arm-specific step:

- all eight task IDs, sampled token trajectories, and outcomes match exactly;
- all nine recorded rollout/value fields match exactly, including value,
  advantage, return, explained variance, and compaction-boundary value gaps;
- both critic updates match exactly: value losses `0.0821142`, `0.0893111`
  and gradient norms `111.7502`, `117.8947`;
- actor PG loss, entropy, and rollout/train log-prob difference match exactly.

The actor then diverges exactly where intended. The no-KL gradient norm is
`2.47652`; the KL arm adds k3 loss `0.0227170`, changes total loss from
`-0.2230327` to `-0.2218968`, and has gradient norm `2.65944`. Across all eight
KL updates, `loss = pg_loss + 0.05 * k3_kl_loss` passes with maximum residual
`2.31e-8`.

After that objective-specific update, policy trajectories are expected to
diverge even under the same request seeds. All task streams remain identical;
one of eight trajectory vectors and three of eight outcome vectors match.
This validates the deterministic optimizer control at the full eight-update
scale without confusing intended treatment divergence with nondeterminism.

## Runtime and value audit

Both 4×A10 jobs pass every final live E2E gate. Each audit observes eight
compacted logical rollouts, trainable summary segments, 16 critic updates,
finite actor/critic gradients, role-isolated iteration-67 checkpoints, exactly
two Megatron deterministic-mode initializations, and independently recomputed
cross-trajectory GAE. Maximum advantage discrepancies are `5.43e-7` for no KL
and `7.18e-7` for KL `0.05`.

| Metric | KL 0 | KL 0.05 |
|---|---:|---:|
| Training exact match | 10/64 | 15/64 |
| Early-fact training matches | 3 | 4 |
| Latest-update training matches | 7 | 11 |
| Mean actor gradient norm | 2.3502 | 2.9293 |
| Mean rollout/train log-prob difference | 0.01858 | 0.01942 |
| Mean critic gradient norm | 87.3767 | 88.0327 |
| Mean critic value loss | 0.07346 | 0.08367 |
| Mean value explained variance | 0.1930 | 0.1292 |
| Mean compaction-boundary value gap | 0.1505 | 0.1648 |

The KL arm earns more on-policy rewards but has worse aggregate value loss,
explained variance, and boundary gap. These post-divergence critic diagnostics
are policy-distribution diagnostics, not a causal value-function comparison.
The exact update-60 parity is the relevant value-path control.

## Deterministic dev-60

| Metric | Frozen base | Seed-17 source | KL 0 | KL 0.05 |
|---|---:|---:|---:|---:|
| Exact match | 14/60 | 20/60 | **29/60** | **32/60** |
| Early fact | 2/20 | 8/20 | **13/20** | **15/20** |
| Latest update | 12/20 | 12/20 | **16/20** | **17/20** |
| Ordered plan | 0/20 | 0/20 | 0/20 | 0/20 |
| Invalid command rate | 19.0% | 26.0% | 16.6% | **12.6%** |
| Truncated task rate | 30.0% | 46.7% | 30.0% | 30.0% |

Relative to the seed-17 source checkpoint, no KL changes 14 tasks positively
and five negatively (`p=0.06357`); KL `0.05` changes 14 positively and two
negatively (`p=0.004181`). Relative to frozen base, no KL is `+17/-2`
(`p=0.0007286`) and KL `0.05` is `+19/-1` (`p=0.00004005`). These comparisons
show that the deterministic continuation is beneficial on this seed. They do
not establish that KL causes the gain because KL versus its matched no-KL arm
is not significant and reverses direction on seed 23.

## Decision and next gate

1. Keep `--kl-loss-coef 0.0` as the reproduction default. It is simpler and
   stable across the two model seeds; KL `0.05` remains a documented
   heterogeneous ablation.
2. Treat early-fact/latest-update retention as replicated on this synthetic
   benchmark: no KL beats frozen base on seed 23 and seed 17 with strong paired
   results.
3. Do not claim ordered long-horizon planning. All four checkpoints in this
   evaluation remain 0/20 on ordered-plan.
4. Before changing reward shaping or spending on a longer RL run, execute the
   missing 4096-token no-compaction learnability control. If the base model
   cannot solve ordered-plan with the full trace visible, the right next step
   is grammar/task warm-start, not more sparse-reward CompactRL updates.

## Evidence

Machine-readable manifests, audits, log-derived checks, curves, exact
pre-objective parity, objective checks, evaluation rows, and paired comparisons
are under `results/modal/deterministic_seed17_kl_replication_20260719/`.

- no-KL training: <https://modal.com/apps/ajing/main/ap-m4JUiGetC4RQkRyg0spptg>
- KL `0.05` training: <https://modal.com/apps/ajing/main/ap-luDfaFcshtW24qcqEZ4hcF>
- stream comparison: <https://modal.com/apps/ajing/main/ap-xNCAJ1yCANUsS17CBCFWzk>
- no-KL evaluation: <https://modal.com/apps/ajing/main/ap-cmmEI9dtsQPAqZTxkgfgaL>
- KL `0.05` evaluation: <https://modal.com/apps/ajing/main/ap-BASOdj0YiKakJDt63rJ6RA>
