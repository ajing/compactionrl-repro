# CompactRL deterministic no-KL replication

Date: 2026-07-19

## Outcome

The deterministic no-KL checkpoint's aggregate held-out gain survives an
independent same-seed rerun. The original scores 26/60 and the repeat scores
25/60 on the same deterministic dev-60 set; their paired comparison is eight
improvements versus nine regressions (`p=1.0`). Both beat the frozen base's
14/60 with favorable paired tests: `+15/-3`, `p=0.00754` for the original and
`+15/-4`, `p=0.01921` for the repeat.

This is now replicated against residual GPU noise for one source checkpoint
and one model seed. It is not yet a cross-seed capability claim. The task-type
composition is also unstable: the original is 10/20 early-fact and 16/20
latest-update, while the repeat is 16/20 and 9/20. Both remain 0/20 on ordered
planning.

## Exact rerun contract

Both runs resume the same iteration-51 actor and critic:

```text
/results/runs/20260718T222227Z_85f2bb994f04_full_s23
```

They use model seed `23`, rollout seed `42`, eight updates, the same 64 task
IDs in order, actor LR `2e-6`, critic LR `1e-6`, two critic updates per actor
update, no actor reference KL, and deterministic SGLang request-local sampling.
The original and repeat record the same mounted source-tree hash
`14205bc60f12d4999a4c68b0f10f256aa148657e9c62ff84c2f46f2e4b12fcc0`.
The repeat source commit is clean.

The repeat completed in 645.9 seconds on 4×A10 and passed the complete final
audit: 16 critic updates, finite actor and critic gradients, eight compact
logical rollouts, trainable summary segments, GAE parity within `4.64e-7`, and
separate iteration-59 actor and critic checkpoints.

## What deterministic sampling did and did not reproduce

Update 52 is exact: all eight saved token trajectories and all outcomes match.
After the first update, trajectories diverge despite the same objective.
Across all eight updates, only one trajectory vector and two outcome vectors
match. The total training exact-match count happens to remain 19/64 in both
runs, but its composition moves from 1 early + 18 latest to 5 early + 14
latest.

The cause is now concrete rather than hypothetical. This experiment enabled
slime's deterministic SGLang inference but did not enable the pinned framework's
separate Megatron `--deterministic-mode` recipe. Even on the identical update-52
tokens, mean value predictions differ by about `0.0023`; actor gradient norm is
`2.6069` versus `2.5845`. Those small first-step differences alter later
temperature-1 samples.

## Value-function reproducibility

| Metric | Original | Repeat | Repeat delta |
|---|---:|---:|---:|
| Mean actor gradient norm | 2.4813 | 3.2963 | +32.8% |
| Mean critic gradient norm | 69.4107 | 92.3297 | +33.0% |
| Mean critic value loss | 0.07750 | 0.09526 | +22.9% |
| Mean value explained variance | 0.4423 | 0.3387 | -0.1036 |
| Mean compaction-boundary value gap | 0.2235 | 0.1943 | -13.1% |

The critic implementation is numerically correct in both runs, but these
aggregate diagnostics are not stable enough to select a value-function setting
from one continuation. A lower single-run value loss or boundary gap should be
treated as optimization evidence, not capability evidence. The repository now
exposes the missing training-determinism switch for a direct follow-up.

## Deterministic dev-60

| Metric | Frozen base | Original | Repeat |
|---|---:|---:|---:|
| Exact match | 14/60 | **26/60** | **25/60** |
| Early fact | 2/20 | 10/20 | **16/20** |
| Latest update | 12/20 | **16/20** | 9/20 |
| Ordered plan | 0/20 | 0/20 | 0/20 |
| Invalid command rate | 19.0% | 23.1% | **13.6%** |
| Truncated task rate | 30.0% | 43.3% | **25.0%** |

Relative to base, the repeat improves 14 early-fact tasks and regresses none.
Its latest-update result is weaker, with one improvement and four regressions.
This makes the reproduced evidence unusually specific: CompactRL training has
twice produced a large early-memory gain at this checkpoint, but has not
produced ordered planning and does not yet show a stable latest-versus-early
tradeoff.

## Decision

Graduate deterministic no-KL from a single-run candidate to a
**same-seed replicated candidate**. Do not yet call it a general CompactRL
capability gain. Two runs share the same source checkpoint, training task
stream, model seed, and request random numbers; they test robustness to GPU
execution noise, not generalization across training seeds.

The next gates are:

1. run duplicate two-update jobs with both deterministic sampling and slime's
   deterministic Megatron recipe, requiring update 1 trajectories and gradient
   diagnostics to match;
2. if that passes, repeat the controlled continuation from a second model seed;
3. retain ordered-plan 0/20 as an explicit unsolved limitation.

## Evidence

Repeat manifests, audit, curve, value diagnostics, full dev task rows, stream
hashes, and paired comparisons are under
`results/modal/deterministic_no_kl_replication_20260719/`. Original evidence is
under `results/modal/controlled_kl_replication_20260719/`.

- repeat training: <https://modal.com/apps/ajing/main/ap-zzAEAJfuzPtBbvNbll7rVZ>
- trajectory comparison: <https://modal.com/apps/ajing/main/ap-ejsM56jQw7sID0quJPXxg6>
- repeat evaluation: <https://modal.com/apps/ajing/main/ap-vO35wJaxmttxngcdv0Ry1Q>
