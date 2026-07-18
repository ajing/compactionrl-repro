# Deterministic checkpoint evaluation after actor/critic isolation

Date: 2026-07-18

## Outcome

The fixed held-out evaluator works end to end: it loads a Megatron distributed checkpoint, synchronizes the actor into SGLang, runs the CompactRL environment at temperature 0, and writes logical-task metrics. It also uncovered a checkpoint ownership bug in the first scale runs.

The earlier scale checkpoint was not a valid actor checkpoint. Pinned slime saves the actor and critic sequentially. Both roles inherited the same `--save` directory, so the later critic save replaced the actor shards. Loading that directory for evaluation produced repeated numeric strings and a 100% invalid-command rate.

Commit `85f2bb9` now renders role-specific settings at runtime:

- actor: `<run>/checkpoints`
- critic: `<run>/checkpoints/critic`

## Fixed live run

Run `20260718T222227Z_85f2bb994f04_full_s23` used 50 critic-only rollouts followed by two actor+critic rollouts. It completed in 1,312.86 seconds. Both iteration-51 trackers and shard trees were present in their distinct directories.

The final artifact audit passed all 12 gates, including compact sibling structure, execution-summary-execution paths, trainable summary tokens, masked observations, cross-trajectory GAE numerical parity, nonzero actor and critic gradients, 104 configured critic updates, and a post-update checkpoint. The last actor gradient norm was 3.0291.

## Fixed deterministic dev comparison

Both evaluations use the same 60 dev tasks, one sample per task, temperature 0, top-p 1, and the same held-out data order.

| Metric | Base Qwen2.5-0.5B | Fixed full, 2 actor updates |
|---|---:|---:|
| Exact match | 14/60 (23.3%) | 12/60 (20.0%) |
| Accuracy after compaction | 23.3% | 20.0% |
| Invalid command rate | 19.0% | 21.5% |
| Truncated task rate | 30.0% | 33.3% |
| Mean summary tokens/task | 94.3 | 99.8 |
| Early fact | 2/20 | 1/20 |
| Latest update | 12/20 | 11/20 |
| Ordered plan | 0/20 | 0/20 |

At the task level, two failures became correct, four correct base answers regressed, and 54 tasks were unchanged. This is a real negative result: checkpoint isolation and the algorithmic integration are now verified, but two actor updates do not improve held-out capability.

## Interpretation and next gate

The 52-rollout training curve had a 12.75% mean on-policy exact-match rate during critic warmup. Actor rollout 50 contained 2/8 positive logical trajectories; rollout 51 contained 0/8. The current phase-one training data contains early-fact and latest-update tasks but no ordered-plan tasks, matching the 0/20 ordered-plan result in both models.

The next useful experiment is the repaired 60-rollout full run: 50 critic warmup plus 10 actor updates, followed by the same deterministic dev-60 evaluation. We should require a positive paired exact-match delta without a material protocol-regression increase before spending quota on a longer run or opening the test split.

Machine-readable metrics are in `results/modal/checkpoint_eval_20260718/summary.json`.
