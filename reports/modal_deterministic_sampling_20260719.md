# Deterministic CompactRL sampling on slime/SGLang

Date: 2026-07-19

## Outcome

Two independent 4×A10 CompactRL runs produced exactly the same eight temperature-1 logical trajectories. Every task ID, model-generated token, environment token, loss mask, terminal outcome, compaction path, and request-seed record matched under the saved-trajectory SHA-256 gate.

This validates common-random-number sampling for controlled training ablations. It does not make the GPU optimizer bitwise deterministic: actor gradient norms were `29.3284` and `29.2947`, while final critic gradient norms were `892.798` and `881.365` despite identical input trajectories.

## Contract

Both runs used clean source commit `912aa1a178fe04532858bf51eb3010d0baf00606`, Qwen2.5-0.5B-Instruct, model seed 23, rollout seed 42, temperature 1.0, one actor update, and two critic updates. Each run started independently from the same converted base actor and critic.

slime's `--sglang-enable-deterministic-inference` injects a base sampling seed. The CompactRL rollout derives a request seed from:

```text
(base seed, logical rollout id, task id, action|summary, generation index)
```

This prevents sequential action and summary requests from restarting the same random stream while aligning corresponding requests across experiment arms.

## Live audit

| Gate | Run A | Run B |
|---|---:|---:|
| Logical tasks | 8 | 8 |
| Complete compact groups | 8 | 8 |
| Request seed records | 183 | 183 |
| Unique request seeds | 183 | 183 |
| Maximum GAE parity error | 9.34e-6 | 7.31e-6 |
| Actor gradient norm | 29.328 | 29.295 |
| Final critic gradient norm | 892.798 | 881.365 |
| E2E audit | pass | pass |

The exact comparison reports:

```text
all_task_streams_match   = true
all_trajectories_match   = true
matching trajectories    = 8/8
matching updates         = 1/1
```

The raw `.pt` files have different whole-file hashes because serialized artifacts include run-specific or numerically nondeterministic state. The comparison deliberately hashes canonical logical trajectory content rather than container bytes.

## Decision

Use deterministic rollout seed 42 for the next matched KL `0` versus `0.05` continuation from iteration 51. Require update 52—the first update from identical weights—to match exactly. Later trajectories may diverge because the actor objectives and therefore policies differ, but corresponding generation requests will continue to use common random numbers.

## Evidence

Lightweight manifests, both E2E audits, all eight per-task trajectory hashes, and the exact comparison are under `results/modal/deterministic_sampling_20260719/`.

Run A: <https://modal.com/apps/ajing/main/ap-WGDv4Po5kTp13WR9Os4EmN>

Run B: <https://modal.com/apps/ajing/main/ap-kAMkKQbe0f3AoqYuSt6QQS>

Comparison: <https://modal.com/apps/ajing/main/ap-xc5i7hSUlWa9gEeXIdIxmi>
