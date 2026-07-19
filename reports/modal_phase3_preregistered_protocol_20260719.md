# Preregistered phase-3 reward-bearing protocol

## Objective

Phase 3 tests whether the raw-reward actor gate can remain safe **and** receive
enough positive on-policy evidence to learn. It does not reuse phase-2 dev or
test tasks for selection. All settings, seed order, gates, and test-open rules
below are committed before the first phase-3 Modal training run.

The machine-readable protocol is
`configs/phase3_reward_bearing.json`; the batch-size calculation is
`results/phase3_reward_batch_design.json`.

## Fresh data

`synthetic-memory-phase3-v1` changes the generator seed and adds a `phase3`
task-ID namespace. It preserves the same task grammar and compaction pressure:
12--18 events, peak context 1024, trigger 256, recent tail 2, and at most three
compactions.

| split | all rows | ordered-plan rows | SHA256 |
| --- | ---: | ---: | --- |
| train | 1440 | 480 | `f7e7d30bd79ca304cecf518baea73718a3d95126a484b2195678ee582ed03e8d` |
| dev | 180 | 60 | `b41ee653824acb5534d764cd296f8a55a3ba35fb78283a7e3628f200dea2517f` |
| locked test | 180 | 60 | `5fd1d81c406261ea54aafbe463e0a8185e9a98b86e1112ce0d83fcc8ab2e0b95` |

The train-only ordered-plan projection has 480 rows and SHA256
`50c5d15e4a31400c6164243f5454eb8ae776f1fa3f5582242c5bbf9bc47f9e17`.
The generator audit verifies every oracle, manifest hash, task balance, split
ID disjointness, and that required state lies outside the two-step recent tail.

## Batch-size choice

Only the critic-only portions of phase-2 seeds 23, 29, and 37 are used for this
calculation, because those 288 rollouts all come from the unchanged SFT actor.
They contain 12 positive tasks, an empirical rate of `4.17%`.

Under an explicitly approximate independent-Bernoulli calculation:

| rollout batch | estimated batch has >=1 positive | estimated chance >=4 of 8 actor batches are reward-bearing |
| ---: | ---: | ---: |
| 8 | 28.86% | 17.39% |
| 16 | 49.39% | 62.32% |
| **24** | **63.99%** | **88.19%** |
| 32 | 74.38% | 96.97% |

Batch 24 is selected. It uses three times the phase-2 rollout compute, covers
exactly the 480 fresh ordered-plan training rows across 20 batches before
loader-level reshuffling/repetition, and retains compute margin relative to
batch 32. The probability model is a sizing heuristic, not a confidence
interval or guarantee: tasks and seeds are correlated, and actor updates make
later rewards endogenous.

## Fixed training recipe

- Qwen2.5-0.5B-Instruct grammar-SFT run
  `20260719T055604Z_b57793840f73_plan_grammar_sft_s23`, iteration 9
- profile `ordered_plan_phase3_reward_gated`
- 20 updates, batch/global batch 24
- first 12 updates critic-only; final eight actor-eligible
- actor / critic LR `1e-6 / 3e-6`
- two critic optimizer steps per batch; KL coefficient zero
- actor step only if the current batch has a positive raw verifier reward
- deterministic SGLang request seeds and deterministic Megatron training
- four A10 GPUs, maximum token packing 4096 per GPU

Seed order is fixed before launch:

1. training/rollout `41/47`;
2. `53/59`;
3. `67/71` only if either of the first two misses a gate.

## Training and dev gates

Each seed must have at least four reward-bearing actor-phase batches, at least
four actor optimizer updates, exactly 40 critic updates, a passing independent
GAE audit on an actor-updated batch, and a passing final-batch schedule audit.
The final audit may correctly be a skip audit if the last batch has no positive
reward.

The frozen SFT baseline and each actor are evaluated on all 60 fresh
ordered-plan dev tasks. A seed passes dev only if it:

- improves exact match by at least 10 percentage points (six tasks);
- has more paired improvements than regressions;
- raises summary micro milestone recall by at least 15 percentage points;
- increases invented-plan-token rate by no more than five points; and
- has zero invalid commands, truncations, and early submissions.

## Locked-test rule

Do not open `data/synthetic_phase3/test.jsonl` in Modal evaluation until two
independent seeds pass every training and dev gate. If that happens, evaluate
the frozen SFT actor and both preselected iteration-19 actors on all 60 fresh
ordered-plan test tasks exactly once. There is no checkpoint, seed, or
hyperparameter selection after opening test. If the first two seeds do not
both pass, the protocol records failure (and may run the preregistered third
diagnostic seed) without reading the locked-test result.

This gate is intentionally stronger than phase 2. It treats a safe no-op as a
valid systems result but not as capability learning, and it requires both
reward-bearing updates and held-out mechanism improvement before scale-up.
