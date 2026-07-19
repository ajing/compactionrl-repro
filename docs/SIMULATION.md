# Synthetic data and recommended first settings

The synthetic environment is designed to answer one narrow causal question:

> Can training the compaction summary improve success when task-relevant state
> is no longer present in the preserved recent-history tail?

It is not intended to stand in for SWE-bench or Terminal-Bench.

## Dataset

The committed `synthetic-memory-v1` dataset contains 360 deterministic tasks:

| Split | Rows | Early fact | Latest update | Ordered plan |
| --- | ---: | ---: | ---: | ---: |
| Train | 240 | 80 | 80 | 80 |
| Dev | 60 | 20 | 20 | 20 |
| Test | 60 | 20 | 20 | 20 |

Each task has 12-18 sequential records. Average observation length is about 24
whitespace-delimited words. In every task, the final required fact is more than
two records before submission, so a `k=2` recent tail is insufficient.

Task families:

- `early_fact`: retain one authoritative code revealed near the start.
- `latest_update`: discard stale values and retain the last authoritative
  update.
- `ordered_plan`: retain three milestones and their order across the trace.

The action grammar is deliberately tiny:

```text
next
{"requested_key":"value"}
```

The exact verifier gives reward `1` only if the agent observes `END` and
submits the exact current JSON state. Early submission, malformed JSON, and an
incorrect state get `0`.

## Files and schema

```text
data/synthetic/train.jsonl
data/synthetic/dev.jsonl
data/synthetic/test.jsonl
data/synthetic/manifest.json
```

Phase 3 adds a separately namespaced, preregistered dataset so the opened
phase-2 test is not reused for selection:

```text
data/synthetic_phase3/train.jsonl               1440 rows
data/synthetic_phase3/ordered_plan_train.jsonl   480 train-only rows
data/synthetic_phase3/dev.jsonl                  180 rows, 60 per task type
data/synthetic_phase3/test.jsonl                 180 rows, 60 per task type
data/synthetic_phase3/manifest.json
```

Each JSONL row follows slime's prompt/label/metadata shape:

```json
{
  "prompt": "sequential console instruction",
  "label": "{\"access_code\":\"123456\"}",
  "metadata": {
    "task_id": "sim-train-...",
    "task_type": "early_fact",
    "events": [{"kind": "...", "relevant": true, "text": "..."}],
    "answer": {"access_code": "123456"},
    "oracle_summary": "Current state: access_code=123456.",
    "recommended_compaction": {"context_budget": 1024, "trigger_threshold": 256}
  }
}
```

Only `prompt` is shown to the policy initially. `metadata.events` drives the
environment one record at a time; `metadata.answer` is verifier-private.

Generate and verify:

```bash
PYTHONPATH=src python3 scripts/generate_sim_data.py
PYTHONPATH=src python3 scripts/summarize_sim_data.py

PYTHONPATH=src python3 scripts/generate_sim_data.py \
  --config configs/simulation_phase3.json \
  --output-dir data/synthetic_phase3
PYTHONPATH=src python3 scripts/summarize_sim_data.py data/synthetic_phase3
```

The manifest pins SHA-256 hashes. `summarize_sim_data.py` checks hashes, split
leakage, every oracle reward, task balance, and the recent-tail condition.

## Why these settings are reasonable

Three configuration files separate evidence from assumptions:

- `configs/paper_reported.json`: only settings disclosed by the paper. Missing
  values remain `null`.
- `configs/slime_8gpu_debug.json`: a practical first integration run for a
  1B-3B model on eight GPUs. Every non-reported choice is labeled.
- `configs/experiment_matrix.json`: controlled baselines and ablations.

The debug preset uses:

| Setting | Value | Reason |
| --- | ---: | --- |
| Peak context | 1024 | Calibrated so Qwen chat scaffolding does not dominate the compacted window |
| Trigger threshold | 256 | One quarter of context; enough room for the summary request |
| Response cap | 256 | Debug preset; live rollout separately caps actions at 48 and summaries at 128 |
| Maximum compactions | 3 | Matches the paper-reported limit; effective budget `1024 x 4 = 4096` |
| Recent atomic steps | 2 | Paper-reported default |
| Samples per prompt | 1 | Paper uses PPO with group size one |
| Global/rollout batch | 32 | Debug-scale assumption |
| Actor / critic LR | `2e-6` / `3e-6` | Paper-reported values |
| Critic warm-up | 50 updates | Paper-reported value |
| GAE | length-adaptive, alpha `1.5` | Paper-reported rule |
| Gamma | `1.0` | Explicit assumption |
| PPO/value clip | `0.2` / `0.2` | Explicit conservative assumption |
| KL / entropy | `0` / `0` | Isolate the causal algorithm first |
| Critic:actor updates | `1:1` | Public-slime starting point; paper reports `2:1` |

The settings deliberately optimize for debugging rather than throughput or
paper-score matching.

Render the algorithm-specific slime arguments:

```bash
python3 scripts/render_slime_args.py configs/slime_8gpu_debug.json
```

You still need model architecture, checkpoint, tokenizer/tool parser, custom
rollout, dataset, and cluster arguments.

## Recommended experiment order

1. **Long-context base control.** Evaluate the base model at context 4096 with
   no compaction. If it solves fewer than 20% of dev tasks, the model probably
   has not learned the command grammar; RL reward will be too sparse.
2. **Optional grammar warm-start.** SFT on oracle `next ... submit` transcripts
   for one epoch. Do not teach oracle summaries if the experiment is intended
   to test whether RL learns summary content.
3. **Tokenizer calibration.** Run 20 dev tasks with the real chat template.
   Adjust peak context, not the data, until at least 80% trigger compaction and
   reconstructed `summary + k=2 tail` fits reliably.
4. **Inference-only baseline.** Base model with `1024 x 4` effective compaction.
5. **Primary comparison.** Frozen-summary compaction training versus full
   CompactionRL. This is the smallest comparison that tests summary learning.
6. **Optimization ablations.** Remove token normalization and cross-trajectory
   GAE separately.
7. **Freeze decisions.** Select settings on dev across seeds 7, 17, and 29;
   open the test split once.

The full eight-arm specification is in `configs/experiment_matrix.json`.

## Metrics

Primary:

- exact-match Pass@1 with compaction;
- accuracy conditioned on at least one compaction;
- mean and per-seed delta between full and frozen-summary training.

Operational guardrails:

- fraction of trajectories that compact;
- compactions and summary tokens per rollout;
- invalid-command and early-submit rates;
- reconstructed-context token count;
- reward by task family;
- base long-context accuracy.

The main causal result is credible only if full CompactionRL beats both
inference-only compaction and frozen-summary training while the long-context
control confirms that the underlying task is learnable.

The implemented Qwen2.5-0.5B control scores 40/60 with no compaction: both
scalar-state families are 20/20, while ordered-plan is 0/20 because the model
uses the wrong JSON schema. See
[`reports/modal_full_context_learnability_20260719.md`](../reports/modal_full_context_learnability_20260719.md).
The next calibration supplies only the plan representation
`{"plan":"FIRST>SECOND>THIRD"}`; it does not expose milestone values.
