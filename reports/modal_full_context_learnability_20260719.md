# CompactRL full-context learnability control

Date: 2026-07-19

## Outcome

Frozen Qwen2.5-0.5B-Instruct scores 40/60 when the complete synthetic trace is
visible in one 4096-token context: early-fact and latest-update are both 20/20,
while ordered-plan remains 0/20. The same frozen checkpoint scores 14/60 under
the `1024 x 4` compaction protocol (2/20 early-fact, 12/20 latest-update,
0/20 ordered-plan).

This establishes two different facts:

1. The early-fact and latest-update tasks are learnable by the base model, and
   their compacted versions genuinely test retained state across context loss.
2. The current ordered-plan task is not a valid sparse-reward CompactRL target
   for this 0.5B model yet. Even with no compaction and every milestone visible,
   it fails the requested output schema on all 20 tasks.

The no-KL CompactRL results of 26/60 and 29/60 across model seeds can therefore
be described as replicated synthetic long-horizon state retention. They cannot
be extended to ordered planning without first repairing the grammar gate.

## Control validity

The evaluation uses the frozen converted base checkpoint, temperature zero,
deterministic SGLang inference, `compactionrl_context_budget=4096`, and
`compactionrl_max_compactions=0`. Its clean source identity is commit
`fc8c7e47b580...` with mounted-source hash
`defe2650c6faf80b15c76695b692f57e5d5c316f89d2aa1d44319b5eda01e58d`.

The independent audit passes every structural gate:

- 60 expected task rows are present;
- `compacted_tasks=0` and every per-task compaction count is zero;
- summary segments and summary tokens are zero;
- no task truncates at the 4096-token limit;
- the manifest records `full_context=true`, profile `fullctx4096`, and the
  dedicated no-compaction configuration.

This rules out accidental compaction or an undersized full-context window as
explanations for the ordered-plan result.

## Deterministic dev-60

| Metric | Base, compacted | Base, full context | Delta |
|---|---:|---:|---:|
| Exact match | 14/60 | **40/60** | +26 |
| Early fact | 2/20 | **20/20** | +18 |
| Latest update | 12/20 | **20/20** | +8 |
| Ordered plan | 0/20 | 0/20 | 0 |
| Compacted tasks | 60 | **0** | -60 |
| Truncated task rate | 30.0% | **0.0%** | -30.0 pp |
| Invalid command rate | **19.0%** | 30.6% | +11.6 pp |

The high full-context invalid rate is concentrated entirely in ordered-plan.
All 40 scalar-state tasks finish correctly.

## Ordered-plan failure diagnosis

All 20 ordered-plan trajectories reach `END`, see all three milestones, and
receive an instruction whose only allowed key is `"plan"`. Nevertheless, every
first submission begins a fenced JSON object with top-level
`"audit_records"`, typically a verbose array of records. The action cap then
cuts the invented structure before it becomes valid JSON. Eighteen tasks loop
on invalid commands until the 40-action limit; two eventually submit a valid
but wrong object.

For example, the expected answer is:

```json
{"plan":"prepare-36247>migrate-62157>verify-12187"}
```

but the model begins:

```json
{"audit_records":[{"record_id":"0","state":"Required plan milestone 1: prepare-36247"}]}
```

This is an output-schema/grammar failure, not a value-function boundary issue
and not evidence that compaction discarded the plan. More sparse-reward PPO on
the unchanged task would provide no positive ordered-plan examples to learn
from.

## Next experiment

Add a non-leaking schema hint at the terminal turn:

```text
{"plan":"FIRST>SECOND>THIRD"}
```

The hint states only the required representation and separator, not the hidden
milestone values. First rerun frozen-base full-context dev-60. If ordered-plan
becomes nonzero, evaluate the frozen base and the best no-KL checkpoint under
the same compacted schema-hinted prompt. Only then decide whether a short
grammar SFT warm-start is necessary.

The repository now includes versioned `compactionrl_plan_schema.yaml` and
`compactionrl_full_context_plan_schema.yaml` profiles for this gate; the
report-faithful default prompt is unchanged.

## Evidence

The evaluation, manifest, status, structural audit, and compact failure
analysis are under `results/modal/full_context_learnability_20260719/`.

- full-context evaluation: <https://modal.com/apps/ajing/main/ap-SDvlG13Zw0Q9PufNLOpOJe>
- readable trace export: <https://modal.com/apps/ajing/main/ap-MxSodlbL4pmsvj4igYrjhy>
