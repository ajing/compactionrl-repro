# Ordered-plan schema-hint calibration

Date: 2026-07-19

## Outcome

A non-leaking terminal schema hint fixes the frozen 0.5B model's command
validity but does not make ordered-plan learnable. Under a complete 4096-token
trace, the hinted base remains 40/60: early-fact 20/20, latest-update 20/20,
and ordered-plan 0/20. The invalid-command rate falls from 30.6% to 0%, but all
20 plan submissions contain the wrong value.

This is useful negative evidence. The first full-context control showed that
the unhinted model invents a verbose `audit_records` array. The hint forces the
right top-level key and a short, valid JSON object. It therefore removes the
protocol failure while exposing a deeper extraction failure: Qwen2.5-0.5B does
not bind three distant milestone tokens into the requested ordered string from
this instruction alone.

Do not run the compacted base-versus-CompactRL plan comparison yet. Its
learnability prerequisite still fails at 0/20 with the entire trace visible.

## Hint contract

The terminal instruction states:

```text
{"plan":"FIRST>SECOND>THIRD"}
```

It asks the model to replace the placeholders with exact milestone tokens in
observed order and explicitly forbids `audit_records`, arrays, Markdown, and
extra keys. It does not include any verifier-private value from the current
task. Non-plan tasks receive the original instruction unchanged.

The profile is versioned as `fullctx4096_planhint`; the report-faithful default
configuration remains unmodified.

## Control audit

The structural audit passes all gates: 60 tasks, 4096-token context, zero
compactions, zero summary segments, and zero truncations. The manifest records
clean source commit `dfe7a8411b0f...`, deterministic rollout seed `42`, and the
dedicated `compactionrl_full_context_plan_schema.yaml` configuration.

| Metric | Unhinted full context | Schema-hinted full context |
|---|---:|---:|
| Exact match | 40/60 | 40/60 |
| Early fact | 20/20 | 20/20 |
| Latest update | 20/20 | 20/20 |
| Ordered plan | 0/20 | 0/20 |
| Invalid command rate | 30.6% | **0.0%** |
| Truncated task rate | 0.0% | 0.0% |

The paired capability vector is unchanged: zero improvements, zero
regressions, 40 unchanged-correct, and 20 unchanged-incorrect tasks.

## Response diagnosis

All 20 ordered-plan outputs are valid JSON with a `plan` key. Their values fall
into three categories:

- 10 output the literal ordinal string `"1,2,3"`;
- 4 copy the placeholder `"FIRST"`;
- 6 select an audit record or audit-record text instead of milestones.

For example:

```text
expected: {"plan":"prepare-36247>migrate-62157>verify-12187"}
actual:   {"plan":"Audit record 1: xenon orbit vector ..."}
```

and:

```text
expected: {"plan":"prepare-42839>migrate-81957>verify-16398"}
actual:   {"plan":"1,2,3"}
```

The terminal grammar is now valid; the missing ability is identifying and
copying the three tagged values.

## Decision and next gate

Use a single fixed demonstration with fake milestone values to calibrate the
operation, not the answer:

```text
milestone 1 prepare-12345, milestone 2 migrate-23456, milestone 3 verify-34567
=> {"plan":"prepare-12345>migrate-23456>verify-34567"}
```

Evaluate only the 20 ordered-plan dev tasks under full context. If this remains
near zero, stop prompt calibration and add a small grammar SFT warm-start that
teaches terminal plan extraction without teaching compaction summaries. Only a
full-context pass opens the compacted base-versus-CompactRL comparison.

## Evidence

Manifests, status, structural audit, task rows, paired comparison, and response
category counts are under `results/modal/plan_schema_hint_20260719/`.

- schema-hinted evaluation: <https://modal.com/apps/ajing/main/ap-u7vJQMUO3Yc3vTNgsAJZXt>
- readable trace export: <https://modal.com/apps/ajing/main/ap-xBbPPSzS7I6kW6Zxrx4o64>
