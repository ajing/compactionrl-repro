# Modal ordered-plan grammar SFT diagnosis

## Outcome

The first terminal-only grammar warm-start is rejected. Its training loss
converged, but its audited full-context capability gate scored 0/20 at both
update 10 and update 30. Because these evaluations used 4096-token context,
zero compactions, and zero truncations, this is not a summary-state-transfer
failure. It is protocol forgetting caused by optimizing terminal JSON tokens
while masking every legal intermediate `next` action.

## Rejected run

- run: `20260719T052954Z_69704dfc97a2_plan_grammar_sft_s23`
- Modal app: `ap-lDYIKMnHsctolk6we130FY`
- hardware: one A100-SXM4-40GB
- train rows: 80 ordered-plan rows, train split only
- batch size: 8
- epochs/updates: 3 / 30
- learning rate: `1e-5`
- supervised content: terminal plan JSON only
- supervised summaries: none
- final reported SFT loss: `6.1315e-06`

An earlier A10 attempt (`ap-CJ0cNoo0NSKvBZ9K6o8MjT`) completed update 0 but
ran out of memory on update 1. Moving this small SFT gate to A100 removed the
memory failure; it did not fix the behavioral recipe.

## Full-context gates

| checkpoint | exact | invalid-command rate | compactions | truncation |
| --- | ---: | ---: | ---: | ---: |
| update 10 (`iter_0000009`) | 0/20 | 0.95 | 0 | 0 |
| update 30 (`iter_0000029`) | 0/20 | 1.00 | 0 | 0 |

The update-30 rollout repeatedly generated `next"`; the environment correctly
rejected it. The failure already exists at update 10, so selecting an earlier
saved checkpoint is not a sufficient repair.

Both structural audits pass: the expected 20 task IDs are present, full-context
mode is recorded, summary generation is absent, and the context budget does
not truncate. Lightweight evidence is under
`results/modal/plan_grammar_sft_20260719/terminal_only_iter9/` and
`results/modal/plan_grammar_sft_20260719/terminal_only_iter29/`.

## Corrected recipe

The corrected dataset supervises all legal interactive actions and the final
JSON answer:

- every intermediate assistant `next`: `step_loss_mask: 1`;
- final canonical plan JSON: `step_loss_mask: 1`;
- generated compaction summaries: never present and never supervised;
- learning rate: `2e-6`;
- epochs: 3;
- batch size: 8;
- deterministic training seed: 23.

This is protocol behavior cloning, not summary imitation. It preserves the
causal experiment: after the corrected checkpoint passes the no-compaction
gate, both the frozen compacted baseline and CompactRL phase-2 training start
from that same checkpoint.

## RL integration

The pinned-slime launcher now supports an explicit SFT warm-start distinct from
resume. It loads the selected actor iteration into both roles, resets optimizer
and RNG state, forces rollout numbering to zero, and relies on pinned slime to
reinitialize only the critic's scalar output layer when the LM-head shape does
not match. Resume remains a separate actor/critic checkpoint pair and is
mutually exclusive with warm-start.

The `ordered_plan_phase2` profile uses only
`data/synthetic/ordered_plan_train.jsonl` and the fixed-example compaction
configuration. It is currently restricted to the full CompactRL arm so the
first scale-up tests the intended cross-segment value/advantage path.

## Next gate

Train the corrected SFT recipe, evaluate each saved iteration under the same
20-task full-context gate, and select the earliest passing checkpoint. Only
then measure its frozen compacted baseline and start phase-2 CompactRL.
