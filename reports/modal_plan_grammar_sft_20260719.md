# Modal ordered-plan grammar SFT diagnosis

## Outcome

The first terminal-only grammar warm-start contains a perfect but narrow
capability window. Its audited full-context gate scores 0/20 at update 10,
20/20 at update 20, and 0/20 at update 30. Update 20 is selected as a valid
candidate for the frozen compacted baseline. The later regression despite a
small training loss is protocol forgetting: continued terminal-only updates
eventually replace legal intermediate `next` actions with malformed JSON-like
tokens.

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
| update 20 (`iter_0000019`) | 20/20 | 0.0554 | 0 | 0 |
| update 30 (`iter_0000029`) | 0/20 | 1.00 | 0 | 0 |

The update-30 rollout repeatedly generated `next"`; the environment correctly
rejected it. Update 20, by contrast, completes every task correctly. This
non-monotonic path means checkpoint selection must use the held-out capability
gate rather than final SFT loss or the latest tracker.

All three structural audits pass: the expected 20 task IDs are present, full-context
mode is recorded, summary generation is absent, and the context budget does
not truncate. Lightweight evidence is under
`results/modal/plan_grammar_sft_20260719/terminal_only_iter9/`,
`results/modal/plan_grammar_sft_20260719/terminal_only_iter19/`, and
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

This is protocol behavior cloning, not summary imitation. It seeks a stable
alternative to the narrow terminal-only update-20 checkpoint. The causal
experiment remains unchanged: both the frozen compacted baseline and CompactRL
phase-2 training start from the same selected checkpoint.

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

Measure terminal-only update 20 as a frozen compacted baseline. In parallel,
train the corrected SFT recipe and gate each saved iteration under the same
20-task full-context control. Prefer the corrected checkpoint only if it gives
an equally strong and more stable passing window; then start phase-2 CompactRL
from exactly the checkpoint used for its paired frozen baseline.
