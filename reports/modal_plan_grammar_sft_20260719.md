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

## Corrected run and gate

- run: `20260719T055604Z_b57793840f73_plan_grammar_sft_s23`
- source commit: `b57793840f73...`
- Modal app: `ap-rnuiCd7ruepK0np3A1WRPZ`
- hardware: one A100-SXM4-40GB
- elapsed: 409.68 seconds
- completed updates: 30/30
- step-0 loss / gradient norm: `0.0403223` / `18.2226`
- step-29 loss / gradient norm: `1.21568e-05` / `0.00340278`

The corrected checkpoint is stable at every saved iteration:

| checkpoint | full-context exact | invalid-command rate | compactions | truncation |
| --- | ---: | ---: | ---: | ---: |
| update 10 (`iter_0000009`) | 20/20 | 0.00 | 0 | 0 |
| update 20 (`iter_0000019`) | 20/20 | 0.00 | 0 | 0 |
| update 30 (`iter_0000029`) | 20/20 | 0.00 | 0 | 0 |

The earliest passing checkpoint, update 10, is selected. Its gate used Modal app
`ap-9juHRjgkM1QnWaphjJIqew`; the post-commit update-30 rerun used
`ap-gRRs0LLenZibSEewm3Wvfv`. A first update-30 attempt started before the SFT
producer's final volume commit and correctly failed to recognize a partial
checkpoint snapshot; it is infrastructure noise, not a capability result.

Lightweight run metrics and gate evidence are under
`results/modal/plan_grammar_sft_20260719/protocol_bc_run/`,
`protocol_bc_iter9/`, `protocol_bc_iter19/`, and `protocol_bc_iter29/`.

## Paired compacted baseline

The selected corrected update-10 checkpoint was evaluated again on the same 20
dev task IDs with the 1024-token, maximum-four-compaction profile (Modal app
`ap-bWUSRaU8rVSfE20JHFbVr3`):

- full context: 20/20;
- compacted: 8/20;
- paired outcomes: 12 regressions, 8 unchanged-correct;
- exact McNemar two-sided `p=0.00048828125`;
- compacted tasks: 20/20;
- mean compactions: 1.55;
- mean summary tokens: 80.65;
- invalid-command rate: 0;
- truncated-task rate: 0.

This is the desired phase-2 starting point. The model can solve the extraction
grammar perfectly and already obtains 40% sparse reward under compaction, while
12 tasks fail specifically when summary-state transfer is required. Trace
examples show both sides: successful summaries preserve exact milestone tokens;
failed summaries retain record counts, distractors, or incomplete milestone
sets. No summary was used as an SFT target.

The paired evaluation, readable trace, and comparison are under
`results/modal/plan_grammar_sft_20260719/protocol_bc_iter9_compacted/`.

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

## Phase-2 smoke result

The one-update smoke verified the warm-start and cross-segment data path, but
correctly blocked scale-up. Its eight-task batch had zero task reward while
slime's default random initialization for the missing scalar critic head
produced mean value `0.9747`, critic gradients up to `785.3`, and actor gradient
`47.8`. That actor update was driven entirely by a random value prior.

Commit `6ac64c6` now zero-initializes only the missing warm-start critic head.
The same deterministic zero-reward batch now passes the safety gate: all
initial values, returns, advantages, critic loss/gradients, and actor policy
gradient are exactly zero, while all eight sampled trajectories match the
pre-fix control digests. The 19-check audit clears a 12-rollout pilot. Full
diagnosis and lightweight artifacts are in
`reports/modal_phase2_warmstart_smoke_20260719.md` and
`results/modal/phase2_warmstart_smoke_20260719/`.
