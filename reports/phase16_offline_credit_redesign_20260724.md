# Phase 16 offline coverage-and-stop redesign

Phase 15 proved the token-local mechanism but did not improve the paired dev
quality metrics. This redesign remains CPU/offline only.

The saved update-36 train dump reconstructs `293.474` absolute task-advantage
mass and `28.0` auxiliary mass. The `0.25` coefficient therefore contributes
`9.54%` as much L1 signal as task GAE, while touching only `10.21%` of policy
tokens. Nineteen summaries have net-positive token credit, eleven net-negative,
and 43 net-zero. Exact occurrence penalties cannot reach redundant connective
prose or directly reward stopping after complete coverage.

The proposed actor coefficient is `0.125`, which would place occurrence credit
at `4.77%` of saved task-advantage L1. After every observed milestone has
appeared once, otherwise-uncredited sampled tokens receive `-0.02` raw credit,
capped at `-0.5` raw mass (25 tokens). The tail penalty never overlaps a plan
occurrence and is absent when coverage is incomplete. The critic, task GAE,
returns, masks, and optimizer schedule remain unchanged.

This is a bounded hypothesis, not a result. Modal training and evaluation are
closed. The next gate is a real-tokenizer preflight plus a saved-rollout
counterfactual audit that measures how many historical tokens would become
tail-eligible without changing any model weights.

The saved-rollout counterfactual gate passes. Sixteen of 73 summaries had
complete observed coverage. They contained 462 otherwise-uncredited tokens
after the final first-supported occurrence; the 25-token per-summary cap would
select 288. Their total scaled tail mass is only `-0.72`. Together with the
halved occurrence coefficient, total auxiliary magnitude would be about
`14.72`, or `5.02%` of saved task-advantage L1. This is a targeted extension,
not a general length penalty.

The real `/models/Qwen2.5-0.5B-Instruct` tokenizer preflight also passes. Its
explicit complete-coverage-plus-prose case assigned `-0.02` to six sampled tail
tokens (`-0.12` raw mass), without overlapping either supported occurrence.
All four tokenizer cases respected the `-0.5` cap.

After the offline gates passed, one exact mechanism probe was authorized under
the user's sub-`$1` execution policy. It resumes the frozen Phase-11
iteration-35 actor and critic for deterministic update 36. The 4xA10 training
subprocess is capped at 480 seconds (32 GPU-minutes, `$0.58752`) to preserve a
60-second checkpoint-save reserve relative to Phase 15. No retry or evaluation
is included in this authorization.
