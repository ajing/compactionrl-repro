# Phase 15: logger-repaired token-credit mechanism closure

Status: implemented, locally gated, and authorized for exactly one Modal
training attempt. Evaluation remains closed.

Phase 15 makes no algorithmic or hyperparameter change from Phase 14. It exists
because the bounded Phase-14 retry produced valid rollout and critic evidence
but stopped in slime's generic scalar logger before the actor optimizer and
checkpoint. The pinned slime patch now skips the nested token-credit diagnostic
in that scalar aggregation while retaining it in the saved debug payload.

The single allowed run resumes the same Phase-11 iteration-35 actor and critic,
uses the same deterministic update-36 stream, and keeps the Phase-14
token-local coefficient at 0.25. Its hard limit is 420 subprocess seconds on
4xA10: at most 28 GPU-minutes or approximately `$0.51408`.

The mechanism gate requires independently reconstructed positive and negative
token credit, task-GAE parity after removing that credit, original-return
parity, finite actor and critic gradients, both scheduled critic steps, and
actor plus critic checkpoints at iteration 36. Evaluation remains closed
unless every item passes.
