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

## Live result

The single attempt reached and completed the actor optimizer, so the logger
repair is live-validated. Actor loss was `-0.0386092` and its finite gradient
norm was `0.986511`. Both critic updates also completed, with value
losses/gradient norms `0.0918117`/`26.5873` and
`0.0788493`/`21.6546`.

The independent E2E audit passed token-credit reconstruction, task-GAE parity,
return parity, reward alignment, both optimizer-gradient checks, and the
two-critic-update check on all 48 logical groups. Maximum advantage and return
errors were `8.85e-7` and `2.17e-6`. The occurrence-level audit independently
found 59 supported, 39 repeated, and 14 unsupported occurrences; 413 tokens
received positive credit and 367 negative credit, with raw absolute occurrence
mass exactly 112.

The process hit its 420-second subprocess guard during critic checkpoint
saving. The actor iteration-36 checkpoint had completed, but the critic
checkpoint lacked both completion metadata and
`latest_checkpointed_iteration.txt`. Therefore the strict dual-checkpoint gate
fails and no quality evaluation is allowed. The one-attempt budget is
consumed; no retry is authorized.

The subprocess used its full 28 GPU-minute allowance. Including function
overhead, the conservative 4xA10 elapsed-time upper bound is 31.0158
GPU-minutes, approximately `$0.56945`. CPU-only postmortem audits are not
included in that GPU estimate.

## Auditor correction

The first postmortem audit exposed a false-positive in the generic checkpoint
check: it accepted any one checkpoint tracker. Token-credit runs now require
both an actor tracker and a tracker under `checkpoints/critic/`. The corrected
audit fails exactly `actor_and_critic_checkpoint_trackers_present` for this
run while preserving all the passed numerical mechanism evidence above.

## Layered interpretation and diagnostic amendment

The original gate conflated three different questions. They are now reported
separately without changing any observed number:

- mechanism correctness passed;
- operational recoverability failed because the critic checkpoint is partial;
- stochastic effectiveness remains unknown.

The complete actor checkpoint may be used for a frozen actor-only dev
diagnostic because inference neither loads nor updates the critic. This does
not authorize training resume and is not a retrospective pass/fail quality
gate. The diagnostic is frozen to the same 60-task Phase-10 dev stream used for
prior paired screens, with a single 2xA10 attempt capped at 450 seconds
(`$0.2754` subprocess upper bound). The amendment and fail-closed validator
pass locally, and exactly one diagnostic attempt is authorized.
