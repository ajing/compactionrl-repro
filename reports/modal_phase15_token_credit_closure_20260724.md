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

## Actor-only diagnostic result

The iteration-36 actor checkpoint loaded successfully and completed all 60
frozen Phase-10 dev tasks. It scored 55/60 exact (`91.67%`), versus 54/60 for
the paired Phase-11 checkpoint. At task level, five cases improved, four
regressed, and 51 were tied; exact two-sided McNemar `p=1.0`. This is not
evidence of an execution improvement.

Summary diagnostics also do not support scale-up after one update:

- milestone recall fell from `0.99187` to `0.96341`;
- invention stayed exactly `0.07527`;
- repetition rose from `0.65591` to `0.72043`;
- mean summary length rose from `107.58` to `121.32` tokens.

Token-local credit therefore works mechanically but has not yet demonstrated
its intended behavioral effect. It is less pathological than Phase 13's scalar
summary auxiliary on invention and repetition, but the paired Phase-11
comparison remains the relevant diagnostic control. No second seed, locked
test, continuation, or scale-up is authorized.

The 2xA10 diagnostic function used 294.536 seconds, a conservative 9.8179
GPU-minute or `$0.18026` upper estimate. Combined with the Phase-15 training
function estimate, the Phase-15 total is at most approximately `$0.74971`;
CPU-only audits are excluded.
