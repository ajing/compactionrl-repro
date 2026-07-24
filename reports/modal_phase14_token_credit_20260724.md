# Phase 14: token-local summary credit

Status: the local mechanism, independent audit, full test suite, and real Qwen
tokenizer preflight pass. One bounded Modal mechanism probe is authorized;
evaluation remains closed.

## Why Phase 13 failed

Phase 13 assigned one scalar fidelity offset to every actor-enabled token in a
summary. Its frozen dev execution score rose from 54/60 to 57/60 relative to
Phase 11, but repetition rose from 0.65591 to 0.88172 and invention rose from
0.07527 to 0.13978. The same positive offset reinforced both useful milestone
tokens and redundant text in a high-scoring summary.

## Phase-14 intervention

For every exact plan-token occurrence in a sampled summary:

```text
first observed milestone occurrence: +1
repeated observed milestone occurrence: -1
unsupported or future milestone:       -1
```

Each occurrence has fixed total raw credit. If it spans multiple BPE tokens,
the credit is divided equally across them. The actor coefficient is 0.25.
Non-plan tokens receive zero auxiliary credit.

Task GAE is still admitted only for perfect-fidelity trajectories. Token-local
credit is applied after that gate, so an imperfect summary can receive direct
positive and negative learning signals. Execution tokens never receive it.

## Value-function invariant

The intervention is actor-only. Critic masks, dense GAE returns,
`reported_local`/`source_lambda` correction, all-trajectory critic data, and
two critic updates per rollout batch are unchanged. A live run will not be
authorized until the offline auditor independently reconstructs every
token-local offset and verifies original task GAE and returns after removing
the actor-only credit.

The proposed mechanism probe resumes the same Phase-11 iteration-35 actor and
critic used by Phase 13, performs one update, and uses the same deterministic
task stream. Its hard cap is 420 seconds on 4xA10, at most 28 GPU-minutes or
approximately `$0.51408`. The single-attempt authorization is now open.

## Local and tokenizer gates

The offline suite independently reconstructs token-local offsets, removes them
before checking task GAE, and checks the original critic returns directly. It
also rejects response-token misalignment, non-finite credit, simultaneous
scalar and token-local auxiliaries, and a second Modal attempt.

The real `/models/Qwen2.5-0.5B-Instruct` tokenizer was exercised in Modal with
the native slime Python runtime. All three representative cases passed. Each
plan occurrence spanned seven BPE tokens, and the per-token division summed
back to exactly `+1` or `-1` per occurrence. The preflight used no GPU.

## First live attempt: runtime alignment failure

The first mechanism-probe attempt stopped during rollout generation before any
optimizer update. SGLang's authoritative sampled token IDs did not exactly
equal a fresh tokenization of its returned summary text. The initial
fail-closed implementation rejected that non-idempotent round trip. No
checkpoint was written and no retry was automatic.

The failed subprocess ran for 246.825 seconds, at most 16.455 GPU-minutes or
approximately `$0.30211`. The original authorization was consumed and closed.

The repair now derives character boundaries from prefix decodes of the sampled
token IDs themselves. It separately verifies that API text and sampled-token
decode contain the same ordered plan-token occurrences. A regression tokenizer
test explicitly makes re-encoding non-idempotent, and the repaired path still
maps the sampled tokens correctly. The real Qwen tokenizer preflight and full
offline suite pass after the repair. One final repaired retry is separately
authorized with the same 420-second / 28-GPU-minute / `$0.51408` hard cap.

## Repaired retry: logger integration failure

The repaired retry passed rollout generation and completed actor forward. It
then failed in slime's generic `log_rollout_data`: that logger tries to compute
`sum(val)` for diagnostic fields, but the token-credit audit field is a
sample-by-token nested list. The model-side token-credit calculation did not
raise, but the update did not produce a checkpoint.

The retry used at most 24.0696 GPU-minutes, approximately `$0.44192`. Across
both attempts, Phase 14 used at most 40.5246 GPU-minutes or `$0.74403`.

The pinned slime patch now excludes
`compactionrl_summary_token_credit_offsets` from scalar aggregate logging, just
as it already excludes token masks and metadata. The field remains in the
saved debug train payload for the independent E2E audit. The two-attempt budget
is exhausted: Modal training and evaluation are closed, and this phase will
not receive a third GPU attempt.

## Evidence recovered from the failed retry

The saved rollout-36 artifact survived the logger failure. A separate CPU audit
checked all occurrence positions and raw credit mass:

- 121 execution segments carried no token credit;
- 73 summary segments carried 59 supported, 39 repeated, and 14 unsupported
  occurrences;
- 413 BPE tokens received positive credit and 367 received negative credit;
- total absolute raw occurrence mass was exactly 112;
- no credit appeared outside a classified plan-token occurrence, and every
  occurrence summed back to its expected `+1` or `-1`.

The critic independently completed both scheduled updates before the actor-side
logger failed. Its losses were 0.09181 and 0.07885, with gradient norms 26.5873
and 21.6546. These values exactly match the Phase-13 update-36 critic on the
same frozen task stream, which is direct live evidence that token-local actor
credit did not alter critic targets or training.

This is still not a successful mechanism gate: the actor optimizer was never
reached after `log_rollout_data`, no checkpoint was written, and no quality
evaluation is justified. The honest result is therefore partial integration
evidence plus a locally verified logger fix, not a demonstrated learning
improvement.

The complete integration patch was finally applied to a clean checkout of
pinned slime commit `fb42ae45`, the patched module passed Python syntax
compilation, and an executable AST-derived regression confirmed that the
nested token-credit field is skipped before scalar aggregation. The clean
checkout was restored afterward.
