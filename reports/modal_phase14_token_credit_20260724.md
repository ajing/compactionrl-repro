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
