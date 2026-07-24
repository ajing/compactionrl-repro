# Phase 16 offline coverage-and-stop redesign

Phase 15 proved the token-local mechanism but did not improve the paired dev
quality metrics. Phase 16 now has one completed live mechanism probe.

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

This started as a bounded hypothesis. Modal training remained closed until a
real-tokenizer preflight plus a saved-rollout counterfactual audit measured how
many historical tokens would become tail-eligible without changing weights.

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
60-second checkpoint-save reserve relative to Phase 15.

The mechanism probe completed successfully as run
`20260724T215503Z_4dcd16fb086f_full_planphase16coveragestop_s223`. It consumed
445.452 function-seconds on 4xA10, a conservative upper bound of 29.697
GPU-minutes or `$0.54524`. The actor update had loss `-0.03842` and gradient
norm `0.98056`; both configured critic updates completed, reducing value loss
from `0.09181` to `0.07885`. Actor and critic checkpoint trackers both point to
iteration 36, so operational recoverability passes.

All numerical audits pass across 48 logical rollouts. Cross-trajectory GAE
reconstruction differs by at most `8.86e-7` for advantages and `2.18e-6` for
returns. The realized token-credit absolute mass is `14.72`. Coverage-stop
triggered in 16 summaries: 174 tokens were tail-eligible and the 25-token cap
selected 97, contributing only `-0.2425` after the `0.125` coefficient. The
critic invariant remains unchanged; explained variance was `0.6572`, while the
mean/max boundary value gaps were `0.1770`/`0.9873`.

This proves implementation and update integrity, not behavioral improvement.
A single actor-only evaluation on the same frozen 60-task Phase-11 dev screen
was separately authorized. Its 2xA10 subprocess cap was 450 seconds (15
GPU-minutes, `$0.2754` maximum).

## Frozen diagnostic result

The iteration-36 actor loaded successfully and completed all 60 tasks. It
scored 52/60 exact (`86.67%`). Relative to Phase 11's 54/60, four tasks
improved, six regressed, and 50 tied (exact two-sided McNemar `p=0.7539`).
Relative to Phase 15's 55/60, two improved, five regressed, and 53 tied
(`p=0.4531`). Neither comparison is statistically distinguishable, but both
point estimates oppose scale-up.

The summary-quality evidence is mixed:

- versus Phase 11, milestone recall changed by `-0.02033`, invention by
  `-0.01075`, repetition by `+0.08602`, and mean length by `+13.62` tokens;
- versus Phase 15, milestone recall changed by `+0.00813`, invention by
  `-0.01075`, repetition by `+0.02151`, and mean length by only `-0.12` tokens.

Thus coverage-stop reduced invention but did not produce the intended stopping
behavior: summaries were essentially the same length as Phase 15 and repeated
plan tokens more often. Exact execution also moved from 55 to 52 successes.
Given one stochastic update, this is inconclusive rather than proof of harm,
but it is enough to reject the current scale-up proposal. No continuation,
second seed, or locked-test evaluation is authorized.

The evaluation consumed 234.078 function-seconds on 2xA10, a conservative
7.803 GPU-minute or `$0.14326` upper estimate. Total Phase-16 GPU cost is at
most `$0.68849`; the CPU-only trace analysis is excluded.
