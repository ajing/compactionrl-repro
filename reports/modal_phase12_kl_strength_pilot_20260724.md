# Phase 12: summary-only KL strength pilot

Phase 12 tested whether increasing summary-only reference KL from `0.01` to
`0.03` was worth a full matched retrain. It was not.

## Scope

The candidate resumed the passing Phase-11 checkpoint at update 35 and ran
exactly three additional updates, 36--38. The only algorithmic change was
`kl_loss_coef: 0.01 -> 0.03`. The KL numerator remained restricted to sampled
summary tokens and retained the full actor-token denominator.

The value path was unchanged:

- `value_target_mode=reported_local`
- `correction_mode=source_lambda`
- dense GAE and returns were computed before actor routing and KL
- every logical trajectory remained critic data
- all generated execution and summary tokens retained critic masks
- two critic optimizer steps ran after every rollout batch

## Training evidence

The successful retry completed three actor and six critic updates. The final
E2E audit passed every check:

- KL objective parity residual: at most `3.61e-9`
- summary-only KL mask: passed
- full actor-token denominator: passed
- GAE maximum advantage error: `1.47e-6`
- return reconstruction maximum error: `1.47e-6`
- final actor gradient norm: `0.7981`
- final critic gradient norm: `16.1975`
- final critic value loss: `0.06948`

The first bounded attempt timed out after 420 seconds without a checkpoint.
Its partial tensors passed the mechanism checks. The retry added intermediate
checkpointing and completed in 720.29 seconds.

## Reused Phase-10 dev result

| Metric | No KL, update 35 | KL=.01, update 35 | KL=.03 continuation, update 38 |
| --- | ---: | ---: | ---: |
| Exact match | 50/60 | 54/60 | 55/60 |
| Milestone recall | 95.53% | 99.19% | 98.78% |
| Invented plan-token rate | 26.88% | 7.53% | 9.68% |
| Repeated plan-token rate | 88.17% | 65.59% | 82.80% |
| Mean summary tokens | 138.93 | 107.58 | 131.67 |

Against Phase 11, paired exact match had six improvements and five
regressions (`p=1.0`). The one-task aggregate exact-match gain is not reliable,
while all three summary-quality measures moved in the wrong direction.

## Decision

Do not run a full `KL=0.03` retrain. This continuation pilot is not a clean
causal comparison, but it is a sufficient negative screen: generic
reference-KL dose escalation did not act as reliable anti-repetition control.

The next intervention should keep the verified value function unchanged and
modify only the actor summary objective. The most direct candidate is a
summary-token coverage objective:

1. penalize duplicate plan tokens within each sampled summary;
2. penalize plan tokens unsupported by observations seen so far;
3. preserve recall with a positive reward for each distinct supported
   milestone;
4. compute this auxiliary reward before actor thresholding, but do not feed it
   into critic returns until a separate value-target ablation is explicitly
   registered.

## Cost

Phase-12 GPU use, including the bounded timeout, successful retry, and dev
evaluation, was at most `84.2934 A10 GPU-min`, approximately `$1.5476` at the
project's recorded `$0.01836/A10 GPU-min` estimate.
