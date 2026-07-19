# Phase 8 pair 1 development result

The preregistered Pair 1 development gate failed.  The Phase 8 locked test
split remains unopened.

| Metric | SFT baseline | Control | Dense candidate |
| --- | ---: | ---: | ---: |
| Exact match | 28/60 (46.667%) | 53/60 (88.333%) | 0/60 (0%) |
| Micro milestone recall | 55.932% | 96.653% | 0% |
| Invented plan-token rate | 6.818% | 12.360% | 0% |
| Repeated plan-token rate | 17.045% | 82.022% | 0% |
| Mean summary tokens | 72.333 | 118.733 | 2.933 |

The candidate-control paired exact comparison contains zero improvements and
53 regressions, with seven tasks incorrect in both arms and an exact two-sided
McNemar p-value of `2.220446049250313e-16`.

The candidate failed the required SFT-relative exact and summary-recall gains,
and failed the paired maximum exact and recall regression limits.  Its apparent
reductions in invented and repeated plan tokens are not a quality improvement:
all 88 candidate summaries have zero milestone recall and a mean response
length of two tokens.  All 60 logical tasks are wrong.

Together with the training evidence, this identifies an optimization failure
rather than an implementation or critic-mask failure.  Penalizing almost every
sample supplies unlikelihood-style gradients on nearly all sampled summary
tokens.  The actor moves toward a degenerate short-output mode, the fidelity
score and shaped reward approach zero and `-1`, respectively, and the critic
then learns that nearly constant negative baseline.  Pair 2 remains required by
the preregistered replication protocol, but the locked test cannot open because
Pair 1 failed.
