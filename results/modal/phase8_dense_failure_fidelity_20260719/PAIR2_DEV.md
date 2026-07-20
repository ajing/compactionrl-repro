# Phase 8 pair 2 development result

The preregistered Pair 2 development gate failed. The Phase 8 locked test
split remains unopened.

| Metric | SFT baseline | Control | Dense candidate |
| --- | ---: | ---: | ---: |
| Exact match | 28/60 (46.667%) | 55/60 (91.667%) | 2/60 (3.333%) |
| Micro milestone recall | 55.932% | 98.305% | 2.966% |
| Invented plan-token rate | 6.818% | 19.318% | 0% |
| Repeated plan-token rate | 17.045% | 75.000% | 0% |
| Mean summary tokens | 72.333 | 87.617 | 5.567 |

The candidate-control paired exact comparison contains zero improvements and
53 regressions, with two tasks correct in both arms and five tasks incorrect in
both. Its exact two-sided McNemar p-value is `2.220446049250313e-16`.

The candidate failed the required SFT-relative exact and summary-recall gains,
and failed the paired maximum exact and recall regression limits. Its apparent
reductions in invented and repeated plan tokens are again a short-output
artifact rather than a quality gain: the 88 candidate summaries average only
3.795 response tokens, compared with 59.739 in the control. Most candidate
summaries contain no plan milestone at all.

This independently reproduces Pair 1. Across two preregistered seed pairs, the
dense reward and critic target were reconstructed correctly, all GAE and
schedule audits passed, and both critics completed 72 updates. The dense critic
followed the changed negative-return target, while the actor collapsed under
the signed advantages of predominantly negative trajectories. The evidence
therefore does not support changing the value-head architecture, value masks,
or GAE construction. It supports changing which trajectories are allowed to
contribute to the actor objective while retaining failure-aware returns for the
critic.

Because both candidate development gates failed, the Phase 8 locked test is not
opened.
