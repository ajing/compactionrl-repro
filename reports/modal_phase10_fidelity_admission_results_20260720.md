# Modal Phase 10 fidelity-admission result

Date: 2026-07-20  
Decision: **gate failed; locked test remains closed**

## Outcome

Phase 10 establishes the intended actor/critic separation but does not pass
the frozen quality gate. Requiring `R > 0.999` rather than `R > 0` removes
successful-but-imperfect summaries from the actor while retaining every
trajectory's values, returns, masks, and critic targets. Pair 2 supplies the
strict trajectory-identical tensor intervention that Pair 1 could not expose.

The threshold alone is not sufficient as the next accepted algorithm. Pair 1
preserves most of the any-success long-horizon capability and strongly reduces
its repetition, but still exceeds both SFT-relative invention and repetition
limits. Pair 2 replicates the mechanism on training data, while its dev
evaluation was deliberately not run after a low-quota warning because Pair 1
had already made the locked-test decision irreversible.

## Pair 1: held-out quality

| Arm | Dev exact | Recall | Mean summary tokens | Invention | Repetition |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen SFT | 16/60 | 0.3951 | 71.67 | 0.0000 | 0.0761 |
| Any success | 57/60 | 0.9882 | 153.92 | 0.1042 | 0.9375 |
| Perfect fidelity | 54/60 | 0.9841 | 94.72 | 0.0632 | 0.3789 |

Perfect-fidelity admission loses 3 exact tasks and only 0.0041 recall versus
any success while reducing invention by 0.0410, repetition by 0.5586, and
mean summary length by 59.2 tokens. It passes every paired candidate-versus-
control quality check. It fails the frozen-SFT invention limit by 0.0132 and
the repetition limit by 0.1029. Pair 1 also lacks a trajectory-identical
mixed-threshold tensor batch, so its strict causal-intervention check fails.

## Pair 2: independent training replication

| Metric | Any success | Perfect fidelity |
| --- | ---: | ---: |
| Mean train exact | 17.187% | 13.021% |
| Final batch exact | 52.083% | 45.833% |
| Task successes | 297 | 225 |
| Actor-eligible trajectories | 291 | 98 |
| Actor updates | 24 | 21 |
| Critic updates | 72 | 72 |
| Final value explained variance | 0.7319 | 0.7379 |

Across both seed pairs, perfect-fidelity admission lowers mean train exact by
4.69 and 4.17 percentage points relative to any-success admission. It enriches
perfect summaries among Pair 2 successes from 37.71% to 43.56%, but reduces
the number of successes from 297 to 225. This is a cleaner actor signal, not a
free capability improvement.

At Pair 2 update 12, the runs have identical tasks, trajectories, rewards,
values, returns, and masks. The candidate suppresses exactly one additional
imperfect-success actor trajectory while retaining 5,474 critic-enabled tokens
and `3537.65681` absolute return mass from at-or-below-threshold trajectories.
All 16 cross-arm checks pass. Both arms complete exactly 72 critic steps, and
their four update-12/update-35 E2E audits reproduce GAE and returns within
`1.01e-6`.

## What this says about the value function

The correct CompactRL treatment is now empirically covered by two distinct
masks:

1. compute dense rewards, local values, report-local returns, and cross-
   trajectory GAE for every segment first;
2. retain response-token value masks and critic targets for every trajectory;
3. apply the success/fidelity threshold only to post-GAE actor advantages;
4. allow an entire actor batch to skip without skipping either critic step.

Pair 2's candidate receives only 98 actor-eligible trajectories, versus 291 in
the control, yet both execute 72 critic updates and reach similar final value
explained variance. That is direct evidence that actor admission need not and
should not become value-target admission.

## Gate and budget decision

The authoritative Pair 1 gate fails on the strict intervention opportunity,
SFT-relative invention, and SFT-relative repetition checks. The Pair 2 causal
audit repairs the first evidence gap for the mechanism, but it cannot
retroactively make Pair 1 pass and was never allowed to reopen the locked test
by itself.

After the user warned that Modal funds were low, no Pair 2 dev jobs, reduced
screens, or locked-test jobs were launched. CPU audits were moved to the local
machine, and the automatic remote postprocessing chain was stopped immediately
after the successful candidate training status was committed. This preserves
the frozen protocol and avoids spending quota on a result that cannot alter
the decision.

## Next bounded hypothesis

The next useful change is summary-specific regularization, not a broader
threshold search. Perfect-fidelity admission removes the clearest imperfect-
summary reinforcement path, but Pair 1 still repeats and invents plan tokens.
A future preregistered experiment should keep Phase 10's dense critic and
`R > 0.999` actor routing, then add reference regularization only on sampled
summary tokens. It should first be implemented and tested locally; no new
Modal run is justified until a single bounded protocol and a hard cost cap are
written down.

## Claim boundary

This is a small-model slime-compatible engineering ablation. The public GLM-5
technical report does not disclose this reward shaping, actor threshold, or
summary-only regularizer. The result reproduces and tests a plausible CompactRL
mechanism; it does not establish that GLM used these exact settings.

Detailed evidence:

- `results/modal/phase10_fidelity_admission_20260720/PAIR1_TRAINING.md`
- `results/modal/phase10_fidelity_admission_20260720/PAIR1_DEV.md`
- `results/modal/phase10_fidelity_admission_20260720/PAIR2_TRAINING.md`
- `results/modal/phase10_fidelity_admission_20260720/PAIR2_DEV.md`
