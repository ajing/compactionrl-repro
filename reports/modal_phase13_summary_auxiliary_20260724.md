# Phase 13: actor-only summary fidelity advantage

Status: one-update live mechanism probe authorized; no quality evaluation is
authorized yet.

## Why this intervention

Phase 12 showed that increasing summary-only reference KL from 0.01 to 0.03
did not reliably suppress repeated plan tokens. The current perfect-fidelity
actor gate explains why: task GAE is zeroed for every imperfect trajectory, so
the summaries that repeat or invent tokens receive no direct policy-gradient
quality signal. KL only asks them to remain near the reference policy.

Phase 13 adds an engineering ablation after the task gate:

```text
A_task_actor = I(raw trajectory reward > 0.999) * A_task_GAE
A_summary_aux = 0.25 * (fidelity_F1 - mean(other rollouts at same compaction order))
A_actor = A_task_actor + I(summary token) * A_summary_aux
```

The baseline excludes the current summary, so it does not depend on the
current sampled action. Execution tokens never receive the auxiliary.

## Value-function invariant

There is deliberately no value-function change:

- the critic still trains on successes and failures;
- critic masks still include all generated execution and sampled-summary
  response tokens;
- cross-trajectory GAE remains `reported_local` with `source_lambda`;
- returns are constructed before actor admission and before the auxiliary;
- the critic still performs two updates per rollout batch.

The live auditor independently reconstructs the leave-one-out offsets, removes
them when checking task GAE, and checks the original returns directly.

## Bounded probe

The first live test resumes the Phase-11 update-35 actor and critic, performs
exactly one update (iteration 36), disables reference-KL loss, and keeps the
same deterministic task stream. It is capped at 420 subprocess seconds on
4xA10, or 28 GPU-minutes (about $0.51408 at the observed rate). A failed
mechanism gate does not authorize an evaluation or retry.

The experiment is not claimed to reproduce a disclosed GLM-5 algorithm detail.
It is a targeted fix for a failure mode discovered in this reproduction.

