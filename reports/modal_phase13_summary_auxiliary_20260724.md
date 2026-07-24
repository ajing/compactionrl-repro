# Phase 13: actor-only summary fidelity advantage

Status: the live mechanism and continuation gates passed, but the frozen dev
summary-quality gate failed. Phase 13 is closed and is not authorized to scale.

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

## Live result

The run
`20260724T031803Z_3dcc5fec792f_full_planphase13summaryaux_s223` completed
iteration 36 from the frozen Phase-11 update-35 checkpoint:

- 48/48 logical rollouts compacted and produced 73 sampled summary segments;
- all 73 summaries had nonzero independently reconstructed offsets, covering
  5,600 actor summary tokens;
- the maximum absolute auxiliary offset was 0.161009;
- task GAE remained enabled for 4 perfect-fidelity trajectories and was gated
  for the other 44;
- after subtracting the auxiliary, maximum task-advantage reconstruction error
  was `8.98e-7`;
- maximum return reconstruction error was `2.17e-6`;
- actor gradient norm was 1.2467;
- both critic updates completed, with final value loss 0.07885 and finite
  gradient norm 21.6546;
- actor and critic iteration-36 checkpoints were written.

Every live E2E check passed. This establishes that the mechanism works inside
the pinned slime integration and that it does not alter the value targets. It
does **not** establish held-out summary-quality improvement; a short
continuation plus frozen-dev screen is the next decision gate.

The training subprocess took 406.798 seconds. At 4xA10 this is an upper bound
of 27.1198 GPU-minutes, approximately $0.49792 at the observed rate. The
single-attempt training authorization is now closed.

Because the mechanism, optimizer, and value gates all passed, a separate
single-attempt continuation is authorized: updates 37 and 38 from the
iteration-36 checkpoint, capped at 600 seconds / 40 GPU-minutes / $0.7344.
Only after that continuation passes may the frozen Phase-10 dev screen be
considered.

## Continuation result

Updates 37 and 38 completed in
`20260724T054018Z_4dfb5736ad76_full_planphase13summaryaux_s223`.
Both actor updates and all four critic updates completed. At update 38:

- 76 summary segments and 5,951 summary tokens received the auxiliary;
- maximum absolute offset was 0.17233;
- actor gradient norm was 0.96595 with zero PPO clip fraction;
- critic value loss ended at 0.06510;
- task-advantage and return reconstruction errors were both about `1.1e-6`;
- both actor and critic iteration-38 checkpoints were written.

The continuation took 522.676 seconds, or at most 34.8451 GPU-minutes
(`$0.63976`). Total Phase-13 training cost is therefore approximately
`$1.13768`. Training authorization was then closed, and one frozen 60-task
Phase-10 dev evaluation was authorized with a 2xA10 cap of 450 seconds /
15 GPU-minutes (`$0.2754` hard cap). That authorization was consumed by the
evaluation below.

## Frozen dev result

The deterministic 60-task dev evaluation completed in 244.029 seconds:

- exact execution improved to 57/60 (0.95);
- against Phase 11, six tasks improved and three regressed, with an exact
  two-sided McNemar p-value of 0.5078;
- milestone recall was 0.98780;
- invented-plan-token rate increased to 0.13978;
- repeated-plan-token rate increased to 0.88172;
- mean summary length increased to 134.72 tokens.

The execution result is directionally promising but is not significant on this
screen. More importantly, it does not satisfy the intervention's summary
quality objective. Relative to Phase 11, exact match rose from 54/60 to 57/60,
but invention rose from 0.07527 to 0.13978, repetition rose from 0.65591 to
0.88172, and summaries grew by 27.13 tokens on average. The auxiliary therefore
appears to favor high-recall trajectories while assigning the same scalar
credit to useful and redundant tokens within each summary.

The quality gate fails and no locked-test evaluation or Phase-13 scale-up is
authorized. The next ablation should preserve the critic path and replace the
single trajectory-level offset with token-local actor credit: reward the first
supported plan-token occurrence, penalize repeated occurrences, and penalize
unsupported plan tokens. This directly targets the failure that the scalar F1
offset cannot localize.

The evaluation used at most 8.1343 GPU-minutes on 2xA10, approximately
`$0.14935`. Total Phase-13 training plus evaluation cost was approximately
`$1.28702`. All Modal authorizations for Phase 13 are closed.
