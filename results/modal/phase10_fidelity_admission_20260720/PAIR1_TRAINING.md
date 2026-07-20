# Phase 10 pair 1 training evidence

Both arms completed without an infrastructure failure from the same clean
source commit `51b000c24f4c171b41a981a178f4f9b6de5c79c1` and source-tree hash
`e95f14836c4d067c3243a9e37d47ffd569d48412ad8b3492108a631cf9cf50eb`.
They used training seed 199, rollout seed 211, 36 updates, 48 logical
rollouts per update, 12 critic-only updates, actor LR `1e-6`, critic LR
`3e-6`, two critic updates per batch, and the same grammar-SFT iteration-9
warm start.

## Runs

- any-success control:
  `20260720T043317Z_51b000c24f4c_full_planphase10any_s199`
- perfect-fidelity candidate:
  `20260720T043317Z_51b000c24f4c_full_planphase10perfect_s199`

## Training result

| Metric | Any success | Perfect fidelity |
| --- | ---: | ---: |
| Elapsed seconds | 5,261.28 | 3,203.30 |
| Task successes | 383 | 302 |
| Mean exact match | 22.164% | 17.477% |
| Final-batch exact match | 29/48 (60.417%) | 19/48 (39.583%) |
| Positive shaped trajectories | 382 | 301 |
| Negative shaped trajectories | 1,344 | 1,425 |
| Actor-eligible trajectories | 382 | 147 |
| Actor updates | 24 | 22 |
| Critic updates | 72 | 72 |
| Final value explained variance | 0.5359 | 0.4436 |
| Final mean value | -0.0406 | -0.0670 |
| Final mean return | 0.0862 | -0.0655 |

The perfect-fidelity threshold removes 235 positive-but-imperfect
trajectories from actor optimization while keeping the same 36 batches in
critic optimization. It still observes 147 perfect successful training
trajectories, above the preregistered minimum of 30. Both reward audits
reconstruct all 1,728 compacted logical rollouts without error, observe only
`ordered_plan_dense_failure_fidelity`, and keep rewards in `[-1, 1]`.

## Value-function and routing audits

The per-arm live audits pass. In the any-success update-12 batch, one of 48
logical trajectories is actor-enabled and 47 are actor-masked; recomputed GAE
and returns agree within `1.29e-6`, and both actor and critic receive finite,
nonzero gradients. In the candidate update-13 batch, three perfectly faithful
successes are actor-enabled and 45 trajectories are actor-masked; GAE agrees
within `6.99e-7`, returns within `1.31e-6`, and the critic remains active. Both
final update-35 audits pass, and both arms record exactly 72 critic updates.

These artifacts directly establish the within-arm invariant: the threshold is
applied to actor advantages after dense GAE and return construction. It does
not remove below-threshold trajectories, response-token value masks, return
targets, or critic optimizer steps.

## Strict paired-intervention result

The deterministic stream comparison verifies identical task IDs for all
1,728 logical rollouts. Exact trajectories and outcomes match through update
12, for 13 updates total. At update 12, however, the control has one
imperfect-success actor opportunity and updates its actor, while the candidate
has no perfect-success opportunity and correctly skips its actor. The next
candidate actor-bearing batch is update 13, after the policies have diverged.

Consequently, the preregistered cross-arm update-13 tensor audit fails rather
than proving an actor-only intervention. Although the update-13 task IDs still
match, trajectories differ and the train dumps contain 190 versus 188 segment
samples. Rewards, values, returns, masks, and advantages therefore cannot be
joined as identical pre-intervention tensors. The complete failed audit is
retained in `pair1_perfect_run/actor_routing_intervention_audit_13.json`.

This is an experimental-opportunity failure, not an infrastructure failure and
not evidence that the critic discarded data. The strict training gate remains
failed; it is not weakened after seeing the result. Pair 2 may still run as the
preselected replication, but phase-10 locked test access cannot be opened on
Pair 1 evidence.
