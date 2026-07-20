# Phase 9 pair 2 training evidence

Both arms completed without an infrastructure failure from the same clean
source commit `394f400d64fbf60ecc6237452ffe55c5de036688` and source-tree hash
`aa9fd76778087daecc4aa56d52b145a06d8cd4e3a71fece1bf30da3d8b94a72f`.
They used training seed 193, rollout seed 197, 36 updates, 48 logical
rollouts per update, 12 critic-only updates, actor LR `1e-6`, critic LR
`3e-6`, two critic updates per batch, and the same grammar-SFT iteration-9
warm start.

## Runs

- dense signed control:
  `20260720T024831Z_394f400d64fb_full_planphase9signed_s193`
- dense positive-trajectory actor routing:
  `20260720T024830Z_394f400d64fb_full_planphase9positive_s193`

## Training result

| Metric | Dense signed | Positive actor routing |
| --- | ---: | ---: |
| Elapsed seconds | 3,795.43 | 5,216.74 |
| Task successes | 42 | 312 |
| Mean exact match | 2.431% | 18.056% |
| Final-batch exact match | 0/48 (0%) | 23/48 (47.917%) |
| Mean shaped reward | -0.9317 | -0.5759 |
| Positive shaped trajectories | 40 | 309 |
| Zero shaped trajectories | 2 | 4 |
| Negative shaped trajectories | 1,686 | 1,415 |
| Actor updates | 10 | 23 |
| Critic updates | 72 | 72 |
| Last actor-batch value explained variance | -0.0061 (update 34) | 0.4778 (update 35) |
| Last actor-batch mean value | -0.9810 (update 34) | 0.0882 (update 35) |
| Last actor-batch mean return | -0.9685 (update 34) | 0.0754 (update 35) |

The signed final batch has no positive trajectory, so its actor step is
correctly skipped while the critic still updates. Its last actor-bearing
diagnostic is therefore update 34. Both reward audits reconstruct all 1,728
compacted logical rollouts without errors and keep shaped rewards inside the
required `[-1, 1]` range. The candidate improves the training success count
by 270, but this remains training evidence rather than held-out capability
evidence.

## Matched actor-only intervention

The stream comparison verifies identical task IDs for all 1,728 logical
rollouts. Outcomes and exact sampled trajectories match for the first 13
updates, 0 through 12. Update 12 is therefore a causal tensor-audit batch
before the policies diverge.

The update-12 audit joins 204 segment samples into 48 logical trajectories:
two have positive raw shaped reward and 46 are nonpositive. It verifies all
of the following:

- the paired rollout trajectories, rewards, value predictions, returns, and
  actor loss masks are identical before the routing intervention;
- the two positive-trajectory actor advantages remain enabled and unchanged;
- the candidate zeros actor advantages for 46 nonpositive logical
  trajectories, while the signed control carries `1,486.04` absolute
  advantage mass on those same trajectories;
- the candidate retains `5,584` critic-enabled tokens and `3,731.00`
  absolute return mass on the nonpositive trajectories.

This directly demonstrates the intended value-function treatment: actor
admission changes after GAE, but failed trajectories remain part of critic
regression with their original return targets.

## Live audits

Both update-12 E2E audits pass. Both final update-35 audits also pass: the
candidate independently reproduces token-level cross-trajectory GAE and
returns within `1.35e-6`, observes finite nonzero actor and critic gradients,
and verifies role-specific final checkpoints. The signed final audit takes
the preregistered zero-eligible skip path: no actor dump or actor gradient is
required, while its nonzero critic gradient, all 72 critic updates, and final
actor/critic checkpoint trackers remain present.

Pair 2 therefore passes the preregistered training-integrity and actor-routing
gates. Its held-out dev evaluation is required before the phase-9 replication
conclusion. No pair-2 dev or locked-test result was used in this training
conclusion.
