# Phase 9 pair 1 training evidence

Both arms completed without an infrastructure failure from the same clean
source commit `c23341fed4f719851caa36630968294946bd09a4` and source-tree hash
`ab5cf1b17851ca1f5745d4c28b23f4ed038eea430b3a25fd1f22f9732c539e8b`.
They used training seed 181, rollout seed 191, 36 updates, 48 logical
rollouts per update, 12 critic-only updates, actor LR `1e-6`, critic LR
`3e-6`, two critic updates per batch, and the same grammar-SFT iteration-9
warm start.

## Runs

- dense signed control:
  `20260720T012342Z_c23341fed4f7_full_planphase9signed_s181`
- dense positive-trajectory actor routing:
  `20260720T012342Z_c23341fed4f7_full_planphase9positive_s181`

## Training result

| Metric | Dense signed | Positive actor routing |
| --- | ---: | ---: |
| Elapsed seconds | 3,172.45 | 4,767.99 |
| Task successes | 81 | 279 |
| Mean exact match | 4.688% | 16.146% |
| Final-batch exact match | 4/48 (8.333%) | 23/48 (47.917%) |
| Mean shaped reward | -0.8707 | -0.6109 |
| Positive shaped trajectories | 75 | 274 |
| Zero shaped trajectories | 6 | 6 |
| Negative shaped trajectories | 1,647 | 1,448 |
| Actor updates | 21 | 22 |
| Critic updates | 72 | 72 |
| Final value explained variance | 0.5922 | 0.5959 |
| Final mean value | -0.8481 | 0.0339 |
| Final mean return | -0.8020 | 0.0265 |

Both reward audits reconstruct all 1,728 compacted logical rollouts without
errors, observe only `ordered_plan_dense_failure_fidelity`, and keep rewards
inside the required `[-1, 1]` range. The candidate improves the training
success count by 198 and its final batch by 19/48, but these are training
measurements rather than held-out capability evidence.

## Matched actor-only intervention

The stream comparison verifies identical task IDs for all 1,728 logical
rollouts. Outcomes and exact sampled trajectories match for the first 14
updates, 0 through 13. Update 13 is the first reward-bearing actor update in
both arms, so it is the causal tensor-audit batch before the policies can
diverge.

The update-13 audit joins 192 segment samples into 48 logical trajectories:
four have positive raw shaped reward and 44 are nonpositive. It verifies all
of the following:

- the paired rollout trajectories, raw rewards, shaped rewards, value
  predictions, returns, and actor loss masks are identical;
- positive-trajectory actor advantages are identical;
- the candidate's 44 nonpositive logical trajectories have zero actor
  advantages, while the signed control carries 1,173.47 absolute advantage
  mass on the same trajectories;
- the candidate retains 4,816 critic-enabled return tokens and 3,320.82
  absolute return mass on those nonpositive trajectories.

This is direct artifact evidence that the intervention changes actor advantage
routing after GAE but does not delete failed trajectories from value-function
training or alter their returns.

## Live audits

All four per-batch E2E audits pass: update 13 and final update 35 in each arm.
They independently recompute all token-level cross-trajectory GAE and returns,
observe finite nonzero actor/critic gradients, count all 72 critic updates,
and verify both role-specific final checkpoints. Maximum numerical errors are
`1.2431e-6` at update 13, `6.0760e-7` in the signed final batch, and
`1.0749e-6` in the candidate final batch.

The candidate final batch contains 23 positive logical trajectories whose
actor advantages remain enabled and 25 nonpositive trajectories whose actor
advantages are masked. Its critic still follows the changed policy's returns:
final mean value is `0.0339`, final mean return is `0.0265`, and explained
variance is `0.5959`.

Pair 1 therefore passes the preregistered training-integrity and actor-routing
gates. The second preselected seed pair may run. No trained phase-9 dev or
locked-test result was used to produce this training conclusion.
