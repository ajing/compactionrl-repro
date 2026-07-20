# Phase 10 Pair 2 training and causal-replication evidence

Both retry arms completed from the same clean source commit
`57c732fb7c2a5b002bd14fcfd9e8ba812f7409b6` and source-tree hash
`e95f14836c4d067c3243a9e37d47ffd569d48412ad8b3492108a631cf9cf50eb`.
They used training seed 223, rollout seed 227, the frozen
`synthetic_phase10` train split, 36 updates of 48 logical rollouts, 12
critic-only updates, actor LR `1e-6`, critic LR `3e-6`, two critic steps per
batch, and the common grammar-SFT iteration-9 warm start.

The first Pair 2 attempt was an infrastructure interruption and is retained
separately in `PAIR2_INTERRUPTION.md`. The retry restarted both arms from the
common warm start rather than resuming either interrupted policy, preserving
the paired intervention.

## Runs

- any-success control:
  `20260720T163935Z_57c732fb7c2a_full_planphase10any_s223`
- perfect-fidelity candidate:
  `20260720T163925Z_57c732fb7c2a_full_planphase10perfect_s223`

## Training result

| Metric | Any success | Perfect fidelity |
| --- | ---: | ---: |
| Elapsed seconds | 3,559.61 | 5,049.67 |
| Task successes | 297 | 225 |
| Mean exact match | 17.187% | 13.021% |
| Final-batch exact match | 25/48 (52.083%) | 22/48 (45.833%) |
| Actor-eligible trajectories | 291 | 98 |
| Actor updates | 24 | 21 |
| Critic updates | 72 | 72 |
| Perfect-fidelity successful trajectories | 112 | 98 |
| Perfect share among successes | 37.71% | 43.56% |
| Final value explained variance | 0.7319 | 0.7379 |
| Final mean value | 0.0147 | -0.0070 |
| Final mean return | 0.0608 | -0.0062 |

The candidate observes 98 perfect-fidelity successes, above the frozen
minimum of 30. Relative to the control, the threshold removes 193 otherwise
actor-eligible trajectories while preserving all 1,728 logical trajectories
as critic data. Both reconstructed reward audits pass, cover every logical
rollout, observe only `ordered_plan_dense_failure_fidelity`, and keep shaped
rewards in `[-1, 1]`.

## Exact threshold intervention

The deterministic task stream matches for all 36 updates. Exact trajectories
and outcomes match for updates 0 through 12. At update 12, both train dumps
contain the same 204 samples, raw and shaped rewards, values, returns, loss
masks, and two above-threshold trajectories. The any-success arm additionally
enables one imperfect success; the perfect-fidelity arm masks only that
trajectory's actor advantage.

The strict cross-arm tensor audit passes all 16 checks. The excluded control
trajectory carries `74.00554` absolute actor-advantage mass. In the candidate,
the 46 at-or-below-threshold trajectories still retain 5,474 critic-enabled
tokens and `3537.65681` absolute return mass. The policies first diverge in
update 13, exactly after the audited update-12 actor intervention.

## Value-function and E2E evidence

All four single-arm audits pass at updates 12 and 35. Recomputed advantages
and returns agree with the saved tensors within `1.01e-6`. Actor and critic
gradients are finite and nonzero in both audited batches. Each log contains
exactly 72 completed critic updates, including batches whose actor trajectories
are mostly masked. At final update 35, the control enables 25 of 48 logical
actor trajectories while the candidate enables 7 of 48; both critics still
train on all response-token value targets.

The remote Volume contains complete actor and critic iteration-35 distributed
checkpoints: 134 files for the control and 128 for the candidate when nested
checkpoint files are included. To conserve Modal quota, rollout, train, and
gradient evidence needed by the auditors was downloaded and the numerical
audits were rerun on local CPU. Model shards were not downloaded. The retained
train-log SHA256 values are:

- any success: `a7b67904cfd29b5e8a8288ca4813ddf147ab8f31928d678b1872de57736a3a1f`
- perfect fidelity: `b3835bdee163ae9d3d842d202c7bd67f92c128b4bc8ca13701370bcc6e9f4058`

This Pair 2 result closes the causal opportunity missing from Pair 1: at a
trajectory-identical mixed-threshold batch, the threshold changes only actor
advantages, while values, returns, masks, and critic targets remain intact.
It does not by itself establish held-out policy quality.
