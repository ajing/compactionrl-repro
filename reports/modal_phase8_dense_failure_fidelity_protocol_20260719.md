# Modal phase 8: dense failure-fidelity reward protocol

Date: 2026-07-19

Status: preregistered before any phase-8 dev or locked-test evaluation.

## Question

Phase 7 used `R = y * q`, where `y` is ordered-plan exact match and `q` is
minimum sampled-summary plan-token F1. It retained the long-horizon capability
gain but did not reduce invention or repetition. Its structural limitation is
that all failed tasks receive `R = 0`, so most training rollouts cannot order a
faithful failure above a degenerate failure.

Phase 8 tests one causal change:

```text
control:   R = y
candidate: R = y + q - 1
```

When the task succeeds, the candidate return is exactly `q`, unchanged from
phase 7. When it fails, the return is `q - 1`: a faithful summary gets zero and
a degraded summary gets a negative scalar. No-summary trajectories use `q=1`
and reduce to the control. This isolates dense failure quality from any change
to successful-trajectory reward.

## Value-function treatment

The scalar critic architecture is unchanged. Every sampled execution and
summary token keeps the same critic mask and receives local GAE plus the
reported cross-trajectory distance correction. Returns remain
`advantage + value`; observations and copied prompt tokens remain masked. The
critic trains on successful, zero, and negative-return trajectories for all 72
scheduled updates.

The actor's opt-in batch gate now means positive *shaped scalar return*. A
batch with no positive trajectory skips its actor update, but when any positive
trajectory admits the batch, zero and negative trajectories remain in the PPO
batch and are not masked. Unit and integration contract tests must establish
this before Modal training.

## Frozen data and schedule

The generator seed is `20260813`, namespace `phase8`. It creates 5,184 train,
180 dev, and 180 locked-test rows, balanced across three task types. Training
uses all 1,728 ordered-plan train rows exactly once. The 60 ordered-plan dev
rows may be opened only after the code, reward auditor, hashes, settings, seed
pairs, and gates are committed. The 60 ordered-plan test rows remain closed
until both pairs pass every gate.

- ordered-plan train SHA256:
  `379abbe87e753fbf58c1e849d9d7751329a88ac20b63d26f08865980316368e7`
- dev-file SHA256:
  `1168b3012302e6db8bfb30dda2624b191da8e448b39f53fc4d70a4b7cde3acda`
- locked-test-file SHA256:
  `6ec93f6031e99ac69562d2e39fca643aeea0ccfb25070129041b749455fb9e95`

Both arms use the same SFT iteration-9 warm start, 36 updates, 12 critic-only
updates, 48 logical rollouts per update, actor LR `1e-6`, critic LR `3e-6`,
two critic steps per update, deterministic sampling/training, no reference KL,
a 2048-token dynamic microbatch cap, and four A10 GPUs.

The preselected training/rollout seed pairs are `163/167` and `173/179`.

## Gates

Each arm must run all 36 batches, perform 72 critic updates, expose at least six
reward-bearing actor batches and six actor optimizer updates, pass an audited
actor-batch GAE check, and pass the final schedule/mask/gradient/checkpoint
audit. Matched arms must consume the same 1,728 task IDs in the same order.

The candidate auditor must reconstruct all 1,728 logical rewards from sampled
summaries, observe at least 500 negative shaped rollouts, verify the exact dense
reward mode and `[-1,1]` range, and verify one scalar shared by all siblings.

On 60 fresh dev ordered-plan tasks, the candidate must beat the fresh SFT
baseline by at least ten exact-match points and fifteen recall points, while
invention may rise by at most five points and repetition by at most twenty.
Invalid commands, truncations, and early submits must remain zero.

Against its matched terminal-reward control, the candidate may lose at most
five exact-match or recall points, must reduce invention or repetition by at
least ten points, and may add at most ten mean summary tokens. Every check must
pass in both seed pairs before the locked test opens.

The machine-readable authority is
`configs/phase8_dense_failure_fidelity.json`. This is an engineering ablation,
not a setting disclosed by the CompactionRL or GLM-5 reports.
