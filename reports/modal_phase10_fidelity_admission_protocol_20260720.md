# Modal phase 10: fidelity-thresholded actor admission protocol

Date: 2026-07-20  
Status: preregistered before any phase-10 dev or test evaluation

Evidence hardening at 03:16:20Z, while only the frozen-SFT baseline dev run was
in progress: the phase-9 cross-arm tensor audit was generalized to explicit
control and candidate thresholds. This changes no training or gate. It requires
the exact actor-only threshold intervention stated below and is recorded in the
machine-readable protocol.

## Question

Phase-9 Pair 1 shows that actor-only any-success routing rescues the dense
signed control: exact match rises from 5/60 to 51/60. It nevertheless fails
the SFT-relative quality gate because invention reaches 18.5% and repetition
98.9%. This is not a critic-target failure: all value, return, GAE, reward,
mask, and cross-arm tensor checks pass.

The train-only reward distribution exposes a specific remaining actor
objective issue. The any-success arm had 279 successful trajectories, but only
96 had minimum sampled-summary plan-token F1 exactly 1.0. Median successful F1
was 0.8571—the score produced, for example, by preserving three required
milestones and duplicating one. Such an imperfect success still has a large
positive return and is admitted to the actor.

Phase 10 asks whether requiring a perfect-fidelity success for actor admission
removes that reinforcement path while preserving the capability rescue.

## Matched intervention

Both arms use the same dense scalar return `R = y + q - 1`, scalar critic,
value masks, report-local and cross-trajectory GAE, schedules, deterministic
task stream, and post-GAE actor-only routing:

- any-success control: retain actor advantages when `R > 0`;
- perfect-fidelity candidate: retain actor advantages when `R > 0.999`.

For a binary task success under this reward, `R > 0.999` means `y = 1` and
minimum sampled-summary F1 `q = 1`. The threshold is used consistently for
batch admission and logical-trajectory actor masking. Every trajectory remains
critic data, including successful trajectories below the candidate threshold.
Returns and critic-side advantages are computed before the actor threshold.

## Frozen data and schedule

The fresh namespace is `synthetic_phase10`, generated with seed `20260823`.
It contains 1,728 ordered-plan train tasks and 60 ordered-plan tasks in each of
dev and locked test. Hashes are:

- train: `928269905f2a485c6adc344005c7091cdbeb03f5296418b5d575be0991ae0484`
- dev: `4e6e01c5cfdc34065515ea8e185cf4ea4d223d15c6ff830d967089265fc681c8`
- locked test: `92ff8e3409f1273079332368f829d83d1a33070901449aff787dc03bfcd5ad8b`

Seed pairs are training/rollout `199/211` and `223/227`. Each arm restarts
from the common grammar-SFT iteration-9 checkpoint and runs 36 updates of 48
tasks: 12 critic-only and 24 actor-phase batches, actor LR `1e-6`, critic LR
`3e-6`, two critic steps per batch, no reference KL, 2,048 tokens per GPU,
and 4 A10 GPUs.

## Gates

Both arms must have at least six actor-eligible batches and actor updates,
complete 72 critic steps, reconstruct every dense reward, and pass remote
schedule, gradient, GAE, return, and value-mask audits. The candidate must
observe at least 30 perfect-fidelity successful training trajectories and
prove at a trajectory-matched mixed-threshold batch that only actor advantages
at or below 0.999 change to zero; rewards, values, returns, loss masks, and
critic targets must match.

On fresh dev, the candidate must beat SFT by at least 10 exact points and 15
recall points, stay within +5 invention and +20 repetition points, produce at
least 30 mean summary tokens with at most +90 over SFT, and have no runtime
failures. Versus the any-success control, it may lose at most 10 exact and 10
recall points, may add at most two invention points, and must reduce repetition
by at least 20 points.

The phase-10 locked test opens only if both preselected candidate pairs pass
every gate. No setting is selected after test opens. Earlier locked tests stay
closed.

## Claim boundary

This is a slime-compatible small-model engineering ablation. The public GLM-5
report does not disclose this actor threshold, reward shaping, or reference
implementation, so the experiment cannot establish that GLM used it.

## Pretraining infrastructure amendment

The first any-success one-update preflight
`20260720T035325Z_24203debbadf_full_planphase10any_s199` exited before Ray,
rollout generation, or any optimizer step. A stale unified-diff hunk count in
the pinned-slime patch made `git apply` report `corrupt patch at line 43`.

At `2026-07-20T03:55:30Z`, before any phase-10 training or trained-checkpoint
dev result existed, the hunk metadata was corrected and a parser regression
test was added. The corrected patch applies forward and reverse-checks against
the pinned slime commit. This changes no applied source line, data, reward,
actor threshold, value target, seed, schedule, gate, checkpoint, or split
policy. The failed preflight manifest, status, and log are retained under
`results/modal/phase10_fidelity_admission_20260720/preflight_any_failed_24203de`.
