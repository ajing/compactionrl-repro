# Modal phase 6 preregistration: scaled positive-trajectory advantages

Date: 2026-07-19

Status: completed; the preregistered gate failed and the locked test remained
closed. See
`reports/modal_phase6_scaled_positive_advantages_results_20260719.md`.

## Question

Can the favorable phase-5 pair-1 effect of actor-only positive-trajectory
advantages replicate when the schedule is sized prospectively so that a short
critic warmup is unlikely to consume every successful rollout?

Phase 5 cannot answer that question across two pairs. Pair 1 favors the mask;
pair 2 performs no actor updates in either arm because all seven successes
occur during critic-only warmup. Phase 6 changes only the data namespace and
training scale needed to exercise the actor intervention. It keeps the actor,
critic, value-target, reward-gate, and paired-control definitions fixed.

## Opportunity calculation

The calculation uses only already-open phase-5 **training** outcomes. The
weaker of its two deterministic streams has 7 successful logical rollouts in
480 attempts. At that rate, an independent 48-rollout batch has approximate
probability

`1 - (1 - 7/480)^48 = 0.506`

of containing at least one positive reward. Over 24 actor-phase batches this
gives 12.14 expected reward-bearing batches. Under the same binomial
approximation, the probability of fewer than six is 0.00277. Correlation and
policy drift mean this is a planning approximation, not a guarantee.

No phase-6 dev or test outcome is used in that calculation. Batch size 48,
24 actor batches, and the training gate of six are fixed before Modal training.

## Fresh data and fixed schedule

`synthetic-memory-phase6-v1` uses generator seed `20260729` and a new `phase6`
task-ID namespace. It contains exactly 1728 train-only ordered-plan rows, equal
to the `36 updates x 48 rollouts` consumed by each arm. Dev and locked test each
contain 60 ordered-plan tasks inside separate 180-row splits. Every task keeps
the required state outside the recent tail.

Both arms warm-start actor and zero-initialized critic from the same SFT
iteration 9 and use:

- 36 updates: 12 critic-only, then 24 actor-phase batches;
- rollout/global batch size 48;
- actor LR `1e-6`, critic LR `3e-6`;
- two critic optimizer steps per batch, hence exactly 72 critic updates;
- the raw-reward actor batch gate and no reference KL;
- deterministic training and per-request rollout seeds;
- dynamic Megatron packing capped at 2048 tokens per GPU;
- 4 A10 GPUs per arm.

The fixed seed pairs are `(training=109, rollout=113)` and
`(training=127, rollout=131)`. Within each pair, both arms must consume all
1728 logical task IDs in the same order. Pair 2 runs after pair 1 unless pair 1
has an infrastructure failure.

## Intervention and value-function invariants

The batch-gate control skips actor optimization only on all-zero-reward
batches. The candidate additionally zeroes actor advantages for zero-raw-reward
logical trajectories inside a reward-bearing batch, after complete local and
cross-trajectory GAE and return construction.

The intervention cannot alter rewards, critic advantages, critic returns,
critic masks, actor loss masks, loss denominators, or critic optimizer steps.
Every arm must complete 72 critic updates, including failed actor-phase
batches. Remote numerical audits must verify full GAE/return parity and, for
the candidate, exact zeroing of failed-trajectory actor advantages.

This remains a slime-compatible engineering ablation rather than a disclosed
GLM-5 CompactRL hyperparameter.

## Gates and locked tests

Each arm needs at least six reward-bearing actor batches, at least six actor
updates, exactly 72 critic updates, a passing actor-batch GAE audit, and a
passing final schedule audit. The candidate also needs the actor-only mask
audit.

Against the fresh phase-6 SFT dev baseline, each arm must improve exact match
by at least 10 points and summary milestone recall by at least 15 points, with
zero invalid, truncated, or early-submit outputs and the fixed degeneration
guardrails in the machine-readable config.

In each seed pair, the candidate may regress exact or recall by at most five
points, invention or repetition by at most two points, and mean summary length
by at most ten tokens. It must improve at least one of exact match or recall by
three points.

The phase-6 locked test opens only if both candidate pairs pass every training,
SFT-relative dev, and paired gate. The failed phase-5 locked test stays closed
and is never reused.

The authoritative hashes, seeds, thresholds, arm names, and the infrastructure
amendment below are recorded in
`configs/phase6_scaled_positive_advantages.json`.

## Pre-dev infrastructure amendment

The first pair-1 launch used the originally declared 4096-token dynamic
microbatch cap. The positive-advantages arm failed during rollout-13 actor
training before it produced a final checkpoint or received any trained dev
evaluation. Vocab-parallel log-prob computation requested 2.32 GiB while the
A10 actor had 2.44 GiB free and slime preserved a 1 GiB memory margin. The
still-running control was stopped during rollout 13 so that a partial control
could not be compared with a restarted candidate.

Both arms therefore restart from SFT iteration 9 with the cap reduced to 2048.
This is a memory-packing amendment only: all 48 logical examples remain in the
global batch, with the same order, losses, loss denominator, GAE/returns,
optimizer steps, seeds, and schedule. The failed/stopped runs are excluded and
recorded under
`results/modal/phase6_scaled_positive_advantages_20260719/pair1_attempt1_*`.
No trained phase-6 dev or locked-test outcome was observed before this change.
