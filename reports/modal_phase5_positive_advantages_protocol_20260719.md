# Modal phase 5 preregistration: actor-only positive-trajectory advantages

Date: 2026-07-19

## Question

When a reward-bearing batch contains mostly failed logical trajectories, does
removing those zero-reward trajectories from the actor policy-gradient signal
improve long-horizon learning without changing the CompactRL value function?

Phase 4 observed that zero-reward logical trajectories supplied 26.0%--41.0%
of absolute actor advantage mass. That is motivation, not proof: negative
advantages from failures may be useful policy-gradient information. Phase 5 is
a paired ablation designed to resolve that ambiguity.

## Intervention boundary

The baseline is the existing raw-reward **batch gate**: skip the whole actor
update only when the batch contains no positive task reward. The candidate
keeps that gate and additionally sets actor advantages to zero for every
zero-raw-reward logical trajectory inside an admitted batch.

The candidate does **not**:

- change rewards, GAE, cross-trajectory correction, or returns;
- change actor loss masks or the actor loss denominator;
- change critic masks, critic targets, critic optimizer steps, or critic LR;
- add reference KL, entropy regularization, or a different PPO clip;
- select examples after observing outcomes.

The hook computes the full report-faithful GAE/returns first. Masking is then
applied only to `rollout_data["advantages"]` on the actor role. The critic role
receives the original advantages and returns. A dedicated remote audit must
observe both enabled positive trajectories and masked zero-reward trajectories
and reproduce the expected tensors numerically.

This is a slime-compatible engineering ablation, not a disclosed GLM-5
CompactRL setting.

## Fresh data

`synthetic-memory-phase5-v1` uses generator seed `20260723` and a new `phase5`
task-ID namespace:

- 480 train-only ordered-plan rows;
- 60 ordered-plan dev rows inside the 180-row dev split;
- 60 ordered-plan locked-test rows inside the 180-row test split;
- 12--18 records per task; required state is outside the recent tail for every
  row.

Hashes are frozen in `configs/phase5_positive_advantages.json`. The locked test
hash is recorded for integrity, but no checkpoint may read that split unless
both preselected seed pairs pass every earlier gate.

## Fixed training recipe

Both arms warm-start actor and zero-initialized critic from SFT iteration 9 and
use:

- 20 updates: 12 critic-only, then 8 actor-phase batches;
- rollout/global batch size 24;
- actor LR `1e-6`, critic LR `3e-6`;
- two critic optimizer steps per batch (40 total);
- no actor reference KL;
- deterministic training and deterministic per-request rollout seeds;
- 4 A10 GPUs per arm (actor 1, critic 1, rollout 2).

The fixed seed pairs are `(training=97, rollout=101)` and
`(training=103, rollout=107)`. Within a pair, the two arms must consume the
same 480 logical task IDs in the same order. Pair 2 runs only if pair 1 has no
infrastructure failure; a scientific gate failure is not an infrastructure
failure.

## Gates

Each arm must have at least four reward-bearing actor batches, at least four
actor optimizer steps, exactly 40 critic steps, a passing actor-batch GAE audit,
and a passing final schedule audit. The candidate also requires the explicit
zero-reward-advantage mask audit.

Against the fresh SFT dev baseline, each arm must improve exact match by at
least 10 points and summary milestone recall by at least 15 points, with at
most +5 points invention, +20 points repetition, and zero invalid, truncated,
or early-submit rate.

Against its matched batch-gate control, the positive-advantages arm may lose at
most five exact-match points and five recall points, may not worsen invention
or repetition, may add at most ten mean summary tokens, and must improve at
least one of exact match or recall by five points.

Only if the positive arm passes every gate in both pairs does the locked test
open. If opened, SFT and all four preselected iteration-19 actors are evaluated
on all 60 ordered-plan test tasks exactly once, with no post-test selection.

