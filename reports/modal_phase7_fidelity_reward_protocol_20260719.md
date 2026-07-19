# Modal phase 7 preregistration: scalar summary-fidelity reward

Date: 2026-07-19

## Question

Can scaled CompactRL retain its phase-6 long-horizon capability gain without
learning repetitive and invented summaries when summary fidelity is included
in the same scalar terminal return learned by the critic?

Phase 6 establishes that the actor and scalar critic can learn the ordered-plan
task, but terminal exact match alone is underspecified. All four actors improve
exact match by 48.3--60.0 points over SFT while repeated-plan-token incidence
rises to 97.9--100.0%. Positive-only actor advantages do not fix this and lose
to the matched batch-gate control in both seed pairs.

Phase 7 changes the reward definition rather than masking more value or policy
signals. The fresh dev and locked-test outcomes are not inspected when choosing
the reward, schedule, seeds, or gates.

## Scalar reward

For every sampled summary, extract tokens matching
`prepare-<digits>`, `migrate-<digits>`, or `verify-<digits>`. At a compaction
boundary, only milestones whose source records have already been observed are
valid.

Summary recall is the fraction of those observed milestones preserved.
Summary precision is the number of unique preserved observed milestones
divided by every extracted plan-token occurrence. Repeating a correct token,
inventing a token, or leaking a future milestone therefore lowers precision.
The summary score is their bounded F1.

The control keeps `R = terminal exact match`. The candidate uses

`R = terminal exact match x minimum(summary F1 over compactions)`.

With no compaction the multiplier is one. A failed task remains reward zero.
Every execution and summary sibling from one logical rollout receives the same
scalar return. This preserves the CompactRL sibling contract and does not add
a second critic, per-segment reward, or auxiliary value head.

## Value-function handling

The critic architecture and advantage algorithm do not change. Both arms keep
local token-level GAE, the source-lambda cross-trajectory correction,
`return = advantage + value`, summary critic masks, actor masks, global
enabled-token normalization, and two critic optimizer steps per batch.

The candidate's critic target is numerically different because the task return
is now different. That is the intended value adjustment: the same scalar value
function learns expected quality-adjusted success. Failed trajectories remain
critic data. They are not zero-masked out of the value loss.

## Fresh data and fixed schedule

`synthetic-memory-phase7-v1` uses generator seed `20260801` and a new `phase7`
task-ID namespace. Its 1728 ordered-plan train rows exactly fill 36 updates of
48 rollouts. Dev and locked test contain 60 ordered-plan rows each inside
separate 180-row splits, and every task keeps required state outside the recent
tail.

Both arms warm-start actor and zero-initialized critic from SFT iteration 9 and
use 12 critic-only plus 24 actor-phase batches, actor LR `1e-6`, critic LR
`3e-6`, no reference KL, a 2048-token dynamic microbatch cap, deterministic
training/rollout, and four A10 GPUs per arm. The fixed training/rollout seed
pairs are `137/139` and `149/151`.

Within a pair both arms must consume the same 1728 task IDs in the same order.
The candidate must additionally pass a remote reconstruction audit proving
that every sibling reward equals `task reward x minimum summary F1` from the
saved sampled summaries and compaction-boundary metadata.

## Gates and locked test

Each arm needs at least six reward-bearing actor batches, at least six actor
updates, exactly 72 critic updates, and passing GAE/final-schedule audits.

Against fresh phase-7 SFT dev, each candidate must improve exact match by at
least ten points and milestone recall by at least 15 points. Invention may rise
by at most five points and repetition by at most 20 points; invalid, truncated,
and early-submit rates must remain zero.

Against its matched batch-gate arm, the candidate may regress exact match or
recall by at most five points, may grow summaries by at most ten tokens, and
must reduce at least one of invention or repetition by ten points.

The locked phase-7 test opens only if both candidate pairs pass every training,
reward-reconstruction, SFT-relative, and paired gate. No prior unopened locked
test is reused. The hashes, settings, and thresholds are authoritative in
`configs/phase7_fidelity_reward.json`.

This is a slime-compatible reward-design ablation, not a disclosed GLM-5
CompactRL hyperparameter.
