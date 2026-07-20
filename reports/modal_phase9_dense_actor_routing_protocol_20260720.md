# Modal phase 9: dense actor-routing protocol

Date: 2026-07-20
Status: preregistered before any phase-9 dev or test evaluation

Pre-dev infrastructure amendment: both clean-commit preflight arms completed
training and reward reconstruction, correctly skipped the actor on the same
all-negative batch, and completed both critic steps. Their final audits then
failed only because the skip-auditor profile whitelist ended at phase 6. The
whitelist and regression test were extended through the already reward-gated
phase-7, phase-8, and phase-9 profiles. No training semantics, data, seeds,
thresholds, or dev/test access changed; both affected preflight runs are
recorded in the machine-readable protocol.

Pre-dev evidence hardening: while Pair 1 training was still running, a
read-only cross-arm tensor audit was added for the first trajectory-matched
mixed-reward actor batch. It requires identical raw/shaped rewards, value
predictions, returns, and actor loss masks across arms; identical advantages
on positive trajectories; zero candidate actor advantages only on nonpositive
trajectories; and preserved critic-enabled returns on those trajectories. This
does not change training or any gate and is recorded with its timestamp in the
machine-readable protocol.

## Question

Phase 8 established that the dense signed reward `R = y + q - 1` is correctly
constructed and learned by the critic, but collapses the actor when negative
advantages from failed trajectories enter the policy loss. Phase 9 asks a
narrow causal question: can we preserve the same failure-aware value function
while preventing those nonpositive trajectories from becoming broad
unlikelihood updates?

## Matched intervention

Both arms use the same fresh data, SFT warm start, signed dense reward, scalar
critic, summary and execution value masks, local and cross-trajectory GAE,
optimizer schedule, and positive-return actor batch gate.

- dense signed control: all actor advantages remain active after a batch is
  admitted;
- dense positive-advantages candidate: GAE and returns are first computed for
  every trajectory, then actor advantages are zeroed for logical trajectories
  whose raw shaped return is not greater than zero.

The candidate does not change `return = advantage + value`, delete failed
trajectories from critic training, change value masks, or change the actor loss
denominator. It changes only actor-side advantage routing.

## Frozen design

The data namespace is `synthetic_phase9`, generated with seed `20260819`.
There are 1,728 ordered-plan train tasks and 60 ordered-plan tasks in each of
dev and locked test. The training/rollout seed pairs are `181/191` and
`193/197`.

Each arm runs 36 updates with 48 logical rollouts per update, the first 12
critic-only, actor LR `1e-6`, critic LR `3e-6`, two critic steps per batch, no
reference KL, deterministic execution, a 2048-token dynamic microbatch cap,
and 4 A10 GPUs. Both arms restart from the common grammar-SFT iteration-9
checkpoint.

The immutable hashes are:

- ordered-plan train: `15628f7c651045aed61abc43deb1cf51b2bde2ba42e429524cdd5544a7cfdefe`
- dev: `3ff6bb6298f673265da91530530d2570565a89c54b638b00c7697c5c46fa29cd`
- locked test: `429c835fca4c0baee9c5405285f480fbb9ee8290d3777e369aac7d6b1971ad83`

## Gates

Both arms must consume identical task streams, reconstruct every dense scalar
reward without sibling-sharing errors, observe signed returns, complete 72
critic updates, and pass numerical GAE, mask, gradient, schedule, and checkpoint
audits. A reward-bearing candidate batch must additionally prove that
nonpositive actor advantages are zero after GAE while returns and critic data
remain intact.

The candidate—not the deliberately failure-reproducing signed control—must
beat fresh SFT by at least 10 exact-match points and 15 summary-recall points,
stay within +5 invention and +20 repetition points, and avoid a short-output
solution. It must also beat its matched signed control by at least 30 exact
points, 30 recall points, and 20 mean summary tokens.

The locked test opens only if both preselected candidates pass every gate. No
setting will be selected after opening test. Prior locked tests remain closed.

## Claim boundary

This is a small-model synthetic mechanism experiment implemented through the
pinned slime integration. It tests a practical division of labor between the
critic and actor; it is not evidence that GLM-5 used this actor mask and is not
a GLM-scale reproduction.
