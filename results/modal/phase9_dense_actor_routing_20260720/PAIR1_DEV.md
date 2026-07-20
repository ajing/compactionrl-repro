# Phase 9 Pair 1 dev gate

Pair 1 used training seed 181, rollout seed 191, deterministic dev rollout
seed 42, and the preregistered 60-task `synthetic_phase9` ordered-plan dev
split. Both checkpoints were iteration 35. The locked test split was not
opened.

## Results

| arm | exact | micro milestone recall | mean summary tokens | invented plan-token rate | repeated plan-token rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen SFT | 25/60 (0.4167) | 0.4793 | 79.18 | 0.0440 | 0.1319 |
| signed batch-gate control | 5/60 (0.0833) | 0.1116 | 13.23 | 0.0110 | 0.0110 |
| positive-advantage actor routing | 51/60 (0.8500) | 0.9592 | 135.40 | 0.1848 | 0.9891 |

The candidate improved exact match over SFT by 0.4333 and micro milestone
recall by 0.4798. Against the matched signed control, it improved exact match
by 0.7667, micro milestone recall by 0.8476, and mean summary tokens by
122.17. The paired SFT comparison recorded 29 improved and 3 regressed tasks
(two-sided exact McNemar p = 2.56e-6). All arms had zero invalid commands,
truncations, and early submissions.

## Gate decision

`pair1_gate.json` is **failed** only on the two preregistered quality
guardrails:

- invented plan-token rate increased by 0.1408 versus the allowed maximum
  increase of 0.05;
- repeated plan-token rate increased by 0.8573 versus the allowed maximum
  increase of 0.20.

All training, schedule, reward-fidelity, value/GAE, actor-routing, matched
stream, and cross-arm tensor-intervention checks passed. In particular, the
cross-arm audit shows that trajectories, rewards, values, returns, and loss
masks were identical before the actor intervention; candidate nonpositive
actor advantages were zero while 4,816 critic-enabled nonpositive tokens and
3,320.82 absolute return mass were preserved.

This is evidence that positive-advantage actor routing fixes the destructive
signed-control behavior, but the resulting policy is too repetitive and
occasionally invents plan-token variants. Pair 2 remains an independent
preregistered replication. Because Pair 1 failed, the phase-9 locked test
remains closed regardless of Pair 2's outcome.
