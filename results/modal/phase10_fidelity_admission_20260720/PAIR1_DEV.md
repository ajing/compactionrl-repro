# Phase 10 Pair 1 dev gate

Pair 1 used training seed 199, rollout seed 211, deterministic dev rollout
seed 42, and the preregistered 60-task `synthetic_phase10` ordered-plan dev
split. Both RL checkpoints were iteration 35. The locked test split was not
opened.

## Results

| Arm | Exact | Micro milestone recall | Mean summary tokens | Invented plan-token rate | Repeated plan-token rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen SFT | 16/60 (0.2667) | 0.3951 | 71.67 | 0.0000 | 0.0761 |
| any-success control | 57/60 (0.9500) | 0.9882 | 153.92 | 0.1042 | 0.9375 |
| perfect-fidelity candidate | 54/60 (0.9000) | 0.9841 | 94.72 | 0.0632 | 0.3789 |

The candidate beats frozen SFT by 0.6333 exact match and 0.5891 micro
milestone recall. Against any-success, it loses only 0.05 exact and 0.0041
recall while reducing invented plan tokens by 0.0410, repeated plan tokens by
0.5586, and mean summary length by 59.2 tokens. It therefore passes every
preregistered paired candidate-versus-any-success quality gate. The paired
exact comparison against any-success contains three improvements, six
regressions, and 51 unchanged-correct tasks (two-sided exact McNemar
`p = 0.5078`). All arms have zero invalid commands, truncations, and early
submissions.

## Gate decision

`pair1_gate.json` is **failed** on three preregistered checks:

- the strict cross-arm actor-only threshold intervention has no matched mixed
  tensor batch after the control updates at update 12;
- invented plan-token rate increases by 0.0632 over frozen SFT, above the
  allowed maximum increase of 0.05;
- repeated plan-token rate increases by 0.3029 over frozen SFT, above the
  allowed maximum increase of 0.20.

The result is informative even though it does not pass. Perfect-fidelity
admission preserves almost all of the any-success long-horizon capability
gain and substantially suppresses its repetition/invention failure. The
threshold alone does not return quality to the preregistered SFT-relative
guardrails, and Pair 1 lacks the exact pre-intervention opportunity required
for the strongest causal tensor claim.

Pair 2 remains the independent preselected replication. Because Pair 1 has
already failed, the phase-10 locked test remains closed regardless of Pair 2's
outcome.
