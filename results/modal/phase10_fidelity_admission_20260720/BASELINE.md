# Phase 10 frozen-SFT dev baseline

The iteration-9 grammar-SFT checkpoint was evaluated once on the frozen
60-task `synthetic_phase10` ordered-plan dev split with deterministic rollout
seed 42 and the plan-example prompt. The phase-10 locked test was not opened.

- exact match: 16/60 (0.2667)
- micro milestone recall: 0.3951
- mean summary tokens: 71.67
- invented plan-token rate: 0.0000
- repeated plan-token rate: 0.0761
- invalid-command, truncation, and early-submit rates: all 0

The candidate dev thresholds are therefore at least 22/60 exact (rate at
least 0.3667), micro recall at least 0.5451, invention at most 0.05,
repetition at most 0.2761, and mean summary length in [30, 161.67].
