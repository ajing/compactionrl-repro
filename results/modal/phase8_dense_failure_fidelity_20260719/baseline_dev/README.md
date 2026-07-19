# Phase 8 SFT dev baseline

This directory records the preregistered deterministic Phase 8 ordered-plan
development evaluation of the shared plan-grammar SFT checkpoint.

- checkpoint: `20260719T055604Z_b57793840f73_plan_grammar_sft_s23`, iteration 9
- dataset: `synthetic_phase8`, ordered-plan dev split, 60 tasks
- source data SHA-256: `1168b3012302e6db8bfb30dda2624b191da8e448b39f53fc4d70a4b7cde3acda`
- rollout seed: 42
- exact matches: 28/60 (46.667%)
- all tasks compacted; mean compactions: 1.467
- micro milestone recall: 55.932%
- invented plan-token rate: 6.818%
- repeated plan-token rate: 17.045%
- mean summary tokens: 72.333

The outcome-conditioned trace is especially important: correct rollouts have
99.020% mean milestone recall, while incorrect rollouts have 29.938%.  This is
the causal gap that the dense failure-fidelity reward is intended to expose to
the critic and actor instead of mapping every failed trajectory to reward zero.
