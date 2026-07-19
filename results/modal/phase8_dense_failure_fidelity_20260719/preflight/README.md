# Phase 8 train-only live preflight

Run: `/results/runs/20260719T215328Z_f6cf745d0134_full_planphase8dense_s163`

This one-update, 48-rollout job used the clean preregistration commit
`f6cf745d0134881bedbc777f60eed0413154c32d`. It did not evaluate phase-8 dev or
test data.

- task successes / positive shaped returns: 2/48
- negative shaped returns: 46/48
- mean shaped return: -0.86837
- shaped-return range: [-1.0, 0.857143]
- reconstructed summaries: 67, with zero reward-audit errors
- actor updates: 1; critic updates: 2
- actor gradient norm: 3.2732
- critic gradient norms: 99.2126 and 98.4815
- maximum GAE/return reconstruction error: 1.19e-6
- all 14 runtime checks passed

The high but finite initial critic gradient is retained as an explicit risk
signal. The full protocol's 12 critic-only updates allow the scalar head to
adapt to the shifted negative target before actor training begins.
