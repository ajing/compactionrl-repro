# Phase 7 pair 2 matched training summary

- Control run: `/results/runs/20260719T203259Z_6d7c3614ea4e_full_planphase7gated_s149`
- Fidelity run: `/results/runs/20260719T203257Z_6d7c3614ea4e_full_planphase7fidelity_s149`
- Training seed: `149`
- Rollout seed: `151`
- Source commit: `6d7c3614ea4e208c20e06b54fda7dff501beff55`
- Both runs used the same clean source tree and all 1,728 logical tasks matched.
- Control task successes: 355; final batch: 28/48.
- Fidelity task successes: 375; positive shaped rewards: 371; final batch: 31/48.
- Fidelity audit: 1,728 logical rollouts and 2,714 summary segments reconstructed with zero errors.
- Both final end-to-end audits passed, including 72 critic updates and numerical GAE/return parity.

The trajectories are not expected to remain identical after the policies begin updating; the rollout-stream audit establishes matched task exposure, not matched sampled actions.
