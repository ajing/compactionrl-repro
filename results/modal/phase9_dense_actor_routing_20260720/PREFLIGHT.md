# Phase 9 Modal preflight

Both one-batch arms used clean source commit
`158049f0275be885fc4e7e40f9438f5de3941ae3`, training seed 181, rollout seed
191, 48 logical trajectories, the phase-9 train hash, and identical dense
signed reward settings. The only manifest difference in the intervention is
`actor_positive_reward_advantages_only`.

The deterministic first batch contains no successful task in either arm. Both
arms therefore observe 48 negative shaped returns, mean reward `-0.9600694`,
76 sampled summary segments, zero actor updates, and two critic updates. Both
reward audits reconstruct all 48 shared logical returns with no errors and
observe `ordered_plan_dense_failure_fidelity` exclusively.

The original final skip audits rejected only the new phase-9 profile names
because their whitelist ended at phase 6. This pre-dev infrastructure issue is
recorded in the protocol. After extending only that audit whitelist, both
saved runs pass every skip check: no actor gradient artifact, finite nonzero
critic gradient, two critic steps, aligned actor/critic checkpoint trackers,
and deterministic-mode evidence.

Because this batch is all negative, it proves correct actor skipping and
continued critic learning but does not exercise the candidate's within-batch
nonpositive-advantage mask. The full run must separately audit a mixed
positive/negative actor batch before the candidate can pass its training gate.
