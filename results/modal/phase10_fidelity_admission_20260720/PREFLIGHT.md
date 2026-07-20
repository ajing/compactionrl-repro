# Phase 10 preflight evidence

## Failed patch-parser attempt

The first any-success one-update attempt
`20260720T035325Z_24203debbadf_full_planphase10any_s199` did not begin
training. It exited after 5.42 seconds with return code 2 before Ray startup,
rollout generation, or an optimizer step because the local pinned-slime patch
had stale unified-diff hunk counts. The only training-log error is:

```text
error: corrupt patch at line 43
CompactionRL critic patch does not apply cleanly to pinned slime
```

The patch body already described the preregistered threshold intervention;
only its hunk metadata was invalid. The counts were corrected, the patch was
verified by forward apply plus reverse check against slime commit
`fb42ae456fac8166afb604f13b30d22bb3c75053`, and a local `git apply
--numstat` regression test was added. No phase-10 rollout, training artifact,
dev result, or test result existed when the repair was made.

## Threshold plumbing result

The corrected preflights used the same training seed 199, rollout seed 211,
48-task ordered-plan batch, grammar-SFT iteration-9 warm start, dense reward,
actor and critic learning rates, deterministic settings, and two critic steps.
Both manifests contain the preregistered phase-10 training-data SHA256
`928269905f2a485c6adc344005c7091cdbeb03f5296418b5d575be0991ae0484`.

The shared batch contained one successful logical trajectory with shaped
reward and minimum summary F1 `0.461538`, plus 47 negative trajectories. This
provides a direct threshold-boundary smoke test:

| arm | threshold | actor-eligible | actor updates | critic updates | result |
| --- | ---: | ---: | ---: | ---: | --- |
| any success | 0 | 1/48 | 1 | 2 | pass |
| perfect fidelity | 0.999 | 0/48 | 0 | 2 | pass |

The any-success audit verifies 48 compacted logical paths, masks actor
advantages for exactly the 47 nonpositive trajectories, retains one actor
trajectory, observes finite nonzero actor and critic gradients, and reproduces
cross-trajectory GAE/returns within `1.46e-6`. The perfect-fidelity audit
verifies that the same imperfect success does not admit the actor, that no
actor gradient artifact exists, and that both critic updates and aligned final
actor/critic checkpoint trackers remain present.

These are plumbing checks, not training-efficacy results. The full matched
36-update pair is still required for the preregistered training and dev gates.
