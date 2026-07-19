# Modal phase-2 warm-start smoke

## Outcome

The first live phase-2 smoke verified the SFT-to-RL loading path, but it also
found a value-function initialization bug that makes the run unsuitable for
scaling. Both actor and critic loaded the selected protocol-BC update-10 trunk,
and slime correctly detected that the actor checkpoint has no compatible
scalar critic head. Pinned slime then initialized that missing head from
`N(0, 0.02)`. On an all-zero-reward batch this produced nonzero values, large
critic gradients, nonzero advantages, and therefore an actor update with no
reward evidence.

The integration now opts this warm-start path into an exact zero scalar head.
This preserves the copied SFT trunk while enforcing the neutral initial value
prior `V(s)=0`. A same-seed live safety replay is required before scale-up.

## Pre-fix live run

- run: `20260719T061543Z_0b7a1dfb71bb_full_planphase2_s23`
- Modal app: `ap-PRt7GaXxKXdNQVSxINuoWT`
- source commit: `0b7a1dfb71bb...`, clean tree
- warm-start: corrected grammar-SFT `iter_0000009`
- hardware: four A10 GPUs
- elapsed: 346.75 seconds
- rollouts: one update, eight train-only ordered-plan tasks
- deterministic rollout/training: enabled, rollout seed 42, training seed 23
- actor/critic LR: `2e-6` / `3e-6`
- KL coefficient: zero

The structural E2E audit passed: all eight logical rollouts compacted, all 36
trainable siblings shared their logical reward, independently recomputed
advantages/returns agreed within `1.14e-6`, both critic updates ran, and both
role checkpoints were written. This validates wiring, not learning quality.

## Failing value invariant

All eight logical task rewards were zero. A neutral newly created critic should
therefore produce zero values, returns, advantages, critic loss, and policy
gradient before it has observed any positive target. Instead the random scalar
head produced:

| metric | observed |
| --- | ---: |
| mean value | 0.974679 |
| mean return | 0.582646 |
| mean advantage | -0.392033 |
| boundary gap mean / max | 2.95550 / 11.625 |
| explained variance | -1.54668 |
| critic loss update 1 / 2 | 9.60961 / 8.81245 |
| critic gradient update 1 / 2 | 785.256 / 705.310 |
| actor policy loss | 0.238623 |
| actor gradient | 47.7997 |

The readable trace confirms that the zero reward is genuine rather than an
aggregation error. The 14 sampled summaries mainly retained record counts,
distractors, repeated milestones, or incomplete plan state, so all final
answers failed exact match.

## Fix

Commit `6ac64c6` adds `compactionrl_zero_init_critic_head` to the critic role and
patches pinned slime's existing missing-head reinitialization helper. The helper
still keeps upstream `N(0, init_method_std)` behavior unless the integration
explicitly opts in. It is only called when checkpoint metadata lacks a
shape-compatible critic output layer, so a normal actor/critic resume preserves
its learned scalar head.

The same commit also adds an `experiment-run-only` Modal mode for a deliberate
zero-gradient safety test and fixes trace export so `--run-dir` selects the
requested immutable run instead of implicitly using the latest run.

Local gates after the fix:

- critic patch applies cleanly to slime commit
  `fb42ae456fac8166afb604f13b30d22bb3c75053`;
- pinned-slime sample/runtime compatibility probe passes;
- 93 local tests pass;
- Python sources compile and `git diff --check` passes.

## Scale gate

Replay the same update-0 task stream from the same SFT checkpoint. Because the
batch has exactly zero reward, require values, returns, advantages, both critic
losses/gradients, and actor policy gradient to be numerically zero. Only after
this invariant passes should phase 2 advance to the 12-rollout pilot with four
critic-only warm-up rollouts.

Lightweight evidence is saved under
`results/modal/phase2_warmstart_smoke_20260719/pre_zero_init/`.
