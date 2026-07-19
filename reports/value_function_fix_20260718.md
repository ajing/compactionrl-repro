# CompactRL value-function fix — 2026-07-18

## Outcome

The reproduction now has a clean separation between policy and value learning
at compacted summary segments, uses the paper-reported `2 critic : 1 actor`
update ratio, and exposes a compaction-aware stitched-bootstrap target as an
explicit ablation. The default remains the paper-compatible reported-local
estimator.

## What changed

1. A summary-loss-masked rollout still returns the sampled summary sibling.
   Its actor mask is all zero, while its critic mask covers all sampled summary
   tokens. It remains part of `N_after`, so the ablation changes only direct
   summary policy loss.
2. A pinned-slime patch preserves the custom advantage hook on the critic role.
   Previously public slime cleared `custom_advantage_function_path` for the
   critic, so actor and critic could use different return targets.
3. The same patch performs two sequential critic optimizer updates for every
   actor update. The launcher default still provides 50 critic-only warm-up
   rollouts for a paper-scale run.
4. The adapter records mean/max value discontinuity at compaction boundaries,
   a value explained-variance diagnostic, and the critic-enabled token counts.
5. `reported_local` remains the reproduction mode. `stitched_bootstrap` places
   terminal task reward once, bootstraps across segment boundaries, and uses
   tokenwise segment lambdas. It is labeled experimental rather than reported.
6. An SFT actor checkpoint has no shape-compatible scalar critic head. The
   CompactRL warm-start role now initializes only that missing head to zero,
   giving `V(s)=0` before reward evidence while leaving learned resume heads
   untouched.

## Verification

Local verification:

- 55 dependency-free tests passed.
- The critic patch applies cleanly to slime commit
  `fb42ae456fac8166afb604f13b30d22bb3c75053` and both patched files compile.
- Pinned-slime source/sample compatibility passed.

Official slime image CPU/Torch smoke:

- actor summary mask: `[0, 0]`
- critic summary mask: `[1, 1]`
- critic whole-rollout denominator: `[6, 6, 6]`
- reported-local and stitched-bootstrap targets both executed.

Bounded Modal 4×A10 run:

- run id: `20260718T162835Z_98769ceffc76_summary_loss_masked_s17`
- arm: `summary_loss_masked`
- elapsed: 353.10 seconds
- 8 logical rollouts, 6 with live compaction
- 11 sampled summary segments with actor loss disabled
- 30 trainable/value-bearing samples
- 3 positive-reward sibling samples; mean sibling reward `0.1`
- independent advantage/return parity max error: `5.36e-6`
- actor gradient norm: `38.34`
- critic update 1: value loss `6.4666`, gradient norm `1221.14`
- critic update 2: value loss `5.7646`, gradient norm `1098.99`
- all 12 E2E gates passed, including observed `2/2` critic updates.

The saved audit is `results/modal/value_fix_e2e_audit.json`.

A later same-trajectory phase-2 safety replay isolates the warm-start head
initializer. On an all-zero-reward batch the previous random head produced
mean value `0.9747`, critic gradients up to `785.3`, and actor gradient `47.8`.
The zero-head replay produces exact-zero values, returns, advantages, both
critic losses/gradients, and actor gradient. The 19-check audit and comparison
are documented in `reports/modal_phase2_warmstart_smoke_20260719.md`.

## Evidence boundary

This run proves the corrected masks, targets, optimizer wiring, numerical GAE
parity, and nonzero real gradients in the official slime stack. It does not
prove long-horizon capability improvement: it is one update on Qwen2.5-0.5B.

The run mounted the dirty working tree but its older manifest only recorded the
HEAD commit (`98769ce...`), so that commit alone is not an immutable identifier
for the mounted fix. Subsequent Modal runs now record a SHA-256 over every
mounted source/config/test file plus the git dirty flag. A scale comparison
should use that stronger identity and should not cite this one-update run as a
benchmark result.

## Next experiment

Use at least 51 rollouts so the default 50 critic-only warm-up steps are
followed by an actor update. For a meaningful comparison, use identical task
order and seeds for:

1. `full` / `reported_local`
2. `summary_loss_masked` / `reported_local`
3. `stitched_bootstrap`

Primary value diagnostics are boundary value gap, explained variance, value
loss/clip fraction, advantage variance by segment kind, and held-out
`early_fact` exact match. Capability claims should require multiple seeds.
