# CompactRL value-function scale comparison

Date: 2026-07-18  
Model: `Qwen/Qwen2.5-0.5B-Instruct`  
Framework: slime at `fb42ae456fac8166afb604f13b30d22bb3c75053`  
Reproduction source: clean commit `e439f4b6683e7c42d79d281a316bc4481e5dfb31`

## Outcome

The corrected CompactRL actor/critic path works end to end at 4xA10 scale. All three arms completed 60 rollout updates, 120 sequential critic optimizer steps, 10 actor optimizer steps, final checkpoints, numerical target audits, and long-horizon compaction-path audits.

The value-function fix is successful: critic loss fell by two to three orders of magnitude in every arm, summary segments remained value-bearing even when their actor loss was masked, actor and critic gradients were finite and nonzero, and recomputed cross-trajectory targets matched the live train artifacts within `4.4e-7` or better.

This experiment does **not** yet demonstrate a clear capability gain. The on-policy exact-match rate after only 10 actor updates was `0.150` for full CompactRL, `0.100` for summary-loss-masked, and `0.125` for stitched bootstrap. These are 80 sampled trajectories per arm, not a held-out deterministic evaluation. The full arm is directionally best, but the evidence is too small and noisy for a statistical claim.

## Experiment design

Each arm used seed 17, the same synthetic long-horizon curriculum, rollout batch size 8, global batch size 8, one actor GPU, one critic GPU, two rollout GPUs, 50 critic-only warmup updates, and 10 joint actor/critic updates. The critic ran two sequential optimizer steps per rollout update.

| Arm | Summary actor loss | Value target | Duration | Completed GPU-hours |
|---|---:|---|---:|---:|
| `full` | on | reported-local cross-trajectory correction | 26.7 min | 1.78 |
| `summary_loss_masked` | off | same reported-local targets; summary critic mask remains on | 27.4 min | 1.83 |
| `stitched_bootstrap` | on | terminal reward once, GAE bootstrapped across segment boundaries | 34.4 min | 2.30 |

Completed runs consumed 5.90 GPU-hours in total. Earlier ephemeral masked/stitched attempts were interrupted by client lifecycle and are excluded; their incomplete run directories have no `status.json`.

## Audit results

| Metric | Full | Summary masked | Stitched bootstrap |
|---|---:|---:|---:|
| Process return code | 0 | 0 | 0 |
| Audit | pass | pass | pass |
| Critic updates observed / expected | 120 / 120 | 120 / 120 | 120 / 120 |
| Actor updates | 10 | 10 | 10 |
| First critic value loss | 7.4537 | 9.6673 | 11.7149 |
| Final critic value loss | 0.01488 | 0.02200 | 0.03245 |
| Final actor grad norm | 0.4243 | 4.0518 | 2.3125 |
| Final critic grad norm | 32.3812 | 67.1356 | 28.8038 |
| Max advantage parity error | 4.39e-7 | 1.95e-7 | 2.01e-7 |
| Compact logical rollouts in final audit | 8 / 8 | 6 / 8 | 8 / 8 |

Every final audit also observed an execution -> summary -> execution path, verified observation-token masking, found a post-update checkpoint, and reproduced the configured value target from saved tensors.

## Value-function behavior

| Metric over joint updates 50-59 | Full | Summary masked | Stitched bootstrap |
|---|---:|---:|---:|
| Mean critic value loss | 0.02849 | 0.04487 | 0.04471 |
| Last-10 mean critic value loss | 0.02928 | 0.07225 | 0.04600 |
| Mean boundary value gap | 0.16327 | 0.12392 | 0.11486 |
| Mean value explained variance | **0.14416** | 0.02101 | **-0.55094** |
| Mean sampled task reward | 0.11979 | 0.10431 | 0.11783 |

The important distinction is between fitting the target and explaining reward variation:

- All arms fit their training targets to low MSE.
- The full arm has the best mean explained variance and the best post-warmup exact match.
- Masking summary tokens only for the actor does not break critic training; the audit proves summaries still carry value targets. Its capability curve is worse, which directionally supports training summaries as policy actions.
- Stitched bootstrap reduces the average boundary value gap, but its mean explained variance is strongly negative. On this small sparse-reward run, a lower boundary gap did not translate into better calibrated values or better exact match. It should remain experimental rather than replace reported-local targets.

## Capability curve

| Arm | All 60 updates | Warmup updates 0-49 | Joint updates 50-59 | Joint minus warmup |
|---|---:|---:|---:|---:|
| Full | 0.1375 | 0.1350 | **0.1500** | +0.0150 |
| Summary masked | 0.1208 | 0.1250 | 0.1000 | -0.0250 |
| Stitched bootstrap | 0.1292 | 0.1300 | 0.1250 | -0.0050 |

This curve is useful as a runtime smoke signal, not as a final benchmark. Each point contains only eight on-policy samples; task composition and generated trajectory lengths vary by update. A held-out evaluation set was not run after every checkpoint.

## What is now fixed in the repository

1. Actor and critic masks are separate. The summary-loss-masked arm zeros summary actor tokens but reconstructs an all-ones summary value mask for the critic.
2. The critic uses the same CompactRL cross-segment target hook as the actor instead of silently falling back to slime's default local advantage path.
3. Two critic optimizer steps execute sequentially and are audited from the live log.
4. The default target remains the report-faithful reported-local correction. Stitched bootstrap is an explicit experimental config.
5. Boundary gap, value explained variance, value-mask sums, actor/critic gradients, source identity, and target parity are preserved in artifacts.
6. Modal runs can be launched through a deployed app with asynchronous calls, so client disconnects no longer terminate expensive GPU work.

## Recommended next experiment

Do not scale stitched bootstrap yet. Use the full reported-local arm as the baseline and add a held-out deterministic evaluator. A meaningful next gate is:

- 50 critic warmup updates plus at least 100 actor updates;
- three seeds;
- a fixed held-out split evaluated with temperature 0 every 10 actor updates;
- report early-fact and latest-update accuracy separately;
- require positive held-out delta over both the frozen base model and summary-loss-masked ablation;
- keep value explained variance, boundary gap, and critic loss as diagnostics rather than treating MSE alone as success.

The current result is therefore: **algorithm/integration verified, value training verified, long-horizon compaction path verified, capability improvement not yet established.**

## Evidence map

- `results/modal/scale_20260718/summary.json`: compact comparison and conclusion.
- `results/modal/scale_20260718/value_diagnostics.json`: parsed critic and joint-phase value metrics.
- `results/modal/scale_20260718/{arm}/run_manifest.json`: source, hardware, seed, and configuration identity.
- `results/modal/scale_20260718/{arm}/status.json`: process status and duration.
- `results/modal/scale_20260718/{arm}/e2e_audit_59.json`: final live-artifact audit.
- `results/modal/scale_20260718/{arm}/training_curve.json`: all 60 on-policy reward points.

Modal deployment: <https://modal.com/apps/ajing/main/deployed/compactionrl-slime-e2e>
