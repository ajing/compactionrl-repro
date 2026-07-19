# Modal ordered-plan phase-2 pilot

## Outcome

The first multi-update CompactRL phase-2 run is structurally and numerically
healthy, receives real sparse reward, and changes held-out behavior in both
directions. It does not improve the primary held-out metric: the selected SFT
baseline scores 8/20 and the update-12 actor scores 7/20. The result is a valid
algorithm/runtime demonstration, not a capability win.

The trace identifies a concrete settings problem. The configured four critic
warm-up batches all happened to contain zero reward, so the zero-initialized
critic was still exactly neutral when the first actor update saw one positive
task. Eight actor updates at `2e-6` then lengthened summaries and often turned
complete milestone memories into repeated `prepare-*` tokens. The next run uses
12 critic-only batches, which this deterministic stream shows contain seven
positive tasks, and lowers actor LR to `1e-6`.

## Training run

- run: `20260719T064438Z_68e71895c8db_full_planphase2_s23`
- Modal app: `ap-1xHYbKYCnz7THYNs6ZI76A`
- source commit: `68e71895c8db...`, clean tree
- warm-start: corrected grammar-SFT `iter_0000009`
- hardware: four A10 GPUs
- elapsed: 1006.16 seconds
- rollouts/tasks: 12 / 96 train-only ordered-plan tasks
- critic-only batches: 4
- actor/critic updates: 8 / 24
- actor/critic LR: `2e-6` / `3e-6`
- deterministic rollout/training: enabled, rollout seed 42, training seed 23
- KL coefficient: zero

The first four batches contain no positive tasks. Because of the neutral head
fix, all eight corresponding critic optimizer steps have exactly zero loss and
gradient, and the actor remains unchanged. The joint phase then observes seven
positive logical rollouts:

| update | positive / 8 |
| ---: | ---: |
| 4 | 1 |
| 5 | 1 |
| 6 | 0 |
| 7 | 1 |
| 8 | 0 |
| 9 | 2 |
| 10 | 0 |
| 11 | 2 |

Across the joint phase, mean task exact match is 10.94% (7/64). Actor gradient
norm is at most `2.625`; critic gradient norm is at most `16.133`; value clip
fraction is always zero. Mean joint critic loss is `0.01737`. Boundary value
gap mean rises from `0.000527` on the first joint batch to `0.02663` on the
last, while the last positive batch has explained variance `0.0497`.

The final E2E audit passes every gate. It observes 24/24 critic updates,
nonzero finite actor/critic gradients, deterministic request seeds, complete
execution-summary-execution paths, trainable summary tokens, masked environment
observations, actor and critic checkpoints, and independent cross-trajectory
GAE agreement within `6.47e-7`.

## Held-out comparison

The final actor `iter_0000011` was evaluated at temperature zero on the exact
same 20 ordered-plan dev tasks and compacted profile as the frozen baseline:

| metric | SFT baseline | phase-2 update 12 | delta |
| --- | ---: | ---: | ---: |
| exact match | 8/20 (40%) | 7/20 (35%) | -1 / -5 pp |
| invalid command rate | 0 | 0 | 0 |
| truncated-task rate | 0 | 0 | 0 |
| mean compactions | 1.55 | 1.55 | 0 |
| mean summary tokens | 80.65 | 109.15 | +28.50 |

Paired outcomes are three improvements, four regressions, four
unchanged-correct, and nine unchanged-incorrect; exact McNemar two-sided
`p=1.0`. This is neither a statistically nor practically positive result.

The three newly solved tasks are `sim-dev-00020`, `00041`, and `00044`. The
four regressions are `00017`, `00023`, `00032`, and `00035`. In the frozen
baseline, every regressed task has a summary containing all three exact
milestones. After RL, each instead repeats the first `prepare-*` milestone or
extends a sequence of invented `prepare-*` values. This matches the observed
28.5-token increase and points to high-variance summary-policy drift rather
than an execution grammar failure.

The reusable `scripts/analyze_summary_quality.py` audit quantifies the trace
shift across the same 31 summary segments:

| summary metric | SFT baseline | phase-2 update 12 |
| --- | ---: | ---: |
| trace response tokens | 52.03 | 70.42 |
| micro milestone recall | 56.10% | 54.88% |
| all-seen milestones preserved | 45.16% | 32.26% |
| invented plan-token summaries | 6.45% | 45.16% |
| repeated plan-token summaries | 22.58% | 45.16% |
| summaries containing a `next` line | 3.23% | 38.71% |

For incorrect update-12 tasks, no summary preserves all milestones seen so far,
and 52.38% contain invented plan tokens. Exact task reward alone therefore
permits substantial summary-format drift at this short, high-variance horizon;
these diagnostics should accompany accuracy in every follow-up.

## Decision

Do not scale this exact setting. Run a controlled 20-rollout pilot from the
same SFT checkpoint with 12 critic-only batches and eight actor batches. The
follow-up must measure whether those 12 frozen-actor batches contain reward
rather than infer it from this run: this pilot changed its actor after update 3,
so its later on-policy reward sequence cannot predict a frozen-actor replay.
Keep critic LR `3e-6`, lower actor LR to `1e-6`, keep KL zero, and repeat the
same dev20 evaluation. A capability claim still requires net held-out
improvement and replication across seeds.

The completed follow-up observes three warm-up positives and reaches 16/20 on
the same dev20 profile. See the
[reward-effective warm-up report](modal_phase2_reward_effective_warmup_20260719.md).

Lightweight evidence is under `results/modal/phase2_pilot_20260719/`.
