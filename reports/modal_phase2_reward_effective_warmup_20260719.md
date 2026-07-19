# Modal phase-2 reward-effective critic warm-up

> Follow-up: the independent-seed and fresh locked-test gates requested by this
> report subsequently passed. See
> [`modal_phase2_replication_locked_test_20260719.md`](modal_phase2_replication_locked_test_20260719.md).

## Outcome

The controlled 20-rollout CompactRL recipe is the first run in this repository
to improve the long-horizon compacted task after live actor/critic training.
The selected SFT checkpoint scores 8/20 on the fixed ordered-plan dev20 set;
the final phase-2 actor scores 16/20 under the identical deterministic
evaluation profile. Paired outcomes are nine improvements and one regression
with exact two-sided McNemar `p=0.021484375`.

The result also reverses the summary-policy degeneration seen in the first
phase-2 pilot. Across the same 31 summary decisions, milestone recall rises to
93.90%, all observed milestones are preserved in 87.10% of summaries, and no
summary invents a plan token. The final summaries are shorter than both the SFT
baseline and the failed pilot.

This is strong single-seed reproduction evidence, not yet a general capability
claim. The same dev20 set informed the recipe change, so its paired p-value is
descriptive rather than a confirmatory test. The recipe also changes two
factors together: it gives the critic 12 frozen-actor batches and halves actor
LR. At the time of this run, replication across rollout/training seeds and a
fresh locked test split was the next scale gate; the follow-up linked above now
records that result.

## Training run

- run: `20260719T071005Z_23cd0ac8ad22_full_planphase2_s23`
- Modal app: `ap-D40v1jvb72x7MwfCSv3k7u`
- source commit: `23cd0ac8ad22...`, clean tree
- warm-start: corrected grammar-SFT `iter_0000009`
- hardware: four A10 GPUs
- elapsed: 1359.17 seconds
- rollouts/tasks: 20 / 160 train-only ordered-plan tasks
- critic-only batches: 12
- actor/critic optimizer updates: 8 / 40
- actor/critic LR: `1e-6` / `3e-6`
- deterministic rollout/training: enabled, rollout seed 42, training seed 23
- KL coefficient: zero

The measured positive-task counts are:

| update | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| critic-only positives / 8 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |

| update | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint positives / 8 | 1 | 1 | 1 | 0 | 1 | 2 | 1 | 0 |

Thus the critic sees three positive tasks while the actor is frozen, and the
joint phase sees seven positives. The earlier expectation that the first 12
batches would reproduce seven positives from the prior pilot was invalid: that
pilot changed its actor after update 3, so only the first four on-policy
batches are comparable. The table above is the actual frozen-actor stream.

## Value-function behavior

Zero initialization keeps the first four all-zero-reward batches exactly
neutral: the first eight critic optimizer steps have zero loss and zero
gradient. The first positive batch at update 4 then gives two finite critic
steps with losses `0.02494` and `0.02478` and gradients `11.47` and `11.14`.
By the end of warm-up, the final two critic steps have losses `5.03e-5` and
`3.65e-5` and gradients `1.01` and `0.59`.

Across all 40 critic steps, warm-up mean value loss is `0.00709`, joint mean
value loss is `0.03240`, maximum critic gradient is `24.07`, and value clip
fraction is always zero. Across the eight joint batches:

- mean value / return / advantage: `0.01026 / 0.06405 / 0.05379`
- mean boundary value gap mean / max: `0.00782 / 0.01878`
- mean explained variance: `0.05690`
- final explained variance: `0.13600`

The zero-reward joint batches show the baseline doing useful work. At update
15, value `0.00592` and return `0.00366` yield advantage `-0.00226` and actor
gradient only `0.054`. At update 19, value `0.03086` and return `0.01611` yield
advantage `-0.01476` and actor gradient `0.254`. Positive batches instead
produce actor gradients between roughly `1.7` and `3.4`. The critic therefore
suppresses policy movement on unrewarded batches without drowning the sparse
positive signal.

Actor gradient norm averages `1.969` and peaks at `3.440`; actor clip fraction,
PPO KL, and configured KL loss remain zero. The final E2E audit passes every
gate: 40/40 critic optimizer steps, eight complete compact trajectories,
trainable summary tokens, masked environment observations, deterministic
request seeds, actor/critic checkpoints, finite gradients, and independent
cross-trajectory GAE agreement within `3.49e-8`.

## Held-out comparison

The final actor `iter_0000019` was evaluated at temperature zero on the exact
same 20 ordered-plan dev tasks and compacted `1024 x 4` profile as the frozen
baseline and first pilot.

| metric | SFT baseline | first pilot | reward-effective warm-up |
| --- | ---: | ---: | ---: |
| exact match | 8/20 (40%) | 7/20 (35%) | 16/20 (80%) |
| accuracy conditioned on compaction | 40% | 35% | 80% |
| mean compactions | 1.55 | 1.55 | 1.55 |
| mean summary tokens | 80.65 | 109.15 | 65.65 |
| invalid / truncated / early-submit rate | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Against the baseline, nine tasks improve, one regresses, seven remain correct,
and three remain incorrect. The improved task IDs are `00005`, `00011`,
`00014`, `00020`, `00026`, `00041`, `00044`, `00047`, and `00059`; the only
regression is `00038`.

## Summary-policy audit

The reusable trace audit measures the same 31 compaction summaries in all
three checkpoints:

| summary metric | SFT baseline | first pilot | reward-effective warm-up |
| --- | ---: | ---: | ---: |
| trace response tokens | 52.03 | 70.42 | 42.35 |
| micro milestone recall | 56.10% | 54.88% | 93.90% |
| all-seen milestones preserved | 45.16% | 32.26% | 87.10% |
| invented plan-token summaries | 6.45% | 45.16% | 0% |
| repeated plan-token summaries | 22.58% | 45.16% | 12.90% |
| summaries containing a `next` line | 3.23% | 38.71% | 6.45% |

For the 16 correct tasks, all 23 summary decisions have 100% milestone recall,
100% all-seen preservation, zero invented tokens, and zero repeated plan
tokens. The four incorrect tasks contain the remaining failure modes, so the
summary audit aligns with terminal exact match rather than contradicting it.

## Decision

The algorithm and pinned-slime integration now have a positive long-horizon
demonstration. Preserve this recipe as the first passing phase-2 reference:
zero-initialized missing critic head, 12 critic-only batches, eight actor
batches, actor LR `1e-6`, critic LR `3e-6`, and KL zero.

Do not yet increase actor updates or learning rate. First repeat the exact
recipe with independent training and rollout seeds. If it remains positive,
evaluate both checkpoints once on a fresh locked ordered-plan test split and
then expand task count/model size. Lightweight run, evaluation, paired, and
trace evidence is under
`results/modal/phase2_reward_effective_warmup_20260719/`.
