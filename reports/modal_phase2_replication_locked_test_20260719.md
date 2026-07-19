# Modal phase-2 replication and locked test

> **Subsequent result (2026-07-19):** this report records the two initially
> positive seeds and their valid locked-test measurements. A third identical
> hyperparameter run (seed 37) later regressed to `6/20` on dev and `2/20` on
> ordered-plan test, so the fixed recipe is not training-seed robust and the
> population-level interpretation is withdrawn. See the
> [seed-sensitivity and reward-gate report](modal_phase2_seed_sensitivity_reward_gate_20260719.md)
> for the current conclusion and the safe no-op counterfactual.

## Outcome

The reward-effective CompactRL recipe now passes both gates that were left open
by the first positive run:

1. an independent training/rollout-seed replication improves the same dev20
   profile from `8/20` to `15/20`; and
2. both independently trained actors improve a fresh, pre-existing locked
   test20 split, from the SFT baseline's `6/20` to `16/20` and `13/20`.

The test improvements are paired at the task level. Seed 23 improves ten tasks
and regresses none (exact two-sided McNemar `p=0.001953125`). Seed 29 improves
eight and regresses one (`p=0.0390625`). All 20 tasks compact in every arm;
mean compactions, invalid-command rate, early-submit rate, and truncation rate
are matched. The improvement therefore cannot be explained by one arm avoiding
the long-horizon path.

Readable test traces agree with the terminal result. Summary milestone recall
is `32.14%` for the SFT baseline, `95.24%` for seed 23, and `89.29%` for seed
29. For terminally correct tasks in both RL runs, summary recall and all-seen
preservation are `100%`, with zero invented or repeated plan tokens.

This is a replicated small-model synthetic long-horizon result through the
public slime training stack. It is not a reproduction of GLM-5.2 scale or a
claim about SWE-bench/Terminal-Bench. The statistical tests cover only 20
locked tasks and two RL training seeds. The two seed-specific paired tests are
reported without a family-wise multiplicity claim: seed 29's nominal
`p=0.0391` would not pass a two-test Bonferroni threshold of `0.025`. The
primary evidence is the preselected seed-23 locked-test improvement plus the
same-direction independent-seed replication, not a population-level estimate
over training seeds.

## Locked protocol

The recipe was chosen on dev before opening test. The locked evaluations then
used the existing `data/synthetic/test.jsonl` exactly once, with no subsequent
training or selection:

- local test-file SHA256:
  `c6b3c09bb4827e06e346c6deaece71575e947332518604a7843abbb55233c32b`
- filtered held-out payload SHA256 recorded by every eval manifest:
  `db16533bf53bd491f9885771210c2ea2b67966ecbe2c8289b8b07361ff5cd007`
- 20 ordered-plan tasks, identical task IDs and ordering in all arms
- compacted profile: peak context `1024`, at most four context windows
- fixed fake-value plan example; no task value is leaked
- deterministic evaluation, temperature `0`, top-p `1`, rollout seed `42`
- source commit `d038fa5148c3...`, clean source tree
- pinned slime `fb42ae456fac...`, Megatron `1dcf0dafa884...`

The baseline is corrected grammar-SFT iteration 9. Summary generation was never
included in its supervised targets. Both RL actors start from that same actor
checkpoint and use the same zero-initialized missing critic-head contract.

## Independent-seed training replication

The second phase-2 run changes only the training and on-policy rollout seeds:

- run: `20260719T074952Z_6b0ef0db9bb3_full_planphase2_s29`
- Modal app: `ap-hhf0R4GqhhuETF1f9z2gE6`
- source commit: `6b0ef0db9bb3...`, clean tree
- hardware: four NVIDIA A10 GPUs
- elapsed: `1356.66` seconds
- warm-start: grammar-SFT `iter_0000009`
- training/rollout seeds: `29 / 43`
- 20 rollout batches, 8 logical tasks per batch
- first 12 batches: critic-only; final 8: actor plus critic
- actor/critic optimizer updates: `8 / 40`
- actor/critic learning rates: `1e-6 / 3e-6`
- KL coefficient: `0`
- deterministic rollout and deterministic training: enabled

Positive tasks per eight-task batch are:

| update | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| critic-only positives | 0 | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 1 | 1 | 0 | 0 |

| update | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| joint positives | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 3 |

The run therefore observes five positive tasks before enabling the actor and
six during joint training, for `11/160` total. This independently reproduces
the intended reward-effective warm-up condition; it does not assume that two
on-policy streams remain identical after either actor changes.

## Replicated value-function behavior

The second seed confirms the corrected critic behavior rather than merely the
terminal score:

- the first two all-zero batches produce four exactly zero critic losses and
  gradients;
- critic-only mean value loss is `0.01380`, maximum gradient `14.48`;
- joint mean value loss is `0.02200`, maximum gradient `36.99`;
- all 40 configured critic steps complete and value clip fraction stays zero;
- actor mean/max gradient is `0.957 / 2.982`, with actor clip fraction zero;
- mean joint value/return/advantage is
  `0.00553 / 0.05136 / 0.04583`;
- mean/max boundary-value gap aggregates are `0.00495 / 0.01763`;
- the final positive batch has value `0.01279`, return `0.20249`, advantage
  `0.18969`, and explained variance `0.1093`.

Mean explained variance across all joint batches is negative because several
zero-reward, near-constant-return batches make the variance denominator
numerically uninformative. Positive-batch diagnostics and boundary gaps remain
finite and bounded, so this aggregate is recorded rather than used as a gate.

The final E2E audit passes every check: 40/40 critic optimizer updates, eight
complete compact trajectories, 144 unique deterministic request seeds,
trainable summary segments, masked execution observations, role-specific
checkpoints, finite actor/critic gradients, and independent cross-trajectory
GAE/return parity within `5.63e-7`. The checkpoint inventory contains 70 files.

## Dev replication

The independent actor is evaluated under the same deterministic dev20 profile
used for the first run:

| metric | SFT baseline | RL seed 23 | RL seed 29 |
| --- | ---: | ---: | ---: |
| exact match | 8/20 (40%) | 16/20 (80%) | 15/20 (75%) |
| paired improved / regressed vs baseline | - | 9 / 1 | 8 / 1 |
| exact McNemar p vs baseline | - | 0.02148 | 0.03906 |
| mean compactions | 1.55 | 1.55 | 1.55 |
| mean summary tokens | 80.65 | 65.65 | 65.90 |
| invalid / truncated / early-submit | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Seed 29 has 31 summary decisions with `92.68%` micro milestone recall,
`83.87%` all-seen preservation, zero invented plan tokens, and no `next` line.
Its correct-task summaries have `100%` milestone recall and all-seen
preservation with zero invented or repeated plan tokens. Because dev informed
the recipe, these p-values remain descriptive; the locked test below is the
confirmatory gate.

## Locked-test result

| metric | SFT baseline | RL seed 23 | RL seed 29 |
| --- | ---: | ---: | ---: |
| exact match | 6/20 (30%) | 16/20 (80%) | 13/20 (65%) |
| accuracy conditioned on compaction | 30% | 80% | 65% |
| paired improved / regressed | - | 10 / 0 | 8 / 1 |
| unchanged correct / incorrect | - | 6 / 4 | 5 / 6 |
| exact McNemar p | - | 0.001953 | 0.039063 |
| mean compactions | 1.60 | 1.60 | 1.60 |
| mean summary tokens | 72.00 | 65.20 | 70.05 |
| invalid / truncated / early-submit | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Seed 23 preserves every task solved by the baseline and additionally solves
ten. Seed 29 loses only `sim-test-00023-ordered_plan` while gaining eight. The
two RL checkpoints disagree on three net successes, which is meaningful
training-seed variance but does not change the direction versus baseline.

## Locked-test summary mechanism

| summary metric | SFT baseline | RL seed 23 | RL seed 29 |
| --- | ---: | ---: | ---: |
| summary decisions | 32 | 32 | 32 |
| mean response tokens | 45.00 | 40.75 | 43.78 |
| micro milestone recall | 32.14% | 95.24% | 89.29% |
| all-seen milestones preserved | 28.13% | 87.50% | 78.13% |
| invented plan-token summaries | 6.25% | 0% | 3.13% |
| repeated plan-token summaries | 6.25% | 12.50% | 21.88% |
| starts with / contains `next` | 0% / 0% | 0% / 0% | 0% / 0% |

Conditioned on a correct terminal answer, both RL checkpoints have `100%`
summary milestone recall, `100%` all-seen preservation, zero invented tokens,
and zero repeated tokens. Their remaining repetition/invention occurs only on
failed tasks. This alignment supports the intended causal story: RL improves
the compact memory action used by later execution, rather than exploiting a
termination or formatting shortcut.

## Full test60 side-effect audit

After the ordered-plan result was fixed, all three checkpoints were also run on
the complete existing test60 mixture. This is a post-result side-effect audit,
not a second model-selection set.

| task type | SFT baseline | RL seed 23 | RL seed 29 |
| --- | ---: | ---: | ---: |
| early fact | 9/20 (45%) | 6/20 (30%) | 11/20 (55%) |
| latest update | 19/20 (95%) | 17/20 (85%) | 16/20 (80%) |
| ordered plan | 6/20 (30%) | 16/20 (80%) | 13/20 (65%) |
| **all tasks** | **34/60 (56.7%)** | **39/60 (65.0%)** | **40/60 (66.7%)** |

Seed 23 has 13 paired improvements and eight regressions overall
(`p=0.3833`); seed 29 has 14 improvements and eight regressions (`p=0.2863`).
The total-score gains are therefore not statistically resolved. The task-type
composition is more informative:

- seed 23 ordered-plan is `+10/-0`, but early-fact is `+2/-5` and
  latest-update is `+1/-3`;
- seed 29 ordered-plan is `+8/-1`, early-fact is `+5/-3`, and latest-update is
  `+1/-4`.

Neither non-target regression is significant by itself on these small slices,
but latest-update declines directionally in both seeds. Mean summary length
also grows on the mixed distribution, from `64.15` baseline tokens to `76.13`
and `91.58`; this differs from the shorter ordered-plan summaries and shows
that the learned summary style is task-distribution dependent. Invalid,
early-submit, and truncation rates remain zero in every arm.

This audit narrows the claim: the recipe reproducibly learns its targeted
ordered-plan compact state, but the eight actor updates are not a universal
Pareto improvement. A production integration should mix task types during RL,
track per-type guardrails, and stop or regularize against non-target
regressions rather than selecting only on the aggregate reward.

## Historical decision and remaining limits

The two-run result originally passed the then-defined small-model gate. After
the seed-37 failure, preserve this phase-2 recipe for exact reproduction only;
do not treat it as the robust repository default. Its measured settings were:

- zero-initialize only a missing scalar critic head;
- freeze the actor for 12 reward-effective batches;
- use two critic updates per batch;
- then run eight joint batches at actor LR `1e-6`, critic LR `3e-6`, KL `0`;
- keep deterministic request sampling and deterministic slime training enabled;
- evaluate a saved actor checkpoint on an untouched split with identical
  compaction settings.

The additional seed has now been run and failed. The next scientifically useful
experiment is not more tuning on test20; it requires a new versioned dev/test
set and a reward-bearing actor schedule, followed by multiple training seeds.
The present evidence does not establish
GLM-5.2-scale sample efficiency, transfer to arbitrary summary prompts, or
performance outside the versioned ordered-plan environment. The mixed test60
audit additionally makes non-target retention a required guardrail for that
scale-up.

Lightweight run, audit, dev, test, paired-comparison, and readable-trace
artifacts are committed under:

- `results/modal/phase2_reward_effective_warmup_20260719/`
- `results/modal/phase2_seed29_replication_20260719/`
- `results/modal/phase2_locked_test_20260719/`
- `results/modal/phase2_full_test60_20260719/`
- `results/modal/phase2_seed37_replication_20260719/`
- `results/modal/phase2_seed37_reward_gate_20260719/`
