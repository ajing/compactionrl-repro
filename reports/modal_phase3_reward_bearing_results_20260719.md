# Phase-3 reward-bearing CompactRL result

## Result

The batch-24 raw-reward gate solves the phase-2 starvation failure and produces
large fresh-dev gains, but the preregistered confirmatory protocol does **not**
open locked test. Seed 41 passes every training and dev gate. Seed 53 improves
ordered-plan exact match from `22/60` to `41/60`, but misses the summary
invention guardrail: the fraction of summary segments containing an invented
plan token rises by `6.45` percentage points, above the preregistered `5`-point
maximum.

The locked `synthetic_phase3` test split remains unread by Modal evaluation.
The preregistered seed-67 diagnostic subsequently passes every per-seed gate,
but it cannot retroactively change the first-two-seed confirmatory decision.
The result is therefore stronger than a failed learning experiment and weaker
than an opened-test confirmation: capability improves on all three dev runs,
while the summary-quality guardrail passes on two of three.

## Frozen protocol and data

The protocol, seed order, data hashes, and gates were committed at `0f13c7e`
before phase-3 training. All runs use:

- fresh train-only `phase3` ordered-plan IDs;
- Qwen2.5-0.5B-Instruct grammar-SFT iteration 9 as the shared actor;
- 20 rollout batches of 24 tasks;
- 12 critic-only batches followed by eight actor-eligible batches;
- actor / critic LR `1e-6 / 3e-6`, two critic steps per batch, KL zero;
- an actor step only when the current batch contains positive raw verifier
  reward; and
- deterministic SGLang request seeds and deterministic Megatron mode on four
  A10 GPUs.

The 60 ordered-plan dev tasks are identical across evaluations. Their filtered
task-order SHA256 is
`7b55ab9bf475835633e75b886fd5eddebcc034df8bdfcdedb0b2e6f899521bff`;
the complete phase-3 dev source SHA256 is
`b41ee653824acb5534d764cd296f8a55a3ba35fb78283a7e3628f200dea2517f`.

## Training evidence

| seed | warm-up positives | actor-phase positives by batch | reward-bearing actor batches | actor / critic updates | final independent audit |
| ---: | ---: | --- | ---: | ---: | --- |
| 41 | 16 | `0,2,0,0,1,0,2,1` | 4/8 | 4 / 40 | pass; GAE error `3.23e-7` |
| 53 | 13 | `1,3,1,1,5,2,0,1` | 7/8 | 7 / 40 | pass; GAE error `1.14e-6` |
| 67 diagnostic | 11 | `0,1,2,1,1,0,1,2` | 6/8 | 6 / 40 | pass; GAE error `3.01e-7` |

All three runs therefore pass all five preregistered training gates. The
actor gate is active rather than a no-op: it skips zero-positive actor batches,
continues both critic updates, and updates the actor on every reward-bearing
actor-phase batch. Value diagnostics stay bounded, and the remote audits
recompute cross-trajectory GAE and returns from saved rollout/train artifacts.
The diagnostic seed's actor gradient peaks at `1.70`, critic gradient at
`13.82`, and value clip fraction remains zero. Its 20-batch run completes in
`1618.3` seconds from clean source commit `9811c08`.

## Fresh dev result

| metric | frozen SFT | seed 41 | seed 53 | seed 67 diagnostic |
| --- | ---: | ---: | ---: | ---: |
| exact match | 22/60 (36.67%) | 31/60 (51.67%) | 41/60 (68.33%) | 36/60 (60.00%) |
| paired improved / regressed vs SFT | -- | 12 / 3 | 23 / 4 | 19 / 5 |
| exact McNemar p | -- | 0.03516 | 0.000311 | 0.006611 |
| summary micro milestone recall | 48.37% | 67.07% | 74.80% | 79.27% |
| all-seen summary preservation | 43.01% | 60.22% | 69.89% | 70.97% |
| summaries with invented plan token | 3.23% | 3.23% | 9.68% | 6.45% |
| summaries with repeated plan token | 9.68% | 25.81% | 53.76% | 48.39% |
| mean evaluation summary tokens | 76.18 | 79.02 | 98.80 | 73.78 |
| invalid command / truncation / early submit | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The exact-match and recall effects are not marginal. Seeds 41, 53, and 67 gain
15.0, 31.7, and 23.3 points on the same deterministic task set. Seed 67 passes
all 12 checks: recall increases by `0.308943` and invention incidence by only
`0.032258`. The failure is narrower: seed 53's invention incidence increases
by `0.064516`, so its machine gate report fails exactly one of 12 checks.
Repetition and summary length were reported as diagnostics rather than
preregistered rejection gates; the large repetition increases in every actor
remain important evidence of policy drift.

## Interpretation

The larger rollout batch did what it was designed to do. Under the frozen
actor estimate, batch 24 made reward-bearing actor updates likely; empirically,
all three seeds clear the minimum and avoid phase 2's all-zero actor phase. The
shared terminal verifier plus cross-trajectory value function then
assigns useful credit to summaries: milestone recall and terminal execution
accuracy rise together on every seed.

The same objective does not directly require a summary to be concise or
non-inventive. A terminally successful trajectory can contain repeated or
occasionally invented summary tokens, and its summary segment still receives
positive long-horizon advantage. The seed-53 result is therefore evidence for
the CompactRL credit-assignment mechanism and evidence against treating sparse
task reward alone as a sufficient summary-quality constraint.

This does not point to changing the scalar critic target after observing dev.
The reproduction value path remains the report-local return/GAE target with a
zero-initialized missing warm-start head and two critic updates per rollout.
A future engineering phase should preregister a separate stability control,
such as reference KL or a summary-local cost/constraint, on a new data
namespace. That control is outside the report-faithful CompactRL core and must
not be tuned against the still-locked phase-3 test.

## Reproducible decision artifacts

- `configs/phase3_reward_bearing.json`: immutable machine protocol
- `results/modal/phase3_preregistered_20260719/seed41_gate.json`: 12/12 pass
- `results/modal/phase3_preregistered_20260719/seed53_gate.json`: one failed
  invention check
- `results/modal/phase3_preregistered_20260719/seed67_gate.json`: diagnostic
  12/12 pass
- `scripts/audit_phase3_gate.py`: executable gate calculation
- `results/modal/phase3_preregistered_20260719/*_dev`: evaluation manifests,
  task rows, readable traces, summary analyses, and paired comparisons

The gate auditor is covered by pass, invention-failure, and final-skip/GAE
separation tests. The repository test suite passes 115 tests after it is added.
