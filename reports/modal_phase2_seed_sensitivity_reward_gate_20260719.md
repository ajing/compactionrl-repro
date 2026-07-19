# Phase-2 seed sensitivity and reward-gated actor counterfactual

## Revised outcome

The current phase-2 recipe is **not training-seed robust**. Two independent
runs improve the targeted ordered-plan task, but a third run with the same
hyperparameters regresses below the frozen grammar-SFT actor:

| actor | train positives (warm-up / joint) | actor / critic updates | dev20 | locked ordered-plan test20 | full test60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| grammar-SFT baseline | n/a | n/a | 8/20 | 6/20 | 34/60 |
| RL seed 23 | 10 (3 / 7) | 8 / 40 | 16/20 | 16/20 | 39/60 |
| RL seed 29 | 11 (5 / 6) | 8 / 40 | 15/20 | 13/20 | 40/60 |
| RL seed 37 | 5 (4 / 1) | 8 / 40 | 6/20 | 2/20 | 30/60 |

The observed success rate is therefore two of three training seeds, not a
population-level robustness result. The positive seed-23 and seed-29 locked
comparisons remain valid measurements of those checkpoints, but the third seed
withdraws the stronger interpretation that the fixed recipe reliably learns
the target.

A reward-gated seed-37 counterfactual prevents the regression. It allows the
critic to keep training but skips an actor optimizer step unless the current
batch contains at least one positive **raw task reward**. The frozen actor sees
no positive task in any of the eight joint-phase batches, so it performs zero
actor updates and evaluates exactly like the SFT baseline on dev20: `8/20`,
with identical per-task results and aggregate rollout metrics. This is a
safety result, not a capability improvement.

## What failed in seed 37

The ungated run changes only training seed `37` and rollout seed `44` relative
to the same phase-2 protocol:

- run `20260719T084316Z_d0db675db060_full_planphase2_s37`
- grammar-SFT iteration 9 warm-start
- 20 batches of eight ordered-plan tasks
- first 12 batches critic-only, final eight actor plus critic
- actor / critic LR `1e-6 / 3e-6`, KL coefficient `0`
- deterministic SGLang request seeds and deterministic Megatron training
- actor / critic optimizer updates `8 / 40`

The critic warm-up observes four positives. The joint batches at updates
12--18 all contain zero positive raw rewards; update 19 contains one positive
after seven actor updates have already changed the on-policy distribution.
Nevertheless, the actor updates on all eight joint batches. This occurs
because PPO advantages use the critic baseline: a zero raw reward is not a
guarantee of a zero advantage once predicted values are nonzero.

The final actor has a mean/max actor gradient norm of `0.653 / 5.020`. Its
joint critic mean value loss is `0.006323`; the last positive batch raises
critic gradient norm to `25.479` and value loss to `0.050497`. The full
ungated audit passes: 40 critic updates, finite role-specific gradients,
complete compact trajectories, and independent GAE/return parity within
`3.69e-7`. The regression is therefore a learned policy outcome, not a missing
optimizer step or a broken advantage implementation.

On dev20 the actor scores `6/20`, with two paired gains and four regressions
against the `8/20` baseline. On the ordered-plan test20 it scores `2/20`, with
zero gains and four regressions (`p=0.125`, exact two-sided McNemar). The
mechanism trace also degrades:

| locked-test summary metric | SFT baseline | seed 23 | seed 29 | seed 37 |
| --- | ---: | ---: | ---: | ---: | ---: |
| micro milestone recall | 32.14% | 95.24% | 89.29% | 21.43% |
| all-seen milestones preserved | 28.13% | 87.50% | 78.13% | 12.50% |
| invented plan-token summaries | 6.25% | 0% | 3.13% | 15.63% |
| repeated plan-token summaries | 6.25% | 12.50% | 21.88% | 28.13% |
| contains a `next` line | 0% | 0% | 0% | 3.13% |

The full test60 score is `30/60`: early fact `12/20`, latest update `16/20`,
and ordered plan `2/20`. Relative to the baseline it has four paired gains and
eight regressions overall. The failure is concentrated in the intended
ordered-plan summary behavior rather than invalid commands, truncation, or
early submission; those rates remain zero.

## Reward-gated counterfactual

The opt-in profile `ordered_plan_phase2_reward_gated` uses the same seed-37
warm-start, seeds, tasks, batch size, critic schedule, learning rates, and
determinism settings. Its source run is:

- run `20260719T092647Z_fc9c1c513f15_full_planphase2gated_s37`
- source commit `fc9c1c513f15...`, clean tree
- four NVIDIA A10 GPUs, elapsed `796.38` seconds
- four warm-up positives and zero joint-phase positives
- actor / critic optimizer updates `0 / 40`
- actor and critic latest-checkpoint trackers both `19`

The first 12 reward batches and critic-only diagnostics match the ungated
seed-37 run exactly. Once the actor phase begins, every batch has zero positive
raw reward, so the gate writes an aligned actor checkpoint without calling the
actor optimizer. The critic continues to fit zero returns: joint mean value
loss is `3.30e-6`, joint maximum gradient norm is `0.2741`, and the final
gradient/value loss are `0.08646 / 1.42e-6`.

The saved iteration-19 actor is byte-behaviorally equivalent to the SFT
baseline on deterministic dev20: both score `8/20`; paired changes are
`+0/-0`; task rows, success IDs, task-type totals, termination reasons, mean
compactions (`1.55`), mean summary tokens (`80.65`), and all protocol error
rates match. A locked-test rerun was deliberately omitted because the actor did
not change and repeated use of the already-opened test would add no new model
evidence.

The dedicated remote audit passes all 11 applicable gates on rollout batch 19:

- eight logical rewards are all zero;
- live compaction and ten summary segments are present;
- actor update count and actor gradient artifacts are both zero/absent;
- all 40 configured critic updates are present;
- the saved critic gradient is finite and nonzero (`0.08646`);
- actor and critic checkpoint trackers are aligned at iteration 19;
- both Megatron roles report deterministic training mode.

There is intentionally no GAE parity claim for this skipped actor batch. slime
emits its debug train dump on the actor training path, and no actor step means
`train_19_rank_0.pt` does not exist. The audit records
`gae_parity_status=not_available_actor_train_dump_absent` rather than treating
missing data as a pass. The ungated seed-37 audit provides the independent GAE
parity check for the same implementation.

## Value-function interpretation

The critic and actor now have separate safety contracts:

1. A missing scalar critic head is zero-initialized. Thus an all-zero first
   batch produces zero values, returns, advantages, and actor gradient instead
   of injecting a random warm-start baseline.
2. The critic trains on every batch, including zero-reward batches, and retains
   the CompactionRL segment-local GAE plus cross-segment correction.
3. Actor eligibility is decided from raw verifier rewards, not critic-derived
   advantages. A learned nonzero baseline can therefore train toward zero
   without forcing a policy update on a batch that contains no positive task
   evidence.
4. The gate is batch-level and opt-in. It does not change the value target,
   reward, advantage equation, PPO loss, or positive-batch behavior.

This addresses the concrete seed-37 failure mode, but does not make a sparse
batch informative. If the frozen actor finds no successes, the safe behavior
is no actor learning at all. Also, the ungated actor's final positive and the
gated actor's zero-positive joint stream are endogenous outcomes: once an
actor changes, deterministic request seeds no longer imply identical tokens.
The experiment supports causal prevention of zero-positive actor drift, not a
claim that the gate alone improves capability.

## Decision and next experiment

Do not scale the ungated 20-by-8 recipe as the repository default. Preserve it
for exact reproduction of the three measured runs, and keep the reward gate
available as a safety control. The next capability experiment must increase
the probability of reward-bearing actor batches without using the opened
test20 for selection.

The next protocol should:

1. create new versioned dev and locked-test task IDs before training;
2. keep the 12-batch critic warm-up and raw-reward actor gate;
3. increase logical rollouts per batch or sample multiple independent
   candidates so the actor phase regularly contains positive verifier reward;
4. predeclare a minimum number of reward-bearing actor updates and a fixed
   compute cap;
5. select only on the new dev split, then open the new test once;
6. report per-task-type retention and summary recall/invention/repetition
   guardrails in addition to terminal reward.

Larger batches or candidate filtering change the effective on-policy sampling
distribution, so that design must be recorded explicitly rather than described
as an exact repeat of phase 2. Scaling to a larger model should wait until this
small-model protocol produces reward-bearing actor updates across multiple new
seeds without degrading the retention guardrails.

## Evidence

Lightweight manifests, curves, audits, evaluations, paired comparisons, and
readable traces are committed under:

- `results/modal/phase2_reward_effective_warmup_20260719/`
- `results/modal/phase2_seed29_replication_20260719/`
- `results/modal/phase2_seed37_replication_20260719/`
- `results/modal/phase2_locked_test_20260719/`
- `results/modal/phase2_full_test60_20260719/`
- `results/modal/phase2_seed37_reward_gate_20260719/`

The reward-gated audit is
`results/modal/phase2_seed37_reward_gate_20260719/run/e2e_audit_19.json`.
