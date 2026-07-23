# Phase 11 protocol: summary-only reference KL under a hard cost gate

Date: 2026-07-20

## Decision

Phase 11 passed its bounded two-batch Modal preflight and both separately
authorized training stages. Stage 2a completed in 1,556.24 seconds, at most
103.75 A10 GPU-minutes. Stage 2b resumed the exact audited checkpoint and
completed updates 13 through 35 in 2,673.45 seconds, at most 178.23 A10
GPU-minutes. The candidate-only exploratory dev screen subsequently retained
54/60 exact but failed the invention and repetition gates. Fresh dev and locked
test remain closed. The
experiment reuses the completed
Phase-10 Pair-2 perfect-fidelity run as its matched no-KL control and would
train at most one new candidate after separate authorization. This avoids
paying for a redundant second 36-update arm.

This is a slime-compatible engineering ablation. Summary-only KL is not a
setting disclosed by the GLM-5 CompactRL report.

## Why this experiment

All-token actor KL at coefficient `0.01` reduced invention, repetition, and
summary length in Phase 4, but also caused a material loss in exact match and
summary recall. Phase 10 isolated a better actor-admission rule: require a task
success with perfect sampled-summary fidelity. That retained capability and
reduced repetition, but did not fully satisfy the summary-quality guardrails.

The remaining hypothesis is narrow: regularize the summary language toward the
frozen reference without constraining execution tokens.

## Exact objective

Let `m_t` be the normal actor mask and `s_t` indicate that token `t` was sampled
in a summary segment. The new actor regularizer is

```text
L_summary_KL = sum_t m_t s_t KL_k3(pi_t || pi_ref_t) / sum_t m_t
L_actor      = L_PPO + 0.01 * L_summary_KL
```

The denominator remains the original number of actor tokens, not the number of
summary tokens. Therefore the option removes execution-token KL without
secretly increasing the coefficient for a short summary. The live metric
`train/summary_kl_token_fraction` records the numerator-mask token fraction.
slime still computes frozen-reference log probabilities for the whole actor
batch, so this mask isolates the gradient objective but does not eliminate the
reference-model forward-pass cost.

If a batch is admitted by one perfect-fidelity success, below-threshold
trajectories still have zero task-policy-gradient advantage, but their sampled
summaries receive reference KL. This is intentional stability regularization.

## Value-function treatment

Summary-only KL does not change the value function at all:

- values and dense returns are computed before actor routing;
- every failed and actor-ineligible trajectory remains critic data;
- execution and summary response tokens retain their critic masks;
- the critic still takes two optimizer steps per rollout batch;
- reference KL is an actor loss and never enters rewards, GAE, returns, value
  targets, value masks, value clipping, or critic admission.

The pinned slime patch transports a separate
`compactionrl_kl_loss_masks` field. It does not reuse or overwrite
`loss_masks`, `advantages`, `returns`, or `rollout_mask_sums`. The E2E auditor
checks both the segment mask and the unchanged full actor denominator from a
saved train batch. A second paired auditor,
`scripts/audit_summary_kl_intervention.py`, requires the historical control
and candidate at update 12 to have identical trajectories, reward, value,
return, advantage, PPO-mask, and denominator tensors; only the candidate may
add the summary-KL mask.

## Cost-aware matched design

Historical control:

```text
20260720T163925Z_57c732fb7c2a_full_planphase10perfect_s223
```

The one new candidate freezes the same phase-10 ordered-plan train hash,
warm-start iteration 9, training seed `223`, rollout seed `227`, 36 updates,
12 critic-only updates, batch size 48, actor LR `1e-6`, critic LR `3e-6`, dense
fidelity reward, perfect-fidelity threshold, and deterministic settings. Its
only objective difference is summary-only `k3` KL at `0.01`.

A fresh `synthetic_phase11` namespace is generated locally for later dev
confirmation. It is not used to train the candidate, because doing so would
destroy exact pairing with the already-paid control. Its train split is only a
30-row generator/oracle smoke set; the full 60-task ordered-plan dev and test
subsets are retained.

## Spend ladder

Each stage stops unless every earlier gate passes:

1. Local-only patch, mask, denominator, config, data, and compatibility tests.
2. Two rollout batches on `4xA10`, batch 48, `critic_only_steps=0`, with a
   1,200-second training subprocess cap. In the already observed seed-223
   stream, batch 0 has zero perfect-fidelity trajectories and batch 1 has one,
   so this deterministically produces exactly one actor update instead of
   risking a wasted small-batch preflight. The cap is 80 A10 GPU-minutes plus
   small startup/cleanup overhead.
3. Stage 2a starts again from the frozen SFT warm start and runs 13 total
   updates with 12 critic-only updates. Update 12 is the first actor update and
   is strictly comparable to the historical control's saved train tensor.
   Its 2,400-second subprocess cap is at most 160 A10 GPU-minutes plus
   overhead. It writes `phase11_stage2a_gate.json` and does not authorize its
   own continuation.
4. Only after a passing Stage-2a artifact and a separate authorization naming
   that exact run directory, Stage 2b resumes actor, critic, optimizer, RNG,
   and rollout state at update 13 and stops after update 35. Its 3,600-second
   subprocess cap is at most 240 A10 GPU-minutes plus overhead. It writes
   `phase11_stage2b_gate.json`. Do not retrain the control.
5. Evaluate only the candidate on the already-open Phase-10 dev split. After
   training completed, this prospective cap was tightened to 600 seconds on
   `2xA10`, at most 20 A10 GPU-minutes: the matching Phase-10 60-task dev run
   took 226.97 seconds, so this retains more than 2.6x runtime margin. This is
   an exploratory screen, not fresh evidence.
6. Only after that screen passes, evaluate SFT, the historical control, and
   the candidate on the 60 fresh Phase-11 ordered-plan dev tasks.

At 2026-07-20 22:05:53 UTC, the user authorized **only stage 1**: two rollout
batches on `4xA10`, capped at 1,200 training-subprocess seconds and 80 A10
GPU-minutes, with no full training and no evaluation. The machine-readable
authorization is stage-scoped: opening the preflight gate cannot admit the
36-update run.

Attempt 1 (`20260720T220814Z_9227fdf6b6c4_full_planphase11summarykl_s223`)
stopped with return code 1 after 385.1367 training-subprocess seconds, an upper
bound of 25.6758 A10 GPU-minutes. It did not time out and launched no
evaluation. The frozen stream behaved as preregistered: batch 0 skipped the
actor and batch 1 admitted the expected single actor update. That update failed
on its first microbatch before completion because the custom summary-KL mask
was on CPU while the KL tensor was on `cuda:0`. The authorization field was
immediately returned to false while the device-placement fix is tested. The
unspent training allowance is at most 54.3242 A10 GPU-minutes; it is not an
authorization for full training or evaluation.

The device-placement fix passed all 203 local tests, the pinned-patch
application check, and the slime sample runtime probe at source commit
`b19e18709c67e4797ecc4d7ed727dfc0e8c83f35`. The same preflight authorization
was then resumed for exactly one retry with a reduced 810-second subprocess
cap. Its projected cumulative ceiling is 79.6758 A10 GPU-minutes. The cost fuse
sums prior attempts before allocation, rejects any third attempt, and continues
to reject full training and evaluation.

Attempt 2 (`20260720T222005Z_ff82d11f1823_full_planphase11summarykl_s223`)
passed training and the built-in E2E audit after 500.0593 seconds. Across both
attempts the training-subprocess upper bound was 59.0131 A10 GPU-minutes. The
authorization is closed again; no evaluation ran. The successful retry
completed one actor update and four critic updates. Its saved update-1 tensors
showed 3,239 summary-KL numerator tokens over the unchanged 5,281 actor-token
denominator, objective residual `4.05e-10`, actor grad norm `0.3877`, critic
grad norm `110.9029`, GAE max advantage error `3.26e-7`, and max return error
`1.35e-6`. Every built-in E2E check passed.

The CPU postflight proved exact equality for the complete two-update prefix:
96/96 logical trajectories matched, including task IDs, outcomes, tokens,
responses, masks, rewards, termination metadata, and deterministic sampling
seeds. A proposed train-tensor comparison at update 1 correctly failed closed
because the historical control used `critic_only_steps=12` and therefore never
wrote `train_1_rank_0.pt`; the preflight deliberately used
`critic_only_steps=0` to exercise one actor update. Cross-control actor-train
tensor equality is consequently not claimed at update 1. The preregistered
strict audit remains at matched update 12 if full training is separately
authorized. Candidate-side GAE, return, value-mask, objective, and gradient
audits all passed. The compact evidence record is
`results/modal/phase11_summary_kl_preflight.json`.

## Stage 2a result

Run `20260721T025135Z_0305aaa66c19_full_planphase11summarykl_s223` completed
all 13 updates without timeout. It performed exactly one actor update at update
12 and 26 critic updates. The actor mean grad norm was `0.73773`, the critic
mean grad norm was `127.95921`, the summary-KL token fraction was `0.636075`,
and the actor objective residual was `4.89e-9`.

All 624 logical trajectories in updates 0 through 12 matched the historical
control exactly. At update 12, all 204 train samples had identical raw reward,
reward, value, return, advantage, actor mask, and original actor denominator
tensors. The candidate's only permitted addition was 3,611 summary-KL tokens
over the unchanged 5,677 actor-token denominator. The runtime E2E, fidelity,
deterministic-sampling, GAE, return, gradient, checkpoint, and strict tensor
audits all passed. The fail-closed aggregate report has no failed checks:
`results/modal/phase11_stage2a_20260721/20260721T025135Z_0305aaa66c19_full_planphase11summarykl_s223/phase11_stage2a_gate.json`.

The Stage 2a authorization is consumed and closed.

## Stage 2b result

Run `20260722T005856Z_fb0d3c3a2b84_full_planphase11summarykl_s223` resumed the
exact Stage 2a state at update 13 and completed the contiguous interval through
update 35 without timeout. The continuation made 18 actor and 46 critic
optimizer updates, giving aggregate totals of 19 actor and all 72 critic
updates. Mean continuation gradient norms were `0.88684` for the actor and
`28.84813` for the critic.

All 18 actor updates satisfied the registered objective identity with maximum
absolute residual `1.08e-8`, below the `1e-6` tolerance. Every actor update had
nonzero summary-only KL coverage; the minimum reported summary-KL token
fraction was `0.591824`. The fidelity audit covered 1,104 compacted logical
rollouts over updates 13 through 35, and the historical control comparison
confirmed the same 1,104 task IDs in the same update order. Trajectories were
expected to diverge after training and were not required to match. The final
runtime E2E and fidelity audits passed.

The run took 2,673.4464 training-subprocess seconds: an upper bound of 178.2298
A10 GPU-minutes and an estimated `$3.2723` at the recorded `$0.01836` per A10
GPU-minute rate. Including the two preflight attempts and both training stages,
the recorded upper bound is 340.9919 A10 GPU-minutes, about `$6.2606`. The
Stage 2b authorization is consumed and closed. No evaluation ran; a reused
Phase-10 dev screen would require a new, explicit authorization. A local
pre-allocation fuse now enforces the exact checkpoint, iteration 35, 60-task
Phase-10 dev split, deterministic seed 42, plan-example profile, one-attempt
initial authorization, and 600-second/20-A10-GPU-minute per-attempt cap. The
later detached retry remained under the user's standing sub-dollar ceiling.

The fail-closed aggregate artifact is
`results/modal/phase11_stage2b_20260722/20260722T005856Z_fb0d3c3a2b84_full_planphase11summarykl_s223/phase11_stage2b_gate.json`.

## Exploratory Phase-10 dev result

The first evaluation attempt was canceled after at most 183 GPU seconds when
the local Modal client's DNS failure stopped its heartbeat. It produced no
result. A detached retry completed all 60 deterministic ordered-plan tasks in
370.432 seconds without timeout. Across both attempts the upper bound was
18.4477 A10 GPU-minutes, about `$0.3387`.

The candidate reached 54/60 exact (`90%`), versus 16/60 for SFT and 54/60 for
the available Phase-10 Pair-1 perfect-fidelity historical reference. In the
paired task comparison against that reference, six tasks improved and six
regressed. Summary micro milestone recall was `99.19%`; invalid-command and
truncation rates were both zero.

The quality hypothesis nevertheless failed:

- invented-plan-token rate was `7.53%`, above the frozen `5%` limit;
- repeated-plan-token rate was `65.59%`, above the frozen `20%` limit;
- repetition was also worse than the available Phase-10 Pair-1
  perfect-fidelity reference (`37.89%`).

The initially missing exact matched seed-223 no-KL comparison was then filled
as a postmortem diagnostic on the same tasks and settings. The no-KL control
reached 50/60 exact, `95.53%` recall, `26.88%` invention, `88.17%` repetition,
and 138.93 mean summary tokens. Summary-only KL improved these to 54/60,
`99.19%`, `7.53%`, `65.59%`, and 107.58 respectively. Paired exact outcomes
showed seven improvements and three regressions (`p=0.34375`, two-sided exact
McNemar). Thus the intervention has a favorable matched causal signal across
all registered metrics, but its strength is insufficient to meet the absolute
quality gates. The postmortem used 8.4122 A10 GPU-minutes, about `$0.1544`;
all Phase-11 evaluation attempts together used at most 26.8599 A10 GPU-minutes,
about `$0.4931`.

The aggregate decision artifact is
`results/modal/phase11_dev_screen_20260723/phase11_exploratory_dev_gate.json`.
The matched comparison is
`results/modal/phase11_matched_control_postmortem_20260723/candidate_vs_matched_no_kl.json`.
Phase 11 ends here; neither fresh Phase-11 dev nor any locked test is
authorized.

## Gates

The preflight proved mask parity, original-denominator parity, objective
parity, deterministic sampling, dense GAE/return parity, and finite nonzero
actor/critic gradients. Stage 2a must additionally prove 13 exact historical-
control trajectories, one actor update, 26 critic updates, and the strict
update-12 tensor intervention boundary. Stage 2b must begin at update 13 from
that exact audited checkpoint, preserve the frozen task stream through update
35, and bring the aggregate totals to all 72 critic steps and at least six
actor updates. Every actor update must report finite, nonzero summary-KL token
coverage and objective parity. The candidate then must retain at least 52/60 exact on
the reused Phase-10 dev screen while satisfying the fixed invention,
repetition, invalid-command, and truncation limits.

Only a passing exploratory screen opens the fresh Phase-11 dev confirmation.
The Phase-11 locked test remains closed until every preceding gate passes.

The machine-readable frozen protocol is
`configs/phase11_summary_only_kl.json`.
