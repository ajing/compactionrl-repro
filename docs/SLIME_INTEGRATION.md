# Integrating the reproduction with slime

This guide targets public `THUDM/slime` at commit
`fb42ae456fac8166afb604f13b30d22bb3c75053` (2026-07-15). The repository now
contains an executable out-of-tree rollout, advantage hook, source-contract
probe, and 8-GPU launcher. The interfaces and real upstream `Sample` class have
been validated locally. A Modal run also validated SGLang, Ray, Megatron,
Qwen2.5-0.5B-Instruct, the actor and critic updates, and checkpointing on four
A10 GPUs; see the measured result below.

## 1. What slime already supplies

The audited tree contains:

| CompactionRL need | Public slime primitive |
| --- | --- |
| Actor + critic PPO | `--advantage-estimator ppo` |
| Global token loss | `--calculate-per-token-loss` |
| Custom GAE | `--custom-advantage-function-path` |
| Several samples from one episode | return chronological `list[Sample]` |
| Logical episode identity | shared `Sample.rollout_id` |
| Exact sampled-token target | token-in/token-out adapters and `tokens` |
| Mask copied/tool context | `Sample.loss_mask` |
| Multi-turn agent rollouts | `--custom-generate-function-path` |
| Environment/verifier reward | `--custom-rm-path` or reward set in rollout |

The public GLM-5.2 shell script is not a starting recipe for this method. It
uses GRPO on DAPO math data, eight samples per prompt, 65,536 response tokens,
and 32 nodes / 256 H100 GPUs. It demonstrates model-system support, not
CompactionRL.

## 2. Segment contract

For each original prompt, the custom generate function must return one logical
rollout as a chronological list:

```python
[
    execution_segment_0,
    summary_segment_0,
    execution_segment_1,
    summary_segment_1,
    execution_segment_2,
]
```

Every segment must set:

```python
segment.rollout_id = logical_rollout_id
segment.reward = final_task_reward
segment.tokens = prompt_token_ids + response_token_ids
segment.response_length = len(response_token_ids)
segment.loss_mask = response_loss_mask
segment.rollout_log_probs = behavior_log_probs
```

Rules:

- Encode chronology in `Sample.index`. The shipped rollout uses
  `rollout_id * 1000 + segment_order`; the advantage hook sorts siblings from
  slime's transported `sample_indices`, so dynamic token packing cannot change
  logical order.
- The summary-generation response has actor mask one in Full. In the clean
  summary-loss-masked arm it is still returned, but its actor mask is zero and
  the advantage hook reconstructs an all-one critic mask. Its later copied
  appearance in the resume prompt always has mask zero.
- Tool/environment text and preserved recent-tail messages have mask zero.
- Keep the tool call and its observation in the same atomic history step.
- Assign the task reward to every sibling; the advantage hook places it at each
  segment's final enabled token before applying the cross-trajectory shift.
- Treat slime's actor-side `raw_reward` transport separately. Pinned upstream
  reorders each DP partition but, by default, leaves `raw_reward` in the
  pre-partition order. The integration patch partitions `raw_reward` alongside
  `rollout_ids`, then positive-trajectory masking aggregates it across each
  logical rollout before broadcasting the actor-only mask.
- Preserve behavior log-probabilities from sampling. Do not decode and
  re-tokenize the response to reconstruct training targets.

Current upstream may place siblings from one rollout on different
data-parallel ranks. Since a custom advantage hook runs rank-locally, the
shipped adapter requires actor and critic data parallel size one. The launcher
uses two-way tensor parallelism on each two-GPU actor/critic group and fails
fast if the invariant is violated.

## 3. Advantage hook

Make this repository importable on every actor and critic worker, then add:

```bash
--advantage-estimator ppo \
--custom-advantage-function-path compactionrl.adapters.slime.compactionrl_advantages \
--calculate-per-token-loss
```

The hook:

1. groups samples by `rollout_ids` and sorts by `sample_indices`;
2. reconstructs separate critic masks for actor-masked summary siblings;
3. counts critic-enabled tokens, including masked summaries;
4. computes local GAE and applies `(gamma * lambda_s) ** N_after` in the
   default `reported_local` mode;
5. optionally computes one logically stitched GAE recursion with cross-boundary
   value bootstrap in `stitched_bootstrap` mode;
6. scatters advantages/returns back into response-shaped tensors;
7. records boundary value gaps, explained variance, and critic token counts.

It defaults to length-adaptive lambda with `alpha=1.5`. A custom slime config
may inject:

```yaml
compactionrl_length_adaptive_lambda: true
compactionrl_alpha: 1.5
```

Set the boolean false to use slime's fixed `--lambd` for an ablation.
`compactionrl_cross_correction_mode: tokenwise_lambda` tests the mixed-lambda
boundary ambiguity. `integrations/slime/compactionrl_stitched_bootstrap.yaml`
is the experimental compaction-aware value target.

## 4. Shipped rollout

`integrations/slime/rollout.py` is a real `--custom-generate-function-path`,
not pseudocode. It:

1. reads `metadata.events` and `metadata.answer` from each synthetic JSONL row;
2. calls the active SGLang policy for each `next` or `submit` action;
3. appends generated tokens with mask one and environment observations with
   mask zero using slime's `Sample.append_response_tokens`;
4. triggers when real served-token count leaves fewer than 128 tokens;
5. samples a separate summary segment from the same policy;
6. reconstructs `original goal + copied summary + newest fitting k=2 steps`;
7. returns all execution/summary siblings with one `rollout_id` and verifier
   reward.
8. when slime deterministic inference is enabled, derives a separate stable
   SGLang seed for every task/action/summary position and records it in sample
   metadata for exact audit and common-random-number comparisons.

The custom values are loaded from `integrations/slime/compactionrl.yaml`.
The launcher applies `integrations/slime/patches/compactionrl_critic.patch` to
the exact pinned slime tree. The patch keeps the custom advantage function on
the critic and implements `compactionrl_critic_updates_per_actor_update: 2`.

## 5. Launch

The included launcher targets Qwen2.5-0.5B-Instruct on eight GPUs:

```bash
export SLIME_ROOT=/path/to/slime
export MEGATRON_ROOT=/path/to/Megatron-LM
export HF_CHECKPOINT=/path/to/Qwen2.5-0.5B-Instruct
export TORCH_DIST_CHECKPOINT=/path/to/Qwen2.5-0.5B-Instruct_torch_dist
bash integrations/slime/run_qwen25_05b_8gpu.sh
```

For a one-update plumbing run, set `NUM_ROLLOUT=1`,
`NUM_CRITIC_ONLY_STEPS=0`, `ROLLOUT_BATCH_SIZE=4`, and `GLOBAL_BATCH_SIZE=4`.
Also set `SAVE_DEBUG_ROLLOUTS=1` to retain the audit batch. The launcher pins
the upstream commit before starting Ray; rollout dumps are disabled by default
to avoid writing one large file per update.

### Modal path

The same preflight can run in the official slime image on Modal. The runner
pins the OCI digest as well as slime and Megatron commits; `latest` is not used
as a reproducibility identity. CPU-only image inspection does not allocate a
GPU:

```bash
uvx --from modal modal run integrations/slime/modal_e2e.py --mode inspect
```

GPU steps require an explicit spend acknowledgement:

```bash
uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode prepare --confirm spend_modal_credits

uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode one-batch --confirm spend_modal_credits

uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode experiment --arm full --seed 7 --num-rollout 51 \
  --critic-only-steps 50 \
  --confirm spend_modal_credits

uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode experiment --arm summary_loss_masked --seed 7 --num-rollout 51 \
  --critic-only-steps 50 \
  --confirm spend_modal_credits

uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode experiment --arm stitched_bootstrap --seed 7 --num-rollout 51 \
  --critic-only-steps 50 \
  --confirm spend_modal_credits

# Resume a role-isolated checkpoint to a longer horizon. Detached mode keeps
# the GPU function alive if the local client disconnects. Both role trackers
# must name the same checkpoint iteration.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full --seed 23 --num-rollout 60 \
  --critic-only-steps 50 \
  --resume-run-dir /results/runs/<run-id> \
  --max-tokens-per-gpu 2048 \
  --actor-lr 2e-6 --critic-lr 1e-6 \
  --kl-loss-coef 0.01 --kl-loss-type k3 \
  --deterministic-rollout --deterministic-training --rollout-seed 42 \
  --confirm spend_modal_credits

# Phase-4 paired stability arm. Run the matched no-KL arm with the same
# seed/rollout-seed and --kl-loss-coef 0.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase4_reward_gated \
  --rollout-batch-size 24 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 \
  --seed 73 --rollout-seed 79 --num-rollout 20 \
  --critic-only-steps 12 --actor-lr 1e-6 --critic-lr 3e-6 \
  --kl-loss-coef 0.01 --kl-loss-type k3 \
  --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits

# Phase-5 actor-only positive-trajectory ablation. This still computes and
# trains the report-faithful critic targets on every logical trajectory. Only
# actor advantages from zero raw-reward trajectories are set to zero, and the
# original actor loss masks/denominator are preserved.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase5_positive_advantages \
  --rollout-batch-size 24 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 \
  --seed <phase5-training-seed> --rollout-seed <phase5-rollout-seed> \
  --num-rollout 20 --critic-only-steps 12 \
  --actor-lr 1e-6 --critic-lr 3e-6 --kl-loss-coef 0 \
  --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits

# Phase 6 scales the same paired control on a fresh namespace. Use
# ordered_plan_phase6_reward_gated for its matched batch-gate arm.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase6_positive_advantages \
  --rollout-batch-size 48 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 \
  --seed <phase6-training-seed> --rollout-seed <phase6-rollout-seed> \
  --num-rollout 36 --critic-only-steps 12 \
  --max-tokens-per-gpu 2048 \
  --actor-lr 1e-6 --critic-lr 3e-6 --kl-loss-coef 0 \
  --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits

# Phase 7 keeps the same scalar critic and schedule while changing the shared
# terminal reward to task_exact * minimum(summary plan-token F1). Use
# ordered_plan_phase7_reward_gated for the matched terminal-task control.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase7_fidelity_reward \
  --rollout-batch-size 48 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 \
  --seed <phase7-training-seed> --rollout-seed <phase7-rollout-seed> \
  --num-rollout 36 --critic-only-steps 12 \
  --max-tokens-per-gpu 2048 \
  --actor-lr 1e-6 --critic-lr 3e-6 --kl-loss-coef 0 \
  --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits

# Reconstruct every shaped scalar reward from saved sampled summaries.
uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode reward-audit --run-dir /results/runs/<phase7-fidelity-run>

# Phase 8 retains phase-7 rewards on successes and adds q - 1 on failures.
# Use ordered_plan_phase8_reward_gated for the matched terminal control.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase8_dense_failure_fidelity \
  --rollout-batch-size 48 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 \
  --seed <phase8-training-seed> --rollout-seed <phase8-rollout-seed> \
  --num-rollout 36 --critic-only-steps 12 \
  --max-tokens-per-gpu 2048 \
  --actor-lr 1e-6 --critic-lr 3e-6 --kl-loss-coef 0 \
  --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits

# Phase 9 uses the same dense signed reward in both arms. Use
# ordered_plan_phase9_dense_signed for the matched signed control; the profile
# below changes only actor-side advantage routing after GAE.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase9_dense_positive_advantages \
  --rollout-batch-size 48 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 \
  --seed <phase9-training-seed> --rollout-seed <phase9-rollout-seed> \
  --num-rollout 36 --critic-only-steps 12 \
  --max-tokens-per-gpu 2048 \
  --actor-lr 1e-6 --critic-lr 3e-6 --kl-loss-coef 0 \
  --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits

# Sparse-reward phase-2 safety profile. The critic always trains; the actor
# trains only on a batch containing at least one positive raw verifier reward.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase2_reward_gated \
  --warmstart-run-dir /results/runs/<grammar-sft-run> \
  --warmstart-iteration 9 \
  --seed 37 --rollout-seed 44 --num-rollout 20 \
  --critic-only-steps 12 --actor-lr 1e-6 --critic-lr 3e-6 \
  --kl-loss-coef 0 --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits

# Preregistered phase-3 run: fresh train IDs and a reward-density-sized batch.
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode experiment --arm full \
  --training-profile ordered_plan_phase3_reward_gated \
  --rollout-batch-size 24 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 \
  --seed 41 --rollout-seed 47 --num-rollout 20 \
  --critic-only-steps 12 --actor-lr 1e-6 --critic-lr 3e-6 \
  --kl-loss-coef 0 --deterministic-rollout --deterministic-training \
  --confirm spend_modal_credits
```

The phase-6 opportunity calculation, seed pairs, and locked-test rule are
frozen in
[`configs/phase6_scaled_positive_advantages.json`](../configs/phase6_scaled_positive_advantages.json).
The completed experiment exercises 23--24 actor updates and all 72 critic
updates in every arm. All four actors improve exact match by at least 48.3
points over fresh SFT dev, but positive-only advantages lose to the matched
batch-gate control in both pairs and all arms fail summary degeneration
guardrails. The locked test remains closed. See
[`reports/modal_phase6_scaled_positive_advantages_results_20260719.md`](../reports/modal_phase6_scaled_positive_advantages_results_20260719.md).
The phase-7 reward definition, fresh-data hashes, seed pairs, and test-open
rule are frozen in
[`configs/phase7_fidelity_reward.json`](../configs/phase7_fidelity_reward.json)
and explained in
[`reports/modal_phase7_fidelity_reward_protocol_20260719.md`](../reports/modal_phase7_fidelity_reward_protocol_20260719.md).
Both phase-7 pairs are complete. The candidate keeps the large SFT-relative
capability gain but fails the summary-quality gate in both pairs: repetition
remains 95.7--100%, invention is not consistently reduced, and summaries grow
by more than the paired length allowance. All shaped rewards and final
cross-trajectory returns reconstruct successfully, and candidate final
on-policy critic explained variance is 0.813 and 0.795. The locked test stays
closed; see
[`reports/modal_phase7_fidelity_reward_results_20260719.md`](../reports/modal_phase7_fidelity_reward_results_20260719.md).
Phase 8 is frozen before opening its dev set. It uses the same scalar critic
and successful-trajectory reward, but failed trajectories receive
`minimum_summary_F1 - 1` and remain in admitted PPO batches. Its new data
hashes, two seed pairs, minimum negative-return exposure, dev gates, and
locked-test policy are in
[`configs/phase8_dense_failure_fidelity.json`](../configs/phase8_dense_failure_fidelity.json)
and
[`reports/modal_phase8_dense_failure_fidelity_protocol_20260719.md`](../reports/modal_phase8_dense_failure_fidelity_protocol_20260719.md).
Both phase-8 dense actors collapse to near-empty summaries despite complete
reward, GAE, return, value-mask, optimizer, and checkpoint audits. Their
critics correctly move toward the predominantly negative return. The test
stays closed; see
[`reports/modal_phase8_dense_failure_fidelity_results_20260720.md`](../reports/modal_phase8_dense_failure_fidelity_results_20260720.md).
Phase 9 keeps that dense critic objective in both arms and isolates the actor
mask. Its data hashes, fixed seeds, value-function invariants, candidate gates,
and locked-test rule are in
[`configs/phase9_dense_actor_routing.json`](../configs/phase9_dense_actor_routing.json)
and
[`reports/modal_phase9_dense_actor_routing_protocol_20260720.md`](../reports/modal_phase9_dense_actor_routing_protocol_20260720.md).
Both Phase-9 pairs replicate the rescue: exact match changes from 5/60 to
51/60 and from 0/60 to 55/60, but both candidates fail the invention and
repetition guardrails. The complete result is in
[`reports/modal_phase9_dense_actor_routing_results_20260720.md`](../reports/modal_phase9_dense_actor_routing_results_20260720.md).
The next frozen engineering ablation uses
the same critic and exposes one additional custom-config field:

```yaml
compactionrl_actor_positive_reward_advantages_only: true
compactionrl_actor_reward_threshold: 0.999
```

The pinned slime patch uses this threshold for actor batch admission, and the
advantage hook uses the same threshold for post-GAE logical-trajectory
masking. It does not threshold critic data or returns. Threshold zero preserves
the Phase-9 any-success behavior. The fresh-data hashes, paired thresholds,
training-opportunity gate, and locked-test rule are in
[`configs/phase10_fidelity_admission.json`](../configs/phase10_fidelity_admission.json)
and
[`reports/modal_phase10_fidelity_admission_protocol_20260720.md`](../reports/modal_phase10_fidelity_admission_protocol_20260720.md).
Pair 1 shows that the threshold preserves 54/60 dev exact versus 57/60 for
any-success and sharply reduces repetition, but it still fails the frozen
SFT-relative invention and repetition limits. Pair 2 passes the strict
trajectory-identical threshold audit: one control-only imperfect success loses
only its actor advantage, while 5,474 critic-enabled tokens and all candidate
return targets remain. Both Pair 2 critics complete 72 updates and reach final
explained variance above 0.73. The Pair 2 dev evaluation was not launched after
a low-quota warning because Pair 1 had already closed the locked test. The
complete gate and budget disposition is in
[`reports/modal_phase10_fidelity_admission_results_20260720.md`](../reports/modal_phase10_fidelity_admission_results_20260720.md).

The cost-gated Phase-11 integration adds one optional custom-config field:

```yaml
compactionrl_summary_only_kl_loss: true
```

This requires slime's existing `--use-kl-loss` and this integration's required
`--calculate-per-token-loss`. The rollout manager builds a separate KL mask
from the chronological `Sample.index`: even segment orders are execution and
receive zero KL mask; odd orders are sampled summaries and copy the normal
actor mask. The policy loss uses that mask only for the KL numerator and keeps
the original `rollout_mask_sums` denominator. It reports
`train/summary_kl_token_fraction`. PPO masks, GAE, returns, and all critic
fields are untouched.
The frozen reference forward still covers the full actor batch; summary-only
masking changes the objective, not the reference-forward compute cost.

The full frozen settings, historical-control reuse, fresh confirmation data,
and staged GPU-minute caps are in
[`configs/phase11_summary_only_kl.json`](../configs/phase11_summary_only_kl.json)
and
[`reports/modal_phase11_summary_only_kl_protocol_20260720.md`](../reports/modal_phase11_summary_only_kl_protocol_20260720.md).
The bounded Phase-11 preflight passed with one actor update, four critic
updates, exact two-update trajectory identity against the historical control,
and all candidate-side mask, denominator, objective, GAE, return, and gradient
audits green. Its cumulative training upper bound was 59.0131 A10 GPU-minutes.
Stage 2a passed in 1,556.24 seconds, with an upper bound of 103.75 A10
GPU-minutes. It completed one actor and 26 critic updates, matched all 624
historical-control prefix trajectories, and passed the strict update-12 tensor
intervention audit. Stage 2b then resumed the exact audited checkpoint and
passed in 2,673.45 seconds, with an upper bound of 178.23 A10 GPU-minutes. It
completed updates 13 through 35, adding 18 actor and 46 critic updates for
aggregate totals of 19 and 72. All runtime, fidelity, task-stream,
summary-only-KL, and objective-parity checks passed. Its authorization is
consumed and closed; evaluation remains unauthorized. The prospective reused
Phase-10 dev screen is protected by a separate pre-allocation fuse with exact
checkpoint/settings validation and a tightened 600-second/
20-A10-GPU-minute per-attempt cap. A detached retry was admitted only after the
first attempt was canceled by a local DNS failure and the cumulative hard
ceiling remained below `$1`. The completed screen retained 54/60 exact and `99.19%`
summary recall but failed the frozen invention (`7.53%`) and repetition
(`65.59%`) limits, so fresh dev and locked test remain closed. Against the
exact matched no-KL control, however, it improved exact from 50/60 to 54/60,
invention from `26.88%` to `7.53%`, and repetition from `88.17%` to `65.59%`.
The local launcher uses
two fail-closed candidate stages. `phase11-stage2a` starts from the frozen SFT checkpoint, stops after
update 12, and writes `phase11_stage2a_gate.json`. It requires all 624 prefix
trajectories and the standard PPO/value tensors at update 12 to match the
historical control, with only the new summary-KL numerator mask permitted.
`phase11-stage2b` resumes only the exact Stage-2a checkpoint recorded in the
protocol, covers updates 13--35, verifies the frozen task stream over that
continuous interval, and writes `phase11_stage2b_gate.json`. Neither report
authorizes evaluation.

The consumed one-attempt Stage-2a invocation is shown below for
reproducibility. Stage 2b resumed only the exact audited run directory and did
not open evaluation.

```bash
uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode phase11-stage2a --confirm spend_modal_credits --arm full \
  --training-profile ordered_plan_phase11_summary_kl \
  --seed 223 --rollout-seed 227 --num-rollout 13 \
  --critic-only-steps 12 --rollout-batch-size 48 \
  --warmstart-run-dir /results/runs/20260719T055604Z_b57793840f73_plan_grammar_sft_s23 \
  --warmstart-iteration 9 --max-run-seconds 2400 \
  --actor-lr 1e-6 --critic-lr 3e-6 --kl-loss-coef 0.01 \
  --kl-loss-type k3 --max-tokens-per-gpu 2048 \
  --deterministic-rollout --deterministic-training
```

The first command downloads and converts Qwen2.5-0.5B-Instruct on one A10;
the second runs actor 1 GPU + critic 1 GPU + rollout 2 GPUs on four A10s. Model and result
artifacts persist in the `compactionrl-models` and `compactionrl-results`
volumes.
The actor and critic learning rates default to `2e-6` and `3e-6` respectively.
They are rendered into separate role configs and recorded in each run manifest;
`--actor-lr` and `--critic-lr` make value-stability ablations explicit. The
dynamic token budget changes only microbatch packing, not the global batch size.
`--kl-loss-coef 0` is the reproduction default. A positive coefficient enables
slime's actor-only reference KL loss against the frozen converted base
checkpoint; it does not alter rewards, CompactRL advantages, returns, or critic
targets. `k3` is the non-negative estimator used by the stabilization ablation.
Because the GLM-5 report does not disclose this setting, any positive value is
an engineering ablation rather than a report-faithful setting.
`--deterministic-rollout` enables the upstream
`--sglang-enable-deterministic-inference` path. slime injects its rollout seed,
and the custom rollout hashes that base with logical rollout ID, task ID,
generation kind, and generation position before every SGLang request. Use the
same `--rollout-seed` for paired arms. The E2E audit recomputes every recorded
request seed; this controls sampling random numbers but does not claim that
GPU optimizer updates are bitwise deterministic.
For controlled reruns, the separate Modal `--deterministic-training` flag adds
slime's pinned reproducibility recipe: Megatron `--deterministic-mode`, NCCL
Ring reduction, deterministic Transformer Engine algorithms, and the required
cuBLAS workspace configuration. It is opt-in because deterministic kernels can
reduce throughput or reject an operation that lacks a deterministic
implementation. Pair it with `--deterministic-rollout`; neither flag silently
changes the report-reproduction default.
The `ordered_plan_phase2_reward_gated` profile is an opt-in sparse-reward
safety control, not a different advantage estimator. It tests actor eligibility
from logical-rollout raw rewards before the actor step. Zero-positive batches
still execute both critic updates and save an aligned actor checkpoint, but do
not let critic-baseline error create a policy update without positive task
evidence. Positive batches retain the normal CompactionRL returns, advantages,
and PPO loss. See the
[three-seed and gated-counterfactual report](../reports/modal_phase2_seed_sensitivity_reward_gate_20260719.md).
The corresponding 30-minute and six-hour timeouts cap GPU use if either
preflight hangs; successful runs stop and stop billing earlier.

The committed `results/modal/image_inspection.json` is the CPU-side preflight
record. It verifies the official image's native Python 3.12.3 environment,
Ray 2.56.0, SGLang 0.5.13, PyTorch 2.11.0+cu129, Megatron-LM checkout, custom
integration imports, and the exact pinned slime commit. Modal itself uses an
injected Python 3.11 control runtime, so GPU subprocesses explicitly use
`/usr/bin/python3`, the image's dependency-complete Python 3.12 runtime.

The one-batch entrypoint automatically runs a CPU post-hoc audit after the GPU
job. It independently checks the live execution-summary-execution path, shared
rollout/reward contract, summary and observation masks, saved actor/critic
gradient norms, checkpoint creation, and numerical parity between slime's
saved advantages/returns and the selected CPU estimator. It also parses the
training log and fails unless both configured critic updates completed.
It exits non-zero if any gate fails. Re-run only the audit without GPU with:

```bash
uvx --from modal modal run integrations/slime/modal_e2e.py --mode audit
```

After two duplicate deterministic smoke runs, require exact saved token
trajectories with:

```bash
uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode compare-trajectories \
  --base-run-dir /results/runs/<first-run> \
  --run-dir /results/runs/<second-run>
```

Each attempt writes an `/results/runs/<UTC>_<source-commit>` bundle
plus `/results/latest_run.json`; the audit receives that exact run directory,
so a retry cannot accidentally pass using stale artifacts. New runs record a
SHA-256 of all mounted source/config/test files and the git dirty flag, rather
than treating HEAD as sufficient identity. Download the latest
lightweight publication evidence with:

```bash
bash scripts/download_modal_evidence.sh
```

The downloader does not copy model or checkpoint tensors. The remote audit
records SHA-256 and size for the rollout dump, train dump, actor/critic gradient
files, and checkpoint trackers, plus the total checkpoint-tree size and file
count. The final report builder rejects missing or inconsistent inventory.

### Measured live result

Run `20260717T191232Z_efd6e8a7e06b` completed one joint PPO update in 354.5
seconds using actor 1 GPU + critic 1 GPU + rollout 2 GPUs. The independent
audit found 16 trainable samples in four logical rollouts, including three
complete execution-summary-execution paths. All four groups matched an
independent cross-trajectory GAE calculation within `6.99e-6`; actor and critic
gradient norms were `43.06` and `3825.26`; and the post-update checkpoint tree
contained 11 files. All 11 audit checks passed.

This is an integration and numerical-correctness result, not an LLM capability
result: the batch's task rewards were zero, and one update cannot establish a
benchmark improvement. The separate 96-step multi-seed experiment provides
the repository's causal learning evidence. See
[`results/final_e2e_report.md`](../results/final_e2e_report.md) for identities,
hashes, and the exact claim boundary.

A later calibrated pilot at peak context 1024 obtained real post-compaction
rewards. Over five updates at seed 7, Full produced `7/40` successful on-policy
logical rollouts versus `5/40` for summary-loss-masked. Both final updates
passed the numerical/gradient/checkpoint audit. All successes were
`latest_update`; both arms scored `0/23` on the reward-critical `early_fact`
subset. This is a live compacted reward-path result, not proof of learned
summary retention or held-out improvement; see
[`reports/modal_scale_pilot_20260718.md`](../reports/modal_scale_pilot_20260718.md).

The deterministic sampling path has since been validated with two independent
one-update 4×A10 runs: all eight saved token trajectories and all 183 derived
request seeds match exactly. A full common-random-number continuation then
compared no KL with actor k3 reference KL `0.05` from the same iteration-51
checkpoint. The KL arm scored 19/60 on deterministic dev-60 versus 26/60 for
no KL, so the prior KL advantage did not replicate. An independent no-KL rerun
scores 25/60; both runs beat frozen-base 14/60 in paired tests. This is a
same-seed replicated candidate whose task-type composition still varies.

The next deterministic eight-update pair resumes the independent seed-17
checkpoint. Its first update matches all tokens, value/advantage diagnostics,
and critic metrics exactly before the objectives diverge. No KL scores 29/60
and KL `0.05` scores 32/60 versus frozen-base 14/60. The direct KL comparison
is not significant (`+6/-3`, `p=0.5078`) and the direction reverses relative to
seed 23, so no KL remains the default. The no-KL result itself now clears the
second-model-seed gate for early-fact/latest-update retention. Ordered-plan is
still 0/20 and requires a full-context learnability control. See
[`reports/modal_deterministic_sampling_20260719.md`](../reports/modal_deterministic_sampling_20260719.md)
and
[`reports/modal_deterministic_seed17_kl_replication_20260719.md`](../reports/modal_deterministic_seed17_kl_replication_20260719.md).

After the value fix, run
`20260718T162835Z_98769ceffc76_summary_loss_masked_s17` completed a bounded
masked-summary update in 353.1 seconds. Eleven sampled summary segments had
actor mask zero while remaining critic-enabled; independent GAE parity was
`5.36e-6`. Two critic steps completed, with value loss decreasing from `6.4666`
to `5.7646`; every one of the 12 runtime gates passed. This is wiring evidence,
not a capability result. See
[`reports/value_function_fix_20260718.md`](../reports/value_function_fix_20260718.md).

The later ordered-plan phase-2 experiment is seed-sensitive. Seeds 23 and 29
improve dev20 from `8/20` to `16/20` and `15/20`, but seed 37 regresses to
`6/20` and scores `2/20` on the already-opened ordered-plan test20. The exact
seed-37 reward-gated counterfactual sees zero positive tasks in all eight joint
batches, performs `0/40` actor/critic updates, and remains exactly equal to SFT
on deterministic dev20 (`8/20`, `+0/-0`). Its dedicated remote audit passes 11
checks, including live compaction, absent actor gradient, finite critic
gradient, all critic steps, and aligned iteration-19 trackers. Because the
actor path is skipped, slime emits no actor debug train dump; the audit records
GAE parity as unavailable instead of inferring it. This validates a safe no-op,
not reward-effective learning.

Phase 3 keeps that gate and exposes `--rollout-batch-size` as a recorded
rollout/global-batch setting. It uses 24 rather than 8 based only on the pooled
frozen-actor warm-up rate (`12/288` positives): the approximate chance that at
least four of eight actor-phase batches contain reward rises from 17.4% to
88.2%. Its profile selects the fresh train-only
`data/synthetic_phase3/ordered_plan_train.jsonl`; the fixed settings and
locked-test-open rule are in
[`configs/phase3_reward_bearing.json`](../configs/phase3_reward_bearing.json).
All three phase-3 seeds clear the reward-bearing training gate with `4/8`,
`7/8`, and `6/8` actor-updated batches and exactly 40 critic steps. Their
fresh-dev ordered-plan scores are `31/60`, `41/60`, and `36/60` against SFT
`22/60`. The first and diagnostic third seeds pass every per-seed gate; the
second misses only the invented-plan-token guardrail. The strict preregistered
first-two rule therefore keeps locked test closed. See
[`reports/modal_phase3_reward_bearing_results_20260719.md`](../reports/modal_phase3_reward_bearing_results_20260719.md).
Evaluate the new dev namespace explicitly with:

```bash
uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode evaluate --arm full \
  --checkpoint-run-dir /results/runs/<phase3-run> \
  --checkpoint-iteration 19 \
  --dataset-name synthetic_phase3 --split dev \
  --task-type ordered_plan --num-tasks 60 \
  --plan-example-hint --deterministic-rollout --rollout-seed 42 \
  --confirm spend_modal_credits
```

The evaluator records both the dataset name and full source-file SHA256. Do
not substitute `--split test` until the preregistered two-seed dev gate passes.
Export the readable trace and its summary-quality report into that immutable
evaluation directory with:

```bash
uvx --from modal modal run integrations/slime/modal_e2e.py \
  --mode eval-trace \
  --eval-dir /results/evaluations/<evaluation> \
  --confirm spend_modal_credits
```

This writes both `eval_trace.json` and `summary_quality.json`; the command fails
if either artifact cannot be produced.

## 6. Upstream changes still worth making

The cleanest slime contribution would add explicit training-side segment
metadata:

```text
logical_rollout_id
segment_index
segment_kind = execution | summary
optimized_token_count
```

`rollout_id` already covers the first field. `Sample.index` is the current
out-of-tree ordering channel because `train_metadata` is not passed through
`_split_train_data_by_dp` to the advantage hook. Transporting it directly
would make trace audits clearer.

More importantly, slime should optionally keep every compact sibling on the
same data-parallel rank or compute custom advantages before DP partitioning.
That would remove the present DP=1 restriction.

A second, larger upstream change could register `compactionrl` as a built-in
advantage estimator. Keeping it as a custom hook first is safer: it allows the
paper ambiguities around lambda and boundary bootstrapping to be ablated before
locking an API.

### Actor-only summary-quality auxiliary

The optional
`compactionrl_summary_fidelity_auxiliary_coefficient > 0` path transports a
bounded summary-fidelity score through `Sample.train_metadata`. At each
compaction order it subtracts the mean score of the *other* logical rollouts
in the batch and adds the scaled offset only to actor-enabled summary tokens.
It is applied after task-trajectory admission. Consequently imperfect
summaries can receive a direct policy-gradient signal even when their task GAE
is gated, while execution advantages and all critic returns remain unchanged.

This is an engineering ablation, not a setting disclosed in the GLM-5
CompactRL report. The pinned patch explicitly transports `metadata` through
the DP split because upstream slime does not currently expose it to custom
advantage hooks.

### Actor-only token credit and causal support

The framework-neutral adapter also accepts an exact response-shaped
`compactionrl_summary_token_credit` vector. slime transports it in
`train_metadata`; the actor hook validates it against the loss mask, multiplies
it by `compactionrl_summary_token_credit_coefficient`, and adds it after task
GAE. Execution offsets and critic targets remain zero/unchanged.

The ordered-plan implementation assigns length-normalized occurrence credit:
the first supported milestone is `+1`, while repeated or unsupported
occurrences are `-1`. Optional coverage-stop credit applies a bounded
non-positive value to otherwise-uncredited tokens after all observed
milestones have appeared. Phase 16 showed why this must remain actor-only:
the heuristic is useful for local policy shaping but is not the task return the
critic should estimate.

Phase 17 adds optional marker-gated causal support without changing event mass:

```yaml
compactionrl_negative_event_prefix_fraction: 0.75
compactionrl_maximum_negative_event_prefix_tokens: 8
compactionrl_negative_event_prefix_markers: "MILESTONES:|MILESTONE|ORDERED PLAN:|PLAN:"
```

For a negative occurrence, the rollout considers only zero-credit sampled
tokens after the preceding plan occurrence and before the current one. It
relocates 75% of the event's `-1` mass only when the exact decoded candidate
contains a declared structural marker. Otherwise the full `-1` stays on the
occurrence. This prevents generic punctuation or JSON values from receiving
causal credit. The feature is task-specific and opt-in; downstream frameworks
can supply different marker vocabularies or leave it disabled.

Use
`compactionrl_plan_example_dense_failure_perfect_fidelity_causal_prefix.yaml`
as the integrated example. The saved-rollout audit records exact token
positions, token IDs, decoded candidates, marker decisions, and mass
conservation. The critic contract is unchanged: task returns and
cross-trajectory GAE remain the only value targets.

The first live Phase-17 attempt passed mechanism checks but its planned
Phase-16 pairing was invalid because the launcher routed it to `synthetic`
instead of `synthetic_phase10`. A single corrected remediation then matched all
48 Phase-16 trajectories exactly. It changed only actor token-credit offsets:
task advantages after removing those offsets agree within `8.01e-10`, while
critic metrics are exactly invariant. The actor gradient norm changed by only
`-0.0588%`, so evaluation and scale-up remain closed. See the Phase-17
postmortem for the exact claim boundary and the small coverage-tail overlap.

## 7. Validation and pre-flight audit

Run the pinned source and real-`Sample` compatibility probe:

```bash
python3 scripts/check_slime_compat.py --slime-root /path/to/slime
```

The committed `results/slime_compatibility.json` records all pinned source
contracts plus a runtime construction of three siblings using upstream's real
`slime.utils.types.Sample` class.

Before expensive training, dump one live logical rollout and verify:

```text
segment order:        execution, summary, execution, ...
same rollout_id:      yes
same terminal reward: yes
summary sampled mask: ones
masked-arm actor mask: zeros, sibling retained
masked-arm critic mask: ones
summary copied mask:  zeros
tool observations:    zeros
N_after:              enabled tokens in later siblings only
global loss mode:     calculate_per_token_loss=true
critic values:        present for every enabled token
```

Then run a one-batch actor/critic step with saved rollout data and compare the
hook output against `src/compactionrl/advantages.py` on CPU-exported values.
Only after this numerical parity test should long-context sandboxes be enabled.

## 8. Versioned experiment matrix

Keep these arms under the same dataset, prompts, scaffold, verifier, and peak
context:

| Arm | Compaction in train | Summary loss | Token loss | Cross GAE |
| --- | --- | --- | --- | --- |
| Base + inference compaction | no | no | n/a | no |
| PPO without compaction | no | no | yes | no |
| Compaction, frozen summary | yes | no | yes | yes |
| CompactionRL without token loss | yes | yes | no | yes |
| CompactionRL without cross GAE | yes | yes | yes | no |
| Full CompactionRL | yes | yes | yes | yes |

Also evaluate the base and trained checkpoints with compaction disabled. This
exposes the protocol-specific train/test mismatch rather than hiding it.

The implemented 4096-token base-model learnability control is:

```bash
uvx --from modal modal run --detach integrations/slime/modal_e2e.py \
  --mode evaluate --arm base --split dev --num-tasks 60 \
  --full-context --deterministic-rollout --rollout-seed 42 \
  --confirm spend_modal_credits
```

`--full-context` selects `compactionrl_full_context.yaml`, expands the
SGLang/evaluation limit to 4096 tokens, and records
`evaluation_profile=fullctx4096`. It is not a CompactionRL arm:
`compactionrl_max_compactions=0` must produce zero summary segments and zero
compacted tasks.

Add `--plan-schema-hint` only for the versioned grammar calibration. With
`--full-context` it selects `compactionrl_full_context_plan_schema.yaml`;
without it, evaluation uses `compactionrl_plan_schema.yaml` under the normal
`1024 x 4` compaction budget. The hint contains placeholders and the `>`
separator but never the verifier-private milestone values. Do not mix hinted
and unhinted scores in a paired capability comparison.
