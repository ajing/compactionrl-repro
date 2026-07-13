# Integrating the reproduction with slime

This guide targets public `THUDM/slime` at commit
`680824dd5e01a2e83750bf87fc366ec6fa98766c` (2026-07-07). Pin a tested commit;
the framework is moving quickly. The included hook has not been run on a live
Megatron/slime cluster in this repository; treat it as an integration prototype
until the one-batch parity check in section 7 passes.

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

- Return siblings in chronological order. The adapter must currently infer
  `segment_index` from list order because public slime does not transport a
  dedicated segment index into advantage computation.
- The summary-generation response has mask one. Its later copied appearance in
  the resume prompt has mask zero.
- Tool/environment text and preserved recent-tail messages have mask zero.
- Keep the tool call and its observation in the same atomic history step.
- Assign the task reward to every sibling; the advantage hook places it at each
  segment's final enabled token before applying the cross-trajectory shift.
- Preserve behavior log-probabilities from sampling. Do not decode and
  re-tokenize the response to reconstruct training targets.

## 3. Advantage hook

Make this repository importable on every actor and critic worker, then add:

```bash
--advantage-estimator ppo \
--custom-advantage-function-path compactionrl.adapters.slime:compactionrl_advantages \
--calculate-per-token-loss
```

The hook:

1. groups samples by `rollout_ids`;
2. counts enabled tokens from the full loss masks;
3. computes local GAE on enabled positions;
4. applies `(gamma * lambda_s) ** N_after`;
5. scatters corrected advantages/returns back into response-shaped tensors;
6. gathers/slices response tensors when context parallelism is greater than one.

It defaults to length-adaptive lambda with `alpha=1.5`. A custom slime config
may inject:

```yaml
compactionrl_length_adaptive_lambda: true
compactionrl_alpha: 1.5
```

Set the boolean false to use slime's fixed `--lambd` for an ablation.

## 4. Rollout controller sketch

Use `CompactionController` inside the agent loop but count tokens with the
served model's actual chat template:

```python
controller = CompactionController(
    CompactionConfig(
        context_budget=64 * 1024,
        trigger_threshold=10_240,
        keep_recent_steps=2,
        max_compactions=3,
    ),
    token_counter=count_rendered_chat_template_tokens,
)

while not done:
    history = controller.history(system_prompt, original_instruction, steps)
    if controller.should_compact(history, compactions_used=compaction_count):
        summary_output = await sample_same_policy(controller.summary_prompt(history))
        segments.append(export_summary_sample(summary_output))
        resumed = controller.reconstruct(
            system_prompt=system_prompt,
            summary=summary_output.text,
            steps=steps,
        )
        active_messages = resumed.messages
        compaction_count += 1
    else:
        action_output = await sample_same_policy(active_messages)
        observation = await environment.step(action_output)
        steps.append(HistoryStep(action_output.message, observation.message))
        append_to_current_execution_segment(action_output, observation)
```

The production loop must additionally handle terminal actions, timeouts,
invalid tool calls, maximum turns, logging, and sandbox cleanup.

## 5. Minimal launch delta

Start from a known-working slime PPO launcher, not the public GLM-5.2 GRPO
script. The algorithm-specific delta is conceptually:

```bash
ROLLOUT_ARGS+=(
  --custom-generate-function-path your_package.compaction_rollout:generate
  --rollout-batch-size 128
  --n-samples-per-prompt 1
  --rollout-max-context-len 65536
  --rollout-max-response-len 10240
)

PPO_ARGS+=(
  --advantage-estimator ppo
  --custom-advantage-function-path compactionrl.adapters.slime:compactionrl_advantages
  --calculate-per-token-loss
  --gamma 1.0
  --eps-clip 0.2  # assumption; the paper does not disclose epsilon
)

CRITIC_ARGS+=(
  --critic-load /path/to/critic_checkpoint
  --critic-lr 3e-6
  --num-critic-only-steps 50
)
```

Do not treat the illustrative epsilon, gamma, or framework defaults as reported
paper settings. Record them as reproduction assumptions.

## 6. One upstream change worth making

The cleanest slime contribution would add explicit training-side segment
metadata:

```text
logical_rollout_id
segment_index
segment_kind = execution | summary
optimized_token_count
```

`rollout_id` already covers the first field. Public slime's `Sample` also has
`train_metadata`, but the audited `_split_train_data_by_dp` key list does not
transport `metadata` to the train-side advantage function. Passing it through
would remove the adapter's ordering assumption and make trace audits much
easier.

A second, larger upstream change could register `compactionrl` as a built-in
advantage estimator. Keeping it as a custom hook first is safer: it allows the
paper ambiguities around lambda and boundary bootstrapping to be ablated before
locking an API.

## 7. Pre-flight audit before expensive training

Dump one logical rollout and verify:

```text
segment order:        execution, summary, execution, ...
same rollout_id:      yes
same terminal reward: yes
summary sampled mask: ones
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
