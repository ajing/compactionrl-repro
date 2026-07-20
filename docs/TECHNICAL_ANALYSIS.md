# Technical analysis: GLM-5.2, CompactionRL, and reproducibility

Research snapshot: 2026-07-13.

## 1. First untangle the documents

There is not one self-contained "GLM-5.2 technical report" that specifies this
algorithm. The public evidence is split across three artifacts:

1. The [GLM-5.2 model card](https://huggingface.co/zai-org/GLM-5.2) and
   [release blog](https://huggingface.co/blog/zai-org/glm-52-blog) describe the
   1M-token model, IndexShare, coding/long-horizon positioning, and evaluations.
   The model card cites the earlier GLM-5 report.
2. The [GLM-5 technical report](https://arxiv.org/abs/2602.15763) describes the
   broader asynchronous agent-RL stack: slime, generation/training decoupling,
   token-in/token-out capture, direct double-sided importance-sampling masks,
   stale-sample filtering, and multi-task rollout services.
3. The separate [CompactionRL paper](https://arxiv.org/abs/2607.05378) gives the
   compaction algorithm and states that it was deployed in the RL pipeline for
   training GLM-5.2.

So the reproducible target is **CompactionRL on top of public slime**, not the
entire GLM-5.2 recipe.

## 2. What CompactionRL changes

Ordinary agent PPO assumes that the conditioning representation of a rollout
grows without being rewritten. Context compaction breaks that assumption. One
logical episode becomes several independently materialized training sequences:

```text
execution_0 -> summary_0 -> execution_1 -> summary_1 -> execution_2 -> reward
```

Each resumed sequence contains a generated summary as *prompt context*, while
the original summary-generation sequence contains those same tokens as
*actions*. A correct implementation therefore separates semantic continuity
from gradient provenance.

### 2.1 Rollout transition

The paper models an interaction step as the atomic pair
`z_i = (assistant action a_i, environment observation o_i)`. With context budget
`C`, compaction triggers when:

```text
C - token_length(h_t) < T_comp
```

The same policy samples a summary from `h_t + q_sum`. The resumed history is:

```text
system + resume_template(summary) + newest k atomic steps
```

The paper uses `k=2`, reducing it when necessary. Keeping action and observation
atomic prevents the resumed agent from seeing a tool call without its result or
a result without the call that produced it.

### 2.2 Joint summary and execution learning

Every execution segment and summary segment from one logical task receives the
same final task reward. There is no separate ROUGE-like or judge-based summary
reward. This is a strong design choice:

- It optimizes summaries for downstream usefulness, not generic faithfulness.
- It avoids a hand-designed summary metric that can be gamed.
- It creates a very delayed, high-variance signal for early summaries.
- A bad summary is punished only insofar as it lowers eventual task success.

The summary is therefore part of the policy, not an external memory service.

### 2.3 Why token-level normalization matters

Let `M` be all enabled assistant-token positions in the batch. The paper's PPO
loss is one global mean:

```text
L = -(1 / |M|) * sum_token min(rho * A, clip(rho) * A)
```

If instead each segment is averaged and the segment losses are averaged, a
short summary and a long execution trace receive equal total weight. A rollout
that compacts more often also contributes more segment means. Token-level
normalization removes this segment-count artifact. It does **not** make every
logical rollout equally weighted; longer optimized trajectories contribute
more tokens. That distinction should be explicit in any framework adapter.

### 2.4 Cross-trajectory GAE

For segment `s`, local GAE is computed as though the segment terminated:

```text
A_local[s,i] = sum_l (gamma * lambda)^l * delta[s,i+l]
```

Let `N_after[s]` be the number of optimized tokens in later segments of the same
logical rollout. The paper applies:

```text
A_hat[s,i] = (gamma * lambda) ** N_after[s] * A_local[s,i]
```

With a zero critic and one copied terminal reward at the end of each local
segment, this restores the same reward-distance coefficient as a single
concatenated trajectory. The tests in this repository verify that property.

With a learned critic it is not exact full-trajectory GAE. It scales every
local TD residual, not only the terminal reward, and it bootstraps each segment
at a local terminal boundary rather than from the value of the next
reconstructed context. The paper acknowledges that cross-trajectory GAE is an
approximation.

### 2.5 Length-adaptive lambda has an interpretable effect

The disclosed rule is:

```text
lambda(l) = 1 - 1 / (alpha * l), alpha = 1.5
```

For large `l`, one segment-length of discount is approximately:

```text
lambda(l)^l ~= exp(-1 / alpha) ~= 0.5134
```

This makes the effective cross-segment decay roughly invariant to segment
length: a signal about one average segment away is halved. Two important
ambiguities remain:

- Is `l` the optimized-token count, full response length, or logical rollout
  length?
- If every segment has a different lambda, which lambda should discount the
  later segments in `N_after`?

This repo defaults to the most literal implementable reading: optimized-token
length per segment and that segment's lambda for its whole correction. The API
accepts explicit lambdas so alternatives can be ablated.

## 3. What the experiments establish

The paper trains on open SWE-Dev data with slime and evaluates through Harbor
and the Terminus-KIRA scaffold. Reported settings:

| Item | GLM-4.7-Flash | GLM-4.5-Air-SFT |
| --- | ---: | ---: |
| Model size | 30B total / 3B active | 106B total / 30B active |
| Peak context during RL | 64k | 80k |
| Maximum compactions | 3 | 3 |
| Effective compacted budget | 64k x 4 | 80k x 4 |
| Max tokens per assistant response | 10,240 | 10,240 |
| Trigger remaining-budget threshold | 10,240 | 10,240 |
| Global batch | 128 | 128 |
| Group size | 1 | 1 |
| Actor learning rate | 2e-6 | 2e-6 |
| Critic learning rate | 3e-6 | 3e-6 |
| Critic pretraining | 50 steps | 50 steps |
| Critic:actor updates per batch | 2:1 | 2:1 |
| Default recent tail | 2 atomic steps | 2 atomic steps |

Evaluation uses temperature 1.0, top-p 1.0, up to 250 interaction turns, at
most three compactions, 200 randomly sampled SWE-bench Verified tasks, the full
Terminal-Bench 2.0 set, and the mean of two evaluation runs.

### 3.1 Main compacted-evaluation results

| Model | Base | No-compaction PPO | CompactionRL |
| --- | ---: | ---: | ---: |
| 30B SWE-bench Verified | 50.5 | 48.0 | **56.0** |
| 30B Terminal-Bench 2.0 | 13.4 | 12.4 | **20.2** |
| 106B SWE-bench Verified | 59.8 | 62.5 | **66.8** |
| 106B Terminal-Bench 2.0 | 21.4 | 23.6 | **24.5** |

These support a narrow claim: when evaluation itself uses compaction under the
same peak context, compaction-aware RL beats the tested baselines. They do not
show that CompactionRL is universally better. On some single-window settings it
is worse, consistent with a train/test mismatch.

### 3.2 Most informative ablations

For the 106B model under compacted evaluation:

| Variant | SWE-Verified | Terminal-Bench 2.0 |
| --- | ---: | ---: |
| Full CompactionRL | **66.8** | **24.5** |
| Without token-level loss | 60.0 | 21.3 |
| Without cross-trajectory GAE | 63.0 | 22.5 |

The normalization ablation is larger than the GAE ablation. That suggests that
correct sample weighting may be at least as important as the novel credit
correction.

Training summaries also matters. At 106B, enabling summary loss improves the
compacted result from 64.5 to 66.8 on SWE and from 21.5 to 24.5 on Terminal.
At 30B, the Terminal gap is much larger (12.4 to 20.2), though only two eval
runs make fine-grained variance claims unsafe.

## 4. Critical reading

### 4.1 PPO is useful, but variable segment count does not logically forbid GRPO

The paper argues that variable numbers of segments make group-wise methods
ill-suited. The weighting problem is real if segments are inserted into group
statistics as independent samples. But another design could compute one
group-relative advantage per complete rollout, broadcast it to that rollout's
segments, and use one token-normalized loss. That would still lack a learned
token-level value function and the proposed temporal correction, but variable
`K` alone does not make group-relative learning impossible. The strongest
reason for PPO here is the critic-based temporal signal, not only data shape.

### 4.2 Summary reward is causally clean but statistically hard

One outcome reward avoids proxy objectives, yet a summary may be excellent and
still receive zero because later execution fails for another reason. Conversely,
a lossy summary may receive one if the recent tail is sufficient. The method
depends on enough repeated tasks and critic quality to separate these effects.

### 4.3 Compaction changes the task distribution

The model is trained to act from a synthetic resume message. Disabling
compaction at test time is out of distribution; changing the summary prompt,
tail length, or agent scaffold can also be out of distribution. The summary
protocol is part of the learned environment contract and must be versioned like
a tool schema.

### 4.4 The public results are promising, not a complete reproduction package

SWE-bench uses a random 200-task subset and two runs. The subset IDs, random
seeds, confidence intervals, training steps, and learning curves needed for a
fully powered comparison are not all disclosed. Public baseline numbers also
use different scaffolds and full-benchmark sizes, so they should not be treated
as controlled comparisons; only the paper's same-scaffold rows are appropriate.

## 5. Missing details that block exact reproduction

The paper does not publish all of the following:

- literal `q_sum` and `resume(summary)` prompts;
- tokenizer/chat-template accounting used for the trigger;
- maximum summary length and summary sampling parameters;
- exact SWE-Dev rows, preprocessing, ordering, and train duration;
- exact verifier reward code and timeout-sample policy (a timeout policy appears
  only as commented source text in the arXiv submission);
- PPO clip epsilon, value clip, gamma, KL/reference penalty, entropy coefficient,
  optimizer betas, weight decay, warmup, epochs, and gradient clipping;
- whether length-adaptive `l` counts all response tokens or only optimized ones;
- how variable lambdas interact across segment boundaries;
- critic head initialization details beyond same-checkpoint initialization and
  50 pretraining steps;
- released GLM-4.5-Air-SFT checkpoint used in the 106B experiment;
- SWE-bench random subset IDs/seeds and exact two-run outcomes;
- the internal GLM-5.2 CompactionRL configuration and checkpoints.

The report also uses approximate parameter labels: the CompactionRL abstract
says GLM-5.2 is 750B-A40B, the Hugging Face card reports roughly 753B, while the
public slime launcher filename says 744B-A40B. This is naming/configuration
drift, not an algorithmic contradiction, but exact hardware planning should use
the actual checkpoint configuration rather than the marketing label.

## 6. Reproduction ladder

### Stage A: algorithmic unit reproduction (this repository)

Pass conditions:

- trigger is strict and capped;
- action/observation pairs stay atomic;
- copied context is masked;
- zero-critic cross-trajectory rewards match exact distance coefficients;
- token-level and segment-level reducers diverge on unequal lengths;
- joint summary training beats the frozen-summary toy ablation.

### Stage B: small-model causal reproduction

Use a small open causal LM and a synthetic tool environment where a fact needed
after compaction appears only before compaction. Run these arms:

1. inference-only compaction;
2. PPO with compaction but summary tokens masked;
3. full CompactionRL;
4. full method without token normalization;
5. full method without cross-trajectory correction.

This is the cheapest experiment that can falsify whether summary training helps
retain task-relevant state.

### Stage C: public-stack engineering reproduction

Use GLM-4.7-Flash, slime, SWE-Dev, Harbor, and Terminus-KIRA. Start with a small
SWE-Dev slice and a shorter context/response budget to debug token provenance,
then scale. Do not jump directly to 64k x 4: a rollout bug at that scale is an
expensive data-corruption bug.

### Stage D: paper-scale reproduction

Match the disclosed 30B configuration first. Freeze the dataset snapshot,
containers, agent scaffold, prompts, tokenizer, and model commits. Run at least
three seeds and publish task IDs plus per-run results. Only after the 30B
ablations reproduce directionally should the 106B setting be attempted.

## 7. Required metrics and invariants

Primary metrics:

- Pass@1 under single-window and compacted evaluation;
- success conditional on at least one compaction;
- compaction trigger rate and compactions per logical rollout;
- tool calls and total optimized tokens per logical rollout;
- summary length and post-compaction re-exploration rate;
- overlong, timeout, invalid-tool, and dropped-sample rates.

Correctness invariants:

- all siblings share one logical `rollout_id` and final reward;
- segments remain chronological;
- summary-generation tokens are enabled exactly once;
- copied summary/tail/observation tokens have loss mask zero;
- `N_after` counts enabled tokens, not padded or prompt tokens;
- train and evaluation use the same compaction protocol for the main claim;
- the global loss denominator is the enabled-token count.

## 8. Bottom line

CompactionRL's most valuable idea is not "summarize when full." It is to make
the summary a policy action, preserve exact token provenance across a rewritten
context, and correct the optimization artifacts created when one episode becomes
many trainable sequences. Public slime is now close enough that the method can
be implemented as rollout logic plus an advantage hook. The remaining obstacle
to exact paper replication is recipe disclosure and compute, not a missing
general RL framework.

## 9. Reproduction outcome in this repository

Two distinct experiments now pass, and they answer different questions.

The controlled 96-step memory chain tests whether the summary channel can
learn to preserve a fact that disappears from the two-step recent tail across
three forced context resets. Across seeds 7, 17, and 29, joint CompactionRL
reached 99.69% mean accuracy versus 51.81% for a frozen-summary control, a
47.88 percentage-point gap. This is the causal-learning result, but it is a
small discrete policy experiment rather than an LLM benchmark.

The live public-stack experiment tests whether the implementation actually
runs through pinned slime. After tokenizer/prompt calibration, a bounded
Qwen2.5-0.5B-Instruct pilot ran separate actor, critic, and two rollout GPUs on
four A10s. At seed 7, five Full updates produced `7/40` successful on-policy
logical rollouts versus `5/40` for a summary-loss-masked arm. A task-type audit
found all successes in `latest_update`; both arms scored `0/23` on the
reward-critical `early_fact` tasks. Both final
updates passed independent advantage/return recomputation within `3.0e-6`,
nonzero finite actor/critic gradient checks, compaction-path checks, and
checkpoint inventory. The direction favors summary-token training, but the
single-seed curves are noisy, are not held-out evaluation, and do not yet show
LLM retention of an early fact through summary. This proves a live compacted
sparse-reward training path rather than capability improvement or the paper's
GLM-scale benchmark gains.

Subsequent work repaired two experiment-level confounders. Actor and critic now
save to role-isolated checkpoint directories, and summary-loss masking affects
only the actor while the critic still learns a value target for the sampled
summary state. A resumed 60-rollout run also uses the report's 50-step critic
warm-up and two critic updates per actor update. These changes make saved-model
evaluation and the value ablation meaningful; they do not by themselves prove
capability improvement.

The strongest current LLM experiment uses deterministic SGLang request seeds
to compare two continuations from the same iteration-51 actor and critic. All
64 task IDs match, and all eight update-52 token trajectories match exactly
before the objectives diverge. Actor reference KL `0.05` fails this controlled
replication: its dev-60 score is 19/60 versus 26/60 for no KL (`+3/-10` from
the KL arm, exact McNemar `p=0.0923`). The earlier 21/60 KL result therefore
remains a documented observation that did not pass its planned replication
gate.

The no-KL checkpoint itself scores 26/60 versus 14/60 for the frozen base,
including 10/20 versus 2/20 early-fact tasks. The paired result is `+15/-3`
with `p=0.00754`. An independent same-seed rerun scores 25/60 versus base
14/60 (`+15/-4`, `p=0.0192`) and raises early-fact accuracy to 16/20. The
aggregate gain is therefore robust to one independent GPU rerun, although its
early/latest composition and value diagnostics vary materially. Both repeats
remain 0/20 on ordered-plan; a second model seed was still required at that
stage before treating the retention result as replicated.

The residual divergence is now addressed at the framework level. The pinned
slime checkout's separate `--deterministic-mode` recipe, deterministic
Transformer Engine algorithms, NCCL Ring reduction, and cuBLAS workspace
configuration are exposed through an opt-in launcher flag. Two independent
2-update 4×A10 jobs match all 16 token trajectories, both actor updates, four
critic updates, and all value diagnostics exactly. This establishes a clean
optimizer-control path through two updates.

The subsequent eight-update seed-17 KL pair passes that scale test. On update
60, all eight trajectories, all recorded value/advantage diagnostics, and both
critic steps match exactly; actor PG metrics match until the KL arm adds its
configured k3 term. No KL then scores 29/60 versus frozen-base 14/60
(`+17/-2`, `p=0.000729`). Together with seed-23 no KL at 26/60 versus 14/60,
this replicates synthetic early-fact/latest-update retention across two model
seeds. KL `0.05` is heterogeneous: 32/60 versus no-KL 29/60 on seed 17, but
19/60 versus 26/60 on seed 23. It remains an ablation, not the default. All
arms are still 0/20 on ordered-plan, so a full-context learnability control is
required before interpreting that failure as a CompactRL optimization limit.

That 4096-token no-compaction control scores 40/60: the frozen base solves all
20 early-fact and all 20 latest-update tasks, but no ordered-plan task. The
control has zero compactions, summary tokens, and truncations. Readable traces
show that every plan attempt invents a verbose `audit_records` array rather
than the requested single `plan` string; 18/20 then loop on invalid commands.
This localizes the remaining failure to output schema/grammar before CompactRL
credit assignment. A versioned plan-schema hint states the representation but
not the milestone values; the default reproduction prompt remains unchanged.

That minimal schema hint removes invalid commands but leaves ordered-plan at
0/20. All outputs now use valid JSON with a `plan` key; ten say `1,2,3`, four
copy `FIRST`, and six select audit-record text. The next bounded calibration is
a single fake-value demonstration of milestone extraction. If it fails, use a
small grammar SFT and keep summary generation out of the supervised targets.

The fixed fake-value demonstration produces only 1/20 exact matches under the
audited full-context control. Prompt calibration therefore stops. The grammar
warm-start uses 80 train-only ordered-plan transcripts. An initial
terminal-only attempt is sharply non-monotonic: update 10 fails 0/20, update 20
passes 20/20, and update 30 fails 0/20 even with the complete uncompressed
transcript. The update-20 checkpoint is therefore selected by capability gate,
not final training loss. The late collapse is protocol forgetting caused by
masking every legal action while continuing to optimize terminal JSON. A
corrected recipe supervises both legal `next` actions and terminal JSON at a
lower learning rate to seek a wider stable window. It still never supervises a
compact memory summary. Any passing checkpoint is a shared prerequisite, not a
CompactRL treatment: the frozen compacted baseline and subsequent CompactRL
actor/critic start from the identical selected iteration.

The corrected protocol-BC run is stable across its saved interval: updates 10,
20, and 30 all score 20/20 under the audited no-compaction gate with zero
invalid commands. Following the earliest-passing rule, update 10 is selected.
On the exact same 20 held-out task IDs, enabling compaction reduces accuracy to
8/20. All tasks compact, mean compactions are 1.55, and invalid/truncated rates
remain zero. The 12 paired regressions (`p=0.000488`) isolate summary-state
transfer without collapsing the training distribution to all-zero reward.

The subsequent live SFT-to-RL smoke identified a separate value-prior issue.
When slime created a missing scalar critic head with its default random normal
initializer, an eight-task all-zero-reward batch produced mean value `0.9747`,
critic gradients up to `785.3`, and actor gradient `47.8`. This is not useful
credit assignment: the actor update is induced by an arbitrary value prior.
The CompactRL role config now zero-initializes only a missing warm-start head;
normal actor/critic resume retains the learned head. On a deterministic replay
whose eight complete trajectories match the control digests exactly, values,
returns, advantages, boundary discontinuity, two critic losses/gradients, and
actor policy gradient all become exactly zero. A dedicated 19-check safety
audit records this neutral-value invariant before phase-2 scale-up.

The first 12-rollout phase-2 pilot confirms live learning signals without a net
held-out gain. It collects seven positive tasks, completes eight actor and 24
critic updates, and passes independent GAE parity within `6.47e-7`. The final
actor scores 7/20 versus the frozen compacted baseline's 8/20: three tasks
improve and four regress. The mean summary length grows from 80.65 to 109.15
tokens, and regression traces replace previously complete milestone memories
with repetitions of the first milestone. Critically, all four nominal critic
warm-up batches had zero reward, leaving the value function neutral until the
first policy update. The next controlled setting therefore uses 12
frozen-actor critic batches and reduces the actor learning rate rather than
treating update count alone as a sufficient value warm-up. The earlier estimate
of seven warm-up positives was not transferable: this pilot's actor changed
after update 3, so later rewards were on-policy for a different actor.

The 20-rollout follow-up observes three actual positives during the 12-batch
critic-only phase, then seven positives during eight joint batches. Its final
actor scores 16/20 against the frozen compacted baseline's 8/20 on the same
ordered-plan dev20 set. Paired outcomes are nine improvements and one
regression (exact McNemar `p=0.0215`). Summary milestone recall rises from
56.10% to 93.90%, all-seen preservation from 45.16% to 87.10%, and invented
plan tokens fall to zero. The value path stays bounded: value clip fraction is
always zero, actor gradient peaks at `3.44`, critic gradient at `24.07`, and
independent GAE parity is within `3.49e-8`. Because dev20 informed the recipe,
the result is a positive single-seed demonstration rather than a confirmatory
capability estimate; independent-seed replication and a fresh locked test set
were still required at that point.

The next two-run gate initially passed. An otherwise identical run with training seed
29 and rollout seed 43 observes five positive tasks during critic-only warm-up
and six during joint training. It completes 8 actor and 40 critic updates,
passes the full runtime audit with independent GAE/return error `5.63e-7`, and
scores 15/20 on the same dev20 profile (`+8/-1` versus baseline,
`p=0.0391`). Critic behavior remains bounded: value clip fraction is zero,
actor gradient peaks at `2.98`, critic gradient at `36.99`, and mean boundary
value gap is `0.00495`.

The pre-existing ordered-plan test split was then evaluated once without
further tuning. Its file SHA256 is
`c6b3c09bb4827e06e346c6deaece71575e947332518604a7843abbb55233c32b`.
The SFT checkpoint scores 6/20, RL seed 23 scores 16/20, and RL seed 29 scores
13/20 under identical deterministic `1024 x 4` compaction. Paired outcomes are
`+10/-0` (`p=0.001953`) and `+8/-1` (`p=0.039063`). Mean compactions are 1.60
for all arms and all invalid, early-submit, and truncation rates are zero.
Readable summary traces show milestone recall of 32.14% for baseline, 95.24%
for seed 23, and 89.29% for seed 29. Correct RL tasks have perfect summary
milestone preservation with no invented or repeated plan tokens. This initially closed
the repository's then-defined two-run small-model long-horizon gate, while
leaving model scale and real-agent benchmark transfer open.

A post-result evaluation on the complete test60 mixture adds an important
guardrail. Aggregate exact match is 34/60 for the SFT baseline, 39/60 for RL
seed 23, and 40/60 for RL seed 29, but paired overall results are not
significant (`p=0.383` and `0.286`). Ordered-plan retains the `6 -> 16/13`
gain. Early-fact changes `9 -> 6/11`, while latest-update changes
`19 -> 17/16`; the latter is a directional regression in both RL seeds. This
does not invalidate the targeted summary-state result, but it rules out calling
the eight-update actor a universal Pareto improvement. Future scale runs need
mixed-task training and per-task-type retention gates.

A third identical-hyperparameter seed changes the robustness conclusion. With
training seed 37 and rollout seed 44, the run observes four positive tasks in
warm-up but only one positive task in the joint phase. It still performs all
eight actor updates because critic-derived advantages can be nonzero on an
all-zero raw-reward batch. The final checkpoint scores 6/20 on dev, 2/20 on
ordered-plan test, and 30/60 on full test. Locked-test summary recall falls to
21.43%, all-seen preservation to 12.50%, while invention and repetition rise
to 15.63% and 28.13%. The fixed phase-2 recipe therefore succeeds in two of
three observed seeds and is not training-seed robust.

An exact seed-37 reward-gated counterfactual separates critic learning from
actor eligibility. The missing critic head is still zero-initialized and the
critic still performs all 40 updates using the normal CompactionRL targets,
but the actor step requires a positive raw verifier reward in the current
batch. All eight joint batches remain zero-positive under the unchanged actor,
so actor/critic update counts are 0/40 and deterministic dev20 remains exactly
equal to SFT at 8/20 (`+0/-0`). A dedicated remote audit verifies live
compaction, absent actor gradients, finite critic gradients, aligned
iteration-19 role trackers, and all critic updates. This is a safety no-op, not
a capability result: reward-bearing actor batches and a newly versioned
dev/locked-test protocol are required before scale-up.

Phase 3 supplies that reward density on a fresh namespace by increasing the
rollout/global batch from 8 to 24 while retaining the raw-reward actor gate.
All three seeds now have at least four reward-bearing actor batches and produce
fresh-dev ordered-plan gains: `22/60 -> 31/60`, `41/60`, and `36/60`. Summary
micro milestone recall rises from `48.37%` to `67.07%`, `74.80%`, and `79.27%`.
This is consistent three-seed mechanism evidence that the cross-trajectory
value/advantage path can credit summaries when the actor actually receives
positive batches.

The strict protocol still fails its first-two-seed confirmation because seed
53 increases the incidence of invented plan tokens in summaries by `6.45`
points versus a preregistered five-point maximum. Seeds 41 and diagnostic 67
pass every per-seed check, but repetition increases in all three actors. The
locked phase-3 test remains unopened. This separates critic correctness from
summary-policy safety: the existing scalar value targets and independent GAE
audits remain valid, while a future engineering phase needs a preregistered
stability constraint rather than a post-dev change to the reproduction critic.

The gated identities and artifact hashes are in
[`results/final_e2e_report.md`](../results/final_e2e_report.md) and the newer
[`reports/modal_scale_pilot_20260718.md`](../reports/modal_scale_pilot_20260718.md).
The current controlled evidence is in
[`reports/modal_deterministic_seed17_kl_replication_20260719.md`](../reports/modal_deterministic_seed17_kl_replication_20260719.md)
and
[`reports/modal_full_context_learnability_20260719.md`](../reports/modal_full_context_learnability_20260719.md).
The completed ordered-plan replication is documented in
[`reports/modal_phase2_replication_locked_test_20260719.md`](../reports/modal_phase2_replication_locked_test_20260719.md).
The current three-seed conclusion and value/actor gate are documented in
[`reports/modal_phase2_seed_sensitivity_reward_gate_20260719.md`](../reports/modal_phase2_seed_sensitivity_reward_gate_20260719.md).

### Phase-7 value-target conclusion

The two-pair phase-7 experiment changes only the shared scalar return from
terminal exact match `y` to `y * q`, where `q` is minimum sampled-summary
plan-token F1. Both candidate critics fit that fractional return: final
actor-batch explained variance is `0.813` and `0.795`, all 72 critic updates
complete per run, and independent GAE/return and reward-reconstruction audits
pass. The candidates still fail both preregistered summary-quality gates.

This localizes the problem to the supplied objective. Multiplication makes
every failed task's terminal target zero regardless of summary fidelity, so
most phase-7 training trajectories provide no direct quality ordering. The
next causal reward ablation should preserve the scalar critic and use a dense
failure cost such as `R = y + q - 1` on fresh data. Full evidence and claim
boundaries are in
[`reports/modal_phase7_fidelity_reward_results_20260719.md`](../reports/modal_phase7_fidelity_reward_results_20260719.md).

### Phase-8 signed-return conclusion and phase-9 value invariant

Phase 8 supplies the missing failure ordering with `R = y + q - 1`, but both
actors collapse: the candidates score `0/60` and `2/60` on fresh dev and emit
2.9- and 5.6-token summaries. This is not a scalar-value implementation
failure. Every reward is reconstructed, all critics complete 72 updates, all
GAE/return audits pass, and final dense values approach the observed negative
returns. Low explained variance when returns concentrate near `-1` should not
be confused with failure to fit their mean.

The implicated boundary is the policy loss. The batch gate admits an actor
update if any logical trajectory has positive raw reward, then retains all
negative trajectories. Negative advantages consequently act like broad
unlikelihood updates on the sampled summary tokens. Phase 9 therefore holds
the value side fixed: both arms compute the same signed returns, enable the
same critic tokens, retain all failed trajectories for critic training, and
run the same two critic steps per batch. Only the candidate zeroes
nonpositive-return actor advantages after GAE; returns and critic-side
advantages are not altered. See
[`reports/modal_phase8_dense_failure_fidelity_results_20260720.md`](../reports/modal_phase8_dense_failure_fidelity_results_20260720.md)
and
[`reports/modal_phase9_dense_actor_routing_protocol_20260720.md`](../reports/modal_phase9_dense_actor_routing_protocol_20260720.md).

### Phase-9 replicated actor rescue and phase-10 threshold invariant

Both Phase-9 pairs cleanly separate critic correctness from actor quality.
Both arms use identical signed rewards, values, returns, loss masks, and critic
targets. The tensor audit finds four positive and 44 nonpositive logical
rollouts in the first matched actor batch; the candidate zeros only the latter
actor advantages while preserving 4,816 critic-enabled tokens and 3,320.82
absolute return mass. On dev, the intervention changes the dense signed
controls' 5/60 and 0/60 exact to 51/60 and 55/60 respectively. The second
matched tensor audit reaches the same conclusion on 46 masked trajectories
while preserving 5,584 critic tokens and 3,731.00 absolute return mass.

Both rescues still fail the preregistered invention and repetition limits. In
training, only 96 of 279 successful candidate trajectories have minimum
summary F1 exactly one; median successful F1 is 0.8571. Thus the `R > 0` actor
route admits successful but imperfect summaries. Phase 10 keeps the scalar
critic and every return invariant, changing only actor admission from `R > 0`
to `R > 0.999`. A generalized cross-arm audit must show that trajectories with
`0 < R <= 0.999` lose only their actor advantages while their critic targets
remain present. The complete replicated result is in
[`reports/modal_phase9_dense_actor_routing_results_20260720.md`](../reports/modal_phase9_dense_actor_routing_results_20260720.md).
This is an engineering ablation, not a reported GLM-5 setting.

Phase 10 now supplies that generalized audit. In Pair 2 update 12, tasks,
trajectories, raw and shaped rewards, values, returns, and loss masks are
identical before routing. The candidate masks exactly one additional
imperfect-success trajectory from the actor while retaining 5,474 critic
tokens and `3537.65681` absolute return mass from its at-or-below-threshold
set. Both arms complete 72 critic steps; despite 291 versus 98 actor-eligible
trajectories, their final value explained variance is 0.7319 and 0.7379. This
confirms that actor admission should be applied after dense return/GAE
construction and must not become critic-data admission.

The quality result is narrower. Pair 1's perfect-fidelity policy scores 54/60
dev versus 57/60 for any-success, and reduces repetition from 93.75% to 37.89%,
but remains above the frozen SFT-relative invention and repetition limits.
Pair 2 was retained as a training and causal replication; its two 2xA10 dev
jobs were not launched after a low-quota warning because Pair 1 had already
closed the locked test. The complete result and claim boundary are in
[`reports/modal_phase10_fidelity_admission_results_20260720.md`](../reports/modal_phase10_fidelity_admission_results_20260720.md).

Phase 11 therefore targets the remaining summary-policy drift without changing
the value function. A separate mask restricts reference `k3` KL to tokens
sampled in summary segments, but its denominator stays the original count of
all actor-enabled tokens. This is important: normalizing by summary tokens
would amplify the effective coefficient whenever summaries are short. The
critic still sees dense execution and summary masks, dense GAE/returns, every
failed or actor-ineligible trajectory, and two updates per rollout batch.
Reference KL never becomes a reward or a value target.

The candidate reuses the exact Phase-10 Pair-2 task stream and completed
perfect-fidelity checkpoint as its historical control, eliminating one
redundant 36-update Modal run. Its implementation and cost ladder are frozen in
[`reports/modal_phase11_summary_only_kl_protocol_20260720.md`](../reports/modal_phase11_summary_only_kl_protocol_20260720.md).
