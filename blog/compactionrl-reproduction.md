# Reproducing CompactRL: What Worked, What Failed, and Why We Did Not Scale

> An auditable reproduction spanning the public algorithm, a 96-step
> long-horizon simulation, integration with public slime, and real Qwen
> actor–critic training. CompactRL works in a controlled long-horizon setting.
> On a small language model, however, value initialization, reward routing, and
> summary credit assignment matter far more than merely getting PPO to run.

## Executive summary

We reproduced the publicly specified core of
[CompactionRL](https://arxiv.org/abs/2607.05378) and integrated it with
[THUDM/slime](https://github.com/THUDM/slime). Public material indicates that
CompactionRL was used in the GLM-5.2 training pipeline, but it does not disclose
a complete recipe for reconstructing the internal run. This repository
therefore does **not** claim to reproduce the paper's 30B or 106B benchmark
scores.

Our evidence supports three narrower conclusions:

1. **The algorithmic path is correct.** The compaction trigger, context
   reconstruction, summary-token provenance, globally token-normalized PPO,
   and cross-trajectory GAE correction have independent tests.
2. **Controlled long-horizon learning works.** On a 96-step memory chain with
   three context resets, joint execution-and-summary training reaches `99.69%`
   mean accuracy, compared with `51.81%` for a frozen-summary control: a
   `47.88` percentage-point gain across seeds `7`, `17`, and `29`.
3. **The real LLM training path works, but stable capability improvement is not
   closed.** On Modal, public slime and Qwen2.5-0.5B complete rollout, actor,
   critic, checkpoint, and deterministic audits. Several targeted experiments
   produce significant gains, but cross-seed robustness, task generality, and
   summary-quality constraints do not all pass at the same time.

The project deliberately does not substitute its best checkpoint for the full
experimental conclusion.

## What “the GLM-5.2 technical report” actually refers to

The public evidence is split across three sources:

1. The [GLM-5.2 model card](https://huggingface.co/zai-org/GLM-5.2) describes
   the model and training pipeline.
2. The [GLM-5 technical report](https://arxiv.org/abs/2602.15763) describes
   asynchronous agent RL and the slime infrastructure in more detail.
3. The [CompactionRL paper](https://arxiv.org/abs/2607.05378) specifies the
   compaction rollout, loss, and cross-trajectory credit equations reproduced
   here.

There is no single public “GLM-5.2 technical report” containing a directly
executable CompactRL recipe. This project implements the intersection of the
three public sources and explicitly separates it from undisclosed prompts,
dataset ordering, reward code, and large-model training settings.

## What CompactRL changes

A conventional agent often compresses its history with an external heuristic
when the context window is nearly full. That permits continued execution, but
the summary is not a policy action and cannot directly receive task credit.

CompactRL turns a long episode into:

```text
execution segment
      ↓ context approaches its limit
summary segment sampled by the same policy
      ↓ reconstruct context
execution segment
      ↓
terminal task reward
```

The reconstructed context is:

```text
system prompt + resume(summary) + the newest k atomic action–observation pairs
```

Four implementation details are especially easy to get wrong:

- **A summary is an action.** Actor loss applies when the policy samples the
  summary.
- **A copied summary is context.** Its later appearance in the resume prompt
  must be masked so that it does not receive loss twice.
- **Tool calls and observations remain atomic.** Splitting a pair corrupts both
  environment state and token provenance.
- **Credit cannot reset at a segment boundary.** A summary token's local GAE
  receives the paper's reward-distance correction:

  \[
  \hat A_{s,i}=(\gamma\lambda_s)^{N_{\text{after},s}}
  A^{\text{local}}_{s,i}.
  \]

We use the specified length-adaptive rule
\(\lambda_s=1-\frac{1}{1.5\,l_s}\) and normalize PPO loss over all enabled
tokens in the global batch, rather than averaging trajectory means.

The full derivation and disclosure gaps are documented in the
[technical analysis](../docs/TECHNICAL_ANALYSIS.md). The concrete framework
contract is in the [slime integration guide](../docs/SLIME_INTEGRATION.md).

### The paper's reported results

These results motivate the reproduction; they are not directly comparable to
our 0.5B synthetic-task experiments.

| Model and benchmark | Base | PPO without compaction | CompactionRL |
|---|---:|---:|---:|
| 30B / SWE-bench Verified | 50.5 | 48.0 | 56.0 |
| 30B / Terminal-Bench 2.0 | 13.4 | 12.4 | 20.2 |
| 106B / SWE-bench Verified | 59.8 | 62.5 | 66.8 |
| 106B / Terminal-Bench 2.0 | 21.4 | 23.6 | 24.5 |

The public 106B compacted ablation is also informative. The full method scores
`66.8/24.5`; removing token-level loss normalization reduces it to
`60.0/21.3`; removing cross-trajectory GAE correction reduces it to
`63.0/22.5`. The method is therefore more than simply allowing the model to
write a summary: both loss reduction and cross-segment credit are material.

## The central design question: what should the value function learn?

This was the easiest place to obtain a training run that appeared healthy while
delivering a corrupted actor signal.

### Default value semantics

CompactRL does not require a critic whose target is “summary quality.” The
default critic still predicts expected **task return**:

\[
V_\phi(s_t)\approx \mathbb E[R_{\text{task}}\mid s_t].
\]

Summary and execution tokens belong to the same terminal-reward chain. We
compute task returns and GAE first, then apply reward-distance correction to
summary advantages across segment boundaries. Compaction changes trajectory
structure and credit distance; it does not change the critic's semantic target.

The implementation maintains these invariants:

- the critic evaluates trainable summary states, while copied context does not
  receive duplicate policy loss;
- execution and summary segments share the terminal task reward;
- critic warm-up may precede actor training, with 50 critic-only steps in the
  public setting;
- actor and critic checkpoints use separate paths;
- when the base checkpoint has no trained scalar value head, the new head is
  **zero-initialized**, not randomly initialized before PPO.

The last issue caused a concrete failure. On an all-zero-reward replay, a
random value head predicted approximately `0.9747`, produced critic gradient
norms as high as `785.3`, and even produced an actor gradient norm of `47.8`.
With zero initialization, the same audit yields exactly zero values, returns,
advantages, and gradients.

### Why later summary-quality signals are actor-only

Phases 7–17 tested fidelity rewards, positive routing, token-local credit,
coverage-stop pressure, and causal-prefix redistribution. The resulting rule
is:

> The task critic learns only the environment-defined task return. Handcrafted
> summary-quality signals are injected as optional actor-only auxiliary
> advantages after task GAE has been computed.

This is a causal boundary, not merely a software preference. A repeated field,
missing milestone, or excess summary token is not itself an environment value.
Mixing such heuristics into returns can produce a critic that accurately fits
the wrong target.

The corrected exact-paired Phase 17 audit validates the boundary. All 48 task
streams, outcomes, and token trajectories match Phase 16 exactly. Every
critic/value metric is bit-identical. Only actor loss and gradient change, by
the small amount predicted by the auxiliary credit intervention.

The current data flow is therefore:

```text
environment reward
    → task return and GAE
    → critic target
    → cross-trajectory correction
    → optional actor-only summary credit
    → PPO actor loss
```

The task critic is not asked to combine task success, summary fidelity, length,
and repetition into a single moving target.

## A long-horizon experiment before renting GPUs

The first gate was a dependency-free, 96-step memory chain:

- each episode lasts 96 steps;
- the context resets three times;
- the agent must preserve early information in a learned summary;
- the joint arm trains both execution and summary decisions;
- the control uses the same actor–critic but freezes the summary policy.

Across seeds `7`, `17`, and `29`:

| Method | Mean accuracy |
|---|---:|
| Frozen-summary control | 51.81% |
| Joint CompactionRL | 99.69% |
| Difference | +47.88 pp |

This is not a language-model benchmark. It answers a narrower causal question:
can terminal reward traverse multiple compaction boundaries and teach an early
summary action to preserve task-critical state? In this setting, yes.

The experiment is in
[`experiments/long_horizon_memory_chain.py`](../experiments/long_horizon_memory_chain.py);
the readable trace and learning curve are in
[`results/long_horizon_memory_chain.md`](../results/long_horizon_memory_chain.md).

## Integrating with public slime

The audited public slime revision is
`fb42ae456fac8166afb604f13b30d22bb3c75053`. It already provides PPO, a critic,
per-token loss, a custom advantage hook, `list[Sample]` fan-out, and agent
adapters. At that revision, it does not provide a directly enabled
“CompactionRL estimator plus rollout.”

The repository therefore uses a thin integration:

- framework-neutral equations live in `src/compactionrl/`;
- rollout and framework adapters live in `integrations/slime/`;
- custom advantages enter through a public extension point;
- a minimal patch is pinned to the audited critic loop;
- every live run records immutable identity, token trajectories, masks,
  advantage/return audits, actor/critic gradients, and role-specific
  checkpoints.

This makes the equations testable without starting a distributed job and
localizes the compatibility surface when slime changes.

### Calibration and controls before the numbered phases

Phases 2–17 did not begin from an unverified GPU stack. Earlier controls
progressively isolated sampling, checkpoint, grammar, and full-context
learnability:

| Experiment | Result | Interpretation |
|---|---|---|
| First five-update scale pilot | Full `7/40`; summary-masked `5/40`; both `0/23` on `early_fact` | E2E path works; no retention evidence |
| Corrected-value three-arm training | 60 updates and 50 critic warm-up steps complete, but actor and critic shared a save directory | Training works; old saved-checkpoint claim invalid |
| Role-specific checkpoint evaluation | Trained `12/60`; base `14/60` | Two actor updates do not improve held-out capability |
| Second seed continuation | Seed 17 `20/60`; seed 23 `12/60`; base `14/60` | Positive result does not replicate across seeds |
| Critic LR `3e-6→1e-6` | Mean value loss roughly halves; score `12→13/60`, `p=1` | Better optimization stability is not capability |
| Reference-KL screen | KL `0.01` scores `14/60` but early-fact falls to `1/20`; KL `0.05` initially scores `21/60` | KL requires paired replication |
| Deterministic sampling | Two independent 4×A10 runs match all eight temperature-1 trajectories and 183 request seeds | Common-random-number comparison is viable |
| Controlled KL replication | No-KL `26/60`; KL `0.05` `19/60` | Initial KL gain is overturned |
| Independent no-KL rerun | Original `26/60`; rerun `25/60`; base `14/60` | Same-seed gain repeats |
| Deterministic optimizer gate | Two independent two-update runs match tokens, actor gradients, and four critic updates exactly | Short optimizer comparisons are auditable |
| Second model seed | Seed 17 no-KL `29/60`; base `14/60`; seed 23 is also positive | No-KL signal appears on two model seeds |
| Full-context control | `40/60`; early/latest each `20/20`; ordered-plan `0/20` | Ordered-plan first has an output-grammar problem |
| Schema hint and fixed example | Ordered-plan remains `0/20` and `1/20` | Prompt patches do not repair the grammar |
| Grammar SFT | Full-context is stable at `20/20`; compacted is `8/20` | A genuine summary-transfer gap is isolated |

Detailed evidence for these runs is available in [`reports/`](../reports/).
The reversal of the initial KL `0.05` result is particularly important:
without a fixed task stream and common sampling randomness, an attractive RL
difference can simply represent two different training trajectories.

## Complete Phase 1–17 result ledger

`PASS` below means that a mechanism or preregistered gate passed. It does not
mean that the paper's model capability has been reproduced.

| Phase | Intervention | Key result | Decision |
|---|---|---|---|
| 1 | First public slime/Qwen live pilot | After five updates, Full `7/40` and summary-masked `5/40`; both arms `0/23` on reward-critical `early_fact` | Path PASS; capability unproven |
| 2 | Reward-bearing CompactRL after grammar SFT | Seed 23 `16/20` vs `8/20`; seed 29 `15/20`; locked ordered-plan `16/20` and `13/20` vs SFT `6/20`; seed 37 regresses to `2/20` | Signal on 2/3 seeds; unstable |
| 3 | Fresh preregistered data, batch 24 | SFT `22/60`; trained seeds `31/60`, `41/60`, `36/60`; one seed fails the invention gate | Do not scale |
| 4 | Actor reference KL `0.01` | KL reduces invention and length, but exact is below no-KL in both pairs: `25 vs 28` and `39 vs 52` out of 60 | KL is not the default |
| 5 | Actor receives only positive-trajectory advantages | With positive samples, `44/60` vs batch-gate `42/60`; without them, both remain `19/60` | Routing works but depends on sparse successes |
| 6 | Scaled positive-advantage experiment | Both seeds underperform batch gate: `50 vs 55` and `48 vs 52` out of 60; repetition is severe | Reject scale-up |
| 7 | Scalar fidelity reward `y·q` | Critic fits correctly, but every failed summary has target zero and remains indistinguishable; no stable gain | Reward is too sparse |
| 8 | Dense signed reward `R=y+q-1` | Candidates collapse to `0/60` and `2/60`, with `2.9/5.6`-token summaries; controls score `53/60` and `55/60` | Negative advantages damage actor |
| 9 | Zero nonpositive advantages for actor only; leave critic unchanged | Rescues the two Phase 8 settings from `5/60` and `0/60` to `51/60` and `55/60` | Establish actor/value routing rule |
| 10 | Admit summary actor loss only when `R>0.999` | Perfect-fidelity `54/60` vs any-success `57/60`; repetition falls `93.75%→37.89%`, but absolute quality gates still fail | Useful constraint; not closed |
| 11 | Summary-only k3 KL `0.01`, original token denominator | `54/60` vs matched no-KL `50/60`; invention `7.53% vs 26.88%`; length `107.58 vs 138.93`; repetition still `65.59%` | Best tradeoff checkpoint; stop scaling |
| 12 | Increase KL from `0.01` to `0.03` | Exact `55/60`, but invention `9.68%`, repetition `82.8%`, and length `131.67` worsen | No full retrain |
| 13 | Actor-only scalar summary-fidelity offset | Exact `57/60`, but invention `13.98%`, repetition `88.17%`, length `134.72` | Scalar credit is too coarse |
| 14 | Local credit for supported and repeated tokens | First attempt exposes sampled-token re-encoding mismatch; repaired retry is blocked by nested-diagnostic logging; no checkpoint | Two engineering faults found |
| 15 | Repair logger and close token-credit update | Actor optimizer PASS; critic target/value tensors unchanged; actor-only eval `55/60` vs Phase 11 `54/60`, `p=1`, with worse quality | Mechanism PASS; capability FAIL |
| 16 | Lower token coefficient plus coverage-stop tail pressure | Dual checkpoints PASS; eval `52/60`, below Phases 11 and 15; repetition and length do not improve | Do not scale |
| 17 | Marker-gated causal-prefix credit with conserved event mass | Corrected exact pair has bit-identical critic metrics; actor loss `-0.0384168→-0.0384282`; gradient norm changes only `-0.0588%` | Mechanism PASS; no eval or scale |

Every number can be traced to a phase report in [`reports/`](../reports/) and a
frozen decision artifact in [`configs/`](../configs/).

## Failures that could have produced false conclusions

### 1. A random value head

The missing critic head was initially random, so even zero reward produced
large advantages. We changed it to zero initialization and added a zero-reward
replay gate.

### 2. A shared actor/critic checkpoint directory

Critic shards saved later replaced actor shards, invalidating an early
saved-checkpoint capability claim. Role-specific paths and checkpoint inventory
are now publication gates.

### 3. Re-encoding text does not reproduce sampled tokens

Phase 14 initially retokenized decoded summary text to locate credit. A real
tokenizer does not guarantee segment-wise decode–encode identity. The repair
aligns against sampled-token prefix decoding and audits every credit offset and
its total mass.

### 4. Logging made valid training look like a failed mechanism

A nested diagnostic could not be serialized by the slime logger. Rollout and
critic work had completed, but the run produced no checkpoint. Phase 15 closed
the mechanism only after the logger was repaired.

### 5. The first Phase 17 run was not an exact pair

The launcher omitted the Phase 17 profile and routed it to `synthetic`, while
Phase 16 used `synthetic_phase10`. The run completed, but it was rejected as
paired evidence. After freezing and testing dataset routing, the corrected run
matched all 48 tasks, outcomes, and trajectories.

These failures show why “RL is unstable” is not a sufficient explanation.
Dataset, sampling, value initialization, checkpoint, and logging errors must be
eliminated before the remaining difference can be called optimization
variance.

## Why we did not scale

Several local results were strong:

- deterministic no-KL seed 23: `26/60` vs base `14/60`, paired `p=0.00754`;
- independent same-seed rerun: `25/60`;
- seed 17: `29/60` vs base `14/60`, paired `p=0.000729`;
- substantial ordered-plan gains on two Phase 2 seeds;
- simultaneous exact, invention, and length improvement in Phase 11.

The stronger negative evidence matters just as much:

- the initial KL `0.05` gain reverses under common-random-number control;
- the first ordered-plan full-context control is `0/20` because of output
  grammar, not memory;
- once grammar SFT reaches `20/20` in full context, compaction reduces it to
  `8/20`, isolating summary transfer as the real problem;
- the third Phase 2 seed fails;
- Phase 3 fails its absolute invention gate;
- most Phase 11–17 interventions improve one metric while damaging repetition,
  invention, or length;
- Phase 17 changes the real actor gradient by only about `0.059%`.

Simultaneously satisfying all criteria is difficult because the current small
model and reward design operate in a multi-objective conflict region. That is
an experimental result, not a reason to lower the criteria. Adding GPUs would
sample the same conflict more expensively.

## Cost discipline

Later experiments used a staged authorization ladder:

1. local analytic or counterfactual gate;
2. tokenizer and dataset preflight;
3. one-update mechanism probe;
4. evaluation only after mechanism and quality gates pass;
5. multi-seed or scaled runs only after evaluation passes.

The conservative GPU cost ceilings for Phases 15, 16, and 17 were approximately
`$0.75`, `$0.69`, and `$1.07`. Phase 17 includes both the rejected
wrong-dataset run and the corrected pair. We did not purchase a Phase 17
evaluation because the exact-paired gradient audit already showed that the
effect was too small.

A cheap run is not justified merely because it costs less than one dollar. It
must answer one question that can change the next decision.

## Reproduction

The core algorithm and long-horizon simulation require no third-party package:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/toy_joint_training.py
PYTHONPATH=src python3 experiments/long_horizon_memory_chain.py
```

Generate and inspect the deterministic synthetic data:

```bash
PYTHONPATH=src python3 scripts/generate_sim_data.py
PYTHONPATH=src python3 scripts/summarize_sim_data.py
```

Validate a pinned slime checkout:

```bash
python3 scripts/check_slime_compat.py --slime-root /path/to/slime
```

For a real Modal run, do not begin with the largest profile. Read the preflight,
evidence-download, and publication-gate sections of the
[slime integration guide](../docs/SLIME_INTEGRATION.md), then select a frozen
profile from [`configs/`](../configs/).

## What should come next

The next step is not to scale Phase 17 unchanged. More promising changes are:

1. keep the task critic pure and train a separate, calibrated summary-quality
   model used only as a constraint or actor-side control variate;
2. represent summaries as structured memory slots so that write, overwrite,
   and stop become explicit actions;
3. begin with tasks already proven solvable in full context, then increase the
   number of compactions through a horizon curriculum;
4. preregister a cross-seed Pareto gate over task success, milestone recall,
   invention, repetition, and summary length;
5. move to a larger model only after the small model exhibits a stable and
   sufficiently large gradient effect.

## Final assessment

The core idea behind CompactRL is credible and reproducible: make the summary a
policy action and propagate terminal reward through context resets to summary
tokens. In the controlled 96-step experiment, it nearly perfectly solves a
problem that the frozen-summary control cannot solve. On public slime, we also
demonstrate an auditable path through actor, critic, GAE, masks, checkpoints,
and deterministic trajectories.

“The algorithm can work” and “this small-model recipe works robustly” are
different claims. Our evidence supports the first. The second likely requires
a different summary representation or credit model, not a larger copy of
Phase 17.

The most useful artifact is therefore not only a successful experiment. It is
the combination of successful and failed evidence that prevents the next
researcher from paying to rediscover the same mistakes.
