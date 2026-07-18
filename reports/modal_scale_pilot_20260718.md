# Modal scale pilot: CompactionRL in pinned slime

> Historical implementation note: this pilot's masked arm omitted summary
> siblings from both actor and critic training and from `N_after`. It is therefore
> a confounded early pilot, not the clean actor-only summary-loss ablation now
> implemented and audited in
> [`value_function_fix_20260718.md`](value_function_fix_20260718.md).

## Outcome

The reproduction now executes real summary-conditioned PPO updates in pinned
`THUDM/slime` and receives nonzero verifier rewards on trajectories that cross
context compaction.
In a bounded single-seed pilot, the Full arm produced `7/40` successful
on-policy logical rollouts (`17.5%`) versus `5/40` (`12.5%`) for the
summary-loss-masked arm, a directional `+5.0` percentage-point difference.

This result shows that the integrated algorithm is runnable and that its sparse
reward path is alive. A task-type audit found that all successes were
`latest_update`; both arms scored `0/23` on `early_fact`, where the answer was
placed before compaction and truly required summary memory. Therefore the LLM
pilot does **not** yet prove learned reward-critical summary preservation. It
also does not establish held-out model improvement: the numbers are
training-rollout rewards, use one seed, and fluctuate sharply by update.

## Experiment

| Setting | Value |
| --- | --- |
| Reproduction commit | `6d9535918bb4498cf1645d91cf66dd78da84436e` |
| slime commit | `fb42ae456fac8166afb604f13b30d22bb3c75053` |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Hardware | Modal `4 x A10`: actor 1, critic 1, rollout 2 |
| Seed | `7` |
| Updates / batch | `5` updates, `8` logical rollouts per update |
| Context | peak `1024`, trigger `256`, recent tail `2`, max compactions `3` |
| Curriculum | 77 deterministic `early_fact/latest_update` tasks, 12-14 records |
| Reward | `1` only after observing END and submitting exact authoritative JSON |

Full trains both execution and sampled summary tokens. Summary-loss-masked
still samples summaries and uses them to reconstruct later execution contexts,
but omits summary siblings from PPO. Because execution and summary use shared
model weights, this is not a literally frozen summarizer; execution updates can
still change future summary behavior indirectly.

## Results

| Update | Full | Summary-loss-masked |
| ---: | ---: | ---: |
| 0 | 2/8 (25.0%) | 1/8 (12.5%) |
| 1 | 0/8 (0.0%) | 1/8 (12.5%) |
| 2 | 0/8 (0.0%) | 0/8 (0.0%) |
| 3 | 4/8 (50.0%) | 2/8 (25.0%) |
| 4 | 1/8 (12.5%) | 1/8 (12.5%) |
| **Total** | **7/40 (17.5%)** | **5/40 (12.5%)** |

Every successful logical rollout counted by the curve was conditioned on at
least one compaction. The per-update curve is too noisy to support a monotonic
learning claim, and two additional successes out of 40 is not sufficient to
claim a statistically reliable arm advantage.

| Task type | Full | Summary-loss-masked | Interpretation |
| --- | ---: | ---: | --- |
| `early_fact` | 0/23 | 0/23 | reward-critical state before compaction; LLM memory gate failed |
| `latest_update` | 7/17 | 5/17 | final authoritative update can occur after compaction |

The aggregate `+5 pp` direction therefore cannot be attributed to better
summary preservation. The committed single-A10 greedy probe did produce one
successful `early_fact` compacted path out of four tasks, so the base model has
a nonzero behavioral seed; it was not recovered in the stochastic slime
training batches. See [`protocol_probe.json`](../evidence/modal/probes/protocol_probe.json).

Before the five-update comparison, a one-update batch produced two successful
compacted trajectories out of eight. Both were `latest_update` tasks: they
crossed a sampled-summary reconstruction, then observed the final authoritative
update later and submitted accepted JSON. They prove execution after
compaction, not reward-critical summary retention. The full trace is committed in
[`rollout_trace.json`](../evidence/modal/20260718T034105Z_6754ec117f61_full_s1234/rollout_trace.json).

## Live audit

Both final updates passed the independent artifact audit.

| Gate | Full | Summary-loss-masked |
| --- | ---: | ---: |
| Logical groups audited | 8 | 8 |
| Compacted logical groups | 7 | 7 |
| Summary training segments | 11 | 0, with 11 execution-side sampled-summary markers |
| Max GAE/return error | `2.9994e-6` | `2.4044e-6` |
| Actor gradient norm | `40.7960` | `36.8424` |
| Critic gradient norm | `1073.8084` | `1287.7492` |
| Checkpoint files | 27 | 27 |
| Audit passed | yes | yes |

Evidence:

- Full: [`manifest`](../evidence/modal/20260718T035712Z_6d9535918bb4_full_s7/run_manifest.json), [`curve`](../evidence/modal/20260718T035712Z_6d9535918bb4_full_s7/training_curve.json), [`audit`](../evidence/modal/20260718T035712Z_6d9535918bb4_full_s7/e2e_audit_4.json)
- Summary-loss-masked: [`manifest`](../evidence/modal/20260718T040728Z_6d9535918bb4_summary_loss_masked_s7/run_manifest.json), [`curve`](../evidence/modal/20260718T040728Z_6d9535918bb4_summary_loss_masked_s7/training_curve.json), [`audit`](../evidence/modal/20260718T040728Z_6d9535918bb4_summary_loss_masked_s7/e2e_audit_4.json)
- Machine-readable comparison: [`comparison_seed7.json`](../evidence/modal/comparison_seed7.json)

## What this proves, and what it does not

It proves the public algorithm can be expressed through slime's supported
custom rollout/config/advantage interfaces, can sample summaries from the same
policy, can reconstruct later contexts without double-training copied tokens,
can propagate verifier reward across compact siblings, and can perform real
actor/critic updates with independently checked cross-trajectory GAE.

It does not reproduce GLM-5.2 scale, SWE-Dev, the report's benchmark scores, or
the undisclosed training recipe. It also does not yet show held-out
generalization or successful LLM retention of an early reward-critical fact.
The repository's separate 96-step discrete experiment remains
the stronger causal result: joint summary training reached `99.69%` mean
accuracy versus `51.81%` for the frozen-summary control across three seeds.

## Scaling decision

Do not scale model size, add seeds, or simply extend this mixed curriculum yet.
First add a fixed dev-evaluation path and an `early_fact`-only training phase
whose reward-critical value is guaranteed to occur before the first
compaction. Increase the number of early-fact opportunities per update before
changing the model; keep any summary-format SFT or auxiliary summary reward as
a separately labeled diagnostic arm because it changes the pure terminal-RL
claim. Only after Full obtains nonzero held-out early-fact accuracy should the
experiment run paired seeds `17` and `29`, then add ordered plans, longer
records, a larger model, or paper-like SWE trajectories.
