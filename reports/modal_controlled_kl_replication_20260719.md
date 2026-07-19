# CompactRL controlled KL replication

Date: 2026-07-19

## Outcome

The provisional advantage of actor reference KL `0.05` did **not** replicate
under common-random-number training. The controlled no-KL checkpoint scored
26/60 on deterministic dev-60, while KL `0.05` scored 19/60. In the paired
comparison, the KL checkpoint improved 3 tasks and regressed 10
(`p=0.09228515625`). Early-fact memory was nearly tied at 10/20 versus 9/20;
the seven-task aggregate gap came primarily from latest-update tasks, 16/20
versus 10/20.

The same experiment produced a separate, encouraging result: deterministic
KL `0` scored 26/60 versus 14/60 for the frozen base checkpoint, with 15 paired
improvements and 3 regressions (`p=0.007537841796875`). Early-fact accuracy
rose from 2/20 to 10/20. This is the strongest held-out result in the project,
but it is still a single training realization. It is a new replication target,
not yet a stable capability claim.

## Controlled experiment contract

Both arms resume the same seed-23 actor and critic checkpoint at iteration 51:

```text
/results/runs/20260718T222227Z_85f2bb994f04_full_s23
```

Both use eight updates, 64 logical training tasks in the same order, actor LR
`2e-6`, critic LR `1e-6`, two critic updates per actor update, reported-local
CompactRL value targets, and the same frozen Qwen2.5-0.5B-Instruct reference.
The only objective difference is:

```text
KL 0.00: no actor reference-KL term
KL 0.05: --use-kl-loss --kl-loss-coef 0.05 --kl-loss-type k3
```

Training sampling uses `--sglang-enable-deterministic-inference` and stable
request seeds derived from rollout seed `42`, rollout ID, task ID, generation
kind, and generation index.

## Common-random-number verification

All 64 task IDs match in order. At update 52, before either arm has taken a
different optimizer step, all eight saved token trajectories and all task
outcomes match exactly. This is a stronger control than the earlier KL
dose-response run, which controlled task order but not temperature-1 samples.

Only update 52 is expected to have identical trajectories. Once the first
actor update applies a different objective, policies diverge and the same
request seed need not sample the same tokens. Across the eight updates, four
outcome vectors match and one token-trajectory vector matches.

This does not make the full GPU computation bitwise deterministic. Independent
Megatron value forwards and optimizer updates show small differences even for
the identical update-52 input trajectories. The experiment controls SGLang
sampling noise; it does not eliminate CUDA or distributed-reduction noise.

## Runtime and objective audit

Both 4×A10 runs passed the final live E2E audit. Each final audit observes eight
compact logical rollouts, trainable summary segments, 16 critic updates, finite
actor and critic gradients, independently recomputed cross-trajectory GAE, and
separate iteration-59 actor and critic checkpoints. Maximum GAE discrepancies
were `8.73e-7` for KL `0` and `1.03e-6` for KL `0.05`.

For KL `0.05`, all eight actor losses satisfy

```text
loss = pg_loss + 0.05 * k3_kl_loss
```

within maximum absolute residual `1.35e-8`. The mean k3 estimate is `0.006053`,
so the mean weighted KL contribution is `3.03e-4`. The penalty was
mechanically active; its failed held-out result is not caused by a missing
objective term.

The KL `0.05` training manifest says `source_dirty=true` because evidence was
downloaded into the local worktree while the second remote entrypoint was
capturing identity. Both arms nevertheless record the same source commit and
the exact same mounted source-tree hash
`14205bc60f12d4999a4c68b0f10f256aa148657e9c62ff84c2f46f2e4b12fcc0`.

## Training and value diagnostics

| Metric | KL 0 | KL 0.05 | KL 0.05 delta |
|---|---:|---:|---:|
| Training exact match | 19/64 | 18/64 | -1/64 |
| Early-fact training matches | 1 | 3 | +2 |
| Latest-update training matches | 18 | 15 | -3 |
| Mean actor gradient norm | 2.4813 | 2.6974 | +8.7% |
| Mean rollout/train log-prob difference | 0.01931 | 0.02023 | +4.8% |
| Mean critic gradient norm | 69.4107 | 63.7212 | -8.2% |
| Mean critic value loss | 0.07750 | 0.06472 | -16.5% |
| Mean value explained variance | 0.4423 | 0.4545 | +0.0122 |
| Mean compaction-boundary value gap | 0.2235 | 0.1990 | -11.0% |

The KL arm has somewhat better aggregate value diagnostics, but these are not
evidence that the critic change caused better behavior. After update 52 the
policies generate different trajectories and therefore different critic
training distributions. The held-out score also moves in the opposite
direction.

## Deterministic dev-60

| Metric | Frozen base | KL 0 | KL 0.05 |
|---|---:|---:|---:|
| Exact match | 14/60 | **26/60** | 19/60 |
| Early fact | 2/20 | **10/20** | 9/20 |
| Latest update | 12/20 | **16/20** | 10/20 |
| Ordered plan | 0/20 | 0/20 | 0/20 |
| Invalid command rate | **19.0%** | 23.1% | 25.3% |
| Truncated task rate | **30.0%** | 43.3% | 43.3% |

KL `0.05` remains directionally above the frozen base by 5/60, but that paired
comparison is not significant (`+10/-5`, `p=0.3017578125`). The controlled
KL `0` checkpoint is 12/60 above base (`+15/-3`, `p=0.007537841796875`). Both
trained checkpoints still fail all 20 ordered-plan tasks and have worse
protocol/truncation metrics than the base, so the new evidence is specifically
about answer retention and latest-state retrieval, not general long-horizon
planning.

The controlled KL `0.05` checkpoint is also close to the earlier KL `0.05`
checkpoint in aggregate, 19/60 versus 21/60 (`+4/-6`, `p=0.75390625`). What
failed to replicate is its advantage over a matched no-KL continuation, not
the fact that this coefficient can sometimes produce a positive absolute
score.

## Decision

Do not promote KL `0.05`. Keep KL `0` as both the report-reproduction default
and the leading controlled setting. The earlier 21/60 KL result should remain
documented as a provisional observation that failed its planned replication
gate.

Promote the deterministic KL `0` run only to a **positive single-run
candidate**. The immediate gate is an independent rerun from the same
iteration-51 checkpoint with the same deterministic request seeds. If the
26/60 result survives residual GPU nondeterminism, repeat the KL pair from a
second model seed. A capability claim should wait for those replications.

## Operational note

The first detached KL `0` evaluation app
`ap-zEI90MlGdP1nIV764z9o8C` stopped after writing only its manifest. It produced
no rollout or status and is excluded. The complete retry is eval
`20260719T033135Z_06f01aa358f6_full_dev_n60`, with `returncode=0` and a saved
evaluation artifact.

## Evidence

Machine-readable manifests, final audits, curves, value diagnostics, exact
trajectory hashes, evaluation task rows, and paired comparisons are under
`results/modal/controlled_kl_replication_20260719/`.

- KL `0` training: <https://modal.com/apps/ajing/main/ap-DDuAwApG1saLUeGeRfmyno>
- KL `0.05` training: <https://modal.com/apps/ajing/main/ap-DPh7F0lFUzu0tigLw9P1dY>
- stream comparison: <https://modal.com/apps/ajing/main/ap-XRpm9uZnnKU7arGApCJHel>
- KL `0.05` evaluation: <https://modal.com/apps/ajing/main/ap-iiSjNt3HINTXFE7wDsMJ4K>
- KL `0` evaluation retry: <https://modal.com/apps/ajing/main/ap-qyailU8NBUFgCChDHZVdns>
