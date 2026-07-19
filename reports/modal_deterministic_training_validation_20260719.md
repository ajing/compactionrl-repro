# CompactRL deterministic training validation

Date: 2026-07-19

## Outcome

The pinned slime training-determinism recipe removes the second-update
divergence observed in prior CompactRL reruns. Two independent 4×A10 jobs
produce exact equality for all 16 saved token trajectories across updates 0
and 1, both reward vectors, both actor metrics, all four critic updates, and
all value diagnostics. Both complete E2E audits pass.

This is reproducibility infrastructure evidence, not capability evidence. The
runs train from the frozen base for only two updates and score 2/16 on-policy
tasks. The result says the implementation can now execute a controlled
optimizer experiment; it does not say two updates improve the model.

## Missing control diagnosed

The earlier deterministic-rollout work enabled SGLang request-local seeds, but
the pinned slime checkout contains a second, separate reproducibility recipe:

```text
--deterministic-mode
NCCL_ALGO=Ring
NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
CUBLAS_WORKSPACE_CONFIG=:4096:8
```

The repository launcher now exposes this as opt-in
`--deterministic-training`. It also retains `CUDA_DEVICE_MAX_CONNECTIONS=1`,
disables NVLS, and already uses zero attention and hidden dropout. The default
remains off because deterministic kernels can reduce throughput or reject an
unsupported operation.

Each run's final audit requires at least two explicit
`> running in deterministic mode` log markers. Both jobs record exactly two,
one for actor initialization and one for critic initialization. This prevents
a manifest-only false positive.

## Experiment contract

The duplicate jobs use clean commit `6861aa8`, identical source-tree hash,
model seed `23`, rollout seed `42`, actor LR `2e-6`, critic LR `1e-6`, no KL,
two updates, eight logical tasks per update, and both determinism flags. Run A
completed in 433.6 seconds and run B in 437.4 seconds.

Both E2E audits verify:

- 2 actor updates and 4 critic updates;
- compact execution-summary-execution paths and trainable summary segments;
- independent GAE parity within `3.79e-6`;
- finite actor and critic gradients;
- role-isolated iteration-1 actor and critic checkpoints;
- deterministic request-seed and deterministic-training log contracts.

## Exact comparison

| Evidence | Run A | Run B | Match |
|---|---:|---:|---:|
| Training exact matches | 2/16 | 2/16 | exact |
| Saved trajectory vectors | 2 | 2 | exact |
| Actor grad, update 0 | 30.0427206404 | 30.0427206404 | exact |
| Actor grad, update 1 | 40.3386270711 | 40.3386270711 | exact |
| First critic value loss | 8.5341348780 | 8.5341348780 | exact |
| Final critic value loss | 9.6301440291 | 9.6301440291 | exact |
| First value mean | 0.3323621750 | 0.3323621750 | exact |
| Final value mean | -0.8023886681 | -0.8023886681 | exact |
| Maximum GAE audit error | 3.78808e-6 | 3.78808e-6 | exact |

The two `value_diagnostics.json` files differ only in the recorded remote
`train_log` path. Removing that provenance string makes them byte-for-byte
equal. Audit numerical summaries are also byte-for-byte equal.

Raw training-log hashes differ, as expected, because logs contain timestamps,
Ray PIDs, Modal task IDs, and elapsed-time messages. Reproducibility is judged
on saved model-input trajectories and parsed optimization numerics, not raw log
text.

## Comparison with sampling-only determinism

Two identical eight-update no-KL continuations without training deterministic
mode matched only update 52 trajectories and two of eight outcome vectors.
Their mean actor and critic gradient norms differed by roughly 33%, and mean
value loss differed by 23%. The new two-update pair matches at update 1 as
well, including gradients and value targets. This directly attributes the
prior repeat divergence to the omitted training-side reproducibility controls.

The result is bounded: exactness is proven through two updates, not eight. The
currently running seed-17 KL pair is the eight-update scale test.

## Decision

Use both `--deterministic-rollout` and `--deterministic-training` for causal
hyperparameter comparisons. Keep training determinism opt-in for ordinary
paper-reproduction runs. Promote the mode only as validated experimental
infrastructure; held-out capability still requires the separate multi-seed
evaluation.

## Evidence

Manifests, final audits, curves, value diagnostics, logs hashes, and exact
trajectory comparison are under
`results/modal/deterministic_training_validation_20260719/`.

- run A: <https://modal.com/apps/ajing/main/ap-hXqhqE3OIW5nArNawJx8rT>
- run B: <https://modal.com/apps/ajing/main/ap-9Yobc5w1uYELWXNvMzxy0g>
- exact comparison: <https://modal.com/apps/ajing/main/ap-bFdAnBIaIoJcTzdfkFmPn4>
