# Preregistered phase-4 KL stability protocol

## Decision

Phase 4 does not change the CompactRL value function. It holds terminal reward,
cross-trajectory GAE, returns, scalar critic targets, optimizer schedule, actor
reward gate, and batch size fixed. The only treatment is slime's actor-only
`k3` reference-KL loss at coefficient `0.01` against the frozen converted base
model.

This is an engineering stability experiment, not a claim about an undisclosed
GLM-5 setting. It responds to the phase-3 result: all three actors improved
fresh-dev capability, but summary repetition increased in all three and seed 53
missed the preregistered invention guardrail.

## Fresh data

`synthetic-memory-phase4-v1` uses generator seed `20260721`, a new `phase4`
task namespace, 480 train-only ordered-plan tasks, 60 ordered-plan dev tasks,
and 60 ordered-plan locked-test tasks. It retains 12--18 records and the same
`1024 / 256 / recent-2 / max-3` compaction pressure.

| artifact | rows | SHA256 |
| --- | ---: | --- |
| full train | 1440 | `dbc9189418f19cdb5b476b63f031300eec7166602abe65a656c0a5874d8d6a07` |
| ordered-plan train projection | 480 | `57266074e53e45521065c7d75fa177fe047daa55f48d8fe500dc0fbbda2c1a74` |
| full dev | 180 | `9acb81e645d5ae751b5e57840dd9e5821ff3664d62cd7125021039028d6d99d6` |
| full locked test | 180 | `5898d0a1a13c91e202c41fc54d89d3719ec9c1f66db9ff9b3d566e82d1cb208d` |

## Paired experiment

Each pair starts from the same grammar-SFT iteration 9 and uses identical
training seed, rollout seed, task stream, deterministic request-seed function,
batch 24, 12 critic-only updates, and eight actor-eligible updates. The arms
are:

- no KL: coefficient zero;
- KL 0.01: `loss = pg_loss + 0.01 * k3_kl_loss`.

The fixed seed pairs are `73/79` and `83/89`. Pair 2 runs after pair 1 unless
pair 1 fails for infrastructure rather than scientific reasons. Divergence
after the first actor update is expected; common request seeds control random
numbers, not trajectories under different policies.

## Gates

Each arm must first clear the phase-3 training gate: at least four
reward-bearing actor batches and actor updates, exactly 40 critic updates, and
passing remote GAE and final schedule audits.

Against the fresh SFT baseline, each actor must gain at least 10 exact-match
points and 15 summary-recall points, increase invention by at most five points,
increase repetition by at most 20 points, and have zero invalid commands,
truncations, and early submissions.

The KL arm must then preserve the matched no-KL arm within five points for both
exact match and summary recall, never increase invention incidence, increase
mean summary length by at most 10 tokens, and improve either invention or
repetition incidence by at least five points.

The new locked test opens only if KL 0.01 passes every gate in both seed pairs.
If opened, evaluate SFT and the two fixed KL iteration-19 actors once, with no
post-test selection.

The machine-readable source of truth is
`configs/phase4_kl_stability.json`. The phase-3 locked test remains untouched.
