# Modal phase 8: dense failure-fidelity reward result

Date: 2026-07-20

## Result

The phase-8 candidate fails the preregistered two-pair development gate. The
signed dense reward

```text
R = y + q - 1
```

does expose summary quality on failed tasks, but applying its predominantly
negative advantages to the actor causes a reproducible short-summary collapse.
The two candidate actors score 0/60 and 2/60 on dev, while matched terminal-
reward controls score 53/60 and 55/60. Mean candidate summary length falls to
2.9 and 5.6 tokens.

This is not evidence that CompactRL needs a different value-head architecture,
value mask, or GAE implementation. Every critic receives and fits the intended
shared scalar return, every final numerical audit passes, and the dense critics'
values move toward the negative returns actually supplied. The failure is at
the actor-objective boundary: once a batch contains any positive return, the
current batch gate retains the many negative trajectories in the actor loss.
Their signed advantages then act like broad unlikelihood updates on sampled
summary tokens.

The phase-8 locked test remains unopened. This is a slime-compatible engineering
ablation, not a disclosed GLM-5 CompactRL recipe or a GLM-scale reproduction.

## Protocol integrity

Both pairs use the preregistered `synthetic_phase8` namespace, the same SFT
iteration-9 warm start, 36 updates, 48 logical rollouts per update, 12
critic-only updates, actor LR `1e-6`, critic LR `3e-6`, two critic steps per
batch, no reference KL, deterministic rollout and training, and a 2048-token
dynamic microbatch cap. Fixed training/rollout seeds are `163/167` and
`173/179`.

Within each pair, the arms use the same clean source tree and consume the same
1,728 task IDs in the same order. All run manifests contain train SHA256
`379abbe87e753fbf58c1e849d9d7751329a88ac20b63d26f08865980316368e7`.
Phase-8 dev and locked-test SHA256 values match the preregistration. No test
evaluation was run.

The control uses `R = y`. The candidate computes minimum observed-summary
plan-token F1 `q` and uses `R = y + q - 1`. Thus a successful trajectory gets
`q`, a failed trajectory gets `q - 1`, and every execution and compact sibling
of the logical rollout receives the same scalar. Critic architecture, local
and cross-trajectory GAE, masks, enabled-token normalization, optimizer
schedule, and the positive-return actor *batch* gate are matched.

## Training and reward audit

| Seed pair | Arm | Successes / 1,728 | Positive | Zero | Negative | Actor updates | Critic updates | Final-batch exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 163/167 | terminal control | 400 | 400 | 1,328 | 0 | 23 | 72 | 34/48 |
| 163/167 | dense signed | 53 | 51 | 2 | 1,675 | 17 | 72 | 3/48 |
| 173/179 | terminal control | 234 | 234 | 1,494 | 0 | 22 | 72 | 24/48 |
| 173/179 | dense signed | 54 | 51 | 4 | 1,673 | 16 | 72 | 4/48 |

The two dense reward audits reconstruct all 3,456 logical rollouts and all
5,402 sampled summary segments without a reward or sibling-sharing error. Both
observe the required reward range `[-1, 1]`. All four runs execute exactly 72
critic updates, write their final checkpoint, and pass schedule, finite-gradient,
mask, cross-trajectory GAE, and return-reconstruction checks. Final maximum
GAE/return error is below `1.2e-6` in both Pair 2 arms.

## Development results

The fresh phase-8 SFT baseline is 28/60 exact (`46.7%`), summary milestone
recall `55.9%`, invention `6.8%`, repetition `17.0%`, and 72.3 mean summary
tokens. Every RL evaluation has zero invalid commands, truncations, and early
submits.

| Seed pair | Arm | Exact | Recall | Invention | Repetition | Mean summary tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | SFT | 28/60 (46.7%) | 55.9% | 6.8% | 17.0% | 72.3 |
| 163/167 | terminal control | 53/60 (88.3%) | 96.7% | 12.4% | 82.0% | 118.7 |
| 163/167 | dense signed | 0/60 (0.0%) | 0.0% | 0.0% | 0.0% | 2.9 |
| 173/179 | terminal control | 55/60 (91.7%) | 98.3% | 19.3% | 75.0% | 87.6 |
| 173/179 | dense signed | 2/60 (3.3%) | 3.0% | 0.0% | 0.0% | 5.6 |

Each candidate has zero paired improvements and 53 regressions versus its
matched control. Both exact two-sided McNemar p-values are
`2.220446049250313e-16`. The nominal invention and repetition reductions do
not pass as quality evidence: almost all candidate summaries are empty or
near-empty and therefore contain neither correct nor incorrect plan tokens.

## What happened to the value function

CompactRL's scalar critic still has a coherent role under a signed reward. At
every critic-enabled sampled token it estimates the expected shared logical-
trajectory return. Summary and execution siblings receive the same outcome,
while their token states may have different values. Observations and copied
prompt tokens remain masked. Failed trajectories remain critic data, which is
necessary if the critic is expected to model failure-aware returns.

In Pair 2, the dense arm's final mean return is `-0.8327` and its final mean
value is `-0.8860`; the control's are `0.4414` and `0.3913`. The dense final
explained variance is only `0.1157`, but its target has become close to a
constant near `-1`; low variance explained in that regime is not evidence that
the critic failed to learn the mean. Pair 1 shows the same behavior, with final
dense value and return near `-0.996` and `-0.917`.

The critic cannot make a harmful policy objective safe. In the dense arms,
more than 96.8% of logical trajectories carry a negative shaped return. The
batch-level actor gate admits an update when *any* trajectory is positive, but
then retains all trajectories in that batch. Negative-advantage policy terms
therefore reduce the likelihood of nearly every sampled summary sequence. As
summaries shorten, `q` approaches zero, returns approach `-1`, and the critic
correctly tracks the increasingly degenerate policy distribution.

The supported change is consequently not to delete failed samples from the
critic or modify value masks. It is to separate roles:

- compute dense signed returns and train the critic on every trajectory;
- retain the existing scalar head, sibling sharing, masks, and GAE;
- mask nonpositive logical trajectories out of the actor advantage only.

This keeps the failure-aware baseline while preventing negative trajectories
from becoming blanket unlikelihood training for the sampled policy.

## Next causal intervention

Phase 9 should compare two dense-reward arms on a fresh namespace. Both arms
use `R = y + q - 1` and identical critic targets. The control preserves the
phase-8 signed actor objective; the candidate sets actor advantages to zero for
logical trajectories whose shaped return is nonpositive. The critic continues
to train on all trajectories in both arms.

This intervention isolates actor routing while holding the value function
fixed. Its candidate must still pass strong SFT-relative exact, summary-recall,
invention, repetition, and runtime-safety gates; merely beating the collapsed
signed control is insufficient. It remains an engineering ablation rather than
a claim about an undisclosed GLM setting.

## Evidence

- Protocol: `configs/phase8_dense_failure_fidelity.json`
- Pair gates: `results/modal/phase8_dense_failure_fidelity_20260719/pair1_gate.json`
  and `results/modal/phase8_dense_failure_fidelity_20260719/pair2_gate.json`
- Training, critic, reward-reconstruction, stream, and numerical audits: the
  four `pair*_run` directories under
  `results/modal/phase8_dense_failure_fidelity_20260719`
- Deterministic dev traces and paired comparisons: the four `pair*_dev`
  directories under the same root
