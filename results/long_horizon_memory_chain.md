# Long-horizon memory-chain experiment

## Result

A trainable summary channel carries the initial fact through three context resets and solves the 96-step task. Freezing that channel leaves the executor near chance.

| Condition | Mean exact accuracy | Std | Minimum seed | Memory decodability |
| --- | ---: | ---: | ---: | ---: |
| Long-context oracle | 100.00% | 0.00% | 100.00% | 100.00% |
| Recent tail only | 50.00% | 0.00% | 50.00% | 50.00% |
| Frozen summary | 51.81% | 0.02% | 51.80% | 51.90% |
| Joint CompactionRL | 99.69% | 0.02% | 99.67% | 99.79% |

Joint minus frozen: **47.88 percentage points**.

## Learning curve

Mean exact expected accuracy across seeds 7, 17, and 29:

| Episodes | Frozen summary | Joint CompactionRL |
| ---: | ---: | ---: |
| 0 | 50.10% | 50.10% |
| 1,000 | 50.17% | 52.21% |
| 3,000 | 50.96% | 79.74% |
| 6,000 | 51.27% | 97.59% |
| 12,000 | 51.53% | 99.16% |
| 20,000 | 51.69% | 99.56% |
| 30,000 | 51.81% | 99.69% |

## Representative successful path

The hidden fact `memory_bit=1` appears only at step 1. The final recent tail is steps [95, 96]; it cannot contain that fact.

| Reset | Environment step | Input code | Generated summary | Kept tail | Dropped prefix |
| ---: | ---: | ---: | --- | --- | --- |
| 1 | 24 | 1 | `memory_bit=1` | [23, 24] | [1, 22] |
| 2 | 48 | 1 | `memory_bit=1` | [47, 48] | [25, 46] |
| 3 | 72 | 1 | `memory_bit=1` | [71, 72] | [49, 70] |

At step 96, the executor reads only the final summary code and two distractors, emits `1`, and receives reward **1**.

## What this establishes

This validates the causal mechanism in a controlled discrete setting: terminal reward can train summary actions across multiple reconstructed contexts, and the gain disappears when summary actions are frozen. It does not establish that an LLM will learn semantic summaries or reproduce the paper's benchmark results; that requires a live model/slime run.

One stochastic decision abstracts each eight-token summary segment. Cross-trajectory discount factors are computed by `compactionrl.advantages.cross_trajectory_gae` from optimized-token distances.
