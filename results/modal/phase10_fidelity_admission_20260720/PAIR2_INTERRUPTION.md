# Phase 10 Pair 2 infrastructure interruption

The first Pair 2 attempt used the preregistered training/rollout seeds 223/227
from the same clean source commit
`9fdda538943848e3f1a21cc0057835a646db2509` and source-tree hash
`e95f14836c4d067c3243a9e37d47ffd569d48412ad8b3492108a631cf9cf50eb`.
The remote run IDs were:

- any success: `20260720T060743Z_9fdda5389438_full_planphase10any_s223`;
- perfect fidelity: `20260720T060739Z_9fdda5389438_full_planphase10perfect_s223`.

At `2026-07-20T06:39:10Z`, Modal cancelled both function calls
simultaneously. The any-success run had saved rollout 21 and the
perfect-fidelity run had saved rollout 23, but neither wrote a final status or
checkpoint. Their logs show normal finite actor/critic work immediately before
termination; the enclosing Ray jobs still reported `RUNNING` when the Modal
containers were killed. There is no model, CUDA OOM, NCCL, deterministic-kernel,
data, or reward exception in either retained log. This is classified as an
infrastructure interruption, not a completed experimental result.

The update-12 artifacts had already been committed to the result volume. They
form a valid deterministic matched batch with three any-success actor-eligible
trajectories, of which two exceed the perfect-fidelity threshold. The retained
cross-arm audit passes every tensor check: trajectories, sample keys, raw and
shaped rewards, values, returns, and actor loss masks match; the candidate
zeros only the one control-only trajectory's actor advantages while preserving
5,474 critic-enabled tokens and 3,537.66 absolute return mass. The two early
single-arm E2E audit files are marked failed only because final checkpoints,
all 72 critic-step log records, and complete deterministic-role initialization
logs did not yet exist.

No dev or locked-test evaluation was performed on either interrupted run. Pair
2 is rerun from the same warm start, seeds, data, thresholds, and schedule. The
successful rerun must supply its own complete final and cross-arm audits before
it can enter the preregistered gate.
