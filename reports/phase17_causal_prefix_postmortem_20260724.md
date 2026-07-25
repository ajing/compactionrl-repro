# Phase 17 causal-prefix credit postmortem

Phase 16 passed every mechanism and checkpoint gate but did not justify
scale-up. Its actor scored 52/60, compared with 54/60 for Phase 11 and 55/60
for Phase 15. The bounded tail reduced invention, but summary repetition rose
and mean summary length was effectively unchanged from Phase 15.

The stopping signal was much smaller than its nominal cap suggests. The live
batch contributed only `-0.2425` scaled tail mass. That is `1.65%` of the
`14.72` total auxiliary L1 and only `0.083%` of the `293.474` Phase-15
task-advantage L1 reference. In paired summary traces, 51/93 response lengths
were identical, 23 shortened, and 19 lengthened; the mean change was only
`-0.075` response tokens. Ten summaries newly acquired repetition while eight
lost it.

The more important defect is causal support. Phase 16 assigns `-1` raw credit
to the BPE span of a repeated or unsupported milestone. That directly lowers
the probability of the sampled correct milestone token, but the policy
decision that initiated a second `MILESTONES:` or `ORDERED PLAN:` field
occurred several tokens earlier. The observed regressions include malformed
alternatives such as `migrate-18`, `prepare-32487`, and `verify-35`. This is
consistent with token corruption rather than learning to omit a duplicate
structure.

Phase 17 therefore prototypes a mass-conserving, marker-gated causal prefix.
For each negative occurrence, up to eight otherwise-uncredited tokens
immediately before the occurrence are considered, without crossing the
preceding plan occurrence. The mass moves only when that exact decoded prefix
contains a declared structural marker such as `MILESTONES:`, `MILESTONE`,
`ORDERED PLAN:`, or `PLAN:`. Then 75% of the existing `-1` mass moves to the
prefix and 25% stays on the occurrence. Without a marker, the full `-1` remains
occurrence-local. Supported credit, tail credit, total event mass, task
returns, task GAE, and the critic are unchanged.

This value-function treatment is deliberate. The critic continues to estimate
task return across compacted trajectories; it is not asked to predict a
hand-authored summary-quality heuristic. The actor-only causal prefix provides
a bounded auxiliary eligibility support after task GAE. It is a local
credit-assignment correction, not a second value function.

All 263 local tests pass. A real
`/models/Qwen2.5-0.5B-Instruct` tokenizer preflight also passes in Modal CPU
app `ap-M5St5Mm9EbxIOkV4Xdk4tE`. In the structured duplicate case, five
available prefix BPE tokens receive exactly `-0.75` total mass and seven
occurrence BPE tokens receive `-0.25`; the event remains `-1`.

The first naive saved-rollout audit rejected unconditional prefix movement.
Although 34/53 negative events had a token gap, only six gaps contained an
obvious structure marker; most decoded to punctuation, JSON values, or normal
text. The implementation was therefore tightened to require the marker gate.

The corrected exact sampled-token audit passes in Modal CPU app
`ap-FkQ49wsFfgqcfIiM2iYbRc`. It selects 7/53 negative events: four repeated and
three unsupported occurrences. Those seven events cover 55 exact sampled
tokens and relocate `-5.25` raw mass (`-0.65625` after the `0.125`
coefficient), while all 46 unselected events retain their complete
occurrence-local `-1`. Total negative event mass remains exactly `-53`.

This is precise and conservative, but only 13.2% of negative events are
affected. This initially left GPU work on hold pending an effect-budget gate:
demonstrate cheaply that relocating this sparse mass changes structural-start
logits in the intended direction without corrupting milestone identity.

The analytic gradient-direction gate now passes. A two-decision softmax model
starts with `P(duplicate field)=0.8` and `P(correct milestone)=0.95`. Twenty
equal learning-rate updates use the same total `-1` event mass. Occurrence-local
credit leaves duplicate-field probability at `0.8` while lowering correct
milestone probability to `0.93843`. The 75/25 causal split lowers duplicate
probability to `0.64619` while retaining `0.94751` correct-milestone
probability. This verifies the intended gradient routing, not language-model
effectiveness.

Phase 17 was therefore implementation-ready, but seven selected structural
fields across the saved batch produced only `-0.65625` scaled relocated mass.
Any live run could only be treated as a mechanism/gradient probe, not as a
credible effectiveness test.

The saved actor-tensor join sharpens that conclusion. All 55 selected prefix
tokens have exactly zero task-advantage mass and zero prior auxiliary mass.
The relocated `0.65625` is therefore their only actor signal, not a small
perturbation competing with task GAE. At the seven milestone occurrences,
negative auxiliary mass falls from `0.875` to `0.21875`; the removed `0.65625`
matches the prefix addition exactly. This passes the effect-support gate.

One exact deterministic update from the same Phase-11 iteration-35 checkpoint,
seed, rollout seed, and batch as Phase 16 is now specified as a mechanism
probe. Its purpose is to verify identical sampled trajectories, changed
actor-gradient routing, numerical parity, and complete checkpoints. It is not
registered as an effectiveness or scale-up test. The 4xA10 subprocess cap is
480 seconds, or `$0.58752`; evaluation remains closed.

## Live mechanism result and rejected pairing claim

The single authorized 4xA10 attempt completed as
`20260725T024034Z_0defec1fec96_full_planphase17causalprefix_s223` in
439.162 seconds. Its conservative cost upper bound is 29.2775 A10 GPU-minutes,
or `$0.53754`. The actor update completed with loss `-0.077454` and gradient
norm `1.64334`. Both critic updates completed, with value loss moving from
`0.12442` to `0.11409`. Actor and critic iteration-36 checkpoints were written.
The 48-group GAE/return audit passed with maximum numerical error
`1.706e-6`.

The corrected live-record audit also passes. It reads the recorded Phase-17
support directly instead of attempting to apply the Phase-16 counterfactual
selector twice. Thirteen of 49 negative events moved `-9.75` raw mass onto 80
exact prefix tokens, leaving `-39.25` on occurrence spans; total negative
event mass remains exactly `-49`.

The preregistered paired-comparison claim is rejected. Phase 16 consumed
`synthetic_phase10` task IDs (`sim-phase10-train-*`), while the Phase-17 run
consumed the older `synthetic` task IDs (`sim-train-*`). The cause was a
launcher routing omission: Phase 17 was not included in the profile set that
selects the Phase-10 training file. Consequently, the different actor and
critic metrics cannot be attributed solely to causal-prefix redistribution.
The run supports only mechanism execution, numerical parity, recorded credit
support, and checkpoint integrity.

The launcher now routes Phase 17 through the same `synthetic_phase10` path as
Phases 10–16, and the regression is covered by an executable routing test.
The exact saved-Phase-16 actor-tensor counterfactual remains the clean causal
evidence for changed gradient support.

The user subsequently authorized exactly one remediation attempt. It must use
the frozen Phase-16 checkpoint, task dataset, seeds, batch size, optimizer
settings, and 480-second cap. The fail-closed gate permits two total attempts
including the invalid first run, enforces a cumulative 64 A10-GPU-minute
ceiling, and leaves evaluation and scale-up closed.

## Corrected exact-paired result

The remediation completed successfully as
`20260725T044132Z_bb88b548fd19_full_planphase17causalprefix_s223`. It ran for
434.590 seconds, conservatively 28.973 A10-GPU-minutes or `$0.53194`. Across
both Phase-17 attempts, the upper bound is 58.250 A10-GPU-minutes or
`$1.06948`.

The strict comparison against Phase 16 passes for all 48 logical tasks. Task
IDs, outcomes, sampled tokens, responses, rewards, masks, segment metadata,
termination reasons, and request seeds all produce identical trajectory
hashes. The value side is exactly invariant: both critic losses and gradient
norms, explained variance, and boundary value-gap diagnostics match Phase 16
bit-for-bit.

Only the actor token-credit routing changes. Actor loss moves from
`-0.03841675` to `-0.03842821`; gradient norm moves from `0.98055553` to
`0.97997910`, a `-0.0588%` relative change. The saved-tensor intervention audit
checks 194 samples and finds zero error for raw rewards, shaped rewards, value
predictions, returns, and loss masks. After subtracting the auxiliary offset,
task advantages agree within `8.01e-10`. Exactly 215 actor offsets change, and
their difference matches the two saved rollout credit vectors with zero error.

The live batch contains 53 negative events. Fourteen marker-selected events
place `-10.5` raw mass on 104 causal-prefix tokens and leave `-42.5` on
occurrence spans; negative-event mass remains exactly `-53`.

There is one bounded interaction with the Phase-16 tail rule. Prefix support
occupies tokens that otherwise received post-coverage tail penalties, so the
candidate auxiliary is net `0.0875` less negative. Thus per-event mass is
conserved, but total auxiliary mass is not exactly invariant when prefix and
tail eligibility overlap. This affects only the actor offset; critic targets
remain unchanged.

The corrected experiment proves that the integrated mechanism works and that
the value-function treatment is clean. It also shows the realized one-update
effect is extremely small. Evaluation, further seeds, and scale-up are rejected
for this configuration.
