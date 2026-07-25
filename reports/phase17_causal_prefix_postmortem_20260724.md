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
affected. No GPU work is authorized yet. The remaining gate is an effect-budget
decision: either demonstrate in a cheap gradient simulation that relocating
this sparse mass changes the structural-start logits in the intended direction
without corrupting milestone identity, or redesign the auxiliary before any
live update.

The analytic gradient-direction gate now passes. A two-decision softmax model
starts with `P(duplicate field)=0.8` and `P(correct milestone)=0.95`. Twenty
equal learning-rate updates use the same total `-1` event mass. Occurrence-local
credit leaves duplicate-field probability at `0.8` while lowering correct
milestone probability to `0.93843`. The 75/25 causal split lowers duplicate
probability to `0.64619` while retaining `0.94751` correct-milestone
probability. This verifies the intended gradient routing, not language-model
effectiveness.

Phase 17 is therefore implementation-ready but remains on GPU hold. Seven
selected structural fields across the saved batch produce only `-0.65625`
scaled relocated mass, so a one-update 60-task experiment would again be
dominated by stochastic variation. A live run should be considered only as a
mechanism/gradient probe, not as a credible effectiveness test.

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
