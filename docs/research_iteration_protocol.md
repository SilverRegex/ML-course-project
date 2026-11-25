# Evidence-driven iteration beyond the champion architecture

User objective, 2026-11-25: develop valuable forecasting methods through multiple
research paths and engineering integration, iterating toward an architecture
that outperforms the champion. The withdrawn midterm report is not a deliverable.
No result presently establishes that a new architecture beats the champion.

## Preserve the complete first round

All 36 jobs in `research/remote_a800/admission/training_plan.json` remain active
or queued under their existing commands and immutable remote source. Dynamic
relations with frozen relationships and without player interaction are essential
controls. Geometry, flow matching, diffusion, path functions, switching dynamics,
distribution alternatives and champion engineering controls retain equal standing.
Interim scores cannot justify cancelling a family. A poor complete single model
may still identify a useful mechanism, complementary error, or a failed hypothesis.

At 2026-11-25 14:54 UTC there were six completed, eight running, 22 pending and
zero failed jobs. The completed champion architecture/Huber control scored
0.4778751235568051 yards; third-, fourth-, fifth- and second-inspired local
reconstructions scored 0.49762329267921507, 0.5008252047041275,
0.504030609963165 and 0.5426139492959625 respectively. The new selective
late-interaction model scored 0.5544688707981856. These runs used seed 0,
120 passes, batch 64, weeks 1–16 training and all 62,758 week 17–18 target rows
from 32 games. Scores are local pooled coordinate RMSE, not official leaderboard
results. The latter four local reconstructions are not recovered author pipelines.

## Separate mechanisms from representations

Several exploratory models use a small shared GRU whereas the champion has
a 5,005,452-parameter temporal CNN/player Transformer. Feature access, capacity,
objective, precision and optimization also differ. Comparing their total scores
tests complete systems, not the causal value of one mechanism. In particular,
the pure geometric model excludes field/absolute features; that information
restriction is inseparable from its current structural symmetry comparison.

Add paired tests with the same encoder, observations, augmentation, masks,
precision, optimizer, seed and selection rule. Use both the existing compact
scaffold and a champion observation encoder. Keep the old implementations and
measure whether an effect transfers between them. A matched-encoder experiment
does not automatically match head capacity: report added parameters and include
a direct head of comparable capacity when necessary.

## Next hypotheses and bounded implementations

| Path | Testable question | Required controls |
|---|---|---|
| Parallel future relations | Does revising player correspondence using an initial full-trajectory proposal recover future interactions without autoregressive drift? | No correction, fixed observed relations, predicted future relations, no player edges; same proposal and correction parameters |
| Geometry with field context | Are current restrictions discarding important sideline/attack information, and can vector messages use it coherently? | Pure geometric model, transformed field-frame context, unconstrained residual; do not claim the champion hybrid is equivariant |
| Path functions | Does separating predicted endpoint from route shape reduce estimation complexity without erasing cuts? | Direct, spline, endpoint bridge on shared encoder/objective; explicit known horizon, no forced ball endpoint |
| Mean-risk optimization | Is variance-dependent reweighting neglecting errors important to pooled RMSE? | Original GNLL, detached beta-NLL, explicit physical mean MSE, separately controlled auxiliary losses; match initialization and schedule |
| Distribution and generation | Do correlation/modes help learning the conditional mean rather than only generating plausible samples? | Shared-encoder diagonal/low-rank/Student-t/mixture controls, pending flow/diffusion, fixed sample-mean convergence and deterministic regression reference |
| Supervision and integration | Does better historical supervision or one useful interaction module transfer to the strongest encoder? | Existing boundary augmentation retained; additional task alone, capacity control, no future context as an input |

The parallel relation and endpoint bridge candidates are new local hypotheses;
the other algorithm families are established techniques. Publication novelty
requires a specific useful formulation and evidence, not a list of models.

## Iteration and promotion protocol

1. Finish the first round and independently verify full-key saved predictions,
   selected artifacts, raw labels, failure state and exact conditions.
2. Examine role/horizon errors, large squared-error contributions, paired
   whole-game intervals, seed variation and fixed equal-blend complementarity.
   A postselected blend is a diagnostic, not a held-out deployment claim.
3. Complete CPU contracts and tiny optimizer checks for new implementations.
   Record commands, source hashes and limitations. Do not modify the active
   remote release. New code requires a new immutable release and CUDA preflight.
4. Run hypothesis/control pairs from scratch on the full training split;
   do not promote based on smoke scores. Keep the initial round's 120-pass
   budget unless a separately declared convergence/schedule experiment changes it.
   A pretrained/fine-tuned candidate needs a control initialized from the same
   checkpoint, equal additional updates and a training-only checkpoint source.
5. Use three paired seeds and new game-grouped out-of-fold confirmation for
   finalists. Folds must be fixed before their results are inspected, and
   preprocessing must fit within each training fold. Weeks 17–18 have already
   been repeatedly inspected; they remain development evidence. No retrospectively
   selected split becomes an untouched final test. Report pooled out-of-fold
   scores, game uncertainty and per-seed differences separately.
6. Claim an improvement over the champion architecture only against a champion
   trained under the same data, folds, budget and inference recipe. Target at
   least 0.005 yards improvement on the current development split as a practical
   promotion threshold, then require confirmation rather than treating the
   threshold as statistical proof. An efficiency/interpretability result may
   also be valuable, but does not fulfill the accuracy objective by itself.
7. Combine independently useful mechanisms in a small factorial comparison.
   Compare one model before ensembles; measure parameters, median/p95 latency,
   peak memory and added compute. Final all-data fitting and official scoring
   follow a frozen supported candidate. Beating a same-condition architecture
   is distinct from beating the historical champion's large private ensemble.

Remote GPU authorization remains `t_a800` only, all cards with sufficient
remaining memory. One owned training job per card and the existing monitoring
remain in force. Local work and independent visible threads are CPU-only in
this implementation stage. The coordinator owns trainer/common integration and
Git commits; workers have disjoint files. GitHub push waits for the user's
credential-configuration notification. Existing Kaggle credentials are never
printed or stored in research records.
