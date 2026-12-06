# Pilot v2 findings and research decision

Completed 2026-11-05. **Exploratory pilot, not a final benchmark or novelty claim.**
The [recorded plan](pilot_plan_v2.md) fixes three categories, algorithm seeds
0/1/2, budgets 256/512 KiB and a pool of 8192. Run code commit:
`70ce159b7a191d2aa37bf9c8f48a040dc7fc2051`.

The [review bundle](../results/pilot_v2_summary_20261105/README.md) includes
126 selected-model evaluations, 180 feasible-candidate evaluations, paired
category/seed tables, metric-specific oracles, manifests and source hashes.
No category or seed was dropped. One cached image split is reused within category.

## Primary comparison: joint minus fixed-D64

All differences below are AUPRO percentage points. SD is the sample SD of the
three paired algorithm-seed differences; it is not a confidence interval.

| Category | 256 KiB mean difference (seed SD) | 512 KiB mean difference (seed SD) |
|---|---:|---:|
| bottle | -0.722 (0.236) | 0.000 (0.000) |
| carpet | -3.586 (0.544) | -4.156 (0.257) |
| hazelnut | -0.757 (1.097) | -1.560 (0.616) |
| Equal-category mean | -1.688 | -1.906 |

Macro AUPRO is 0.9012/0.9048 for joint versus 0.9181/0.9238 for fixed-D64,
at 256/512 KiB respectively. Joint's corresponding image AUROC differences
are -1.756/-2.048 percentage points. Thus this pilot does not support improved
detection or localization from the preset joint selector over fixed-D64.
This is not a population-level significance claim.

The joint selector chooses D=32/64 for bottle at 256/512 KiB, D=16 at both
budgets for carpet, and D=32 at both budgets for hazelnut, consistently across
the three seeds. Its mean AUPRO regret relative to the metric-specific PCA-grid
test oracle is 1.688/2.071 percentage points. Oracles are diagnostics only.

![Budget-D frontier](../results/pilot_v2_summary_20261105/analysis/budget_dimension_frontier.png)

![Calibration versus test quality](../results/pilot_v2_summary_20261105/analysis/calibration_quality_diagnostics.png)

## What was resolved

- Every one of 306 selected/candidate model files reloads, matches its recorded
  hash and N/D, fits B, and cannot add another patch under B unless pool-limited.
  No candidate in this pilot is pool-saturated; minimum byte utilization is 99.804%.
- The official MVTec v1.0 numerical AUPRO/image-AUROC reference and sklearn pixel
  AUROC pass 181 defined fixture/saved-prediction checks. Maximum absolute error
  is 1.1715e-8, below the declared 1e-6 allowance for float32 FPR coordinates.
- All 310 masks match independently implemented image/mask geometry. Highest
  scoring normal and lowest scoring anomalous examples are saved locally with
  boundaries and maps; dataset image overlays are excluded from the Git bundle.
- All 55 tests and 186 independent synthetic metric checks pass. Candidate
  evaluation is isolated from selection; persisted pre-test hashes are checked
  before aggregation. Split/cache, feature-signature and code-version mismatches
  are rejected by the paired study analysis.

## Interpretation and next bounded work

The curves show a mismatch between the minimum normal calibration loss and the
dimension giving the best test localization, especially on carpet. This is
evidence of proxy failure in this pilot. It does not identify a unique cause.
One hypothesis is that average normal reconstruction/coverage underweights
directions useful for defects; this needs an explicitly exploratory diagnostic.
No selection parameter has been changed in response to these test results.

A separately labeled post-hoc alpha sensitivity reranks the saved PCA grid for
alpha = 0, 0.25, 0.5, 0.75, 1 using normal losses alone, then joins the existing
test metrics. Alpha 0/0.5/1 reproduce coverage/joint/reconstruction choices.
Alpha 0.75 matches fixed-D64's macro AUPRO at 256 KiB and reaches 0.9242 at
512 KiB versus fixed-D64's 0.9238. This diagnoses sensitivity to the loss
weight. Because this grid was examined after pilot outcomes, it does not justify
replacing the preset alpha with a test-best value or claiming superiority.
All weights and outcomes are retained in `analysis/alpha_macro_summary.csv`.

Do not spend the next batch merely repeating the current selector across the
whole benchmark to seek a favorable mean. First retain fixed-D64 and raw as
strong controls and examine loss/geometry sensitivity on these already-inspected
pilot categories. The alpha counterfactual above is now available. A further
random-versus-coreset comparison needs a recorded plan and new banks; keep any
test-guided insight exploratory. An alpha sensitivity result alone does not
justify choosing its test-best alpha as the final normal-only rule.

Either retain the unchanged selector for a held-out-category evaluation of its
limitations, or specify a new normal-only rule with a mathematical rationale
before opening remaining category outcomes. Record the new hypothesis and
commit before that evaluation. Keep pilot and later evidence separate.

The [related-work matrix](related_work_matrix.md) narrows the contribution:
joint N/D compression, whitening and normal-only bank-size selection already
exist. A defensible question is the reliability of held-out-normal allocation
under complete artifact-byte accounting, including negative results. A separate
[upstream detector reference run](upstream_reference.md) and final protocol review
remain gates before published-method comparisons or a final benchmark claim.
