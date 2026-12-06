# Pilot v2 analysis plan

Recorded on 2026-11-05 before the new carpet/hazelnut experiment results.
Status: exploratory pilot, not a frozen final benchmark. Bottle test outcomes
were already inspected; the original pilot and its reevaluation are preserved.

## Fixed scope

- Categories: bottle (existing object pilot), carpet (texture), hazelnut (another object).
  Chosen for object/texture coverage, not measured detector performance.
- Existing image-level 80/20 normal splits, split seed 0; algorithm seeds 0, 1, 2.
- Frozen ResNet18 IMAGENET1K_V1, resize short edge 256, center crop 224,
  layer2/layer3, local avg pooling, concatenation; extractor version 1.
- Config at run commit 70ce159: `configs/mvtec_pilot_v2.json`, preserved with
  `configs/mvtec_resnet18_pilot_v2.json` during integration with Bảo's separate
  large-pool proposal. Recorded settings are retained, and the former strict-tie
  and raw-exclusion defaults are now explicit (`tie_tolerance=0`, raw excluded).
  D = 16, 32, 64, 128;
  budgets = 256 and 512 KiB; bank pool 8192, PCA fit/calibration caps 4096.
  At original P=384 these budgets can fit every grid projection plus at least
  one bank entry. At D=16, 512 KiB needs about 7,800 patches, below the new cap.
  This addresses the observed 2048-patch truncation without raising budgets.
- Sampler: coreset; alpha=0.5; whitening regularization=0.01; smoothing sigma=4.
- Primary outcome: AUPRO over FPR [0,0.3]. Secondary: image/pixel AUROC,
  actual artifact bytes, chosen N/D, pool saturation and cached-feature latency.

## Planned analysis

Compare joint with raw, fixed-D, variance-only and the reconstruction/coverage
ablations at each budget. Whitening is a separate local geometry ablation.
Pair methods by dataset/category/seed/budget and require matching coverage.
Report paired differences, within-category seed means/sample SDs and
equal-category means. Seeds are algorithmic repeats of one cached image split;
neither seeds nor pixels are independent category replications.

With three deliberately selected categories, show each category and the range
of category differences. Do not report population confidence intervals or
significance tests from these three categories. No superiority claim follows
from this pilot alone. No early stopping or seed selection based on outcomes.

Persist normal-only choices and all feasible candidate artifacts before opening
test. Test-best candidates are post-hoc oracles, one per metric and geometry,
restricted to the selector's original D grid (exclude helper baseline dimensions).
Report oracle minus selected performance as selection regret. Plot budget-D
frontiers annotated with N; these are not a full independent N-by-D factorial grid.

## Gates before final study

Check official/reference metric conventions and actual crop/mask/map alignment;
check storage ceilings, feasibility and saturation. Review closest related work
with source locations. Establish a separate upstream implementation reference
before comparing published headline scores. The local extractor/scorer differs.

Freeze final category scope, seeds, primary outcome, comparisons, all caps and
config at a Git commit before final test review. Keep these pilot categories
marked as previously inspected. Further outcome-driven method changes remain
exploratory; record affected runs. New datasets and full MH-PatchCore/PQ are
outside this pilot.
