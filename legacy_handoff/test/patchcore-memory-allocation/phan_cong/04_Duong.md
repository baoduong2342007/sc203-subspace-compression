# Person 4 — Dương: Evaluation, experiments and analysis

## Shared objective

Evaluate how N–D memory allocation affects anomaly detection/localization under a fixed byte budget B, and whether separate normal calibration can choose useful configurations. N counts stored patch vectors; D counts their dimensions.

Build data fits transformations/banks; calibration chooses configurations; test evaluates a locked method. Report quality, storage and cost together. A negative result is still a valid finding when the experiment is fair.

## Team and ownership

| Number | Person | Responsibility |
|---|---|---|
| 1 | [Minh](01_Minh.md) | Questions, method and protocol |
| 2 | [Huy](02_Huy.md) | Data, features and baseline |
| 3 | [Bảo](03_Bao.md) | Byte accounting and selector |
| 4 | **Dương** | Evaluator, run tracking, results and failure analysis |

**Your outcome:** explain whether the method helps, at which categories/budgets, where it fails and what additional cost it incurs.

## Work already available

The starter includes AUROC/AUPRO, prediction persistence, algorithm-seed sweeps and Markdown/SVG reporting. Read [protocol](../docs/experiment_protocol.md), [status](../docs/implementation_status.md), `metrics.py`, `runner.py` and `report.py`. Confirm evaluator conventions before comparing to published values.

## Tasks

### 1. Validate the evaluator

- [ ] Confirm binary labels, score direction, image IDs, anomaly-map dimensions and resize/crop alignment with Huy.
- [ ] Cross-check image/pixel AUROC and AUPRO against an agreed reference on known examples and a real pilot.
- [ ] Record AUPRO FPR limit 0.3, normalization and 8-connectivity; explain reference discrepancies.
- [ ] Preserve undefined metric cases as null with reported counts.
- [ ] Agree on primary/secondary metrics and aggregation with Minh before final evaluation.
- [ ] Add low-FPR/AUPIMO only when correctly implemented and supported by available normal data.

### 2. Track experiments and enforce fair comparisons

- [ ] Keep a run registry with dataset/category, method, B/N/D, seed, config commit, status and artifact paths.
- [ ] Obtain locked manifests from Huy and protocol/config version from Minh.
- [ ] Audit common encoder, preprocessing, sampling controls, scoring, maps and hardware.
- [ ] Review actual stored bytes with Bảo, including transformations and any search index.
- [ ] Report actual used bytes and budget ceiling; mark unconstrained references separately.
- [ ] Confirm normal-only choices were persisted before test was opened.
- [ ] Log failed/infeasible runs and later exploratory changes explicitly.

### 3. Measure quality and cost

- [ ] Evaluate raw, fixed-D, variance-only, joint and the two single-loss controls.
- [ ] Evaluate the local whitening ablation; do not relabel it as full MH-PatchCore.
- [ ] Report per-category values, seed variation and equal-category averages per dataset.
- [ ] Check category/seed coverage before comparing dataset means.
- [ ] Report whole-artifact bytes, total candidate search/selection cost and batch-1 feature latency.
- [ ] Record hardware, thread counts, warm-up, repeats and timing scope.
- [ ] Improve isolated process memory/full-image latency measurements when needed; current process peak RSS is cumulative and current latency excludes the encoder.

### 4. Answer the research questions

- [ ] RQ1: show quality–memory curves and, once all-candidate evaluation is added, N–D surfaces at fixed B.
- [ ] RQ2: compare normal-selected choices with simple baselines and an explicitly post-hoc oracle over the evaluated candidates.
- [ ] Do not use oracle/test results to retune the deployed selector.
- [ ] Compare reconstruction-only, coverage-only and joint losses to explain component effects.
- [ ] Analyze categories, budgets, seeds, false positives and small-defect failures rather than only global means.
- [ ] Define example-selection and defect-size grouping rules in advance, or label those analyses exploratory.
- [ ] Save examples of success and failure with image, mask and anomaly map using clear scales.

### 5. Write and package results

- [ ] Own Results, Discussion and Limitations.
- [ ] Review every conclusion with Minh against actual tables/logs.
- [ ] Verify artifact/config/byte labels with Huy and Bảo.
- [ ] Keep raw result tables and scripts that regenerate figures, not just screenshots.

## Deliverables

| Artifact | Current location / planned output |
|---|---|
| Verified evaluator and conventions | `src/patchcore_budget/metrics.py`, protocol updates |
| Run tracking and per-run results | Registry plus `metrics.csv/json`, predictions and run status |
| Cost interpretation and improvements | Timing files, environment metadata and dedicated measurements |
| Reproducible summaries | `report.py`, per-category/dataset CSV, Markdown and SVG |
| Oracle/failure analysis | Separate post-hoc outputs and representative maps |
| Report draft | Results, Discussion and Limitations |

## Suggested four-week sequence

| Week | Output |
|---|---|
| 1 | Metric reference checks, result schema and map-alignment review |
| 2 | Real pilot report, fairness audit and frozen evaluation rules |
| 3 | Agreed MVTec evaluations, category/seed tables and first analysis |
| 4 | Extensions already agreed, failure analysis and final report |

**Start now:** run metric/workflow tests and inspect the generated synthetic report. Agree on prediction/mask schema with Huy before waiting for Bảo's final selector.

## Completion criteria

- [ ] Evaluator behavior is independently checked and differences from references are explained.
- [ ] Every result traces to configuration, split, seed, model and byte count.
- [ ] RQ1/RQ2, ablations, costs and failures are addressed without test-driven retuning.
- [ ] Category/seed coverage and uncertainty are visible.
- [ ] Another teammate can regenerate tables/figures from saved outputs.

Read [AUPIMO](https://bmva-archive.org.uk/bmvc/2024/papers/Paper_223/paper.pdf), [its implementation](https://github.com/jpcbertoldo/aupimo), [Product Quantization](https://doi.org/10.1109/TPAMI.2010.57) and [CoDIT edge anomaly detection](https://doi.org/10.1109/CoDIT70676.2026.11630815).
