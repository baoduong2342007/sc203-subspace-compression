# Person 1 — Minh: Research design and method specification

## Shared objective

Study how to allocate PatchCore-style memory between **N stored patch descriptors** and **D dimensions per descriptor** at a fixed byte budget B. Test whether separate normal calibration data can select a useful allocation without defect labels.

Build data fits transformations and banks. Calibration data selects configurations. Test data measures the locked method. Synthetic demo results check the software; they do not prove detection quality or novelty.

## Team and ownership

| Randomly assigned number | Person | Responsibility |
|---|---|---|
| 1 | **Minh** | Questions, related work, method and protocol |
| 2 | [Huy](02_Huy.md) | Data, features and baseline pipeline |
| 3 | [Bảo](03_Bao.md) | Byte allocation and selector |
| 4 | [Dương](04_Duong.md) | Evaluation, experiments and analysis |

**Your outcome:** Bảo can implement the method and Dương can evaluate it without guessing important research decisions.

## Work already available

Read [research questions](../docs/research_questions.md), [implemented method](../docs/method_spec.md), [draft protocol](../docs/experiment_protocol.md) and [implementation status](../docs/implementation_status.md). These are reviewable starting points; the final protocol is not frozen.

## Tasks

### 1. Finalize the questions and claims

- [ ] Define RQ1: how N–D allocations affect detection/localization and cost under B.
- [ ] Define RQ2: whether normal-only selection competes with fixed-D/variance rules and approaches a post-hoc test-best candidate.
- [ ] State the reconstruction-plus-coverage hypothesis and what would count as evidence against it.
- [ ] Define the scope of a defensible contribution; do not call joint compression itself novel.

### 2. Audit the closest prior work

- [ ] Read PCA review, Lite PatchCore and CFA deeply; coordinate ASO/MH-PatchCore reading with Bảo.
- [ ] Fill [the related-work matrix](../docs/related_work_matrix.md): N rule, D rule, selection data and storage accounting.
- [ ] Record exact page/table/algorithm/code locations for important claims.
- [ ] Distinguish fixed-feature allocation from learned descriptor adaptation, whitening, quantization and streaming changes.
- [ ] Identify which comparison is required to support the proposed distinction.

### 3. Review and refine the selector

- [ ] Review the implemented reconstruction/coverage formulas with Bảo, including the common original-feature scale.
- [ ] Specify input/output, candidate set, normalization, α, whitening regularization and tie-breaking.
- [ ] Review fixed-grid image weighting and the consequences of calibration patch subsampling.
- [ ] Decide how to handle infeasible D/B, small normal sets, rank limits and underfilled budgets.
- [ ] Check a small hand-calculated example against the code.
- [ ] Preset parameters or select them using an explicit normal-only protocol; never tune against test defects.

### 4. Freeze the experiment design with the team

- [ ] With Huy: agree on image split, encoder/weights, preprocessing and scoring.
- [ ] With Bảo: choose feasible B/D ranges and fit/pool/calibration caps after the pilot.
- [ ] With Dương: choose the primary metric, repeat policy, aggregation and failure analysis rules.
- [ ] Specify matched-budget baseline and ablation comparisons.
- [ ] Keep the local whitening ablation distinct from an official MH-PatchCore reproduction.
- [ ] Record a protocol/config commit before final evaluation; log later changes as exploratory.

### 5. Write the research report

- [ ] Own Introduction and Related Work.
- [ ] Co-write Method with Bảo so equations, code and accounting agree.
- [ ] Review Results/Discussion with Dương and remove unsupported superiority/novelty claims.

## Deliverables

| Deliverable | Destination | Recipient |
|---|---|---|
| Research questions and hypotheses | `docs/research_questions.md` | Everyone |
| Verified closest-work matrix | `docs/related_work_matrix.md` | Everyone |
| Complete method specification | `docs/method_spec.md` | Bảo, Dương |
| Versioned final protocol | `docs/experiment_protocol.md` and configs | Huy, Bảo, Dương |
| Introduction, Related Work, Method draft | Team report | Everyone |

## Suggested four-week sequence

| Week | Output |
|---|---|
| 1 | RQs, closest-work evidence and reviewed selector specification |
| 2 | Resolve pilot ambiguities and freeze protocol with the team |
| 3 | Draft the background/method and audit experimental fairness |
| 4 | Check conclusions against evidence and finalize limitations/citations |

Adjust this schedule to the actual deadline. **Start now:** read the implemented method, annotate open decisions and send Bảo a reviewed specification while Huy and Dương build their parts.

## Completion criteria

- [ ] No important implementation/evaluation decision is left implicit.
- [ ] Prior-work claims have traceable evidence and the contribution is appropriately bounded.
- [ ] The locked protocol precedes final test evaluation.
- [ ] The report matches actual code/results and acknowledges negative findings.

Reading links: [PCA](https://doi.org/10.1098/rsta.2015.0202), [Lite PatchCore](https://www.scitepress.org/PublishedPapers/2026/142532/), [CFA](https://arxiv.org/abs/2206.04325), [ASO](https://www.scitepress.org/PublishedPapers/2026/144451/), [MH-PatchCore](https://arxiv.org/abs/2605.27748).
