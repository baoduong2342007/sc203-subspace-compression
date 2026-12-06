# Roadmap and acceptance gates

## Gate 1 — Establish the pilot

Technical evidence is available in the [pilot v2 findings](pilot_v2_findings.md)
and review bundle. A teammate rerun/review remains distinct from the automated
checks already completed.

- Huy runs a pretrained category end to end and records extraction/cache cost.
- Bảo checks byte accounting, pool saturation and candidate feasibility at pilot budgets.
- Dương validates metrics against an agreed reference implementation and reviews map alignment.
- Minh reviews related work and finalizes the selector/protocol definition.

Accept when another teammate can reproduce the category run and explain every selected N/D/byte count.

## Gate 2 — Improve the controlled experiment

All-candidate evaluation, oracle gaps, paired summaries and budget-D/calibration
diagnostics are implemented and exercised on nine runs. The joint selector's
negative comparison with fixed-D64 is an observed pilot result, so investigate
the proxy and keep any redesign exploratory before expanding the benchmark.

PR #2's shared bank-prefix optimization, storage audit and oracle are integrated.
Its 65,536-patch config remains a separate large-pool proposal; the completed
ResNet18 pilot has its own config and preserved provenance.

- Add post-hoc evaluation of all feasible candidate configurations and oracle-gap analysis, isolated from selection.
- Add category-level N–D surfaces, reconstruction/coverage diagnostics and failure maps.
- Compare pool/fit/calibration caps, random versus coreset sampling and regularization sensitivity.
- Establish an upstream PatchCore reference using recorded commits/configurations.
- Integrate MH-PatchCore carefully; distinguish original execution from budget-adapted variants and separate whitening from allocation.

Accept when comparisons are fair and the final protocol is frozen before final testing.

## Gate 3 — Run and report the study

- Run all agreed categories and algorithm seeds, then additional datasets if adapters are validated.
- Add isolated memory/latency measurement, full-image inference timing and low-FPR analysis where supported.
- Report per-category and per-dataset results, uncertainty, coverage differences and failure cases.
- Assemble the report without upgrading hypotheses to facts.

## Later extensions

Out-of-core extraction/PCA, accelerated nearest-neighbor indexes, streaming merge-reduce banks, ASO adaptation, PQ/OPQ and deployment export. Each changes cost or method assumptions and needs an explicit protocol update.
