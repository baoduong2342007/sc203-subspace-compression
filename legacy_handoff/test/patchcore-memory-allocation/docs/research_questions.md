# Research questions

## Shared objective

Study the quality/cost tradeoff between exemplar count N and descriptor dimension D at a fixed deployable storage budget B. Determine whether held-out normal features can choose a useful allocation without defect labels.

N counts patch vectors, not images. B includes the bank, transformation and any persisted search structure; the common encoder is reported separately.

## RQ1 — Allocation under a shared budget

How does N–D allocation affect detection, localization, latency and storage? Compare the raw-feature budget baseline, fixed-D PCA and feasible candidate dimensions with a consistent encoder, scorer and evaluator. Report actual bytes, not only N×D. Do not assume smaller D makes inference faster when N grows.

## RQ2 — Selection using only normal data

Can build-fitted transformations plus held-out normal reconstruction/coverage select configurations competitive with simple allocation baselines? The joint selector and two single-loss ablations test this hypothesis. A test-best candidate may be analyzed after evaluation as an oracle, never used to choose a deployable configuration.

## Evidence required

- Per-category results and dataset macro averages, with seed variation and actual category/seed coverage.
- Controlled comparisons and ablations, cost accounting and failure examples.
- Literature-backed novelty argument focused on a specific allocation rule/protocol.
- Clear separation of synthetic smoke tests, pilot exploration and final frozen evaluation.

A negative selector result is valid evidence. No superiority, novelty or publication outcome is established by this starter repository.
