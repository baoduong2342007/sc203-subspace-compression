# Allocation implementation

Owner: Bảo. Companion to [method_spec.md](method_spec.md), which defines *what* is computed; this page records *how* the code does it, how to run and audit it, and what it does not yet do.

## Code map

| File | Responsibility |
|---|---|
| `projection.py` | Build-only PCA fit, fused whitening projection, explained-variance dimension |
| `model.py` | Serialized `model.npz`, exact byte accounting (`max_bank_count`), bank fitting |
| `numerics.py` | Blockwise exact 1-NN, seeded row sampling, farthest-first / random bank order |
| `selection.py` | Candidate generation, calibration losses, eligibility per method, tie handling |
| `audit.py` | Reloads selected models, checks them against B and summarizes pool/B limits |
| `oracle.py` | Post-hoc evaluation of every feasible candidate on test (never used for selection) |

## Candidate generation

For each variant `(raw | pca | whitened, D)`:

1. Fit the transform on build (PCA once per run; projections per D).
2. For every budget B compute two counts with `max_bank_count`:
   - `budget_max_count`: the largest N whose full archive fits B, ignoring the pool;
   - `bank_count = min(budget_max_count, pool size)`.
3. Compute **one** bank order of length `max(bank_count over B)` and take its prefix for each B.

Step 3 is exact, not an approximation. Farthest-first traversal with a fixed seed picks the same first k points whatever the requested length, and the seeded random sampler takes a prefix of one permutation. `tests/test_allocation.py` checks both properties and also compares each shared-order bank with an independent per-budget fit. Before this change the order was recomputed for every budget.

The NPZ size depends only on array shapes and dtypes, so `max_bank_count` probes zero-valued arrays. It is exact at the byte boundary (also tested): N fits at B = size(N) and N − 1 is the maximum at size(N) − 1.

## Candidate columns (`candidates.csv`)

| Column | Meaning |
|---|---|
| `candidate_key` | `<variant>_d<D>__b<B>`; joins candidates, selections and oracle output |
| `bank_count`, `budget_max_count` | Actual N, and the N that B alone would allow |
| `binding_limit` | `budget` if B decided N; `pool` if `max_bank_pool` or the available patches did |
| `pool_saturated` | True when N equals the pool size |
| `artifact_bytes`, `unused_bytes` | Exact archive size and `B − artifact_bytes` |
| `bank_bytes`, `mean_bytes`, `projection_bytes`, `container_bytes` | Byte breakdown |
| `bank_fraction`, `transform_fraction`, `container_fraction` | Same breakdown as a share of B |
| `reconstruction`, `coverage`, `joint` | Normal-calibration losses on the scale S (see method spec) |
| `variance_dimension` | D chosen by the explained-variance rule for this run |
| `candidate_seconds` | Bank slicing plus calibration losses for this cell |
| `variant_transform_seconds`, `variant_ordering_seconds` | Shared per variant; repeated on each budget row, so sum once per variant |

A **pool-bound** candidate does not test the N–D trade-off at that B: more budget would not change its bank. Report these cells, and do not interpret a "larger D wins" pattern there as evidence about allocation.

## Selection rules

- Eligibility per method is a single function, `selection.eligible`, shared with the oracle.
- `choose` takes the minimum loss. Losses within `tie_tolerance × |best|` of the best are treated as tied (default 1e-6, intended only to absorb float32 rounding); ties go to fewer artifact bytes, then smaller D. Exact ties do occur: the hand example in `tests/test_allocation.py` has D = 1 and D = 2 with identical joint loss.
- `include_raw_in_joint` (default `false`) adds the raw D = P candidate to joint, reconstruction-only and coverage-only. It is comparable on the same scale because raw has R = 0 and its coverage is the full-space distance. Turning it on is a protocol decision for Minh.
- Selection rows record `eligible_candidates` and `tied_candidates`.

### Observations to discuss before freezing the protocol

- With α = 0.5, `joint = (R + C) / 2`, and R + C is the mean squared distance from each calibration patch to the reconstruction of its nearest bank entry in the original feature space (tested). So α = 0.5 is a natural setting, not an arbitrary one.
- R decreases as D increases; C usually increases with D because N falls. Reconstruction-only therefore tends to select the largest feasible D and coverage-only the smallest. In the hand example this holds exactly. Check on real candidates before interpreting these ablations.

## Running

```bash
python -m patchcore_budget run --cache artifacts/cache/bottle --config configs/mvtec_pilot_v2.json --out results/bottle_v2_seed0
python -m patchcore_budget audit --run results/bottle_v2_seed0      # exit code 1 if any check fails
# Only after the protocol is frozen and selections are final:
python -m patchcore_budget oracle --run results/bottle_v2_seed0 --cache artifacts/cache/bottle
```

`audit` writes `audit.json` and `audit.md` into the run directory. It reloads every selected model and checks file size ≤ B, size = recorded `artifact_bytes`, recorded SHA-256 and bank shape. It also tabulates every candidate's limiting factor. It never reads the test cache.

`oracle` writes only under `<run>/oracle/`. It refuses to run unless the run is complete and the build/calibration/test caches and `selected_configs.json` hash to the recorded values. It then re-creates every candidate from normal data, proves that the selected models reproduce bit-for-bit (by hash), opens test, and verifies that the selected candidates reproduce the run's own metrics. Outputs:

The run now also hashes `config.json` and `candidates.csv` before test access and
records every feasible candidate model hash. Oracle verifies the original grid,
configuration and all candidate hashes before opening test. Runs without these
provenance fields are refused with an explicit legacy-run message; preserve them
and use their original code, or rerun into a new output directory. This prevents
silently enlarging the oracle grid after outcomes are known.

- `candidate_metrics.csv`: test metrics for every feasible candidate (the N–D surface);
- `oracle_gap.csv`: per selection, `oracle_<metric>` = best value among the candidates that method could choose at that B, `gap_<metric> = oracle − selected`, and `best_any_<metric>` over all feasible candidates at that B;
- `oracle.json`: provenance and the rule that these numbers must not feed back into selection.

## Configurations

| File | Purpose |
|---|---|
| `configs/mvtec_pilot.json` | Original pilot. With Wide-ResNet50-2 (P = 1536), `max_bank_pool = 2048` caps N in 8 of 12 PCA cells, so B is rarely binding |
| `configs/mvtec_pilot_v2.json` | Proposed pilot: pool large enough for B to bind for every D at the listed budgets |
| `configs/mvtec_resnet18_pilot_v2.json` | Completed three-category ResNet18 pilot: 8192 pool, 256/512 KiB, strict ties; original run commit 70ce159 |
| `configs/sensitivity/*.json` | One-factor variations of v2 (α, sampler, whitening ε, calibration cap, raw in joint) |

Expected N under v2 for P = 1536 (estimated from the byte formula; `audit` reports the exact values):

| B | raw | D=16 | D=32 | D=64 | D=128 |
|---|---:|---:|---:|---:|---:|
| 0.5 MiB | 85 | 6,550 | 2,507 | 485 | infeasible |
| 1 MiB | 170 | 14,742 | 6,603 | 2,533 | 498 |
| 4 MiB | 682 | 63,894 | 31,179 | 14,821 | 6,642 |

A category with fewer build patches than 65,536 will still be pool-bound at small D and large B; `binding_limit` shows this.

## Cost

See [validation.md](validation.md#allocation-timing) for measured selection times. Cost is dominated by farthest-first ordering (O(N × pool × D) per variant) and, for the raw variant, by full-dimensional distance updates.

## Not implemented

- Official MH-PatchCore integration (planned after Gate 2; see roadmap). `whitened_joint` remains a local ablation.
- Approximate coreset (random projection before farthest-first) or approximate search indexes; either would change the method and the byte accounting and needs a protocol update.
- The large-pool proposal has not been benchmarked to completion. A separate
  [three-category pretrained pilot](pilot_v2_findings.md) is available, and 42
  seed-0 model hashes reproduce with the optimized selector from normal caches.
