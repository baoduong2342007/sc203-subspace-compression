# Implemented method, version 0.1

Owner: Minh (research specification), Bảo (implementation). Status: **pilot hypothesis**, subject to protocol review before final testing.

## Inputs and selection boundary

The selector takes build patch features, separate normal calibration features and an explicit configuration. It has no test-feature or label argument. The runner writes selected configurations and model hashes before opening the test cache.

For one category and budget B, the candidate dimensions are the configured D values. Fixed-D and variance-only baselines may require additional dimensions; those helper dimensions are not added to the joint selector's candidate set.

## Build-only transformations

For original dimension P, fit a mean μ and PCA rows U_D on the recorded build sample. Fit uses a seeded uniform patch sample up to `max_fit_patches`, then dense NumPy SVD. Feasible PCA dimensions are at most min(P, fitted patches − 1). This is a dimensional limit, not an automatic numerical-rank estimate.

For ordinary PCA, z = (x − μ) U_Dᵀ. For whitening, z = (x − μ) U_Dᵀ G, where diagonal G has entries 1 / sqrt(λ_j + ε · max(mean(λ_1…λ_D), 10⁻¹²)). ε is fixed in config.

The deployed projection fuses U_DᵀG into one float32 matrix. No separate covariance matrix is required at inference. Its actual stored matrix is charged to B. Reconstruction uses inverse G⁻¹U_D only during calibration and does not require a deployed inverse matrix.

## Bank construction and exact B

Use the same seeded build-only source pool, capped at `max_bank_pool`, for all candidates. Transform this pool into each candidate's space and select a seeded farthest-first coreset or seeded random subset. Sampling order is recomputed in each candidate space and recorded through seed/config; whitening changes this geometry.

For each D, choose the largest N fitting the available pool and full serialized artifact. Each variant computes one sampling order for its largest feasible N and uses its prefix for smaller budgets; farthest-first and seeded random orders are prefix-consistent, so this equals recomputing per budget. Each candidate records whether B or the pool limited N (`binding_limit`). The archive stores float32 bank, float32 mean/projection (empty for the identity baseline), and a format version. Exact uncompressed NPZ bytes, including array headers and container overhead, must be ≤ B. Infeasible candidates and baselines are reported explicitly without fallback. Pool limits can leave budgets underfilled.

The common backbone is outside B because it is shared across candidates; report it separately. The current exact search has no persisted index or duplicate bank. A future index must be added to accounting before comparisons.

## Normal-only losses on one scale

For each calibration x, choose nearest bank entry z_b in the candidate's inference space. Let x̂ = z G⁻¹U_D + μ and x̃_b = z_b G⁻¹U_D + μ.

```text
R_D   = mean ||x − x̂||² / S
C_N,D = mean ||(z − z_b) G⁻¹U_D||² / S
L_N,D = α R_D + (1 − α) C_N,D
```

S is the mean squared centered build-feature norm, measured on the same recorded build fit sample and clamped at 10⁻¹². S is common to dimensions, so both losses use the original feature scale. Orthogonality gives ||x − x̃_b||² = ||x − x̂||² + ||(z − z_b)G⁻¹U_D||² up to floating-point error. The whitening branch chooses neighbors in whitened geometry but evaluates coverage after mapping back to the original PCA subspace.

Default α = 0.5 is a preset pilot hypothesis, not a test-tuned optimum. At α = 0.5, L = (R + C) / 2 and R + C equals the mean squared original-space distance from a calibration patch to the reconstruction of its nearest bank entry, so this value has a direct interpretation. Reconstruction-only minimizes R; coverage-only minimizes C; joint minimizes L. Losses within a relative `tie_tolerance` (default 10⁻⁶, for floating-point rounding only) of the minimum are ties; ties use fewer actual artifact bytes, then smaller D. Fixed and variance baselines select their predetermined D regardless of calibration losses.

`include_raw_in_joint` (default false) adds the untransformed D = P candidate to the joint and single-loss selectors. Raw has R = 0 and its coverage is the full-space distance, so it lies on the same scale. Whether to enable it is an open protocol decision.

Caches use a fixed patch grid, so uncapped calibration gives equal total weight to every image. With `max_calibration_patches` active, rows are sampled uniformly; equal image weights then hold in expectation. Record the cap and assess its sensitivity. No per-candidate normalization or test-based weight fitting is used.

## Scoring and maps

Patch score is Euclidean 1-NN distance in the deployed candidate space. Image score is the maximum raw patch distance. Maps use shared align-corners bilinear resizing to mask size and optional separable Gaussian smoothing. Image scores are computed before smoothing. This controlled local pipeline does not claim equality to the official PatchCore implementation.

## Unresolved research choices

Minh and Bảo must decide `include_raw_in_joint` and assess selector sensitivity, candidate ranges, small-normal-set behavior, pool truncation, whitening regularization and final budgets using the pilot protocol. Do not change these after reviewing final test results without labeling the change exploratory.
