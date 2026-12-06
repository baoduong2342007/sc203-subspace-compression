# Related-work extraction sheet

Owner: Minh, supported by the implementation owners. Source-bounded extraction
updated 2026-11-05. These observations identify comparisons; they do not establish
novelty. "Not established" means the stated source location does not establish
equivalence to our protocol, not that the entire literature lacks the idea.

| Work | Extract N rule | Extract D rule | Data used to select | Byte accounting | Evidence location | Difference to test |
|---|---|---|---|---|---|---|
| PatchCore | Preset coreset fraction, e.g. 10% in the IM224 example | Configured embedding dimensions via adaptive pooling; temporary projection for coreset selection is distinct | Normal train features; no held-out R/C selector in the recorded recipe | FAISS bank and parameter files; equivalence to our full-NPZ ceiling not established | [Pinned official recipe](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/sample_training.sh), `common.py:MeanMapper/Aggregator`, `sampler.py` | Fixed byte ceiling and normal-calibration allocation, with a common local encoder/scorer |
| MH-PatchCore | Canonical final K=1000, local coreset 256; budget ablations vary K | IPCA retained variance 0.99 in canonical configuration | Normal batches fit reduction/covariance/bank; held-out joint R/C selection is not established by these sections | Peak RAM, fit time and inference telemetry; this is a different resource estimand | [Sections 3.2–3.3, 4.2–4.5 and Table 2](https://arxiv.org/html/2605.27748v1) | Keep covariance geometry, streaming construction and allocation as separate effects; local whitening is not MH-PatchCore |
| Lite PatchCore (Lardon et al.) | Early stop using a history of descriptor differences, threshold tau and history length h | PCA fitted after coreset selection; reported configurations include PCA-32/PCA-64 | Normal coreset for stopping/PCA; tuning provenance of tau/h/D remains unverified | Section 5.2 measures the stored FAISS bank file; complete projection-plus-bank equivalence not established | [Algorithm 1, Sections 5.2–5.3 and 7.1, publisher-indexed text](https://www.scitepress.org/publishedPapers/2026/142532/pdf/index.html) | Already combines N/D compression; distinguish held-out-normal joint selection and charged transform bytes |
| CFA | Initial first-image K-means bank followed by normal-image EMA updates | Learned target-oriented patch descriptor; Table 6 varies dimension and patch compression ratios | Normal training, including learned feature adaptation | Compression ratios/activations and throughput; full persisted-artifact equivalence not established | [Section 3.2, Algorithm 1, Section 4.3/Table 6](https://arxiv.org/html/2206.04325) | Both patch and dimension reduction already studied; our fixed-feature normal-only allocation is the narrower question |
| ASO PatchCore | Minimize distance to origin on normalized bank-size/representative-distance curve, capped by 10% traversal | Feature pipeline retained; no joint D selector specified in the ASO rule | Greedy normal-feature distances; no defect labels enter the stated decision rule | Coreset memory ratio relative to 10% baseline, rather than an identical total-byte ceiling | [Section 3.2, Eqs. 7–8; Section 4.1](https://www.scitepress.org/publishedPapers/2026/144451/pdf/index.html) | Closest normal-only bank-size selector; compare its rule without describing it as label-dependent |
| PQ PatchCore-Lite (Stropeni et al., distinct from Lardon et al.) | Standard coreset bank precedes quantization | Subspace count/code width controls representation; codebooks learned with K-means | Normal train bank and quantizer; joint calibration-based N/D search not established | Explicit index bytes plus codebook bytes, Section III-C2 | [Sections III-C2–3, IV-B](https://arxiv.org/html/2603.20288v1) | Future equal-total-byte comparison must charge codebooks and any retained search structure, not just compressed codes |

Use the [source list](references.md). Add exact page/table/algorithm/code locations. Mark absent or unclear details as such; do not infer novelty from missing information in an abstract.

## Working contribution statement

Study whether a build-fitted, held-out-normal reconstruction/coverage criterion
can choose a useful bank-size/dimension allocation under a ceiling on the
complete serialized feature-to-score artifact. Compare simple rules, quantify
post-hoc selection regret and document failure cases. This is a candidate
contribution, conditional on controlled evidence and a broader literature audit.
Joint compression, whitening, and normal-only bank selection are not individually
new claims supported by this audit.

The Lite PatchCore direct download was blocked by the publisher; its indexed
Algorithm 1 and Sections 5.2–5.3/7.1 were accessible. The hyperparameter tuning
policy remains unverified; do not describe it as test-label dependent.
This is a targeted six-work comparison, not a systematic literature review.
