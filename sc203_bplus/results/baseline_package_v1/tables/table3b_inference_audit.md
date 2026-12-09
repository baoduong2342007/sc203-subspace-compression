# Table 3b — Image-level vs class-level inference (Dev-27, AUPRO@0.05)

| comparison | macro_delta_pp | img_ci_low_pp | img_ci_high_pp | img_verdict | class_bca_low_pp | class_bca_high_pp | class_verdict | sign_flip_p | win | tie | loss | worst_class | worst_delta_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2_gptq4@full vs top_fp16@full | -0.087 | -0.119 | -0.056 | EQUIV | -0.161 | -0.033 | EQUIV | 0.0125 | 0 | 26 | 1 | visa/pcb4 | -0.518 |
| Bplus_int8@full vs top_fp16@full | -0.004 | -0.009 | 0.001 | EQUIV | -0.012 | 0.002 | EQUIV | 0.2639 | 0 | 27 | 0 | mvtec_ad/cable | -0.054 |
| C0_dct4@full vs top_fp16@full | -0.409 | -0.501 | -0.328 | INCONCLUSIVE | -0.843 | -0.114 | INCONCLUSIVE | 0.0293 | 3 | 17 | 7 | visa/pcb3 | -3.427 |
| Bplus_int8@256k vs top_fp16@full | -0.136 | -0.199 | -0.071 | EQUIV | -0.252 | -0.056 | EQUIV | 0.0125 | 0 | 24 | 3 | visa/chewinggum | -0.919 |
| top_int8@256k vs top_fp16@full | -0.958 | -1.174 | -0.764 | LOSS | -1.721 | -0.242 | INCONCLUSIVE | 0.0190 | 5 | 5 | 17 | visa/pcb3 | -5.917 |
| Bplus_int8@256k vs top_int8@256k | 0.822 | 0.611 | 1.062 | WIN | 0.039 | 1.528 | INCONCLUSIVE | 0.0446 | 15 | 7 | 5 | visa/chewinggum | -4.556 |
| Bplus_int8@64k vs top_int8@64k | 3.837 | 3.211 | 4.564 | WIN | 0.727 | 6.642 | WIN | 0.0205 | 19 | 2 | 6 | visa/chewinggum | -17.413 |
| C0_dct4@64k vs Bplus_int8@64k | 1.104 | 0.690 | 1.443 | WIN | 0.510 | 2.142 | WIN | 0.0020 | 16 | 9 | 2 | visa/pcb4 | -2.204 |
| S2_gptq4@64k vs C0_dct4@64k | 0.482 | 0.321 | 0.652 | INCONCLUSIVE | 0.045 | 1.114 | INCONCLUSIVE | 0.1028 | 11 | 10 | 6 | mvtec_ad/tile | -1.850 |
| S2_gptq4@64k vs S1_clip4@64k | 0.271 | 0.155 | 0.394 | EQUIV | 0.028 | 0.553 | INCONCLUSIVE | 0.0557 | 8 | 16 | 3 | visa/macaroni1 | -1.039 |
| S2_gptq4@full vs C0_dct4@full | 0.322 | 0.242 | 0.409 | EQUIV | 0.062 | 0.771 | INCONCLUSIVE | 0.0726 | 7 | 17 | 3 | mvtec_ad/zipper | -0.688 |
| S2_gptq4@64k vs top_fp16@full | -0.897 | -0.982 | -0.583 | LOSS | -1.472 | -0.475 | INCONCLUSIVE | 0.0011 | 2 | 11 | 14 | visa/chewinggum | -4.658 |
| S2_gptq4@128k vs C0_dct4@128k | 0.277 | 0.193 | 0.371 | EQUIV | 0.024 | 0.634 | INCONCLUSIVE | 0.1034 | 6 | 19 | 2 | visa/macaroni1 | -0.863 |
| S2_gptq4@64k vs top_S2@64k | 2.309 | 2.017 | 2.862 | WIN | 0.502 | 4.024 | WIN | 0.0192 | 17 | 3 | 7 | visa/chewinggum | -9.566 |
| S2_gptq4@64k vs kmeans_knn@64k | 7.621 | 7.048 | 8.480 | WIN | 4.351 | 11.271 | WIN | 0.0002 | 21 | 1 | 5 | visa/chewinggum | -10.270 |
| S2_gptq4@64k vs lw_minor@64k | -0.092 | -0.021 | 0.046 | EQUIV | -0.258 | 0.019 | EQUIV | 0.2119 | 1 | 23 | 3 | visa/pcb4 | -1.110 |
| S2_gptq4@64k vs S2_784only@64k | -0.605 | -0.744 | -0.182 | INCONCLUSIVE | -1.496 | 0.046 | INCONCLUSIVE | 0.1440 | 6 | 7 | 14 | visa/chewinggum | -6.657 |
| S2_gptq4@64k vs s14_S2_gptq4@64k | 1.535 | — | — | n/a | 0.691 | 2.318 | WIN | 0.0008 | 18 | 6 | 3 | visa/chewinggum | -3.824 |
| S2_gptq4@full vs maha_lw@fixed | 0.423 | 0.323 | 0.619 | INCONCLUSIVE | -0.123 | 1.072 | INCONCLUSIVE | 0.2155 | 11 | 9 | 7 | visa/chewinggum | -2.663 |
| S2_gptq4@64k vs mean_only@fixed | 46.362 | 45.272 | 47.606 | WIN | 39.475 | 53.062 | WIN | 0.0001 | 27 | 0 | 0 | mvtec_ad/leather | 8.576 |

- Estimand caveat: image-cluster CIs quantify test-image sampling uncertainty CONDITIONAL on these 27 fixed Dev classes; class BCa CIs quantify uncertainty when generalizing to unseen classes from the same two dataset strata (n = 15 + 12), so they are wider and lower-powered. Both are shown; neither replaces the locked protocol.
- Verdicts use the locked ±0.50 pp margin, not 0: WIN CI_low > +0.50; LOSS CI_high < −0.50; EQUIV CI inside [−0.50, +0.50]; else INCONCLUSIVE (so S2@128k vs C0@128k [+0.193, +0.371] is EQUIV although it excludes 0).
- S2 was promoted in Stage 7 by a separate pre-registered gate (Δ@64k ≥ +0.30 pp and Bonferroni 97.5% CI_low > 0), which it passed; the INCONCLUSIVE labels here are the ±0.50 vocabulary, not a reversal. ~92% of its 64k gain comes from VisA (+0.883) vs MVTec (+0.080).
- macro_delta_pp = observed CSV Δ; img CI is centred on the bootstrap mean (shift 0.001–0.05 pp).
- img CI: paired image-cluster bootstrap (10k, locked protocol) copied from published JSONs. class BCa: stratified paired class bootstrap, BCa, 10k. sign-flip p: stratified sign-flip permutation (10k). W/T/L: per-class Δ beyond ±0.50 pp.
