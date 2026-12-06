# Upstream references and provenance

The initial research direction and task ownership came from the team's existing review and proposal. This repository implements original starter code; it does not vendor upstream source or include the proposal PDF.

| Source | Use in this repository / reading task |
|---|---|
| [PatchCore paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf), [official code](https://github.com/amazon-science/patchcore-inspection) | Reference for patch-bank anomaly detection; Huy must assess differences before numerical reproduction claims |
| [MH-PatchCore](https://arxiv.org/abs/2605.27748), [code](https://github.com/NickF93/MH-PatchCore) | Reference for covariance-aware/streaming study; full upstream method is not implemented here |
| [PCA review](https://doi.org/10.1098/rsta.2015.0202) | Minh/Bảo: dimensionality reduction and limits of variance-based selection |
| [Lite PatchCore](https://www.scitepress.org/PublishedPapers/2026/142532/) | Minh: compare allocation/selection protocol and joint compression claims |
| [CFA](https://arxiv.org/abs/2206.04325) | Minh: inspect memory-compression experiments and distinguish learned adaptation |
| [ASO PatchCore](https://www.scitepress.org/PublishedPapers/2026/144451/) | Bảo: inspect automatic bank-size selection for a later comparison |
| [Incremental dimension reduction](https://openaccess.thecvf.com/content/CVPR2023W/VAND/papers/Lee_Memory-Efficient_and_GPU-Oriented_Visual_Anomaly_Detection_With_Incremental_Dimension_Reduction_CVPRW_2023_paper.pdf) | Huy: possible future bounded fitting strategy |
| [AUPIMO paper](https://bmva-archive.org.uk/bmvc/2024/papers/Paper_223/paper.pdf), [code](https://github.com/jpcbertoldo/aupimo) | Dương: later low-FPR evaluation; AUPIMO is not the AUPRO currently implemented |
| [Product Quantization](https://doi.org/10.1109/TPAMI.2010.57) | Dương/Bảo: later quantized representation comparison |
| [CoDIT edge anomaly detection](https://doi.org/10.1109/CoDIT70676.2026.11630815) | Dương: later storage/latency comparison |
| [Stropeni et al., Efficient Visual Anomaly Detection at the Edge](https://arxiv.org/abs/2603.20288) | PQ-based PatchCore-Lite; distinct from Lardon et al.'s Lite PatchCore; Sections III-C2–3 explicitly account for codes and codebooks |

Implementation API sources checked while creating the starter:

- [Official PatchCore implementation](https://github.com/amazon-science/patchcore-inspection/blob/main/src/patchcore/patchcore.py): confirms that official feature aggregation differs from our explicit local concatenation.
- [Torchvision feature extraction](https://docs.pytorch.org/vision/stable/feature_extraction.html) and [Wide-ResNet50-2 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html).
- [NumPy NPZ storage format](https://numpy.org/doc/stable/reference/generated/numpy.savez.html): the entire uncompressed archive is charged to B.

These links are research starting points, not a completed citation or novelty audit. Verify versions, bibliographic metadata and the exact relevant sections before manuscript submission.

## Research workflow provenance

The pilot analysis plan and evidence appraisal were assisted by the
`scientific-critical-thinking` and `statistical-analysis` procedural skills.
This is a workflow disclosure, not evidence for detector performance:
Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, and Aubrey M. Brueckner
(2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research
Agents*, [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065).
Metadata checked against the current arXiv record on 2026-11-05.
