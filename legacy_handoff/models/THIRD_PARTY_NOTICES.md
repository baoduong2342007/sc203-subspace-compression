# Third-Party Notices & Attributions

Original source code authored in this repository is licensed under the MIT License (see [LICENSE](LICENSE)). The `src/patchcore_budget` package builds upon [patchcore-memory-allocation](https://github.com/MikaelVo639/patchcore-memory-allocation).

## Pretrained Backbones & Reference Methods

- **Torchvision WideResNet50-2 (`IMAGENET1K_V1`):** Provided by PyTorch / Torchvision ([pytorch/vision](https://github.com/pytorch/vision)). Truncated to `layer1` and `layer2` and exported in FP16 for memory-bounded inference.
- **DINOv2 (`vit_small_patch14_dinov2.lvd142m`):** Meta AI DINOv2 ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)) via `timm` / Hugging Face ([timm/vit_small_patch14_dinov2.lvd142m](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)).
- **PatchCore:** Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022 ([amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection)).
- **AnomalyDINO:** Damm et al., *AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2*, WACV 2025 ([dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO)).

## Benchmark Datasets

- **MVTec AD:** Bergmann et al., CVPR 2019 ([mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad)). Subject to MVTec AD non-commercial research license terms.
- **KolektorSDD2:** Bozic, Tabernik, and Skocaj, *Computers in Industry*, 2021 ([data.vicos.si/datasets/KSDD/KolektorSDD2.zip](https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip)).
- **Magnetic Tile Defect:** Huang et al. ([abin24/Magnetic-tile-defect-datasets](https://github.com/abin24/Magnetic-tile-defect-datasets)).

All Python runtime dependencies retain their respective upstream licenses.
