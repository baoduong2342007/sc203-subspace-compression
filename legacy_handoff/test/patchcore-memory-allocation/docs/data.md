# Data and cache contract

## Dataset placement

Download MVTec AD separately from its [official dataset page](https://www.mvtec.com/company/research/datasets/mvtec-ad). Preserve the dataset's terms. Do not commit images or redistribute them through this repository.

```text
data/mvtec_ad/bottle/
  train/good/*.png
  test/good/*.png
  test/<defect>/*.png
  ground_truth/<defect>/*_mask.png
```

`prepare-mvtec` records relative paths and seeded image-level normal splits. It checks required anomaly-mask paths and duplicate IDs/paths. Paths are resolved inside the dataset root at extraction time. Content-identical images under different names are not automatically detected; review dataset provenance when adapting new sources.

## Optional image extraction

The extractor uses a frozen Torchvision ResNet18 or Wide-ResNet50-2 with explicit `IMAGENET1K_V1` weights, layer2/layer3 local average pooling, feature-map alignment and channel concatenation. Images are resized by short edge, center-cropped and ImageNet-normalized. Masks use the corresponding nearest-neighbor resize/crop.

The feature extractor uses [Torchvision's feature extraction API](https://docs.pytorch.org/vision/stable/feature_extraction.html). Weight identifiers and preprocessing are explicit because [Torchvision distinguishes multiple weight recipes](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html).

This fusion is a controlled local feature representation, not the official PatchCore embedding implementation. It accumulates a whole split's cache in RAM; a large dataset may require a future sharded/memmap extractor. Deterministic Torch operations are requested; unsupported device operations fail rather than silently claiming determinism.

## Cache files

An experiment directory contains `build.npz`, `calibration.npz`, `test.npz`. Archives load with `allow_pickle=False`.

| Field | Contract |
|---|---|
| `features` | finite float32 `[images, grid_h, grid_w, P]`; fixed grid across splits |
| `image_ids` | unique string IDs; no IDs shared between splits |
| `split` | exactly build, calibration or test |
| `metadata_json` | JSON including nonempty `feature_signature`, `dataset`, `category` and extractor provenance; dataset/category must match across splits |
| `labels` | test only, binary `[images]`; 1 means anomaly |
| `masks` | test only, binary `[images, mask_h, mask_w]`; normal masks are empty |

Training/calibration caches reject labels or masks. Compatibility checks reject split overlap, mismatched grid/dimension and mismatched feature signatures. Cache hashes are written into run provenance. Custom caches must preserve these semantics and must only put known normal images in build/calibration.

## Other datasets

VisA and BTAD require explicit adapters/manifests matching this contract. They are not currently implemented. Document each dataset's official split, masks, access and terms before extending the pipeline.
