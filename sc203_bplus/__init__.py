"""SC203 v3 (B++) — Adaptive Dual-Side 2D-DCT Packed-INT4 + QR Subspace Compression."""

PROTOCOL_VERSION = "sc203-v3-bplus-2026-12"

from .subspace_codec import (
    PCASpectrum,
    SubspaceCodecConfig,
    allocate_columns_for_budget,
    bytes_per_column,
    dct2_matrix,
    deserialize_class_bank,
    encode_class_bank,
    fit_pca_spectrum,
    gaussian_blur_separable,
    load_class_bank,
    mtop1p_score,
    principal_angle_sin_max,
    quantize_int8_columns,
    quantize_pack_int4_columns,
    score_multiscale_bank,
    select_basis,
    serialize_class_bank,
    unpack_dequant_int4_columns,
)
from .metrics import (
    ExtendedLocalization,
    binary_auroc_and_ap,
    evaluate_predictions,
    paired_image_bootstrap,
    pixel_auroc_and_ap_device,
)
from .checkpointing import AtomicDriveCheckpoint

__all__ = [
    "PROTOCOL_VERSION",
    "PCASpectrum",
    "SubspaceCodecConfig",
    "allocate_columns_for_budget",
    "bytes_per_column",
    "dct2_matrix",
    "deserialize_class_bank",
    "encode_class_bank",
    "fit_pca_spectrum",
    "gaussian_blur_separable",
    "load_class_bank",
    "mtop1p_score",
    "principal_angle_sin_max",
    "quantize_int8_columns",
    "quantize_pack_int4_columns",
    "score_multiscale_bank",
    "select_basis",
    "serialize_class_bank",
    "unpack_dequant_int4_columns",
    "ExtendedLocalization",
    "binary_auroc_and_ap",
    "evaluate_predictions",
    "paired_image_bootstrap",
    "pixel_auroc_and_ap_device",
    "AtomicDriveCheckpoint",
]
