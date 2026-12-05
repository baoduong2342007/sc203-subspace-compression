"""SC203-Cal Lab — Independent study of Compact Shrinkage-Reanchored Conditional Calibration.

Preregistered universal track keeping `sc203_bplus/` and `LUOT_CHAY_4/` completely frozen.
"""

from __future__ import annotations

CAL_PROTOCOL_VERSION = "sc203_cal_v1"

# Locked primary candidate hyperparameters (preregistered with Codex gpt-6.2-astra)
PRIMARY_CONFIG = {
    "router_type": "coords64_int8",
    "router_dim": 64,
    "num_routes": 16,
    "coord_seed": 20301,
    "router_seed": 0,
    "quantile_mode": "image_balanced",
    "q_hi": 0.95,
    "shrinkage_mode": "image_only",
    "shrinkage_m0": 10.0,
    "shrinkage_c0": 64.0,
    "floor_alpha": 0.5,
    "blend_eta": 0.5,
    "min_support_images": 3,
    "eps": 1e-5,
    "primary_codec": "int8",
    "primary_budget_bytes": 256 * 1024,
}

# Exact Dev dataset catalog & strata (zero Blind Holdout leakage!)
MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)
VISA_CATEGORIES = (
    "candle", "capsules", "cashew", "chewinggum",
    "fryum", "macaroni1", "macaroni2", "pcb1",
    "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

# Named Dev strata (R5 guardrails)
VISA_HARD4 = ("pcb2", "pcb4", "macaroni2", "candle")
MVTEC_TEXTURES5 = ("carpet", "grid", "leather", "tile", "wood")
MVTEC_UNALIGNED_TINY5 = ("screw", "hazelnut", "pill", "capsule", "zipper")

CANARY8_ITEMS: tuple[tuple[str, str], ...] = (
    ("visa", "pcb2"),
    ("visa", "pcb4"),
    ("visa", "macaroni2"),
    ("visa", "candle"),
    ("mvtec_ad", "carpet"),
    ("mvtec_ad", "tile"),
    ("mvtec_ad", "screw"),
    ("mvtec_ad", "hazelnut"),
)

TIER0_PARITY_ITEMS: tuple[tuple[str, str], ...] = (
    ("mvtec_ad", "carpet"),
    ("visa", "pcb2"),
)

DEV27_ITEMS: tuple[tuple[str, str], ...] = (
    tuple(("mvtec_ad", c) for c in MVTEC_CATEGORIES)
    + tuple(("visa", c) for c in VISA_CATEGORIES)
)

NON_CANARY19_ITEMS: tuple[tuple[str, str], ...] = tuple(
    item for item in DEV27_ITEMS if item not in set(CANARY8_ITEMS)
)

# Preregistered promotion gate thresholds (locked before inspecting Dev-27)
PROMOTION_GATE = {
    "min_equal_dataset_pixel_ap_delta_pp": 1.0,
    "require_pixel_ap_ci95_low_gt": 0.0,
    "require_fpr95_delta_lt": 0.0,
    "max_dataset_aupro_loss_pp": 1.0,
    "min_stratum_aupro_ci95_low_pp": -2.0,
    "max_primary_raw_bytes": 256 * 1024,
}
