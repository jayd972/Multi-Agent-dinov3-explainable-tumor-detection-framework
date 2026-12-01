"""Pre-specified deterministic pairwise inter-method XAI map agreement and provenance helpers.

Agreement specification (frozen prior to evaluation):
- All maps are compared at identical 2D spatial resolution (224x224).
- Validity check per map: finite values, rank 2 (after squeezing singleton dims),
  non-constant (std > 1e-8 and dynamic range max - min > 1e-8).
  Any constant or invalid map is marked "unavailable", and all pairs involving it
  return "unavailable" (never 0.0).
- Metrics per valid pair (A, B):
  1. spearman_r: Flattened Spearman rank correlation across all pixels.
  2. top_10pct_iou: IoU of top-10% positive activation masks.
     Mask(M, q) = (M >= quantile(M, 1 - q)) & (M > 0).
  3. top_20pct_iou: IoU of top-20% positive activation masks.
- Qualitative adjectives ("good", "poor", "strong", "weak") are NOT attached
  here; the reporter must cite exact numerical values rather than ungrounded labels.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

TARGET_RESOLUTION = (224, 224)
MIN_STD_EPS = 1e-8

# Frozen before evaluation: objective Spearman correlation bands if a descriptor is ever cited.
PRE_SPECIFIED_AGREEMENT_SPEC = {
    "resolution": list(TARGET_RESOLUTION),
    "metrics": ["spearman_r", "top_10pct_iou", "top_20pct_iou"],
    "invalid_constant_handling": "return 'unavailable', never 0.0",
    "subjective_labels_prohibited": True,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path | str) -> str:
    return sha256_bytes(Path(path).read_bytes())


def blind_case_id(index_zero_based: int) -> str:
    """Return a neutral, label-free case identifier (1-indexed)."""
    return f"case_{index_zero_based + 1:03d}"


def _prepare_2d_map(arr: np.ndarray, target_hw: tuple[int, int] = TARGET_RESOLUTION) -> np.ndarray | None:
    """Validate and normalize a map array to 2D float64 at target_hw, or return None if invalid/constant."""
    a = np.asarray(arr, dtype=np.float64)
    a = np.squeeze(a)
    if a.ndim == 3:
        a = a.mean(axis=0)
    if a.ndim != 2 or a.size == 0:
        return None
    if not np.all(np.isfinite(a)):
        return None
    if float(np.std(a)) <= MIN_STD_EPS or float(np.max(a) - np.min(a)) <= MIN_STD_EPS:
        return None
    if a.shape != target_hw:
        # Preserve float scale cleanly during resize
        a_min, a_max = float(np.min(a)), float(np.max(a))
        scaled = (a - a_min) / (a_max - a_min)
        pil = Image.fromarray((scaled * 255.0).astype(np.uint8)).resize(
            (target_hw[1], target_hw[0]), Image.BILINEAR
        )
        a = np.asarray(pil, dtype=np.float64) / 255.0
        if not np.all(np.isfinite(a)) or float(np.std(a)) <= MIN_STD_EPS:
            return None
    return a


def _top_fraction_mask(a: np.ndarray, frac: float) -> np.ndarray:
    thresh = float(np.quantile(a, 1.0 - frac))
    return (a >= thresh) & (a > 0.0)


def _iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float | str:
    union = int(np.logical_or(mask_a, mask_b).sum())
    if union == 0:
        return "unavailable"
    inter = int(np.logical_and(mask_a, mask_b).sum())
    return round(float(inter / union), 4)


def compute_pairwise_agreement(
    maps_by_method: dict[str, np.ndarray | None],
    methods_order: list[str] | None = None,
    target_hw: tuple[int, int] = TARGET_RESOLUTION,
) -> dict[str, Any]:
    """Compute pairwise Spearman correlation and top-10%/top-20% IoU across methods.

    Constant, NaN/Inf, missing, or invalid maps yield "unavailable" (never 0.0).
    """
    methods = list(methods_order) if methods_order is not None else list(maps_by_method.keys())
    valid_maps: dict[str, np.ndarray] = {}
    map_status: dict[str, str] = {}

    for m in methods:
        raw = maps_by_method.get(m)
        if raw is None:
            map_status[m] = "unavailable"
            continue
        prepared = _prepare_2d_map(raw, target_hw=target_hw)
        if prepared is None:
            map_status[m] = "unavailable"
        else:
            valid_maps[m] = prepared
            map_status[m] = "ok"

    pairs: dict[str, Any] = {}
    for m1, m2 in combinations(methods, 2):
        pair_key = f"{m1}__vs__{m2}"
        if m1 not in valid_maps or m2 not in valid_maps:
            pairs[pair_key] = {
                "spearman_r": "unavailable",
                "top_10pct_iou": "unavailable",
                "top_20pct_iou": "unavailable",
                "status": "unavailable",
            }
            continue

        a = valid_maps[m1]
        b = valid_maps[m2]
        rho_res = spearmanr(a.ravel(), b.ravel())
        rho = float(rho_res.statistic)
        if not np.isfinite(rho):
            spearman_val: float | str = "unavailable"
        else:
            spearman_val = round(rho, 4)

        iou10 = _iou(_top_fraction_mask(a, 0.10), _top_fraction_mask(b, 0.10))
        iou20 = _iou(_top_fraction_mask(a, 0.20), _top_fraction_mask(b, 0.20))
        status = "ok" if spearman_val != "unavailable" else "unavailable"
        pairs[pair_key] = {
            "spearman_r": spearman_val,
            "top_10pct_iou": iou10,
            "top_20pct_iou": iou20,
            "status": status,
        }

    return {
        "specification": PRE_SPECIFIED_AGREEMENT_SPEC,
        "map_validity": map_status,
        "pairs": pairs,
    }


def compute_pairwise_agreement_from_paths(
    npy_paths: dict[str, Path],
    methods_order: list[str],
) -> dict[str, Any]:
    """Load .npy maps from disk in methods_order and compute pairwise agreement."""
    loaded: dict[str, np.ndarray | None] = {}
    for m in methods_order:
        p = npy_paths.get(m)
        if p and Path(p).exists():
            try:
                loaded[m] = np.load(p)
            except Exception:
                loaded[m] = None
        else:
            loaded[m] = None
    return compute_pairwise_agreement(loaded, methods_order=methods_order)
