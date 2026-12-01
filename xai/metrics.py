from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

MASK_RESAMPLING = (
    "Official BRISC mask binarized at value >= 128 at native resolution (the manifest's foreground "
    "definition), then resized to 224x224 with nearest-neighbour interpolation. "
    "The DINOv3 image processor resizes to 224x224 without cropping, so mask and "
    "input pixels are aligned. Attribution maps are bilinearly upsampled to 224x224."
)

# Prespecified before any results were viewed; the paper reports only this configuration.
# Other step counts are a sensitivity analysis, other baselines/scores are not reported.
IDEL_DEFAULTS = {
    "n_steps": 20,
    "baseline": "petsiuk_style",
    "score": "probability",
    "batch_size": 4,  # keep peak VRAM low on 4 GB GPUs
}
IDEL_PROTOCOL_NAME = (
    "Petsiuk-style insertion/deletion with an explicitly defined mean-colour substrate "
    "for deletion and a Gaussian-blur substrate for insertion"
)
IDEL_SENSITIVITY_STEPS = (20, 50, 100)
IDEL_BASELINE_PRESETS = {
    "petsiuk_style": ("zero", "blur"),
    "zero": ("zero", "zero"),
    "mean": ("mean", "mean"),
    "blur": ("blur", "blur"),
}


def _trapz(y, x=None) -> float:
    y = np.asarray(y, dtype=np.float64)
    fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    if x is None:
        return float(fn(y))
    return float(fn(y, np.asarray(x, dtype=np.float64)))


def _align(heat: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    heat = np.asarray(heat, dtype=np.float32)
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    if heat.shape != mask.shape:
        scale = (mask.shape[0] / heat.shape[0], mask.shape[1] / heat.shape[1])
        heat = zoom(heat, scale, order=1)
    return heat, mask


def dice(heat_bin: np.ndarray, mask: np.ndarray) -> float:
    inter = np.logical_and(heat_bin, mask).sum()
    denom = heat_bin.sum() + mask.sum()
    return float(2 * inter / denom) if denom else 0.0


def iou(heat_bin: np.ndarray, mask: np.ndarray) -> float:
    inter = np.logical_and(heat_bin, mask).sum()
    union = np.logical_or(heat_bin, mask).sum()
    return float(inter / union) if union else 0.0


def pointing_game(heat: np.ndarray, mask: np.ndarray) -> float:
    heat, mask = _align(heat, mask)
    if mask.sum() == 0:
        return float("nan")
    y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
    return float(mask[y, x] > 0)


def pointing_game_chance(mask: np.ndarray) -> float:
    """Hit probability of a uniformly random peak: the mask's share of image area."""
    mask = (np.asarray(mask) > 0)
    return float(mask.mean()) if mask.size else float("nan")


def relevance_mass(heat: np.ndarray, mask: np.ndarray) -> dict:
    heat, mask = _align(np.clip(heat, 0, None), mask)
    total = float(heat.sum()) + 1e-12
    inside = float(heat[mask > 0].sum())
    return {
        "mass_inside": inside / total,
        "mass_outside": 1.0 - inside / total,
        "mass_inside_raw": inside,
        "mass_outside_raw": total - inside,
    }


def threshold_map(heat: np.ndarray, t: float, normalize: str = "minmax") -> np.ndarray:
    h = np.asarray(heat, dtype=np.float32)
    if normalize == "minmax":
        lo, hi = float(h.min()), float(h.max())
        h = (h - lo) / (hi - lo + 1e-12)
    return (h >= t).astype(np.uint8)


def insertion_deletion_auc(
    model,
    pixel_values,
    heat: np.ndarray,
    target_class: int,
    n_steps: int = IDEL_DEFAULTS["n_steps"],
    baseline: str = IDEL_DEFAULTS["baseline"],
    score: str = IDEL_DEFAULTS["score"],
    batch_size: int = IDEL_DEFAULTS["batch_size"],
    device=None,
) -> dict:
    """Petsiuk-style insertion/deletion with every protocol choice recorded.

    Deletion replaces the most-attributed pixels with the deletion baseline first.
    Insertion starts from the insertion baseline and restores the most-attributed
    pixels first. Pixels are split into `n_steps` nearly equal chunks that cover
    the whole image, so the last deletion point is the full baseline and the last
    insertion point is the original input. AUC uses the true fraction of pixels
    changed on the x-axis, so it lies in the score range.
    """
    import torch

    from xai.methods.occlusion import BLUR_SPEC, FILL_DESCRIPTIONS, fill_image

    if score not in {"probability", "logit"}:
        raise ValueError(f"Unknown insertion/deletion score: {score}")
    if baseline not in IDEL_BASELINE_PRESETS:
        raise ValueError(f"Unknown insertion/deletion baseline: {baseline}")
    del_kind, ins_kind = IDEL_BASELINE_PRESETS[baseline]
    heat = np.asarray(heat, dtype=np.float32)
    hw = tuple(pixel_values.shape[-2:])
    if heat.shape != hw:
        heat = zoom(heat, (hw[0] / heat.shape[0], hw[1] / heat.shape[1]), order=1)
    order = np.argsort(-heat.ravel(), kind="stable")
    chunks = [c for c in np.array_split(order, max(1, int(n_steps))) if c.size]
    x = pixel_values.detach()
    del_base = fill_image(x, del_kind).detach()
    ins_base = fill_image(x, ins_kind).detach()

    def scores(batch):
        with torch.no_grad():
            logits = model(pixel_values=batch)
            vals = torch.softmax(logits, dim=1) if score == "probability" else logits
            return vals[:, target_class].detach().cpu().tolist()

    def curve(start, source):
        # Stream frames in small batches so a 100-step run does not keep ~100 GPU clones.
        cur = start.clone()
        out = []
        batch = [cur.clone()]
        bs = max(1, int(batch_size))

        def flush():
            nonlocal batch
            if not batch:
                return
            out.extend(scores(torch.cat(batch, dim=0)))
            batch = []

        for idx in chunks:
            ys, xs = np.unravel_index(idx, hw)
            cur[:, :, ys, xs] = source[:, :, ys, xs]
            batch.append(cur.clone())
            if len(batch) >= bs:
                flush()
        flush()
        return out

    del_curve = curve(x, del_base)
    ins_curve = curve(ins_base, x)
    frac = np.concatenate([[0.0], np.cumsum([c.size for c in chunks]) / order.size])
    return {
        "deletion_auc": _trapz(del_curve, frac),
        "insertion_auc": _trapz(ins_curve, frac),
        "deletion_curve": del_curve,
        "insertion_curve": ins_curve,
        "fraction_changed": frac.tolist(),
        "protocol": {
            "name": IDEL_PROTOCOL_NAME if baseline == "petsiuk_style" else f"insertion/deletion, {baseline} substrate",
            "prespecified": (baseline == IDEL_DEFAULTS["baseline"] and score == IDEL_DEFAULTS["score"]
                             and len(chunks) == IDEL_DEFAULTS["n_steps"]),
            "baseline_preset": baseline,
            "deletion_baseline": del_kind,
            "deletion_baseline_value": FILL_DESCRIPTIONS[del_kind],
            "insertion_baseline": ins_kind,
            "insertion_baseline_value": FILL_DESCRIPTIONS[ins_kind],
            "blur": BLUR_SPEC if "blur" in (del_kind, ins_kind) else None,
            "n_steps": len(chunks),
            "pixels_per_step": int(np.ceil(order.size / len(chunks))),
            "total_pixels": int(order.size),
            "score": "softmax probability of target class" if score == "probability" else "raw target logit",
            "pixel_order": "descending attribution, stable tie-break by raster index",
            "map_resampling": "bilinear to input resolution",
            "channels": "all three channels replaced together",
            "auc": "trapezoid over fraction of pixels changed in [0, 1]",
        },
    }


def tumor_occlusion_drop(model, pixel_values, mask: np.ndarray, target_class: int, baseline: str = "zero") -> float:
    """P(target) on the input minus P(target) with the whole GT tumor replaced by `baseline`."""
    import torch
    from scipy.ndimage import zoom as _zoom

    from xai.methods.occlusion import fill_image

    mask = (mask > 0).astype(np.uint8)
    if mask.shape != tuple(pixel_values.shape[-2:]):
        mask = _zoom(mask.astype(np.float32), (pixel_values.shape[-2] / mask.shape[0], pixel_values.shape[-1] / mask.shape[1]), order=0) > 0.5
    with torch.no_grad():
        p0 = float(torch.softmax(model(pixel_values=pixel_values), dim=1)[0, target_class].item())
        x = pixel_values.clone()
        fill = fill_image(pixel_values, baseline)
        ys, xs = np.where(mask)
        x[:, :, ys, xs] = fill[:, :, ys, xs]
        p1 = float(torch.softmax(model(pixel_values=x), dim=1)[0, target_class].item())
    return p0 - p1


def localization_bundle(heat, mask, threshold: float, is_tumor: bool) -> dict:
    if not is_tumor:
        return {
            "dice": None,
            "iou": None,
            "pointing_game": None,
            "pointing_game_chance": None,
            "note": "No-tumor images: Dice/IoU/pointing game are not defined.",
        }
    if mask is None:
        return {
            "dice": None,
            "iou": None,
            "pointing_game": None,
            "pointing_game_chance": None,
            "note": "MASK_UNAVAILABLE",
        }
    heat_a, mask_a = _align(heat, mask)
    binary = threshold_map(heat_a, threshold)
    mass = relevance_mass(heat_a, mask_a)
    return {
        "dice": dice(binary, mask_a),
        "iou": iou(binary, mask_a),
        "pointing_game": pointing_game(heat_a, mask_a),
        "pointing_game_chance": pointing_game_chance(mask_a),
        "mask_area_fraction": pointing_game_chance(mask_a),
        "binarized_area_fraction": float(binary.mean()),
        **mass,
        "threshold": threshold,
        "normalization_before_threshold": "minmax",
    }
