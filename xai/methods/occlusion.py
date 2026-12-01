from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from xai.methods._common import finish, predict_from_pixels

# Gaussian kernel of the RISE reference implementation (Petsiuk et al., 2018): klen 11, sigma 5.
BLUR_KERNEL = 11
BLUR_SIGMA = 5.0
BLUR_SPEC = {
    "type": "gaussian",
    "kernel_size": BLUR_KERNEL,
    "sigma": BLUR_SIGMA,
    "padding": "reflect",
    "space": "ImageNet-normalized input, per channel",
}

FILL_DESCRIPTIONS = {
    "zero": (
        "0.0 in ImageNet-normalized input space, i.e. the processor mean colour "
        "(0.485, 0.456, 0.406) in [0,1] RGB, not black"
    ),
    "mean": "per-image, per-channel mean of the normalized input",
    "blur": (
        f"same region of the input after a {BLUR_KERNEL}x{BLUR_KERNEL} Gaussian blur, sigma {BLUR_SIGMA:g} "
        "(reflect padding, normalized space)"
    ),
}


def _gaussian_kernel(device, dtype) -> torch.Tensor:
    ax = torch.arange(BLUR_KERNEL, device=device, dtype=dtype) - (BLUR_KERNEL - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2.0 * BLUR_SIGMA ** 2))
    k2 = torch.outer(g, g)
    return (k2 / k2.sum())[None, None]


def fill_image(src: torch.Tensor, kind: str) -> torch.Tensor:
    """Full-size replacement image; occluded patches are sliced out of it."""
    if kind == "zero":
        return torch.zeros_like(src)
    if kind == "mean":
        return src.mean(dim=(2, 3), keepdim=True).expand_as(src)
    if kind == "blur":
        pad = BLUR_KERNEL // 2
        c = src.shape[1]
        kernel = _gaussian_kernel(src.device, src.dtype).expand(c, 1, BLUR_KERNEL, BLUR_KERNEL)
        padded = F.pad(src, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(padded, kernel, groups=c)
    raise ValueError(f"Unknown occlusion baseline: {kind}")


OCCLUSION_SCORES = {
    "logit": "pre-softmax logit of the target class",
    "probability": "softmax probability of the target class",
}
# Logit, not probability: in float32 a softmax at P ~= 1 does not move when one patch is occluded, which
# produced 184/990 constant occlusion maps in the xai_full run.
OCCLUSION_DEFAULTS = {
    "patch_size": 16,
    "stride": 8,
    "batch_size": 8,
    "baseline": "zero",
    "mask_shape": "square",
    "score": "logit",
}


def window_coords(h: int, w: int, ps: int, st: int) -> list[tuple[int, int]]:
    """Sliding windows with an extra last row/column so the bottom and right borders are covered."""
    if ps > h or ps > w:
        raise ValueError(f"occlusion patch {ps} larger than input {h}x{w}")
    if st < 1:
        raise ValueError("occlusion stride must be >= 1")
    ys = list(range(0, h - ps + 1, st))
    xs = list(range(0, w - ps + 1, st))
    if ys[-1] != h - ps:
        ys.append(h - ps)
    if xs[-1] != w - ps:
        xs.append(w - ps)
    return [(y, x0) for y in ys for x0 in xs]


def coverage_map(h: int, w: int, ps: int, st: int) -> np.ndarray:
    count = np.zeros((h, w), dtype=np.int32)
    for y, x0 in window_coords(h, w, ps, st):
        count[y : y + ps, x0 : x0 + ps] += 1
    return count


def run_occlusion(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    checkpoint_info: dict,
    config: dict | None = None,
    mask: np.ndarray | None = None,
    pil: Image.Image | None = None,
):
    """Signed map = score(input) - score(occluded); the scored map is its positive support.

    Positive: masking that region *decreases* the target score (region supports the prediction).
    Negative: masking *increases* it. Negative evidence is saved in `negative_map` and never becomes
    positive evidence through min-max normalization; a map without positive support is rejected.
    """
    from xai.result import REJECTED_NO_POSITIVE_SUPPORT, MapRejected

    cfg = {**OCCLUSION_DEFAULTS, **(config or {})}
    if cfg["score"] not in OCCLUSION_SCORES:
        raise ValueError(f"Unknown occlusion score {cfg['score']}")
    t0 = time.time()
    pred, probs = predict_from_pixels(model, pixel_values)

    def score(batch):
        logits = model(pixel_values=batch)
        vals = torch.softmax(logits, dim=1) if cfg["score"] == "probability" else logits
        return vals[:, target_class]

    with torch.no_grad():
        base_score = float(score(pixel_values)[0].item())

    x = pixel_values
    _, _, h, w = x.shape
    ps, st = int(cfg["patch_size"]), int(cfg["stride"])
    coords = window_coords(h, w, ps, st)
    heat = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    replacement = fill_image(x, cfg["baseline"])
    circ = None
    if cfg["mask_shape"] == "circle":
        yy_g, xx_g = torch.meshgrid(
            torch.arange(ps, device=x.device),
            torch.arange(ps, device=x.device),
            indexing="ij",
        )
        circ = ((yy_g + 0.5 - ps / 2) ** 2 + (xx_g + 0.5 - ps / 2) ** 2) <= (ps / 2) ** 2

    for i in range(0, len(coords), cfg["batch_size"]):
        batch_coords = coords[i : i + cfg["batch_size"]]
        batch = x.repeat(len(batch_coords), 1, 1, 1)
        for j, (yy, xx) in enumerate(batch_coords):
            fill = replacement[0, :, yy : yy + ps, xx : xx + ps]
            if circ is not None:
                orig = batch[j, :, yy : yy + ps, xx : xx + ps]
                batch[j, :, yy : yy + ps, xx : xx + ps] = torch.where(circ, fill, orig)
            else:
                batch[j, :, yy : yy + ps, xx : xx + ps] = fill
        with torch.no_grad():
            occ = score(batch)
        for j, (yy, xx) in enumerate(batch_coords):
            delta = base_score - float(occ[j].item())
            heat[yy : yy + ps, xx : xx + ps] += delta
            count[yy : yy + ps, xx : xx + ps] += 1

    if count.min() < 1:
        raise RuntimeError("occlusion windows left uncovered pixels")
    heat = heat / count
    pos = np.clip(heat, 0, None)
    neg = np.clip(-heat, 0, None)
    if float(pos.max()) <= 0.0:
        raise MapRejected(
            REJECTED_NO_POSITIVE_SUPPORT,
            "no occluded window decreased the target score",
            {"max_signed": float(heat.max()), "min_signed": float(heat.min())},
        )
    return finish(
        method="occlusion",
        algorithm=f"sliding-window occlusion, target {cfg['score']}",
        raw=pos,
        target_class=target_class,
        pred=pred,
        probs=probs,
        input_hw=(h, w),
        config={
            **{k: cfg[k] for k in ("patch_size", "stride", "batch_size", "baseline", "mask_shape", "score")},
            "score_definition": OCCLUSION_SCORES[cfg["score"]],
            "occluded_patch_value": FILL_DESCRIPTIONS[cfg["baseline"]],
            "blur": BLUR_SPEC if cfg["baseline"] == "blur" else None,
            "n_windows": len(coords),
            "edge_windows_added": True,
            "coverage_min": int(count.min()),
            "coverage_max": int(count.max()),
            "overlap_aggregation": "mean of deltas over all windows covering a pixel",
            "value_meaning": "score(input) - score(occluded); positive = supportive region",
            "scored_map": "positive support of the signed map; negative evidence saved separately",
            "checkpoint": checkpoint_info.get("checkpoint_path"),
        },
        t0=t0,
        positive_map=pos,
        negative_map=neg,
    )
