"""Reference attribution baselines that every XAI method must beat.

These maps contain no model evidence. They set the floor for localization and
faithfulness metrics: a method that does not beat `random_baseline` carries no
spatial information, and a method that does not beat `center_bias_baseline`
may only be exploiting the fact that tumors are usually near the image center.
"""

from __future__ import annotations

import time
import zlib

import numpy as np
import torch
from PIL import Image

from xai.methods._common import finish, predict_from_pixels
from xai.tokens import image_size, patch_size


RANDOM_DEFAULTS = {"seed": 0, "resolution": "patch"}
CENTER_DEFAULTS = {"sigma_frac": 0.25}


def _grid(model, pixel_values) -> int:
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return max(1, int(pixel_values.shape[-1]) // 16)
    return max(1, image_size(backbone) // patch_size(backbone))


def _image_seed(pixel_values: torch.Tensor, base_seed: int) -> int:
    data = pixel_values.detach().cpu().float().numpy().tobytes()
    return (zlib.crc32(data) ^ int(base_seed)) & 0xFFFFFFFF


def run_random_baseline(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    checkpoint_info: dict,
    config: dict | None = None,
    mask: np.ndarray | None = None,
    pil: Image.Image | None = None,
):
    """I.i.d. uniform attribution, deterministic per image."""
    cfg = {**RANDOM_DEFAULTS, **(config or {})}
    t0 = time.time()
    pred, probs = predict_from_pixels(model, pixel_values)
    h = w = int(pixel_values.shape[-1])
    seed = _image_seed(pixel_values, cfg["seed"])
    rng = np.random.default_rng(seed)
    side = _grid(model, pixel_values) if cfg["resolution"] == "patch" else h
    raw = rng.random((side, side)).astype(np.float32)
    return finish(
        method="random_baseline",
        algorithm="uniform random attribution",
        raw=raw,
        target_class=target_class,
        pred=pred,
        probs=probs,
        input_hw=(h, w),
        config={
            "role": "reference baseline",
            "resolution": cfg["resolution"],
            "grid": side,
            "seed_rule": "crc32(pixel_values) XOR seed",
            "base_seed": int(cfg["seed"]),
            "image_seed": int(seed),
            "checkpoint": checkpoint_info.get("checkpoint_path"),
        },
        t0=t0,
        upsample_to=h,
    )


def run_center_bias_baseline(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    checkpoint_info: dict,
    config: dict | None = None,
    mask: np.ndarray | None = None,
    pil: Image.Image | None = None,
):
    """Isotropic Gaussian centered on the image, identical for every input."""
    cfg = {**CENTER_DEFAULTS, **(config or {})}
    t0 = time.time()
    pred, probs = predict_from_pixels(model, pixel_values)
    h = w = int(pixel_values.shape[-1])
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    sigma = float(cfg["sigma_frac"]) * min(h, w)
    raw = np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    return finish(
        method="center_bias_baseline",
        algorithm="centered isotropic Gaussian",
        raw=raw,
        target_class=target_class,
        pred=pred,
        probs=probs,
        input_hw=(h, w),
        config={
            "role": "reference baseline",
            "sigma_frac": float(cfg["sigma_frac"]),
            "sigma_px": sigma,
            "center_px": [cy, cx],
            "checkpoint": checkpoint_info.get("checkpoint_path"),
        },
        t0=t0,
    )
