from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def num_register_tokens(backbone) -> int:
    cfg = getattr(backbone, "config", None)
    return int(getattr(cfg, "num_register_tokens", 0) or 0) if cfg is not None else 0


def patch_size(backbone) -> int:
    cfg = getattr(backbone, "config", None)
    return int(getattr(cfg, "patch_size", 16) or 16) if cfg is not None else 16


def image_size(backbone) -> int:
    cfg = getattr(backbone, "config", None)
    return int(getattr(cfg, "image_size", 224) or 224) if cfg is not None else 224


def token_layout(backbone, n_tokens: int) -> dict:
    n_reg = num_register_tokens(backbone)
    n_patches = n_tokens - 1 - n_reg
    gh, gw = patch_grid(n_patches, image_size(backbone), patch_size(backbone))
    return {
        "n_tokens": n_tokens,
        "cls_index": 0,
        "n_register_tokens": n_reg,
        "register_slice": [1, 1 + n_reg],
        "patch_slice": [1 + n_reg, n_tokens],
        "n_patches": n_patches,
        "grid_h": gh,
        "grid_w": gw,
        "token_order": "[CLS, registers..., patches...]",
    }


def patch_grid(n_patches: int, img_size: int, p_size: int) -> Tuple[int, int]:
    expected = (img_size // p_size) ** 2
    if n_patches == expected:
        s = img_size // p_size
        return s, s
    s = int(math.sqrt(n_patches))
    if s * s == n_patches:
        return s, s
    raise RuntimeError(
        f"Cannot reshape {n_patches} patch tokens into a grid "
        f"(expected {expected} for {img_size}x{img_size}, patch {p_size})."
    )


# DINOv3 ViT-B/16 at 224x224: [CLS, 4 registers, 14x14 patches].
DINOV3_LAYOUT = {"n_cls": 1, "n_register_tokens": 4, "n_patches": 196, "grid": (14, 14), "image_size": 224}


def assert_token_layout(backbone, n_tokens: int, input_hw: tuple[int, int]) -> dict:
    """Token count must equal 1 CLS + registers + (H/p)*(W/p) patches for the actual input size."""
    n_reg = num_register_tokens(backbone)
    p = patch_size(backbone)
    h, w = int(input_hw[0]), int(input_hw[1])
    if h % p or w % p:
        raise RuntimeError(f"Input {h}x{w} is not divisible by patch size {p}")
    gh, gw = h // p, w // p
    expected = 1 + n_reg + gh * gw
    if int(n_tokens) != expected:
        raise RuntimeError(
            f"Token count {n_tokens} != 1 CLS + {n_reg} registers + {gh}x{gw} patches ({expected}); "
            "patch tokens would be misaligned with the image grid."
        )
    return {"n_tokens": int(n_tokens), "n_register_tokens": n_reg, "n_patches": gh * gw, "grid_h": gh, "grid_w": gw}


def assert_dinov3_paper_layout(layout: dict) -> None:
    """The paper model must have exactly 1 CLS, 4 registers and a 14x14 grid of 196 patches."""
    want = DINOV3_LAYOUT
    got = (layout["n_register_tokens"], layout["n_patches"], (layout["grid_h"], layout["grid_w"]))
    if got != (want["n_register_tokens"], want["n_patches"], want["grid"]):
        raise RuntimeError(f"DINOv3 token layout {layout} differs from 1 CLS + 4 registers + 14x14 patches")


def strip_special_tokens(seq: torch.Tensor, backbone) -> torch.Tensor:
    """seq: (B, T, C) or (T,) -> patch tokens only."""
    n_reg = num_register_tokens(backbone)
    start = 1 + n_reg
    if seq.dim() == 1:
        return seq[start:]
    return seq[:, start:]


def force_eager_attention(backbone) -> str:
    before = getattr(getattr(backbone, "config", None), "_attn_implementation", None)
    for fn_name in ("set_attn_implementation", "set_default_attn_implementation"):
        fn = getattr(backbone, fn_name, None)
        if callable(fn):
            try:
                fn("eager")
                return f"set via {fn_name} (was {before})"
            except Exception:
                pass
    cfg = getattr(backbone, "config", None)
    if cfg is not None:
        cfg._attn_implementation = "eager"
        return f"set config._attn_implementation (was {before})"
    return "eager not set"


def upsample(heat: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(np.asarray(heat, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


def normalize_minmax(heat: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1]. A constant map becomes all zeros (caller should warn)."""
    heat = np.asarray(heat, dtype=np.float32)
    lo, hi = float(np.min(heat)), float(np.max(heat))
    if hi - lo < 1e-12:
        return np.zeros_like(heat, dtype=np.float32)
    return (heat - lo) / (hi - lo)
