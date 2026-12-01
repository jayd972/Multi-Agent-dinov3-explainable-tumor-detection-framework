from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from xai.methods._common import class_score, find_encoder_layers, finish, predict_from_pixels
from xai.result import REJECTED_ZERO_GRADIENT, MapRejected
from xai.tokens import (
    assert_token_layout,
    force_eager_attention,
    num_register_tokens,
    token_layout,
)

# Block 10 (0-indexed) of the 12-block DINOv3 ViT-B/16. The last block's patch tokens get no
# gradient because the head reads only the CLS token after the final attention mix.
PAPER_GRADCAM_BLOCK = 10
GRADCAM_DEFAULTS = {"target_block": PAPER_GRADCAM_BLOCK, "variant": "gradcam"}
HIRESCAM_DEFAULTS = {"target_block": PAPER_GRADCAM_BLOCK, "variant": "hirescam"}


def run_gradcam(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    checkpoint_info: dict,
    config: dict | None = None,
    mask: np.ndarray | None = None,
    pil: Image.Image | None = None,
):
    """ViT Grad-CAM on one fixed transformer block, ReLU output.

    CLS and register tokens are removed before the spatial reshape. There is no fallback
    block and no signed-CAM fallback: zero patch gradients or an all-zero ReLU map reject the image.
    """
    cfg = {**GRADCAM_DEFAULTS, **(config or {})}
    if cfg["variant"] not in {"gradcam", "hirescam"}:
        raise ValueError(f"Unknown Grad-CAM variant: {cfg['variant']}")
    if "relu" in cfg and cfg["relu"] is not True:
        raise ValueError("Standard Grad-CAM keeps the ReLU; relu=False is not supported")
    t0 = time.time()
    backend_note = force_eager_attention(model.backbone)
    pred, probs = predict_from_pixels(model, pixel_values)

    layers = find_encoder_layers(model.backbone)
    requested = int(cfg["target_block"])
    block_idx = requested if requested >= 0 else len(layers) + requested
    if not (0 <= block_idx < len(layers)):
        raise IndexError(f"target_block {requested} out of range 0..{len(layers)-1}")

    n_reg = num_register_tokens(model.backbone)
    stored = {}

    def hook(_mod, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        stored["act"] = hidden
        hidden.retain_grad()

    handle = layers[block_idx].register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        score = class_score(model, pixel_values, target_class)
        if "act" not in stored:
            raise RuntimeError("Grad-CAM hook did not capture activations")
        score.backward()
    finally:
        handle.remove()
    act = stored["act"]
    layout = assert_token_layout(model.backbone, int(act.shape[1]), tuple(pixel_values.shape[-2:]))
    if act.grad is None:
        raise MapRejected(REJECTED_ZERO_GRADIENT, f"block {block_idx} received no gradient")
    grads = act.grad[0, 1 + n_reg :]
    if float(grads.detach().abs().sum().cpu()) == 0.0:
        raise MapRejected(
            REJECTED_ZERO_GRADIENT,
            f"block {block_idx} patch tokens received zero gradient",
            {"target_block": block_idx},
        )

    patches = act[0, 1 + n_reg :]
    if cfg["variant"] == "hirescam":
        cam = (patches * grads).sum(dim=-1)
    else:
        cam = (patches * grads.mean(dim=0)).sum(dim=-1)
    cam = torch.relu(cam)
    heat = cam.detach().cpu().float().numpy().reshape(layout["grid_h"], layout["grid_w"])
    h = w = pixel_values.shape[-1]
    method = "hirescam" if cfg["variant"] == "hirescam" else "gradcam"
    return finish(
        method=method,
        algorithm=(
            "ViT-HiResCAM (token-wise gradient x activation, ReLU)"
            if cfg["variant"] == "hirescam"
            else "ViT-GradCAM (Selvaraju et al., token activations + reshape, ReLU)"
        ),
        raw=heat,
        target_class=target_class,
        pred=pred,
        probs=probs,
        input_hw=(h, w),
        config={
            "variant": cfg["variant"],
            "requested_block": requested,
            "target_block": block_idx,
            "target_block_1_indexed": block_idx + 1,
            "n_blocks": len(layers),
            "block_fallback": False,
            "hooked_tensor": f"output hidden states of encoder block {block_idx} (0-indexed)",
            "gradient_target": "pre-softmax logit of target class",
            "channel_weights": (
                "per-token gradient" if cfg["variant"] == "hirescam" else "gradient averaged over patch tokens"
            ),
            "tokens_dropped_before_reshape": f"index 0 (CLS) and 1..{n_reg} (registers)",
            "relu": True,
            "relu_applied": True,
            "signed_fallback": False,
            "normalization": "min-max after bilinear upsample",
            "token_layout": {**token_layout(model.backbone, int(act.shape[1])), **layout},
            "attention_backend": backend_note,
            "checkpoint": checkpoint_info.get("checkpoint_path"),
        },
        t0=t0,
        extras={"layer_received_gradients": True},
        upsample_to=h,
    )


def run_hirescam(model, pixel_values, target_class, checkpoint_info, config=None, mask=None, pil=None):
    """HiResCAM on the same fixed block; a separate validation candidate, never a fallback."""
    return run_gradcam(model, pixel_values, target_class, checkpoint_info, {**HIRESCAM_DEFAULTS, **(config or {})})
