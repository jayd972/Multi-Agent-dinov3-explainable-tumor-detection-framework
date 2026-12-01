"""Attention rollout products and gradient-weighted attention rollout.

Layer order follows the official implementations
(hila-chefer/Transformer-Explainability `compute_rollout_attention`, adapted from
samiraabnar/attention_flow): the joint matrix starts at the first included layer and
every later layer multiplies from the LEFT,

    J = M_{L-1} @ ... @ M_{s+1} @ M_s,

so row 0 of J is the dependence of the output CLS token on the input tokens.

Exact CVPR 2021 Chefer Transformer Attribution weights the gradient by the LRP relevance
of each attention map (`get_attn_cam()` after `relprop`). The HuggingFace DINOv3 blocks
expose no LRP rules, so that method is NOT implemented here. The method below weights the
raw attention probabilities by their gradient instead and is named accordingly.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from xai.methods._common import finish, predict_from_pixels
from xai.tokens import assert_token_layout, force_eager_attention, num_register_tokens, token_layout

GW_ROLLOUT_FORMULA = (
    "Abar_l = mean_heads( clamp_min( dS/dA_l * A_l , 0 ) );  M_l = Abar_l + I;  "
    "R = M_{L-1} @ ... @ M_s  (later layers on the left, no row normalization);  "
    "map = R[CLS, patch tokens]  (CLS index 0 and the register tokens dropped).  "
    "S = pre-softmax logit of the target class; A_l = softmax attention probabilities of block l."
)
GW_ROLLOUT_NOTE = (
    "Not exact Chefer et al. (CVPR 2021) Transformer Attribution and not AttnLRP: both need LRP relevance "
    "of the attention maps, which requires LRP-compatible layers that HuggingFace DINOv3 does not provide. "
    "The update R <- (I + Abar_l) R equals the self-attention rule R <- R + Abar_l R of Chefer, Gur & Wolf "
    "(ICCV 2021, generic attention-model explainability) with raw attention probabilities."
)
GW_ROLLOUT_DEFAULTS = {"start_layer": 0}
ROLLOUT_DEFAULTS = {"head_fusion": "mean", "start_layer": 0}


def rollout_product(mats, start_layer: int = 0, add_identity: bool = True, row_normalize: bool = False) -> torch.Tensor:
    """mats[l] is the (T, T) matrix of layer l in forward order. Returns M_{L-1} @ ... @ M_start."""
    mats = list(mats)
    if not mats:
        raise ValueError("rollout needs at least one layer")
    if not 0 <= int(start_layer) < len(mats):
        raise IndexError(f"start_layer {start_layer} outside 0..{len(mats) - 1}")
    joint = None
    for a in mats[int(start_layer):]:
        m = a + torch.eye(a.shape[-1], device=a.device, dtype=a.dtype) if add_identity else a
        if row_normalize:
            m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        joint = m if joint is None else m @ joint
    return joint


def _patch_row(joint: torch.Tensor, backbone, pixel_values: torch.Tensor) -> tuple[np.ndarray, dict]:
    layout = assert_token_layout(backbone, int(joint.shape[-1]), tuple(pixel_values.shape[-2:]))
    n_reg = num_register_tokens(backbone)
    patch = joint[0, 1 + n_reg :].detach().cpu().float().numpy()
    return patch.reshape(layout["grid_h"], layout["grid_w"]), layout


def run_gradient_weighted_attention_rollout(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    checkpoint_info: dict,
    config: dict | None = None,
    mask: np.ndarray | None = None,
    pil: Image.Image | None = None,
):
    cfg = {**GW_ROLLOUT_DEFAULTS, **(config or {})}
    t0 = time.time()
    backend_note = force_eager_attention(model.backbone)
    pred, probs = predict_from_pixels(model, pixel_values)

    model.zero_grad(set_to_none=True)
    outputs = model.backbone(pixel_values=pixel_values, output_attentions=True)
    attns = outputs.attentions
    if attns is None or len(attns) == 0:
        raise RuntimeError("gradient-weighted attention rollout requires eager attentions")
    score = model.classifier(outputs.last_hidden_state[:, 0])[0, target_class]
    grads = torch.autograd.grad(score, attns, retain_graph=False)
    if any(g is None for g in grads):
        raise RuntimeError("Attention tensors did not receive gradients")

    weighted = [(g * a).clamp(min=0).mean(dim=1)[0].detach() for a, g in zip(attns, grads)]
    joint = rollout_product(weighted, start_layer=int(cfg["start_layer"]), add_identity=True, row_normalize=False)
    heat, layout = _patch_row(joint, model.backbone, pixel_values)
    h = w = pixel_values.shape[-1]
    return finish(
        method="gradient_weighted_attention_rollout",
        algorithm="Gradient-weighted attention rollout (raw attention x gradient, positive part, head mean)",
        raw=heat,
        target_class=target_class,
        pred=pred,
        probs=probs,
        input_hw=(h, w),
        config={
            "start_layer": int(cfg["start_layer"]),
            "layers_included": list(range(int(cfg["start_layer"]), len(attns))),
            "formula": GW_ROLLOUT_FORMULA,
            "multiplication_order": "later layers on the left (official compute_rollout_attention)",
            "row_normalization": False,
            "exact_chefer_cvpr2021": False,
            "attnlrp": False,
            "note": GW_ROLLOUT_NOTE,
            "token_layout": {**token_layout(model.backbone, int(joint.shape[-1])), **layout},
            "attention_backend": backend_note,
            "checkpoint": checkpoint_info.get("checkpoint_path"),
        },
        t0=t0,
        upsample_to=h,
    )
