"""LeGrad (Bousselham et al., ICCV 2025; arXiv:2404.03214), adapted to DINOv3 register tokens.

Definition (paper Eqs. 3-9 and the official `LeWrapper.compute_legrad_clip`):
    zbar_l   = mean over all tokens output by block l
    s_l      = C(zbar_l)[target]                        (C = final LayerNorm, then the trained head)
    E_l      = mean_heads mean_query_rows ReLU(ds_l / dA_l)    (A_l = block-l softmax attention)
    E        = mean over included layers l of E_l, patch columns only
    map      = min-max( bilinear upsample(reshape(E)) )

Adaptation to DINOv3 ViT-B/16 (1 CLS + 4 register + 196 patch tokens):
    * zbar_l averages every token the block outputs (CLS, registers, patches), as the official
      code averages the full token sequence;
    * rows of dS/dA (queries) are averaged over all 201 tokens;
    * columns for CLS (index 0) and the 4 registers (1..4) are dropped, leaving 196 = 14x14 patches;
    * C is the model's own read-out: `classifier(backbone.norm(.))`, the analogue of
      `ln_post(.) @ proj` in the official OpenCLIP wrapper.
The official wrapper starts at layer_index=-2 (last two blocks); the start layer is a hyperparameter
selected on validation data (see `xai.selection`).
"""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from xai.methods._common import final_norm, find_encoder_layers, finish, predict_from_pixels
from xai.tokens import assert_token_layout, force_eager_attention, num_register_tokens

# None -> official default layer_index=-2.
LEGRAD_DEFAULTS = {"start_layer": None}
LEGRAD_FORMULA = (
    "E = mean_{l in layers} mean_h mean_i ReLU( d s_l / d A_l[h, i, :] );  "
    "s_l = head(final_norm(mean_tokens(Z_l)))[target];  map = minmax(upsample(E[patch columns]))"
)


def resolve_start_layer(start_layer, n_layers: int) -> int:
    s = n_layers - 2 if start_layer is None else int(start_layer)
    s = s if s >= 0 else n_layers + s
    if not 0 <= s < n_layers:
        raise IndexError(f"LeGrad start_layer {start_layer} outside 0..{n_layers - 1}")
    return s


def legrad_layer_signals(model, pixel_values: torch.Tensor, target_class: int, start_layer=None):
    """Per-layer token vectors E_l (length T, before column removal) for l >= start_layer."""
    backbone = model.backbone
    layers = find_encoder_layers(backbone)
    start = resolve_start_layer(start_layer, len(layers))
    stored: dict[int, torch.Tensor] = {}
    handles = []
    for idx in range(start, len(layers)):
        def hook(_mod, _inp, out, _idx=idx):
            stored[_idx] = out[0] if isinstance(out, tuple) else out
        handles.append(layers[idx].register_forward_hook(hook))
    try:
        model.zero_grad(set_to_none=True)
        outputs = backbone(pixel_values=pixel_values, output_attentions=True)
    finally:
        for h in handles:
            h.remove()
    attns = outputs.attentions
    if attns is None or len(attns) != len(layers):
        raise RuntimeError("LeGrad requires eager attentions from every block")
    norm = final_norm(backbone)
    signals = {}
    for idx in range(start, len(layers)):
        z = stored[idx]
        s = model.classifier(norm(z.mean(dim=1)))[0, target_class]
        (g,) = torch.autograd.grad(s, [attns[idx]], retain_graph=True)
        signals[idx] = g.clamp(min=0).mean(dim=1)[0].mean(dim=0).detach()
    return signals, int(attns[0].shape[-1])


def run_legrad(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    checkpoint_info: dict,
    config: dict | None = None,
    mask: np.ndarray | None = None,
    pil: Image.Image | None = None,
):
    cfg = {**LEGRAD_DEFAULTS, **(config or {})}
    t0 = time.time()
    backend_note = force_eager_attention(model.backbone)
    pred, probs = predict_from_pixels(model, pixel_values)
    signals, n_tokens = legrad_layer_signals(model, pixel_values, target_class, cfg["start_layer"])
    layout = assert_token_layout(model.backbone, n_tokens, tuple(pixel_values.shape[-2:]))
    n_reg = num_register_tokens(model.backbone)
    included = sorted(signals)
    mean_signal = torch.stack([signals[l] for l in included]).mean(dim=0)
    patch = mean_signal[1 + n_reg :].cpu().float().numpy()
    if patch.size != layout["n_patches"]:
        raise RuntimeError(f"LeGrad kept {patch.size} patch columns, expected {layout['n_patches']}")
    heat = patch.reshape(layout["grid_h"], layout["grid_w"])
    h = w = pixel_values.shape[-1]
    return finish(
        method="legrad",
        algorithm="LeGrad (Bousselham et al., ICCV 2025), DINOv3 register-token adaptation",
        raw=heat,
        target_class=target_class,
        pred=pred,
        probs=probs,
        input_hw=(h, w),
        config={
            "start_layer_requested": cfg["start_layer"],
            "start_layer": included[0],
            "layers_included": included,
            "n_layers_included": len(included),
            "official_default": "layer_index=-2 (last two blocks)",
            "formula": LEGRAD_FORMULA,
            "score": "pre-softmax logit of the target class from each layer's token mean",
            "token_mean_over": f"all {n_tokens} tokens (CLS, {n_reg} registers, {layout['n_patches']} patches)",
            "query_rows_averaged": n_tokens,
            "columns_dropped": f"index 0 (CLS) and 1..{n_reg} (registers)",
            "n_patches": layout["n_patches"],
            "grid": [layout["grid_h"], layout["grid_w"]],
            "relu_on_gradient": True,
            "layer_aggregation": "arithmetic mean of unnormalized layer signals (paper Eq. 8)",
            "normalization": "min-max after bilinear upsample (paper Eq. 9)",
            "attention_backend": backend_note,
            "checkpoint": checkpoint_info.get("checkpoint_path"),
        },
        t0=t0,
        extras={"per_layer_patch_signal": {int(l): signals[l][1 + n_reg :].cpu().numpy().tolist() for l in included}},
        upsample_to=h,
    )
