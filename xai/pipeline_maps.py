"""Evaluated XAI overlays for the agent pipeline (explainer server, run_pipeline, reporter).

The reporter must see the same attribution methods, with the same settings,
that are reported quantitatively in the paper. Everything here goes through
`METHOD_REGISTRY` and the validation-selected configs in `xai_v2/selection`
(read for display, see `xai.evaluate.display_method_configs`), never a separate
re-implementation.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from xai.methods import METHOD_LABELS, METHOD_REGISTRY, REPORTER_METHODS


def primary_method_overlays(
    model,
    pil: Image.Image,
    out_dir,
    target_class: int | None = None,
    checkpoint_info: dict | None = None,
    methods: list[str] | None = None,
    method_cfgs: dict | None = None,
    processor=None,
) -> dict:
    from servers.xai_maps import overlay_heatmap
    from xai.evaluate import display_method_configs
    from xai.model_io import enable_explanation_autograd, predict, preprocess_pil

    methods = list(methods or REPORTER_METHODS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    enable_explanation_autograd(model)
    device = next(model.parameters()).device
    pv = preprocess_pil(pil, processor, device)
    pred, probs = predict(model, pv)
    target = int(pred if target_class is None else target_class)
    cfgs = {**display_method_configs(), **(method_cfgs or {})}
    info = checkpoint_info or {}
    pngs, errors, configs = {}, {}, {}
    for m in methods:
        try:
            res = METHOD_REGISTRY[m](model, pv, target, info, cfgs.get(m, {}))
        except Exception as e:
            errors[m] = f"{type(e).__name__}: {e}"
            continue
        png = out_dir / f"{m}_overlay.png"
        overlay_heatmap(pil, res.normalized_map, png)
        pngs[m] = str(png)
        configs[m] = res.config
    if was_training:
        model.train()
    return {
        "methods": methods,
        "labels": {m: METHOD_LABELS.get(m, m) for m in methods},
        "target_class": target,
        "predicted_class": int(pred),
        "pngs": pngs,
        "ordered_pngs": [pngs[m] for m in methods if m in pngs],
        "errors": errors,
        "configs": configs,
    }
