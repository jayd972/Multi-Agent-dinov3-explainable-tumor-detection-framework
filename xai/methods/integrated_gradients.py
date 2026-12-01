from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from xai.methods._common import finish, predict_from_pixels
from xai.methods.occlusion import FILL_DESCRIPTIONS, fill_image
from xai.result import REJECTED_IG_COMPLETENESS, MapRejected

# Completeness: |sum(IG) - (F(x) - F(x'))| <= IG_ATOL + IG_RTOL * |F(x) - F(x')|, F = target logit,
# equivalently normalized_residual = |residual| / (|F(x) - F(x')| + IG_ATOL / IG_RTOL) <= IG_RTOL.
# Sundararajan et al. (2017) recommend agreement within 5%; IG_ATOL protects the denominator when F(x) ~= F(x').
IG_RTOL = 0.05
IG_ATOL = 0.01
IG_STEP_CANDIDATES = (32, 64, 128, 256)
# Path points alpha_k = u_k ** power with u_k = k/m; "power3" concentrates points next to the baseline.
IG_SCHEDULES = {"uniform": 1, "power3": 3}
IG_DEFAULTS = {
    "baseline": "zero",
    "schedule": "uniform",
    "steps": 64,
    "batch_size": 4,
    "rtol": IG_RTOL,
    "atol": IG_ATOL,
    "enforce_completeness": True,
}
IG_MAP_NOTE = (
    "Main map = positive part of the per-pixel attribution sum over RGB channels (evidence FOR the target "
    "class). Negative evidence (evidence AGAINST the target) is saved separately as negative_map and is never "
    "folded into the main map."
)


def path_alphas(steps: int, schedule: str = "uniform", device=None, dtype=torch.float64) -> torch.Tensor:
    m = int(steps)
    if m < 1:
        raise ValueError("Integrated Gradients needs at least one interval")
    if schedule not in IG_SCHEDULES:
        raise ValueError(f"Unknown IG schedule {schedule}")
    u = torch.arange(m + 1, device=device, dtype=torch.float64) / m
    return (u ** IG_SCHEDULES[schedule]).to(dtype)


def interval_trapezoid_weights(alphas: torch.Tensor) -> torch.Tensor:
    """Trapezoid weights on the actual (possibly unequal) alpha intervals: w_k = (a_{k+1} - a_{k-1}) / 2."""
    d = alphas[1:] - alphas[:-1]
    w = torch.zeros_like(alphas)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def trapezoid_weights(steps: int, device=None, dtype=torch.float32,
                      schedule: str = "uniform") -> tuple[torch.Tensor, torch.Tensor]:
    """Path points alpha_k and trapezoid weights summing to 1 (uniform: 1/2m at both ends, 1/m inside)."""
    alphas = path_alphas(steps, schedule, device)
    return alphas.to(dtype), interval_trapezoid_weights(alphas).to(dtype)


def _path_gradients(model, x, base, target_class, alphas, batch_size):
    bs = max(1, int(batch_size))
    for i in range(0, alphas.numel(), bs):
        a = alphas[i : i + bs].view(-1, 1, 1, 1)
        xi = (base + a * (x - base)).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out = model(pixel_values=xi)[:, target_class].sum()
        (g,) = torch.autograd.grad(out, [xi])
        yield i, g.detach()


def _end_scores(model, x, base, target_class):
    with torch.no_grad():
        return (float(model(pixel_values=x)[0, target_class].item()),
                float(model(pixel_values=base)[0, target_class].item()))


def integrated_gradients(model, x: torch.Tensor, base: torch.Tensor, target_class: int, steps: int, batch_size: int,
                         schedule: str = "uniform"):
    """Trapezoidal IG along the straight path base -> x. Returns (attribution (1,C,H,W), F(x), F(base))."""
    alphas, weights = trapezoid_weights(steps, x.device, x.dtype, schedule)
    total = torch.zeros_like(x)
    for i, g in _path_gradients(model, x, base, target_class, alphas, batch_size):
        total += (g * weights[i : i + g.shape[0]].view(-1, 1, 1, 1)).sum(dim=0, keepdim=True)
    f_x, f_b = _end_scores(model, x, base, target_class)
    return (x - base) * total, f_x, f_b


def integrated_gradients_nested(model, x: torch.Tensor, base: torch.Tensor, target_class: int, steps_list,
                                batch_size: int, schedule: str = "uniform") -> tuple[dict, float, float]:
    """IG for several step counts from one set of gradients on the finest grid.

    Every m must divide the finest m*; the m-step path points are every (m*/m)-th finest point, and
    each m gets its own trapezoid weights on those points, so the result equals `integrated_gradients`
    with m steps.
    """
    steps_list = sorted({int(m) for m in steps_list})
    finest = steps_list[-1]
    if any(finest % m for m in steps_list):
        raise ValueError(f"every step count must divide {finest}: {steps_list}")
    alphas = path_alphas(finest, schedule, x.device, x.dtype)
    grads = torch.zeros((finest + 1, *x.shape[1:]), dtype=x.dtype, device="cpu")
    for i, g in _path_gradients(model, x, base, target_class, alphas, batch_size):
        grads[i : i + g.shape[0]] = g.cpu()
    out = {}
    for m in steps_list:
        idx = torch.arange(0, finest + 1, finest // m)
        w = interval_trapezoid_weights(path_alphas(m, schedule, dtype=torch.float64)).to(x.dtype)
        total = (grads[idx] * w.view(-1, 1, 1, 1)).sum(dim=0, keepdim=True).to(x.device)
        out[m] = (x - base) * total
    f_x, f_b = _end_scores(model, x, base, target_class)
    return out, f_x, f_b


def completeness(attr_sum: float, f_x: float, f_b: float, rtol: float, atol: float) -> dict:
    delta = f_x - f_b
    residual = attr_sum - delta
    denom = abs(delta) + atol / rtol if rtol > 0 else float("nan")
    normalized = abs(residual) / denom if rtol > 0 and denom > 0 else None
    return {
        "score_input": f_x,
        "score_baseline": f_b,
        "score_difference": delta,
        "attribution_sum": attr_sum,
        "computed_on": "full signed (C,H,W) attribution tensor, before channel aggregation or clipping",
        "abs_residual": abs(residual),
        "normalized_residual": normalized,
        "normalized_residual_denominator": "|score_difference| + atol / rtol (None when rtol = 0)",
        "rel_residual": abs(residual) / abs(delta) if abs(delta) > 0 else None,
        "tolerance": {"rtol": rtol, "atol": atol,
                      "rule": "abs_residual <= atol + rtol * |score_difference|  (== normalized_residual <= rtol)"},
        "passed": abs(residual) <= atol + rtol * abs(delta),
    }


def run_integrated_gradients(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    checkpoint_info: dict,
    config: dict | None = None,
    mask: np.ndarray | None = None,
    pil: Image.Image | None = None,
):
    cfg = {**IG_DEFAULTS, **(config or {})}
    t0 = time.time()
    pred, probs = predict_from_pixels(model, pixel_values)
    x = pixel_values.detach()
    base = fill_image(x, cfg["baseline"]).detach()
    steps = int(cfg["steps"])
    ig, f_x, f_b = integrated_gradients(model, x, base, target_class, steps, int(cfg["batch_size"]),
                                        cfg["schedule"])
    return ig_result(ig, f_x, f_b, cfg, target_class, pred, probs, t0, checkpoint_info)


def ig_result(ig, f_x, f_b, cfg, target_class, pred, probs, t0, checkpoint_info):
    """Completeness on the full signed tensor first, then the positive / negative maps."""
    steps = int(cfg["steps"])
    comp = completeness(float(ig.detach().double().sum()), f_x, f_b, float(cfg["rtol"]), float(cfg["atol"]))
    if cfg["enforce_completeness"] and not comp["passed"]:
        raise MapRejected(
            REJECTED_IG_COMPLETENESS,
            f"completeness residual {comp['abs_residual']:.4g} (normalized {comp['normalized_residual']}) "
            f"exceeds atol {cfg['atol']} + rtol {cfg['rtol']} * |score difference {comp['score_difference']:.4g}|",
            comp,
        )
    pixel_attr = ig[0].sum(dim=0).detach().cpu().double().numpy()  # (H, W), signed
    pos = np.clip(pixel_attr, 0, None).astype(np.float32)
    neg = np.clip(-pixel_attr, 0, None).astype(np.float32)
    if not pos.max() > 0:
        from xai.result import REJECTED_NO_POSITIVE_SUPPORT

        raise MapRejected(REJECTED_NO_POSITIVE_SUPPORT, "IG has no positive evidence for the target", comp)
    h = w = ig.shape[-1]
    return finish(
        method="integrated_gradients",
        algorithm="Integrated Gradients (Sundararajan et al.), trapezoidal path integral",
        raw=pos,
        target_class=target_class,
        pred=pred,
        probs=probs,
        input_hw=(h, w),
        config={
            "baseline": cfg["baseline"],
            "baseline_value": FILL_DESCRIPTIONS[cfg["baseline"]],
            "steps": steps,
            "schedule": cfg["schedule"],
            "gradient_evaluations": steps + 1,
            "path_integration": (f"trapezoidal rule on the actual intervals of alpha_k = (k/m)^"
                                 f"{IG_SCHEDULES[cfg['schedule']]}, k = 0..m"),
            "score": "pre-softmax logit of the target class",
            "batch_size": int(cfg["batch_size"]),
            "main_map": "positive target evidence",
            "negative_evidence": "saved separately as negative_map",
            "map_note": IG_MAP_NOTE,
            "completeness": comp,
            "enforce_completeness": bool(cfg["enforce_completeness"]),
            "checkpoint": checkpoint_info.get("checkpoint_path"),
        },
        t0=t0,
        positive_map=pos,
        negative_map=neg,
        extras={"completeness": comp, "steps": steps},
        upsample_to=None,
    )
