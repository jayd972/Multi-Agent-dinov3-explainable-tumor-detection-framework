from __future__ import annotations

import copy

import numpy as np
import torch

from xai.tokens import normalize_minmax


def _ssim_fallback(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2) + 1e-12))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    r, _ = spearmanr(a.ravel(), b.ravel())
    return float(r) if np.isfinite(r) else 0.0


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a = normalize_minmax(a) if np.ptp(a) > 0 else a
    b = normalize_minmax(b) if np.ptp(b) > 0 else b
    try:
        from skimage.metrics import structural_similarity

        return float(structural_similarity(a, b, data_range=1.0))
    except Exception:
        return _ssim_fallback(a, b)


def topk_overlap(a: np.ndarray, b: np.ndarray, k_frac: float = 0.1) -> float:
    k = max(1, int(a.size * k_frac))
    ia = set(np.argsort(a.ravel())[-k:])
    ib = set(np.argsort(b.ravel())[-k:])
    return len(ia & ib) / k


def compare_maps(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        raise ValueError("map shape mismatch")
    ta = (normalize_minmax(a) >= 0.5).astype(np.uint8) if np.ptp(a) > 0 else np.zeros_like(a, dtype=np.uint8)
    tb = (normalize_minmax(b) >= 0.5).astype(np.uint8) if np.ptp(b) > 0 else np.zeros_like(b, dtype=np.uint8)
    inter = np.logical_and(ta, tb).sum()
    union = np.logical_or(ta, tb).sum()
    return {
        "spearman": spearman(a, b),
        "ssim": ssim(a, b),
        "iou": float(inter / union) if union else 0.0,
        "topk_overlap": topk_overlap(a, b),
    }


def is_constant(heat: np.ndarray) -> bool:
    return float(np.nanstd(heat)) < 1e-12


def has_invalid(heat: np.ndarray) -> bool:
    return bool(np.any(~np.isfinite(heat)))


def _randomize_params(module, generator: torch.Generator | None = None):
    """Replace each parameter with N(0, std(p)^2) noise; std is clamped and NaN-safe."""
    with torch.no_grad():
        for p in module.parameters():
            std = p.detach().float().std() if p.numel() > 1 else p.detach().float().abs().reshape(-1)[0]
            std = float(std) if torch.isfinite(std) else 0.0
            noise = torch.randn(p.shape, generator=generator, dtype=torch.float32)
            p.copy_((noise * max(std, 1e-3)).to(device=p.device, dtype=p.dtype))


def randomize_classifier_head(model, generator: torch.Generator | None = None):
    _randomize_params(model.classifier, generator)


def randomize_block(model, block_idx: int, generator: torch.Generator | None = None):
    from xai.methods._common import find_encoder_layers

    _randomize_params(find_encoder_layers(model.backbone)[block_idx], generator)


def mark_sanity_failure(corr: dict, threshold: float = 0.9) -> bool:
    """Nearly identical maps after randomization fail the sanity test."""
    return corr["spearman"] >= threshold and corr["ssim"] >= threshold


def cascading_randomization(
    model,
    pixel_values: torch.Tensor,
    target_class: int,
    compute_map,
    methods: list[str],
    seed: int = 0,
    failure_threshold: float = 0.9,
) -> dict:
    """Adebayo et al. (2018) cascading model-parameter randomization.

    Stage 0 randomizes the classifier head; each later stage additionally
    randomizes the next transformer block from the top (block L-1 down to 0).
    `compute_map(method, target_class) -> np.ndarray` must return a map from
    the model in its current state. Weights are restored afterwards.
    A method fails when its map stays nearly identical (Spearman and SSIM both
    >= `failure_threshold`) once the head and top block are randomized.
    """
    from xai.methods._common import find_encoder_layers

    n_blocks = len(find_encoder_layers(model.backbone))
    stages = ["classifier_head"] + [f"block_{i}" for i in range(n_blocks - 1, -1, -1)]
    gen = torch.Generator().manual_seed(int(seed))
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    base = {}
    for m in methods:
        try:
            base[m] = compute_map(m, target_class)
        except Exception as e:
            base[m] = e
    per_stage = {m: [] for m in methods}
    try:
        for stage in stages:
            if stage == "classifier_head":
                randomize_classifier_head(model, gen)
            else:
                randomize_block(model, int(stage.split("_")[1]), gen)
            for m in methods:
                rec = {"stage": stage}
                if isinstance(base[m], Exception):
                    rec["error"] = f"base map failed: {base[m]}"
                    per_stage[m].append(rec)
                    continue
                try:
                    alt = compute_map(m, target_class)
                    rec.update(compare_maps(base[m], alt))
                except Exception as e:
                    rec.update({"spearman": 0.0, "ssim": 0.0, "note": f"map collapsed after randomization: {type(e).__name__}: {e}"})
                per_stage[m].append(rec)
    finally:
        model.load_state_dict(state)

    summary = {}
    for m, recs in per_stage.items():
        scored = [r for r in recs if "spearman" in r]
        early = scored[:2]
        failed = bool(early) and all(
            r["spearman"] >= failure_threshold and r["ssim"] >= failure_threshold for r in early
        )
        summary[m] = {
            "spearman_by_stage": {r["stage"]: r.get("spearman") for r in recs},
            "ssim_by_stage": {r["stage"]: r.get("ssim") for r in recs},
            "failed_sanity": failed,
        }
    return {
        "protocol": {
            "reference": "Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018",
            "mode": "cascading, top-down",
            "stage_order": stages,
            "init": "N(0, std(original param)^2), std clamped at 1e-3",
            "seed": int(seed),
            "target_class": int(target_class),
            "similarity": "Spearman rank correlation and SSIM against the trained-model map",
            "failure_rule": (
                f"Spearman >= {failure_threshold} and SSIM >= {failure_threshold} after the head "
                "and after the top block are randomized"
            ),
        },
        "per_stage": per_stage,
        "summary": summary,
    }
