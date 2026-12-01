"""Lucent-style feature visualization and Deep Dream. Supplementary global analysis only.

The Lucent path reproduces Lucent's defaults (Olah et al., Distill 2017):
FFT image parameterization with 1/f spectrum scaling (decay 1.0), ImageNet
color decorrelation, sigmoid to RGB, the standard transformation-robustness
stack, Adam lr 0.05 and 512 optimization steps. Stability is assessed across
independent random restarts (seeds), not from a single image.
"""

from __future__ import annotations

import json
import math
import random
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from xai.model_io import CLASS_NAMES, IMG_SIZE, MEAN, STD

OUT = Path(__file__).resolve().parent.parent / "artifacts" / "reviewer_experiments" / "feature_viz"

LUCENT_DEFAULT_ITERS = 512
MIN_RESTARTS = 3
ROLE = "supplementary global feature visualization, NOT a patient-specific explanation"

_COLOR_SVD_SQRT = np.asarray(
    [[0.26, 0.09, 0.02], [0.27, 0.00, -0.05], [0.27, -0.09, 0.03]], dtype=np.float32
)
_COLOR_CORR = _COLOR_SVD_SQRT / np.max(np.linalg.norm(_COLOR_SVD_SQRT, axis=0))
SCALES = [1 + (i - 5) / 50.0 for i in range(11)]
ANGLES = list(range(-10, 11)) + 5 * [0]


def _seed_all(seed: int) -> random.Random:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return random.Random(seed)


def _to_display(x: torch.Tensor) -> Image.Image:
    t = x.detach().clamp(0, 1)[0].cpu()
    arr = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def _tv(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean() + (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()


def _rfft2d_freqs(h: int, w: int) -> np.ndarray:
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[: w // 2 + (2 if w % 2 == 1 else 1)]
    return np.sqrt(fx * fx + fy * fy)


class FFTImage(torch.nn.Module):
    """Lucent `fft_image` + `to_valid_rgb(decorrelate=True)` with sigmoid."""

    def __init__(self, h: int, w: int, device, sd: float = 0.01, decay_power: float = 1.0):
        super().__init__()
        self.h, self.w = h, w
        freqs = _rfft2d_freqs(h, w)
        scale = 1.0 / np.maximum(freqs, 1.0 / max(w, h)) ** decay_power
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32, device=device)[None, None, ..., None])
        self.register_buffer("color", torch.tensor(_COLOR_CORR, device=device))
        init = torch.randn(1, 3, *freqs.shape, 2, device=device) * sd
        self.spectrum = torch.nn.Parameter(init)

    def forward(self) -> torch.Tensor:
        spec = torch.view_as_complex((self.scale * self.spectrum).contiguous())
        img = torch.fft.irfft2(spec, s=(self.h, self.w), norm="ortho")[:, :, : self.h, : self.w] / 4.0
        img = torch.einsum("bchw,dc->bdhw", img, self.color)
        return torch.sigmoid(img)


def _jitter(img: torch.Tensor, d: int, rng: random.Random) -> torch.Tensor:
    if d <= 0:
        return img
    dx, dy = rng.randint(0, d - 1), rng.randint(0, d - 1)
    h, w = img.shape[-2:]
    return img[:, :, dy : dy + h - d, dx : dx + w - d]


def _rotate(img: torch.Tensor, degrees: float) -> torch.Tensor:
    if degrees == 0:
        return img
    a = math.radians(degrees)
    theta = torch.tensor(
        [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]],
        device=img.device, dtype=img.dtype,
    )[None]
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _standard_transforms(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    img = F.pad(img, (12, 12, 12, 12), mode="constant", value=0.5)
    img = _jitter(img, 8, rng)
    s = rng.choice(SCALES)
    img = F.interpolate(img, scale_factor=s, mode="bilinear", align_corners=False)
    img = _rotate(img, rng.choice(ANGLES))
    img = _jitter(img, 4, rng)
    return F.interpolate(img, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)


LUCENT_TRANSFORMS = [
    "pad 12 (constant 0.5)",
    "jitter 8",
    "random scale {0.90..1.10, step 0.02}",
    "random rotate {-10..10 deg, extra weight on 0}",
    "jitter 4",
    "bilinear resize to 224x224 for the ViT",
]


def _objective(model, normed: torch.Tensor, mode: str, class_idx: int, hidden_unit: int | None):
    if mode == "class_logit":
        return model(pixel_values=normed)[0, class_idx]
    feats = model.backbone(pixel_values=normed).last_hidden_state[:, 0]
    hidden = model.classifier[0](feats)
    return hidden[0, int(hidden_unit if hidden_unit is not None else class_idx)]


def _clean_eval(model, img01: torch.Tensor, mode: str, class_idx: int, hidden_unit, mean, std) -> dict:
    with torch.no_grad():
        normed = (img01.clamp(0, 1) - mean) / std
        logits = model(pixel_values=normed)
        out = {
            "activation": float(_objective(model, normed, mode, class_idx, hidden_unit).item()),
            "target_class_probability": float(torch.softmax(logits, dim=1)[0, class_idx].item()),
            "argmax_class": CLASS_NAMES[int(logits.argmax(dim=1).item())],
        }
        cls = model.backbone(pixel_values=normed).last_hidden_state[:, 0]
        out["_cls_embedding"] = F.normalize(cls[0].float(), dim=0).cpu().numpy()
    return out


def _convergence(trace: list[tuple[int, float]], iters: int, tol: float = 0.02) -> dict:
    if len(trace) < 2:
        return {"converged": False, "relative_change_last_10pct": None, "tolerance": tol}
    end_step, end_val = trace[-1]
    ref = min(trace, key=lambda t: abs(t[0] - int(0.9 * iters)))
    rel = abs(end_val - ref[1]) / (abs(end_val) + 1e-8)
    return {
        "converged": bool(rel < tol),
        "relative_change_last_10pct": float(rel),
        "tolerance": tol,
        "compared_steps": [int(ref[0]), int(end_step)],
    }


def record_lucent(
    model,
    class_idx: int,
    info: dict,
    seed: int = 0,
    mode: str = "class_logit",
    iters: int = LUCENT_DEFAULT_ITERS,
    lr: float = 0.05,
    hidden_unit: int | None = None,
    decay_power: float = 1.0,
    trace_points: int = 32,
) -> dict:
    """One Lucent restart. Use `lucent_stability` for paper figures."""
    dest = OUT / "lucent" / mode
    dest.mkdir(parents=True, exist_ok=True)
    rng = _seed_all(seed)
    t0 = time.time()
    device = next(model.parameters()).device
    mean, std = MEAN.to(device), STD.to(device)
    param = FFTImage(IMG_SIZE, IMG_SIZE, device, decay_power=decay_power)
    opt = torch.optim.Adam(param.parameters(), lr=lr)
    target_desc = (
        f"class_logit[{class_idx}]={CLASS_NAMES[class_idx]}"
        if mode == "class_logit"
        else f"hidden classifier.0 channel {hidden_unit}"
    )
    every = max(1, iters // max(1, trace_points))
    trace: list[tuple[int, float]] = []
    for step in range(1, iters + 1):
        opt.zero_grad(set_to_none=True)
        img_t = _standard_transforms(param(), rng)
        score = _objective(model, (img_t - mean) / std, mode, class_idx, hidden_unit)
        (-score).backward()
        opt.step()
        if step % every == 0 or step == iters:
            with torch.no_grad():
                trace.append((step, _clean_eval(model, param(), mode, class_idx, hidden_unit, mean, std)["activation"]))

    with torch.no_grad():
        img = param()
    final = _clean_eval(model, img, mode, class_idx, hidden_unit, mean, std)
    emb = final.pop("_cls_embedding")
    tag = CLASS_NAMES[class_idx] if mode == "class_logit" else f"hidden_{hidden_unit}"
    stem = f"{mode}_{tag}_seed{seed}"
    out_png = dest / f"{stem}.png"
    _to_display(img).save(out_png)
    np.save(dest / f"{stem}_cls_embedding.npy", emb)
    conv = _convergence(trace, iters)
    meta = {
        "method": "lucent_style_feature_visualization",
        "role": ROLE,
        "mode": mode,
        "exact_target_layer": "classifier[-1] class logit" if mode == "class_logit" else "classifier[0] Linear 768->256",
        "exact_target_neuron_or_channel": target_desc,
        "hidden_vs_class": "final class output" if mode == "class_logit" else "hidden layer",
        "optimization_objective": f"maximize {target_desc} (no extra penalty, as in Lucent render_vis)",
        "optimization_steps": iters,
        "lucent_default_steps": LUCENT_DEFAULT_ITERS,
        "meets_lucent_default_steps": iters >= LUCENT_DEFAULT_ITERS,
        "optimizer": "Adam",
        "learning_rate": lr,
        "regularization": ["transformation robustness (Lucent standard_transforms)", "1/f spectrum scaling", "sigmoid"],
        "transforms": LUCENT_TRANSFORMS,
        "image_parameterization": (
            f"Lucent fft_image (sd 0.01, decay_power {decay_power}) + ImageNet color decorrelation + sigmoid"
        ),
        "random_seed": seed,
        "input_initialization": "random FFT spectrum, NOT a real MRI",
        "final_activation_value": final["activation"],
        "final_activation_measured_on": "untransformed image",
        "target_class_probability": final["target_class_probability"],
        "argmax_class_of_visualization": final["argmax_class"],
        "activation_trace": [{"step": s, "activation": a} for s, a in trace],
        **conv,
        "class_represented": CLASS_NAMES[class_idx] if mode == "class_logit" else None,
        "runtime_s": time.time() - t0,
        "output": str(out_png),
        "checkpoint": info.get("checkpoint_path"),
        "paper_ready": False,
        "paper_ready_note": f"Single restart. Use lucent_stability with >= {MIN_RESTARTS} seeds and {LUCENT_DEFAULT_ITERS} steps.",
        "limitation": (
            "Synthetic visualization. Abstract patterns are expected from FFT parameterization "
            "and MRI-domain shift. Do not interpret patterns as confirmed medical features. "
            "Hidden-neuron images are not class images."
        ),
    }
    (dest / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["_cls_embedding"] = emb
    return meta


def record_deepdream(
    model,
    pil: Image.Image,
    class_idx: int,
    info: dict,
    seed: int = 0,
    steps: int = 40,
    lr: float = 0.08,
    tv_weight: float = 0.01,
    num_octaves: int = 2,
    octave_scale: float = 1.3,
    jitter: int = 4,
    layer: str = "classifier_logit",
    image_tag: str = "",
) -> dict:
    """Optimize a real MRI toward a class logit. Not a patient-specific explanation."""
    dest = OUT / "deepdream"
    dest.mkdir(parents=True, exist_ok=True)
    _seed_all(seed)
    t0 = time.time()
    device = next(model.parameters()).device
    mean, std = MEAN.to(device), STD.to(device)
    img = pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    x0 = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    x = x0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    start = _clean_eval(model, x0, "class_logit", class_idx, None, mean, std)
    start.pop("_cls_embedding")
    trace: list[tuple[int, float]] = []
    total = steps * num_octaves
    every = max(1, total // 32)
    k = 0
    for octave in range(num_octaves):
        for step in range(steps):
            k += 1
            opt.zero_grad(set_to_none=True)
            if jitter:
                ox = int(torch.randint(-jitter, jitter + 1, (1,)).item())
                oy = int(torch.randint(-jitter, jitter + 1, (1,)).item())
                xx = torch.roll(x, shifts=(oy, ox), dims=(2, 3))
            else:
                xx = x
            normed = (xx.clamp(0, 1) - mean) / std
            score = model(pixel_values=normed)[0, class_idx]
            loss = -score + tv_weight * _tv(xx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([x], max_norm=0.8)
            opt.step()
            with torch.no_grad():
                x.clamp_(0, 1)
                if step % 20 == 0:
                    x.copy_(F.avg_pool2d(x, 3, 1, 1).clamp(0, 1))
            if k % every == 0 or k == total:
                trace.append((k, _clean_eval(model, x.detach(), "class_logit", class_idx, None, mean, std)["activation"]))
        if octave + 1 < num_octaves:
            new = int(x.shape[-1] * octave_scale)
            with torch.no_grad():
                up = F.interpolate(x, size=(new, new), mode="bilinear", align_corners=False)
                up = F.interpolate(up, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            x = up.detach().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=lr)

    final = _clean_eval(model, x.detach(), "class_logit", class_idx, None, mean, std)
    emb = final.pop("_cls_embedding")
    delta = (x.detach() - x0).abs().mean(dim=1)[0].cpu().numpy()
    stem = f"class{class_idx}_{CLASS_NAMES[class_idx]}{('_' + image_tag) if image_tag else ''}_seed{seed}"
    out_png = dest / f"{stem}.png"
    _to_display(x).save(out_png)
    np.save(dest / f"{stem}_delta.npy", delta)
    meta = {
        "method": "deep_dream",
        "role": ROLE,
        "target_layer": layer,
        "target_channel_or_neuron": f"class_logit[{class_idx}] = {CLASS_NAMES[class_idx]}",
        "hidden_vs_class": "final class output",
        "objective": f"maximize classifier logit {class_idx} minus TV",
        "optimization_steps": total,
        "steps_per_octave": steps,
        "learning_rate": lr,
        "regularization": ["total_variation", "gradient_clip_0.8", "periodic_avg_pool_blur", "output_clamp_0_1", f"jitter_{jitter}"],
        "image_parameterization": "pixel RGB in [0,1] starting from a real MRI",
        "octaves": num_octaves,
        "octave_scale": octave_scale,
        "random_seed": seed,
        "input_initialization": "real MRI resized to 224 (then optimized)",
        "initial_activation_value": start["activation"],
        "final_activation_value": final["activation"],
        "initial_target_class_probability": start["target_class_probability"],
        "target_class_probability": final["target_class_probability"],
        "mean_abs_pixel_change": float(delta.mean()),
        "activation_trace": [{"step": s, "activation": a} for s, a in trace],
        **_convergence(trace, total),
        "class_represented": CLASS_NAMES[class_idx],
        "runtime_s": time.time() - t0,
        "output": str(out_png),
        "checkpoint": info.get("checkpoint_path"),
        "paper_ready": False,
        "paper_ready_note": f"Single restart. Use deepdream_stability with >= {MIN_RESTARTS} seeds.",
        "limitation": (
            "Blurred/abstract patterns are expected. Deep Dream is a global feature "
            "analysis method. Do not treat the output as a localization map or as "
            "confirmed medical anatomy."
        ),
    }
    (dest / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["_cls_embedding"] = emb
    meta["_delta"] = delta
    return meta


def _gray(png: str) -> np.ndarray:
    return np.asarray(Image.open(png).convert("L"), dtype=np.float32) / 255.0


def _pairwise(arrays: list[np.ndarray], embeddings: list[np.ndarray]) -> dict:
    from xai.sanity import spearman, ssim

    sp, ss, cos = [], [], []
    for i, j in combinations(range(len(arrays)), 2):
        sp.append(spearman(arrays[i], arrays[j]))
        ss.append(ssim(arrays[i], arrays[j]))
        cos.append(float(np.dot(embeddings[i], embeddings[j])))

    def stats(v):
        return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} if v else None

    return {
        "n_pairs": len(sp),
        "pixel_spearman": stats(sp),
        "ssim": stats(ss),
        "dinov3_cls_cosine": stats(cos),
    }


def _summarize(metas: list[dict], arrays: list[np.ndarray], min_steps: int, kind: str) -> dict:
    embs = [m.pop("_cls_embedding") for m in metas]
    for m in metas:
        m.pop("_delta", None)
    acts = np.asarray([m["final_activation_value"] for m in metas], dtype=np.float64)
    probs = np.asarray([m["target_class_probability"] for m in metas], dtype=np.float64)
    steps_ok = all(m["optimization_steps"] >= min_steps for m in metas)
    conv_ok = all(m["converged"] for m in metas)
    enough = len(metas) >= MIN_RESTARTS
    return {
        "kind": kind,
        "role": ROLE,
        "n_restarts": len(metas),
        "seeds": [m["random_seed"] for m in metas],
        "optimization_steps": [m["optimization_steps"] for m in metas],
        "final_activation": {
            "mean": float(acts.mean()),
            "std": float(acts.std(ddof=1)) if acts.size > 1 else 0.0,
            "cv": float(acts.std(ddof=1) / (abs(acts.mean()) + 1e-8)) if acts.size > 1 else 0.0,
        },
        "target_class_probability": {"mean": float(probs.mean()), "min": float(probs.min())},
        "all_converged": conv_ok,
        "cross_restart_similarity": _pairwise(arrays, embs),
        "similarity_note": (
            "Pixel Spearman/SSIM are translation-sensitive and expected to be low for feature "
            "visualizations; DINOv3 CLS cosine measures whether restarts encode the same features."
        ),
        "paper_ready": bool(steps_ok and conv_ok and enough),
        "paper_ready_rule": f">= {MIN_RESTARTS} restarts, >= {min_steps} steps each, every restart converged",
        "recommended_placement": "supplementary material",
        "restarts": metas,
    }


def _save_grid(pngs: list[str], dest: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(pngs), figsize=(2.4 * len(pngs), 2.6), dpi=150)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, pngs):
        ax.imshow(Image.open(p))
        ax.set_title(f"seed {Path(p).stem.rsplit('_seed', 1)[-1]}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)


def lucent_stability(
    model,
    class_idx: int,
    info: dict,
    seeds=(0, 1, 2),
    mode: str = "class_logit",
    iters: int = LUCENT_DEFAULT_ITERS,
    hidden_unit: int | None = None,
    **kwargs,
) -> dict:
    metas = [record_lucent(model, class_idx, info, seed=s, mode=mode, iters=iters, hidden_unit=hidden_unit, **kwargs)
             for s in seeds]
    arrays = [_gray(m["output"]) for m in metas]
    summary = _summarize(metas, arrays, LUCENT_DEFAULT_ITERS, "lucent")
    tag = CLASS_NAMES[class_idx] if mode == "class_logit" else f"hidden_{hidden_unit}"
    dest = OUT / "lucent" / mode
    _save_grid([m["output"] for m in metas], dest / f"{mode}_{tag}_restarts.png", f"Lucent {mode} {tag}")
    summary["grid"] = str(dest / f"{mode}_{tag}_restarts.png")
    (dest / f"{mode}_{tag}_stability.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def deepdream_stability(model, pil: Image.Image, class_idx: int, info: dict, seeds=(0, 1, 2), image_tag: str = "", **kwargs) -> dict:
    metas = [record_deepdream(model, pil, class_idx, info, seed=s, image_tag=image_tag, **kwargs) for s in seeds]
    arrays = [m["_delta"] for m in metas]
    steps = kwargs.get("steps", 40) * kwargs.get("num_octaves", 2)
    summary = _summarize(metas, arrays, steps, "deep_dream")
    summary["similarity_measured_on"] = "per-pixel |optimized - original| maps (the edit, not the MRI)"
    dest = OUT / "deepdream"
    stem = f"class{class_idx}_{CLASS_NAMES[class_idx]}{('_' + image_tag) if image_tag else ''}"
    _save_grid([m["output"] for m in metas], dest / f"{stem}_restarts.png", f"Deep Dream {stem}")
    summary["grid"] = str(dest / f"{stem}_restarts.png")
    (dest / f"{stem}_stability.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


REQUIRED_LUCENT_KEYS = [
    "role",
    "exact_target_layer",
    "exact_target_neuron_or_channel",
    "hidden_vs_class",
    "optimization_objective",
    "optimization_steps",
    "learning_rate",
    "regularization",
    "image_parameterization",
    "random_seed",
    "input_initialization",
    "final_activation_value",
    "activation_trace",
    "converged",
    "class_represented",
]
REQUIRED_DREAM_KEYS = [
    "role",
    "target_layer",
    "target_channel_or_neuron",
    "objective",
    "optimization_steps",
    "learning_rate",
    "regularization",
    "octaves",
    "random_seed",
    "final_activation_value",
    "activation_trace",
    "converged",
]
