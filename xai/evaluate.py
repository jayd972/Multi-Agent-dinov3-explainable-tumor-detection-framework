"""Single-image explanation, sanity checks and supplementary analyses.

Paper metrics are produced only by `xai.v2` (integrity -> validation selection -> gated test run).
Nothing here selects thresholds or settings, and nothing here caches maps: cached maps are reused
only through the fingerprinted cache in `xai.runner`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from xai.methods import METHOD_REGISTRY, PRIMARY_METHODS, REFERENCE_BASELINES, resolve_method_config
from xai.metrics import IDEL_DEFAULTS, IDEL_SENSITIVITY_STEPS, insertion_deletion_auc
from xai.model_io import CLASS_NAMES
from xai.paper_config import OUT_V2, RANDOM_REPEATS, guard_output, selection_dir
from xai.sanity import cascading_randomization, compare_maps, has_invalid, is_constant

OUT = OUT_V2
__all__ = ["OUT", "RANDOM_REPEATS"]


def require_verified_checkpoint() -> dict:
    """Every quantitative XAI run must use a checkpoint that reproduced the held-out test metrics."""
    from xai.verify import require_verified

    return require_verified(OUT)


def display_method_configs(sel_dir: Path | None = None) -> dict:
    """Configs for interactive/server explanations: defaults plus the validation-selected values if present.

    Display only: these files are read without fingerprint checks, so nothing computed with them may enter
    a paper table. Paper runs use `xai.selection.frozen_run_settings`.
    """
    from xai.paper_config import SELECTION_FILES

    sel_dir = Path(sel_dir or selection_dir())
    overrides: dict[str, dict] = {}

    def _selected(key):
        p = sel_dir / SELECTION_FILES[key]
        return json.loads(p.read_text(encoding="utf-8")).get("selected") if p.is_file() else None

    ig, occ, leg = _selected("ig_steps"), _selected("occlusion"), _selected("legrad_layers")
    if ig:
        overrides["integrated_gradients"] = {k: ig[k] for k in ("baseline", "schedule", "steps") if k in ig}
    if occ:
        overrides["occlusion"] = dict(occ)
    if leg:
        overrides["legrad"] = {"start_layer": int(leg["start_layer"])}
    return {m: resolve_method_config(m, overrides.get(m)) for m in METHOD_REGISTRY}


def save_result_arrays(out_dir: Path, result) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "attribution.npy", result.original_attribution)
    np.save(out_dir / "normalized.npy", result.normalized_map)
    meta = result.to_serializable()
    for k in ("original_attribution", "normalized_map", "positive_map", "negative_map"):
        meta.pop(k, None)
    extras = dict(meta.get("extras") or {})
    per_head = extras.pop("per_head", None)
    extras.pop("per_layer_patch_signal", None)
    meta["extras"] = extras
    if result.positive_map is not None:
        np.save(out_dir / "positive.npy", result.positive_map)
    if result.negative_map is not None:
        np.save(out_dir / "negative.npy", result.negative_map)
    if per_head is not None:
        np.save(out_dir / "per_head.npy", np.asarray(per_head))
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def explain_image(model, info, pil, pixel_values, target_class, methods, out_root: Path, image_id: str,
                  method_cfgs: dict | None = None, save_visuals: bool = True):
    """Fresh maps for one image (no cache). A rejected or failed method maps to None with an error.json."""
    from servers.xai_maps import overlay_heatmap
    import matplotlib.pyplot as plt

    from xai.result import MapRejected

    out_root = guard_output(out_root)
    cfgs = method_cfgs or display_method_configs()
    results = {}
    for name in methods:
        dest = out_root / image_id / name
        try:
            res = METHOD_REGISTRY[name](model, pixel_values, target_class, info, cfgs.get(name, {}))
        except Exception as e:
            dest.mkdir(parents=True, exist_ok=True)
            status = e.status if isinstance(e, MapRejected) else "METHOD_FAILED"
            (dest / "error.json").write_text(json.dumps(
                {"method": name, "status": status, "error": f"{type(e).__name__}: {e}"}, indent=2), encoding="utf-8")
            print(f"  {status} {name}: {e}", flush=True)
            results[name] = None
            continue
        save_result_arrays(dest, res)
        if save_visuals:
            overlay_heatmap(pil, res.normalized_map, dest / "overlay.png")
            fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
            im = ax.imshow(res.normalized_map, cmap="jet", vmin=0, vmax=1)
            ax.set_title(name, fontsize=10)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.savefig(dest / "heatmap.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        results[name] = res
    return results


SANITY_METHODS = tuple(PRIMARY_METHODS)
SANITY_SEEDS = (0, 1, 2)
SANITY_PER_CLASS = 3


def _map_fn(model, info, pixel_values, cfgs):
    def compute(name, target):
        return METHOD_REGISTRY[name](model, pixel_values, target, info, cfgs.get(name, {})).normalized_map

    return compute


def _aggregate_cascade(runs: list[dict], methods, stages) -> dict:
    agg = {}
    for m in methods:
        agg[m] = {}
        for metric in ("spearman", "ssim"):
            key = f"{metric}_by_stage"
            agg[m][f"mean_{metric}_by_stage"] = {s: _nanmean([r["summary"][m][key].get(s) for r in runs]) for s in stages}
        agg[m]["failed_sanity_fraction"] = float(np.mean([r["summary"][m]["failed_sanity"] for r in runs]))
    return agg


def run_cascading_randomization(
    model, info, pixel_batch: list, cfgs: dict, methods=SANITY_METHODS, seeds=SANITY_SEEDS,
    labels: list[str] | None = None, image_ids: list[str] | None = None,
) -> dict:
    """Adebayo cascading randomization for every image x seed, averaged per stage (overall and per class)."""
    from xai.model_io import predict

    labels = labels or ["unknown"] * len(pixel_batch)
    image_ids = image_ids or [f"image_{i}" for i in range(len(pixel_batch))]
    runs = []
    for pv, lab, iid in zip(pixel_batch, labels, image_ids):
        pred, _ = predict(model, pv)
        compute = _map_fn(model, info, pv, cfgs)
        for seed in seeds:
            res = cascading_randomization(model, pv, pred, compute, list(methods), seed=int(seed))
            runs.append({**res, "image_id": iid, "true_label": lab, "seed": int(seed), "predicted_class": CLASS_NAMES[pred]})
    if not runs:
        return {}
    stages = runs[0]["protocol"]["stage_order"]
    by_class = {
        lab: _aggregate_cascade([r for r in runs if r["true_label"] == lab], methods, stages)
        for lab in dict.fromkeys(labels)
    }
    return {
        "protocol": {
            **runs[0]["protocol"],
            "target_class": "predicted class per image",
            "methods": list(methods),
            "method_configs": {m: cfgs.get(m, {}) for m in methods},
            "seeds": [int(s) for s in seeds],
            "n_images": len(pixel_batch),
            "n_runs": len(runs),
            "images": [{"image_id": i, "true_label": lab} for i, lab in zip(image_ids, labels)],
        },
        "aggregate": _aggregate_cascade(runs, methods, stages),
        "aggregate_by_class": by_class,
        "per_run": [
            {k: r[k] for k in ("image_id", "true_label", "seed", "predicted_class")} | {"summary": r["summary"]}
            for r in runs
        ],
    }


def _nanmean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def run_sanity_suite(
    model, info, pixel_values, out_root: Path, cfgs: dict, extra_pixel_values: list | None = None,
    labels: list[str] | None = None, image_ids: list[str] | None = None,
    methods=SANITY_METHODS, seeds=SANITY_SEEDS,
):
    """Sanity checks on the first image; cascading randomization on every supplied image and seed."""
    from xai.model_io import predict

    methods = tuple(methods)
    pred, _ = predict(model, pixel_values)
    compute = _map_fn(model, info, pixel_values, cfgs)
    base, base_cfg = {}, {}
    for name in methods:
        res = METHOD_REGISTRY[name](model, pixel_values, pred, info, cfgs.get(name, {}))
        base[name], base_cfg[name] = res.normalized_map, res.config

    other = (pred + 1) % 4
    class_change = {}
    for name in methods:
        class_change[name] = compare_maps(base[name], compute(name, other))
        class_change[name]["maps_changed"] = class_change[name]["spearman"] < 0.99

    cascade = run_cascading_randomization(
        model, info, [pixel_values] + list(extra_pixel_values or []), cfgs, methods, seeds, labels, image_ids,
    )
    report = {
        "constant_map": {n: is_constant(m) for n, m in base.items()},
        "invalid_values": {n: has_invalid(m) for n, m in base.items()},
        "target_class_change": class_change,
        "cascading_randomization": cascade,
        "multi_seed_stability": {
            "status": "INSUFFICIENT EVIDENCE",
            "note": "Only the validation-selected seed-123 checkpoint is available. Cross-training-seed map "
                    "stability was not computed; `seeds` above are randomization seeds, not training seeds.",
        },
        "method_configs": {m: cfgs.get(m, {}) for m in methods},
        "checkpoint_sha256": info.get("checkpoint_sha256"),
    }
    if "gradcam" in base:
        gen = torch.Generator().manual_seed(0)
        noise = pixel_values + 0.05 * torch.randn(pixel_values.shape, generator=gen).to(pixel_values)
        report["gradcam_block"] = {k: base_cfg["gradcam"].get(k) for k in (
            "variant", "target_block", "target_block_1_indexed", "n_blocks", "hooked_tensor",
            "tokens_dropped_before_reshape", "relu_applied", "block_fallback", "signed_fallback", "token_layout")}
        report["input_noise_stability"] = {"gradcam": compare_maps(base["gradcam"],
                                                                    _map_fn(model, info, noise, cfgs)("gradcam", pred))}
        report["small_intensity_change_stability"] = {"gradcam": compare_maps(
            base["gradcam"], _map_fn(model, info, pixel_values * 1.02, cfgs)("gradcam", pred))}
        report["reproducibility"] = {"gradcam": compare_maps(base["gradcam"], compute("gradcam", pred))}
    out_root = guard_output(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "sanity_tests.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def idel_step_sensitivity(ctx, records, method_cfgs: dict, out_root: Path, split_name: str,
                          steps=IDEL_SENSITIVITY_STEPS, methods=None):
    """Insertion/deletion AUC at several step counts; reports whether method rankings depend on that choice."""
    import pandas as pd
    from scipy.stats import kendalltau, spearmanr

    from xai.fingerprint import NO_THRESHOLDS
    from xai.integrity import load_image
    from xai.runner import STATUS_OK, compute_map, predict

    steps = [int(s) for s in steps]
    methods = list(methods or (list(PRIMARY_METHODS) + list(REFERENCE_BASELINES)))
    out_root = guard_output(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, rec in enumerate(records, 1):
        print(f"[step-sensitivity {i}/{len(records)}] {rec.image_id}", flush=True)
        pv = ctx.preprocess(load_image(rec))
        pred, _ = predict(ctx.model, pv)
        for m in methods:
            out = compute_map(ctx, rec, pv, pred, m, method_cfgs[m], out_root / "maps", NO_THRESHOLDS)
            if out.status != STATUS_OK:
                rows.append({"image_id": rec.image_id, "method": m, "status": out.status})
                continue
            for n in steps:
                idel = insertion_deletion_auc(ctx.model, pv, out.normalized, pred, n_steps=n)
                rows.append({"image_id": rec.image_id, "true_label": rec.true_label, "method": m, "n_steps": n,
                             "status": STATUS_OK, "insertion_auc": idel["insertion_auc"],
                             "deletion_auc": idel["deletion_auc"]})
    df = pd.DataFrame(rows)
    df.to_csv(out_root / f"{split_name}_idel_step_sensitivity_per_image.csv", index=False)
    ok = df[df["status"] == STATUS_OK]
    ref = IDEL_DEFAULTS["n_steps"]
    report = {}
    for metric, descending in (("insertion_auc", True), ("deletion_auc", False)):
        means = ok.groupby(["n_steps", "method"])[metric].mean().unstack()
        rankings = {int(n): means.loc[n].sort_values(ascending=not descending).index.tolist() for n in means.index}
        comparisons = {}
        for n in steps:
            if n == ref:
                continue
            a = ok[ok["n_steps"] == ref].set_index(["image_id", "method"])[metric]
            b = ok[ok["n_steps"] == n].set_index(["image_id", "method"])[metric].reindex(a.index)
            comparisons[str(n)] = {
                "kendall_tau_method_means_vs_ref": float(kendalltau(means.loc[ref], means.loc[n]).statistic),
                "same_ranking_as_ref": rankings[n] == rankings[ref],
                "spearman_per_image_vs_ref": float(spearmanr(a, b).statistic),
                "max_abs_mean_diff_vs_ref": float((means.loc[n] - means.loc[ref]).abs().max()),
            }
        report[metric] = {"mean_by_steps": {int(n): means.loc[n].to_dict() for n in means.index},
                          "ranking_by_steps": rankings, "vs_reference_steps": comparisons}
    stable = all(c["same_ranking_as_ref"] for r in report.values() for c in r["vs_reference_steps"].values())
    payload = {
        "protocol": IDEL_DEFAULTS | {"steps_compared": steps, "reference_steps": ref},
        "subset": {"split": split_name, "n_images": len(records), "image_ids": [r.image_id for r in records]},
        "n_rejected_maps": int((df["status"] != STATUS_OK).sum()),
        "random_baseline_note": "single seed-0 random map per image in this analysis",
        "metrics": report,
        "rankings_stable": stable,
        "checkpoint_sha256": ctx.checkpoint_sha256,
    }
    (out_root / f"{split_name}_idel_step_sensitivity.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload
