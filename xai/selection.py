"""Validation-only selection of IG steps, occlusion settings, LeGrad layers and Dice thresholds.

Each selection writes a JSON file under `xai_v2/selection/` that records the checkpoint, cohort and
code fingerprints, the exact selection set (image ids, partition, label, pHash component, image and
mask hashes), every candidate's score, the criterion and the choice. The strict loaders refuse a
file whose fingerprints differ from the current run, and the final run stops if any file is missing.
Records from any partition other than `validation` raise `LeakageError`; test masks are never read.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from xai import fingerprint as fp
from xai import paper_config as pc
from xai.integrity import ImageRecord, load_image, load_mask
from xai.methods import resolve_method_config
from xai.metrics import IDEL_DEFAULTS, insertion_deletion_auc, localization_bundle
from xai.result import METHOD_FAILED
from xai.runner import MAP_SIZE, STATUS_OK, RunContext, compute_map, frozen_method_configs, predict


class LeakageError(RuntimeError):
    pass


class SelectionError(RuntimeError):
    pass


def require_validation(records: list[ImageRecord], purpose: str) -> None:
    bad = [r.image_id for r in records if r.partition != "validation" or r.source_split == "test"
           or (r.mask_path and "segmentation_task/test" in Path(r.mask_path).as_posix())]
    if bad:
        raise LeakageError(f"{purpose}: {len(bad)} non-validation records (e.g. {bad[:5]}); test data must "
                           "never influence a selection")


def component_balanced_sample(records: list[ImageRecord], per_class: int, salt: str = pc.SELECTION_SALT,
                              tumor_only: bool = False) -> list[ImageRecord]:
    """Per class: components ordered by sha256(salt:component), first `per_class`, first image id of each."""
    by_class: dict[str, dict[str, list[ImageRecord]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if tumor_only and not r.is_tumor:
            continue
        by_class[r.true_label][r.phash_component_id].append(r)
    out = []
    for label in sorted(by_class):
        comps = sorted(by_class[label], key=lambda c: hashlib.sha256(f"{salt}:{c}".encode()).hexdigest())
        for c in comps[:per_class]:
            out.append(sorted(by_class[label][c], key=lambda r: r.image_id)[0])
    return out


def selection_set(records: list[ImageRecord]) -> list[dict]:
    return [{"image_id": r.image_id, "partition": r.partition, "true_label": r.true_label,
             "phash_component_id": r.phash_component_id, "image_sha256": r.image_sha256,
             "mask_path": r.mask_path, "mask_sha256": r.mask_sha256} for r in records]


def _header(ctx: RunContext, purpose: str, records: list[ImageRecord], sampling: dict) -> dict:
    entries = selection_set(records)
    return {
        "purpose": purpose,
        "checkpoint_sha256": ctx.checkpoint_sha256,
        "model_id": ctx.info.get("model_id"),
        "model_revision": ctx.info.get("model_revision"),
        "processor_settings": ctx.processor_settings,
        "cohort_fingerprint": ctx.cohort_fingerprint,
        "code_version": ctx.code_version,
        "partition": "validation",
        "test_masks_used": False,
        "sampling": sampling,
        "n_images": len(entries),
        "n_components": len({e["phash_component_id"] for e in entries}),
        "selection_set_fingerprint": fp.digest(entries),
        "selection_set": entries,
    }


def _write(out_dir: Path, key: str, payload: dict) -> Path:
    out_dir = pc.guard_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / pc.SELECTION_FILES[key]
    pc.archive_existing(path)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def load_selection(ctx: RunContext, sel_dir: Path, key: str) -> dict:
    path = Path(sel_dir) / pc.SELECTION_FILES[key]
    if not path.is_file():
        raise SelectionError(f"Missing validation selection {path}; run the corresponding v2-select step")
    payload = json.loads(path.read_text(encoding="utf-8"))
    checks = {
        "checkpoint_sha256": ctx.checkpoint_sha256,
        "cohort_fingerprint": ctx.cohort_fingerprint,
        "model_revision": ctx.info.get("model_revision"),
        "processor_settings": ctx.processor_settings,
    }
    for k, v in checks.items():
        if fp.digest(payload.get(k)) != fp.digest(v):
            raise SelectionError(f"{path}: {k} differs from the current run; re-run the selection")
    if (payload.get("code_version") or {}).get("source_sha256") != ctx.code_version["source_sha256"]:
        raise SelectionError(f"{path}: selected with different xai code; re-run the selection")
    if payload.get("partition") != "validation" or payload.get("test_masks_used") is not False:
        raise SelectionError(f"{path}: not a validation-only selection")
    if any(e.get("partition") != "validation" for e in payload.get("selection_set", [])):
        raise LeakageError(f"{path}: selection set contains non-validation images")
    if fp.digest(payload.get("selection_set", [])) != payload.get("selection_set_fingerprint"):
        raise SelectionError(f"{path}: selection set fingerprint mismatch")
    if payload.get("selected") is None:
        raise SelectionError(f"{path}: no selected value")
    return payload


def _prep(ctx, rec):
    pv = ctx.preprocess(load_image(rec))
    pred, _ = predict(ctx.model, pv)
    return pv, pred


def _ins_minus_del(ctx, pv, heat, target) -> tuple[float, float]:
    r = insertion_deletion_auc(ctx.model, pv, heat, target)
    return r["insertion_auc"], r["deletion_auc"]


def _write_csv(path: Path, rows: list[dict]) -> None:
    import pandas as pd

    pc.archive_existing(path)
    pd.DataFrame(rows).to_csv(path, index=False)


def _ig_image_rows(ctx, rec, baselines, schedules, grid, cache_dir: Path) -> list[dict]:
    """Per-image IG validity and stability for every (baseline, schedule, steps); cached per image."""
    from scipy.stats import spearmanr

    from xai.methods.integrated_gradients import completeness, integrated_gradients_nested
    from xai.methods.occlusion import fill_image

    defaults = resolve_method_config("integrated_gradients")
    rtol, atol, bs = float(defaults["rtol"]), float(defaults["atol"]), int(defaults["batch_size"])
    steps = sorted(set(grid) | {grid[0] // 2})
    ident = fp.digest({"checkpoint": ctx.checkpoint_sha256, "image": rec.image_sha256, "code": ctx.code_version,
                       "processor": ctx.processor_settings, "cohort": ctx.cohort_fingerprint,
                       "baselines": list(baselines), "schedules": list(schedules), "steps": steps,
                       "rtol": rtol, "atol": atol})
    cache = cache_dir / f"{rec.image_id}.json"
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("identity") == ident:
            return saved["rows"]
    pv, pred = _prep(ctx, rec)
    rows = []
    for b in baselines:
        base = fill_image(pv, b).detach()
        for s in schedules:
            atts, f_x, f_b = integrated_gradients_nested(ctx.model, pv, base, pred, steps, bs, s)
            pos = {}
            for m in steps:
                comp = completeness(float(atts[m].detach().double().sum()), f_x, f_b, rtol, atol)
                p = np.clip(atts[m][0].sum(dim=0).detach().cpu().double().numpy(), 0, None)
                pos[m] = p if p.max() > 0 else None
                if m in grid:
                    rows.append({"image_id": rec.image_id, "true_label": rec.true_label, "baseline": b,
                                 "schedule": s, "steps": m, "target_class": pred,
                                 "score_difference": comp["score_difference"], "abs_residual": comp["abs_residual"],
                                 "normalized_residual": comp["normalized_residual"],
                                 "completeness_passed": bool(comp["passed"]), "positive_support": pos[m] is not None,
                                 "valid": bool(comp["passed"]) and pos[m] is not None})
            for r in rows:
                if r["baseline"] == b and r["schedule"] == s:
                    half = pos.get(r["steps"] // 2)
                    cur = pos.get(r["steps"])
                    r["spearman_vs_half_steps"] = (float(spearmanr(cur.ravel(), half.ravel()).statistic)
                                                   if cur is not None and half is not None else None)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"identity": ident, "rows": rows}, default=float), encoding="utf-8")
    return rows


def select_ig_steps(ctx: RunContext, records: list[ImageRecord], out_dir: Path,
                    per_class: int = pc.SAMPLE_PER_CLASS["ig_steps"], grid=pc.IG_STEPS_GRID,
                    baselines=pc.IG_BASELINES, schedules=pc.IG_SCHEDULE_GRID) -> dict:
    """Baseline, path schedule and step count of Integrated Gradients (see `pc.IG_CRITERION`)."""
    import pandas as pd

    require_validation(records, "IG steps")
    sample = component_balanced_sample(records, per_class)
    grid = sorted(int(m) for m in grid)
    rows = []
    for i, rec in enumerate(sample, 1):
        print(f"[ig selection {i}/{len(sample)}] {rec.image_id}", flush=True)
        rows.extend(_ig_image_rows(ctx, rec, tuple(baselines), tuple(schedules), grid,
                                   Path(out_dir) / "maps" / "ig_selection"))
    df = pd.DataFrame(rows)
    candidates = []
    order = 0
    for b in baselines:
        for s in schedules:
            for m in grid:
                part = df[(df.baseline == b) & (df.schedule == s) & (df.steps == m)]
                rho = part["spearman_vs_half_steps"].astype(float)
                validity = float(part["valid"].mean())
                med_rho = float(np.nanmedian(rho)) if rho.notna().any() else None
                candidates.append({
                    "order": order, "baseline": b, "schedule": s, "steps": m, "n_images": int(len(part)),
                    "n_valid": int(part["valid"].sum()), "validity": validity,
                    "n_completeness_failed": int((~part["completeness_passed"]).sum()),
                    "n_no_positive_support": int((~part["positive_support"]).sum()),
                    "median_normalized_residual": float(part["normalized_residual"].median()),
                    "max_normalized_residual": float(part["normalized_residual"].max()),
                    "median_spearman_vs_half_steps": med_rho,
                    "criterion_met": bool(validity >= pc.IG_MIN_VALIDITY and med_rho is not None
                                          and med_rho >= pc.IG_STABILITY_MIN_SPEARMAN),
                })
                order += 1
    met = [c for c in candidates if c["criterion_met"]]
    if met:
        chosen = min(met, key=lambda c: (c["steps"], -c["validity"], c["median_normalized_residual"], c["order"]))
    else:
        chosen = min(candidates, key=lambda c: (-c["validity"], c["steps"], c["median_normalized_residual"],
                                                c["order"]))
    payload = {
        **_header(ctx, "integrated_gradients baseline, schedule and steps", sample,
                  {"rule": "component-balanced", "per_class": per_class, "salt": pc.SELECTION_SALT}),
        "grid": {"baselines": list(baselines), "schedules": list(schedules), "steps": grid},
        "candidates": candidates,
        "criterion": pc.IG_CRITERION,
        "tolerance": {k: resolve_method_config("integrated_gradients")[k] for k in ("rtol", "atol")},
        "criterion_met": bool(met),
        "ig_role": "primary" if met else "supplementary",
        "selected": {"baseline": chosen["baseline"], "schedule": chosen["schedule"], "steps": chosen["steps"]},
        "selected_candidate": chosen,
        "note": None if met else ("No candidate met the validity and stability rule; Integrated Gradients is "
                                  "reported as a supplementary method with the best-validity candidate."),
    }
    path = _write(out_dir, "ig_steps", payload)
    _write_csv(path.with_name("ig_steps_per_image.csv"), rows)
    return payload


def _select_config(ctx, records, out_dir, key: str, method: str, grid: list[dict], per_class: int,
                   label: str) -> dict:
    require_validation(records, label)
    sample = component_balanced_sample(records, per_class)
    rows, candidates = [], []
    prepared = {rec.image_id: _prep(ctx, rec) for rec in sample}
    for k, cand in enumerate(grid):
        cfg = resolve_method_config(method, cand)
        vals, rejected = [], 0
        for rec in sample:
            pv, pred = prepared[rec.image_id]
            out = compute_map(ctx, rec, pv, pred, method, cfg, Path(out_dir) / "maps" / key, fp.NO_THRESHOLDS)
            if out.status == METHOD_FAILED:
                raise SelectionError(f"{method} failed on {rec.image_id}: {out.detail}")
            row = {"candidate": k, **cand, "image_id": rec.image_id, "true_label": rec.true_label,
                   "status": out.status}
            if out.status == STATUS_OK:
                ins, dele = _ins_minus_del(ctx, pv, out.normalized, pred)
                row.update({"insertion_auc": ins, "deletion_auc": dele, "ins_minus_del": ins - dele})
                vals.append(ins - dele)
            else:
                rejected += 1
            rows.append(row)
        candidates.append({"candidate": k, "config": cand, "full_config": cfg, "n_images": len(sample),
                           "n_rejected": rejected, "rejection_rate": rejected / len(sample),
                           "eligible": rejected / len(sample) <= pc.MAX_REJECTION_RATE,
                           "mean_ins_minus_del": float(np.mean(vals)) if vals else None,
                           "mean_insertion_auc": float(np.mean([r["insertion_auc"] for r in rows
                                                                if r["candidate"] == k and "insertion_auc" in r]))
                           if vals else None,
                           "mean_deletion_auc": float(np.mean([r["deletion_auc"] for r in rows
                                                               if r["candidate"] == k and "deletion_auc" in r]))
                           if vals else None})
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        raise SelectionError(f"{label}: every candidate rejected more than {pc.MAX_REJECTION_RATE:.0%} of the "
                             "selection set")
    best = eligible[0]
    for c in eligible[1:]:
        if c["mean_ins_minus_del"] > best["mean_ins_minus_del"]:
            best = c
    payload = {
        **_header(ctx, label, sample, {"rule": "component-balanced", "per_class": per_class,
                                       "salt": pc.SELECTION_SALT}),
        "candidates": candidates,
        "criterion": pc.SELECTION_CRITERION,
        "insertion_deletion_protocol": dict(IDEL_DEFAULTS),
        "selected": best["config"],
        "selected_full_config": best["full_config"],
    }
    path = _write(out_dir, key, payload)
    _write_csv(path.with_name(f"{key}_per_image.csv"), rows)
    return payload


def select_occlusion(ctx, records, out_dir, per_class: int = pc.SAMPLE_PER_CLASS["occlusion"],
                     grid=pc.OCCLUSION_GRID) -> dict:
    payload = _select_config(ctx, records, out_dir, "occlusion", "occlusion", list(grid), per_class,
                             "occlusion settings")
    return payload


def select_legrad_layers(ctx, records, out_dir, per_class: int = pc.SAMPLE_PER_CLASS["legrad_layers"],
                         grid=pc.LEGRAD_START_LAYERS) -> dict:
    return _select_config(ctx, records, out_dir, "legrad_layers", "legrad",
                          [{"start_layer": int(s)} for s in grid], per_class, "LeGrad start layer")


def selected_method_overrides(ctx: RunContext, sel_dir: Path) -> tuple[dict, dict]:
    """Validation-selected settings for IG, occlusion and LeGrad, plus the SHA-256 of each file."""
    out, shas = {}, {}
    ig = load_selection(ctx, sel_dir, "ig_steps")
    out["integrated_gradients"] = {"baseline": ig["selected"]["baseline"], "schedule": ig["selected"]["schedule"],
                                   "steps": int(ig["selected"]["steps"])}
    occ = load_selection(ctx, sel_dir, "occlusion")
    out["occlusion"] = dict(occ["selected"])
    leg = load_selection(ctx, sel_dir, "legrad_layers")
    out["legrad"] = {"start_layer": int(leg["selected"]["start_layer"])}
    for key in ("ig_steps", "occlusion", "legrad_layers"):
        shas[key] = fp.file_sha256(Path(sel_dir) / pc.SELECTION_FILES[key])
    return out, shas


def ig_is_primary(ctx: RunContext, sel_dir: Path) -> bool:
    return load_selection(ctx, sel_dir, "ig_steps").get("ig_role") == "primary"


def select_thresholds(ctx: RunContext, records: list[ImageRecord], out_dir: Path, methods: list[str],
                      method_cfgs: dict, upstream: dict | None = None, grid=pc.THRESHOLD_GRID,
                      random_repeats: int = pc.RANDOM_REPEATS) -> dict:
    """Per-method Dice threshold on every validation tumor image with a verified mask."""
    require_validation(records, "thresholds")
    tumor = [r for r in records if r.is_tumor]
    if any(not r.mask_path for r in tumor):
        raise SelectionError("thresholds: validation tumor image without a verified mask")
    grid = sorted(float(t) for t in grid)
    dice = {m: {t: [] for t in grid} for m in methods}
    rejected = {m: [] for m in methods}
    for i, rec in enumerate(tumor, 1):
        print(f"[thresholds {i}/{len(tumor)}] {rec.image_id}", flush=True)
        pv, pred = _prep(ctx, rec)
        mask = load_mask(rec, size=(MAP_SIZE, MAP_SIZE))
        for m in methods:
            if m == "random_baseline" and random_repeats > 1:
                from xai.methods import METHOD_REGISTRY

                heats = [METHOD_REGISTRY[m](ctx.model, pv, pred, ctx.info, {**method_cfgs[m], "seed": s}).normalized_map
                         for s in range(random_repeats)]
            else:
                out = compute_map(ctx, rec, pv, pred, m, method_cfgs[m], Path(out_dir) / "maps" / "thresholds",
                                  fp.NO_THRESHOLDS)
                if out.status == METHOD_FAILED:
                    raise SelectionError(f"{m} failed on {rec.image_id}: {out.detail}")
                if out.status != STATUS_OK:
                    rejected[m].append({"image_id": rec.image_id, "status": out.status})
                    continue
                heats = [out.normalized]
            for t in grid:
                dice[m][t].append(float(np.mean([localization_bundle(h, mask, t, True)["dice"] for h in heats])))
    per_method = {}
    for m in methods:
        curve = {f"{t:.2f}": (float(np.mean(v)) if v else None) for t, v in dice[m].items()}
        valid = [(t, float(np.mean(v))) for t, v in dice[m].items() if v]
        if not valid:
            raise SelectionError(f"thresholds: no valid validation maps for {m}")
        best_t, best_v = valid[0]
        for t, v in valid[1:]:
            if v > best_v:
                best_t, best_v = t, v
        per_method[m] = {"mean_dice_by_threshold": curve, "selected_threshold": best_t, "selected_mean_dice": best_v,
                         "n_images": len(dice[m][grid[0]]), "n_rejected": len(rejected[m]),
                         "rejected": rejected[m][:50]}
    payload = {
        **_header(ctx, "per-method Dice thresholds", tumor,
                  {"rule": "all validation tumor images with a verified mask", "n": len(tumor)}),
        "grid": grid,
        "criterion": pc.THRESHOLD_CRITERION,
        "normalization_before_threshold": "min-max per map, binarize at >= threshold",
        "random_baseline": f"Dice averaged over seeds 0..{random_repeats - 1} per image",
        "method_configs": method_cfgs,
        "method_config_digests": {m: fp.digest(method_cfgs[m]) for m in methods},
        "upstream_selection_sha256": upstream or {},
        "per_method": per_method,
        "selected": {m: v["selected_threshold"] for m, v in per_method.items()},
    }
    _write(out_dir, "thresholds", payload)
    return payload


def frozen_run_settings(ctx: RunContext, sel_dir: Path, methods: list[str]) -> dict:
    """Everything the final run needs from validation; raises if any piece is missing or stale."""
    overrides, upstream = selected_method_overrides(ctx, sel_dir)
    cfgs = frozen_method_configs(methods, overrides)
    th = load_selection(ctx, sel_dir, "thresholds")
    missing = [m for m in methods if th["selected"].get(m) is None]
    if missing:
        raise SelectionError(f"thresholds.json has no threshold for {missing}; re-run threshold selection")
    digests = th.get("method_config_digests") or {}
    stale = [m for m in methods if digests.get(m) != fp.digest(cfgs[m])]
    if stale:
        raise SelectionError(f"thresholds were selected with different configurations for {stale}")
    if th.get("upstream_selection_sha256") != upstream:
        raise SelectionError("thresholds were selected before the current IG/occlusion/LeGrad selections")
    th_path = Path(sel_dir) / pc.SELECTION_FILES["thresholds"]
    return {
        "method_configs": cfgs,
        "thresholds": {m: float(th["selected"][m]) for m in methods},
        "threshold_fingerprint": fp.file_sha256(th_path),
        "selection_files": {**upstream, "thresholds": fp.file_sha256(th_path)},
    }
