"""v2 evaluation engine: fingerprinted map cache, per-image scoring and the gated partition run.

Nothing in here searches for files: images and masks come from verified `ImageRecord`s
(`xai.integrity`), method configurations and thresholds from validation selection files
(`xai.selection`). A saved map or metric row is reused only when its full fingerprint matches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from xai import fingerprint as fp
from xai.integrity import ImageRecord, load_image, load_mask
from xai.methods import METHOD_REGISTRY, method_role, resolve_method_config
from xai.metrics import IDEL_DEFAULTS, MASK_RESAMPLING, insertion_deletion_auc, localization_bundle, tumor_occlusion_drop
from xai.result import FATAL_REJECTIONS, METHOD_FAILED, REJECTION_STATUSES, MapRejected

STATUS_OK = "OK"
MAP_SIZE = 224
METRIC_PROTOCOL = {
    "insertion_deletion": dict(IDEL_DEFAULTS),
    "mask_resampling": MASK_RESAMPLING,
    "normalization_before_threshold": "min-max per map, binarize at >= threshold",
    "map_size": MAP_SIZE,
}
RANDOM_AVERAGED = ("dice", "iou", "pointing_game", "binarized_area_fraction", "mass_inside", "deletion_auc",
                   "insertion_auc")


class FatalRunError(RuntimeError):
    pass


class ThresholdError(RuntimeError):
    pass


@dataclass
class RunContext:
    model: Any
    info: dict
    preprocess: Callable  # PIL image -> (1, 3, H, W) tensor on the model device
    processor_settings: dict
    cohort_fingerprint: str
    code_version: dict = field(default_factory=fp.code_version)
    verification: Optional[dict] = None

    @property
    def checkpoint_sha256(self) -> str:
        return self.info["checkpoint_sha256"]


def cohort_fingerprint() -> str:
    from xai import cohort
    from xai.integrity import SEGMENTATION_MANIFEST

    f = cohort.fingerprints()
    return fp.digest({
        "clean_manifest_fingerprint": f["clean_manifest_fingerprint"],
        "split_fingerprint": f["split_fingerprint"],
        "segmentation_manifest_sha256": fp.file_sha256(cohort.clean_root() / SEGMENTATION_MANIFEST),
    })


def load_context(out: Path) -> RunContext:
    """Verified checkpoint, processor and cohort identity for a real run."""
    from xai.model_io import get_processor, load_trained_model, preprocess_pil
    from xai.verify import require_verified

    from xai.tokens import assert_dinov3_paper_layout, assert_token_layout

    verification = require_verified(Path(out))
    model, info = load_trained_model()
    processor = get_processor()
    device = next(model.parameters()).device
    with torch.no_grad():
        hidden = model.backbone(pixel_values=torch.zeros(1, 3, MAP_SIZE, MAP_SIZE, device=device)).last_hidden_state
    assert_dinov3_paper_layout(assert_token_layout(model.backbone, int(hidden.shape[1]), (MAP_SIZE, MAP_SIZE)))
    return RunContext(
        model=model, info=info,
        preprocess=lambda pil: preprocess_pil(pil, processor, device),
        processor_settings=fp.processor_settings(processor),
        cohort_fingerprint=cohort_fingerprint(),
        verification=verification,
    )


def predict(model, pv) -> tuple[int, np.ndarray]:
    with torch.no_grad():
        probs = torch.softmax(model(pixel_values=pv), dim=1)[0].detach().cpu().numpy()
    return int(np.argmax(probs)), probs


def map_identity(ctx: RunContext, record: ImageRecord, target: int, method: str, cfg: dict, threshold_fp: str) -> dict:
    return fp.map_identity(
        checkpoint_sha256=ctx.checkpoint_sha256,
        image_sha256=record.image_sha256,
        target_class=int(target),
        model_id=ctx.info.get("model_id"),
        model_revision=ctx.info.get("model_revision"),
        processor_settings=ctx.processor_settings,
        method=method,
        method_config=cfg,
        code_version=ctx.code_version,
        cohort_fingerprint=ctx.cohort_fingerprint,
        threshold_fingerprint=threshold_fp,
    )


@dataclass
class MapOutcome:
    method: str
    status: str
    identity: dict
    normalized: Optional[np.ndarray] = None
    config: dict = field(default_factory=dict)
    runtime_s: Optional[float] = None
    detail: Optional[str] = None
    cached: bool = False


def is_cuda_failure(exc: BaseException) -> bool:
    msg = str(exc)
    return isinstance(exc, torch.cuda.OutOfMemoryError) or any(
        k in msg for k in ("CUDA", "cuda", "CUBLAS", "cublas", "cuDNN", "out of memory")
    )


def _load_cached(dest: Path, identity: dict) -> Optional[MapOutcome]:
    meta_path = dest / "fingerprint.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("identity", {}).get("digest") != identity["digest"] or meta.get("identity") != identity:
        return None
    status = meta.get("status")
    if status == STATUS_OK:
        npy = dest / "normalized.npy"
        if not npy.is_file():
            return None
        heat = np.load(npy)
        return MapOutcome(meta["method"], STATUS_OK, identity, heat, meta.get("config") or {}, meta.get("runtime_s"),
                          cached=True)
    if status in REJECTION_STATUSES:
        return MapOutcome(meta["method"], status, identity, None, meta.get("config") or {}, None,
                          meta.get("detail"), cached=True)
    return None


def _save(dest: Path, outcome: MapOutcome, result=None) -> None:
    from xai.paper_config import archive_existing

    archive_existing(dest)
    dest.mkdir(parents=True)
    if result is not None:
        np.save(dest / "normalized.npy", result.normalized_map)
        np.save(dest / "attribution.npy", result.original_attribution)
        if result.positive_map is not None:
            np.save(dest / "positive.npy", result.positive_map)
        if result.negative_map is not None:
            np.save(dest / "negative.npy", result.negative_map)
    meta = {
        "method": outcome.method, "status": outcome.status, "identity": outcome.identity,
        "config": outcome.config, "runtime_s": outcome.runtime_s, "detail": outcome.detail,
    }
    if result is not None:
        extras = {k: v for k, v in (result.extras or {}).items() if k not in ("per_head", "per_layer_patch_signal")}
        meta["extras"] = extras
        meta["warning"] = result.warning
    (dest / "fingerprint.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def compute_map(ctx: RunContext, record: ImageRecord, pv, target: int, method: str, cfg: dict,
                maps_root: Optional[Path], threshold_fp: str) -> MapOutcome:
    """Cached or fresh map. Rejections are cached with their status; METHOD_FAILED never is."""
    identity = map_identity(ctx, record, target, method, cfg, threshold_fp)
    dest = Path(maps_root) / record.image_id / method if maps_root is not None else None
    if dest is not None:
        cached = _load_cached(dest, identity)
        if cached is not None:
            return cached
    try:
        res = METHOD_REGISTRY[method](ctx.model, pv, int(target), ctx.info, dict(cfg))
    except MapRejected as e:
        out = MapOutcome(method, e.status, identity, detail=str(e), config=dict(cfg))
        if dest is not None:
            _save(dest, out)
        return out
    except Exception as e:
        if is_cuda_failure(e):
            raise
        return MapOutcome(method, METHOD_FAILED, identity, detail=f"{type(e).__name__}: {e}", config=dict(cfg))
    out = MapOutcome(method, STATUS_OK, identity, res.normalized_map, dict(res.config), res.runtime_s)
    if dest is not None:
        _save(dest, out, res)
    return out


def threshold_for(thresholds: dict, method: str) -> float:
    if method not in thresholds or thresholds[method] is None:
        raise ThresholdError(f"No validation-selected threshold for {method}; run threshold selection first")
    return float(thresholds[method])


def score_map(model, pv, heat, target, mask, is_tumor, threshold) -> dict:
    loc = localization_bundle(heat, mask, threshold, is_tumor) if is_tumor else {}
    idel = insertion_deletion_auc(model, pv, heat, target)
    out = {k: loc.get(k) for k in ("dice", "iou", "pointing_game", "binarized_area_fraction", "mass_inside")}
    pg, chance = loc.get("pointing_game"), loc.get("pointing_game_chance")
    out["pointing_game_minus_chance"] = pg - chance if pg is not None and chance is not None else None
    out["deletion_auc"] = idel["deletion_auc"]
    out["insertion_auc"] = idel["insertion_auc"]
    return out


def random_reference_metrics(ctx, pv, target, mask, is_tumor, threshold, cfg, repeats: int) -> dict:
    """Random baseline: every metric averaged over `repeats` maps with seeds 0..repeats-1."""
    recs = []
    for seed in range(repeats):
        heat = METHOD_REGISTRY["random_baseline"](ctx.model, pv, target, ctx.info, {**cfg, "seed": seed}).normalized_map
        recs.append(score_map(ctx.model, pv, heat, target, mask, is_tumor, threshold))
    out = {"random_repeats": repeats, "random_seeds": f"0..{repeats - 1}"}
    for key in RANDOM_AVERAGED:
        vals = [r[key] for r in recs if r.get(key) is not None]
        out[key] = float(np.mean(vals)) if vals else None
        out[f"{key}_sd_over_seeds"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    pg = out.get("pointing_game")
    chance = float(mask.mean()) if (is_tumor and mask is not None) else None
    out["pointing_game_minus_chance"] = pg - chance if pg is not None and chance is not None else None
    return out


def _metric_protocol(random_repeats: int) -> dict:
    return {**METRIC_PROTOCOL, "random_repeats": int(random_repeats)}


def image_rows(ctx: RunContext, record: ImageRecord, methods: list[str], method_cfgs: dict, thresholds: dict,
               threshold_fp: str, maps_root: Optional[Path], split: str, random_repeats: int,
               stop_on_fatal: bool = True) -> tuple[list[dict], dict]:
    """Per-method metric rows plus one image-level row for a single image."""
    from xai.cohort import CLASS_NAMES as COHORT_CLASSES
    from xai.model_io import CLASS_NAMES

    pil = load_image(record)
    pv = ctx.preprocess(pil)
    pred, probs = predict(ctx.model, pv)
    mask = load_mask(record, size=(MAP_SIZE, MAP_SIZE)) if record.is_tumor else None
    base = {
        "split": split, "image_id": record.image_id, "true_label": record.true_label,
        "predicted_class": CLASS_NAMES[pred], "correct": record.true_label == COHORT_CLASSES[pred],
        "confidence": float(probs[pred]), "is_tumor": record.is_tumor,
        "mask_available": mask is not None, "phash_component_id": record.phash_component_id,
        "image_sha256": record.image_sha256, "mask_sha256": record.mask_sha256,
    }
    protocol = _metric_protocol(random_repeats)
    rows, fatal = [], None
    for m in methods:
        cfg = method_cfgs[m]
        t = threshold_for(thresholds, m)
        out = compute_map(ctx, record, pv, pred, m, cfg, maps_root, threshold_fp)
        row = {**base, "method": m, "role": method_role(m), "status": out.status, "status_detail": out.detail,
               "threshold": t, "map_fingerprint": out.identity["digest"],
               "run_fingerprint": fp.row_identity(out.identity["digest"], record.mask_sha256, protocol),
               "map_cached": out.cached, "runtime_s": out.runtime_s}
        if out.status == STATUS_OK:
            heat = out.normalized
            row["map_finite"] = bool(np.isfinite(heat).all())
            row["map_std"] = float(np.std(heat))
            if m == "random_baseline" and random_repeats > 1:
                row.update(random_reference_metrics(ctx, pv, pred, mask, record.is_tumor, t, cfg, random_repeats))
            else:
                row.update(score_map(ctx.model, pv, heat, pred, mask, record.is_tumor, t))
        elif out.status in FATAL_REJECTIONS and fatal is None:
            fatal = f"{record.image_id}/{m}: {out.detail}"
        rows.append(row)
    image_row = {k: base[k] for k in ("split", "image_id", "true_label", "predicted_class", "correct", "confidence",
                                      "is_tumor", "mask_available", "phash_component_id", "image_sha256",
                                      "mask_sha256")}
    if mask is not None:
        image_row["tumor_region_confidence_drop"] = tumor_occlusion_drop(ctx.model, pv, mask, pred)
        image_row["pointing_game_chance"] = float(mask.mean())
    else:
        image_row["tumor_region_confidence_drop"] = None
        image_row["pointing_game_chance"] = None
    if fatal and stop_on_fatal:
        raise FatalRunError(f"structural rejection, run stopped: {fatal}")
    return rows, image_row


def expected_run_fingerprints(ctx, record, methods, method_cfgs, threshold_fp, random_repeats) -> dict:
    pv = ctx.preprocess(load_image(record))
    pred, _ = predict(ctx.model, pv)
    protocol = _metric_protocol(random_repeats)
    return {m: fp.row_identity(map_identity(ctx, record, pred, m, method_cfgs[m], threshold_fp)["digest"],
                               record.mask_sha256, protocol) for m in methods}


def _read_csv(path: Path):
    import pandas as pd

    return pd.read_csv(path, keep_default_na=True) if Path(path).is_file() else pd.DataFrame()


def _write_rows(path: Path, rows: list[dict], key: list[str]) -> None:
    """Upsert rows by `key`; replaced rows are appended to `<name>_superseded.csv`, never dropped."""
    import pandas as pd

    old = _read_csv(path)
    new = pd.DataFrame(rows)
    if not len(old):
        new.to_csv(path, index=False)
        return
    new_keys = set(new[key].astype(str).itertuples(index=False, name=None))
    replaced = old[key].astype(str).apply(tuple, axis=1).isin(new_keys)
    if replaced.any():
        sup = path.with_name(f"{path.stem}_superseded.csv")
        old[replaced].to_csv(sup, mode="a", header=not sup.is_file(), index=False)
    kept = old[~replaced]
    df = pd.concat([kept, new], ignore_index=True) if len(kept) else new
    df.to_csv(path, index=False)


def _failures(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_partition(ctx: RunContext, records: list[ImageRecord], methods: list[str], method_cfgs: dict,
                       thresholds: dict, threshold_fp: str, out_root: Path, split: str,
                       required_methods: list[str], random_repeats: int, expected: Optional[dict] = None,
                       stop_on_fatal: bool = True, max_rejection_rate: float = 0.0) -> dict:
    """Score every record; resume only fingerprint-identical rows; gate before writing any summary.

    Resuming (including the legacy `only_missing_maps` mode) always recomputes the full fingerprint of
    every row and map; nothing is reused on a partial match.
    """
    import pandas as pd

    from xai.completeness import evaluate_completeness, write_and_enforce
    from xai.paper_config import guard_output

    out_root = guard_output(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    maps_root = out_root / "maps" / split
    ckpt = out_root / f"{split}_checkpoint.csv"
    img_csv = out_root / f"{split}_image_level.csv"
    fail_log = out_root / f"{split}_failures.jsonl"
    missing_cfg = [m for m in methods if m not in method_cfgs]
    if missing_cfg:
        raise FatalRunError(f"no frozen configuration for {missing_cfg}")
    for m in methods:
        threshold_for(thresholds, m)
    done = _read_csv(ckpt)
    n_total = len(records)
    current: dict[tuple[str, str], str] = {}
    for i, rec in enumerate(records, 1):
        expected_fps = expected_run_fingerprints(ctx, rec, methods, method_cfgs, threshold_fp, random_repeats)
        current.update({(rec.image_id, m): f for m, f in expected_fps.items()})
        if len(done):
            prev = done[done["image_id"].astype(str) == rec.image_id].set_index("method")["run_fingerprint"].to_dict()
            if all(prev.get(m) == f for m, f in expected_fps.items()):
                print(f"[{split} {i}/{n_total}] {rec.image_id} reuse (fingerprints match)", flush=True)
                continue
            if prev:
                print(f"[{split} {i}/{n_total}] {rec.image_id} stale or partial rows -> recompute", flush=True)
        print(f"[{split} {i}/{n_total}] {rec.image_id} ({rec.true_label})", flush=True)
        try:
            rows, img_row = image_rows(ctx, rec, methods, method_cfgs, thresholds, threshold_fp, maps_root, split,
                                       random_repeats, stop_on_fatal=stop_on_fatal)
        except FatalRunError:
            raise
        except Exception as e:
            if is_cuda_failure(e):
                with open(fail_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"image_id": rec.image_id, "error": f"{type(e).__name__}: {e}"}) + "\n")
                raise FatalRunError(f"CUDA failure on {rec.image_id}; rerun the same command to resume") from e
            raise
        _write_rows(ckpt, rows, ["image_id", "method"])
        _write_rows(img_csv, [img_row], ["image_id"])
        if torch.cuda.is_available() and i % 5 == 0:
            torch.cuda.empty_cache()

    df = _read_csv(ckpt)
    ids = {r.image_id for r in records}
    df = df[df["image_id"].astype(str).isin(ids) & df["method"].isin(methods)] if len(df) else df
    image_df = _read_csv(img_csv)
    image_df = image_df[image_df["image_id"].astype(str).isin(ids)] if len(image_df) else image_df
    stale = df[[current.get((str(a), b)) != f for a, b, f in zip(df["image_id"], df["method"], df["run_fingerprint"])]] \
        if len(df) else df
    df = df.drop(stale.index) if len(stale) else df
    complete_ids = set(df["image_id"].astype(str)) if len(df) else set()
    unresolved = [f for f in _failures(fail_log) if f["image_id"] not in complete_ids]
    report = evaluate_completeness(df, records, required_methods, unresolved, expected,
                                   max_rejection_rate=max_rejection_rate, evaluated_methods=methods)
    report.update({"split": split, "n_stale_rows_dropped": int(len(stale)),
                   "failures_logged": _failures(fail_log), "methods_evaluated": list(methods)})
    write_and_enforce(report, out_root / f"{split}_completeness_report.json")
    df.to_csv(out_root / f"{split}_per_image.csv", index=False)
    image_df.to_csv(out_root / f"{split}_image_level_per_image.csv", index=False)
    return {"per_image": df, "image_level": image_df, "completeness": report}


def frozen_method_configs(methods: list[str], selected: dict) -> dict:
    """Full configuration of every method: defaults merged with validation-selected settings."""
    return {m: resolve_method_config(m, selected.get(m)) for m in methods}
