"""Development pilot on a fixed validation sample. Its numbers are never paper results.

The sample is class-balanced and pHash-component-balanced (one image per component); the component order
is sha256("xai_v2_pilot_seed<seed>:<component>"), so the seed fixes the sample. Methods run with their
default (not validation-selected) settings and one fixed development threshold. Localization metrics use
only the tumor images (no-tumor images have no lesion mask); insertion/deletion uses every image.
Nothing from the pilot feeds any selection or the final test run.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from xai import fingerprint as fp
from xai import paper_config as pc
from xai.integrity import ImageRecord, load_mask

PILOT_LABEL = "DEVELOPMENT PILOT ON VALIDATION IMAGES - DEFAULT SETTINGS - NOT FOR THE PAPER"
PILOT_SPLIT = "pilot"
PILOT_THRESHOLD = 0.5
LOCALIZATION = ["dice", "iou", "pointing_game", "pointing_game_minus_chance", "mass_inside"]
FAITHFULNESS = ["insertion_auc", "deletion_auc", "ins_minus_del"]


class PilotError(RuntimeError):
    pass


def pilot_salt(seed: int) -> str:
    return f"xai_v2_pilot_seed{int(seed)}"


def pilot_sample(records: list[ImageRecord], per_class: int, seed: int) -> list[ImageRecord]:
    from xai.selection import component_balanced_sample, require_validation

    require_validation(records, "pilot")
    sample = component_balanced_sample(records, per_class, salt=pilot_salt(seed))
    counts = Counter(r.true_label for r in sample)
    labels = sorted({r.true_label for r in records})
    short = {lab: counts.get(lab, 0) for lab in labels if counts.get(lab, 0) < per_class}
    if short:
        raise PilotError(f"fewer than {per_class} pHash components per class: {short}")
    return sample


def _write_sample(out: Path, sample: list[ImageRecord], per_class: int, seed: int) -> dict:
    import pandas as pd

    from xai.selection import selection_set

    entries = selection_set(sample)
    payload = {
        "label": PILOT_LABEL,
        "seed": int(seed),
        "salt": pilot_salt(seed),
        "rule": ("per class, pHash components ordered by sha256(salt + ':' + component_id); the first "
                 f"{per_class} components; the lexicographically first image id of each component"),
        "per_class": per_class,
        "n_images": len(entries),
        "n_tumor_images": sum(r.is_tumor for r in sample),
        "class_counts": dict(Counter(r.true_label for r in sample)),
        "n_components": len({e["phash_component_id"] for e in entries}),
        "sample_fingerprint": fp.digest(entries),
        "images": entries,
    }
    (out / "pilot_sample.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(entries).to_csv(out / "pilot_sample_ids.csv", index=False)
    return payload


def _bool(s):
    return s.astype(str).str.lower().isin({"true", "1"})


def _metric_summary(df, group_cols: list[str]):
    import pandas as pd

    rows = []
    for key, part in df.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        ok = part[part["status"] == "OK"]
        tumor_ok = ok[_bool(ok["is_tumor"])]
        rec = dict(zip(group_cols, key))
        rec.update({"n_images": int(len(part)), "n_ok": int(len(ok)), "n_rejected_or_failed": int(len(part) - len(ok)),
                    "n_localization": int(tumor_ok["dice"].notna().sum()) if "dice" in tumor_ok else 0,
                    "n_faithfulness": int(ok["insertion_auc"].notna().sum())})
        for c in LOCALIZATION:
            rec[f"{c}_mean"] = float(tumor_ok[c].mean()) if c in tumor_ok and tumor_ok[c].notna().any() else None
        for c in FAITHFULNESS:
            rec[f"{c}_mean"] = float(ok[c].mean()) if c in ok and ok[c].notna().any() else None
        rec["median_map_runtime_s"] = float(ok["runtime_s"].median()) if ok["runtime_s"].notna().any() else None
        rows.append(rec)
    return pd.DataFrame(rows)


def _dice_sweep(df, by_id: dict, maps_root: Path):
    """In-sample Dice/IoU at every grid threshold for the tumor images (descriptive; random baseline omitted)."""
    import pandas as pd

    from xai.metrics import localization_bundle
    from xai.runner import MAP_SIZE

    rows = []
    tumor_ok = df[(df["status"] == "OK") & _bool(df["is_tumor"]) & (df["method"] != "random_baseline")]
    masks = {}
    for (method,), part in tumor_ok.groupby(["method"]):
        per_t = {t: ([], []) for t in pc.THRESHOLD_GRID}
        for image_id in part["image_id"].astype(str):
            npy = maps_root / image_id / method / "normalized.npy"
            if not npy.is_file():
                continue
            heat = np.load(npy)
            if image_id not in masks:
                masks[image_id] = load_mask(by_id[image_id], size=(MAP_SIZE, MAP_SIZE))
            for t in pc.THRESHOLD_GRID:
                loc = localization_bundle(heat, masks[image_id], t, True)
                per_t[t][0].append(loc["dice"])
                per_t[t][1].append(loc["iou"])
        for t, (d, i) in per_t.items():
            rows.append({"method": method, "threshold": t, "n": len(d),
                         "dice_mean": float(np.mean(d)) if d else None, "iou_mean": float(np.mean(i)) if i else None})
    return pd.DataFrame(rows)


def _ig_completeness(df, maps_root: Path):
    import pandas as pd

    rows = []
    for image_id, status, detail in df.loc[df["method"] == "integrated_gradients",
                                           ["image_id", "status", "status_detail"]].itertuples(index=False):
        meta_path = maps_root / str(image_id) / "integrated_gradients" / "fingerprint.json"
        comp = {}
        if meta_path.is_file():
            comp = (json.loads(meta_path.read_text(encoding="utf-8")).get("extras") or {}).get("completeness") or {}
        rows.append({"image_id": image_id, "status": status, "detail": detail if status != "OK" else None,
                     **{k: comp.get(k) for k in ("abs_residual", "rel_residual", "score_difference", "tolerance",
                                                 "passed")}})
    return pd.DataFrame(rows)


def run_pilot(out: Path = pc.PILOT_OUT, per_class: int = 50, seed: int = 0, with_optional: bool = False,
              ctx=None, records=None, method_overrides: dict | None = None,
              random_repeats: int = pc.RANDOM_REPEATS) -> dict:
    import pandas as pd

    from xai.completeness import CompletenessError
    from xai.runner import _read_csv, evaluate_partition, frozen_method_configs
    from xai.v2 import integrity, methods_for_run

    out = pc.guard_output(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "PILOT_NOT_FOR_PAPER.txt").write_text(PILOT_LABEL + "\n" + __doc__, encoding="utf-8")
    if ctx is None:
        from xai.runner import load_context

        ctx = load_context(out)
    if records is None:
        records, _ = integrity("validation", out)
    sample = pilot_sample(records, per_class, seed)
    sample_info = _write_sample(out, sample, per_class, seed)
    methods = methods_for_run(with_optional)
    cfgs = frozen_method_configs(methods, method_overrides or {})
    thresholds = {m: PILOT_THRESHOLD for m in methods}
    threshold_fp = fp.digest({"pilot_fixed_development_threshold": PILOT_THRESHOLD})
    n_tumor = sum(r.is_tumor for r in sample)
    expected = {"n_images": len(sample), "n_tumor": n_tumor}
    t0 = time.time()
    gate = {"passed": True, "error": None}
    try:
        evaluate_partition(ctx, sample, methods, cfgs, thresholds, threshold_fp, out, PILOT_SPLIT, methods,
                           random_repeats, expected, stop_on_fatal=False, max_rejection_rate=pc.MAX_REJECTION_RATE)
    except CompletenessError as e:
        gate = {"passed": False, "error": str(e)}
    wall = time.time() - t0
    ids = {r.image_id for r in sample}
    df = _read_csv(out / f"{PILOT_SPLIT}_checkpoint.csv")
    df = df[df["image_id"].astype(str).isin(ids) & df["method"].isin(methods)].copy()
    df["ins_minus_del"] = df["insertion_auc"] - df["deletion_auc"]
    df.to_csv(out / "pilot_per_image.csv", index=False)
    maps_root = out / "maps" / PILOT_SPLIT
    by_id = {r.image_id: r for r in sample}
    rejections = df[df["status"] != "OK"][["image_id", "true_label", "method", "status", "status_detail"]]
    rejections.to_csv(out / "pilot_rejections.csv", index=False)
    overall = _metric_summary(df, ["method"])
    overall.to_csv(out / "pilot_method_summary.csv", index=False)
    _metric_summary(df, ["method", "true_label"]).to_csv(out / "pilot_method_summary_per_class.csv", index=False)
    _dice_sweep(df, by_id, maps_root).to_csv(out / "pilot_dice_threshold_sweep.csv", index=False)
    _ig_completeness(df, maps_root).to_csv(out / "pilot_ig_completeness.csv", index=False)
    image_df = _read_csv(out / f"{PILOT_SPLIT}_image_level.csv")
    image_df = image_df[image_df["image_id"].astype(str).isin(ids)]
    status_counts = {m: part["status"].value_counts().to_dict() for m, part in df.groupby("method")}
    report = json.loads((out / f"{PILOT_SPLIT}_completeness_report.json").read_text(encoding="utf-8"))
    summary = {
        "label": PILOT_LABEL,
        "use_in_paper": False,
        "partition": "validation",
        "seed": int(seed),
        "salt": sample_info["salt"],
        "sample_fingerprint": sample_info["sample_fingerprint"],
        "n_images": len(sample),
        "n_tumor_images_localization": n_tumor,
        "n_images_insertion_deletion": len(sample),
        "class_counts": sample_info["class_counts"],
        "methods": methods,
        "method_configs": cfgs,
        "settings_note": "method defaults, not validation-selected; fixed development threshold for Dice/IoU",
        "development_threshold": PILOT_THRESHOLD,
        "random_repeats": random_repeats,
        "completeness_gate": gate,
        "failed_gate_checks": [c["name"] for c in report.get("checks", []) if not c["passed"]],
        "status_counts": status_counts,
        "n_rejected_or_failed_rows": int(len(rejections)),
        "model_accuracy_on_sample": float(_bool(image_df["correct"]).mean()) if len(image_df) else None,
        "wall_time_s": wall,
        "files": ["pilot_sample.json", "pilot_sample_ids.csv", "pilot_per_image.csv", "pilot_rejections.csv",
                  "pilot_method_summary.csv", "pilot_method_summary_per_class.csv",
                  "pilot_dice_threshold_sweep.csv", "pilot_ig_completeness.csv",
                  f"{PILOT_SPLIT}_completeness_report.json"],
    }
    pc.archive_existing(out / "pilot_summary.json")
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return {"summary": summary, "per_image": df, "overall": overall, "rejections": rejections}
