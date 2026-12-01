"""Summary tables for a v2 run. Called only after the completeness gate has passed."""

from __future__ import annotations

import json
from pathlib import Path

from xai.methods import METHOD_LABELS, method_role
from xai.stats import (
    BOOT_SEED,
    CI_METRICS,
    IMAGE_LEVEL_METRICS,
    LOCALIZATION_METRICS,
    PERM_SEED,
    STATISTICS_PROTOCOL,
    image_level_ci_table,
    method_ci_table,
    paired_comparisons,
)

DESCRIPTIVE = ["pointing_game_minus_chance", "binarized_area_fraction"]


def _bool(series):
    return series.astype(str).str.lower().isin({"true", "1"})


def write_summaries(df, image_df, out_root: Path, split: str, completeness: dict, settings: dict, info: dict,
                    extra: dict | None = None) -> dict:
    import pandas as pd

    from xai.figures import write_latex_table
    from xai.paper_config import guard_output
    from xai.repro import write_run_manifest

    if not completeness.get("passed"):
        raise RuntimeError("summaries require a passing completeness report")
    out_root = guard_output(out_root)
    df = df.copy()
    for col in ("correct", "is_tumor", "mask_available"):
        df[col] = _bool(df[col])
    image_df = image_df.copy()
    for col in ("correct", "is_tumor", "mask_available"):
        image_df[col] = _bool(image_df[col])
    methods = list(dict.fromkeys(df["method"]))
    plan = settings.get("method_plan") or {}
    role = {**{m: method_role(m) for m in methods}, **{m: "supplementary" for m in plan.get("supplementary", [])}}
    all_rows = df
    df = df[df["status"] == "OK"].copy()
    cols = CI_METRICS + DESCRIPTIVE
    overall_rows = []
    for method, sub_all in all_rows.groupby("method", sort=False):
        sub = df[df["method"] == method]
        for subset, part in (("all", sub), ("correct_tumor", sub[sub["correct"] & sub["is_tumor"]]),
                             ("incorrect_tumor", sub[~sub["correct"] & sub["is_tumor"]])):
            rec = {"method": method, "label": METHOD_LABELS.get(method, method), "role": role[method],
                   "subset": subset, "n_valid_maps": int(len(part)),
                   "n_rejected_maps_all_images": int((sub_all["status"] != "OK").sum()),
                   "n_tumor_valid_maps": int((part["is_tumor"] & part["mask_available"]).sum())}
            for c in cols:
                vals = part.loc[part["is_tumor"] & part["mask_available"], c] if c in LOCALIZATION_METRICS or \
                    c == "pointing_game_minus_chance" else part[c]
                rec[f"{c}_mean"] = float(vals.mean()) if c in part and vals.notna().any() else None
            overall_rows.append(rec)
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(out_root / f"{split}_overall.csv", index=False)
    class_rows = []
    for (method, lab), part in df.groupby(["method", "true_label"], sort=False):
        n_all = int(((all_rows["method"] == method) & (all_rows["true_label"] == lab)).sum())
        rec = {"method": method, "role": role[method], "true_label": lab, "n_valid_maps": int(len(part)),
               "n_rejected_maps": n_all - int(len(part))}
        for c in cols:
            rec[f"{c}_mean"] = float(part[c].mean()) if c in part and part[c].notna().any() else None
        class_rows.append(rec)
    by_class = pd.DataFrame(class_rows)
    by_class.to_csv(out_root / f"{split}_per_class.csv", index=False)
    method_ci_table(df).to_csv(out_root / f"{split}_method_ci.csv", index=False)
    method_ci_table(df, group_col="true_label").to_csv(out_root / f"{split}_per_class_ci.csv", index=False)
    paired = paired_comparisons(df, methods=methods, split=split, complete_case=True)
    paired.to_csv(out_root / f"{split}_paired_tests.csv", index=False)
    rejections = all_rows[all_rows["status"] != "OK"]
    rejections[["image_id", "true_label", "method", "status", "status_detail"]].to_csv(
        out_root / f"{split}_rejected_maps.csv", index=False)
    image_level_ci_table(image_df).to_csv(out_root / f"{split}_image_level_ci.csv", index=False)
    write_latex_table(overall, out_root / f"{split}_overall.tex",
                      caption=f"XAI metrics on {split} (configurations and thresholds frozen on validation).",
                      label=f"tab:xai-v2-{split}")
    write_latex_table(by_class, out_root / f"{split}_per_class.tex",
                      caption=f"Per-class XAI metrics on {split}.", label=f"tab:xai-v2-{split}-per-class")
    extra = dict(extra or {})
    summary = {
        "split": split,
        "n_images": int(all_rows["image_id"].nunique()),
        "n_tumor_images_with_mask": int(image_df["mask_available"].sum()),
        "n_phash_components": int(all_rows["phash_component_id"].nunique()),
        "methods": methods,
        "method_roles": role,
        "rejected_maps": {m: int((all_rows[all_rows["method"] == m]["status"] != "OK").sum()) for m in methods},
        "rejected_maps_file": f"{split}_rejected_maps.csv",
        "method_configs": settings["method_configs"],
        "thresholds": settings["thresholds"],
        "selection_files_sha256": settings.get("selection_files"),
        "thresholds_selected_on": "validation tumor masks only; test masks never used for any choice",
        "image_level_metrics": IMAGE_LEVEL_METRICS,
        "statistics": {**STATISTICS_PROTOCOL, "paired_methods": methods},
        "completeness_report": f"{split}_completeness_report.json",
        "checkpoint": {k: info.get(k) for k in ("checkpoint_path", "checkpoint_sha256", "model_id", "model_revision")},
        **extra,
    }
    summary["run_manifest"] = write_run_manifest(
        out_root, info,
        seeds={"random_baseline": f"0..{int(extra.get('random_repeats', 1)) - 1} per image", "bootstrap": BOOT_SEED,
               "permutation": PERM_SEED, "cohort_split": 42},
        eval_config={"split": split, "thresholds": settings["thresholds"],
                     "method_configs": settings["method_configs"]},
        name=f"{split}_run_manifest.json",
    )
    (out_root / f"{split}_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
