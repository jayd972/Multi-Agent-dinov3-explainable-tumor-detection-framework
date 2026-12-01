"""Completeness gate: a final run writes summary tables only after every check here passes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from xai.result import METHOD_FAILED, REJECTION_STATUSES

STATUS_OK = "OK"
# Metrics every OK row needs, and the extra ones a tumor row with a verified mask needs.
REQUIRED_ALL = ("deletion_auc", "insertion_auc")
REQUIRED_TUMOR = ("dice", "iou", "pointing_game", "mass_inside")
MAP_CHECK_COLUMNS = ("map_finite", "map_std")


class CompletenessError(RuntimeError):
    def __init__(self, report: dict, path: Path | None = None):
        failed = [c["name"] for c in report["checks"] if not c["passed"]]
        super().__init__(f"Completeness gate failed ({', '.join(failed)}); report: {path}")
        self.report = report


def _bool(series):
    return series.astype(str).str.lower().isin({"true", "1"})


def _check(name: str, passed: bool, **details) -> dict:
    return {"name": name, "passed": bool(passed), **details}


def evaluate_completeness(df, records, required_methods, failures=(), expected: dict | None = None,
                          max_rejection_rate: float = 0.0, evaluated_methods=None) -> dict:
    """`df`: per-image rows (one per image x method) with `status`; `records`: the verified cohort.

    Every evaluated method needs exactly one explicit row per image. Rejected maps keep their row and
    status; a required method fails the gate when its rejection rate exceeds `max_rejection_rate`.
    """
    evaluated_methods = list(dict.fromkeys(list(required_methods) + list(evaluated_methods or [])))
    expected_ids = {r.image_id for r in records}
    tumor_ids = {r.image_id for r in records if r.is_tumor}
    checks = []
    if expected:
        checks.append(_check(
            "expected_cohort_size",
            len(expected_ids) == expected["n_images"] and len(tumor_ids) == expected["n_tumor"],
            n_images=len(expected_ids), n_tumor=len(tumor_ids), expected=expected,
        ))
    masked = {r.image_id for r in records if r.is_tumor and r.mask_path and r.mask_sha256}
    checks.append(_check("all_tumor_images_have_verified_masks", masked == tumor_ids,
                         n_tumor=len(tumor_ids), n_with_mask=len(masked),
                         missing=sorted(tumor_ids - masked)[:20]))
    present = set(df["image_id"].astype(str)) if len(df) else set()
    checks.append(_check("all_images_present", present == expected_ids,
                         n_present=len(present), missing=sorted(expected_ids - present)[:20],
                         unexpected=sorted(present - expected_ids)[:20]))
    dup = df[df.duplicated(["image_id", "method"], keep=False)] if len(df) else df
    checks.append(_check("no_duplicate_image_method_rows", len(dup) == 0,
                         duplicates=dup[["image_id", "method"]].drop_duplicates().head(20).to_dict("records")
                         if len(dup) else []))
    per_method = {}
    for m in evaluated_methods:
        sub = df[df["method"] == m] if len(df) else df
        ids = set(sub["image_id"].astype(str)) if len(sub) else set()
        per_method[m] = {"rows": int(len(sub)), "unique_images": len(ids),
                         "missing": sorted(expected_ids - ids)[:20]}
    checks.append(_check(
        "every_evaluated_method_has_exactly_one_row_per_image",
        all(v["rows"] == len(expected_ids) and v["unique_images"] == len(expected_ids) for v in per_method.values()),
        per_method=per_method,
    ))
    status = df["status"].astype(str) if len(df) else df.get("status")
    failed = df[status == METHOD_FAILED] if len(df) else df
    checks.append(_check("no_method_failed", len(failed) == 0,
                         n=int(len(failed)), rows=failed[["image_id", "method"]].head(20).to_dict("records")
                         if len(failed) else []))
    known = {STATUS_OK, METHOD_FAILED, *REJECTION_STATUSES}
    unknown = df[~status.isin(known)] if len(df) else df
    checks.append(_check("every_status_is_known", len(unknown) == 0,
                         unknown=sorted(set(unknown["status"].astype(str)))[:20] if len(unknown) else []))
    rejected = df[status.isin(REJECTION_STATUSES)] if len(df) else df
    rej_counts = rejected.groupby(["method", "status"]).size().reset_index(name="n").to_dict("records") \
        if len(rejected) else []
    n_images = max(len(expected_ids), 1)
    rates = {}
    for m in evaluated_methods:
        n_rej = int((rejected["method"] == m).sum()) if len(rejected) else 0
        rates[m] = {"n_rejected": n_rej, "rejection_rate": n_rej / n_images, "required": m in required_methods,
                    "within_cap": n_rej / n_images <= max_rejection_rate}
    checks.append(_check(
        "rejection_rate_within_cap_for_required_methods",
        all(v["within_cap"] for m, v in rates.items() if v["required"]),
        max_rejection_rate=max_rejection_rate, per_method=rates, counts=rej_counts,
        rows=rejected[["image_id", "method", "status"]].head(100).to_dict("records") if len(rejected) else [],
    ))
    unexplained = rejected
    if len(rejected) and "status_detail" in rejected:
        detail = rejected["status_detail"]
        unexplained = rejected[detail.isna() | (detail.astype(str).str.strip() == "")]
    checks.append(_check("every_rejection_is_explicit", len(unexplained) == 0,
                         rows=unexplained[["image_id", "method"]].head(20).to_dict("records")
                         if len(unexplained) else []))
    ok = df[status == STATUS_OK] if len(df) else df
    bad_maps = []
    if len(ok):
        for col in MAP_CHECK_COLUMNS:
            if col not in ok:
                bad_maps.append({"missing_column": col})
        if not bad_maps:
            fin = _bool(ok["map_finite"])
            std = ok["map_std"].astype(float)
            bad = ok[~fin | ~np.isfinite(std) | (std < 1e-12)]
            bad_maps = bad[["image_id", "method"]].head(20).to_dict("records")
    checks.append(_check("ok_rows_have_finite_nonconstant_maps", not bad_maps, rows=bad_maps))
    missing_metric = []
    if len(ok):
        tumor = ok["image_id"].astype(str).isin(tumor_ids)
        for cols, sel in ((REQUIRED_ALL, np.ones(len(ok), bool)), (REQUIRED_TUMOR, tumor.to_numpy())):
            for c in cols:
                if c not in ok:
                    missing_metric.append({"metric": c, "n": int(sel.sum())})
                    continue
                vals = ok.loc[sel, c].astype(float).to_numpy()
                n_bad = int((~np.isfinite(vals)).sum())
                if n_bad:
                    missing_metric.append({"metric": c, "n": n_bad})
    checks.append(_check("no_missing_or_nonfinite_required_metric", not missing_metric, problems=missing_metric))
    failures = list(failures)
    checks.append(_check("no_image_skipped_after_failure", not failures, n=len(failures), failures=failures[:20]))
    return {
        "passed": all(c["passed"] for c in checks),
        "n_expected_images": len(expected_ids),
        "n_expected_tumor_images": len(tumor_ids),
        "required_methods": list(required_methods),
        "evaluated_methods": evaluated_methods,
        "max_rejection_rate": max_rejection_rate,
        "checks": checks,
        "policy": (
            "Rejected maps (constant, non-finite, empty, no positive support, IG completeness) keep their row with "
            "an explicit status and reason and are never scored; a required method fails the gate when it rejects "
            f"more than {max_rejection_rate:.0%} of the images. Grad-CAM zero gradients stop the run immediately."
        ),
    }


def write_and_enforce(report: dict, path: Path) -> dict:
    from xai.paper_config import archive_existing

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    archive_existing(path)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if not report["passed"]:
        raise CompletenessError(report, path)
    return report
