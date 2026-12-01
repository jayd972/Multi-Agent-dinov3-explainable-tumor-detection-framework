"""v2 XAI paper pipeline: integrity -> validation selection -> freeze -> one gated test evaluation.

Every output goes to `artifacts/reviewer_experiments/xai_v2`; the legacy `xai_full` tree is read-only.
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

from xai import fingerprint as fp
from xai import paper_config as pc
from xai.integrity import PAPER_EXPECTED, build_partition_records, write_integrity_audit

SELECTION_STEPS = ("ig", "occlusion", "legrad", "thresholds")
IG = "integrated_gradients"


class FreezeError(RuntimeError):
    pass


def method_plan(with_optional: bool, ig_primary: bool = True) -> dict:
    """Required methods (gated by the rejection cap) and every evaluated method of a run."""
    required = [m for m in pc.REQUIRED_METHODS if ig_primary or m != IG]
    supplementary = ([] if ig_primary else [IG]) + (list(pc.OPTIONAL_METHODS) if with_optional else [])
    return {"required": required, "supplementary": supplementary, "evaluated": required + supplementary,
            "integrated_gradients_role": "primary" if ig_primary else "supplementary"}


def methods_for_run(with_optional: bool, ig_primary: bool = True) -> list[str]:
    return method_plan(with_optional, ig_primary)["evaluated"]


def _selected_plan(ctx, out: Path, with_optional: bool) -> dict:
    from xai.selection import ig_is_primary

    return method_plan(with_optional, ig_is_primary(ctx, pc.selection_dir(out)))


def integrity(partition: str, out: Path = pc.OUT_V2, verify_files: bool = True):
    out = pc.guard_output(out)
    records, audit = build_partition_records(partition, verify_files=verify_files)
    write_integrity_audit(records, audit, out / "integrity")
    print(json.dumps({k: audit[k] for k in ("partition", "n_images", "n_tumor_images",
                                              "n_tumor_images_with_verified_mask", "n_components")}), flush=True)
    return records, audit


def validate(out: Path = pc.OUT_V2, steps=SELECTION_STEPS, with_optional: bool = False,
             evaluate_partition: bool = False) -> dict:
    """All validation selections in dependency order (IG, occlusion, LeGrad, then thresholds)."""
    from xai import selection as sel
    from xai.runner import load_context

    out = pc.guard_output(out)
    if (out / pc.FROZEN_SETTINGS_FILE).exists():
        raise FreezeError(f"{out} has frozen settings; selections cannot be redone there. Use a new directory.")
    sel_dir = pc.selection_dir(out)
    ctx = load_context(out)
    records, _ = integrity("validation", out)
    done = {}
    if "ig" in steps:
        ig = sel.select_ig_steps(ctx, records, sel_dir)
        done["ig_steps"] = {**ig["selected"], "role": ig["ig_role"]}
    if "occlusion" in steps:
        done["occlusion"] = sel.select_occlusion(ctx, records, sel_dir)["selected"]
    if "legrad" in steps:
        done["legrad_layers"] = sel.select_legrad_layers(ctx, records, sel_dir)["selected"]
    if "thresholds" in steps:
        from xai.runner import frozen_method_configs

        methods = _selected_plan(ctx, out, with_optional)["evaluated"]
        overrides, upstream = sel.selected_method_overrides(ctx, sel_dir)
        cfgs = frozen_method_configs(methods, overrides)
        done["thresholds"] = sel.select_thresholds(ctx, records, sel_dir, methods, cfgs, upstream)["selected"]
    print(json.dumps({"selected": done}, indent=2, default=str), flush=True)
    if evaluate_partition:
        plan = _selected_plan(ctx, out, with_optional)
        done["validation_run"] = _gated_run(ctx, records, "validation", out, plan)["completeness"]["passed"]
    return done


def _gated_run(ctx, records, split: str, out: Path, plan: dict) -> dict:
    from xai.runner import evaluate_partition
    from xai.selection import frozen_run_settings
    from xai.summaries import write_summaries

    settings = frozen_run_settings(ctx, pc.selection_dir(out), plan["evaluated"])
    res = evaluate_partition(
        ctx, records, plan["evaluated"], settings["method_configs"], settings["thresholds"],
        settings["threshold_fingerprint"], out, split, plan["required"], pc.RANDOM_REPEATS,
        PAPER_EXPECTED.get(split), max_rejection_rate=pc.MAX_REJECTION_RATE,
    )
    summary = write_summaries(res["per_image"], res["image_level"], out, split, res["completeness"],
                              {**settings, "method_plan": plan}, ctx.info,
                              extra={"random_repeats": pc.RANDOM_REPEATS, "method_plan": plan,
                                     "max_rejection_rate": pc.MAX_REJECTION_RATE,
                                     "checkpoint_verification": {k: (ctx.verification or {}).get(k) for k in
                                                                 ("accuracy", "macro_f1", "n_images", "passed")}})
    return {**res, "summary": summary}


def _frozen_record(ctx, out: Path, plan: dict) -> dict:
    from xai.runner import _metric_protocol
    from xai.selection import frozen_run_settings
    from xai.stats import STATISTICS_PROTOCOL

    settings = frozen_run_settings(ctx, pc.selection_dir(out), plan["evaluated"])
    return {
        "methods": list(plan["evaluated"]),
        "method_plan": plan,
        "max_rejection_rate": pc.MAX_REJECTION_RATE,
        "method_configs": settings["method_configs"],
        "thresholds": settings["thresholds"],
        "threshold_fingerprint": settings["threshold_fingerprint"],
        "selection_files_sha256": settings["selection_files"],
        "checkpoint_sha256": ctx.checkpoint_sha256,
        "model_id": ctx.info.get("model_id"),
        "model_revision": ctx.info.get("model_revision"),
        "processor_settings_digest": fp.digest(ctx.processor_settings),
        "cohort_fingerprint": ctx.cohort_fingerprint,
        "code_source_sha256": ctx.code_version["source_sha256"],
        "metric_protocol": _metric_protocol(pc.RANDOM_REPEATS),
        "statistics": STATISTICS_PROTOCOL,
    }


def _make_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def freeze(out: Path = pc.OUT_V2, with_optional: bool = False, ctx=None) -> dict:
    """Write FROZEN_SETTINGS.json from the validation selections and mark every selection file read-only."""
    out = pc.guard_output(out)
    if ctx is None:
        from xai.runner import load_context

        ctx = load_context(out)
    rec = _frozen_record(ctx, out, _selected_plan(ctx, out, with_optional))
    path = out / pc.FROZEN_SETTINGS_FILE
    payload = {**rec, "frozen_digest": fp.digest(rec), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "code_version": ctx.code_version,
               "rule": "the test run refuses to start unless the recomputed settings match frozen_digest"}
    if path.exists():
        prev = json.loads(path.read_text(encoding="utf-8"))
        if prev.get("frozen_digest") == payload["frozen_digest"]:
            return prev
        raise FreezeError(f"{path} already freezes different settings; use a new directory")
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    sel_dir = pc.selection_dir(out)
    for name in pc.SELECTION_FILES.values():
        _make_read_only(sel_dir / name)
    _make_read_only(path)
    return payload


def check_frozen(ctx, out: Path, plan: dict) -> dict:
    path = Path(out) / pc.FROZEN_SETTINGS_FILE
    if not path.is_file():
        raise FreezeError(f"No {path}; run `python -m xai v2-freeze --out {out}` after validation selection")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    rec = _frozen_record(ctx, out, plan)
    if fp.digest(rec) != frozen.get("frozen_digest"):
        changed = sorted(k for k in rec if fp.digest(rec[k]) != fp.digest(frozen.get(k)))
        raise FreezeError(f"settings differ from {path}: {changed}")
    return frozen


def test(out: Path = pc.OUT_V2, with_optional: bool = False, ctx=None, records=None) -> dict:
    """The single test-set run: frozen settings must match and no completed test run may exist."""
    out = pc.guard_output(out)
    if (out / "test_summary.json").exists():
        raise FreezeError(f"{out} already holds a completed test evaluation; the test set is evaluated once")
    if not (out / pc.FROZEN_SETTINGS_FILE).is_file():
        raise FreezeError(f"No {out / pc.FROZEN_SETTINGS_FILE}; run v2-freeze after validation selection")
    if ctx is None:
        from xai.runner import load_context

        ctx = load_context(out)
    plan = _selected_plan(ctx, out, with_optional)
    frozen = check_frozen(ctx, out, plan)
    with open(out / "test_invocations.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            "frozen_digest": frozen["frozen_digest"]}) + "\n")
    if records is None:
        records, _ = integrity("test", out)
    return _gated_run(ctx, records, "test", out, plan)
