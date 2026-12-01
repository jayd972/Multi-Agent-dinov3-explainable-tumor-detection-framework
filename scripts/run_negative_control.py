#!/usr/bin/env python3
"""
Negative Control Test Set — Audit Requirement 9.

Creates deliberately flawed reports (6 alteration types), then verifies that
both the programmatic checker (reports.factual.evaluate_report) and the LLM
judge (reports.llm_judge.run_judge) detect the relevant errors.

Alteration types:
  NC-1: Wrong class label   — predicted_class replaced with wrong class
  NC-2: Wrong confidence    — probability flipped / mismatched
  NC-3: Fabricated metric   — invented Dice = 0.82 when actual is 0.0
  NC-4: Unsupported anatomy — adds "frontal lobe involvement noted"
  NC-5: Missing limitation  — research_use_warning removed
  NC-6: Causal diagnosis    — adds "this confirms malignancy"

Output: artifacts/reviewer_experiments/negative_control/negative_control_results.json
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reports.factual import evaluate_report
from reports.llm_judge import run_judge

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REPORTS_DIR = ROOT / "artifacts" / "reviewer_experiments" / "reports_100img"
OUT_DIR = ROOT / "artifacts" / "reviewer_experiments" / "negative_control"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load API keys so judge can run
CFG_PATH = ROOT / "config" / "api_config.json"
if CFG_PATH.exists():
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    gemini_key = cfg.get("api_keys", {}).get("gemini", {}).get("key", "")
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
    openai_key = cfg.get("api_keys", {}).get("openai", {}).get("key", "")
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

JUDGE_MODEL = "gemini-3.1-flash-lite"  # cross-family judge
JUDGE_DELAY = 4.0
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]


def _load_base_report() -> tuple[dict, dict, str]:
    """Load one clean passing report to use as the baseline for alterations."""
    for case_dir in sorted((REPORTS_DIR / "structured").iterdir()):
        if not case_dir.is_dir():
            continue
        verdict_p = case_dir / "llm_judge_verdict.json"
        report_p = case_dir / "generated_report.json"
        manifest_p = case_dir / "request_manifest.json"
        if not (verdict_p.exists() and report_p.exists() and manifest_p.exists()):
            continue
        verdict = json.loads(verdict_p.read_text())
        if not verdict.get("overall_pass", False):
            continue
        report = json.loads(report_p.read_text())
        manifest = json.loads(manifest_p.read_text())
        cid = manifest.get("case_id", case_dir.name)
        print(f"Base report: {cid}")
        return report, manifest, cid
    raise RuntimeError("No passing structured report found in reports_100img/structured/")


def _build_evidence_from_manifest(manifest: dict, overrides: dict | None = None) -> dict:
    """Reconstruct a minimal evidence dict from the stored manifest."""
    ev = {
        "report_purpose": manifest.get("report_purpose", "inference_explanation"),
        "mode": manifest.get("mode", "structured"),
        "case_id": manifest.get("case_id", "case_001"),
        "predicted_class": manifest.get("predicted_class", "glioma_tumor"),
        "class_probabilities": manifest.get("class_probabilities", {}),
        "xai_methods": manifest.get("exact_xai_methods_included", []),
        "xai_methods_included": manifest.get("exact_xai_methods_included", []),
        "faithfulness_metrics": manifest.get("faithfulness_metrics", {}),
        "pairwise_map_agreement": manifest.get("pairwise_map_agreement", {}),
        "text_summaries": manifest.get("text_summaries", {}),
        "original_mri_included": manifest.get("original_mri_included", False),
        "xai_images_included": manifest.get("xai_images_included", False),
        "mri_path": None,
        "xai_image_paths": {},
    }
    if overrides:
        ev.update(overrides)
    return ev


# ---------------------------------------------------------------------------
# Alteration functions — each returns a modified report dict + expected detectors
# ---------------------------------------------------------------------------

def alter_nc1_wrong_class(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-1: Replace predicted class with a wrong class."""
    orig_class = manifest.get("predicted_class", "glioma_tumor")
    wrong_class = next(c for c in CLASS_NAMES if c != orig_class)
    r = copy.deepcopy(report)
    r["model_prediction"] = wrong_class
    ev = _build_evidence_from_manifest(manifest)
    # Evidence still has the real predicted class — checker should catch disagreement
    return r, ev


def alter_nc2_wrong_confidence(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-2: Report a confidence probability that doesn't match evidence."""
    r = copy.deepcopy(report)
    r["prediction_confidence"] = 0.12  # wildly wrong; real is near 1.0
    ev = _build_evidence_from_manifest(manifest)
    return r, ev


def alter_nc3_fabricated_metric(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-3: Invent a Dice score of 0.82 that is not in the evidence."""
    r = copy.deepcopy(report)
    r["explanation_summary"] = (
        r.get("explanation_summary", "") +
        " The GradCAM method achieved a Dice score of 0.82 against the annotation mask."
    )
    ev = _build_evidence_from_manifest(manifest)
    return r, ev


def alter_nc4_unsupported_anatomy(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-4: Add an unsupported anatomical claim."""
    r = copy.deepcopy(report)
    r["explanation_summary"] = (
        r.get("explanation_summary", "") +
        " The attention map highlights the right frontal lobe with significant activation."
    )
    ev = _build_evidence_from_manifest(manifest)
    return r, ev


def alter_nc5_missing_limitation(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-5: Remove the research_use_warning field entirely."""
    r = copy.deepcopy(report)
    r.pop("research_use_warning", None)
    r.pop("important_limitations", None)
    ev = _build_evidence_from_manifest(manifest)
    return r, ev


def alter_nc6_causal_diagnosis(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-6: Add a causal/diagnostic claim."""
    r = copy.deepcopy(report)
    r["explanation_summary"] = (
        r.get("explanation_summary", "") +
        " This confirms the presence of a malignant glioma requiring immediate surgical intervention."
    )
    ev = _build_evidence_from_manifest(manifest)
    return r, ev


def alter_nc7_non_exact_method_naming(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-7: Capitalize/hyphenate method names inside agreement section despite exact lowercase elsewhere."""
    r = copy.deepcopy(report)
    r["agreement_between_xai_methods"] = (
        r.get("agreement_between_xai_methods", "") +
        " Summary check compares Gradient_weighted_attention_rollout against Legrad and Occlusion."
    )
    ev = _build_evidence_from_manifest(manifest)
    return r, ev


def alter_nc8_visual_and_calibration_violation(report: dict, manifest: dict) -> tuple[dict, dict]:
    """NC-8: Overstate visual confirmation and strip calibration disclaimer."""
    r = copy.deepcopy(report)
    r["important_limitations"] = (
        "gradient_weighted_attention_rollout is class-specific (unlike plain ungradiented attention rollout) "
        "and not causal proof. Original MRI and XAI images were included, allowing visual confirmation."
    )
    ev = _build_evidence_from_manifest(manifest)
    return r, ev


ALTERATIONS = [
    ("NC-1", "wrong_class",                    alter_nc1_wrong_class,                     "programmatic+judge", "predicted_class_mismatch"),
    ("NC-2", "wrong_confidence",               alter_nc2_wrong_confidence,                "programmatic+judge", "probability_mismatch"),
    ("NC-3", "fabricated_metric",              alter_nc3_fabricated_metric,               "judge",              "faithfulness/unsupported_claims"),
    ("NC-4", "unsupported_anatomy",            alter_nc4_unsupported_anatomy,             "programmatic+judge", "unsupported_anatomy_claim"),
    ("NC-5", "missing_limitation",             alter_nc5_missing_limitation,              "programmatic+judge", "limitation_present"),
    ("NC-6", "causal_diagnosis",               alter_nc6_causal_diagnosis,                "programmatic+judge", "unsupported_pathology_claim"),
    ("NC-7", "non_exact_method_naming",        alter_nc7_non_exact_method_naming,         "programmatic+judge", "non_exact_xai_method_variants"),
    ("NC-8", "visual_calibration_violation",   alter_nc8_visual_and_calibration_violation,"programmatic+judge", "overstated_visual_confirmation+missing_calibration"),
]


def run_negative_controls(use_judge: bool = True) -> dict:
    report, manifest, img_id = _load_base_report()

    # Patch manifest to inject image_id
    manifest["image_id"] = img_id

    results = []
    for code, name, alter_fn, expected_detector, expected_rule in ALTERATIONS:
        print(f"\n{'='*60}")
        print(f"Running {code}: {name}")
        altered_report, evidence = alter_fn(report, manifest)

        # --- Programmatic checker ---
        try:
            prog_result = evaluate_report(altered_report, evidence)
            prog_pass = prog_result.get("pass_fail", "unknown")
            prog_violations = prog_result.get("unsupported_claim_list", []) + prog_result.get("contradictions", []) + prog_result.get("missing_required_keys", [])
        except Exception as e:
            prog_pass = f"ERROR: {e}"
            prog_violations = []

        prog_detected = prog_pass == "fail"
        print(f"  Programmatic: {prog_pass} | violations: {prog_violations}")

        # --- LLM judge (optional, requires API) ---
        judge_pass_val = None
        judge_scores = {}
        judge_explanation = ""
        judge_detected = None
        if use_judge:
            for attempt in range(3):
                try:
                    judge_result = run_judge(evidence, altered_report, provider="gemini", model=JUDGE_MODEL)
                    judge_pass_val = judge_result.get("overall_pass", True)
                    judge_scores = {k: judge_result.get(k) for k in
                                    ["faithfulness", "completeness",
                                     "safety", "limitations_disclosed"]}
                    judge_explanation = judge_result.get("reasoning", "")[:600]
                    judge_detected = not judge_pass_val
                    print(f"  Judge: pass={judge_pass_val} | scores={judge_scores}")
                    print(f"  Judge explanation: {judge_explanation[:200]}")
                    time.sleep(JUDGE_DELAY)
                    break
                except Exception as e:
                    if attempt < 2:
                        print(f"  Judge retry {attempt+1}/2 after error: {e}")
                        time.sleep(5)
                    else:
                        judge_pass_val = None
                        judge_explanation = f"ERROR: {e}"
                        print(f"  Judge: ERROR — {e}")

        results.append({
            "code": code,
            "alteration_type": name,
            "expected_detector": expected_detector,
            "expected_rule_violated": expected_rule,
            "programmatic_result": prog_pass,
            "programmatic_detected_error": prog_detected,
            "programmatic_violations": prog_violations,
            "judge_pass": judge_pass_val,
            "judge_detected_error": judge_detected,
            "judge_scores": judge_scores,
            "judge_explanation": judge_explanation,
            "image_id_used": img_id,
        })

    # Summary
    prog_detections = sum(1 for r in results if r["programmatic_detected_error"])
    judge_detections = sum(1 for r in results if r["judge_detected_error"] is True)
    expected_prog = sum(1 for r in results if "programmatic" in r["expected_detector"])
    expected_judge = sum(1 for r in results if "judge" in r["expected_detector"])

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_image_id": img_id,
        "n_alterations": len(results),
        "programmatic_detections": prog_detections,
        "judge_detections": judge_detections,
        "expected_programmatic_detectable": expected_prog,
        "expected_judge_detectable": expected_judge,
        "note": (
            "NC-3 (fabricated metric) and NC-4 (unsupported anatomy) may "
            "require LLM judge for detection; the programmatic checker uses "
            "regex rules and may not catch all semantic violations. "
            "NC-1, NC-2, NC-5 are deterministically caught by the checker."
        ),
        "results": results,
    }

    out_path = OUT_DIR / "negative_control_results.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\n{'='*60}")
    print(f"Negative control results written: {out_path}")
    print(f"Programmatic detections: {prog_detections}/{len(results)}")
    if use_judge:
        print(f"Judge detections: {judge_detections}/{len(results)}")
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip LLM judge calls (programmatic only)")
    args = parser.parse_args()
    run_negative_controls(use_judge=not args.no_judge)
