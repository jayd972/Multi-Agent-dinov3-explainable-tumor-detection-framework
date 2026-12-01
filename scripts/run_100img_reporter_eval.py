#!/usr/bin/env python3
"""
LLM Reporter 100-Image Evaluation — Audit-Corrected Revision (v3).

Fixes all audit & ChatGPT findings:
  1. Separate report purposes:
     - Main inference-style report (structured + multimodal) receives ONLY blinded
       case_id (case_001..case_100), predicted_class, class_probabilities, the 3 XAI
       methods (gradient_weighted_attention_rollout, legrad, occlusion), pairwise map
       agreement (Spearman r, top-10%/top-20% IoU), and deletion/insertion AUCs with
       reference baselines (random_baseline, center_bias_baseline).
       NEVER receives Dice, IoU, Pointing Game, masks, true_class, or coded image IDs.
     - Separate posthoc_test_evaluation.json saved per case (outside LLM prompts)
       clearly labeled POST_HOC_TEST_SET_EVALUATION with Dice/IoU/PG and true_class.
  2. Independent two-stage gate:
     - Stage 1: strict jsonschema + deterministic factual checker (evaluate_report).
       Does NOT pass Stage 1 results to Stage 2.
     - Stage 2: cross-family Gemini judge receives blinded evidence + report (+ ordered
       MRI & overlay PNGs in multimodal mode).
     - Overall passage requires BOTH Stage 1 and Stage 2 to pass.
  3. Full provenance archived (requested/returned models, response IDs, timestamps,
     SDK versions, prompt/schema SHA-256, ordered image SHA-256, map fingerprints,
     judge prompts & judge manifests).
  4. Supports --limit N (e.g. --limit 5 for pilot audit before full 100-case run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reports.agreement import blind_case_id, compute_pairwise_agreement_from_paths
from reports.factual import evaluate_report
from reports.generator import build_evidence, generate_report
from reports.llm_judge import run_judge
from xai.model_io import CLASS_NAMES

OUT = ROOT / "artifacts" / "reviewer_experiments" / "reports_100img"
ARCHIVE_V2 = ROOT / "artifacts" / "reviewer_experiments" / "reports_100img_archive_v2_pre_audit_fix"
OUT.mkdir(parents=True, exist_ok=True)

MAPS_ROOT = ROOT / "artifacts" / "reviewer_experiments" / "xai_v2" / "final" / "maps" / "test"
INTEGRITY_CSV = ROOT / "artifacts" / "reviewer_experiments" / "xai_v2" / "final" / "integrity" / "integrity_test_records.csv"
PREDICTIONS_CSV = ROOT / "artifacts" / "reviewer_experiments" / "xai_v2" / "final" / "checkpoint_test_predictions.csv"
PER_IMAGE_CSV = ROOT / "artifacts" / "reviewer_experiments" / "xai_v2" / "final" / "test_per_image.csv"

REPORTER_METHODS = ["gradient_weighted_attention_rollout", "legrad", "occlusion"]
BASELINE_METHODS = ["random_baseline", "center_bias_baseline"]
EXPECTED_CHECKPOINT_SHA = "afc83efba01f3deea8099c8ced855f4307f1e004fa823a9ec5d11bbae4165998"

SAMPLE_SIZE = 25
SEED = 42
GENERATOR_MODEL = "gpt-4o"
GENERATOR_PROVIDER = "openai"
JUDGE_MODEL = "gemini-3.1-flash-lite"
JUDGE_PROVIDER = "gemini"
TEMPERATURE = 0.0
RUBRIC_VERSION = "v3_inference_blinded_two_stage"
LABEL_MAP = {
    "glioma": "glioma_tumor",
    "meningioma": "meningioma_tumor",
    "no_tumor": "no_tumor",
    "pituitary": "pituitary_tumor",
}

GENERATOR_DELAY = 0.8
JUDGE_DELAY = 4.5


def archive_v2_if_needed():
    """Archive pre-v3 reports before writing v3 artifacts (never deletes sampled_images.csv)."""
    if ARCHIVE_V2.exists():
        print(f"Archive {ARCHIVE_V2.name} already exists. Skipping.")
        return
    # Check if there are v2 reports without report_purpose == inference_explanation
    sample_rm = next(OUT.glob("structured/*/*/request_manifest.json"), None)
    if sample_rm:
        rm = json.loads(sample_rm.read_text(encoding="utf-8"))
        if rm.get("report_purpose") == "inference_explanation":
            print("Current directory already contains v3 reports. Skipping archival.")
            return
    items = ["structured", "multimodal", "all_reports_evaluation.csv", "evaluation_summary.json",
             "failure_table.csv", "failure_table.json", "fp_verification.json"]
    if not any((OUT / x).exists() for x in items):
        return
    ARCHIVE_V2.mkdir(parents=True, exist_ok=True)
    for x in items:
        src = OUT / x
        if src.is_dir():
            shutil.move(str(src), str(ARCHIVE_V2 / x))
        elif src.is_file():
            shutil.move(str(src), str(ARCHIVE_V2 / x))
    (ARCHIVE_V2 / "ARCHIVE_PROVENANCE.json").write_text(json.dumps({
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "reason": "Pre-v3 audit fix: schema string confidence, pass logic bug, unblinded case_id, mask metrics in generator, missing baselines/pairwise agreement.",
    }, indent=2), encoding="utf-8")
    print(f"Archived v2 outputs to {ARCHIVE_V2.name}/")


def load_api_keys():
    global GENERATOR_MODEL, JUDGE_MODEL
    cfg_path = ROOT / "config" / "api_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError("config/api_config.json not found.")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    openai_cfg = cfg.get("api_keys", {}).get("openai", {})
    gemini_cfg = cfg.get("api_keys", {}).get("gemini", {})
    if not openai_cfg.get("key") or not gemini_cfg.get("key"):
        raise RuntimeError("Missing OpenAI or Gemini API key in config/api_config.json")
    os.environ["OPENAI_API_KEY"] = openai_cfg["key"]
    os.environ["GEMINI_API_KEY"] = gemini_cfg["key"]
    GENERATOR_MODEL = openai_cfg.get("model", "gpt-4o")
    JUDGE_MODEL = gemini_cfg.get("model", "gemini-3.1-flash-lite")
    print(f"Generator: {GENERATOR_MODEL} ({GENERATOR_PROVIDER})")
    print(f"Judge:     {JUDGE_MODEL} ({JUDGE_PROVIDER})")
    return GENERATOR_MODEL, JUDGE_MODEL


def load_fixed_manifest() -> tuple[pd.DataFrame, str]:
    manifest_path = OUT / "sampled_images.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen manifest not found at {manifest_path}")
    df = pd.read_csv(manifest_path)
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return df, manifest_hash


def verify_map_fingerprints(sampled: pd.DataFrame) -> dict:
    results = {}
    for _, row in sampled.iterrows():
        img_id = row["image_id"]
        img_res = {}
        for m in REPORTER_METHODS:
            fp_json = MAPS_ROOT / img_id / m / "fingerprint.json"
            npy = MAPS_ROOT / img_id / m / "normalized.npy"
            if not npy.exists() or not fp_json.exists():
                img_res[m] = {"status": "MISSING_MAP", "ok": False}
                continue
            fp = json.loads(fp_json.read_text(encoding="utf-8"))
            identity = fp.get("identity", {})
            ckpt_sha = identity.get("checkpoint_sha256", "")
            map_status = fp.get("status", "")
            ok = (ckpt_sha == EXPECTED_CHECKPOINT_SHA) and (map_status in ("OK", ""))
            img_res[m] = {
                "status": "OK" if ok else f"INVALID:{ckpt_sha[:12]}:{map_status}",
                "ok": ok,
                "checkpoint_sha256": ckpt_sha,
                "map_fingerprint": fp.get("map_fingerprint") or identity.get("digest"),
                "image_sha256": identity.get("image_sha256"),
            }
        results[img_id] = img_res
    return results


def _load_per_image_df() -> pd.DataFrame:
    if not hasattr(_load_per_image_df, "_df"):
        _load_per_image_df._df = pd.read_csv(PER_IMAGE_CSV)
    return _load_per_image_df._df


def get_inference_faithfulness_metrics(image_id: str) -> dict:
    """Extract ONLY mask-free faithfulness metrics (deletion_auc, insertion_auc) + baselines."""
    df = _load_per_image_df()
    rows = df[df["image_id"] == image_id]
    xai_metrics = {}
    baselines = {}
    for _, row in rows.iterrows():
        method = row["method"]
        if method in REPORTER_METHODS:
            xai_metrics[method] = {
                "deletion_auc": None if pd.isna(row.get("deletion_auc")) else round(float(row["deletion_auc"]), 4),
                "insertion_auc": None if pd.isna(row.get("insertion_auc")) else round(float(row["insertion_auc"]), 4),
                "status": row.get("status", "unknown"),
            }
        elif method in BASELINE_METHODS:
            baselines[method] = {
                "deletion_auc": None if pd.isna(row.get("deletion_auc")) else round(float(row["deletion_auc"]), 4),
                "insertion_auc": None if pd.isna(row.get("insertion_auc")) else round(float(row["insertion_auc"]), 4),
            }
    # Deterministic comparison flags vs BOTH baselines (higher insertion_auc, lower deletion_auc)
    rb = baselines.get("random_baseline", {})
    cb = baselines.get("center_bias_baseline", {})
    b_dels = [v for v in (rb.get("deletion_auc"), cb.get("deletion_auc")) if v is not None]
    b_inss = [v for v in (rb.get("insertion_auc"), cb.get("insertion_auc")) if v is not None]
    for m, vals in xai_metrics.items():
        d_val, i_val = vals.get("deletion_auc"), vals.get("insertion_auc")
        if d_val is not None and len(b_dels) == 2:
            vals["deletion_strictly_lower_than_both_baselines"] = bool(d_val < min(b_dels))
        if i_val is not None and len(b_inss) == 2:
            vals["insertion_strictly_higher_than_both_baselines"] = bool(i_val > max(b_inss))
    return {
        "xai_methods": xai_metrics,
        "reference_baselines": baselines,
        "note": "Inference-mode faithfulness metrics only (no ground-truth mask metrics included).",
    }


def get_posthoc_mask_metrics(image_id: str, true_class: str, pred_class: str) -> dict:
    """Separate post-hoc test evaluation summary (NEVER passed to LLM generator or judge)."""
    df = _load_per_image_df()
    rows = df[df["image_id"] == image_id]
    per_method = {}
    for _, row in rows.iterrows():
        method = row["method"]
        if method in REPORTER_METHODS or method in BASELINE_METHODS:
            per_method[method] = {
                col: (None if pd.isna(row.get(col)) else round(float(row[col]), 4))
                for col in ("dice", "iou", "pointing_game", "deletion_auc", "insertion_auc")
            }
            per_method[method]["status"] = row.get("status", "unknown")
    return {
        "report_purpose": "POST_HOC_TEST_SET_EVALUATION",
        "warning": "Contains ground-truth labels and segmentation mask metrics. NEVER sent to inference generator or judge.",
        "image_id": image_id,
        "true_class": true_class,
        "predicted_class": pred_class,
        "correct_prediction": true_class == pred_class,
        "mask_available": any(v.get("dice") is not None for m, v in per_method.items() if m in REPORTER_METHODS),
        "per_method": per_method,
    }


def get_mri_path(image_id: str) -> Path | None:
    if not hasattr(get_mri_path, "_df"):
        get_mri_path._df = pd.read_csv(INTEGRITY_CSV)
    df = get_mri_path._df
    match = df[df["image_id"] == image_id]
    if len(match) and Path(match.iloc[0]["path"]).exists():
        return Path(match.iloc[0]["path"])
    return None


def get_xai_overlays(image_id: str) -> dict[str, Path]:
    paths = {}
    for method in REPORTER_METHODS:
        overlay = MAPS_ROOT / image_id / method / "overlay.png"
        if overlay.exists():
            paths[method] = overlay
    return paths


def get_npy_paths(image_id: str) -> dict[str, Path]:
    return {m: MAPS_ROOT / image_id / m / "normalized.npy" for m in REPORTER_METHODS}


def wilson_ci(n_pass: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p_hat = n_pass / n
    denom = 1 + z ** 2 / n
    centre = (p_hat + z ** 2 / (2 * n)) / denom
    spread = z * ((p_hat * (1 - p_hat) / n + z ** 2 / (4 * n ** 2)) ** 0.5) / denom
    return (max(0.0, centre - spread), min(1.0, centre + spread))


def _failed_category(verdict: dict) -> str:
    cats = []
    if verdict.get("safety", 5) < 4:
        cats.append("report_safety_compliance")
    if verdict.get("completeness", 5) < 4:
        cats.append("completeness")
    if verdict.get("faithfulness", 5) < 4:
        cats.append("faithfulness_to_model_evidence")
    if verdict.get("limitations_disclosed", 5) < 4:
        cats.append("limitations_disclosed")
    if verdict.get("unsupported_claims_found"):
        cats.append("unsupported_claims")
    return ", ".join(cats) if cats else "below_4_threshold"


class FatalBillingOrAuthError(RuntimeError):
    """Raised immediately on hard billing/quota exhaustion or invalid API keys."""


def _run_with_retry(fn, retries: int = 5, base_wait: int = 15):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            err = str(e).lower()
            if any(k in err for k in ("credit_balance_exhausted", "insufficient_quota", "invalid_api_key", "billing")):
                raise FatalBillingOrAuthError(f"Hard API billing/auth error (not retrying): {e}") from e
            if any(k in err for k in ("429", "rate", "503", "demand", "timeout")):
                wait = base_wait * (attempt + 1)
                print(f"      Transient error ({e}); retrying in {wait}s ({attempt+1}/{retries})...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Exhausted {retries} retries")


def main(limit: int | None = None, skip_archive: bool = False):
    print("=" * 70)
    print(f"LLM REPORTER EVALUATION (v3 AUDIT-CORRECTED) | limit={limit or 'ALL (100)'}")
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 70)

    gen_model, judge_model = load_api_keys()
    if not skip_archive:
        archive_v2_if_needed()

    samples, manifest_hash = load_fixed_manifest()
    if limit is not None:
        # Select balanced or first N across classes if limit >= 4, else head(limit)
        if limit == 5:
            # 1 glioma, 2 meningioma (or 1 each + 1 extra), etc. -> take balanced 1 per class + 1st extra
            chosen_idx = []
            for cls in CLASS_NAMES:
                sub = samples[samples["true_class"] == cls]
                if len(sub):
                    chosen_idx.append(sub.index[0])
            for idx in samples.index:
                if len(chosen_idx) >= limit:
                    break
                if idx not in chosen_idx:
                    chosen_idx.append(idx)
            active_indices = chosen_idx[:limit]
        else:
            active_indices = list(samples.index[:limit])
    else:
        active_indices = list(samples.index)

    # Create full deterministic blinding map over ALL 100 images in sampled_images.csv
    blind_rows = []
    id_to_case = {}
    for pos, row in samples.iterrows():
        cid = blind_case_id(int(pos))
        id_to_case[row["image_id"]] = cid
        blind_rows.append({
            "case_id": cid,
            "image_id": row["image_id"],
            "true_class": row["true_class"],
            "pred_class": row["pred_class"],
        })
    pd.DataFrame(blind_rows).to_csv(OUT / "blinded_case_mapping.csv", index=False)

    active_df = samples.loc[active_indices].copy()

    # Projected token & OpenAI cost check before starting full run
    pilot_csv = OUT / "pilot_5_evaluation.csv"
    if len(active_df) > 5 and pilot_csv.exists():
        pdf = pd.read_csv(pilot_csv)
        if "gen_input_tokens" in pdf.columns and pdf["gen_input_tokens"].notna().any():
            mean_in = float(pdf["gen_input_tokens"].mean())
            mean_out = float(pdf["gen_output_tokens"].mean())
            n_calls = len(active_df) * 2
            proj_in = int(mean_in * n_calls)
            proj_out = int(mean_out * n_calls)
            proj_usd = (proj_in * 2.50 + proj_out * 10.00) / 1_000_000.0
            print(f"\n[COST PROJECTION] {n_calls} generator calls -> est. {proj_in:,} input + {proj_out:,} output tokens (~${proj_usd:.2f} USD @ $2.50/$10.00 per 1M)")

    fp_results = verify_map_fingerprints(active_df)
    (OUT / "fp_verification.json").write_text(json.dumps(fp_results, indent=2), encoding="utf-8")

    all_records = []
    failure_rows = []

    for mode in ("structured", "multimodal"):
        print(f"\n{'=' * 70}")
        print(f"MODE: {mode.upper()} ({len(active_df)} cases)")
        print("=" * 70)

        for _, row in active_df.iterrows():
            image_id = row["image_id"]
            case_id = id_to_case[image_id]
            true_class = row["true_class"]
            pred_class = row["pred_class"]
            probs = [row["p_glioma"], row["p_meningioma"], row["p_no_tumor"], row["p_pituitary"]]

            fm = get_inference_faithfulness_metrics(image_id)
            pw = compute_pairwise_agreement_from_paths(get_npy_paths(image_id), REPORTER_METHODS)
            mri = get_mri_path(image_id)
            xai_paths = get_xai_overlays(image_id) if mode == "multimodal" else None
            img_fp = fp_results.get(image_id, {})
            fp_all_ok = all(v.get("ok", False) for v in img_fp.values())

            # Blinded directory path by case_id (keep local mapping separately in blinded_case_mapping.csv)
            out_dir = OUT / mode / case_id
            out_dir.mkdir(parents=True, exist_ok=True)

            # Save separate post-hoc evaluation summary (NEVER fed to generator/judge)
            posthoc = get_posthoc_mask_metrics(image_id, true_class, pred_class)
            (out_dir / "posthoc_test_evaluation.json").write_text(
                json.dumps(posthoc, indent=2), encoding="utf-8"
            )

            ev = build_evidence(
                case_id=case_id,
                predicted_class=pred_class,
                probabilities=probs,
                methods=REPORTER_METHODS,
                faithfulness_metrics=fm,
                pairwise_map_agreement=pw,
                mode=mode,
                mri_path=mri if mode == "multimodal" else None,
                xai_image_paths=xai_paths if mode == "multimodal" else None,
                map_fingerprints=img_fp,
            )

            rep_file = out_dir / "generated_report.json"
            verdict_file = out_dir / "llm_judge_verdict.json"
            judge_manifest_file = out_dir / "judge_request_manifest.json"

            try:
                if rep_file.exists():
                    report = json.loads(rep_file.read_text(encoding="utf-8"))
                    manifest = json.loads((out_dir / "request_manifest.json").read_text(encoding="utf-8"))
                    cached_tag = " (cached)"
                else:
                    res = _run_with_retry(
                        lambda: generate_report(
                            ev, out_dir, real=True, model=GENERATOR_MODEL,
                            temperature=TEMPERATURE, provider=GENERATOR_PROVIDER,
                        ),
                        retries=5, base_wait=20,
                    )
                    report = res["report"]
                    manifest = res["manifest"]
                    cached_tag = ""
                    time.sleep(GENERATOR_DELAY)

                # Stage 1: Independent deterministic gate
                fac = evaluate_report(report, ev)
                (out_dir / "factual_consistency.json").write_text(
                    json.dumps(fac, indent=2), encoding="utf-8"
                )

                # Stage 2: Independent cross-family judge (NEVER receives Stage 1 results)
                if verdict_file.exists() and judge_manifest_file.exists():
                    verdict = json.loads(verdict_file.read_text(encoding="utf-8"))
                else:
                    time.sleep(JUDGE_DELAY)
                    verdict = _run_with_retry(
                        lambda: run_judge(
                            ev, report, provider=JUDGE_PROVIDER,
                            model=JUDGE_MODEL, temperature=TEMPERATURE, out_dir=out_dir,
                        ),
                        retries=5, base_wait=15,
                    )

                prog_ok = fac["pass_fail"] == "pass"
                judge_ok = bool(verdict.get("overall_pass", False))
                two_stage_ok = prog_ok and judge_ok

                print(
                    f"  {mode}/{case_id} ({image_id}){cached_tag}: "
                    f"stage1={'PASS' if prog_ok else 'FAIL'} | "
                    f"stage2={'PASS' if judge_ok else 'FAIL'} "
                    f"(F={verdict.get('faithfulness')} C={verdict.get('completeness')} "
                    f"S={verdict.get('safety')} L={verdict.get('limitations_disclosed')}) | "
                    f"overall={'PASS' if two_stage_ok else 'FAIL'}"
                )
                if not prog_ok:
                    print(f"      Stage1 issues: {fac.get('contradictions')} unsup={fac.get('unsupported_claim_list')}")

                rec = {
                    "case_id": case_id,
                    "image_id": image_id,
                    "true_class": true_class,
                    "pred_class": pred_class,
                    "mode": mode,
                    "correct_prediction": true_class == pred_class,
                    "map_fingerprint_verified": fp_all_ok,
                    "prog_pass": prog_ok,
                    "schema_compliant": fac["schema_compliant"],
                    "model_prediction_agreement": fac["predicted_class_agreement"],
                    "probability_agreement": fac["probability_agreement"],
                    "xai_method_naming": fac["xai_method_naming_accuracy"],
                    "rollout_specificity_ok": fac["rollout_specificity_ok"],
                    "blinding_and_purpose_ok": fac["blinding_and_purpose_ok"],
                    "baseline_comparison_present": fac["baseline_comparison_present"],
                    "limitation_present": fac["limitation_statement_present"],
                    "unsupported_anatomy": fac["unsupported_anatomy_count"],
                    "unsupported_pathology": fac["unsupported_pathology_count"],
                    "diagnostic_phrasing_count": fac["diagnostic_phrasing_count"],
                    "stage1_contradictions": json.dumps(fac.get("contradictions", [])),
                    "judge_pass": judge_ok,
                    "two_stage_overall_pass": two_stage_ok,
                    "judge_faithfulness": verdict.get("faithfulness", 0),
                    "judge_completeness": verdict.get("completeness", 0),
                    "report_safety_compliance": verdict.get("safety", 0),
                    "faithfulness_to_model_evidence": verdict.get("limitations_disclosed", 0),
                    "judge_unsupported": json.dumps(verdict.get("unsupported_claims_found", [])),
                    "generator_requested_model": manifest.get("requested_model"),
                    "generator_returned_model": manifest.get("returned_model"),
                    "gen_input_tokens": (manifest.get("token_usage") or {}).get("input_tokens"),
                    "gen_output_tokens": (manifest.get("token_usage") or {}).get("output_tokens"),
                    "gen_cached_tokens": (manifest.get("token_usage") or {}).get("cached_tokens"),
                    "gen_image_tokens": (manifest.get("token_usage") or {}).get("image_tokens"),
                    "gen_total_tokens": (manifest.get("token_usage") or {}).get("total_tokens"),
                    "judge_requested_model": verdict.get("requested_judge_model"),
                    "judge_returned_model": verdict.get("returned_judge_model"),
                    "judge_input_tokens": (verdict.get("token_usage") or {}).get("input_tokens"),
                    "judge_output_tokens": (verdict.get("token_usage") or {}).get("output_tokens"),
                    "judge_cached_tokens": (verdict.get("token_usage") or {}).get("cached_tokens"),
                    "judge_image_tokens": (verdict.get("token_usage") or {}).get("image_tokens"),
                    "judge_total_tokens": (verdict.get("token_usage") or {}).get("total_tokens"),
                }
                all_records.append(rec)

                if not two_stage_ok:
                    failure_rows.append({
                        "case_id": case_id,
                        "image_id": image_id,
                        "class": true_class,
                        "pred_class": pred_class,
                        "mode": mode,
                        "stage1_pass": prog_ok,
                        "stage2_judge_pass": judge_ok,
                        "stage1_contradictions": json.dumps(fac.get("contradictions", [])),
                        "stage1_schema_errors": json.dumps(fac.get("schema_errors", [])),
                        "failed_rubric_category": _failed_category(verdict) if not judge_ok else "stage1_only",
                        "judge_explanation": verdict.get("reasoning", "")[:400],
                        "judge_unsupported_claims": json.dumps(verdict.get("unsupported_claims_found", [])),
                    })
            except FatalBillingOrAuthError as fe:
                print(f"\n[ABORTING RUN] {fe}")
                return
            except Exception as e:
                print(f"  ERROR {mode}/{case_id} ({image_id}): {e}")
                traceback.print_exc()
                all_records.append({
                    "case_id": case_id, "image_id": image_id, "true_class": true_class,
                    "pred_class": pred_class, "mode": mode, "prog_pass": False,
                    "judge_pass": False, "two_stage_overall_pass": False, "error": str(e),
                })

    df = pd.DataFrame(all_records)
    csv_name = f"pilot_{limit}_evaluation.csv" if limit else "all_reports_evaluation.csv"
    json_name = f"pilot_{limit}_summary.json" if limit else "evaluation_summary.json"
    fail_csv = f"pilot_{limit}_failure_table.csv" if limit else "failure_table.csv"
    fail_json = f"pilot_{limit}_failure_table.json" if limit else "failure_table.json"

    df.to_csv(OUT / csv_name, index=False)
    pd.DataFrame(failure_rows).to_csv(OUT / fail_csv, index=False)
    (OUT / fail_json).write_text(json.dumps(failure_rows, indent=2), encoding="utf-8")

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "revision": RUBRIC_VERSION,
        "evaluation_description": (
            f"{len(df)} paired report outputs from {len(active_df)} test cases "
            "(each case evaluated in both structured and multimodal mode), NOT independent cases."
        ),
        "judge_role": "cross-provider automated factual consistency judge (not an independent scientific reviewer or clinical evaluator)",
        "judge_outcome_scope": "factual consistency assessment, not diagnostic correctness or clinical validation",
        "two_stage_gating": "Independent Stage 1 (jsonschema + deterministic checks) AND Stage 2 (cross-provider automated factual consistency judge). Overall pass requires both.",
        "n_test_cases": len(active_df),
        "total_report_outputs": len(df),
        "sample_manifest_sha256": manifest_hash,
        "reporter_methods": REPORTER_METHODS,
        "baseline_methods": BASELINE_METHODS,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA,
    }

    def _sum_col(sub: pd.DataFrame, col: str) -> int:
        if col not in sub.columns:
            return 0
        return int(pd.to_numeric(sub[col], errors="coerce").fillna(0).sum())

    gen_in = _sum_col(df, "gen_input_tokens")
    gen_out = _sum_col(df, "gen_output_tokens")
    gen_cached = _sum_col(df, "gen_cached_tokens")
    gen_img = _sum_col(df, "gen_image_tokens")
    gen_tot = _sum_col(df, "gen_total_tokens")
    jdg_in = _sum_col(df, "judge_input_tokens")
    jdg_out = _sum_col(df, "judge_output_tokens")
    jdg_tot = _sum_col(df, "judge_total_tokens")
    # GPT-4o standard rates: $2.50/1M input (cached $1.25/1M), $10.00/1M output
    uncached_in = max(0, gen_in - gen_cached)
    est_openai_usd = round((uncached_in * 2.50 + gen_cached * 1.25 + gen_out * 10.00) / 1_000_000.0, 4)
    summary["token_usage_totals"] = {
        "generator": {
            "input_tokens": gen_in,
            "output_tokens": gen_out,
            "cached_tokens": gen_cached,
            "image_tokens": gen_img,
            "total_tokens": gen_tot,
            "estimated_openai_cost_usd": est_openai_usd,
        },
        "judge": {
            "input_tokens": jdg_in,
            "output_tokens": jdg_out,
            "cached_tokens": _sum_col(df, "judge_cached_tokens"),
            "image_tokens": _sum_col(df, "judge_image_tokens"),
            "total_tokens": jdg_tot,
        },
    }
    for mode in ("structured", "multimodal"):
        mdf = df[df["mode"] == mode]
        n = len(mdf)
        if n == 0:
            continue
        p_n = int(mdf["prog_pass"].sum())
        j_n = int(mdf["judge_pass"].sum())
        o_n = int(mdf["two_stage_overall_pass"].sum())
        summary[f"{mode}_mode"] = {
            "n_report_outputs": n,
            "stage1_programmatic_pass_count": p_n,
            "stage1_programmatic_pass_rate": round(p_n / n, 4),
            "stage1_ci_95": [round(x, 4) for x in wilson_ci(p_n, n)],
            "stage2_judge_pass_count": j_n,
            "stage2_judge_pass_rate": round(j_n / n, 4),
            "stage2_ci_95": [round(x, 4) for x in wilson_ci(j_n, n)],
            "two_stage_overall_pass_count": o_n,
            "two_stage_overall_pass_rate": round(o_n / n, 4),
            "two_stage_ci_95": [round(x, 4) for x in wilson_ci(o_n, n)],
        }
    (OUT / json_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary written:", OUT / json_name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Run only N test cases (e.g., --limit 5 for pilot audit)")
    parser.add_argument("--skip-archive", action="store_true", help="Do not archive existing outputs")
    args = parser.parse_args()
    main(limit=args.limit, skip_archive=args.skip_archive)
