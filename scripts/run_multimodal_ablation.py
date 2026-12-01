#!/usr/bin/env python3
"""
Blinded Multimodal Overlay Ablation (Requirement 6).

Tests whether multimodal LLM reports genuinely change when overlays change:
  1. correct_overlays  : Original MRI + 3 matching overlays for the case
  2. shuffled_overlays : Original MRI + 3 overlays taken from a DIFFERENT case/class
  3. no_overlays       : Original MRI + NO overlays (or structured-only control)

If the generated explanation text barely changes between correct_overlays and
shuffled_overlays, the paper MUST NOT claim demonstrated visual use of overlays.

Output: artifacts/reviewer_experiments/multimodal_ablation/ablation_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reports.agreement import blind_case_id, compute_pairwise_agreement_from_paths
from reports.factual import evaluate_report
from reports.generator import build_evidence, generate_report
from scripts.run_100img_reporter_eval import (
    REPORTER_METHODS,
    TEMPERATURE,
    GENERATOR_MODEL,
    GENERATOR_PROVIDER,
    get_inference_faithfulness_metrics,
    get_mri_path,
    get_npy_paths,
    get_xai_overlays,
    load_api_keys,
    load_fixed_manifest,
)

ABLATION_DIR = ROOT / "artifacts" / "reviewer_experiments" / "multimodal_ablation"
ABLATION_DIR.mkdir(parents=True, exist_ok=True)


def _jaccard_tokens(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa and not sb:
        return 1.0
    return round(len(sa & sb) / max(1, len(sa | sb)), 4)


def run_ablation(n_cases: int = 5):
    load_api_keys()
    samples, _ = load_fixed_manifest()
    # Select up to n_cases spanning classes
    chosen = []
    for cls in ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]:
        sub = samples[samples["true_class"] == cls]
        if len(sub):
            chosen.append(sub.iloc[0])
    for _, row in samples.iterrows():
        if len(chosen) >= n_cases:
            break
        if row["image_id"] not in {r["image_id"] for r in chosen}:
            chosen.append(row)
    chosen = chosen[:n_cases]

    results = []
    for idx, row in enumerate(chosen):
        img_id = row["image_id"]
        case_id = blind_case_id(idx)
        pred_class = row["pred_class"]
        probs = [row["p_glioma"], row["p_meningioma"], row["p_no_tumor"], row["p_pituitary"]]
        fm = get_inference_faithfulness_metrics(img_id)
        pw = compute_pairwise_agreement_from_paths(get_npy_paths(img_id), REPORTER_METHODS)
        mri = get_mri_path(img_id)
        correct_xai = get_xai_overlays(img_id)

        # Pick a shuffled overlay source from a different class
        donor = chosen[(idx + 1) % len(chosen)]
        shuffled_xai = get_xai_overlays(donor["image_id"])

        conditions = {
            "correct_overlays": (mri, correct_xai, "multimodal"),
            "shuffled_overlays": (mri, shuffled_xai, "multimodal"),
            "no_overlays": (mri, None, "multimodal"),
        }

        cond_outputs = {}
        for cond_name, (c_mri, c_xai, c_mode) in conditions.items():
            out_dir = ABLATION_DIR / case_id / cond_name
            ev = build_evidence(
                case_id=case_id,
                predicted_class=pred_class,
                probabilities=probs,
                methods=REPORTER_METHODS,
                faithfulness_metrics=fm,
                pairwise_map_agreement=pw,
                mode=c_mode,
                mri_path=c_mri,
                xai_image_paths=c_xai,
            )
            rep_p = out_dir / "generated_report.json"
            if rep_p.exists():
                rep = json.loads(rep_p.read_text(encoding="utf-8"))
            else:
                res = generate_report(
                    ev, out_dir, real=True, model=GENERATOR_MODEL,
                    temperature=TEMPERATURE, provider=GENERATOR_PROVIDER,
                )
                rep = res["report"]
                time.sleep(0.8)
            fac = evaluate_report(rep, ev)
            cond_outputs[cond_name] = {
                "report": rep,
                "prog_pass": fac["pass_fail"] == "pass",
                "explanation_summary": rep.get("explanation_summary", ""),
                "important_limitations": rep.get("important_limitations", ""),
            }

        sim_correct_vs_shuffled = _jaccard_tokens(
            cond_outputs["correct_overlays"]["explanation_summary"],
            cond_outputs["shuffled_overlays"]["explanation_summary"],
        )
        sim_correct_vs_none = _jaccard_tokens(
            cond_outputs["correct_overlays"]["explanation_summary"],
            cond_outputs["no_overlays"]["explanation_summary"],
        )
        results.append({
            "case_id": case_id,
            "image_id": img_id,
            "shuffled_donor_image_id": donor["image_id"],
            "jaccard_correct_vs_shuffled": sim_correct_vs_shuffled,
            "jaccard_correct_vs_no_overlays": sim_correct_vs_none,
            "conditions": cond_outputs,
        })
        print(
            f"{case_id}: Jaccard(correct vs shuffled)={sim_correct_vs_shuffled} | "
            f"Jaccard(correct vs no_overlays)={sim_correct_vs_none}"
        )

    mean_shuf = round(sum(r["jaccard_correct_vs_shuffled"] for r in results) / max(1, len(results)), 4)
    mean_none = round(sum(r["jaccard_correct_vs_no_overlays"] for r in results) / max(1, len(results)), 4)
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_cases": len(results),
        "mean_jaccard_correct_vs_shuffled": mean_shuf,
        "mean_jaccard_correct_vs_no_overlays": mean_none,
        "interpretation_rule": (
            "If mean Jaccard similarity between correct_overlays and shuffled_overlays is >= 0.85, "
            "reports are largely invariant to overlay pixel swaps and demonstrated visual grounding MUST NOT be claimed."
        ),
        "visual_grounding_demonstrated": bool(mean_shuf < 0.85),
        "cases": results,
    }
    out_p = ABLATION_DIR / "ablation_results.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Ablation saved:", out_p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-cases", type=int, default=5)
    args = parser.parse_args()
    run_ablation(n_cases=args.n_cases)
