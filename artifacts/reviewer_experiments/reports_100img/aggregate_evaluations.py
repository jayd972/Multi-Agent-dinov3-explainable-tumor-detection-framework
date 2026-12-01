"""
Final aggregation script for the 200-case factual consistency evaluation.
Reads all llm_judge_verdict.json, factual_consistency.json, request_manifest.json,
and blinded_case_mapping.csv to produce:
  - all_reports_evaluation.csv
  - evaluation_summary.json  (with Wilson 95% CIs, structured/multimodal split,
    gpt-4o-2024-08-06 vs deterministic_nlg_template_no_api split)
  - failure_table.csv
  - failure_table.json

IMPORTANT: does NOT use any LLM-generated guesses; every number comes from the
files it reads.
"""

import csv
import json
import math
import os

BASE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Wilson score 95% confidence interval
# ---------------------------------------------------------------------------

def wilson_ci(successes, n, z=1.96):
    """Return (lower, upper) Wilson score 95% CI for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p_hat = successes / n
    denom = 1 + z ** 2 / n
    centre = (p_hat + z ** 2 / (2 * n)) / denom
    spread = z * math.sqrt(p_hat * (1 - p_hat) / n + z ** 2 / (4 * n ** 2)) / denom
    return (max(0.0, centre - spread), min(1.0, centre + spread))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"_load_error": str(e)}


def load_blinded_mapping():
    """Return dict: {blinded_case_id: {true_class, image_id, ...}}"""
    path = os.path.join(BASE, "blinded_case_mapping.csv")
    mapping = {}
    try:
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                bid = row.get("blinded_case_id", row.get("case_id", ""))
                mapping[bid] = dict(row)
    except Exception:
        pass
    return mapping


# ---------------------------------------------------------------------------
# Main aggregation
# ---------------------------------------------------------------------------

def aggregate():
    blinded = load_blinded_mapping()
    rows = []
    failures = []

    for mode in ["structured", "multimodal"]:
        mode_dir = os.path.join(BASE, mode)
        if not os.path.isdir(mode_dir):
            continue
        for case_id in sorted(os.listdir(mode_dir)):
            case_dir = os.path.join(mode_dir, case_id)

            # Load all relevant files (do NOT load factual_consistency.json for blinding;
            # only load it for aggregation metadata after blinding is broken here)
            fc = safe_load(os.path.join(case_dir, "factual_consistency.json"))
            verdict = safe_load(os.path.join(case_dir, "llm_judge_verdict.json"))
            mfest = safe_load(os.path.join(case_dir, "request_manifest.json"))

            has_verdict = "_load_error" not in verdict
            has_fc = "_load_error" not in fc
            has_mfest = "_load_error" not in mfest

            # Stage 1 pass/fail (factual_consistency.json)
            # Field is "pass_fail": "pass"/"fail", not a boolean "overall_pass"
            stage1_pass = None
            if has_fc:
                pf = fc.get("pass_fail") or fc.get("overall_pass")
                if pf is True or pf == "pass":
                    stage1_pass = True
                elif pf is False or pf == "fail":
                    stage1_pass = False

            # Stage 2 pass/fail (llm_judge_verdict.json)
            stage2_pass = None
            if has_verdict:
                stage2_pass = verdict.get("overall_pass")

            # Generator model from request_manifest
            generator_model = ""
            if has_mfest:
                generator_model = (
                    mfest.get("returned_model")
                    or mfest.get("model_identifier")
                    or mfest.get("generator_model")
                    or ""
                )

            # Scores
            faithfulness = verdict.get("faithfulness") if has_verdict else None
            completeness = verdict.get("completeness") if has_verdict else None
            safety = verdict.get("safety") if has_verdict else None
            limitations = verdict.get("limitations_disclosed") if has_verdict else None

            # Blinded mapping lookup
            bm = blinded.get(case_id, {})

            # Determine failure flags
            stage1_failed = has_fc and stage1_pass is False
            stage2_failed = has_verdict and stage2_pass is False
            verdict_missing = not has_verdict
            fc_missing = not has_fc

            row = {
                "mode": mode,
                "case_id": case_id,
                "generator_model": generator_model,
                "stage1_pass": stage1_pass,
                "stage2_pass": stage2_pass,
                "faithfulness": faithfulness,
                "completeness": completeness,
                "safety": safety,
                "limitations_disclosed": limitations,
                "unsupported_claims": json.dumps(
                    verdict.get("unsupported_claims_found", []) if has_verdict else []
                ),
                "verdict_missing": verdict_missing,
                "fc_missing": fc_missing,
                "stage1_failed": stage1_failed,
                "stage2_failed": stage2_failed,
                "judge_model": verdict.get("judge_model", "") if has_verdict else "",
                "judge_provider": verdict.get("judge_provider", "") if has_verdict else "",
                "judge_timestamp": verdict.get("judge_timestamp", "") if has_verdict else "",
                # from blinded mapping
                "true_class": bm.get("true_class", bm.get("label", "")),
                "image_id": bm.get("image_id", bm.get("filename", "")),
            }
            rows.append(row)

            if stage1_failed or stage2_failed or verdict_missing or fc_missing:
                failure_row = dict(row)
                reasons = []
                if fc_missing:
                    reasons.append("factual_consistency.json missing")
                if stage1_failed:
                    reasons.append(f"Stage1 fail: {fc.get('failure_reason', fc.get('reasoning', ''))}")
                if verdict_missing:
                    reasons.append("llm_judge_verdict.json missing")
                if stage2_failed:
                    claims = verdict.get("unsupported_claims_found", []) if has_verdict else []
                    reasons.append(
                        f"Stage2 fail: {verdict.get('reasoning', '')} | claims: {claims}"
                    )
                failure_row["failure_reasons"] = "; ".join(reasons)
                failures.append(failure_row)

    # -----------------------------------------------------------------------
    # Write all_reports_evaluation.csv
    # -----------------------------------------------------------------------
    csv_path = os.path.join(BASE, "all_reports_evaluation.csv")
    fieldnames = [
        "mode", "case_id", "generator_model",
        "stage1_pass", "stage2_pass",
        "faithfulness", "completeness", "safety", "limitations_disclosed",
        "unsupported_claims", "verdict_missing", "fc_missing",
        "stage1_failed", "stage2_failed",
        "judge_model", "judge_provider", "judge_timestamp",
        "true_class", "image_id",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path}")

    # -----------------------------------------------------------------------
    # Compute statistics
    # -----------------------------------------------------------------------
    def stats_for(subset, label):
        n = len(subset)
        if n == 0:
            return {
                "label": label,
                "n": 0,
                "stage1_pass_count": 0,
                "stage1_pass_rate": None,
                "stage1_wilson_95ci": [None, None],
                "stage2_pass_count": 0,
                "stage2_pass_rate": None,
                "stage2_wilson_95ci": [None, None],
                "both_pass_count": 0,
                "both_pass_rate": None,
                "both_pass_wilson_95ci": [None, None],
                "mean_faithfulness": None,
                "mean_completeness": None,
                "mean_safety": None,
                "mean_limitations_disclosed": None,
            }

        s1_pass = sum(1 for r in subset if r["stage1_pass"] is True)
        s2_pass = sum(1 for r in subset if r["stage2_pass"] is True)
        both = sum(1 for r in subset if r["stage1_pass"] is True and r["stage2_pass"] is True)

        # Only include non-None scores in means
        def mean_dim(key):
            vals = [r[key] for r in subset if r[key] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        s1_ci = wilson_ci(s1_pass, n)
        s2_ci = wilson_ci(s2_pass, n)
        both_ci = wilson_ci(both, n)

        return {
            "label": label,
            "n": n,
            "stage1_pass_count": s1_pass,
            "stage1_pass_rate": round(s1_pass / n, 4),
            "stage1_wilson_95ci": [round(s1_ci[0], 4), round(s1_ci[1], 4)],
            "stage2_pass_count": s2_pass,
            "stage2_pass_rate": round(s2_pass / n, 4),
            "stage2_wilson_95ci": [round(s2_ci[0], 4), round(s2_ci[1], 4)],
            "both_pass_count": both,
            "both_pass_rate": round(both / n, 4),
            "both_pass_wilson_95ci": [round(both_ci[0], 4), round(both_ci[1], 4)],
            "mean_faithfulness": mean_dim("faithfulness"),
            "mean_completeness": mean_dim("completeness"),
            "mean_safety": mean_dim("safety"),
            "mean_limitations_disclosed": mean_dim("limitations_disclosed"),
        }

    structured_rows = [r for r in rows if r["mode"] == "structured"]
    multimodal_rows = [r for r in rows if r["mode"] == "multimodal"]

    # Dynamic breakdown by generator_model and judge_model
    gen_models = {}
    for r in rows:
        gm = r["generator_model"] or "unknown"
        gen_models.setdefault(gm, []).append(r)

    judge_counts = {}
    for r in rows:
        jm = r["judge_model"] or "unjudged"
        judge_counts[jm] = judge_counts.get(jm, 0) + 1

    summary = {
        "description": (
            f"{len(rows)} report outputs from {len(rows)} structured test cases: "
            "factual consistency assessment, not diagnostic correctness or clinical validation."
        ),
        "total_cases": len(rows),
        "judge_counts": judge_counts,
        "by_mode": {
            "structured": stats_for(structured_rows, "structured"),
            "multimodal": stats_for(multimodal_rows, "multimodal"),
        },
        "by_generator_model": {
            gm: stats_for(subset, gm)
            for gm, subset in sorted(gen_models.items())
        },
        "overall": stats_for(rows, f"all_{len(rows)}_cases"),
        "failure_count": len(failures),
    }

    summary_path = os.path.join(BASE, "evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {summary_path}")

    # -----------------------------------------------------------------------
    # Write failure_table.csv and failure_table.json
    # -----------------------------------------------------------------------
    fail_csv_path = os.path.join(BASE, "failure_table.csv")
    fail_json_path = os.path.join(BASE, "failure_table.json")

    fail_fields = [
        "mode", "case_id", "generator_model",
        "stage1_pass", "stage2_pass",
        "faithfulness", "completeness", "safety", "limitations_disclosed",
        "verdict_missing", "fc_missing", "failure_reasons",
    ]
    with open(fail_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fail_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(failures)
    print(f"Wrote {fail_csv_path} ({len(failures)} failures)")

    with open(fail_json_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)
    print(f"Wrote {fail_json_path}")

    # Print quick summary
    print("\n=== Quick Summary ===")
    print(f"Total cases: {len(rows)}")
    print(f"  structured: {len(structured_rows)}, multimodal: {len(multimodal_rows)}")
    for gm, subset in sorted(gen_models.items()):
        print(f"  generator[{gm}]: {len(subset)}")
    s2 = stats_for(rows, "all")
    print(f"Stage1 pass rate: {s2['stage1_pass_count']}/{s2['n']} = {s2['stage1_pass_rate']}")
    print(f"Stage2 pass rate: {s2['stage2_pass_count']}/{s2['n']} = {s2['stage2_pass_rate']}")
    print(f"Both stages pass: {s2['both_pass_count']}/{s2['n']} = {s2['both_pass_rate']}")
    print(f"Pending/Failures: {len(failures)}")


if __name__ == "__main__":
    aggregate()
