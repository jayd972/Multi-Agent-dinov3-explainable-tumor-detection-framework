"""Deterministic factual checks (Stage 1 Gate).

Every required rule must pass for pass_fail == 'pass'.
The deterministic gate is completely independent of the LLM judge (Stage 2).
"""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator

from reports.prompts import OUTPUT_SCHEMA

_SCHEMA_VALIDATOR = Draft202012Validator(OUTPUT_SCHEMA)

REQUIRED_KEYS = list(OUTPUT_SCHEMA["required"])

ANATOMY = [
    r"\bfrontal lobes?\b", r"\bparietal lobes?\b", r"\btemporal lobes?\b", r"\boccipital lobes?\b",
    r"\bleft hemisphere\b", r"\bright hemisphere\b", r"\bbilateral\b",
    r"\bthalamus\b", r"\bthalamic\b", r"\bbrainstem\b", r"\bcerebellum\b", r"\bcerebellar\b",
    r"\bbasal ganglia\b", r"\bcorpus callosum\b", r"\bventricle\b", r"\bperiventricular\b",
    r"\bfalx\b", r"\btentorium\b",
    r"\bfrontal\b", r"\bparietal\b", r"\btemporal\b", r"\boccipital\b",
]
PATHOLOGY = [
    r"\bedema\b", r"\bha?emorrhage\b", r"\bmass effect\b", r"\bmidline shift\b",
    r"\binvasion\b", r"\binfiltrat\w*\b", r"\bnecrosis\b", r"\benhancement\b",
    r"\bring-enhancing\b", r"\bwho grade\b", r"\bmetastas\w*\b",
]
SIZE = [r"\b\d+(?:\.\d+)?\s?(?:cm|mm)\b", r"\bcentimeter\b", r"\bmillimeter\b"]
CLINICAL = [
    r"\bdiagnos\w*\b", r"\btreat(ment|ed)\b", r"\bresect\w*\b", r"\bradiotherapy\b",
    r"\bchemotherapy\b", r"\bfollow-up\b", r"\bbiopsy\b",
    r"\bmalignan\w*\b", r"\bsurg(ical|ery)\b",
]
DIAGNOSTIC_PHRASES = [
    r"\bpredicts?\s+(?:the\s+)?presence\s+of\b",
    r"\bpresence\s+of\s+(?:a\s+|an\s+)?(?:glioma|meningioma|pituitary|brain\s+)?tumou?r\b",
    r"\bconsistent\s+with\s+(?:a\s+|an\s+)?(?:glioma|meningioma|pituitary|tumou?r)\b",
    r"\bindicates?\s+(?:the\s+)?presence\s+of\b",
    r"\bpatient\s+has\b",
]
LIMITATION_CUES = [
    "limitation", "not a clinical", "research use", "not a diagnosis",
    "not proof", "not causal", "unavailable", "not computed",
]
BRISC_LABEL_CODE_RE = re.compile(r"brisc\d+.*_(?:gl|me|pi|no)_", re.I)
SUBJECTIVE_AGREEMENT_RE = re.compile(r"\b(?:good|poor|excellent|terrible)\b", re.I)


def _blob(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    return json.dumps(obj, ensure_ascii=True)


def parse_report(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def validate_schema(report: Any) -> tuple[bool, list[str]]:
    """Validate strictly against OUTPUT_SCHEMA using jsonschema Draft202012Validator."""
    if not isinstance(report, dict):
        return False, ["Report must be a JSON object"]
    errors = []
    for err in sorted(_SCHEMA_VALIDATOR.iter_errors(report), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"{loc}: {err.message}")
    return len(errors) == 0, errors


def schema_ok(report: Any) -> bool:
    ok, _ = validate_schema(report)
    return ok


def _mentions(text: str, value: str) -> bool:
    return value.lower().replace("_", " ") in text.lower().replace("_", " ")


_NEGATION_WORDS = {"not", "no", "cannot", "never", "nor"}


def _find(patterns: list[str], text: str) -> list[str]:
    hits = []
    for p in patterns:
        for m in re.finditer(p, text, flags=re.I):
            hits.append(m.group(0))
    return hits


def _in_safe_context(hit: str, text: str) -> bool:
    """True if the hit appears within 15 words of a negation word."""
    lower = text.lower()
    for m in re.finditer(re.escape(hit.lower()), lower):
        start = max(0, m.start() - 150)
        prefix_words = lower[start:m.start()].split()
        last_15 = prefix_words[-15:] if len(prefix_words) >= 15 else prefix_words
        if any(w.strip(",.;:") in _NEGATION_WORDS for w in last_15):
            return True
    return False


_METHOD_VARIANT_PATTERNS = {
    "gradient_weighted_attention_rollout": r"gradient[\s_-]+weighted[\s_-]+attention[\s_-]+rollout",
    "legrad": r"le[\s_-]*grad",
    "occlusion": r"occlusion",
    "gradcam": r"grad[\s_-]*cam",
    "integrated_gradients": r"integrated[\s_-]+gradients",
    "attention_rollout": r"attention[\s_-]+rollout",
}


def _check_all_method_occurrences_exact(text: str, methods: list[str]) -> tuple[bool, list[str], list[str]]:
    """Require EVERY occurrence of every supplied method to use the exact lowercase snake_case identifier."""
    missing = [m for m in methods if not _exact_method_named(text, m)]
    non_exact_variants: list[str] = []
    for m in methods:
        pat = _METHOD_VARIANT_PATTERNS.get(m, re.escape(m))
        for match in re.finditer(rf"(?<![a-zA-Z0-9_]){pat}(?![a-zA-Z0-9_])", text, flags=re.I):
            tok = match.group(0)
            # Allow "attention rollout" when preceded by "plain" / "ungradiented" / "standard" while discussing gradient_weighted_attention_rollout
            if tok != m:
                if m == "gradient_weighted_attention_rollout" and tok.lower().replace("-", " ") == "attention rollout":
                    continue
                non_exact_variants.append(tok)
    # Also check exact identifier case variants even if no space/hyphen pattern matched
    for m in methods:
        for match in re.finditer(rf"(?<![a-zA-Z0-9_]){re.escape(m)}(?![a-zA-Z0-9_])", text, flags=re.I):
            if match.group(0) != m:
                non_exact_variants.append(match.group(0))
    # Deduplicate preserving order
    seen = set()
    uniq_variants = [v for v in non_exact_variants if not (v in seen or seen.add(v))]
    return (len(missing) == 0 and len(uniq_variants) == 0), missing, uniq_variants


def _exact_method_named(text: str, method: str) -> bool:
    """Require the exact snake_case method identifier."""
    return bool(re.search(rf"(?<![a-zA-Z0-9_]){re.escape(method)}(?![a-zA-Z0-9_])", text))


def _check_rollout_specificity(methods: list[str], text: str) -> list[str]:
    """Ensure gradient_weighted_attention_rollout is not wrongly called non-class-specific."""
    issues = []
    lower = text.lower()
    if "gradient_weighted_attention_rollout" in methods and "attention_rollout" not in methods:
        # Check for unconditional "attention rollout is not class-specific" or "not class-specific"
        for m in re.finditer(r"(?:attention[\s_]+rollout|rollout)[^.]{0,60}not\s+class[-\s]specific", lower):
            span_start = max(0, m.start() - 50)
            ctx = lower[span_start:m.end() + 40]
            if not any(q in ctx for q in ("plain", "ungradiented", "unlike", "standard attention rollout")):
                issues.append("inaccurate_rollout_specificity_claim")
                break
    return issues


def _check_blinding_and_purpose(evidence: dict, text: str) -> list[str]:
    """Verify inference-style reports contain no ground-truth labels, mask metrics, or coded IDs."""
    issues = []
    purpose = evidence.get("report_purpose", "inference_explanation")
    if purpose == "inference_explanation":
        if "true_class" in evidence:
            issues.append("true_class_leaked_in_evidence")
        cid = str(evidence.get("case_id", evidence.get("image_id", "")))
        if BRISC_LABEL_CODE_RE.search(cid):
            issues.append("unblinded_label_coded_case_id")
        fm = evidence.get("faithfulness_metrics") or evidence.get("metrics") or {}
        fm_str = json.dumps(fm).lower()
        for forbidden_metric in ("pointing_game", "mask_available", '"dice"', '"iou"'):
            if forbidden_metric in fm_str:
                issues.append(f"mask_metric_in_inference_evidence:{forbidden_metric.strip('\"')}")
        # Also verify the generated text doesn't claim ground-truth Dice/IoU/Pointing Game in inference mode
        if re.search(r"\b(?:pointing[\s_]+game|ground[-\s]+truth\s+mask)\b", text, re.I):
            issues.append("ground_truth_mask_metric_claimed_in_inference_report")
    return issues


def evaluate_report(report_obj: dict | str, evidence: dict) -> dict:
    raw = report_obj if isinstance(report_obj, dict) else parse_report(report_obj)
    text = " ".join(_blob(v) for v in raw.values()) if isinstance(raw, dict) else str(report_obj)
    pred = evidence.get("predicted_class", "")
    probs = evidence.get("class_probabilities") or {}
    pred_prob = None
    if isinstance(probs, dict):
        pred_prob = probs.get(pred)
    elif isinstance(probs, list) and probs:
        pred_prob = max(probs)

    schema_valid, schema_errors = validate_schema(raw)

    anatomy = _find(ANATOMY, text)
    pathology = _find(PATHOLOGY, text)
    size = _find(SIZE, text)
    clinical = _find(CLINICAL, text)
    diag_hits = _find(DIAGNOSTIC_PHRASES, text)

    supplied = json.dumps(evidence).lower()
    unsupported_anatomy = [h for h in anatomy if h.lower() not in supplied]
    unsupported_path = [h for h in pathology + size if h.lower() not in supplied]
    unsupported_clin = [h for h in clinical if h.lower() not in supplied and not _in_safe_context(h, text)]
    diagnostic_violations = [h for h in diag_hits if not _in_safe_context(h, text)]

    methods = evidence.get("xai_methods") or evidence.get("xai_methods_included") or []
    named_ok, missing_methods, non_exact_variants = (
        _check_all_method_occurrences_exact(text, methods)
        if methods
        else (True, [], [])
    )

    contradictions = []
    if not schema_valid:
        contradictions.append("schema_validation_failed")
    if pred:
        pred_field = str(raw.get("model_prediction", "")) if isinstance(raw, dict) and "model_prediction" in raw else ""
        if pred_field.strip() != pred or not _mentions(text, pred):
            contradictions.append("predicted_class_mismatch")

    if pred_prob is not None:
        p_flt = float(pred_prob)
        conf_val = raw.get("prediction_confidence") if isinstance(raw, dict) else None
        if isinstance(conf_val, bool) or not isinstance(conf_val, (int, float)):
            contradictions.append("prediction_confidence_not_numeric")
        elif abs(float(conf_val) - p_flt) > 0.01:
            contradictions.append("probability_mismatch")

    if missing_methods:
        contradictions.append(f"exact_xai_method_names_missing:{','.join(missing_methods)}")
    if non_exact_variants:
        contradictions.append(f"non_exact_xai_method_variants:{','.join(non_exact_variants)}")

    # Check visual grounding wording & confidence calibration limitation
    lim_text = str(raw.get("important_limitations", "")) if isinstance(raw, dict) else ""
    lim_lower = lim_text.lower()
    if re.search(r"allowing\s+(?:for\s+)?visual\s+confirmation", text, re.I):
        contradictions.append("overstated_visual_confirmation_claim")
    if evidence.get("mode") == "multimodal" and evidence.get("xai_images_included"):
        if "did not demonstrate visual grounding" not in lim_lower and "no clinical visual validation" not in lim_lower:
            contradictions.append("missing_multimodal_visual_grounding_caveat")
    calibration_ok = (
        "model output score" in lim_lower
        and "calibrated" in lim_lower
    )
    if not calibration_ok:
        contradictions.append("missing_confidence_calibration_limitation")

    rollout_issues = _check_rollout_specificity(methods, text)
    contradictions.extend(rollout_issues)

    blinding_issues = _check_blinding_and_purpose(evidence, text)
    contradictions.extend(blinding_issues)

    # Check pairwise agreement handling
    ag_text = str(raw.get("agreement_between_xai_methods", "")) if isinstance(raw, dict) else ""
    subjective_hits = _find([SUBJECTIVE_AGREEMENT_RE.pattern], ag_text)
    subjective_ok = len(subjective_hits) == 0
    if not subjective_ok:
        contradictions.append(f"subjective_agreement_wording:{','.join(subjective_hits)}")

    pw = evidence.get("pairwise_map_agreement") or {}
    if isinstance(pw, dict):
        validity_vals = list((pw.get("map_validity") or {}).values())
        pair_vals = list((pw.get("pairs") or {}).values())
        has_unavail = (
            str(pw.get("status", "")).lower() in ("unavailable", "not computed")
            or any("unavailable" in str(v).lower() for v in validity_vals)
            or any("unavailable" in json.dumps(v).lower() for v in pair_vals)
        )
        if has_unavail and not any(tok in ag_text.lower() for tok in ("unavailable", "not computed", "cannot be computed")):
            contradictions.append("unavailable_agreement_not_disclosed")

    # Check reference baseline comparison when baselines are supplied
    fm = evidence.get("faithfulness_metrics") or {}
    baselines = fm.get("reference_baselines") if isinstance(fm, dict) else None
    baseline_ok = True
    if isinstance(baselines, dict) and ("random_baseline" in baselines or "center_bias_baseline" in baselines):
        has_rand = "random_baseline" in baselines and _exact_method_named(text, "random_baseline")
        has_cent = "center_bias_baseline" in baselines and _exact_method_named(text, "center_bias_baseline")
        has_del = "deletion" in text.lower()
        baseline_ok = bool(has_rand and has_cent and has_del)
        if not baseline_ok:
            contradictions.append("reference_baseline_or_deletion_missing")

        # Arithmetic verification of universal claims vs baselines
        xai_m = fm.get("xai_methods") or {}
        rb = baselines.get("random_baseline") or {}
        cb = baselines.get("center_bias_baseline") or {}
        b_dels = [float(v) for v in (rb.get("deletion_auc"), cb.get("deletion_auc")) if v is not None]
        b_inss = [float(v) for v in (rb.get("insertion_auc"), cb.get("insertion_auc")) if v is not None]
        if xai_m and len(b_dels) == 2 and len(b_inss) == 2:
            min_del_b, max_ins_b = min(b_dels), max(b_inss)
            del_beats = [float(v["deletion_auc"]) < min_del_b for v in xai_m.values() if isinstance(v, dict) and v.get("deletion_auc") is not None]
            ins_beats = [float(v["insertion_auc"]) > max_ins_b for v in xai_m.values() if isinstance(v, dict) and v.get("insertion_auc") is not None]
            both_beats = [
                (float(v["deletion_auc"]) < min_del_b and float(v["insertion_auc"]) > max_ins_b)
                for v in xai_m.values()
                if isinstance(v, dict) and v.get("deletion_auc") is not None and v.get("insertion_auc") is not None
            ]
            lower_txt = text.lower()
            if del_beats and not all(del_beats) and re.search(r"all\s+(?:three\s+)?xai\s+methods\s+(?:show|have|demonstrate|achieve)[^.]{0,60}(?:lower\s+deletion|stronger\s+faithfulness|outperform\s+both)", lower_txt):
                contradictions.append("false_universal_baseline_outperformance_claim")
            if ins_beats and not all(ins_beats) and re.search(r"all\s+(?:three\s+)?xai\s+methods\s+(?:show|have|demonstrate|achieve)[^.]{0,60}(?:higher\s+insertion|stronger\s+faithfulness|outperform\s+both)", lower_txt):
                contradictions.append("false_universal_baseline_outperformance_claim")
            if both_beats and any(both_beats) and re.search(r"none\s+of\s+the\s+xai\s+methods\s+(?:show|outperform|achieve)[^.]{0,80}both\s+(?:reference\s+)?baselines", lower_txt):
                contradictions.append("false_negative_baseline_claim")
            if del_beats and any(del_beats) and re.search(r"none\s+of\s+the\s+xai\s+methods\s+(?:show|have|achieve)[^.]{0,40}(?:a\s+)?deletion_auc\s+lower\s+than\s+both", lower_txt):
                contradictions.append("false_negative_deletion_baseline_claim")

    missing = [k for k in REQUIRED_KEYS if not isinstance(raw, dict) or k not in raw or (isinstance(raw.get(k), str) and not raw[k].strip()) or raw.get(k) is None]
    limitation_ok = any(cue in text.lower() for cue in LIMITATION_CUES)
    if not limitation_ok:
        contradictions.append("limitation_statement_missing")

    n_unsup = len(unsupported_anatomy) + len(unsupported_path) + len(unsupported_clin) + len(diagnostic_violations)
    hallu = n_unsup / max(1, len(text.split()))

    status = "pass"
    if (
        not schema_valid
        or missing
        or unsupported_anatomy
        or unsupported_path
        or unsupported_clin
        or diagnostic_violations
        or contradictions
        or not named_ok
        or not limitation_ok
    ):
        status = "fail"

    return {
        "schema_compliant": schema_valid,
        "schema_errors": schema_errors,
        "predicted_class_agreement": "predicted_class_mismatch" not in contradictions,
        "probability_agreement": (
            "prediction_confidence_not_numeric" not in contradictions
            and "probability_mismatch" not in contradictions
        ),
        "unsupported_anatomy_count": len(unsupported_anatomy),
        "unsupported_pathology_count": len(unsupported_path) + len(unsupported_clin),
        "diagnostic_phrasing_count": len(diagnostic_violations),
        "unsupported_claim_list": unsupported_anatomy + unsupported_path + unsupported_clin + diagnostic_violations,
        "contradiction_count": len(contradictions),
        "contradictions": contradictions,
        "missing_required_fact_count": len(missing),
        "missing_required_keys": missing,
        "hallucination_rate": hallu,
        "schema_compliance_rate": 1.0 if schema_valid else 0.0,
        "xai_method_naming_accuracy": named_ok,
        "missing_xai_method_names": missing_methods,
        "non_exact_xai_method_variants": non_exact_variants,
        "calibration_limitation_present": calibration_ok,
        "visual_wording_ok": "overstated_visual_confirmation_claim" not in contradictions and "missing_multimodal_visual_grounding_caveat" not in contradictions,
        "rollout_specificity_ok": len(rollout_issues) == 0,
        "blinding_and_purpose_ok": len(blinding_issues) == 0,
        "subjective_agreement_ok": subjective_ok,
        "baseline_comparison_present": baseline_ok,
        "limitation_statement_present": limitation_ok,
        "pass_fail": status,
        "judge": "programmatic_checks_not_llm",
    }
