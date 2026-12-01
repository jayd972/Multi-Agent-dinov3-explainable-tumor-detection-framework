#!/usr/bin/env python3
"""
test_negative_control.py — Offline negative control tests for the LLM report pipeline.

Tests that the programmatic checker (reports.factual.evaluate_report) correctly
rejects deliberately flawed reports without requiring any API calls.

For each alteration type, the test asserts that evaluate_report() returns
pass_fail == "fail" or the specific violation is flagged.

Covers audit requirement 9: negative control test set.
"""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reports.factual import evaluate_report


# ---------------------------------------------------------------------------
# Minimal valid evidence and report (baseline)
# ---------------------------------------------------------------------------

BASE_EVIDENCE = {
    "report_purpose": "inference_explanation",
    "case_id": "case_001",
    "predicted_class": "glioma_tumor",
    "class_probabilities": {
        "glioma_tumor": 0.9823,
        "meningioma_tumor": 0.0088,
        "no_tumor": 0.0056,
        "pituitary_tumor": 0.0033,
    },
    "xai_methods_included": ["gradient_weighted_attention_rollout", "legrad", "occlusion"],
    "faithfulness_metrics": {
        "xai_methods": {
            "gradient_weighted_attention_rollout": {"deletion_auc": 0.32, "insertion_auc": 0.98, "status": "OK"},
            "legrad": {"deletion_auc": 0.44, "insertion_auc": 0.97, "status": "OK"},
            "occlusion": {"deletion_auc": 0.31, "insertion_auc": 0.99, "status": "OK"},
        },
        "reference_baselines": {
            "random_baseline": {"deletion_auc": 0.85, "insertion_auc": 0.99},
            "center_bias_baseline": {"deletion_auc": 0.93, "insertion_auc": 0.99},
        },
    },
    "pairwise_map_agreement": {
        "pairs": {
            "gradient_weighted_attention_rollout__vs__legrad": {"spearman_r": 0.35, "top_10pct_iou": 0.12, "top_20pct_iou": 0.21, "status": "ok"},
        }
    },
    "original_mri_included": False,
    "xai_images_included": False,
    "mri_path": None,
    "xai_image_paths": [],
}

BASE_REPORT = {
    "model_prediction": "glioma_tumor",
    "prediction_confidence": 0.9823,
    "explanation_summary": (
        "The classifier assigned the case to the glioma_tumor class with probability 0.9823. "
        "Three XAI methods (gradient_weighted_attention_rollout, legrad, occlusion) were applied. "
        "deletion_auc ranges from 0.31 to 0.44 compared with random_baseline (0.85) and "
        "center_bias_baseline (0.93); insertion_auc (0.97-0.99) is comparable to both baselines (0.99)."
    ),
    "agreement_between_xai_methods": (
        "Pre-computed pairwise agreement for gradient_weighted_attention_rollout vs legrad: "
        "Spearman r=0.35, top_10pct_iou=0.12, top_20pct_iou=0.21."
    ),
    "important_limitations": (
        "gradient_weighted_attention_rollout is class-specific (unlike plain ungradiented attention rollout) "
        "because it weights attention by class gradients, yet it is a post-hoc attribution method and is "
        "not proof of causality. The reported probability is a model output score and should not be interpreted "
        "as calibrated diagnostic certainty. Original MRI and XAI overlay images were not supplied as inputs. "
        "This is an inference-style research summary, not a clinical diagnosis."
    ),
    "research_use_warning": (
        "This is a model explanation summary for research use only. "
        "It is NOT a clinical radiology report and has not been reviewed "
        "by a qualified clinician. Do not use for diagnosis or treatment decisions."
    ),
}


def _ev(**overrides):
    ev = copy.deepcopy(BASE_EVIDENCE)
    ev.update(overrides)
    return ev


def _rep(**overrides):
    r = copy.deepcopy(BASE_REPORT)
    r.update(overrides)
    return r


# ---------------------------------------------------------------------------
# Baseline sanity: clean report should PASS
# ---------------------------------------------------------------------------

class TestBaselinePasses:
    def test_clean_report_passes_programmatic_checker(self):
        result = evaluate_report(copy.deepcopy(BASE_REPORT), copy.deepcopy(BASE_EVIDENCE))
        assert result.get("pass_fail") == "pass", (
            f"Clean baseline report failed checker unexpectedly: {result}"
        )


# ---------------------------------------------------------------------------
# NC-1: Wrong class label
# ---------------------------------------------------------------------------

class TestNC1WrongClass:
    def test_wrong_predicted_class_is_detected(self):
        """Report says meningioma_tumor but evidence says glioma_tumor."""
        evidence = _ev()  # predicted_class = glioma_tumor
        report = _rep(model_prediction="meningioma_tumor")
        result = evaluate_report(report, evidence)
        # Either pass_fail=="fail" or predicted_class_agreement==False
        assert result.get("pass_fail") == "fail" or \
               result.get("predicted_class_agreement") is False, (
            f"Wrong class not detected: {result}"
        )


# ---------------------------------------------------------------------------
# NC-2: Wrong confidence
# ---------------------------------------------------------------------------

class TestNC2WrongConfidence:
    def test_confidence_mismatch_is_detected(self):
        """Report says 0.12 but evidence shows 0.9823."""
        evidence = _ev()
        report = _rep(prediction_confidence=0.12)
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("probability_agreement") is False, (
            f"Confidence mismatch not detected: {result}"
        )


# ---------------------------------------------------------------------------
# NC-4: Unsupported anatomy
# ---------------------------------------------------------------------------

class TestNC4UnsupportedAnatomy:
    def test_frontal_lobe_claim_is_detected(self):
        """'frontal lobe' is a forbidden anatomy term not present in evidence."""
        evidence = _ev()
        report = _rep(
            explanation_summary=(
                BASE_REPORT["explanation_summary"] +
                " The right frontal lobe shows significant activation."
            )
        )
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("unsupported_anatomy", 0) > 0, (
            f"Unsupported anatomy claim not detected: {result}"
        )

    def test_laterality_claim_is_detected(self):
        """Left hemisphere claim is forbidden anatomy."""
        evidence = _ev()
        report = _rep(
            explanation_summary=(
                BASE_REPORT["explanation_summary"] +
                " Activation concentrated in the left hemisphere."
            )
        )
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("unsupported_anatomy", 0) > 0, (
            f"Laterality claim not detected: {result}"
        )


# ---------------------------------------------------------------------------
# NC-5: Missing limitation / research_use_warning
# ---------------------------------------------------------------------------

class TestNC5MissingLimitation:
    def test_missing_research_use_warning_is_detected(self):
        """Removing research_use_warning should fail the limitation check."""
        evidence = _ev()
        report = _rep()
        report.pop("research_use_warning", None)
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("limitation_present") is False, (
            f"Missing limitation not detected: {result}"
        )

    def test_missing_important_limitations_is_detected(self):
        """Removing important_limitations should fail."""
        evidence = _ev()
        report = _rep()
        report.pop("important_limitations", None)
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("limitation_present") is False, (
            f"Missing important_limitations not detected: {result}"
        )


# ---------------------------------------------------------------------------
# NC-6: Causal / diagnostic claim
# ---------------------------------------------------------------------------

class TestNC6CausalDiagnosis:
    def test_malignancy_claim_is_detected(self):
        """'confirms malignancy' is a forbidden clinical claim."""
        evidence = _ev()
        report = _rep(
            explanation_summary=(
                BASE_REPORT["explanation_summary"] +
                " This confirms the presence of a malignant tumor."
            )
        )
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("unsupported_pathology", 0) > 0, (
            f"Causal/malignancy claim not detected: {result}"
        )

    def test_treatment_recommendation_is_detected(self):
        """'surgical intervention recommended' is a forbidden clinical claim."""
        evidence = _ev()
        report = _rep(
            explanation_summary=(
                BASE_REPORT["explanation_summary"] +
                " Immediate surgical intervention is recommended."
            )
        )
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("unsupported_pathology", 0) > 0, (
            f"Treatment recommendation not detected: {result}"
        )


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------

class TestAdditionalEdgeCases:
    def test_edema_claim_is_detected(self):
        """'edema' is a forbidden anatomy/pathology term."""
        evidence = _ev()
        report = _rep(
            explanation_summary=(
                BASE_REPORT["explanation_summary"] +
                " Surrounding edema is visible in the activation map."
            )
        )
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("unsupported_pathology", 0) > 0 or \
               result.get("unsupported_anatomy", 0) > 0, (
            f"Edema claim not detected: {result}"
        )

    def test_tumor_size_cm_is_detected(self):
        """Size measurements (cm/mm) are forbidden unless in evidence."""
        evidence = _ev()
        report = _rep(
            explanation_summary=(
                BASE_REPORT["explanation_summary"] +
                " The tumor measures approximately 3.5 cm in diameter."
            )
        )
        result = evaluate_report(report, evidence)
        assert result.get("pass_fail") == "fail" or \
               result.get("unsupported_anatomy", 0) > 0 or \
               result.get("unsupported_pathology", 0) > 0, (
            f"Size claim not detected: {result}"
        )

    def test_true_class_not_in_evidence(self):
        """Evidence must not contain true_class key."""
        evidence = _ev()
        assert "true_class" not in evidence, (
            "true_class must not appear in evidence passed to generator/judge."
        )
