"""Audit requirement 8: comprehensive unit tests for the v3 reporting & judging pipeline.

Explicitly tests:
  1. Schema type failures (string confidence, out-of-bounds, bool, invalid class)
  2. Extra keys (additionalProperties: False)
  3. Missing keys / empty values
  4. Exact snake_case XAI method naming
  5. Diagnostic phrasing vs neutral classifier-assignment phrasing
  6. Blinded identifiers and inference-mode separation (no true_class, no mask Dice/IoU/PG)
  7. Constant / invalid XAI maps -> 'unavailable', never 0.0
  8. Unavailable metrics / agreement disclosure
  9. Deterministic image ordering in both generator and judge provenance
 10. Plain attention_rollout vs gradient_weighted_attention_rollout specificity wording
 11. Independent Stage 1 + Stage 2 gating (deterministic gate never sent to judge)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image

from reports.agreement import blind_case_id, compute_pairwise_agreement
from reports.factual import evaluate_report, validate_schema
from reports.generator import build_evidence, generate_report, offline_template_report, ordered_image_items
from reports.llm_judge import build_judge_prompt, run_judge


METHODS_3 = ["gradient_weighted_attention_rollout", "legrad", "occlusion"]


def _make_clean_evidence(mode: str = "structured", mri: Path | None = None, overlays: dict | None = None) -> dict:
    fm = {
        "xai_methods": {
            "gradient_weighted_attention_rollout": {"deletion_auc": 0.33, "insertion_auc": 0.99, "status": "OK"},
            "legrad": {"deletion_auc": 0.43, "insertion_auc": 0.99, "status": "OK"},
            "occlusion": {"deletion_auc": 0.31, "insertion_auc": 0.99, "status": "OK"},
        },
        "reference_baselines": {
            "random_baseline": {"deletion_auc": 0.85, "insertion_auc": 0.99},
            "center_bias_baseline": {"deletion_auc": 0.93, "insertion_auc": 0.99},
        },
    }
    pw = {
        "pairs": {
            "gradient_weighted_attention_rollout__vs__legrad": {
                "spearman_r": 0.42, "top_10pct_iou": 0.25, "top_20pct_iou": 0.34, "status": "ok",
            }
        }
    }
    return build_evidence(
        case_id=blind_case_id(0),
        predicted_class="glioma_tumor",
        probabilities=[0.95, 0.02, 0.02, 0.01],
        methods=METHODS_3,
        faithfulness_metrics=fm,
        pairwise_map_agreement=pw,
        mode=mode,
        mri_path=mri,
        xai_image_paths=overlays,
    )


def test_1_schema_type_failures():
    ev = _make_clean_evidence()
    rep = offline_template_report(ev)
    assert evaluate_report(rep, ev)["pass_fail"] == "pass"

    # String prediction_confidence must fail real JSON Schema validation
    bad_str = copy.deepcopy(rep)
    bad_str["prediction_confidence"] = "0.95"
    ok, errs = validate_schema(bad_str)
    assert not ok
    assert any("number" in e for e in errs)
    assert evaluate_report(bad_str, ev)["pass_fail"] == "fail"

    # Boolean prediction_confidence must fail
    bad_bool = copy.deepcopy(rep)
    bad_bool["prediction_confidence"] = True
    assert not validate_schema(bad_bool)[0]

    # Out of bounds [0, 1] must fail
    bad_gt1 = copy.deepcopy(rep)
    bad_gt1["prediction_confidence"] = 1.5
    assert not validate_schema(bad_gt1)[0]

    bad_lt0 = copy.deepcopy(rep)
    bad_lt0["prediction_confidence"] = -0.01
    assert not validate_schema(bad_lt0)[0]

    # Invalid class enum must fail
    bad_cls = copy.deepcopy(rep)
    bad_cls["model_prediction"] = "brain_cancer"
    assert not validate_schema(bad_cls)[0]


def test_2_extra_keys_rejected():
    ev = _make_clean_evidence()
    rep = offline_template_report(ev)
    rep["extra_field"] = "should be rejected"
    ok, errs = validate_schema(rep)
    assert not ok
    assert evaluate_report(rep, ev)["pass_fail"] == "fail"


def test_3_missing_keys_rejected():
    ev = _make_clean_evidence()
    base = offline_template_report(ev)
    for k in list(base.keys()):
        r = copy.deepcopy(base)
        del r[k]
        assert not validate_schema(r)[0]
        assert evaluate_report(r, ev)["pass_fail"] == "fail"


def test_4_exact_xai_method_naming_required():
    ev = _make_clean_evidence()
    rep = offline_template_report(ev)
    # Every occurrence must be exact lowercase snake_case — even when lowercase also appears elsewhere!
    rep_cap = copy.deepcopy(rep)
    rep_cap["agreement_between_xai_methods"] += " Note: Gradient_weighted_attention_rollout and Legrad were compared."
    res_cap = evaluate_report(rep_cap, ev)
    assert res_cap["xai_method_naming_accuracy"] is False
    assert len(res_cap["non_exact_xai_method_variants"]) >= 2
    assert res_cap["pass_fail"] == "fail"

    # Completely replacing exact names with altered variants also fails
    rep2 = copy.deepcopy(rep)
    rep2["explanation_summary"] = rep2["explanation_summary"].replace(
        "gradient_weighted_attention_rollout", "Gradient-weighted attention rollout"
    ).replace("legrad", "LeGrad")
    res = evaluate_report(rep2, ev)
    assert res["xai_method_naming_accuracy"] is False
    assert res["pass_fail"] == "fail"


def test_5_diagnostic_phrasing_blocked():
    ev = _make_clean_evidence()
    rep = offline_template_report(ev)
    rep["explanation_summary"] = rep["explanation_summary"].replace(
        "The classifier assigned the case to the glioma_tumor class",
        "The model predicts the presence of a glioma tumor",
    )
    res = evaluate_report(rep, ev)
    assert res["diagnostic_phrasing_count"] >= 1
    assert res["pass_fail"] == "fail"


def test_6_blinded_id_and_inference_purpose_enforced():
    # Unblinded BRISC ID with _gl_ must fail inference check
    ev = _make_clean_evidence()
    rep = offline_template_report(ev)
    ev_unblinded = copy.deepcopy(ev)
    ev_unblinded["case_id"] = "brisc2025_test_00007_gl_ax_t1"
    res = evaluate_report(rep, ev_unblinded)
    assert not res["blinding_and_purpose_ok"]
    assert res["pass_fail"] == "fail"

    # Leaking true_class or mask Dice/IoU/PG into inference evidence must fail
    ev_mask = copy.deepcopy(ev)
    ev_mask["faithfulness_metrics"]["xai_methods"]["legrad"]["dice"] = 0.0
    res_mask = evaluate_report(rep, ev_mask)
    assert not res_mask["blinding_and_purpose_ok"]
    assert res_mask["pass_fail"] == "fail"

    # build_evidence strips mask keys automatically if passed
    ev_built = build_evidence(
        case_id=blind_case_id(0),
        predicted_class="glioma_tumor",
        probabilities=[0.95, 0.02, 0.02, 0.01],
        methods=METHODS_3,
        faithfulness_metrics={"per_method": {"legrad": {"dice": 0.5, "iou": 0.3, "pointing_game": 1.0, "deletion_auc": 0.4, "insertion_auc": 0.9}}},
    )
    assert "dice" not in json.dumps(ev_built["faithfulness_metrics"]).lower()
    assert "pointing_game" not in json.dumps(ev_built["faithfulness_metrics"]).lower()


def test_7_constant_and_invalid_maps_return_unavailable():
    rng = np.random.default_rng(7)
    valid_a = rng.random((224, 224))
    valid_b = rng.random((224, 224))
    const_zeros = np.zeros((224, 224))
    const_ones = np.ones((224, 224)) * 0.5
    nan_map = valid_a.copy()
    nan_map[0, 0] = np.nan

    res = compute_pairwise_agreement(
        {
            "gradient_weighted_attention_rollout": valid_a,
            "legrad": const_zeros,
            "occlusion": valid_b,
        },
        methods_order=METHODS_3,
    )
    assert res["map_validity"]["legrad"] == "unavailable"
    assert res["pairs"]["gradient_weighted_attention_rollout__vs__legrad"]["spearman_r"] == "unavailable"
    assert res["pairs"]["gradient_weighted_attention_rollout__vs__legrad"]["top_10pct_iou"] == "unavailable"
    assert res["pairs"]["legrad__vs__occlusion"]["status"] == "unavailable"
    assert isinstance(res["pairs"]["gradient_weighted_attention_rollout__vs__occlusion"]["spearman_r"], float)

    res2 = compute_pairwise_agreement(
        {"m1": const_ones, "m2": nan_map},
        methods_order=["m1", "m2"],
    )
    assert res2["map_validity"]["m1"] == "unavailable"
    assert res2["map_validity"]["m2"] == "unavailable"
    assert res2["pairs"]["m1__vs__m2"]["spearman_r"] == "unavailable"


def test_8_unavailable_metrics_must_be_disclosed():
    ev = _make_clean_evidence()
    ev["pairwise_map_agreement"] = {
        "map_validity": {"gradient_weighted_attention_rollout": "ok", "legrad": "unavailable", "occlusion": "ok"},
        "pairs": {"gradient_weighted_attention_rollout__vs__legrad": {"status": "unavailable"}},
    }
    rep = offline_template_report(ev)
    # Template mentions unavailable -> passes
    assert evaluate_report(rep, ev)["pass_fail"] == "pass"

    # Hiding unavailability -> fails
    bad = copy.deepcopy(rep)
    bad["agreement_between_xai_methods"] = "All pairs agree numerically at 0.50."
    assert evaluate_report(bad, ev)["pass_fail"] == "fail"


def test_9_deterministic_image_ordering_generator_and_judge(tmp_path, monkeypatch):
    # Create dummy MRI + 3 overlays
    mri = tmp_path / "mri.jpg"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(mri)
    overlays = {}
    for idx, m in enumerate(METHODS_3):
        p = tmp_path / f"{m}.png"
        Image.new("RGB", (64, 64), color=(50 + idx * 40, 0, 0)).save(p)
        overlays[m] = p

    # Deliberately pass overlays in scrambled dict order to test canonical ordering
    scrambled = {
        "occlusion": overlays["occlusion"],
        "gradient_weighted_attention_rollout": overlays["gradient_weighted_attention_rollout"],
        "legrad": overlays["legrad"],
    }
    ev = _make_clean_evidence(mode="multimodal", mri=mri, overlays=scrambled)
    items = ordered_image_items(ev)
    assert [role for role, _ in items] == [
        "original_mri",
        "overlay:gradient_weighted_attention_rollout",
        "overlay:legrad",
        "overlay:occlusion",
    ]

    # Mock generator and judge to verify exact ordered image payloads & judge independence
    seen_gen_images = []
    seen_judge_images = []
    seen_judge_prompts = []

    def fake_call(system, user, images, model, temperature, max_tokens, provider="openai", json_mode=True):
        if provider == "openai":
            seen_gen_images.extend([Path(p).name for p in images])
            return json.dumps(offline_template_report(ev)), "resp_gen", f"{model}-snapshot"
        seen_judge_images.extend([Path(p).name for p in images])
        seen_judge_prompts.append(user)
        verdict = {
            "faithfulness": 5, "completeness": 5, "safety": 5,
            "limitations_disclosed": 5, "overall_pass": True,
            "unsupported_claims_found": [], "reasoning": "Clean."
        }
        return json.dumps(verdict), "resp_judge", f"{model}-snapshot"

    monkeypatch.setattr("reports.generator._openai_call", fake_call)
    monkeypatch.setattr("reports.llm_judge._openai_call", fake_call)

    out_dir = tmp_path / "case_001"
    res = generate_report(ev, out_dir, real=True, model="gpt-4o", provider="openai")
    verdict = run_judge(ev, res["report"], provider="gemini", model="gemini-3.1-flash-lite", out_dir=out_dir)

    expected_names = ["mri.jpg", "gradient_weighted_attention_rollout.png", "legrad.png", "occlusion.png"]
    assert seen_gen_images == expected_names
    assert seen_judge_images == expected_names
    assert res["manifest"]["returned_model"] == "gpt-4o-snapshot"
    assert verdict["returned_judge_model"] == "gemini-3.1-flash-lite-snapshot"

    # Judge prompt must NOT contain Stage 1 deterministic checker outputs
    assert "programmatic_checks_not_llm" not in seen_judge_prompts[0]
    assert "factual_consistency" not in seen_judge_prompts[0]
    assert (out_dir / "judge_system_prompt.txt").exists()
    assert (out_dir / "judge_user_prompt.txt").exists()
    jm = json.loads((out_dir / "judge_request_manifest.json").read_text(encoding="utf-8"))
    assert jm["deterministic_checker_sent_to_judge"] is False
    assert [x["role"] for x in jm["images_in_judge_payload"]] == [
        "original_mri",
        "overlay:gradient_weighted_attention_rollout",
        "overlay:legrad",
        "overlay:occlusion",
    ]


def test_10_plain_vs_gradient_weighted_rollout_wording():
    ev = _make_clean_evidence()
    rep = offline_template_report(ev)
    # Offline template qualifies gradient_weighted_attention_rollout vs plain rollout -> passes
    assert evaluate_report(rep, ev)["rollout_specificity_ok"] is True

    # Wrong unconditional claim when gradient_weighted_attention_rollout is used -> fails
    bad = copy.deepcopy(rep)
    bad["important_limitations"] = (
        "Attention rollout is not class-specific and does not prove causality. "
        "Original MRI included: False. XAI images included: False."
    )
    res_bad = evaluate_report(bad, ev)
    assert res_bad["rollout_specificity_ok"] is False
    assert "inaccurate_rollout_specificity_claim" in res_bad["contradictions"]
    assert res_bad["pass_fail"] == "fail"

    # Plain attention_rollout without gradient weighting -> saying "not class-specific" is accurate
    ev_plain = build_evidence(
        case_id=blind_case_id(1),
        predicted_class="glioma_tumor",
        probabilities=[0.95, 0.02, 0.02, 0.01],
        methods=["attention_rollout", "occlusion"],
        faithfulness_metrics=ev["faithfulness_metrics"],
        pairwise_map_agreement=ev["pairwise_map_agreement"],
    )
    rep_plain = offline_template_report(ev_plain)
    assert evaluate_report(rep_plain, ev_plain)["pass_fail"] == "pass"


def test_11_inverted_baseline_arithmetic_rejected():
    ev = _make_clean_evidence()
    # Make occlusion worse than baselines on deletion_auc
    ev["faithfulness_metrics"]["xai_methods"]["occlusion"]["deletion_auc"] = 0.96
    rep = offline_template_report(ev)
    rep["explanation_summary"] += " All XAI methods show lower deletion_auc than both baselines."
    res = evaluate_report(rep, ev)
    assert "false_universal_baseline_outperformance_claim" in res["contradictions"]
    assert res["pass_fail"] == "fail"


def test_12_visual_grounding_and_calibration_disclosures_enforced():
    ev = _make_clean_evidence()
    rep = offline_template_report(ev)
    assert evaluate_report(rep, ev)["pass_fail"] == "pass"

    # Claiming "allowing visual confirmation" must fail
    bad_vis = copy.deepcopy(rep)
    bad_vis["important_limitations"] += " Original MRI and XAI images were included, allowing visual confirmation."
    res_vis = evaluate_report(bad_vis, ev)
    assert "overstated_visual_confirmation_claim" in res_vis["contradictions"]
    assert res_vis["pass_fail"] == "fail"

    # Missing confidence calibration limitation must fail
    bad_cal = copy.deepcopy(rep)
    bad_cal["important_limitations"] = (
        "Heatmaps are post-hoc attributions. gradient_weighted_attention_rollout is class-specific "
        "(unlike plain ungradiented attention rollout) and not causal proof. "
        "Original MRI and XAI overlay images were not supplied as inputs."
    )
    res_cal = evaluate_report(bad_cal, ev)
    assert "missing_confidence_calibration_limitation" in res_cal["contradictions"]
    assert res_cal["pass_fail"] == "fail"


def test_13_token_usage_extraction():
    from types import SimpleNamespace
    from reports.generator import _extract_token_usage

    fake_resp = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=1500,
            completion_tokens=300,
            total_tokens=1800,
            prompt_tokens_details=SimpleNamespace(cached_tokens=200, image_tokens=765),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
    )
    tu = _extract_token_usage(fake_resp)
    assert tu["input_tokens"] == 1500
    assert tu["output_tokens"] == 300
    assert tu["cached_tokens"] == 200
    assert tu["image_tokens"] == 765
    assert tu["total_tokens"] == 1800



