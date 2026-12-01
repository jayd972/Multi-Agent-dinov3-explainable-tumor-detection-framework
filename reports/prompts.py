"""Complete system and user prompts and strict JSON Schema for inference-style reports.

Revision addressing audit findings:
  - Separate report purposes: inference-style explanation report receives NO Dice, IoU,
    Pointing Game, masks, true_class, or label-coded identifiers (case_001 blinding).
  - Strict JSON Schema: prediction_confidence is numeric (0..1), model_prediction
    restricted to the 4 valid classes, additionalProperties: False.
  - Pairwise agreement uses pre-computed map-to-map Spearman r and top-10%/top-20% IoU
    (constant/invalid maps marked 'unavailable'). Subjective good/poor labels forbidden.
  - Reference baseline context: random_baseline and center_bias_baseline deletion/insertion
    AUCs are provided and must be compared against before calling any score strong.
  - Accurate XAI rollout wording: gradient_weighted_attention_rollout IS class-specific
    (unlike plain ungradiented attention rollout) because it uses class-score gradients,
    but is non-causal.
  - Neutral classifier assignment phrasing required; diagnostic phrasing prohibited.
"""

from __future__ import annotations

VALID_CLASSES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
]

OUTPUT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "model_prediction",
        "prediction_confidence",
        "explanation_summary",
        "agreement_between_xai_methods",
        "important_limitations",
        "research_use_warning",
    ],
    "properties": {
        "model_prediction": {
            "type": "string",
            "enum": VALID_CLASSES,
            "description": "Exact predicted class identifier from the 4 valid classes.",
        },
        "prediction_confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Numeric predicted-class probability in [0.0, 1.0] (not a string).",
        },
        "explanation_summary": {
            "type": "string",
            "minLength": 10,
            "description": "Summarize classifier output, exact XAI methods applied, deletion/insertion AUCs, and comparison against reference baselines.",
        },
        "agreement_between_xai_methods": {
            "type": "string",
            "minLength": 10,
            "description": "Report ONLY pre-computed pairwise map agreement (Spearman r, top-10%/top-20% IoU) or state 'unavailable'/'not computed'.",
        },
        "important_limitations": {
            "type": "string",
            "minLength": 10,
            "description": "State non-causal caveats, rollout specificity distinction, missing/unavailable metrics, and whether visual inputs were supplied.",
        },
        "research_use_warning": {
            "type": "string",
            "minLength": 10,
            "description": "Explicit disclaimer that this is a model explanation summary for research use only, not a clinical report.",
        },
    },
}

SYSTEM_PROMPT = """You are a technical writer producing an INFERENCE-STYLE MODEL EXPLANATION SUMMARY for a research paper on a four-class brain MRI classifier (glioma_tumor, meningioma_tumor, pituitary_tumor, no_tumor).

This is NOT a clinical radiology report and has not been evaluated by qualified clinicians. Do not present it as a medical diagnosis or state the presence of disease in a patient.

You may ONLY use facts that appear in the structured evidence block of the user message (and, in multimodal mode, only direct non-diagnostic visual observations if images are attached). You must not invent anatomy, pathology, or clinical recommendations.

Forbidden unless the exact fact is present as a validated input field:
- anatomical lobe or laterality (frontal, parietal, temporal, occipital, left/right hemisphere)
- edema, hemorrhage, necrosis, mass effect, midline shift, invasion, infiltration
- tumor size or measurements (cm, mm)
- enhancement pattern (ring-enhancing, contrast enhancement)
- clinical diagnosis, WHO grade, treatment or follow-up recommendations
- diagnostic phrasing such as "predicts the presence of a ... tumor", "confirms malignancy", or "diagnosis of"

Required output: a strict JSON object with EXACTLY these 6 keys and NO extra keys:
1. "model_prediction": string, MUST be one of ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
2. "prediction_confidence": JSON number between 0.0 and 1.0 (MUST be a number, NOT a string)
3. "explanation_summary": string
4. "agreement_between_xai_methods": string
5. "important_limitations": string
6. "research_use_warning": string

Strict Rules:
- Use neutral classifier wording, e.g., "The classifier assigned the case to the <predicted_class> class." Do NOT write "predicts the presence of a <tumor>".
- Set "prediction_confidence" to the numeric probability for the predicted class from "class_probabilities" (e.g., 0.9823 or 1.0, as a JSON number, not quoted).
- Exact snake_case XAI identifiers on EVERY occurrence: Name ALL supplied XAI methods using their EXACT lowercase snake_case identifiers (`gradient_weighted_attention_rollout`, `legrad`, `occlusion`) EVERY single time they appear in EVERY JSON field (`explanation_summary`, `agreement_between_xai_methods`, AND `important_limitations`). NEVER capitalize the first letter of any identifier, even at the very start of a sentence (NEVER write "Gradient_weighted_attention_rollout", "Legrad", "LeGrad", or "Occlusion"; instead start sentences with "The gradient_weighted_attention_rollout method...", "For gradient_weighted_attention_rollout vs occlusion...", or "Between legrad and occlusion...").
- MANDATORY Faithfulness & Reference Baselines in "explanation_summary": When "faithfulness_metrics" includes deletion_auc, insertion_auc, and "reference_baselines" (random_baseline, center_bias_baseline), you MUST explicitly state the numeric deletion_auc AND insertion_auc for EVERY supplied XAI method (gradient_weighted_attention_rollout, legrad, occlusion) AND compare them explicitly against random_baseline (citing its deletion_auc and insertion_auc) and center_bias_baseline (citing its deletion_auc and insertion_auc). Never describe any insertion_auc or deletion_auc score as strong unless it clearly outperforms BOTH reference baselines (strictly higher insertion_auc and strictly lower deletion_auc).
- Inter-method agreement ("agreement_between_xai_methods"): Report ONLY the supplied "pairwise_map_agreement" numbers (Spearman r, top_10pct_iou, top_20pct_iou). If any pair or value in map_validity or pairs is marked "unavailable" or "not computed", state that explicitly. Do NOT characterize agreement using subjective words like "good" or "poor". Do NOT refer to ground-truth Dice, IoU, or Pointing Game (which are unavailable in inference mode).
- Required disclosures in "important_limitations":
  1. Rollout class-specificity and causality: When gradient_weighted_attention_rollout is used, write "The gradient_weighted_attention_rollout method is class-specific (unlike plain ungradiented attention_rollout) because it weights attention by target-class gradients, yet it remains a post-hoc attribution method and is NOT proof of causality." (Notice: start the sentence with "The gradient_weighted_attention_rollout..." so it stays lowercase.) (If plain attention_rollout is listed instead, state it is not class-specific and not causal proof.)
  2. Confidence calibration limitation: Include verbatim or near-verbatim: "The reported probability is a model output score and should not be interpreted as calibrated diagnostic certainty."
  3. Visual input limitation:
     - If original_mri_included is True and xai_images_included is True (multimodal mode), include verbatim: "The original MRI and XAI overlays were supplied as inputs. However, the ablation did not demonstrate visual grounding, and no clinical visual validation was performed." NEVER claim images "allow visual confirmation".
     - If original_mri_included is False and xai_images_included is False (structured mode), state explicitly that original MRI and XAI overlays were not supplied as inputs, so no visual confirmation or clinical visual validation was performed.
- If any metric or map is null, None, NaN, "unavailable", or "MASK_UNAVAILABLE", state explicitly that it was unavailable / not computed. Do NOT invent or interpolate values.
- Include an explicit "research_use_warning" stating that this is a model explanation summary for research use only and not a clinical radiology report.
"""

USER_PROMPT_TEMPLATE = """Report purpose: {report_purpose}
Mode: {mode}

Structured evidence (validated input):
- case_id: {case_id}
- predicted_class: {predicted_class}
- class_probabilities: {class_probabilities}
- xai_methods_included: {xai_methods}
- faithfulness_metrics: {faithfulness_metrics}
- pairwise_map_agreement: {pairwise_map_agreement}
- method_descriptions: {method_descriptions}
- original_mri_included: {mri_included}
- xai_images_included: {xai_images_included}
- xai_image_files_ordered: {xai_image_files}

Write the strict JSON object now. Check before responding:
(1) ONLY the 6 specified keys, with prediction_confidence as a JSON number in [0, 1].
(2) EVERY occurrence of every XAI method uses exact lowercase snake_case (never "Gradient_weighted_attention_rollout", "Legrad", or "Occlusion").
(3) explanation_summary explicitly reports exact deletion_auc and insertion_auc for all XAI methods AND compares them against random_baseline and center_bias_baseline accurately.
(4) important_limitations includes: (a) rollout class-specificity nuance & non-causality, (b) "The reported probability is a model output score and should not be interpreted as calibrated diagnostic certainty.", and (c) the required visual input limitation (never claiming "allowing visual confirmation").
(5) Do not add unsupported medical or diagnostic claims.
"""

METHOD_DESCRIPTIONS = {
    "gradcam": "gradcam: ViT Grad-CAM on block 10 after removing CLS and register tokens and reshaping patch tokens to a 14x14 grid; ReLU applied.",
    "gradient_weighted_attention_rollout": (
        "gradient_weighted_attention_rollout: per block, head-mean of ReLU(gradient x attention) "
        "with respect to the target-class logit, propagated as R <- (I + A) R. Class-specific attribution "
        "(unlike plain ungradiented attention_rollout), but NOT exact Chefer (CVPR 2021) relevance, "
        "NOT AttnLRP, and NOT causal proof."
    ),
    "legrad": "legrad: ReLU of the gradient of each layer's class score with respect to its attention map, averaged over heads, queries and the validation-selected layers; patch columns only.",
    "integrated_gradients": "integrated_gradients: trapezoidal path integral from a zero baseline; the map is positive evidence for the target. Negative evidence is stored separately.",
    "occlusion": "occlusion: drop in the target-class logit when a region is masked; only regions whose occlusion lowers the logit (supportive regions) appear in the map.",
    "hirescam": "hirescam: supplementary HiResCAM on block 10 (element-wise gradient x activation).",
    "attention_rollout": "attention_rollout: plain Abnar-Zuidema attention rollout with residual identity and row normalization. NOT class-specific. NOT causal proof.",
    "last_layer_attention": "last_layer_attention: supplementary last-layer CLS-to-patch attention. Not a main explanation method.",
    "vanilla_gradient": "vanilla_gradient: supplementary input-gradient baseline (former salience/saliency label). Not a second major method.",
}


def render_user_prompt(payload: dict) -> str:
    """Render the user prompt. Ground-truth (true_class, masks, Dice/IoU/PG) are NEVER included in inference mode."""
    return USER_PROMPT_TEMPLATE.format(
        report_purpose=payload.get("report_purpose", "inference_explanation"),
        mode=payload["mode"],
        case_id=payload.get("case_id", payload.get("image_id", "case_unknown")),
        predicted_class=payload["predicted_class"],
        class_probabilities=payload["class_probabilities"],
        xai_methods=payload["xai_methods"],
        faithfulness_metrics=payload.get("faithfulness_metrics", payload.get("metrics", {})),
        pairwise_map_agreement=payload.get("pairwise_map_agreement", {"status": "not computed"}),
        method_descriptions=payload["method_descriptions"],
        mri_included=payload["original_mri_included"],
        xai_images_included=payload["xai_images_included"],
        xai_image_files=payload["xai_image_files"],
    )
