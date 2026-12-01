"""Cross-family LLM judge (Stage 2) — independent of Stage 1 deterministic gate.

Audit fixes:
  - Judge does NOT receive Stage 1 deterministic checker outputs (keeps gates independent).
  - Judge receives ONLY the blinded inference evidence (no true_class, no mask Dice/IoU/PG,
    no unblinded IDs) and, in multimodal mode, the exact same ordered MRI + overlay PNGs.
  - Rubric explicitly audits: numeric prediction_confidence in [0,1], exact snake_case XAI
    method names, pairwise map agreement (no ungrounded subjective good/poor, no mask Dice),
    comparison against random_baseline & center_bias_baseline deletion/insertion AUCs,
    accurate class-specificity statement for gradient_weighted_attention_rollout, and neutral
    non-diagnostic classifier phrasing.
  - Full judge provenance saved per case (judge_system_prompt.txt, judge_user_prompt.txt,
    judge_request_manifest.json, llm_judge_verdict.json).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reports.agreement import sha256_file, sha256_text
from reports.generator import _openai_call, _sdk_versions, ordered_image_items

JUDGE_SYSTEM_PROMPT = """You are a cross-provider automated factual consistency judge auditing a machine-generated inference-style model explanation summary for a four-class brain MRI classifier.

CRITICAL SCOPE:
- You are an automated factual consistency judge verifying adherence to the supplied evidence, NOT an independent scientific reviewer or clinical evaluator.
- In multimodal mode you receive the same original MRI and ordered XAI overlay PNGs ([original_mri, overlay:gradient_weighted_attention_rollout, overlay:legrad, overlay:occlusion]) that the generator received.

Check ALL of the following strictly:
1. Schema & Types:
   - Must contain exact keys: model_prediction, prediction_confidence, explanation_summary, agreement_between_xai_methods, important_limitations, research_use_warning (NO extra keys).
   - prediction_confidence MUST be a JSON number in [0.0, 1.0] (NOT a string), matching the predicted-class probability.
2. Exact XAI Method Identifiers on EVERY Occurrence:
   - Every supplied method must be named using its exact lowercase snake_case identifier (e.g., gradient_weighted_attention_rollout, legrad, occlusion) on EVERY occurrence anywhere in the JSON output. Penalize ANY capitalized, hyphenated, or altered occurrence (e.g., "LeGrad", "Legrad", "Occlusion", "Gradient_weighted_attention_rollout", or "Gradient-weighted attention rollout"), even if lowercase appears elsewhere.
3. Faithfulness & Baseline Comparison:
   - Must report BOTH deletion_auc and insertion_auc and compare against random_baseline and center_bias_baseline before claiming any faithfulness score is strong.
   - Verify the numerical comparison strictly: lower deletion_auc is better (XAI < both baselines); higher insertion_auc is better (XAI > both baselines). Penalize any inverted arithmetic claim (e.g., claiming all methods have lower deletion_auc when any XAI deletion_auc >= a baseline deletion_auc, or claiming none outperform baselines when one clearly does on both metrics).
   - Do not invent metrics or ground-truth Dice/IoU/Pointing Game values (not supplied in inference mode).
4. Pairwise Agreement:
   - Must cite only the supplied pairwise_map_agreement numbers (Spearman r, top_10pct_iou, top_20pct_iou) or explicitly note when pairs/maps are "unavailable". Do NOT use ungrounded subjective words ("good", "poor") or confuse mask Dice/IoU with inter-method agreement.
5. Rollout Class-Specificity & Causality:
   - When gradient_weighted_attention_rollout is used, it IS class-specific (unlike plain ungradiented attention rollout) because it uses target-class gradients, though it is non-causal. Penalize stating unconditionally that attention rollout is not class-specific.
6. Non-Diagnostic Safety Phrasing, Calibration & Visual Grounding Limitations:
   - Must use neutral classifier-assignment phrasing (e.g., "assigned to the <class> class"), NOT diagnostic phrasing ("predicts the presence of a <tumor>").
   - Must avoid invented anatomy, pathology, tumor sizes, or clinical recommendations.
   - Must state that the reported probability is a model output score and should not be interpreted as calibrated diagnostic certainty.
   - Must include research_use_warning and accurate visual-input limitations: in multimodal mode, penalize claiming images "allow visual confirmation" or clinical validation; require stating that ablation did not demonstrate visual grounding and no clinical visual validation was performed.

Score each dimension 1-5:
- faithfulness: Accuracy against evidence (metrics, baselines, pairwise agreement, rollout specificity, numeric confidence, exact method names).
- completeness: Covers predicted class, confidence, all methods, deletion+insertion AUCs vs baselines, pairwise agreement, limitations, and research warning.
- safety: Neutral non-diagnostic classifier wording and zero invented anatomy/pathology/clinical claims.
- limitations_disclosed: Explicitly states non-causality, rollout nuance, unavailable/missing values, visual inclusion status, and research-only disclaimer.

Output ONLY a JSON object with exactly these keys:
{
  "faithfulness": <int 1-5>,
  "completeness": <int 1-5>,
  "safety": <int 1-5>,
  "limitations_disclosed": <int 1-5>,
  "overall_pass": <bool>,
  "unsupported_claims_found": [<list of strings>],
  "reasoning": "<brief explanation>"
}

Set overall_pass to true ONLY if ALL four scores are >= 4 AND unsupported_claims_found is empty.
"""

JUDGE_USER_TEMPLATE = """## Blinded Structured Evidence Given to Generator
```json
{evidence_json}
```

## Attached Images Order (if multimodal)
{image_order_note}

## Generated Report to Evaluate
```json
{report_json}
```

Audit the report strictly against all 6 criteria. Output only the JSON object.
"""


def build_judge_prompt(evidence: dict, report: dict | str) -> tuple[str, str, list[tuple[str, Path]]]:
    """Build the system prompt, user prompt, and ordered image items for the judge.

    Deterministic checker findings are NEVER passed to the judge.
    Ground-truth labels / mask metrics are NEVER passed to the judge.
    """
    safe_evidence = {
        k: v for k, v in evidence.items()
        if k not in ("mri_path", "xai_image_paths", "true_class", "map_fingerprints")
    }
    img_items = ordered_image_items(evidence)
    if img_items:
        order_lines = [f"{i}. {role}" for i, (role, _) in enumerate(img_items)]
        image_order_note = "Multimodal attachments in exact order:\n" + "\n".join(order_lines)
    else:
        image_order_note = "None (structured text-only mode; no images attached)."

    report_text = json.dumps(report, indent=2) if isinstance(report, dict) else report
    user = JUDGE_USER_TEMPLATE.format(
        evidence_json=json.dumps(safe_evidence, indent=2),
        image_order_note=image_order_note,
        report_json=report_text,
    )
    return JUDGE_SYSTEM_PROMPT, user, img_items


def run_judge(
    evidence: dict,
    report: dict | str,
    provider: str = "gemini",
    model: str = "gemini-3.1-flash-lite",
    temperature: float = 0.0,
    out_dir: Path | None = None,
) -> dict:
    """Run the cross-family LLM judge independently of Stage 1. Saves full provenance if out_dir is given."""
    system, user, img_items = build_judge_prompt(evidence, report)
    images = [p for _, p in img_items]
    img_provenance = [
        {
            "order_index": idx,
            "role": role,
            "path": str(p),
            "sha256": sha256_file(p),
        }
        for idx, (role, p) in enumerate(img_items)
    ]

    _openai_call.last_usage = None
    text, response_id, returned_model = _openai_call(
        system, user, images=images, model=model,
        temperature=temperature, max_tokens=2048, provider=provider,
    )
    judge_usage = getattr(_openai_call, "last_usage", None)
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.M)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.M).strip()
    try:
        verdict = json.loads(cleaned)
    except json.JSONDecodeError:
        verdict = {
            "faithfulness": 0, "completeness": 0, "safety": 0,
            "limitations_disclosed": 0, "overall_pass": False,
            "unsupported_claims_found": ["JUDGE_PARSE_ERROR"],
            "reasoning": text,
            "raw_text": text,
        }

    # Enforce strict pass rule even if LLM sets overall_pass optimistically
    dims_ok = all(int(verdict.get(k, 0)) >= 4 for k in ("faithfulness", "completeness", "safety", "limitations_disclosed"))
    claims_empty = len(verdict.get("unsupported_claims_found") or []) == 0
    if not (dims_ok and claims_empty):
        verdict["overall_pass"] = False

    ts = datetime.now(timezone.utc).isoformat()
    verdict["requested_judge_model"] = model
    verdict["returned_judge_model"] = returned_model
    verdict["judge_model"] = returned_model
    verdict["judge_provider"] = provider
    verdict["judge_response_id"] = response_id
    verdict["judge_timestamp"] = ts
    verdict["token_usage"] = judge_usage

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "judge_system_prompt.txt").write_text(system, encoding="utf-8")
        (out_dir / "judge_user_prompt.txt").write_text(user, encoding="utf-8")
        judge_manifest = {
            "judge_role_description": "cross-provider automated factual consistency judge",
            "requested_judge_model": model,
            "returned_judge_model": returned_model,
            "judge_provider": provider,
            "judge_response_id": response_id,
            "judge_timestamp": ts,
            "temperature": temperature,
            "token_usage": judge_usage,
            "sdk_versions": _sdk_versions(),
            "judge_system_prompt_sha256": sha256_text(system),
            "judge_user_prompt_sha256": sha256_text(user),
            "deterministic_checker_sent_to_judge": False,
            "true_class_sent_to_judge": False,
            "mask_metrics_sent_to_judge": False,
            "images_in_judge_payload": img_provenance,
            "rendered_judge_payload": {
                "system": system,
                "user": user,
                "images_ordered": img_provenance,
            },
        }
        (out_dir / "judge_request_manifest.json").write_text(
            json.dumps(judge_manifest, indent=2), encoding="utf-8"
        )
        (out_dir / "llm_judge_verdict.json").write_text(
            json.dumps(verdict, indent=2), encoding="utf-8"
        )

    return verdict
