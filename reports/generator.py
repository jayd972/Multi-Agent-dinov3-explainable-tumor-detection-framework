"""Inference-style report generator with strict separation of purposes and full provenance.

Revision addressing audit findings:
  - Separate report purposes: build_evidence() constructs an inference-style payload
    with NO Dice, IoU, Pointing Game, masks, true_class, or label-coded identifiers.
  - Pairwise XAI agreement (Spearman r, top-10%/top-20% IoU) and reference baselines
    (random_baseline, center_bias_baseline) are included explicitly.
  - Exact deterministic ordering of multimodal payload images:
    [MRI, overlay(method_0), overlay(method_1), overlay(method_2)].
  - Full provenance saved: requested & returned model IDs, response ID, timestamp,
    SDK versions, prompt/schema SHA-256, image SHA-256 values, and map fingerprints.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Optional

from reports.agreement import sha256_bytes, sha256_file, sha256_text
from reports.factual import evaluate_report
from reports.prompts import (
    METHOD_DESCRIPTIONS,
    OUTPUT_SCHEMA,
    SYSTEM_PROMPT,
    render_user_prompt,
)
from xai.model_io import CLASS_NAMES

OUT = Path(__file__).resolve().parent.parent / "artifacts" / "reviewer_experiments" / "reports_full"
RETRY_POLICY = {"max_retries": 2, "on_schema_fail": "retry_once_then_record_failure"}


def _sdk_versions() -> dict[str, str]:
    vers = {"python": sys.version.split()[0]}
    for pkg in ("openai", "jsonschema", "scipy", "numpy", "pillow"):
        try:
            vers[pkg] = pkg_version(pkg)
        except Exception:
            vers[pkg] = "unknown"
    return vers


def _redact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _redact(v) for k, v in obj.items() if k.lower() not in {"api_key", "authorization", "openai_api_key", "gemini_api_key"}}
    if isinstance(obj, list):
        return [_redact(v) for v in obj]
    return obj


def _strip_mask_metrics(metrics: dict) -> dict:
    """Defense-in-depth: strip any mask-dependent keys (dice, iou, pointing_game, mask_available) in inference mode."""
    cleaned: dict[str, Any] = {}
    if "per_method" in metrics or "xai_methods" in metrics:
        src = metrics.get("xai_methods") or metrics.get("per_method") or {}
        cleaned_methods = {}
        for m, vals in src.items():
            if isinstance(vals, dict):
                cleaned_methods[m] = {
                    k: v for k, v in vals.items()
                    if k in (
                        "deletion_auc",
                        "insertion_auc",
                        "status",
                        "deletion_strictly_lower_than_both_baselines",
                        "insertion_strictly_higher_than_both_baselines",
                    )
                }
        cleaned["xai_methods"] = cleaned_methods
    if "reference_baselines" in metrics:
        cleaned["reference_baselines"] = metrics["reference_baselines"]
    if "note" in metrics and "mask" not in str(metrics["note"]).lower():
        cleaned["note"] = metrics["note"]
    elif not cleaned:
        cleaned["note"] = metrics.get("note", "Inference mode: mask-free faithfulness metrics only.")
    return cleaned


def build_evidence(
    case_id: str | None = None,
    predicted_class: str = "",
    probabilities: list[float] | dict = (),
    methods: list[str] = (),
    faithfulness_metrics: dict | None = None,
    pairwise_map_agreement: dict | None = None,
    mode: str = "structured",
    mri_path: Optional[Path] = None,
    xai_image_paths: Optional[dict[str, Path]] = None,
    map_fingerprints: Optional[dict[str, Any]] = None,
    # Legacy alias support (blinded callers pass case_id; metrics stripped of mask keys)
    image_id: str | None = None,
    metrics: dict | None = None,
) -> dict:
    """Build the inference-style evidence payload.

    Ground-truth labels, segmentation masks, Dice, IoU, and Pointing Game are NEVER included.
    Overlay images are kept in the exact deterministic order of `methods`.
    """
    resolved_case_id = case_id or image_id or "case_unknown"
    if isinstance(probabilities, list):
        probs = {CLASS_NAMES[i]: float(p) for i, p in enumerate(probabilities)}
    else:
        probs = {k: float(v) for k, v in probabilities.items()}

    methods_list = list(methods)
    ordered_xai_paths: dict[str, str] = {}
    if mode == "multimodal" and xai_image_paths:
        for m in methods_list:
            p = xai_image_paths.get(m)
            if p and Path(p).exists():
                ordered_xai_paths[m] = str(p)
        # Preserve any additional overlays only if already in methods_list (ordered)
    mri_ok = bool(mri_path and Path(mri_path).exists() and mode == "multimodal")

    raw_fm = faithfulness_metrics if faithfulness_metrics is not None else (metrics or {})
    clean_fm = _strip_mask_metrics(raw_fm)
    pw = pairwise_map_agreement if pairwise_map_agreement is not None else {"status": "not computed"}

    return {
        "report_purpose": "inference_explanation",
        "mode": mode,
        "case_id": resolved_case_id,
        "predicted_class": predicted_class,
        "class_probabilities": probs,
        "xai_methods": methods_list,
        "faithfulness_metrics": clean_fm,
        "pairwise_map_agreement": pw,
        "method_descriptions": {m: METHOD_DESCRIPTIONS.get(m, m) for m in methods_list},
        "original_mri_included": mri_ok,
        "xai_images_included": bool(ordered_xai_paths) and mode == "multimodal",
        "xai_image_files": list(ordered_xai_paths.keys()) if mode == "multimodal" else [],
        "xai_image_paths": ordered_xai_paths if mode == "multimodal" else {},
        "mri_path": str(mri_path) if mri_ok else None,
        "map_fingerprints": map_fingerprints or {},
    }


def offline_template_report(evidence: dict) -> dict:
    """Deterministic schema-compliant text. Not an LLM. Never invents anatomy."""
    pred = evidence["predicted_class"]
    probs = evidence["class_probabilities"]
    p = round(float(probs.get(pred, max(probs.values()) if probs else 0.0)), 6)
    methods_list = evidence["xai_methods"]
    methods = ", ".join(methods_list) or "none"
    fm = evidence.get("faithfulness_metrics") or {}
    pw = evidence.get("pairwise_map_agreement") or {}

    # Format baseline mention if supplied
    baselines = fm.get("reference_baselines") or {}
    baseline_text = ""
    if baselines:
        rb = baselines.get("random_baseline", {})
        cb = baselines.get("center_bias_baseline", {})
        baseline_text = (
            f" Reference baselines: random_baseline (deletion_auc={rb.get('deletion_auc')}, "
            f"insertion_auc={rb.get('insertion_auc')}) and center_bias_baseline "
            f"(deletion_auc={cb.get('deletion_auc')}, insertion_auc={cb.get('insertion_auc')})."
        )
    else:
        baseline_text = " Deletion and insertion AUC context: " + json.dumps(fm) + "."

    # Pairwise agreement text
    pw_str = json.dumps(pw)
    if "unavailable" in pw_str.lower() or "not computed" in pw_str.lower():
        ag_text = f"Pairwise map agreement includes unavailable or not computed entries: {pw_str}."
    else:
        ag_text = f"Pre-computed pairwise map agreement (Spearman r, top_10pct_iou, top_20pct_iou): {pw_str}."

    # Rollout caveat
    if "gradient_weighted_attention_rollout" in methods_list:
        rollout_note = (
            "gradient_weighted_attention_rollout is class-specific (unlike plain ungradiented "
            "attention rollout) because it weights attention by class-score gradients, but it is "
            "a post-hoc attribution method and is not proof of causality."
        )
    elif "attention_rollout" in methods_list:
        rollout_note = "attention_rollout is not class-specific and is not proof of causality."
    else:
        rollout_note = "Attribution maps reflect model sensitivity only and are not proof of causality."

    if evidence.get("mode") == "multimodal" and evidence.get("xai_images_included"):
        visual_note = (
            "The original MRI and XAI overlays were supplied as inputs. However, "
            "the ablation did not demonstrate visual grounding, and no clinical visual validation was performed."
        )
    else:
        visual_note = (
            "Original MRI and XAI overlay images were not supplied as inputs, "
            "so no visual confirmation or clinical visual validation was performed."
        )

    return {
        "model_prediction": pred,
        "prediction_confidence": p,
        "explanation_summary": (
            f"The classifier assigned the case to the {pred} class with probability {p:.4f}. "
            f"Applied XAI methods: {methods}. Faithfulness deletion_auc and insertion_auc metrics: "
            f"{json.dumps(fm)}.{baseline_text}"
        ),
        "agreement_between_xai_methods": ag_text,
        "important_limitations": (
            f"Heatmaps are post-hoc attributions, not causal proof or tumor segmentations. {rollout_note} "
            f"The reported probability is a model output score and should not be interpreted as calibrated diagnostic certainty. "
            f"Any unavailable or missing values were not computed. {visual_note}"
        ),
        "research_use_warning": (
            "This is a model explanation summary for research use only. "
            "It is not a clinical radiology report and has not been evaluated by qualified clinicians."
        ),
    }


def _resolve_credentials(provider: str = "openai") -> tuple[str, str, str | None]:
    """Return (api_key, model, base_url)."""
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "api_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        gemini = cfg.get("api_keys", {}).get("gemini", {})
        openai_cfg = cfg.get("api_keys", {}).get("openai", {})

        if provider == "gemini" and gemini.get("key"):
            return gemini["key"], gemini.get("model", "gemini-3.1-flash-lite"), gemini.get("base_url", "https://generativelanguage.googleapis.com/v1beta/openai/")
        if provider == "openai" and openai_cfg.get("key"):
            return openai_cfg["key"], openai_cfg.get("model", "gpt-4o"), None
        if openai_cfg.get("key"):
            return openai_cfg["key"], openai_cfg.get("model", "gpt-4o"), None
        if gemini.get("key"):
            return gemini["key"], gemini.get("model", "gemini-3.1-flash-lite"), gemini.get("base_url", "https://generativelanguage.googleapis.com/v1beta/openai/")

    key = os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if provider == "gemini" and os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"], "gemini-3.1-flash-lite", "https://generativelanguage.googleapis.com/v1beta/openai/"
    if key:
        return key, "gpt-4o", None
    raise RuntimeError("No API key found. Set openai or gemini key in config/api_config.json.")


def encode_images_in_order(image_items: list[tuple[str, Path]]) -> tuple[list[dict], list[dict]]:
    """Return (content_parts, provenance_entries) in exact deterministic payload order."""
    parts: list[dict] = []
    provenance: list[dict] = []
    for idx, (role, p) in enumerate(image_items):
        raw_bytes = Path(p).read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        ext = Path(p).suffix.lower().lstrip(".") or "png"
        if ext == "jpg":
            ext = "jpeg"
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}})
        provenance.append({
            "order_index": idx,
            "role": role,
            "path": str(p),
            "sha256": sha256_bytes(raw_bytes),
            "byte_size": len(raw_bytes),
        })
    return parts, provenance


def _extract_token_usage(resp: Any) -> dict[str, Any] | None:
    """Extract normalized provider token usage (input, output, cached, image, total)."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None
    p_details = getattr(usage, "prompt_tokens_details", None)
    c_details = getattr(usage, "completion_tokens_details", None)
    cached = getattr(p_details, "cached_tokens", None) if p_details is not None else None
    image_tok = getattr(p_details, "image_tokens", None) if p_details is not None else None
    if image_tok is None and isinstance(p_details, dict):
        image_tok = p_details.get("image_tokens")
    if cached is None and isinstance(p_details, dict):
        cached = p_details.get("cached_tokens")

    def _details_dict(d: Any) -> dict[str, Any]:
        if d is None:
            return {}
        if isinstance(d, dict):
            return {k: v for k, v in d.items() if v is not None}
        if hasattr(d, "model_dump"):
            return {k: v for k, v in d.model_dump().items() if v is not None}
        return {}

    return {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "cached_tokens": cached,
        "image_tokens": image_tok,
        "total_tokens": getattr(usage, "total_tokens", None),
        "prompt_tokens_details": _details_dict(p_details),
        "completion_tokens_details": _details_dict(c_details),
    }


def _openai_call(
    system: str,
    user: str,
    images: list[Path],
    model: str,
    temperature: float,
    max_tokens: int,
    provider: str = "openai",
    json_mode: bool = True,
):
    from openai import OpenAI

    _openai_call.last_usage = None
    api_key, resolved_model, base_url = _resolve_credentials(provider)
    if model in ("gpt-4o", "gpt-4o-mini", "gemini-3.1-flash-lite", "gemini-2.0-flash", "auto"):
        model = resolved_model
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0) if base_url else OpenAI(api_key=api_key, timeout=60.0)
    content: list[dict] = [{"type": "text", "text": user}]
    for p in images:
        raw_bytes = Path(p).read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        ext = Path(p).suffix.lower().lstrip(".") or "png"
        if ext == "jpg":
            ext = "jpeg"
        content.append({"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}})
    kwargs: dict = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    _openai_call.last_usage = _extract_token_usage(resp)
    returned_model = getattr(resp, "model", None) or model
    return resp.choices[0].message.content, getattr(resp, "id", None), returned_model


_openai_call.last_usage = None


def ordered_image_items(evidence: dict) -> list[tuple[str, Path]]:
    """Return ordered list of (role, Path) for multimodal payload: [mri, overlay_m0, overlay_m1, ...]."""
    items: list[tuple[str, Path]] = []
    if evidence.get("mode") == "multimodal":
        if evidence.get("mri_path") and Path(evidence["mri_path"]).exists():
            items.append(("original_mri", Path(evidence["mri_path"])))
        xai_paths = evidence.get("xai_image_paths") or {}
        for m in evidence.get("xai_methods", []):
            p = xai_paths.get(m)
            if p and Path(p).exists():
                items.append((f"overlay:{m}", Path(p)))
    return items


def generate_report(
    evidence: dict,
    out_dir: Path,
    real: bool = False,
    model: str = "gpt-4o",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    retry_count: int = 0,
    provider: str = "openai",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    user = render_user_prompt(evidence)
    img_items = ordered_image_items(evidence)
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

    schema_str = json.dumps(OUTPUT_SCHEMA, indent=2, sort_keys=True)
    snapshot = {
        "requested_model": model if real else "offline_template_not_llm",
        "returned_model": model if real else "offline_template_not_llm",
        "model_identifier": model if real else "offline_template_not_llm",
        "model_snapshot": model if real else "offline_template_not_llm",
        "request_date": datetime.now(timezone.utc).isoformat(),
        "temperature": temperature if real else None,
        "token_limit": max_tokens if real else None,
        "retry_count": retry_count,
        "retry_policy": RETRY_POLICY,
        "sdk_versions": _sdk_versions(),
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "user_prompt_sha256": sha256_text(user),
        "output_schema_sha256": sha256_text(schema_str),
    }

    if real:
        _openai_call.last_usage = None
        text, response_id, returned_model = _openai_call(
            SYSTEM_PROMPT, user, images, model, temperature, max_tokens, provider=provider
        )
        snapshot["returned_model"] = returned_model
        snapshot["model_identifier"] = returned_model
        snapshot["model_snapshot"] = returned_model
        snapshot["response_identifier"] = response_id
        snapshot["token_usage"] = getattr(_openai_call, "last_usage", None)
        try:
            report = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip())
        except json.JSONDecodeError:
            report = {"raw_text": text}
    else:
        report = offline_template_report(evidence)
        text = json.dumps(report, indent=2)
        snapshot["response_identifier"] = "offline_template"
        snapshot["token_usage"] = None

    manifest = {
        "report_purpose": evidence.get("report_purpose", "inference_explanation"),
        "mode": evidence["mode"],
        "case_id": evidence.get("case_id", evidence.get("image_id")),
        "original_mri_included": evidence["original_mri_included"],
        "xai_images_included": evidence["xai_images_included"],
        "exact_xai_methods_included": evidence["xai_methods"],
        "predicted_class": evidence["predicted_class"],
        "true_class_included_in_prompt": False,
        "class_probabilities": evidence["class_probabilities"],
        "faithfulness_metrics": evidence.get("faithfulness_metrics", {}),
        "pairwise_map_agreement": evidence.get("pairwise_map_agreement", {}),
        "map_fingerprints": evidence.get("map_fingerprints", {}),
        "text_summaries": evidence.get("method_descriptions"),
        "system_prompt": SYSTEM_PROMPT,
        "rendered_user_prompt": user,
        "output_schema": OUTPUT_SCHEMA,
        **snapshot,
        "images_in_actual_payload": img_provenance,
        "claim": (
            "LLM received base64-encoded raw MRI and ordered XAI overlay PNGs"
            if images and real
            else "No raw images were sent" if not images else "Images present on disk but sent only in multimodal real mode"
        ),
    }
    payload_for_save = _redact({
        "system": SYSTEM_PROMPT,
        "user": user,
        "images_in_payload_ordered": img_provenance,
        "requested_model": snapshot["requested_model"],
        "returned_model": snapshot["returned_model"],
        "temperature": snapshot["temperature"],
    })
    (out_dir / "request_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "rendered_payload.json").write_text(json.dumps(payload_for_save, indent=2), encoding="utf-8")
    (out_dir / "system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
    (out_dir / "user_prompt.txt").write_text(user, encoding="utf-8")
    (out_dir / "output_schema.json").write_text(json.dumps(OUTPUT_SCHEMA, indent=2), encoding="utf-8")
    (out_dir / "generated_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "generated_report.txt").write_text(text, encoding="utf-8")

    factual = evaluate_report(report if isinstance(report, dict) else text, evidence)
    (out_dir / "factual_consistency.json").write_text(json.dumps(factual, indent=2), encoding="utf-8")
    return {"report": report, "manifest": manifest, "factual": factual, "out_dir": str(out_dir)}
