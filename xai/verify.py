"""Gate: the loaded checkpoint must reproduce the notebook's held-out test metrics before any XAI run."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from xai.model_io import EXPECTED_TEST_METRICS, get_processor, load_trained_model
from xai.tokens import force_eager_attention

ACC_TOL = 1.5 / 990
F1_TOL = 0.002


def _predict_all(model, processor, items, device, batch_size: int):
    preds, probs = [], []
    for i in range(0, len(items), batch_size):
        imgs = [Image.open(p).convert("RGB") for _lab, p in items[i : i + batch_size]]
        pv = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            pr = torch.softmax(model(pixel_values=pv), dim=1).cpu().numpy()
        probs.append(pr)
        preds.extend(pr.argmax(1).tolist())
    return np.asarray(preds), np.concatenate(probs)


def verify_checkpoint(out_dir: Path, batch_size: int = 32, strict: bool = True) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    from xai.cohort import CLASS_NAMES, fingerprints, partition_items

    t0 = time.time()
    model, info = load_trained_model()
    processor = get_processor()
    device = next(model.parameters()).device
    items = partition_items("test")
    y = np.asarray([CLASS_NAMES.index(lab) for lab, _p in items])
    pred_default, probs = _predict_all(model, processor, items, device, batch_size)
    force_eager_attention(model.backbone)
    pred_eager, probs_eager = _predict_all(model, processor, items, device, batch_size)

    acc = float(accuracy_score(y, pred_default))
    f1 = float(f1_score(y, pred_default, average="macro"))
    ok = (
        len(items) == EXPECTED_TEST_METRICS["n_images"]
        and abs(acc - EXPECTED_TEST_METRICS["accuracy"]) <= ACC_TOL
        and abs(f1 - EXPECTED_TEST_METRICS["macro_f1"]) <= F1_TOL
        and bool(np.all(pred_default == pred_eager))
    )
    report = {
        "passed": bool(ok),
        "n_images": len(items),
        "accuracy": acc,
        "macro_f1": f1,
        "expected": EXPECTED_TEST_METRICS,
        "tolerance": {"accuracy": ACC_TOL, "macro_f1": F1_TOL},
        "eager_attention_predictions_identical": bool(np.all(pred_default == pred_eager)),
        "eager_max_abs_prob_diff": float(np.abs(probs - probs_eager).max()),
        "confusion_matrix": confusion_matrix(y, pred_default).tolist(),
        "class_order": CLASS_NAMES,
        "checkpoint": {k: info[k] for k in ("checkpoint_path", "checkpoint_sha256", "model_id", "model_revision")},
        "checkpoint_metadata": info.get("checkpoint_metadata"),
        "cohort": fingerprints(),
        "device": str(device),
        "runtime_s": time.time() - t0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame({
        "image_id": [p.stem for _l, p in items],
        "true_label": [lab for lab, _p in items],
        "predicted": [CLASS_NAMES[i] for i in pred_default],
        **{f"p_{c}": probs[:, k] for k, c in enumerate(CLASS_NAMES)},
    }).to_csv(out_dir / "checkpoint_test_predictions.csv", index=False)
    (out_dir / "checkpoint_verification.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if strict and not ok:
        raise SystemExit(
            f"Checkpoint verification FAILED: accuracy {acc:.6f}, macro F1 {f1:.6f} "
            f"(expected {EXPECTED_TEST_METRICS}). Do not run XAI with this model."
        )
    return report


def require_verified(out_dir: Path) -> dict:
    """Stop unless a passing verification exists for the checkpoint that is loaded now."""
    from xai.model_io import DEFAULT_CKPT, checkpoint_sha256

    path = out_dir / "checkpoint_verification.json"
    if not path.exists():
        raise SystemExit(f"No checkpoint verification at {path}. Run `python -m xai verify-checkpoint` first.")
    rep = json.loads(path.read_text(encoding="utf-8"))
    if not rep.get("passed") or rep["checkpoint"]["checkpoint_sha256"] != checkpoint_sha256(DEFAULT_CKPT):
        raise SystemExit("Checkpoint verification missing, failed, or for a different checkpoint. Re-run verify-checkpoint.")
    return rep
