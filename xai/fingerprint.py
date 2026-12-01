"""Run identity: a saved map or metric row is reused only when every input that produced it matches."""

from __future__ import annotations

import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
XAI_DIR = Path(__file__).resolve().parent
NO_THRESHOLDS = "none:selection-stage"

MAP_IDENTITY_FIELDS = (
    "checkpoint_sha256",
    "image_sha256",
    "target_class",
    "model_id",
    "model_revision",
    "processor_settings",
    "method",
    "method_config",
    "code_version",
    "cohort_fingerprint",
    "threshold_fingerprint",
)


def _default(o):
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"Not JSON-serializable for a fingerprint: {type(o).__name__}")


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def digest(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_sha256(root: Path = XAI_DIR) -> str:
    """SHA-256 over every .py file of the xai package (relative path + bytes), sorted by path."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def _git(*args) -> str | None:
    try:
        res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return res.stdout.strip() if res.returncode == 0 else None
    except Exception:
        return None


@lru_cache(maxsize=1)
def code_version() -> dict:
    """`source_sha256` identifies the code; the git fields are informational (the tree may be dirty)."""
    status = _git("status", "--porcelain", "--", "xai")
    return {
        "source_sha256": source_sha256(),
        "git_commit": _git("rev-parse", "HEAD"),
        "xai_tree_dirty": bool(status) if status is not None else None,
    }


def processor_settings(processor) -> dict:
    cfg = processor.to_dict() if hasattr(processor, "to_dict") else dict(getattr(processor, "__dict__", {}))
    out = {"class": type(processor).__name__}
    for k, v in cfg.items():
        if k.startswith("_"):
            continue
        try:
            canonical_json(v)
        except TypeError:
            v = repr(v)
        out[k] = v
    return json.loads(canonical_json(out))


def threshold_fingerprint(path) -> str:
    return file_sha256(path) if path is not None and Path(path).exists() else NO_THRESHOLDS


def map_identity(**fields) -> dict:
    missing = [k for k in MAP_IDENTITY_FIELDS if k not in fields]
    extra = [k for k in fields if k not in MAP_IDENTITY_FIELDS]
    if missing or extra:
        raise ValueError(f"map identity fields missing {missing} / unexpected {extra}")
    if fields["checkpoint_sha256"] in (None, "") or fields["image_sha256"] in (None, ""):
        raise ValueError("map identity needs the checkpoint and image SHA-256")
    ident = {k: fields[k] for k in MAP_IDENTITY_FIELDS}
    cv = fields["code_version"]
    ident["code_version"] = cv["source_sha256"] if isinstance(cv, dict) else cv
    ident = json.loads(canonical_json(ident))
    return {**ident, "digest": digest(ident)}


def row_identity(map_digest: str, mask_sha256: str | None, metric_protocol: dict) -> str:
    """A metric row additionally depends on the paired mask and the metric protocol."""
    return digest({"map": map_digest, "mask_sha256": mask_sha256, "metric_protocol": metric_protocol})
