"""Reproducibility record written next to every XAI result set."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "torchvision", "transformers", "numpy", "scipy", "scikit-learn", "pandas", "pillow", "matplotlib")
ROOT = Path(__file__).resolve().parent.parent


def _versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return out


def _git_commit() -> str | None:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return res.stdout.strip() or None
    except Exception:
        return None


def _processor_config() -> dict:
    from xai.fingerprint import processor_settings
    from xai.model_io import get_processor

    try:
        return processor_settings(get_processor())
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_manifest(info: dict, seeds: dict | None = None, eval_config: dict | None = None) -> dict:
    from xai import cohort
    from xai.fingerprint import code_version
    from xai.metrics import IDEL_DEFAULTS, IDEL_PROTOCOL_NAME
    from xai.methods.occlusion import BLUR_SPEC
    from xai.stats import STATISTICS_PROTOCOL

    try:
        cohort_fp = cohort.fingerprints()
    except Exception as e:
        cohort_fp = {"error": f"{type(e).__name__}: {e}"}
    return {
        "model": {
            "model_id": info.get("model_id"),
            "model_revision": info.get("model_revision"),
            "checkpoint_path": info.get("checkpoint_path"),
            "checkpoint_sha256": info.get("checkpoint_sha256"),
            "checkpoint_metadata": info.get("checkpoint_metadata"),
        },
        "class_mapping": {i: c for i, c in enumerate(info.get("class_names") or cohort.CLASS_NAMES)},
        "processor": _processor_config(),
        "cohort": cohort_fp,
        "packages": _versions(),
        "code_commit": _git_commit(),
        "code_version": code_version(),
        "seeds": seeds or {},
        "insertion_deletion": {"name": IDEL_PROTOCOL_NAME, **IDEL_DEFAULTS, "blur": BLUR_SPEC},
        "statistics": STATISTICS_PROTOCOL,
        "eval_config": eval_config or {},
    }


def write_run_manifest(out_dir: Path, info: dict, seeds: dict | None = None, eval_config: dict | None = None,
                       name: str = "run_manifest.json") -> dict:
    payload = run_manifest(info, seeds, eval_config)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload
