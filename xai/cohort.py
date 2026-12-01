"""The cleaned BRISC 2025 cohort used to train and test the classifier.

Rebuilds the notebook's verified cohort and fixed pHash-grouped development
split from `cleaning_metadata/clean_manifest.csv`, and refuses to continue if
either fingerprint differs from the one recorded by the training notebook
(`dinov3_unfrozen_augmentation_full_experiments_colab.ipynb`, sections 5 and 6).
pHash components are image-similarity groups, not patient identifiers.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

# Prefer the cleaned package that also ships the paired official segmentation masks.
# Classification fingerprints must still match EXPECTED below (same cohort used for training).
DEFAULT_CLEAN_ROOT = Path(
    r"C:\Users\darji\Downloads\BRISC_2025_classification_cleaned (2)\BRISC_2025_classification_cleaned"
)
CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
SPLIT_SEED = 42
VAL_FRACTION = 0.15
EXPECTED = {
    "clean_manifest_fingerprint": "d483a218daccbaab53336860ce62c175e27418153fe058add6aa05e13ee267a0",
    "split_fingerprint": "4d82eff32527e98302313d521c1c99918aec314ce92f0a29b35e168860657fc0",
    "clean_zip_sha256": "1283562ab51b3504f1da6ab7c2b4cdd8f47d5539e416e032b969b50e626b3496",
    "counts": {
        "train": {"glioma": 719, "meningioma": 867, "no_tumor": 881, "pituitary": 791},
        "validation": {"glioma": 110, "meningioma": 143, "no_tumor": 143, "pituitary": 119},
        "test": {"glioma": 252, "meningioma": 299, "no_tumor": 139, "pituitary": 300},
    },
}


class CohortError(RuntimeError):
    pass


def clean_root() -> Path:
    return Path(os.environ.get("BRISC_CLEAN_ROOT", DEFAULT_CLEAN_ROOT))


def available() -> bool:
    root = clean_root()
    return (root / "cleaning_metadata" / "clean_manifest.csv").is_file() and (root / "classification_task").is_dir()


def _grouped_holdout_indices(labels4, groups, seed, desired_fraction):
    from sklearn.model_selection import StratifiedGroupKFold

    labels4 = np.asarray(labels4, dtype=np.int64)
    groups = np.asarray(groups)
    fold_count = max(2, int(round(1.0 / desired_fraction)))
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    global_distribution = np.bincount(labels4, minlength=4) / len(labels4)
    candidates = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(np.zeros(len(labels4)), labels4, groups)):
        if set(labels4[train_idx]) != set(range(4)) or set(labels4[val_idx]) != set(range(4)):
            continue
        val_distribution = np.bincount(labels4[val_idx], minlength=4) / len(val_idx)
        size_error = abs(len(val_idx) / len(labels4) - desired_fraction)
        class_error = float(np.abs(val_distribution - global_distribution).sum())
        candidates.append((size_error + class_error, fold, train_idx, val_idx))
    if not candidates:
        raise CohortError("No grouped holdout candidate contains all four classes.")
    _, _, train_idx, val_idx = min(candidates, key=lambda item: (item[0], item[1]))
    return np.asarray(train_idx), np.asarray(val_idx)


@lru_cache(maxsize=1)
def load_cohort():
    """DataFrame with one row per image and a `partition` column (train / validation / test)."""
    import pandas as pd

    root = clean_root()
    manifest_path = root / "cleaning_metadata" / "clean_manifest.csv"
    if not available():
        raise CohortError(f"Cleaned cohort not found under {root}. Set BRISC_CLEAN_ROOT.")
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    text = "\n".join(
        f"{r.clean_relative_path}|{r.sha256_bytes}|{r.phash_component_id}"
        for r in manifest.sort_values("clean_relative_path").itertuples(index=False)
    )
    manifest_fp = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if manifest_fp != EXPECTED["clean_manifest_fingerprint"]:
        raise CohortError(f"Clean manifest fingerprint {manifest_fp} is not the reviewed cohort.")

    df = pd.DataFrame({
        "path": [str(root.joinpath(*p.split("/"))) for p in manifest["clean_relative_path"]],
        "relative_path": manifest["clean_relative_path"],
        "split": manifest["split"],
        "class_name": manifest["class"],
        "label4": [CLASS_NAMES.index(c) for c in manifest["class"]],
        "plane": manifest["plane"],
        "sha256_bytes": manifest["sha256_bytes"],
        "phash_component_id": manifest["phash_component_id"],
    }).sort_values("relative_path", ignore_index=True)

    pool = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    tr_idx, va_idx = _grouped_holdout_indices(
        pool["label4"].to_numpy(), pool["phash_component_id"].to_numpy(), SPLIT_SEED, VAL_FRACTION
    )
    parts = {
        "train": pool.iloc[tr_idx].sort_values("relative_path").reset_index(drop=True),
        "validation": pool.iloc[va_idx].sort_values("relative_path").reset_index(drop=True),
        "test": test.sort_values("relative_path").reset_index(drop=True),
    }
    rows = []
    for name, frame in parts.items():
        frame = frame.copy()
        frame["partition"] = name
        rows.append(frame)
    cohort = pd.concat(rows, ignore_index=True)
    split_text = "\n".join(
        f"{r.partition}|{r.relative_path}|{r.sha256_bytes}|{r.phash_component_id}"
        for r in cohort.sort_values(["partition", "relative_path"]).itertuples(index=False)
    )
    split_fp = hashlib.sha256(split_text.encode("utf-8")).hexdigest()
    if split_fp != EXPECTED["split_fingerprint"]:
        raise CohortError(f"Split fingerprint {split_fp} differs from the training notebook's split.")
    for name, frame in parts.items():
        counts = frame["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
        if counts != EXPECTED["counts"][name]:
            raise CohortError(f"{name} counts {counts} differ from the reviewed cohort.")
    cohort.attrs["clean_manifest_fingerprint"] = manifest_fp
    cohort.attrs["split_fingerprint"] = split_fp
    return cohort


def partition_items(name: str) -> list[tuple[str, Path]]:
    df = load_cohort()
    sub = df[df["partition"] == name]
    return [(c, Path(p)) for c, p in zip(sub["class_name"], sub["path"])]


def component_lookup() -> dict[str, str]:
    """Image stem -> pHash component id for every cohort image."""
    df = load_cohort()
    return {Path(p).stem: c for p, c in zip(df["path"], df["phash_component_id"])}


def fingerprints() -> dict:
    df = load_cohort()
    return {
        "clean_root": str(clean_root()),
        "clean_manifest_fingerprint": df.attrs["clean_manifest_fingerprint"],
        "split_fingerprint": df.attrs["split_fingerprint"],
        "expected_clean_zip_sha256": EXPECTED["clean_zip_sha256"],
        "partition_counts": {
            k: int(v) for k, v in df["partition"].value_counts().items()
        },
        "partition_phash_groups": {
            k: int(v) for k, v in df.groupby("partition")["phash_component_id"].nunique().items()
        },
        "grouping_note": "pHash components are image-similarity groups, not patient identifiers.",
    }
