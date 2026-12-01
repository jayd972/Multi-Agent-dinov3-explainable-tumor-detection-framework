"""Image/mask pairing from `cleaning_metadata/segmentation_manifest.csv`, with file-level verification.

The manifest is the only source of image-mask pairs for paper runs; no directory is searched.
Every tumor image must have exactly one manifest row with the same split and filename stem, and
the classification image, segmentation image and mask are verified by SHA-256, decoded pixels,
dimensions, binarized foreground and non-empty foreground. Any mismatch raises `IntegrityError`.

The BRISC mask PNGs are 8-bit greyscale with soft (anti-aliased) edges. The manifest describes the
binarized mask: its `mask_foreground_pixels` equals the number of pixels >= 128 and its
`mask_unique_values` is "0;255". Foreground is therefore `value >= MASK_BINARIZE_AT` at native
resolution, before any resizing, and the binarized count must equal the manifest exactly.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

SEGMENTATION_MANIFEST = Path("cleaning_metadata") / "segmentation_manifest.csv"
TUMOR_CLASSES = ("glioma", "meningioma", "pituitary")
NON_TUMOR_CLASS = "no_tumor"
COMPONENT_PREFIX = "phash_"
MASK_BINARIZE_AT = 128
MASK_BINARIZATION = (f"foreground = 8-bit mask value >= {MASK_BINARIZE_AT} ({{0,1}} masks: value > 0), at native "
                     "resolution; then nearest-neighbour resize of the binary mask")
SEG_COLUMNS = (
    "split", "class", "stem", "classification_clean_relative_path", "segmentation_image_clean_relative_path",
    "mask_clean_relative_path", "classification_sha256_bytes", "classification_sha256_pixels",
    "official_segmentation_image_sha256_bytes", "official_segmentation_image_sha256_pixels",
    "official_image_byte_match", "official_image_decoded_pixel_match", "mask_sha256_bytes",
    "image_width", "image_height", "mask_width", "mask_height", "mask_mode", "mask_unique_values",
    "mask_foreground_pixels",
)
# Partition -> split of the cleaned package it is drawn from.
PARTITION_SPLIT = {"train": "train", "validation": "train", "test": "test"}
PAPER_EXPECTED = {
    "test": {"n_images": 990, "n_tumor": 851},
    "validation": {"n_images": 515, "n_tumor": 372},
}


class IntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    path: str
    relative_path: str
    true_label: str
    partition: str
    source_split: str
    phash_component_id: str
    image_sha256: str
    is_tumor: bool
    mask_path: Optional[str] = None
    mask_sha256: Optional[str] = None
    segmentation_image_path: Optional[str] = None
    mask_foreground_pixels: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode(data: bytes) -> tuple[np.ndarray, str]:
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return np.asarray(im).copy(), im.mode


def _truthy(v) -> bool:
    return str(v).strip().lower() in {"true", "1"}


def load_segmentation_manifest(root: Path):
    import pandas as pd

    path = Path(root) / SEGMENTATION_MANIFEST
    if not path.is_file():
        raise IntegrityError(f"Segmentation manifest not found: {path}")
    seg = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in SEG_COLUMNS if c not in seg.columns]
    if missing:
        raise IntegrityError(f"Segmentation manifest lacks columns {missing}")
    for cols in (["split", "stem"], ["stem"], ["mask_clean_relative_path"], ["classification_clean_relative_path"]):
        dup = seg[seg.duplicated(cols, keep=False)]
        if len(dup):
            raise IntegrityError(f"Segmentation manifest has duplicate {cols}: {dup[cols].head(5).to_dict('records')}")
    return seg


def validate_components(frame, cluster_col: str = "phash_component_id", label_col: str = "true_label",
                        id_col: str = "image_id") -> dict:
    """Every image needs a real pHash component id, and a component must not span classes."""
    if cluster_col not in frame.columns:
        raise IntegrityError(f"Column {cluster_col} is missing; every image needs a pHash component id")
    ids = frame[cluster_col]
    bad = frame[ids.isna() | ~ids.astype(str).str.startswith(COMPONENT_PREFIX)]
    if len(bad):
        raise IntegrityError(
            f"{len(bad)} rows lack a real pHash component id (e.g. {bad[id_col].astype(str).head(5).tolist()})"
        )
    per = frame.groupby(cluster_col)[label_col].nunique()
    mixed = per[per > 1]
    if len(mixed):
        raise IntegrityError(f"{len(mixed)} pHash components span several classes: {mixed.index[:5].tolist()}")
    return {"n_components": int(per.size), "mixed_class_components": 0}


def verify_pair_files(root: Path, row, seg_row) -> dict:
    """Byte hashes, decoded-pixel identity, dimensions, binary mask values and non-empty foreground."""
    root = Path(root)
    stem = Path(row.relative_path).stem
    cls_path = root / row.relative_path
    seg_img_path = root / seg_row.segmentation_image_clean_relative_path
    mask_path = root / seg_row.mask_clean_relative_path
    for p in (cls_path, seg_img_path, mask_path):
        if not p.is_file():
            raise IntegrityError(f"{stem}: file not found {p}")
    cls_bytes = cls_path.read_bytes()
    cls_sha = sha256_bytes(cls_bytes)
    if not (cls_sha == seg_row.classification_sha256_bytes == row.sha256_bytes):
        raise IntegrityError(f"{stem}: classification image SHA-256 {cls_sha} disagrees with the manifests")
    seg_bytes = seg_img_path.read_bytes()
    if sha256_bytes(seg_bytes) != seg_row.official_segmentation_image_sha256_bytes:
        raise IntegrityError(f"{stem}: segmentation image SHA-256 disagrees with the manifest")
    if seg_row.classification_sha256_pixels != seg_row.official_segmentation_image_sha256_pixels:
        raise IntegrityError(f"{stem}: manifest pixel hashes of classification and segmentation images differ")
    if not (_truthy(seg_row.official_image_byte_match) and _truthy(seg_row.official_image_decoded_pixel_match)):
        raise IntegrityError(f"{stem}: manifest flags the segmentation image as not identical")
    cls_px, _ = _decode(cls_bytes)
    seg_px, _ = _decode(seg_bytes)
    if cls_px.shape != seg_px.shape or not np.array_equal(cls_px, seg_px):
        raise IntegrityError(f"{stem}: decoded pixels of classification and segmentation images differ")
    mask_bytes = mask_path.read_bytes()
    mask_sha = sha256_bytes(mask_bytes)
    if mask_sha != seg_row.mask_sha256_bytes:
        raise IntegrityError(f"{stem}: mask SHA-256 {mask_sha} disagrees with the manifest")
    mask, mode = _decode(mask_bytes)
    if mode != seg_row.mask_mode:
        raise IntegrityError(f"{stem}: mask mode {mode} != manifest {seg_row.mask_mode}")
    if mask.ndim != 2:
        raise IntegrityError(f"{stem}: mask is not single-channel ({mask.shape})")
    ih, iw = cls_px.shape[:2]
    mh, mw = mask.shape
    want = (int(seg_row.image_height), int(seg_row.image_width), int(seg_row.mask_height), int(seg_row.mask_width))
    if (ih, iw, mh, mw) != want or (ih, iw) != (mh, mw):
        raise IntegrityError(f"{stem}: image {ih}x{iw} / mask {mh}x{mw} disagree with each other or the manifest {want}")
    if mask.dtype != np.uint8:
        raise IntegrityError(f"{stem}: mask is not 8-bit ({mask.dtype})")
    binary = binarize_mask(mask)
    values = sorted(int(v) * 255 for v in np.unique(binary))
    if values != sorted(int(v) for v in str(seg_row.mask_unique_values).split(";") if v != ""):
        raise IntegrityError(f"{stem}: binarized mask values {values} != manifest {seg_row.mask_unique_values}")
    fg = int(binary.sum())
    if fg == 0:
        raise IntegrityError(f"{stem}: tumor mask has no foreground")
    if fg != int(seg_row.mask_foreground_pixels):
        raise IntegrityError(f"{stem}: mask foreground {fg} (>= {MASK_BINARIZE_AT}) != manifest "
                             f"{seg_row.mask_foreground_pixels}")
    return {"mask_path": str(mask_path), "mask_sha256": mask_sha, "segmentation_image_path": str(seg_img_path),
            "mask_foreground_pixels": fg, "image_sha256": cls_sha,
            "mask_soft_edge_pixels": int(((mask > 0) & (mask < 255)).sum()) if mask.max() > 1 else 0}


def binarize_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.max() <= 1:
        return (mask > 0).astype(np.uint8)
    return (mask >= MASK_BINARIZE_AT).astype(np.uint8)


def _expected_seg_paths(split: str, stem: str) -> tuple[str, str]:
    return f"segmentation_task/{split}/images/", f"segmentation_task/{split}/masks/{stem}.png"


def pair_records(cohort_rows, seg, root: Path, verify_files: bool = True) -> list[ImageRecord]:
    """One `ImageRecord` per cohort row; tumor rows get their verified manifest mask."""
    root = Path(root)
    seg = seg.rename(columns={"class": "seg_class"})
    by_stem = {s: r for s, r in zip(seg["stem"], seg.itertuples(index=False))}
    records = []
    for row in cohort_rows.itertuples(index=False):
        stem = Path(row.relative_path).stem
        label = row.class_name
        comp = str(row.phash_component_id or "")
        if not comp.startswith(COMPONENT_PREFIX):
            raise IntegrityError(f"{stem}: missing pHash component id")
        split = PARTITION_SPLIT.get(row.partition)
        if split is None or split != row.split:
            raise IntegrityError(f"{stem}: partition {row.partition} is not drawn from split {row.split}")
        seg_row = by_stem.get(stem)
        if label == NON_TUMOR_CLASS:
            if seg_row is not None:
                raise IntegrityError(f"{stem}: no_tumor image has a segmentation manifest entry")
            if verify_files:
                sha = sha256_bytes((root / row.relative_path).read_bytes())
                if sha != row.sha256_bytes:
                    raise IntegrityError(f"{stem}: classification image SHA-256 disagrees with clean_manifest")
            records.append(ImageRecord(stem, str(root / row.relative_path), row.relative_path, label, row.partition,
                                       row.split, comp, row.sha256_bytes, False))
            continue
        if label not in TUMOR_CLASSES:
            raise IntegrityError(f"{stem}: unknown class {label}")
        if seg_row is None:
            raise IntegrityError(f"{stem}: tumor image has no segmentation manifest entry")
        if seg_row.split != row.split or seg_row.stem != stem:
            raise IntegrityError(f"{stem}: manifest split/stem {seg_row.split}/{seg_row.stem} != {row.split}/{stem}")
        if seg_row.seg_class != label:
            raise IntegrityError(f"{stem}: manifest class {seg_row.seg_class} != {label}")
        if seg_row.classification_clean_relative_path != row.relative_path:
            raise IntegrityError(f"{stem}: manifest classification path {seg_row.classification_clean_relative_path} "
                                 f"!= cohort path {row.relative_path}")
        img_prefix, mask_rel = _expected_seg_paths(split, stem)
        seg_img_rel = seg_row.segmentation_image_clean_relative_path
        if not seg_img_rel.startswith(img_prefix) or Path(seg_img_rel).stem != stem:
            raise IntegrityError(f"{stem}: segmentation image path {seg_img_rel} is not {img_prefix}{stem}.*")
        if seg_row.mask_clean_relative_path != mask_rel:
            raise IntegrityError(f"{stem}: mask path {seg_row.mask_clean_relative_path} != {mask_rel}")
        if verify_files:
            v = verify_pair_files(root, row, seg_row)
        else:
            v = {"mask_path": str(root / mask_rel), "mask_sha256": seg_row.mask_sha256_bytes,
                 "segmentation_image_path": str(root / seg_img_rel),
                 "mask_foreground_pixels": int(seg_row.mask_foreground_pixels), "image_sha256": row.sha256_bytes}
        records.append(ImageRecord(stem, str(root / row.relative_path), row.relative_path, label, row.partition,
                                   row.split, comp, v["image_sha256"], True, v["mask_path"], v["mask_sha256"],
                                   v["segmentation_image_path"], v["mask_foreground_pixels"]))
    return records


def check_counts(records: list[ImageRecord], expected: dict | None, seg=None, partition: str | None = None) -> dict:
    n = len(records)
    n_tumor = sum(r.is_tumor for r in records)
    n_mask = sum(bool(r.mask_path) for r in records if r.is_tumor)
    ids = [r.image_id for r in records]
    if len(set(ids)) != n:
        raise IntegrityError("duplicate image ids in the partition")
    if expected:
        if n != expected["n_images"] or n_tumor != expected["n_tumor"] or n_mask != expected["n_tumor"]:
            raise IntegrityError(f"{partition}: {n} images / {n_tumor} tumor / {n_mask} masks, expected {expected}")
    if seg is not None and partition == "test":
        seg_test = set(seg.loc[seg["split"] == "test", "stem"])
        tumor = {r.image_id for r in records if r.is_tumor}
        if seg_test != tumor:
            raise IntegrityError(f"test manifest rows and test tumor images differ: "
                                 f"{sorted(seg_test ^ tumor)[:5]}")
    return {"n_images": n, "n_tumor_images": n_tumor, "n_tumor_images_with_verified_mask": n_mask}


def build_partition_records(partition: str, verify_files: bool = True, expected: dict | None = "paper",
                            root: Path | None = None, cohort_df=None) -> tuple[list[ImageRecord], dict]:
    """Verified records for one cohort partition plus an audit dict. Raises `IntegrityError` on any defect."""
    from xai import cohort

    root = Path(root or cohort.clean_root())
    df = cohort_df if cohort_df is not None else cohort.load_cohort()
    rows = df[df["partition"] == partition].sort_values("relative_path")
    seg = load_segmentation_manifest(root)
    if expected == "paper":
        expected = PAPER_EXPECTED.get(partition)
    validate_components(df.rename(columns={"class_name": "true_label", "relative_path": "image_id"}))
    records = pair_records(rows, seg, root, verify_files=verify_files)
    counts = check_counts(records, expected, seg, partition)
    audit = {
        "partition": partition,
        **counts,
        "expected": expected,
        "pairing_source": str(root / SEGMENTATION_MANIFEST),
        "segmentation_manifest_sha256": hashlib.sha256((root / SEGMENTATION_MANIFEST).read_bytes()).hexdigest(),
        "files_verified": bool(verify_files),
        "checks": [
            "exactly one manifest row per tumor image with identical split and filename stem",
            "no manifest row for no_tumor images",
            "classification image SHA-256 == segmentation_manifest == clean_manifest",
            "segmentation image SHA-256 == manifest; decoded pixels identical to the classification image",
            "mask SHA-256 == manifest; mode and dimensions match; binarized values and foreground (>= "
            f"{MASK_BINARIZE_AT}) == manifest; foreground > 0",
            "every image has a phash_ component id; no component spans classes",
        ],
        "n_components": int(rows["phash_component_id"].nunique()),
        "masks_used_for_training": False,
    }
    return records, audit


def write_integrity_audit(records: list[ImageRecord], audit: dict, out_dir: Path) -> Path:
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    part = audit["partition"]
    pd.DataFrame([r.to_dict() for r in records]).to_csv(out_dir / f"integrity_{part}_records.csv", index=False)
    path = out_dir / f"integrity_{part}.json"
    path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return path


def load_image(record: ImageRecord) -> Image.Image:
    """RGB image whose bytes are checked against the record's SHA-256."""
    data = Path(record.path).read_bytes()
    if sha256_bytes(data) != record.image_sha256:
        raise IntegrityError(f"{record.image_id}: image bytes changed since the integrity check")
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGB")


def load_mask(record: ImageRecord, size: tuple[int, int] | None = None) -> Optional[np.ndarray]:
    """Binary {0,1} mask for a tumor record (nearest-neighbour resize); None for no_tumor."""
    if not record.is_tumor:
        return None
    if not record.mask_path:
        raise IntegrityError(f"{record.image_id}: tumor record without a mask")
    data = Path(record.mask_path).read_bytes()
    if sha256_bytes(data) != record.mask_sha256:
        raise IntegrityError(f"{record.image_id}: mask bytes changed since the integrity check")
    with Image.open(io.BytesIO(data)) as im:
        binary = binarize_mask(np.asarray(im.convert("L")))
    if size is not None:
        binary = np.asarray(Image.fromarray(binary * 255).resize(size, Image.NEAREST)) > 0
    arr = np.asarray(binary, dtype=np.uint8)
    if not arr.any():
        raise IntegrityError(f"{record.image_id}: mask empty after resizing to {size}")
    return arr
