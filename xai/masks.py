"""Official BRISC segmentation mask loader.

Masks are NOT invented. If the official `segmentation_task/*/masks` tree is
absent, localization metrics are marked MASK_UNAVAILABLE.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

DEFAULT_IMAGE_ROOTS = [
    Path(r"C:\Users\darji\Downloads\BT_Images\Testing"),
    Path(r"C:\Users\darji\Downloads\BT_Images\test"),
    Path(r"C:\Users\darji\Downloads\BT_Images\Training"),
    Path(r"C:\Users\darji\Downloads\BT_Images\train"),
]

def _mask_search_roots() -> list[Path]:
    # One or more folders separated by os.pathsep (";" on Windows), e.g. train and test mask folders.
    env = os.environ.get("BRISC_MASK_ROOT", "").strip()
    roots = [Path(p.strip()) for p in env.split(os.pathsep) if p.strip()]
    try:
        from xai.cohort import clean_root

        root = clean_root()
        roots.extend(
            [
                root / "segmentation_task" / "test" / "masks",
                root / "segmentation_task" / "train" / "masks",
            ]
        )
    except Exception:
        pass
    roots.extend(
        [
            Path(
                r"C:\Users\darji\Downloads\BRISC_2025_classification_cleaned (2)"
                r"\BRISC_2025_classification_cleaned\segmentation_task\test\masks"
            ),
            Path(
                r"C:\Users\darji\Downloads\BRISC_2025_classification_cleaned (2)"
                r"\BRISC_2025_classification_cleaned\segmentation_task\train\masks"
            ),
            Path(r"C:\Users\darji\Downloads\BT_Images\segmentation_task\test\masks"),
            Path(r"C:\Users\darji\Downloads\BT_Images\segmentation_task\train\masks"),
            Path(r"C:\Users\darji\Downloads\brisc2025\segmentation_task\test\masks"),
            Path(r"C:\Users\darji\Downloads\brisc2025\segmentation_task\train\masks"),
        ]
    )
    return roots


def discover_mask_dir() -> Optional[Path]:
    for root in _mask_search_roots():
        if root.exists() and any(root.glob("*.png")):
            return root
    return None


class AmbiguousMaskError(RuntimeError):
    pass


def find_mask_for_image(image_path: Path) -> Optional[Path]:
    """Display-only lookup by filename stem. Paper runs pair masks via `xai.integrity` (manifest) instead.

    Raises `AmbiguousMaskError` if the stem matches more than one distinct file.
    """
    stem = Path(image_path).stem
    parent = Path(image_path).parent
    candidates = [d / f"{stem}.png" for d in _mask_search_roots()] + [
        parent / f"{stem}.png",
        parent.parent / "masks" / f"{stem}.png",
        parent.parent.parent / "masks" / f"{stem}.png",
        parent.parent.parent / "segmentation_task" / "test" / "masks" / f"{stem}.png",
        parent.parent.parent / "segmentation_task" / "train" / "masks" / f"{stem}.png",
    ]
    found = list(dict.fromkeys(c.resolve() for c in candidates if c.is_file()))
    if len(found) > 1:
        raise AmbiguousMaskError(f"{stem}: {len(found)} candidate masks {[str(f) for f in found]}")
    return found[0] if found else None


def load_mask(image_path: Path, size: Optional[tuple[int, int]] = None) -> Optional[np.ndarray]:
    mask_path = find_mask_for_image(image_path)
    if mask_path is None:
        return None
    from xai.integrity import binarize_mask

    binary = binarize_mask(np.array(Image.open(mask_path).convert("L")))
    if size is not None:
        binary = (np.array(Image.fromarray(binary * 255).resize(size, Image.NEAREST)) > 0).astype(np.uint8)
    return binary


def mask_status() -> dict:
    d = discover_mask_dir()
    return {
        "mask_dir": str(d) if d else None,
        "available": d is not None,
        "note": (
            "Official BRISC masks use identical basenames with .png extension "
            "under segmentation_task/{train,test}/masks/. "
            "Set BRISC_MASK_ROOT if they live elsewhere."
            if d is None
            else "Official mask directory found."
        ),
    }
