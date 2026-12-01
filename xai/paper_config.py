"""Fixed settings of the v2 XAI paper run. Every validation-selected value lives in `OUT_V2/selection`."""

from __future__ import annotations

import time
from pathlib import Path

from xai.methods import PRIMARY_METHODS, REFERENCE_BASELINES, SUPPLEMENTARY_METHODS
from xai.methods.integrated_gradients import IG_SCHEDULES, IG_STEP_CANDIDATES

ROOT = Path(__file__).resolve().parent.parent
REVIEWER_DIR = ROOT / "artifacts" / "reviewer_experiments"
LEGACY_OUT = REVIEWER_DIR / "xai_full"
OUT_V2 = REVIEWER_DIR / "xai_v2"
PILOT_OUT = OUT_V2 / "pilot_validation_200"
FINAL_OUT = OUT_V2 / "final"
SELECTION_DIRNAME = "selection"
FROZEN_SETTINGS_FILE = "FROZEN_SETTINGS.json"
SUPERSEDED_DIRNAME = "_superseded"

SELECTION_FILES = {
    "ig_steps": "ig_steps.json",
    "occlusion": "occlusion_settings.json",
    "legrad_layers": "legrad_layers.json",
    "thresholds": "thresholds.json",
}

# Methods whose rows must all be complete before any summary table is written.
REQUIRED_METHODS = list(PRIMARY_METHODS) + list(REFERENCE_BASELINES)
OPTIONAL_METHODS = list(SUPPLEMENTARY_METHODS)

# Validation selection grids. Test masks never enter any of these choices.
IG_STEPS_GRID = tuple(IG_STEP_CANDIDATES)
# "zero" = 0 in normalized input space (processor mean colour); "mean" = per-image channel mean; "blur" =
# Gaussian blur of the input.
IG_BASELINES = ("zero", "mean", "blur")
IG_SCHEDULE_GRID = tuple(IG_SCHEDULES)
IG_MIN_VALIDITY = 0.95
IG_STABILITY_MIN_SPEARMAN = 0.98
IG_CRITERION = (
    f"a (baseline, schedule, steps) candidate qualifies when >= {IG_MIN_VALIDITY:.0%} of the selection images "
    "give a valid map (completeness within tolerance on the full signed tensor and positive support) and the "
    f"median Spearman correlation between its positive map and the half-step map is >= "
    f"{IG_STABILITY_MIN_SPEARMAN}; choose the smallest qualifying step count, ties -> higher validity, then "
    "lower median normalized residual, then grid order. If none qualifies, Integrated Gradients is reported "
    "as a supplementary method (best-validity candidate, flagged) and the validity rule is not relaxed."
)
# Final-run gate: rejected maps are explicit and reported; a required method may reject at most this share.
MAX_REJECTION_RATE = 0.05
OCCLUSION_GRID = [
    {"patch_size": p, "stride": p // 2, "baseline": fill, "score": "logit"}
    for p in (8, 16, 24, 32)
    for fill in ("zero", "blur")
]
OCCLUSION_FILL_NAMES = {"zero": "mean colour (processor mean, 0 in normalized space)", "blur": "Gaussian blur"}
# Start layer s means blocks s..11 are aggregated: last 1, 2, 3, 4, 6, 8, 12 blocks.
LEGRAD_START_LAYERS = (11, 10, 9, 8, 6, 4, 0)
THRESHOLD_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))
SELECTION_CRITERION = (
    "maximize the validation mean (over valid maps) of (insertion AUC - deletion AUC) under the prespecified "
    f"insertion/deletion protocol; mask-free; a candidate rejecting more than {MAX_REJECTION_RATE:.0%} of the "
    "selection set is ineligible; ties -> first candidate in grid order"
)
THRESHOLD_CRITERION = "per method, maximize mean validation Dice over all validation tumor masks; ties -> lowest"

# Component-balanced validation samples: K pHash components per class, first image of each.
SELECTION_SALT = "xai_v2_selection"
SAMPLE_PER_CLASS = {"ig_steps": 25, "occlusion": 25, "legrad_layers": 25}
RANDOM_REPEATS = 20


class OutputGuardError(RuntimeError):
    pass


def selection_dir(out: Path = OUT_V2) -> Path:
    return Path(out) / SELECTION_DIRNAME


def guard_output(path: Path) -> Path:
    """Refuse to write anywhere inside the read-only legacy `xai_full` tree."""
    p = Path(path).resolve()
    legacy = LEGACY_OUT.resolve()
    if p == legacy or legacy in p.parents:
        raise OutputGuardError(f"{p} is inside the read-only legacy results {legacy}; write to {OUT_V2}")
    return p


def archive_existing(path: Path) -> Path | None:
    """Move an existing output into `_superseded/` next to it instead of overwriting or deleting it."""
    path = Path(path)
    if not path.exists():
        return None
    dest_dir = path.parent / SUPERSEDED_DIRNAME
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    dest = dest_dir / f"{stamp}_{path.name}"
    k = 1
    while dest.exists():
        dest = dest_dir / f"{stamp}_{k}_{path.name}"
        k += 1
    path.rename(dest)
    return dest
