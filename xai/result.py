from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np

CONSTANT_STD = 1e-12

# Explicit rejection statuses. A rejected map never enters a metric table.
REJECTED_CONSTANT_MAP = "REJECTED_CONSTANT_MAP"
REJECTED_NONFINITE_MAP = "REJECTED_NONFINITE_MAP"
REJECTED_EMPTY_MAP = "REJECTED_EMPTY_MAP"
REJECTED_NO_POSITIVE_SUPPORT = "REJECTED_NO_POSITIVE_SUPPORT"
REJECTED_ZERO_GRADIENT = "REJECTED_ZERO_GRADIENT"
REJECTED_IG_COMPLETENESS = "REJECTED_IG_COMPLETENESS"
REJECTION_STATUSES = (
    REJECTED_CONSTANT_MAP,
    REJECTED_NONFINITE_MAP,
    REJECTED_EMPTY_MAP,
    REJECTED_NO_POSITIVE_SUPPORT,
    REJECTED_ZERO_GRADIENT,
    REJECTED_IG_COMPLETENESS,
)
# A method raised an unexpected exception (not a map rejection).
METHOD_FAILED = "METHOD_FAILED"
# Rejections that indicate a structural fault (wrong layer, broken hook): the final run stops at once.
FATAL_REJECTIONS = {REJECTED_ZERO_GRADIENT}


class MapRejected(RuntimeError):
    """An attribution map that must not be scored. `status` is one of REJECTION_STATUSES."""

    def __init__(self, status: str, message: str, details: dict | None = None):
        if status not in REJECTION_STATUSES:
            raise ValueError(f"unknown rejection status {status}")
        super().__init__(f"{status}: {message}")
        self.status = status
        self.details = details or {}


def check_map(method: str, heat) -> None:
    """Raise MapRejected for empty, non-finite or constant maps."""
    heat = np.asarray(heat, dtype=np.float32)
    if heat.size == 0:
        raise MapRejected(REJECTED_EMPTY_MAP, f"{method}: empty attribution map")
    if not np.isfinite(heat).all():
        raise MapRejected(REJECTED_NONFINITE_MAP, f"{method}: NaN/Inf in attribution map")
    if float(np.std(heat)) < CONSTANT_STD:
        raise MapRejected(REJECTED_CONSTANT_MAP, f"{method}: constant attribution map")


@dataclass
class MethodConfig:
    method: str
    algorithm: str
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "algorithm": self.algorithm, **self.extras}


@dataclass
class ExplanationResult:
    method: str
    algorithm: str
    original_attribution: np.ndarray
    normalized_map: np.ndarray
    target_class: int
    predicted_class: int
    class_probabilities: list[float]
    input_hw: tuple[int, int]
    attribution_hw: tuple[int, int]
    config: dict[str, Any]
    runtime_s: float
    warning: Optional[str] = None
    positive_map: Optional[np.ndarray] = None
    negative_map: Optional[np.ndarray] = None
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        check_map(self.method, self.original_attribution)
        check_map(self.method, self.normalized_map)

    def to_serializable(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("original_attribution", "normalized_map", "positive_map", "negative_map"):
            arr = d.get(key)
            if isinstance(arr, np.ndarray):
                d[key] = arr.tolist()
        return d
