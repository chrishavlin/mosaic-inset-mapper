from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from mosaic_inset_mapper.config import GroupingConfig


@dataclass
class Fit:
    """A similarity transform from subset pixels to mosaic pixels."""

    transform: np.ndarray
    points: np.ndarray  # supporting features, in subset pixels

    @property
    def scale(self) -> float:
        return float(math.hypot(self.transform[0, 0], self.transform[1, 0]))

    @property
    def rotation_deg(self) -> float:
        """Clockwise as seen on screen, in (-180, 180]."""
        return math.degrees(math.atan2(self.transform[1, 0], self.transform[0, 0]))

    def apply(self, points: np.ndarray) -> np.ndarray:
        return points @ self.transform[:, :2].T + self.transform[:, 2]


@dataclass
class Candidate:
    """Fits that agree on rotation and scale and differ by a small shift."""

    fits: list[Fit]
    corners: np.ndarray
    shifts: list[list[float]]
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def best(self) -> Fit:
        return self.fits[0]


@dataclass
class Result:
    status: str
    candidates: list[Candidate]

    @property
    def best(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None


def outline(shape: tuple[int, ...]) -> np.ndarray:
    """Subset corners in order: top-left, top-right, bottom-right, bottom-left."""
    height, width = shape[:2]
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], float) - 0.5


def distinct(points: np.ndarray, spacing: float) -> np.ndarray:
    """Collapse points that share a cell, so repeat detections count once."""
    cells = np.floor(points / spacing).astype(int)
    _, first = np.unique(cells, axis=0, return_index=True)
    return points[np.sort(first)]


def center_shift(
    fit: Fit,
    lead: Fit,
    shape: tuple[int, ...],
    pose: tuple[float, float],
    config: GroupingConfig,
) -> np.ndarray | None:
    """Offset of `fit` from `lead` at the subset's center, or None if unrelated.

    `pose` limits the rotation difference in degrees and the scale ratio.
    """
    corners = outline(shape)
    center = corners.mean(axis=0, keepdims=True)
    turn = (fit.rotation_deg - lead.rotation_deg + 180) % 360 - 180
    stretch = max(fit.scale / lead.scale, lead.scale / fit.scale)
    shift = (fit.apply(center) - lead.apply(center))[0]
    diagonal = float(np.linalg.norm(corners[2] - corners[0])) * lead.scale
    if abs(turn) > pose[0] or stretch > pose[1]:
        return None
    if np.linalg.norm(shift) > config.max_shift_fraction * diagonal:
        return None
    return shift


def warp_to_subset(
    mosaic: np.ndarray, fit: Fit, size: tuple[int, int], factor: float
) -> np.ndarray:
    """Sample the mosaic on the subset's pixel grid, reduced by `factor`."""
    to_subset = np.array(
        [[1 / factor, 0, 0.5 / factor - 0.5], [0, 1 / factor, 0.5 / factor - 0.5]]
    )
    matrix = fit.transform[:, :2] @ to_subset
    matrix[:, 2] += fit.transform[:, 2]
    return cv2.warpAffine(
        mosaic, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
