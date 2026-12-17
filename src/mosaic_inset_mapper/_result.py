"""The public result types.

Coordinates are (x, y) with integer values at pixel centers, so an image's outer
corner is at (-0.5, -0.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Status = Literal["matched", "review", "not_found"]


@dataclass(frozen=True, eq=False)
class Candidate:
    """One possible location of the subset in the mosaic.

    Coordinates are (x, y) with integer values at pixel centers, so the subset's
    outer corner is at (-0.5, -0.5).
    """

    transform: np.ndarray  # 2x3, subset pixels to mosaic pixels
    corners: np.ndarray  # 4x2: top-left, top-right, bottom-right, bottom-left
    scale: float  # mosaic pixels per subset pixel
    rotation_deg: float  # clockwise on screen, in (-180, 180]
    scores: dict[str, float]
    tile_shifts: list[tuple[float, float]]  # of the other fits in the group


@dataclass(frozen=True, eq=False)
class Result:
    """The accepted location, if any, and the other candidates, best first.

    When `status` is "not_found" the location fields are all None and
    `other_candidates` holds every candidate, so the best rejected one comes first.

    Coordinates are (x, y) with integer values at pixel centers, so the subset's
    outer corner is at (-0.5, -0.5). `transform` takes subset pixels to mosaic
    pixels, `corners` are the subset's top-left, top-right, bottom-right and
    bottom-left in mosaic pixels, `scale` is mosaic pixels per subset pixel and
    `rotation_deg` is clockwise on screen, in (-180, 180].
    """

    status: Status
    transform: np.ndarray | None
    corners: np.ndarray | None
    scale: float | None
    rotation_deg: float | None
    scores: dict[str, float] | None
    tile_shifts: list[tuple[float, float]] | None
    other_candidates: tuple[Candidate, ...]

    def to_dict(self) -> dict[str, object]:
        """JSON-ready values, rounded and laid out as in `result.json`."""
        return {
            "status": self.status,
            **_location_dict(self),
            "other_candidates": [_location_dict(c) for c in self.other_candidates],
        }


def _location_dict(location: Result | Candidate) -> dict[str, object]:
    keys = ("corners", "rotation_deg", "scale", "transform", "scores", "tile_shifts")
    if location.transform is None:
        return dict.fromkeys(keys)
    values = (
        location.corners.round(2).tolist(),
        round(location.rotation_deg, 3),
        round(location.scale, 5),
        location.transform.tolist(),
        {name: round(v, 3) for name, v in location.scores.items()},
        [[round(v, 1) for v in shift] for shift in location.tile_shifts],
    )
    return dict(zip(keys, values, strict=True))
