from __future__ import annotations

import numpy as np

from mosaic_inset_mapper._geometry import Result, center_shift
from mosaic_inset_mapper._matching import fit_candidates, match_features
from mosaic_inset_mapper._scoring import decide, group_fits, score
from mosaic_inset_mapper.config import (
    DEFAULT_SCALE_RANGE,
    MIN_FIT_MATCHES,
    SAME_PLACE_POSE,
)


def locate(
    subset: np.ndarray,
    mosaic: np.ndarray,
    scale_range: tuple[float, float] | None = None,
) -> Result:
    """Locate `subset` in `mosaic`; both are 8-bit grayscale arrays.

    `scale_range` bounds the scale in mosaic pixels per subset pixel.
    """
    limits = scale_range or DEFAULT_SCALE_RANGE
    source, target = match_features(subset, mosaic, limits)
    candidates = group_fits(fit_candidates(source, target, limits), subset.shape)
    for candidate in candidates:
        score(candidate, subset, mosaic)
    candidates.sort(key=lambda c: -c.scores["features"] * (0.1 + c.scores["blocks"]))
    for candidate in candidates:
        # A distorted refit of the same spot is not a competing location.
        rivals = [
            c.scores["features"]
            for c in candidates
            if center_shift(c.best, candidate.best, subset.shape, SAME_PLACE_POSE)
            is None
        ]
        rival = max([*rivals, MIN_FIT_MATCHES - 1])
        candidate.scores["margin"] = candidate.scores["features"] / rival
    return Result(decide(candidates), candidates)
