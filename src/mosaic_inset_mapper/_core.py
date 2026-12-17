from __future__ import annotations

from dataclasses import replace

import numpy as np

from mosaic_inset_mapper._geometry import Result, center_shift
from mosaic_inset_mapper._matching import fit_candidates, match_features
from mosaic_inset_mapper._scoring import decide, group_fits, score
from mosaic_inset_mapper.config import LocateConfig


def locate(
    subset: np.ndarray,
    mosaic: np.ndarray,
    scale_range: tuple[float, float] | None = None,
    *,
    config: LocateConfig | None = None,
) -> Result:
    """Locate `subset` in `mosaic`; both are 8-bit grayscale arrays.

    `scale_range` bounds the scale in mosaic pixels per subset pixel and, if
    given, overrides `config.matching.scale_range`.
    """
    config = config or LocateConfig()
    if scale_range is not None:
        matching = replace(config.matching, scale_range=scale_range)
        config = replace(config, matching=matching)
    source, target = match_features(
        subset,
        mosaic,
        config.preprocess,
        config.detection,
        config.matching,
        config.seed,
    )
    candidates = group_fits(
        fit_candidates(source, target, config.matching, config.fitting, config.seed),
        subset.shape,
        config.grouping,
    )
    for candidate in candidates:
        score(
            candidate,
            subset,
            mosaic,
            config.preprocess,
            config.fitting,
            config.scoring,
        )
    offset = config.scoring.rank_block_offset
    candidates.sort(key=lambda c: -c.scores["features"] * (offset + c.scores["blocks"]))
    same_place = (
        config.grouping.same_place_max_rotation_deg,
        config.grouping.same_place_max_scale_ratio,
    )
    for candidate in candidates:
        # A distorted refit of the same spot is not a competing location.
        rivals = [
            c.scores["features"]
            for c in candidates
            if center_shift(
                c.best, candidate.best, subset.shape, same_place, config.grouping
            )
            is None
        ]
        rival = max([*rivals, config.fitting.min_matches - 1])
        candidate.scores["margin"] = candidate.scores["features"] / rival
    return Result(decide(candidates, config.decision), candidates)
