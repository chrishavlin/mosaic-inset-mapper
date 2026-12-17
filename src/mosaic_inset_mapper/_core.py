from __future__ import annotations

from dataclasses import fields, replace

import numpy as np

from mosaic_inset_mapper._geometry import FitGroup, center_shift
from mosaic_inset_mapper._matching import fit_candidates, match_features
from mosaic_inset_mapper._result import Candidate, Result, Status
from mosaic_inset_mapper._scoring import decide, group_fits, score
from mosaic_inset_mapper.config import LocateConfig


def _check_image(name: str, image: np.ndarray) -> None:
    hint = "convert it with to_gray8"
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        kind = getattr(image, "dtype", type(image).__name__)
        raise TypeError(f"{name} must be a uint8 array, got {kind}; {hint}")
    if image.ndim != 2 or not image.size:
        raise ValueError(f"{name} must be 2D and not empty, got {image.shape}; {hint}")


def _to_candidate(group: FitGroup) -> Candidate:
    fit = group.best
    return Candidate(
        transform=fit.transform,
        corners=group.corners,
        scale=fit.scale,
        rotation_deg=fit.rotation_deg,
        scores=group.scores,
        tile_shifts=[(x, y) for x, y in group.shifts],
    )


def _to_result(status: Status, groups: list[FitGroup]) -> Result:
    candidates = [_to_candidate(group) for group in groups]
    if status == "not_found":
        location = dict.fromkeys(field.name for field in fields(Candidate))
    else:
        location = vars(candidates.pop(0))
    return Result(status=status, other_candidates=tuple(candidates), **location)


def locate(
    subset: np.ndarray,
    mosaic: np.ndarray,
    scale_range: tuple[float, float] | None = None,
    *,
    config: LocateConfig | None = None,
) -> Result:
    """Locate `subset` in `mosaic`; both are 8-bit grayscale arrays.

    `scale_range` bounds the scale in mosaic pixels per subset pixel and, if
    given, overrides `config.matching.scale_range`. Other arrays can be converted
    with `to_gray8`.

    Coordinates in the result are (x, y) with integer values at pixel centers, so
    the subset's outer corner is at (-0.5, -0.5).

    Calls `cv2.setRNGSeed`, which changes OpenCV's random state for the whole
    process.
    """
    _check_image("subset", subset)
    _check_image("mosaic", mosaic)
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
    return _to_result(decide(candidates, config.decision), candidates)
