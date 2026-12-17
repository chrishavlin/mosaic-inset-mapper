from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import fields, replace

import numpy as np

from mosaic_inset_mapper._geometry import FitGroup, center_shift
from mosaic_inset_mapper._matching import (
    PreparedMosaic,
    fit_candidates,
    match_subset,
    prepare_mosaic,
)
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
    return next(locate_many([subset], mosaic, scale_range, config=config))


def locate_many(
    subsets: Iterable[np.ndarray],
    mosaic: np.ndarray,
    scale_range: tuple[float, float] | None = None,
    *,
    config: LocateConfig | None = None,
) -> Iterator[Result]:
    """Locate each of `subsets` in `mosaic`, preparing the mosaic only once.

    Yields one result per subset, in order, each equal to what `locate` returns.
    Subsets are taken from the iterable one at a time, so a generator does not
    have to hold them all. The mosaic and settings are checked by this call, and
    each subset when its turn comes. The mosaic must not change while iterating.
    Arguments are otherwise as for `locate`.
    """
    _check_image("mosaic", mosaic)
    config = config or LocateConfig()
    if scale_range is not None:
        matching = replace(config.matching, scale_range=scale_range)
        config = replace(config, matching=matching)
    return _locate_each(subsets, mosaic, config)


def _locate_each(
    subsets: Iterable[np.ndarray], mosaic: np.ndarray, config: LocateConfig
) -> Iterator[Result]:
    prepared = None
    for subset in subsets:
        _check_image("subset", subset)
        if prepared is None:
            prepared = prepare_mosaic(
                mosaic,
                config.preprocess,
                config.detection,
                config.matching,
                config.seed,
            )
        yield _locate_prepared(subset, mosaic, prepared, config)
        del subset  # not kept while the next one is loaded


def _locate_prepared(
    subset: np.ndarray,
    mosaic: np.ndarray,
    prepared: PreparedMosaic,
    config: LocateConfig,
) -> Result:
    source, target = match_subset(
        subset, prepared, config.preprocess, config.detection, config.matching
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
