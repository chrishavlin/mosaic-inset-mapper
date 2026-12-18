from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import fields, replace
from types import MappingProxyType
from typing import NamedTuple

import cv2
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
from mosaic_inset_mapper._timing import timed
from mosaic_inset_mapper.config import LocateConfig

logger = logging.getLogger(__name__)
_tags: ContextVar[Mapping[str, object]] = ContextVar(
    "_tags", default=MappingProxyType({})
)


@contextmanager
def _tagged(**fields: object) -> Iterator[None]:
    token = _tags.set({**_tags.get(), **fields})
    try:
        yield
    finally:
        _tags.reset(token)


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
    coarse_to_fine: bool = False,
    fallback: bool = True,
) -> Result:
    """Locate `subset` in `mosaic`; both are 8-bit grayscale arrays.

    `scale_range` bounds the scale in mosaic pixels per subset pixel and, if
    given, overrides `config.matching.scale_range`. Other arrays can be converted
    with `to_gray8`.

    With `coarse_to_fine=True`, the subset is first located in a shrunken mosaic
    and then in a crop of the full-resolution mosaic around that location, which
    is much faster. The settings are in `config.coarse`. The scores, including
    `margin`, are those of the second pass on the crop. If either pass does not
    find the subset, the full-resolution search is run and its result returned,
    unless `fallback=False`, which returns a "not_found" result without
    candidates instead. `fallback=False` requires `coarse_to_fine=True`.

    Coordinates in the result are (x, y) with integer values at pixel centers, so
    the subset's outer corner is at (-0.5, -0.5).

    Calls `cv2.setRNGSeed`, which changes OpenCV's random state for the whole
    process.
    """
    return next(
        locate_many(
            [subset],
            mosaic,
            scale_range,
            config=config,
            coarse_to_fine=coarse_to_fine,
            fallback=fallback,
        )
    )


def locate_many(
    subsets: Iterable[np.ndarray],
    mosaic: np.ndarray,
    scale_range: tuple[float, float] | None = None,
    *,
    config: LocateConfig | None = None,
    coarse_to_fine: bool = False,
    fallback: bool = True,
) -> Iterator[Result]:
    """Locate each of `subsets` in `mosaic`, preparing the mosaic only once.

    Yields one result per subset, in order, each equal to what `locate` returns.
    Subsets are taken from the iterable one at a time, so a generator does not
    have to hold them all. The mosaic and settings are checked by this call, and
    each subset when its turn comes. The mosaic must not change while iterating.
    Arguments are otherwise as for `locate`.

    With `coarse_to_fine=True` the shrunken mosaic is prepared once, and the
    full-resolution mosaic only when a subset first needs the fallback.
    """
    _check_image("mosaic", mosaic)
    if not fallback and not coarse_to_fine:
        raise ValueError("fallback=False has no effect without coarse_to_fine=True")
    config = config or LocateConfig()
    if scale_range is not None:
        matching = replace(config.matching, scale_range=scale_range)
        config = replace(config, matching=matching)
    return _locate_each(subsets, mosaic, config, coarse_to_fine, fallback)


def _prepare(
    image: np.ndarray, config: LocateConfig, **fields: object
) -> PreparedMosaic:
    with timed(logger, "prepare_mosaic", **fields):
        return prepare_mosaic(
            image, config.preprocess, config.detection, config.matching, config.seed
        )


def _locate_each(
    subsets: Iterable[np.ndarray],
    mosaic: np.ndarray,
    config: LocateConfig,
    coarse_to_fine: bool,
    fallback: bool,
) -> Iterator[Result]:
    full = None
    coarse = None
    for index, subset in enumerate(subsets):
        with timed(logger, "locate_subset", subset=index):
            _check_image("subset", subset)
            result = None
            if coarse_to_fine:
                with timed(logger, "pass1", subset=index):
                    if coarse is None:
                        coarse = _prepare_coarse(mosaic, config)
                    with _tagged(subset=index, **{"pass": 1}):
                        first = _locate_prepared(
                            subset, coarse.image, coarse.prepared, coarse.config
                        )
                if first.status == "matched":
                    result = _locate_coarse_to_fine(
                        subset, mosaic, coarse, first, config, index
                    )
                if result is None and not fallback:
                    result = _to_result("not_found", [])
            if result is None:
                stage = (
                    timed(logger, "fallback", subset=index)
                    if coarse_to_fine
                    else nullcontext()
                )
                with stage:
                    if full is None:
                        full = _prepare(mosaic, config, mosaic="full")
                    with _tagged(subset=index):
                        result = _locate_prepared(subset, mosaic, full, config)
        yield result
        del subset  # not kept while the next one is loaded


class _Coarse(NamedTuple):
    image: np.ndarray
    prepared: PreparedMosaic
    config: LocateConfig
    factors: tuple[float, float]  # shrunken size over full size, in x and y


def _prepare_coarse(mosaic: np.ndarray, config: LocateConfig) -> _Coarse:
    shrink = config.coarse.shrink
    height, width = mosaic.shape
    size = (max(1, round(width * shrink)), max(1, round(height * shrink)))
    image = cv2.resize(mosaic, size, interpolation=cv2.INTER_AREA)
    low, high = config.matching.scale_range
    matching = replace(config.matching, scale_range=(low * shrink, high * shrink))
    coarse_config = replace(config, matching=matching)
    factors = (size[0] / width, size[1] / height)
    prepared = _prepare(image, coarse_config, mosaic="coarse")
    return _Coarse(image, prepared, coarse_config, factors)


def _locate_coarse_to_fine(
    subset: np.ndarray,
    mosaic: np.ndarray,
    coarse: _Coarse,
    first: Result,
    config: LocateConfig,
    index: int,
) -> Result | None:
    fx, fy = coarse.factors
    corners = (first.corners + 0.5) / (fx, fy) - 0.5
    margin = config.coarse.crop_margin * (corners.max(0) - corners.min(0)).max()
    height, width = mosaic.shape
    x0 = max(0, math.floor(corners[:, 0].min() - margin))
    y0 = max(0, math.floor(corners[:, 1].min() - margin))
    x1 = min(width, math.ceil(corners[:, 0].max() + margin) + 1)
    y1 = min(height, math.ceil(corners[:, 1].max() + margin) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    scale = first.scale * 2 / (fx + fy)
    tolerance = config.coarse.scale_tolerance
    low, high = config.matching.scale_range
    scale_range = (max(scale / tolerance, low), min(scale * tolerance, high))
    if scale_range[0] > scale_range[1]:
        return None
    crop = np.ascontiguousarray(mosaic[y0:y1, x0:x1])
    matching = replace(config.matching, scale_range=scale_range)
    crop_config = replace(config, matching=matching)
    with timed(logger, "pass2", subset=index), _tagged(subset=index, **{"pass": 2}):
        prepared = _prepare(crop, crop_config, mosaic="crop", **_tags.get())
        second = _locate_prepared(subset, crop, prepared, crop_config)
    if second.status != "matched":
        return None
    shift = np.array([x0, y0], float)
    return replace(
        second,
        **_shifted(second, shift),
        other_candidates=tuple(
            replace(c, **_shifted(c, shift)) for c in second.other_candidates
        ),
    )


def _shifted(location: Result | Candidate, shift: np.ndarray) -> dict[str, np.ndarray]:
    transform = location.transform.copy()
    transform[:, 2] += shift
    return {"transform": transform, "corners": location.corners + shift}


def _locate_prepared(
    subset: np.ndarray,
    mosaic: np.ndarray,
    prepared: PreparedMosaic,
    config: LocateConfig,
) -> Result:
    tags = _tags.get()
    with timed(logger, "match", **tags):
        source, target = match_subset(
            subset, prepared, config.preprocess, config.detection, config.matching
        )
    with timed(logger, "fit", **tags):
        candidates = group_fits(
            fit_candidates(
                source, target, config.matching, config.fitting, config.seed
            ),
            subset.shape,
            config.grouping,
        )
    with timed(logger, "score", **tags):
        _score_candidates(candidates, subset, mosaic, config)
    with timed(logger, "decide", **tags):
        return _to_result(decide(candidates, config.decision), candidates)


def _score_candidates(
    candidates: list[FitGroup],
    subset: np.ndarray,
    mosaic: np.ndarray,
    config: LocateConfig,
) -> None:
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
