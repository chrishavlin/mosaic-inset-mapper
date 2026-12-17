from __future__ import annotations

import math
from dataclasses import asdict

import cv2
import numpy as np

from mosaic_inset_mapper._geometry import (
    Fit,
    FitGroup,
    center_shift,
    distinct,
    outline,
    warp_to_subset,
)
from mosaic_inset_mapper._preprocess import content_mask, normalize, resize_by
from mosaic_inset_mapper._result import Status
from mosaic_inset_mapper.config import (
    DecisionConfig,
    FittingConfig,
    GroupingConfig,
    PreprocessConfig,
    ScoringConfig,
)


def group_fits(
    fits: list[Fit], shape: tuple[int, ...], config: GroupingConfig
) -> list[FitGroup]:
    pose = (config.max_rotation_deg, config.max_scale_ratio)
    groups: list[FitGroup] = []
    for fit in fits:
        for group in groups:
            shift = center_shift(fit, group.best, shape, pose, config)
            if shift is not None:
                group.fits.append(fit)
                group.shifts.append([float(v) for v in shift])
                break
        else:
            groups.append(FitGroup([fit], fit.apply(outline(shape)), []))
    return groups


def block_correlations(
    subset: np.ndarray,
    mosaic: np.ndarray,
    fit: Fit,
    preprocess: PreprocessConfig,
    scoring: ScoringConfig,
) -> np.ndarray:
    """Best local correlation per block; NaN where a block cannot be scored."""
    factor = min(1.0, fit.scale)
    small = resize_by(subset, factor)
    height, width = small.shape
    patch = warp_to_subset(mosaic, fit, (width, height), factor)
    small_mask = content_mask(small, preprocess)
    patch_mask = content_mask(patch, preprocess)
    sigma = scoring.block_blur_sigma
    left = cv2.GaussianBlur(normalize(small, small_mask, preprocess), (0, 0), sigma)
    right = cv2.GaussianBlur(normalize(patch, patch_mask, preprocess), (0, 0), sigma)

    columns, rows = scoring.block_grid
    xs = np.linspace(0, width, columns + 1).astype(int)
    ys = np.linspace(0, height, rows + 1).astype(int)
    scores = np.full((rows, columns), np.nan)
    pad = scoring.block_search
    for row in range(rows):
        for column in range(columns):
            y0, y1, x0, x1 = ys[row], ys[row + 1], xs[column], xs[column + 1]
            block = left[y0:y1, x0:x1]
            if (
                min(block.shape) < scoring.block_min_size
                or block.std() < scoring.block_min_std
            ):
                continue
            valid = (small_mask[y0:y1, x0:x1] > 0).mean()
            if valid < scoring.block_min_valid_fraction:
                continue
            area = right[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]
            found = cv2.matchTemplate(area, block, cv2.TM_CCOEFF_NORMED)
            scores[row, column] = float(np.nan_to_num(found, posinf=0, neginf=0).max())
    return scores


def feature_spread(
    points: np.ndarray, shape: tuple[int, ...], config: ScoringConfig
) -> float:
    """Fraction of a coarse grid over the subset that holds a matched feature."""
    grid = np.array(config.spread_grid)
    cells = np.floor(points / np.array(shape[1::-1]) * grid)
    cells = np.clip(cells, 0, grid - 1)
    return len(np.unique(cells, axis=0)) / math.prod(config.spread_grid)


def score(
    candidate: FitGroup,
    subset: np.ndarray,
    mosaic: np.ndarray,
    preprocess: PreprocessConfig,
    fitting: FittingConfig,
    scoring: ScoringConfig,
) -> None:
    points = np.concatenate([fit.points for fit in candidate.fits])
    points = distinct(points, fitting.ransac_tol / candidate.best.scale)
    blocks = np.stack(
        [
            block_correlations(subset, mosaic, f, preprocess, scoring)
            for f in candidate.fits
        ]
    )
    blocks = np.nan_to_num(blocks, nan=-1).max(axis=0)
    usable = blocks[blocks > -1]
    candidate.scores = {
        "features": len(points),
        "spread": feature_spread(points, subset.shape, scoring),
        "blocks": float((usable >= scoring.block_min_corr).sum())
        / max(usable.size, scoring.min_usable_blocks),
        "median_block_corr": float(np.median(usable)) if usable.size else 0.0,
        "usable_blocks": int(usable.size),
    }


def decide(candidates: list[FitGroup], config: DecisionConfig) -> Status:
    if not candidates:
        return "not_found"
    scores = candidates[0].scores
    if all(scores[name] >= limit for name, limit in asdict(config.matched).items()):
        return "matched"
    if all(scores[name] >= limit for name, limit in asdict(config.review).items()):
        return "review"
    # Wrong locations almost never agree block by block, even when features are few.
    if scores["blocks"] >= config.matched.blocks:
        return "review"
    return "not_found"
