from __future__ import annotations

import cv2
import numpy as np

from mosaic_inset_mapper._geometry import (
    Candidate,
    Fit,
    center_shift,
    distinct,
    outline,
    warp_to_subset,
)
from mosaic_inset_mapper._preprocess import content_mask, normalize, resize_by
from mosaic_inset_mapper.config import (
    BLOCK_GRID,
    BLOCK_MIN_CORR,
    BLOCK_MIN_STD,
    BLOCK_SEARCH,
    GROUP_POSE,
    MATCHED,
    MIN_USABLE_BLOCKS,
    RANSAC_TOL,
    REVIEW,
    SPREAD_GRID,
)


def group_fits(fits: list[Fit], shape: tuple[int, ...]) -> list[Candidate]:
    groups: list[Candidate] = []
    for fit in fits:
        for group in groups:
            shift = center_shift(fit, group.best, shape, GROUP_POSE)
            if shift is not None:
                group.fits.append(fit)
                group.shifts.append([float(v) for v in shift])
                break
        else:
            groups.append(Candidate([fit], fit.apply(outline(shape)), []))
    return groups


def block_correlations(subset: np.ndarray, mosaic: np.ndarray, fit: Fit) -> np.ndarray:
    """Best local correlation per block; NaN where a block cannot be scored."""
    factor = min(1.0, fit.scale)
    small = resize_by(subset, factor)
    height, width = small.shape
    patch = warp_to_subset(mosaic, fit, (width, height), factor)
    small_mask, patch_mask = content_mask(small), content_mask(patch)
    left = cv2.GaussianBlur(normalize(small, small_mask), (0, 0), 1.0)
    right = cv2.GaussianBlur(normalize(patch, patch_mask), (0, 0), 1.0)

    columns, rows = BLOCK_GRID
    xs = np.linspace(0, width, columns + 1).astype(int)
    ys = np.linspace(0, height, rows + 1).astype(int)
    scores = np.full((rows, columns), np.nan)
    pad = BLOCK_SEARCH
    for row in range(rows):
        for column in range(columns):
            y0, y1, x0, x1 = ys[row], ys[row + 1], xs[column], xs[column + 1]
            block = left[y0:y1, x0:x1]
            if min(block.shape) < 8 or block.std() < BLOCK_MIN_STD:
                continue
            if (small_mask[y0:y1, x0:x1] > 0).mean() < 0.5:
                continue
            area = right[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]
            found = cv2.matchTemplate(area, block, cv2.TM_CCOEFF_NORMED)
            scores[row, column] = float(np.nan_to_num(found, posinf=0, neginf=0).max())
    return scores


def feature_spread(points: np.ndarray, shape: tuple[int, ...]) -> float:
    """Fraction of a coarse grid over the subset that holds a matched feature."""
    cells = np.floor(points / np.array(shape[1::-1]) * np.array(SPREAD_GRID))
    cells = np.clip(cells, 0, np.array(SPREAD_GRID) - 1)
    return len(np.unique(cells, axis=0)) / (SPREAD_GRID[0] * SPREAD_GRID[1])


def score(candidate: Candidate, subset: np.ndarray, mosaic: np.ndarray) -> None:
    points = np.concatenate([fit.points for fit in candidate.fits])
    points = distinct(points, RANSAC_TOL / candidate.best.scale)
    blocks = np.stack([block_correlations(subset, mosaic, f) for f in candidate.fits])
    blocks = np.nan_to_num(blocks, nan=-1).max(axis=0)
    usable = blocks[blocks > -1]
    candidate.scores = {
        "features": len(points),
        "spread": feature_spread(points, subset.shape),
        "blocks": float((usable >= BLOCK_MIN_CORR).sum())
        / max(usable.size, MIN_USABLE_BLOCKS),
        "median_block_corr": float(np.median(usable)) if usable.size else 0.0,
        "usable_blocks": int(usable.size),
    }


def decide(candidates: list[Candidate]) -> str:
    if not candidates:
        return "not_found"
    scores = candidates[0].scores
    if all(scores[name] >= limit for name, limit in MATCHED.items()):
        return "matched"
    if all(scores[name] >= limit for name, limit in REVIEW.items()):
        return "review"
    # Wrong locations almost never agree block by block, even when features are few.
    if scores["blocks"] >= MATCHED["blocks"]:
        return "review"
    return "not_found"
