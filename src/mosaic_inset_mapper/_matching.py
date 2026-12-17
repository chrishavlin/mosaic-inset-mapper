from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from mosaic_inset_mapper._geometry import Fit, distinct
from mosaic_inset_mapper._preprocess import content_mask, normalize, resize_by
from mosaic_inset_mapper.config import (
    DetectionConfig,
    FittingConfig,
    MatchingConfig,
    PreprocessConfig,
)


def detect(
    normalized: np.ndarray,
    mask: np.ndarray,
    preprocess: PreprocessConfig,
    config: DetectionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """SIFT positions and RootSIFT descriptors, tile by tile to bound memory."""
    gain = 128 / preprocess.clip_limit  # the clipped range fills 0-255
    image = np.clip(normalized * gain + 128, 0, 255).astype(np.uint8)
    sift = cv2.SIFT_create(contrastThreshold=config.contrast_threshold)
    height, width = image.shape
    size, overlap = config.tile_size, config.tile_overlap
    positions, descriptors = [], []
    for top in range(0, height, size):
        for left in range(0, width, size):
            y0, x0 = max(0, top - overlap), max(0, left - overlap)
            y1 = top + size + overlap
            x1 = left + size + overlap
            window = (slice(y0, y1), slice(x0, x1))
            keypoints, found = sift.detectAndCompute(image[window], mask[window])
            if not keypoints:
                continue
            xy = np.array([k.pt for k in keypoints], np.float32) + (x0, y0)
            owned = (
                (xy[:, 0] >= left)
                & (xy[:, 0] < left + size)
                & (xy[:, 1] >= top)
                & (xy[:, 1] < top + size)
            )
            positions.append(xy[owned])
            descriptors.append(found[owned])
    if not positions:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    desc = np.concatenate(descriptors)
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-6))
    return np.concatenate(positions).astype(np.float32), desc.astype(np.float32)


def subset_factors(config: MatchingConfig) -> list[float]:
    """Reduced subset sizes covering the scale range, never enlarging."""
    low, high = (min(1.0, s) for s in config.scale_range)
    steps = max(1, math.ceil(math.log(high / low) / math.log(config.scale_step)))
    return sorted({float(f) for f in np.geomspace(high, low, steps + 1)}, reverse=True)


@dataclass(frozen=True)
class PreparedMosaic:
    """The mosaic's feature positions and the index over their descriptors."""

    xy: np.ndarray
    matcher: cv2.FlannBasedMatcher | None  # None if there are too few features


def prepare_mosaic(
    mosaic: np.ndarray,
    preprocess: PreprocessConfig,
    detection: DetectionConfig,
    matching: MatchingConfig,
    seed: int,
) -> PreparedMosaic:
    mask = content_mask(mosaic, preprocess)
    xy, desc = detect(normalize(mosaic, mask, preprocess), mask, preprocess, detection)
    if len(xy) < 2:
        return PreparedMosaic(xy, None)
    cv2.setRNGSeed(seed)
    matcher = cv2.FlannBasedMatcher(
        {"algorithm": 1, "trees": matching.flann_trees},
        {"checks": matching.flann_checks},
    )
    matcher.add([desc])
    matcher.train()
    return PreparedMosaic(xy, matcher)


def match_subset(
    subset: np.ndarray,
    mosaic: PreparedMosaic,
    preprocess: PreprocessConfig,
    detection: DetectionConfig,
    matching: MatchingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Putative matches as paired (subset, mosaic) pixel positions."""
    empty = np.empty((0, 2), np.float32)
    if mosaic.matcher is None:
        return empty, empty
    sources, targets = [empty], [empty]
    for factor in subset_factors(matching):
        small = resize_by(subset, factor)
        small_mask = content_mask(small, preprocess)
        xy, desc = detect(
            normalize(small, small_mask, preprocess), small_mask, preprocess, detection
        )
        if not len(xy):
            continue
        ratio = np.array(subset.shape[::-1]) / np.array(small.shape[::-1])
        for near, far in mosaic.matcher.knnMatch(desc, k=2):
            if near.distance < matching.ratio_test * far.distance:
                sources.append(((xy[near.queryIdx] + 0.5) * ratio - 0.5)[None])
                targets.append(mosaic.xy[near.trainIdx][None])
    return (
        np.concatenate(sources).astype(np.float32),
        np.concatenate(targets).astype(np.float32),
    )


def fit_candidates(
    source: np.ndarray,
    target: np.ndarray,
    matching: MatchingConfig,
    fitting: FittingConfig,
    seed: int,
) -> list[Fit]:
    """Peel off up to `max_candidates` similarity fits, strongest first."""
    low, high = matching.scale_range
    fits: list[Fit] = []
    cv2.setRNGSeed(seed)
    for _ in range(fitting.attempts_per_candidate * fitting.max_candidates):
        if len(fits) == fitting.max_candidates or len(source) < fitting.min_matches:
            break
        transform, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=fitting.ransac_tol,
            maxIters=fitting.ransac_iters,
            confidence=fitting.ransac_confidence,
        )
        if transform is None:
            break
        used = inliers.ravel().astype(bool)
        if used.sum() < fitting.min_matches:
            break
        fit = Fit(transform, source[used])
        if low <= fit.scale <= high:
            fit.points = distinct(fit.points, fitting.ransac_tol / fit.scale)
            fits.append(fit)
        source, target = source[~used], target[~used]
    return sorted(fits, key=lambda f: -len(f.points))
