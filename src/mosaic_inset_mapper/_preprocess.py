from __future__ import annotations

import cv2
import numpy as np

from mosaic_inset_mapper.config import PreprocessConfig


def content_mask(image: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Mask (255 = usable) that drops empty black areas but keeps small dark holes."""
    side = config.empty_area_size
    empty = cv2.morphologyEx(
        (image == 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((side, side), np.uint8)
    )
    margin = 2 * config.border_margin + 1
    grown = cv2.dilate(empty, np.ones((margin, margin), np.uint8))
    return np.where(grown > 0, 0, 255).astype(np.uint8)


def normalize(
    image: np.ndarray, mask: np.ndarray, config: PreprocessConfig
) -> np.ndarray:
    """Local z-score, ignoring masked pixels, which come back as 0."""

    def blur(values: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(values, (0, 0), config.norm_sigma)

    values = image.astype(np.float32)
    weights = (mask > 0).astype(np.float32)
    total = np.maximum(blur(weights), 1e-3)
    mean = blur(values * weights) / total
    variance = blur(((values - mean) * weights) ** 2) / total
    std = np.sqrt(np.maximum(variance, 0))
    typical = float(np.median(std[mask > 0])) if mask.any() else 0.0
    floor = max(config.std_floor, config.std_floor_fraction * typical)
    limit = config.clip_limit
    return np.clip((values - mean) / np.maximum(std, floor), -limit, limit) * weights


def resize_by(image: np.ndarray, factor: float) -> np.ndarray:
    size = (
        max(1, round(image.shape[1] * factor)),
        max(1, round(image.shape[0] * factor)),
    )
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
