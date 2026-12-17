from __future__ import annotations

import cv2
import numpy as np

from mosaic_inset_mapper._geometry import Fit, warp_to_subset
from mosaic_inset_mapper._result import Result
from mosaic_inset_mapper.config import DisplayConfig, LocateConfig

STATUS_COLOR = {
    "matched": (0, 255, 0),
    "review": (0, 165, 255),
    "not_found": (0, 0, 255),
}


TOP_EDGE_COLOR = (255, 255, 0)


def draw_overlay(mosaic: np.ndarray, result: Result) -> np.ndarray:
    """BGR mosaic with the outline; the top edge is cyan. Bare if not found."""
    canvas = cv2.cvtColor(mosaic, cv2.COLOR_GRAY2BGR)
    if result.corners is None:
        return canvas
    corners = np.round(result.corners).astype(np.int32)
    width = max(2, round(max(mosaic.shape) / 800))
    cv2.polylines(canvas, [corners], True, STATUS_COLOR[result.status], width)
    top_left, top_right = (tuple(int(v) for v in c) for c in corners[:2])
    cv2.line(canvas, top_left, top_right, TOP_EDGE_COLOR, width)
    return canvas


def stretch_contrast(
    image: np.ndarray, config: DisplayConfig
) -> tuple[np.ndarray, str]:
    """Spread the range between two percentiles over 0-255, and say so."""
    low, high = np.percentile(image, config.percentiles)
    stretched = (image.astype(np.float32) - low) / max(float(high - low), 1) * 255
    note = f"contrast stretched: gray {low:.0f}-{high:.0f} shown as 0-255"
    return np.clip(stretched, 0, 255).astype(np.uint8), note


def describe_warp(fit: Fit) -> str:
    """What was done to the mosaic to line it up with the subset."""
    direction = "counterclockwise" if fit.rotation_deg >= 0 else "clockwise"
    resize = "enlarged" if fit.scale <= 1 else "reduced"
    factor = max(fit.scale, 1 / fit.scale)
    return (
        f"rotated {abs(fit.rotation_deg):.1f} deg {direction}, {resize} {factor:.2f}x"
    )


def draw_panel(
    image: np.ndarray, title: str, notes: list[str], color: tuple[int, int, int]
) -> np.ndarray:
    """Image under a caption, with a bar marking the subset's top edge."""
    width = image.shape[1]
    caption = np.zeros((104, width, 3), np.uint8)
    lines = [(title, 0.8, 2, color, 28)]
    lines += [(n, 0.6, 1, (255, 255, 255), 58 + 28 * i) for i, n in enumerate(notes)]
    for text, size, weight, shade, y in lines:
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_width = cv2.getTextSize(text, font, size, weight)[0][0]
        size *= min(1.0, (width - 20) / text_width)
        cv2.putText(caption, text, (10, y), font, size, shade, weight, cv2.LINE_AA)
    bar = np.full((6, width, 3), TOP_EDGE_COLOR, np.uint8)
    return np.vstack([caption, bar, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)])


def draw_check(
    subset: np.ndarray,
    mosaic: np.ndarray,
    result: Result,
    config: LocateConfig | None = None,
) -> np.ndarray:
    """BGR image of the subset (left) beside the matching mosaic patch (right).

    Shows the best rejected candidate if the result is "not_found", and raises
    `ValueError` if there is none.
    """
    shown = result
    if result.status == "not_found":
        if not result.other_candidates:
            raise ValueError("the result has no candidate to draw")
        shown = result.other_candidates[0]
    display = (config or LocateConfig()).display
    fit = Fit(shown.transform, np.empty((0, 2)))
    patch = warp_to_subset(mosaic, fit, subset.shape[::-1], 1.0)
    left, left_note = stretch_contrast(subset, display)
    right, right_note = stretch_contrast(patch, display)
    label = "best rejected candidate" if result.status == "not_found" else "mosaic"
    color = STATUS_COLOR[result.status]
    panels = [
        draw_panel(left, "subset", ["not rotated or resized", left_note], color),
        draw_panel(
            right,
            f"{label} [{result.status}]",
            [describe_warp(fit), right_note],
            color,
        ),
    ]
    gap = np.full((panels[0].shape[0], 10, 3), 255, np.uint8)
    return np.hstack([panels[0], gap, panels[1]])
