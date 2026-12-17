from __future__ import annotations

from collections.abc import Sequence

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
Box = tuple[int, int, int, int]  # left, top, right, bottom


def draw_overlay(
    mosaic: np.ndarray,
    result: Result | Sequence[Result],
    labels: Sequence[str] | None = None,
) -> np.ndarray:
    """BGR mosaic with an outline per located result; each top edge is cyan.

    `result` is one result or a sequence of them. `labels`, if given, has one
    string per result, written at its outline. Results with no location are not
    drawn.
    """
    results = [result] if isinstance(result, Result) else list(result)
    if labels is not None and len(labels) != len(results):
        raise ValueError(f"got {len(labels)} labels for {len(results)} results")
    canvas = cv2.cvtColor(mosaic, cv2.COLOR_GRAY2BGR)
    width = max(2, round(max(mosaic.shape) / 800))
    for found in results:
        if found.corners is None:
            continue
        corners = np.round(found.corners).astype(np.int32)
        cv2.polylines(canvas, [corners], True, STATUS_COLOR[found.status], width)
        top_left, top_right = (tuple(int(v) for v in c) for c in corners[:2])
        cv2.line(canvas, top_left, top_right, TOP_EDGE_COLOR, width)
    # Labels go on after every outline, so that no outline crosses one out.
    taken: list[Box] = []
    for found, label in zip(results, labels or []):
        if found.corners is not None:
            color = STATUS_COLOR[found.status]
            taken.append(draw_label(canvas, label, found.corners, color, taken))
    return canvas


def place_label(
    size: tuple[int, int],
    corners: np.ndarray,
    shape: tuple[int, ...],
    taken: list[Box],
) -> Box:
    """A box at one of the corners, inside the image and clear of `taken`."""
    width, height = size

    def box(x: float, y: float) -> Box:
        left = max(0, min(round(float(x)), shape[1] - width))
        top = max(0, min(round(float(y)), shape[0] - height))
        return left, top, left + width, top + height

    def is_clear(a: Box) -> bool:
        return all(
            a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1] for b in taken
        )

    choices = [box(x, y - height) for x, y in corners]
    choices += [box(x, y) for x, y in corners]
    left, top = choices[0][:2]
    for i in range(1, len(taken) + 1):
        choices += [box(left, top + height * i), box(left, top - height * i)]
    return next((c for c in choices if is_clear(c)), choices[0])


def draw_label(
    canvas: np.ndarray,
    text: str,
    corners: np.ndarray,
    color: tuple[int, int, int],
    taken: list[Box],
) -> Box:
    """Write `text`, sized to the image, on a black box, and return the box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    height = max(12, round(max(canvas.shape[:2]) / 60))
    weight = max(1, round(height / 10))
    scale = cv2.getFontScaleFromHeight(font, height, weight)
    pad = max(2, height // 3)
    text_width = cv2.getTextSize(text, font, scale, weight)[0][0]
    scale *= min(1.0, max(1, canvas.shape[1] - 2 * pad) / max(1, text_width))
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, weight)
    size = (text_width + 2 * pad, text_height + baseline + 2 * pad)
    box = place_label(size, corners, canvas.shape, taken)
    cv2.rectangle(canvas, box[:2], (box[2] - 1, box[3] - 1), (0, 0, 0), -1)
    origin = (box[0] + pad, box[1] + pad + text_height)
    cv2.putText(canvas, text, origin, font, scale, color, weight, cv2.LINE_AA)
    return box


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
