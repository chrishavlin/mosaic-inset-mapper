# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "pytest"]
# ///
"""Synthetic tests: `uv run test_locate_inset.py`."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import locate_inset as li

SUBSET_SIZE = (800, 640)  # width, height
MOSAIC_SIZE = 1500
CENTER = (800.0, 700.0)


def make_rock(seed: int, size: int = MOSAIC_SIZE) -> np.ndarray:
    """Grains of differing brightness with pores and cracks, drawn at 2x size."""
    rng = np.random.default_rng(seed)
    full = 2 * size
    seeds = np.full((full, full), 255, np.uint8)
    points = rng.integers(0, full, (full * full // 12000, 2))
    seeds[points[:, 1], points[:, 0]] = 0
    _, labels = cv2.distanceTransformWithLabels(
        seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    shades = rng.choice(
        [70, 90, 110, 130, 220], labels.max() + 1, p=[0.3, 0.3, 0.2, 0.17, 0.03]
    )
    rock = shades[labels].astype(np.uint8)
    for _ in range(full * full // 4000):
        x, y = (int(v) for v in rng.integers(0, full, 2))
        axes = tuple(int(v) for v in rng.integers(2, 9, 2))
        shade = int(rng.choice([25, 40, 200]))
        cv2.ellipse(rock, (x, y), axes, float(rng.uniform(0, 180)), 0, 360, shade, -1)
    for _ in range(full * full // 40000):
        start = rng.integers(0, full, 2)
        steps = rng.normal(0, 18, (6, 2)) + rng.normal(0, 12, 2)
        path = (start + np.cumsum(steps, axis=0)).astype(np.int32)
        cv2.polylines(rock, [path], False, 30, 2)
    return cv2.GaussianBlur(rock, (0, 0), 1.0)


def true_transform(rotation_deg: float, scale: float) -> np.ndarray:
    angle = math.radians(rotation_deg)
    cos, sin = scale * math.cos(angle), scale * math.sin(angle)
    linear = np.array([[cos, -sin], [sin, cos]])
    offset = np.array(CENTER) - linear @ (np.array(SUBSET_SIZE) / 2 - 0.5)
    return np.column_stack([linear, offset])


def cut_subset(rock: np.ndarray, transform: np.ndarray) -> np.ndarray:
    to_rock = 2 * transform
    to_rock[:, 2] += 0.5
    return cv2.warpAffine(
        rock, to_rock, SUBSET_SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


def shrink(rock: np.ndarray) -> np.ndarray:
    return cv2.resize(rock, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def add_noise(image: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, image.shape)
    return np.clip(image + noise, 1, 255).astype(np.uint8)


def corner_error(result: li.Result, transform: np.ndarray) -> float:
    assert result.best is not None
    corners = li.outline(SUBSET_SIZE[::-1])
    expected = corners @ transform[:, :2].T + transform[:, 2]
    return float(np.linalg.norm(result.best.corners - expected, axis=1).max())


@pytest.fixture(scope="module")
def rock() -> np.ndarray:
    return make_rock(1)


@pytest.mark.parametrize("rotation", [0, 37, 180, -110])
@pytest.mark.parametrize("scale", [0.3, 0.5, 0.8])
def test_recovers_known_position(
    rock: np.ndarray, rotation: float, scale: float
) -> None:
    transform = true_transform(rotation, scale)
    result = li.locate(cut_subset(rock, transform), shrink(rock))
    assert result.status == "matched"
    assert corner_error(result, transform) < 4
    assert result.best is not None
    assert result.best.best.scale == pytest.approx(scale, rel=0.02)
    turn = (result.best.best.rotation_deg - rotation + 180) % 360 - 180
    assert abs(turn) < 1


@pytest.mark.parametrize("rotation,scale", [(25, 0.45), (180, 0.35)])
def test_survives_seams_noise_and_shifted_tile(
    rock: np.ndarray, rotation: float, scale: float
) -> None:
    transform = true_transform(rotation, scale)
    subset = add_noise(cut_subset(rock, transform), 8, seed=2)
    clean = shrink(rock)
    mosaic = clean.astype(np.float32)
    x, y = (int(v) for v in CENTER)
    shift = (14, -20)  # right-hand tile shows content moved by (dx, dy)
    moved = cv2.warpAffine(
        mosaic, np.array([[1.0, 0, shift[0]], [0, 1, shift[1]]]), mosaic.shape[::-1]
    )
    seam = x + 30
    mosaic[:, seam:] = moved[:, seam:]
    mosaic[:y] *= 0.7
    mosaic[:, seam:] += 35
    result = li.locate(subset, add_noise(mosaic, 5, seed=3))
    assert result.status == "matched"
    assert result.best is not None
    moved_transform = transform.copy()
    moved_transform[:, 2] += shift
    errors = [corner_error(result, t) for t in (transform, moved_transform)]
    assert min(errors) < 8
    observed = [np.abs(np.abs(s) - np.abs(shift)).max() for s in result.best.shifts]
    assert min(observed, default=math.inf) < 6


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_absent_subset_is_not_found(rock: np.ndarray, seed: int) -> None:
    subset = cut_subset(make_rock(seed), true_transform(20, 0.45))
    assert li.locate(subset, shrink(rock)).status == "not_found"


def test_blank_images_are_not_found(rock: np.ndarray) -> None:
    blank = np.zeros((300, 400), np.uint8)
    for subset, mosaic in ((blank, shrink(rock)), (shrink(rock), blank)):
        assert li.locate(subset, mosaic).status == "not_found"


def test_scale_range_excludes_true_scale(rock: np.ndarray) -> None:
    subset = cut_subset(rock, true_transform(0, 0.5))
    result = li.locate(subset, shrink(rock), (0.1, 0.25))
    assert result.status == "not_found"


@pytest.mark.parametrize(
    "rotation,scale,expected",
    [
        (90, 0.5, "rotated 90.0 deg counterclockwise, enlarged 2.00x"),
        (-30, 2.0, "rotated 30.0 deg clockwise, reduced 2.00x"),
    ],
)
def test_describes_warp(rotation: float, scale: float, expected: str) -> None:
    fit = li.Fit(true_transform(rotation, scale), np.empty((0, 2)))
    assert li.describe_warp(fit) == expected


def test_command_line_outputs(rock: np.ndarray, tmp_path: Path) -> None:
    source, out = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    transform = true_transform(180, 0.5)
    paths = [str(source / "subset.tif"), str(source / "mosaic.png")]
    cv2.imwrite(paths[0], cut_subset(rock, transform).astype(np.uint16) * 200)
    cv2.imwrite(paths[1], cv2.cvtColor(shrink(rock), cv2.COLOR_GRAY2BGR))
    assert li.main([*paths, "--out-dir", str(out), "--scale-range", "0.4", "0.6"]) == 0
    report = json.loads((out / "result.json").read_text())
    assert report["status"] == "matched"
    assert np.allclose(report["transform"], transform, atol=3)
    assert cv2.imread(str(out / "overlay.png")).shape[:2] == shrink(rock).shape
    assert (out / "check.png").exists()

    with pytest.raises(SystemExit):
        li.main([*paths, "--out-dir", str(source)])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "--tb=short"]))
