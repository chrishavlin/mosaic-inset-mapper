# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "pytest"]
# ///
"""Regenerate the README example: `uv run docs/make_example.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import locate_inset
from test_locate_inset import (
    add_noise,
    cut_subset,
    make_rock,
    shrink,
    true_transform,
)

EXAMPLE = ROOT / "docs" / "example"
MOSAIC_SIZE = 1200
GRID = 3
TILE = 400
TILE_STEP = 380
MARGIN = 20
ROTATION_DEG = 25.0
SCALE = 0.45


def make_mosaic(scene: np.ndarray, seed: int) -> np.ndarray:
    """Overlapping tiles with placement errors, uneven brightness and vignetting."""
    rng = np.random.default_rng(seed)
    mosaic = np.zeros(scene.shape, np.float32)
    ramp = np.linspace(-1, 1, TILE)
    vignette = 1 - 0.12 * (ramp[:, None] ** 2 + ramp[None, :] ** 2)
    for row in range(GRID):
        for column in range(GRID):
            y, x = MARGIN + TILE_STEP * row, MARGIN + TILE_STEP * column
            dy, dx = (int(v) for v in rng.integers(-8, 9, 2))
            tile = scene[y : y + TILE, x : x + TILE] * vignette * rng.uniform(0.75, 1.2)
            mosaic[y + dy : y + dy + TILE, x + dx : x + dx + TILE] = tile
    return np.where(mosaic > 0, add_noise(mosaic, 2, seed), 0).astype(np.uint8)


def main() -> int:
    EXAMPLE.mkdir(parents=True, exist_ok=True)
    rock = make_rock(1, MOSAIC_SIZE)
    subset = cut_subset(rock, true_transform(ROTATION_DEG, SCALE))
    subset_path, mosaic_path = EXAMPLE / "subset.png", EXAMPLE / "mosaic.png"
    locate_inset.write_png(subset_path, add_noise(subset, 4, seed=2))
    locate_inset.write_png(mosaic_path, make_mosaic(shrink(rock), seed=3))

    output = EXAMPLE / "output"
    code = locate_inset.main(
        [str(subset_path), str(mosaic_path), "--out-dir", str(output)]
    )
    if code:
        return code
    # Keep machine-specific absolute paths out of the committed example.
    report_path = output / "result.json"
    report = json.loads(report_path.read_text())
    for name in ("subset", "mosaic"):
        report["inputs"][name] = str(Path(report["inputs"][name]).relative_to(ROOT))
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
