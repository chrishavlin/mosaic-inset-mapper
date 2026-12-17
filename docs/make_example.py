"""Generate the README example.

`uv run docs/make_example.py` writes the images and results to the git-ignored
`out/example/`. Add `--update` to overwrite the committed files in `docs/example/`.

Small differences between machines are expected: a few pixels of `subset.png` can change
by one gray level, which slightly shifts the numbers in `result.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from mosaic_inset_mapper._cli import main as run_cli
from mosaic_inset_mapper._io import write_png

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from test_locate_inset import (
    add_noise,
    cut_subset,
    make_rock,
    shrink,
    true_transform,
)

COMMITTED_EXAMPLE = ROOT / "docs" / "example"
SCRATCH_EXAMPLE = ROOT / "out" / "example"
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the README example.")
    parser.add_argument(
        "--update",
        action="store_true",
        help="overwrite the committed files in docs/example/ "
        "(default: write to out/example/)",
    )
    args = parser.parse_args(argv)
    example = COMMITTED_EXAMPLE if args.update else SCRATCH_EXAMPLE

    example.mkdir(parents=True, exist_ok=True)
    rock = make_rock(1, MOSAIC_SIZE)
    subset = cut_subset(rock, true_transform(ROTATION_DEG, SCALE))
    subset_path, mosaic_path = example / "subset.png", example / "mosaic.png"
    write_png(subset_path, add_noise(subset, 4, seed=2))
    write_png(mosaic_path, make_mosaic(shrink(rock), seed=3))

    output = example / "output"
    code = run_cli([str(subset_path), str(mosaic_path), "--out-dir", str(output)])
    if code:
        return code
    # Keep machine-specific absolute paths out of the example.
    report_path = output / "result.json"
    report = json.loads(report_path.read_text())
    for name, path in (("subset", subset_path), ("mosaic", mosaic_path)):
        report["inputs"][name] = str(path.relative_to(ROOT))
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
