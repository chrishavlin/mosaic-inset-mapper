# mosaic-inset-mapper

An image registration utility that finds where a subset image sits inside a
larger mosaic of the same modality. The subset can be rotated and at a
different scale, and the mosaic can have seams, uneven tile brightness and
small tile misalignments. `mosaic-inset-mapper` relies on standard image
processing techniques and has so far only been tested on scanning electron
microscope (SEM) backscattered electron (BSE) images of thin sections and
subsets taken from them.

**This is alpha software: the API and the output format may still change.**

## Install

Requires Python 3.11 or newer.

```shell
pip install mosaic-inset-mapper
```

## Python

### Locate a subset

```python
from pathlib import Path

from mosaic_inset_mapper import load_gray, locate

subset = load_gray(Path("subset.png"))
mosaic = load_gray(Path("mosaic.png"))
result = locate(subset, mosaic)

print(result.status)  # "matched", "review" or "not_found"
if result.status != "not_found":
    print(result.corners)  # 4x2 array, mosaic pixels
    print(result.scale)  # mosaic pixels per subset pixel
    print(result.rotation_deg)  # clockwise
    print(result.transform)  # 2x3 array, subset pixels to mosaic pixels
    print(result.scores)
```

`locate` takes 2D `uint8` arrays. `load_gray` reads any image format OpenCV
reads as such an array. If you already have an array, convert it with
`to_gray8`, which reads color as RGB unless you pass `bgr=True`:

```python
import cv2

from mosaic_inset_mapper import to_gray8

bgr_image = cv2.imread("subset.png", cv2.IMREAD_COLOR)  # OpenCV uses BGR
subset = to_gray8(bgr_image, bgr=True)

rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)  # most other libraries
subset = to_gray8(rgb_image)
```

Arrays that are not 8-bit are stretched to 8 bits between two percentiles.

### Locate several subsets

`locate_many` prepares the mosaic once, which saves time when there are several
subsets and the mosaic is large. It yields one result per subset, in order:

```python
from mosaic_inset_mapper import locate_many

paths = [Path("a.png"), Path("b.png")]
subsets = (load_gray(path) for path in paths)
for path, result in zip(paths, locate_many(subsets, mosaic)):
    print(path.stem, result.status)
```

It takes the same `scale_range` and `config` as `locate`, and gives the same
results. Subsets are taken from the iterable one at a time, so with a generator
they are not all in memory at once.

### Faster two-pass search

Most of a match is spent preparing the full-resolution mosaic. With
`coarse_to_fine=True`, `locate` and `locate_many` first find the rough location
in a shrunken mosaic, then refine it on a crop of the full-resolution mosaic
around that location:

```python
result = locate(subset, mosaic, coarse_to_fine=True)
```

If either pass does not return `matched`, the normal full-resolution search runs
and its result is returned. With `fallback=False` the result is `not_found`
instead, with no candidates, and the full-resolution mosaic is never prepared.
`fallback=False` without `coarse_to_fine=True` raises `ValueError`. The default
is the normal search.

The scores come from the second pass. In particular `margin` is computed on the
crop, so it only compares rivals near the match. Coordinates are in full-mosaic
pixels. In `locate_many` the shrunken mosaic is prepared once, and the full one
only if a subset needs the fallback.

The settings are in the `coarse` table of the
[configuration reference](https://github.com/chrishavlin/mosaic-inset-mapper/blob/main/docs/configuration.md):

- `coarse.shrink` (0.5): factor by which the first pass shrinks the mosaic.
- `coarse.crop_margin` (0.5): margin around the first pass's bounding box, as a
  fraction of its larger side.
- `coarse.scale_tolerance` (1.25): the second pass searches scales within this
  factor of the first pass's scale.

### Timings

The package logs the wall-clock time of each stage at `INFO` to the
`mosaic_inset_mapper` logger. Turn it on with:

```python
import logging

logging.basicConfig(level=logging.INFO)
```

The stages are `prepare_mosaic` (with `mosaic=full`, `coarse` or `crop`),
`match`, `fit`, `score`, `decide`, `pass1`, `pass2`, `fallback` and
`locate_subset`. Per-subset lines carry `subset=<index>`, and the stages of a
two-pass search also `pass=1` or `pass=2`. Each record also has `stage` and
`seconds` attributes. Timings are not stored in the result.

### The result

- `status`: `matched`, `review` (plausible, check it by eye) or `not_found`.
- `corners`: the subset's top-left, top-right, bottom-right and bottom-left
  corners, in mosaic pixels.
- `scale`: mosaic pixels per subset pixel.
- `rotation_deg`: clockwise rotation of the subset in the mosaic, in (-180, 180].
- `transform`: 2x3 matrix taking subset pixels to mosaic pixels.
- `scores`: `features` (distinct matched features), `spread` (fraction of the
  subset they cover, on a coarse grid), `blocks` (fraction of image blocks that
  agree), `median_block_corr`, `usable_blocks` and `margin` (features relative to
  the strongest rival location).
- `tile_shifts`: offsets of the other fits merged into this location, from
  misaligned mosaic tiles.
- `other_candidates`: other possible locations, best first, each with the fields
  above except `status`.

Coordinates are (x, y) with integer values at pixel centers, so the subset's outer
corner is at (-0.5, -0.5).

When `status` is `not_found`, `corners`, `scale`, `rotation_deg`, `transform`,
`scores` and `tile_shifts` are all `None`. Rejected locations are in
`other_candidates`, the best one first. It is empty if there were none.

### Change settings

Narrow the scale range if you know roughly what the scale is. The default is 0.1
to 1.5 mosaic pixels per subset pixel:

```python
result = locate(subset, mosaic, scale_range=(0.4, 0.6))
```

Other settings go in a `LocateConfig`, built from nested dicts, a TOML file
(`LocateConfig.from_toml`) or the config classes:

```python
from mosaic_inset_mapper import LocateConfig

config = LocateConfig.from_dict({"matching": {"ratio_test": 0.8}})
result = locate(subset, mosaic, config=config)
```

See the
[configuration reference](https://github.com/chrishavlin/mosaic-inset-mapper/blob/main/docs/configuration.md)
for every setting.

### Check a match by eye

`draw_overlay` draws the subset's outline on the mosaic, and `draw_check` puts the
subset beside the matching mosaic patch. Both return BGR arrays:

```python
import cv2

from mosaic_inset_mapper import draw_check, draw_overlay

cv2.imwrite("overlay.png", draw_overlay(mosaic, result))
if result.status != "not_found" or result.other_candidates:
    cv2.imwrite("check.png", draw_check(subset, mosaic, result, config))
```

`draw_overlay` also takes a sequence of results, and optionally a label for each,
to show them all on one image:

```python
results = list(locate_many([first, second], mosaic))
cv2.imwrite("overlay.png", draw_overlay(mosaic, results, ["first", "second"]))
```

For a `not_found` result, `draw_check` shows the best rejected candidate, and
raises `ValueError` if there is none.

### Save the result

`result.to_dict()` gives rounded, JSON-ready values:

```python
import json

print(json.dumps(result.to_dict(), indent=2))
```

## Command line

```shell
mosaic-inset-mapper SUBSET MOSAIC --out-dir out/sample
```

This writes `result.json`, `overlay.png` and, if there is a candidate to show,
`check.png` to the output folder, which must not be a folder holding an input
image.

### Several subsets

Give any number of subsets, followed by the mosaic. The mosaic is prepared only
once:

```shell
mosaic-inset-mapper a.png b.png mosaic.png --out-dir out/sample
```

The output folder then holds:

```text
out/sample/
├── overlay.png       every located subset, labeled with its file name
├── a/
│   ├── result.json
│   └── check.png     if there is a candidate to show
└── b/
    ├── result.json
    └── check.png
```

The subfolders and labels are the subset file names without their extensions, so
these must differ by more than case. None of the folders written to may hold an
input image. An unreadable subset is reported and skipped, and the exit code is
then 2. An unreadable mosaic stops the run.

`--no-overlay` writes no `overlay.png`, for one subset or several, and removes an
existing one from the output folder.

`--coarse-to-fine` uses the faster two-pass search described under Python. If it
fails, the full-resolution search runs; add `--no-fallback` to get `not_found`
instead. `--no-fallback` alone is a usage error.

`-v`/`--verbose` prints the time of each stage to stderr, one line per stage and
subset; stdout does not change. The numbers below are made up:

```shell
mosaic-inset-mapper SUBSET MOSAIC --out-dir out/sample -v
```

```text
timing stage=load seconds=0.412 path=mosaic.tif role=mosaic
timing stage=load seconds=0.031 path=subset.tif role=subset
timing stage=prepare_mosaic seconds=9.870 mosaic=full
timing stage=match seconds=0.640 subset=0
timing stage=fit seconds=0.120 subset=0
timing stage=score seconds=0.350 subset=0
timing stage=decide seconds=0.002 subset=0
timing stage=locate_subset seconds=10.990 subset=0
timing stage=write seconds=0.050 path=subset.tif
timing stage=overlay seconds=0.180
timing stage=run seconds=11.700 subsets=1
```

To narrow the scale range:

```shell
mosaic-inset-mapper SUBSET MOSAIC --out-dir out/sample --scale-range 0.4 0.6
```

To change other settings, use a TOML file, `--set` (repeatable, with TOML values),
or both. `--set` and `--scale-range` override the file:

```shell
mosaic-inset-mapper SUBSET MOSAIC --out-dir out/sample \
    --config settings.toml --set matching.ratio_test=0.8
```

`--dump-config` prints the settings in effect as TOML and exits, which is a good
way to start a settings file:

```shell
mosaic-inset-mapper --dump-config > settings.toml
```

### Reproduce a run

`result.json` records the input paths under `inputs` and every setting under
`config`. `--config` reads TOML, so convert the recorded settings first:

```shell
python -c '
import json, sys
from mosaic_inset_mapper import LocateConfig
report = json.load(open(sys.argv[1]))
print(LocateConfig.from_dict(report["config"]).to_toml(), end="")
' out/sample/result.json > settings.toml

mosaic-inset-mapper SUBSET MOSAIC --out-dir out/again --config settings.toml
```

Results can still differ between versions of this package, OpenCV or NumPy.

## Example

A synthetic 3x3 tile mosaic, and a subset of the same scene rotated by 25 degrees at
a scale of 0.45:

| Subset | Mosaic |
| --- | --- |
| <img src="https://raw.githubusercontent.com/chrishavlin/mosaic-inset-mapper/main/docs/example/subset.png" alt="Subset image" width="380"> | <img src="https://raw.githubusercontent.com/chrishavlin/mosaic-inset-mapper/main/docs/example/mosaic.png" alt="Synthetic tile mosaic" width="380"> |

From a clone of the repository:

```shell
mosaic-inset-mapper docs/example/subset.png docs/example/mosaic.png --out-dir out/example
```

### `overlay.png`

The mosaic with the subset's outline drawn on it. The cyan edge is the top of the
subset.

<img src="https://raw.githubusercontent.com/chrishavlin/mosaic-inset-mapper/main/docs/example/output/overlay.png" alt="Mosaic with the located subset outlined" width="600">

### `check.png`

The subset beside the matching mosaic patch, resampled onto the subset's pixel grid,
for checking the match by eye.

<img src="https://raw.githubusercontent.com/chrishavlin/mosaic-inset-mapper/main/docs/example/output/check.png" alt="Subset beside the matching mosaic patch" width="800">

### `result.json`

The values of `result.to_dict()`, plus `inputs` and `config`. Abridged from the
[full file](https://github.com/chrishavlin/mosaic-inset-mapper/blob/main/docs/example/output/result.json):

```json
{
  "status": "matched",
  "corners": [[697.16, 498.56], [1019.92, 643.49], [903.98, 901.7], [581.21, 756.77]],
  "rotation_deg": 24.181,
  "scale": 0.44226,
  "transform": [[0.4035, -0.1812, 697.27], [0.1812, 0.4035, 498.85]],
  "scores": {"features": 260, "spread": 1.0, "blocks": 1.0, "margin": 65.0},
  "inputs": {"subset": "docs/example/subset.png", "mosaic": "docs/example/mosaic.png"},
  "config": {"matching": {"scale_range": [0.1, 1.5], "ratio_test": 0.85}, "seed": 0}
}
```

The fit differs slightly from the true rotation and scale because the mosaic's tiles
are deliberately misplaced by up to 8 pixels.

## Things to know

- **Thresholds are provisional.** The `matched` and `review` thresholds were set
  from a small number of samples, so check matches by eye and use the raw scores
  when choosing your own.
- **OpenCV clash.** `opencv-python` and `opencv-python-headless` (and their
  `opencv-contrib-` variants) all install the `cv2` module and can conflict in one
  environment. This package depends on `opencv-python-headless`. Look for more than
  one of them in `pip list`; errors importing `cv2`, or missing functions, are
  typical signs. Only one should be installed. Uninstall them all, then reinstall
  the one you want, because removing one can delete files the others share.
- **Random seed.** `locate` calls `cv2.setRNGSeed`, which changes OpenCV's random
  state for the whole process. The value is `config.seed`.
- **Zero means empty.** Pure black (0) areas are treated as missing data. This
  includes NaN in float arrays, which becomes 0.

## Development

With [`uv`](https://docs.astral.sh/uv/) installed, run these from a clone of the
repository:

```shell
uv run pytest -q --tb=short            # tests
uv run ruff check                      # lint
uv run ruff format                     # format
uv run docs/make_example.py            # generate the example in out/example/
uv run docs/make_example.py --update   # overwrite the committed docs/example/
```

The example's output differs slightly between machines, so use `--update` only when the
committed files should change.

## License

[BSD 3-Clause](https://github.com/chrishavlin/mosaic-inset-mapper/blob/main/LICENSE)
