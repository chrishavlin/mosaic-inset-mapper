# mosaic-inset-mapper

Find where a subset image sits inside a larger mosaic of the same modality. The
subset can be rotated and at a different scale, and the mosaic can have seams,
uneven tile brightness and small tile misalignments.

## Usage

With [`uv`](https://docs.astral.sh/uv/) installed, run the script directly; `uv`
fetches the dependencies:

```shell
uv run locate_inset.py SUBSET MOSAIC --out-dir out/sample
```

Inputs can be any image format OpenCV reads, and are converted to 8-bit grayscale.
Pure black (0) areas of the mosaic are treated as empty.

By default the search covers scales from 0.1 to 1.5 mosaic pixels per subset pixel.
Use `--scale-range MIN MAX` to change that, for example `--scale-range 0.4 0.6`.

## Example

A synthetic 3x3 tile mosaic, and a subset of the same scene rotated by 25 degrees at
a scale of 0.45:

| Subset | Mosaic |
| --- | --- |
| <img src="docs/example/subset.png" alt="Subset image" width="380"> | <img src="docs/example/mosaic.png" alt="Synthetic tile mosaic" width="380"> |

```shell
uv run locate_inset.py docs/example/subset.png docs/example/mosaic.png --out-dir out/example
```

### `overlay.png`

The mosaic with the subset's outline drawn on it. The cyan edge is the top of the
subset.

<img src="docs/example/output/overlay.png" alt="Mosaic with the located subset outlined" width="600">

### `check.png`

The subset beside the matching mosaic patch, resampled onto the subset's pixel grid,
for checking the match by eye.

<img src="docs/example/output/check.png" alt="Subset beside the matching mosaic patch" width="800">

### `result.json`

The location and its scores. Abridged from the
[full file](docs/example/output/result.json):

```json
{
  "status": "matched",
  "corners": [[697.16, 498.56], [1019.92, 643.49], [903.98, 901.7], [581.21, 756.77]],
  "rotation_deg": 24.181,
  "scale": 0.44226,
  "transform": [[0.4035, -0.1812, 697.27], [0.1812, 0.4035, 498.85]],
  "scores": {"features": 260, "spread": 1.0, "blocks": 1.0, "margin": 65.0}
}
```

- `status`: `matched`, `review` (plausible, check it by eye) or `not_found`. The
  thresholds are provisional, so look at `check.png` before relying on a match.
- `corners`: the subset's top-left, top-right, bottom-right and bottom-left corners,
  in mosaic pixels.
- `rotation_deg`: clockwise rotation of the subset in the mosaic.
- `scale`: mosaic pixels per subset pixel.
- `transform`: 2x3 matrix taking subset pixels to mosaic pixels.

The fit differs slightly from the true rotation and scale because the mosaic's tiles
are deliberately misplaced by up to 8 pixels.

To regenerate the example files, run `uv run docs/make_example.py`.

## Tests

```shell
uv run test_locate_inset.py
```

## License

[BSD 3-Clause](LICENSE)
