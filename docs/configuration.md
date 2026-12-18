# Configuration

Every setting has a default, so you only need to give the ones you change. The
dotted keys below work with `--set KEY=VALUE` and match the tables of a TOML file
and the attributes of `LocateConfig`.

## Settings most people change

| Setting | Change it when |
| --- | --- |
| `matching.scale_range` | You know roughly what the scale is. A narrower range means less searching and rejects fits at other scales. |
| `decision.matched.*`, `decision.review.*` | Too many wrong locations are accepted, or too many correct ones are rejected. |
| `matching.ratio_test` | Too few features match (raise it), or too many wrong ones do (lower it). |

## Example

```toml
seed = 0

[matching]
scale_range = [0.4, 0.6]
ratio_test = 0.8

[decision.matched]
features = 30.0
```

Use it with `--config settings.toml` on the command line, or with
`LocateConfig.from_toml("settings.toml")` in Python. Unknown keys and values of
the wrong type or out of range are errors.

`mosaic-inset-mapper --dump-config` prints every setting in this format.

## Precedence

On the command line, from lowest to highest:

1. The defaults.
2. The `--config` file.
3. `--set` and `--scale-range`. If one key is given to `--set` more than once, the
   last wins. Giving both `--scale-range` and `--set matching.scale_range` is an
   error.

In Python, `locate` starts from the `config` argument, or the defaults without
one, and its `scale_range` argument overrides `config.matching.scale_range`.

## Reference

Lengths are in mosaic pixels unless the description says otherwise. Pairs are
written as lists.

The subset is searched at several reduced sizes, and is never enlarged.
"Pixels of the processed image" means pixels of the mosaic, or of the reduced
subset or mosaic patch being processed.

"Empty" pixels are those in pure black (0) areas at least
`preprocess.empty_area_size` on a side, plus the margin around them. They are
ignored.

### `preprocess`

Applied to both images: finding empty areas, then normalizing each pixel by the
mean and standard deviation of its neighborhood.

| Key | Default | What it does |
| --- | --- | --- |
| `preprocess.norm_sigma` | `20.0` | Gaussian sigma of the neighborhood used to normalize, in pixels of the processed image. Larger values even out only broader changes in brightness and contrast. |
| `preprocess.border_margin` | `8` | Width of the band around empty areas that is also ignored, in pixels of the processed image. Raise it if features are picked up along the edges of empty areas. |
| `preprocess.empty_area_size` | `25` | Side of the smallest black square treated as empty, in pixels of the processed image. Lower values drop smaller black spots; higher values keep larger ones as image content. |
| `preprocess.std_floor` | `1.0` | Smallest standard deviation used to divide, in gray levels. Raising it amplifies noise in flat areas less. |
| `preprocess.std_floor_fraction` | `0.5` | A second floor, as a fraction of the image's median local standard deviation. The larger of the two floors applies. |
| `preprocess.clip_limit` | `4.0` | Normalized values are clipped to plus or minus this many standard deviations. The clipped range is also mapped to 0-255 for feature detection, so raising it lowers the contrast the detector sees. |

### `detection`

SIFT feature detection, done tile by tile to limit memory use.

| Key | Default | What it does |
| --- | --- | --- |
| `detection.tile_size` | `2048` | Side of each tile, in pixels of the processed image. Smaller tiles use less memory. |
| `detection.tile_overlap` | `128` | Extra border read around each tile, in pixels of the processed image, so that features near a tile edge see their surroundings. |
| `detection.contrast_threshold` | `0.02` | SIFT's contrast threshold. Lower values find more, weaker features; higher values find fewer. |

### `matching`

| Key | Default | What it does |
| --- | --- | --- |
| `matching.scale_range` | `[0.1, 1.5]` | Smallest and largest scale accepted, in mosaic pixels per subset pixel. It sets the reduced subset sizes that are searched, and fits outside it are discarded. |
| `matching.scale_step` | `1.4142135623730951` | Largest ratio between neighboring reduced subset sizes. Values closer to 1 search more sizes and take longer. |
| `matching.ratio_test` | `0.85` | A feature match is kept if its nearest descriptor distance is below this fraction of the second nearest. Higher values keep more matches, including more wrong ones. |
| `matching.flann_trees` | `4` | Number of k-d trees in the FLANN index. More trees use more memory and can find better neighbors. |
| `matching.flann_checks` | `128` | Number of leaves FLANN checks per query. More checks give more accurate neighbors and take longer. |

### `fitting`

RANSAC fits of a shift, rotation and uniform scale to the matches. Each fit's
matches are removed before looking for the next one.

| Key | Default | What it does |
| --- | --- | --- |
| `fitting.ransac_tol` | `4.0` | Largest distance between a match and the fit for the match to count as an inlier. It is also the spacing below which matched features count once. Raise it for more distorted mosaics. |
| `fitting.ransac_iters` | `20000` | Largest number of RANSAC iterations per fit. More iterations help when few matches are correct, and take longer. |
| `fitting.min_matches` | `5` | Fewest inliers for a fit to be kept. One less than this is also the smallest rival feature count used in the `margin` score, so raising it lowers `margin`. |
| `fitting.max_candidates` | `5` | Most fits to keep. |
| `fitting.ransac_confidence` | `0.9999` | RANSAC stops early once it is this confident of having the best fit. Values closer to 1 run more iterations. |
| `fitting.attempts_per_candidate` | `4` | RANSAC is run at most this many times `fitting.max_candidates`. Fits outside the scale range use up an attempt. |

### `grouping`

Fits of a misaligned mosaic can differ slightly from tile to tile, so similar
fits are merged into one candidate.

| Key | Default | What it does |
| --- | --- | --- |
| `grouping.max_rotation_deg` | `4.0` | Largest rotation difference, in degrees, between fits merged into one candidate. |
| `grouping.max_scale_ratio` | `1.06` | Largest scale ratio between fits merged into one candidate. |
| `grouping.same_place_max_rotation_deg` | `15.0` | Largest rotation difference, in degrees, for another candidate to count as the same place, and so not as a rival in the `margin` score. |
| `grouping.same_place_max_scale_ratio` | `1.25` | Largest scale ratio for another candidate to count as the same place. |
| `grouping.max_shift_fraction` | `0.25` | Largest distance between the outline centers of two fits, as a fraction of the outline's diagonal. Applies to both merging and "same place". |

### `scoring`

Each candidate is checked by warping the mosaic onto the reduced subset and
correlating them block by block. The `blocks` score is the fraction of scored
blocks that agree.

| Key | Default | What it does |
| --- | --- | --- |
| `scoring.block_grid` | `[6, 5]` | Columns and rows of blocks the subset is divided into. |
| `scoring.block_search` | `6` | How far each block may move to find its best correlation, in pixels of the compared blocks. Raise it to tolerate more misalignment; wrong locations also get more chances to correlate. |
| `scoring.block_min_std` | `0.25` | Subset blocks with a standard deviation below this, in normalized units, are too flat to score. |
| `scoring.block_min_corr` | `0.5` | Correlation a block needs to agree. Raising it lowers the `blocks` score. |
| `scoring.min_usable_blocks` | `10` | Smallest denominator of the `blocks` score, so that a few scored blocks cannot give a high score. |
| `scoring.spread_grid` | `[4, 4]` | Columns and rows of the grid for the `spread` score, the fraction of cells holding a matched feature. |
| `scoring.block_blur_sigma` | `1.0` | Gaussian blur applied before correlating, in pixels of the compared blocks. More blur tolerates small misalignments and hides fine detail. |
| `scoring.block_min_size` | `8` | Blocks with a side shorter than this, in pixels of the compared blocks, are not scored. |
| `scoring.block_min_valid_fraction` | `0.5` | Smallest non-empty fraction of a subset block for it to be scored. |
| `scoring.rank_block_offset` | `0.1` | Candidates are ranked by `features * (rank_block_offset + blocks)`. Higher values give the feature count more weight relative to block agreement. |

### `decision`

**These thresholds are provisional.** They were set from a small number of
samples, so check matches by eye and use the raw scores when choosing your own.

The best-ranked candidate is `matched` if it reaches all four `matched`
thresholds. Otherwise it is `review` if it reaches all four `review` thresholds,
or if its `blocks` score alone reaches `decision.matched.blocks`. Otherwise the
result is `not_found`. Raising a threshold makes its status harder to reach.

| Key | Default | What it does |
| --- | --- | --- |
| `decision.matched.features` | `20.0` | Matched features needed for `matched`, a count. |
| `decision.matched.spread` | `0.4` | `spread` score needed for `matched`, from 0 to 1. |
| `decision.matched.blocks` | `0.6` | `blocks` score needed for `matched`, from 0 to 1. Reaching it is also enough on its own for `review`. |
| `decision.matched.margin` | `2.0` | `margin` needed for `matched`: the candidate's feature count divided by that of the strongest candidate at another place. |
| `decision.review.features` | `8.0` | Matched features needed for `review`, a count. |
| `decision.review.spread` | `0.2` | `spread` score needed for `review`, from 0 to 1. |
| `decision.review.blocks` | `0.3` | `blocks` score needed for `review`, from 0 to 1. |
| `decision.review.margin` | `1.2` | `margin` needed for `review`, a ratio. |

### `conversion`

| Key | Default | What it does |
| --- | --- | --- |
| `conversion.percentiles` | `[0.1, 99.9]` | For images that are not 8-bit, the low and high percentiles stretched to gray levels 1 and 255; values outside them are clipped. Used by `load_gray` and `to_gray8`, not by `locate`. |

### `display`

| Key | Default | What it does |
| --- | --- | --- |
| `display.percentiles` | `[0.5, 99.5]` | Percentiles stretched to 0-255 in the check image. Does not affect the result. |

### `coarse`

Used only with `coarse_to_fine=True` (`--coarse-to-fine`).

| Key | Default | What it does |
| --- | --- | --- |
| `coarse.shrink` | `0.5` | Factor by which the first pass shrinks the mosaic, in (0, 1). |
| `coarse.crop_margin` | `0.5` | Margin added on each side of the first pass's bounding box before cropping, as a fraction of the box's larger side. |
| `coarse.scale_tolerance` | `1.25` | The second pass searches scales from `s / scale_tolerance` to `s * scale_tolerance`, where `s` is the first pass's scale in full-mosaic pixels. Must be above 1. |

### `seed`

| Key | Default | What it does |
| --- | --- | --- |
| `seed` | `0` | Seed for OpenCV's random number generator, a signed 32-bit integer. `locate` sets it with `cv2.setRNGSeed`, for the whole process. |
