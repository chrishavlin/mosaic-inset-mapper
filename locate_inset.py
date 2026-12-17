# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
"""Find where a subset image sits inside a mosaic of the same modality.

uv run locate_inset.py SUBSET MOSAIC --out-dir out/sample
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Lengths are in mosaic pixels unless a name says otherwise.
NORM_SIGMA = 20.0
BORDER_MARGIN = 8
SIFT_TILE = 2048
SIFT_TILE_OVERLAP = 128
DEFAULT_SCALE_RANGE = (0.1, 1.5)
SCALE_STEP = math.sqrt(2)
RATIO_TEST = 0.85
RANSAC_TOL = 4.0
RANSAC_ITERS = 20000
MIN_FIT_MATCHES = 5
MAX_CANDIDATES = 5

GROUP_POSE = (4.0, 1.06)  # rotation in degrees, scale ratio
SAME_PLACE_POSE = (15.0, 1.25)
GROUP_SHIFT_FRACTION = 0.25  # of the outline's diagonal

BLOCK_GRID = (6, 5)  # columns, rows
BLOCK_SEARCH = 6
BLOCK_MIN_STD = 0.25  # in normalized units; flatter blocks are not scored
BLOCK_MIN_CORR = 0.5
MIN_USABLE_BLOCKS = 10
SPREAD_GRID = (4, 4)

# Provisional: set from two samples and their mismatched pairs.
MATCHED = {"features": 20, "spread": 0.4, "blocks": 0.6, "margin": 2.0}
REVIEW = {"features": 8, "spread": 0.2, "blocks": 0.3, "margin": 1.2}


@dataclass
class Fit:
    """A similarity transform from subset pixels to mosaic pixels."""

    transform: np.ndarray
    points: np.ndarray  # supporting features, in subset pixels

    @property
    def scale(self) -> float:
        return float(math.hypot(self.transform[0, 0], self.transform[1, 0]))

    @property
    def rotation_deg(self) -> float:
        """Clockwise as seen on screen, in (-180, 180]."""
        return math.degrees(math.atan2(self.transform[1, 0], self.transform[0, 0]))

    def apply(self, points: np.ndarray) -> np.ndarray:
        return points @ self.transform[:, :2].T + self.transform[:, 2]


@dataclass
class Candidate:
    """Fits that agree on rotation and scale and differ by a small shift."""

    fits: list[Fit]
    corners: np.ndarray
    shifts: list[list[float]]
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def best(self) -> Fit:
        return self.fits[0]


@dataclass
class Result:
    status: str
    candidates: list[Candidate]

    @property
    def best(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None


def content_mask(image: np.ndarray) -> np.ndarray:
    """Mask (255 = usable) that drops empty black areas but keeps small dark holes."""
    empty = cv2.morphologyEx(
        (image == 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)
    )
    margin = 2 * BORDER_MARGIN + 1
    grown = cv2.dilate(empty, np.ones((margin, margin), np.uint8))
    return np.where(grown > 0, 0, 255).astype(np.uint8)


def normalize(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Local z-score, ignoring masked pixels, which come back as 0."""

    def blur(values: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(values, (0, 0), NORM_SIGMA)

    values = image.astype(np.float32)
    weights = (mask > 0).astype(np.float32)
    total = np.maximum(blur(weights), 1e-3)
    mean = blur(values * weights) / total
    variance = blur(((values - mean) * weights) ** 2) / total
    std = np.sqrt(np.maximum(variance, 0))
    typical = float(np.median(std[mask > 0])) if mask.any() else 0.0
    floor = max(1.0, 0.5 * typical)
    return np.clip((values - mean) / np.maximum(std, floor), -4, 4) * weights


def detect(normalized: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SIFT positions and RootSIFT descriptors, tile by tile to bound memory."""
    image = np.clip(normalized * 32 + 128, 0, 255).astype(np.uint8)
    sift = cv2.SIFT_create(contrastThreshold=0.02)
    height, width = image.shape
    positions, descriptors = [], []
    for top in range(0, height, SIFT_TILE):
        for left in range(0, width, SIFT_TILE):
            y0, x0 = max(0, top - SIFT_TILE_OVERLAP), max(0, left - SIFT_TILE_OVERLAP)
            y1 = top + SIFT_TILE + SIFT_TILE_OVERLAP
            x1 = left + SIFT_TILE + SIFT_TILE_OVERLAP
            window = (slice(y0, y1), slice(x0, x1))
            keypoints, found = sift.detectAndCompute(image[window], mask[window])
            if not keypoints:
                continue
            xy = np.array([k.pt for k in keypoints], np.float32) + (x0, y0)
            owned = (
                (xy[:, 0] >= left)
                & (xy[:, 0] < left + SIFT_TILE)
                & (xy[:, 1] >= top)
                & (xy[:, 1] < top + SIFT_TILE)
            )
            positions.append(xy[owned])
            descriptors.append(found[owned])
    if not positions:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    desc = np.concatenate(descriptors)
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-6))
    return np.concatenate(positions).astype(np.float32), desc.astype(np.float32)


def resize_by(image: np.ndarray, factor: float) -> np.ndarray:
    size = (
        max(1, round(image.shape[1] * factor)),
        max(1, round(image.shape[0] * factor)),
    )
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def subset_factors(scale_range: tuple[float, float]) -> list[float]:
    """Reduced subset sizes covering the scale range, never enlarging."""
    low, high = (min(1.0, s) for s in scale_range)
    steps = max(1, math.ceil(math.log(high / low) / math.log(SCALE_STEP)))
    return sorted({float(f) for f in np.geomspace(high, low, steps + 1)}, reverse=True)


def match_features(
    subset: np.ndarray, mosaic: np.ndarray, scale_range: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Putative matches as paired (subset, mosaic) pixel positions."""
    empty = np.empty((0, 2), np.float32)
    mosaic_mask = content_mask(mosaic)
    mosaic_xy, mosaic_desc = detect(normalize(mosaic, mosaic_mask), mosaic_mask)
    if len(mosaic_xy) < 2:
        return empty, empty
    cv2.setRNGSeed(0)
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 128})
    matcher.add([mosaic_desc])
    matcher.train()

    sources, targets = [empty], [empty]
    for factor in subset_factors(scale_range):
        small = resize_by(subset, factor)
        small_mask = content_mask(small)
        xy, desc = detect(normalize(small, small_mask), small_mask)
        if not len(xy):
            continue
        ratio = np.array(subset.shape[::-1]) / np.array(small.shape[::-1])
        for near, far in matcher.knnMatch(desc, k=2):
            if near.distance < RATIO_TEST * far.distance:
                sources.append(((xy[near.queryIdx] + 0.5) * ratio - 0.5)[None])
                targets.append(mosaic_xy[near.trainIdx][None])
    return (
        np.concatenate(sources).astype(np.float32),
        np.concatenate(targets).astype(np.float32),
    )


def distinct(points: np.ndarray, spacing: float) -> np.ndarray:
    """Collapse points that share a cell, so repeat detections count once."""
    cells = np.floor(points / spacing).astype(int)
    _, first = np.unique(cells, axis=0, return_index=True)
    return points[np.sort(first)]


def fit_candidates(
    source: np.ndarray, target: np.ndarray, scale_range: tuple[float, float]
) -> list[Fit]:
    """Peel off up to MAX_CANDIDATES similarity fits, strongest first."""
    fits: list[Fit] = []
    cv2.setRNGSeed(0)
    for _ in range(4 * MAX_CANDIDATES):
        if len(fits) == MAX_CANDIDATES or len(source) < MIN_FIT_MATCHES:
            break
        transform, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=RANSAC_TOL,
            maxIters=RANSAC_ITERS,
            confidence=0.9999,
        )
        if transform is None:
            break
        used = inliers.ravel().astype(bool)
        if used.sum() < MIN_FIT_MATCHES:
            break
        fit = Fit(transform, source[used])
        if scale_range[0] <= fit.scale <= scale_range[1]:
            fit.points = distinct(fit.points, RANSAC_TOL / fit.scale)
            fits.append(fit)
        source, target = source[~used], target[~used]
    return sorted(fits, key=lambda f: -len(f.points))


def outline(shape: tuple[int, ...]) -> np.ndarray:
    """Subset corners in order: top-left, top-right, bottom-right, bottom-left."""
    height, width = shape[:2]
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], float) - 0.5


def center_shift(
    fit: Fit, lead: Fit, shape: tuple[int, ...], pose: tuple[float, float]
) -> np.ndarray | None:
    """Offset of `fit` from `lead` at the subset's center, or None if unrelated."""
    corners = outline(shape)
    center = corners.mean(axis=0, keepdims=True)
    turn = (fit.rotation_deg - lead.rotation_deg + 180) % 360 - 180
    stretch = max(fit.scale / lead.scale, lead.scale / fit.scale)
    shift = (fit.apply(center) - lead.apply(center))[0]
    diagonal = float(np.linalg.norm(corners[2] - corners[0])) * lead.scale
    if abs(turn) > pose[0] or stretch > pose[1]:
        return None
    if np.linalg.norm(shift) > GROUP_SHIFT_FRACTION * diagonal:
        return None
    return shift


def group_fits(fits: list[Fit], shape: tuple[int, ...]) -> list[Candidate]:
    groups: list[Candidate] = []
    for fit in fits:
        for group in groups:
            shift = center_shift(fit, group.best, shape, GROUP_POSE)
            if shift is not None:
                group.fits.append(fit)
                group.shifts.append([float(v) for v in shift])
                break
        else:
            groups.append(Candidate([fit], fit.apply(outline(shape)), []))
    return groups


def warp_to_subset(
    mosaic: np.ndarray, fit: Fit, size: tuple[int, int], factor: float
) -> np.ndarray:
    """Sample the mosaic on the subset's pixel grid, reduced by `factor`."""
    to_subset = np.array(
        [[1 / factor, 0, 0.5 / factor - 0.5], [0, 1 / factor, 0.5 / factor - 0.5]]
    )
    matrix = fit.transform[:, :2] @ to_subset
    matrix[:, 2] += fit.transform[:, 2]
    return cv2.warpAffine(
        mosaic, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


def block_correlations(subset: np.ndarray, mosaic: np.ndarray, fit: Fit) -> np.ndarray:
    """Best local correlation per block; NaN where a block cannot be scored."""
    factor = min(1.0, fit.scale)
    small = resize_by(subset, factor)
    height, width = small.shape
    patch = warp_to_subset(mosaic, fit, (width, height), factor)
    small_mask, patch_mask = content_mask(small), content_mask(patch)
    left = cv2.GaussianBlur(normalize(small, small_mask), (0, 0), 1.0)
    right = cv2.GaussianBlur(normalize(patch, patch_mask), (0, 0), 1.0)

    columns, rows = BLOCK_GRID
    xs = np.linspace(0, width, columns + 1).astype(int)
    ys = np.linspace(0, height, rows + 1).astype(int)
    scores = np.full((rows, columns), np.nan)
    pad = BLOCK_SEARCH
    for row in range(rows):
        for column in range(columns):
            y0, y1, x0, x1 = ys[row], ys[row + 1], xs[column], xs[column + 1]
            block = left[y0:y1, x0:x1]
            if min(block.shape) < 8 or block.std() < BLOCK_MIN_STD:
                continue
            if (small_mask[y0:y1, x0:x1] > 0).mean() < 0.5:
                continue
            area = right[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]
            found = cv2.matchTemplate(area, block, cv2.TM_CCOEFF_NORMED)
            scores[row, column] = float(np.nan_to_num(found, posinf=0, neginf=0).max())
    return scores


def feature_spread(points: np.ndarray, shape: tuple[int, ...]) -> float:
    """Fraction of a coarse grid over the subset that holds a matched feature."""
    cells = np.floor(points / np.array(shape[1::-1]) * np.array(SPREAD_GRID))
    cells = np.clip(cells, 0, np.array(SPREAD_GRID) - 1)
    return len(np.unique(cells, axis=0)) / (SPREAD_GRID[0] * SPREAD_GRID[1])


def score(candidate: Candidate, subset: np.ndarray, mosaic: np.ndarray) -> None:
    points = np.concatenate([fit.points for fit in candidate.fits])
    points = distinct(points, RANSAC_TOL / candidate.best.scale)
    blocks = np.stack([block_correlations(subset, mosaic, f) for f in candidate.fits])
    blocks = np.nan_to_num(blocks, nan=-1).max(axis=0)
    usable = blocks[blocks > -1]
    candidate.scores = {
        "features": len(points),
        "spread": feature_spread(points, subset.shape),
        "blocks": float((usable >= BLOCK_MIN_CORR).sum())
        / max(usable.size, MIN_USABLE_BLOCKS),
        "median_block_corr": float(np.median(usable)) if usable.size else 0.0,
        "usable_blocks": int(usable.size),
    }


def decide(candidates: list[Candidate]) -> str:
    if not candidates:
        return "not_found"
    scores = candidates[0].scores
    if all(scores[name] >= limit for name, limit in MATCHED.items()):
        return "matched"
    if all(scores[name] >= limit for name, limit in REVIEW.items()):
        return "review"
    # Wrong locations almost never agree block by block, even when features are few.
    if scores["blocks"] >= MATCHED["blocks"]:
        return "review"
    return "not_found"


def locate(
    subset: np.ndarray,
    mosaic: np.ndarray,
    scale_range: tuple[float, float] | None = None,
) -> Result:
    """Locate `subset` in `mosaic`; both are 8-bit grayscale arrays.

    `scale_range` bounds the scale in mosaic pixels per subset pixel.
    """
    limits = scale_range or DEFAULT_SCALE_RANGE
    source, target = match_features(subset, mosaic, limits)
    candidates = group_fits(fit_candidates(source, target, limits), subset.shape)
    for candidate in candidates:
        score(candidate, subset, mosaic)
    candidates.sort(key=lambda c: -c.scores["features"] * (0.1 + c.scores["blocks"]))
    for candidate in candidates:
        # A distorted refit of the same spot is not a competing location.
        rivals = [
            c.scores["features"]
            for c in candidates
            if center_shift(c.best, candidate.best, subset.shape, SAME_PLACE_POSE)
            is None
        ]
        rival = max([*rivals, MIN_FIT_MATCHES - 1])
        candidate.scores["margin"] = candidate.scores["features"] / rival
    return Result(decide(candidates), candidates)


def load_gray(path: Path) -> np.ndarray:
    """Read any OpenCV-supported image as 8-bit grayscale."""
    raw = np.fromfile(path, np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if image is None:
        raise ValueError(f"cannot read {path} as an image")
    if image.ndim == 3:
        if image.shape[2] >= 3:
            color = image[..., :3]
            if color.dtype not in (np.uint8, np.uint16):
                color = color.astype(np.float32)
            image = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        else:
            image = image[..., 0]
    if image.dtype == np.uint8:
        return image
    values = np.nan_to_num(image.astype(np.float32))
    low, high = np.percentile(values, (0.1, 99.9))
    stretched = (values - low) / max(float(high - low), 1e-6) * 254 + 1
    # Zero marks empty mosaic, so it must survive the stretch.
    return np.where(values == 0, 0, np.clip(stretched, 1, 255)).astype(np.uint8)


STATUS_COLOR = {
    "matched": (0, 255, 0),
    "review": (0, 165, 255),
    "not_found": (0, 0, 255),
}
TOP_EDGE_COLOR = (255, 255, 0)


def draw_overlay(mosaic: np.ndarray, result: Result) -> np.ndarray:
    """Mosaic with the outline; the subset's top edge is cyan. Bare if not found."""
    canvas = cv2.cvtColor(mosaic, cv2.COLOR_GRAY2BGR)
    if result.status == "not_found" or result.best is None:
        return canvas
    corners = np.round(result.best.corners).astype(np.int32)
    width = max(2, round(max(mosaic.shape) / 800))
    cv2.polylines(canvas, [corners], True, STATUS_COLOR[result.status], width)
    top_left, top_right = (tuple(int(v) for v in c) for c in corners[:2])
    cv2.line(canvas, top_left, top_right, TOP_EDGE_COLOR, width)
    return canvas


def stretch_contrast(image: np.ndarray) -> tuple[np.ndarray, str]:
    """Spread the 0.5-99.5 percentile range over 0-255, and say so."""
    low, high = np.percentile(image, (0.5, 99.5))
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


def draw_check(subset: np.ndarray, mosaic: np.ndarray, result: Result) -> np.ndarray:
    """Subset (left) beside the best candidate's mosaic patch (right)."""
    assert result.best is not None
    fit = result.best.best
    patch = warp_to_subset(mosaic, fit, subset.shape[::-1], 1.0)
    left, left_note = stretch_contrast(subset)
    right, right_note = stretch_contrast(patch)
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


def describe(candidate: Candidate) -> dict[str, object]:
    fit = candidate.best
    return {
        "corners": candidate.corners.round(2).tolist(),
        "rotation_deg": round(fit.rotation_deg, 3),
        "scale": round(fit.scale, 5),
        "transform": fit.transform.tolist(),
        "scores": {name: round(v, 3) for name, v in candidate.scores.items()},
        "tile_shifts": [[round(v, 1) for v in shift] for shift in candidate.shifts],
    }


def write_outputs(
    out_dir: Path,
    subset: np.ndarray,
    mosaic: np.ndarray,
    result: Result,
    inputs: dict[str, object],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    location: dict[str, object] = dict.fromkeys(
        ("corners", "rotation_deg", "scale", "transform", "scores", "tile_shifts")
    )
    others = result.candidates
    if result.best is not None and result.status != "not_found":
        location = describe(result.best)
        others = result.candidates[1:]
    report = {
        "status": result.status,
        **location,
        "other_candidates": [describe(c) for c in others],
        "inputs": inputs,
    }
    (out_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    write_png(out_dir / "overlay.png", draw_overlay(mosaic, result))
    check = out_dir / "check.png"
    if result.best is not None:
        write_png(check, draw_check(subset, mosaic, result))
    else:
        check.unlink(missing_ok=True)


def write_png(path: Path, image: np.ndarray) -> None:
    cv2.imencode(".png", image)[1].tofile(path)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locate a subset image in a mosaic.")
    parser.add_argument("subset", type=Path)
    parser.add_argument("mosaic", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--scale-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="mosaic pixels per subset pixel (default: {:g} to {:g})".format(
            *DEFAULT_SCALE_RANGE
        ),
    )
    args = parser.parse_args(argv)
    if args.scale_range and not 0 < args.scale_range[0] <= args.scale_range[1]:
        parser.error("--scale-range needs 0 < MIN <= MAX")
    sources = {args.subset.resolve().parent, args.mosaic.resolve().parent}
    if args.out_dir.resolve() in sources:
        parser.error("--out-dir must not be a folder that holds an input image")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scale_range = tuple(args.scale_range) if args.scale_range else None
    try:
        subset, mosaic = load_gray(args.subset), load_gray(args.mosaic)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    result = locate(subset, mosaic, scale_range)
    inputs = {
        "subset": str(args.subset.resolve()),
        "mosaic": str(args.mosaic.resolve()),
        "scale_range": scale_range or DEFAULT_SCALE_RANGE,
    }
    write_outputs(args.out_dir, subset, mosaic, result, inputs)
    print(f"{result.status}: {args.out_dir / 'result.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
