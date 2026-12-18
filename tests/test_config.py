"""Tests for the config dataclasses."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import cv2
import numpy as np
import pytest

from mosaic_inset_mapper import (
    ConversionConfig,
    DecisionConfig,
    DetectionConfig,
    DisplayConfig,
    FittingConfig,
    GroupingConfig,
    LocateConfig,
    MatchingConfig,
    PreprocessConfig,
    ScoringConfig,
    Thresholds,
    load_gray,
    locate,
)
from mosaic_inset_mapper._drawing import stretch_contrast
from mosaic_inset_mapper._preprocess import content_mask, normalize

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"
THRESHOLDS = {"features": 1, "spread": 0.5, "blocks": 0.5, "margin": 1}


def test_defaults() -> None:
    assert asdict(LocateConfig()) == {
        "preprocess": {
            "norm_sigma": 20.0,
            "border_margin": 8,
            "empty_area_size": 25,
            "std_floor": 1.0,
            "std_floor_fraction": 0.5,
            "clip_limit": 4.0,
        },
        "detection": {
            "tile_size": 2048,
            "tile_overlap": 128,
            "contrast_threshold": 0.02,
        },
        "matching": {
            "scale_range": (0.1, 1.5),
            "scale_step": math.sqrt(2),
            "ratio_test": 0.85,
            "flann_trees": 4,
            "flann_checks": 128,
        },
        "fitting": {
            "ransac_tol": 4.0,
            "ransac_iters": 20000,
            "min_matches": 5,
            "max_candidates": 5,
            "ransac_confidence": 0.9999,
            "attempts_per_candidate": 4,
        },
        "grouping": {
            "max_rotation_deg": 4.0,
            "max_scale_ratio": 1.06,
            "same_place_max_rotation_deg": 15.0,
            "same_place_max_scale_ratio": 1.25,
            "max_shift_fraction": 0.25,
        },
        "scoring": {
            "block_grid": (6, 5),
            "block_search": 6,
            "block_min_std": 0.25,
            "block_min_corr": 0.5,
            "min_usable_blocks": 10,
            "spread_grid": (4, 4),
            "block_blur_sigma": 1.0,
            "block_min_size": 8,
            "block_min_valid_fraction": 0.5,
            "rank_block_offset": 0.1,
        },
        "decision": {
            "matched": {"features": 20, "spread": 0.4, "blocks": 0.6, "margin": 2.0},
            "review": {"features": 8, "spread": 0.2, "blocks": 0.3, "margin": 1.2},
        },
        "conversion": {"percentiles": (0.1, 99.9)},
        "display": {"percentiles": (0.5, 99.5)},
        "coarse": {"shrink": 0.5, "crop_margin": 0.5, "scale_tolerance": 1.25},
        "seed": 0,
    }


@pytest.mark.parametrize(
    "cls,name,value",
    [
        (PreprocessConfig, "norm_sigma", 0),
        (PreprocessConfig, "norm_sigma", math.inf),
        (PreprocessConfig, "norm_sigma", math.nan),
        (PreprocessConfig, "norm_sigma", 10**400),
        (PreprocessConfig, "border_margin", -1),
        (DetectionConfig, "tile_size", 0),
        (DetectionConfig, "tile_overlap", -1),
        (MatchingConfig, "scale_range", (0, 1)),
        (MatchingConfig, "scale_range", (2, 1)),
        (MatchingConfig, "scale_range", (0.1, 0.5, 1)),
        (MatchingConfig, "scale_step", 1),
        (MatchingConfig, "ratio_test", 0),
        (MatchingConfig, "ratio_test", 1.1),
        (FittingConfig, "ransac_tol", 0),
        (FittingConfig, "ransac_iters", 0),
        (FittingConfig, "min_matches", 1),
        (FittingConfig, "max_candidates", 0),
        (GroupingConfig, "max_rotation_deg", -1),
        (GroupingConfig, "max_rotation_deg", 181),
        (GroupingConfig, "max_scale_ratio", 0.9),
        (GroupingConfig, "same_place_max_rotation_deg", 181),
        (GroupingConfig, "same_place_max_scale_ratio", 0.9),
        (GroupingConfig, "max_shift_fraction", -0.1),
        (ScoringConfig, "block_grid", (0, 5)),
        (ScoringConfig, "block_search", -1),
        (ScoringConfig, "block_min_std", -0.1),
        (ScoringConfig, "block_min_corr", -1.1),
        (ScoringConfig, "block_min_corr", 1.1),
        (ScoringConfig, "min_usable_blocks", 0),
        (ScoringConfig, "spread_grid", (4, 0)),
        (Thresholds, "features", -1),
        (Thresholds, "spread", 1.1),
        (Thresholds, "blocks", -0.1),
        (Thresholds, "margin", -1),
        (PreprocessConfig, "empty_area_size", 0),
        (PreprocessConfig, "std_floor", 0),
        (PreprocessConfig, "std_floor_fraction", -0.1),
        (PreprocessConfig, "clip_limit", 0),
        (DetectionConfig, "contrast_threshold", 0),
        (MatchingConfig, "flann_trees", 0),
        (MatchingConfig, "flann_checks", 0),
        (FittingConfig, "ransac_confidence", 0),
        (FittingConfig, "ransac_confidence", 1),
        (FittingConfig, "attempts_per_candidate", 0),
        (ScoringConfig, "block_blur_sigma", 0),
        (ScoringConfig, "block_min_size", 0),
        (ScoringConfig, "block_min_valid_fraction", -0.1),
        (ScoringConfig, "block_min_valid_fraction", 1.1),
        (ScoringConfig, "rank_block_offset", -0.1),
        (ConversionConfig, "percentiles", (-1, 99)),
        (ConversionConfig, "percentiles", (50, 50)),
        (DisplayConfig, "percentiles", (1, 101)),
        (LocateConfig, "seed", 2**31),
        (LocateConfig, "seed", -(2**31) - 1),
    ],
)
def test_rejects_bad_value(cls: type, name: str, value: object) -> None:
    base = THRESHOLDS if cls is Thresholds else {}
    with pytest.raises(ValueError, match=name) as error:
        cls(**{**base, name: value})
    assert repr(value) in str(error.value)


@pytest.mark.parametrize(
    "cls,name,value",
    [
        (PreprocessConfig, "norm_sigma", "20"),
        (PreprocessConfig, "norm_sigma", True),
        (PreprocessConfig, "border_margin", 8.0),
        (PreprocessConfig, "border_margin", False),
        (MatchingConfig, "scale_range", 1.0),
        (MatchingConfig, "scale_range", (True, 1)),
        (ScoringConfig, "block_grid", (6.0, 5)),
        (Thresholds, "features", None),
        (DecisionConfig, "matched", THRESHOLDS),
        (LocateConfig, "fitting", None),
        (LocateConfig, "conversion", None),
        (LocateConfig, "display", None),
        (LocateConfig, "seed", 0.0),
    ],
)
def test_rejects_wrong_type(cls: type, name: str, value: object) -> None:
    base = THRESHOLDS if cls is Thresholds else {}
    with pytest.raises(TypeError, match=name):
        cls(**{**base, name: value})


def test_rejects_non_finite_pair_item() -> None:
    with pytest.raises(ValueError, match=r"scale_range\[1\].*inf"):
        MatchingConfig(scale_range=(0.1, math.inf))


def test_converts_and_stays_immutable() -> None:
    matching = MatchingConfig(scale_range=[1, 2])
    scoring = ScoringConfig(block_grid=[3, 2])
    preprocess = PreprocessConfig(norm_sigma=10)
    assert matching.scale_range == (1.0, 2.0)
    assert all(type(v) is float for v in matching.scale_range)
    assert scoring.block_grid == (3, 2)
    assert type(preprocess.norm_sigma) is float
    config = LocateConfig(matching=matching, scoring=scoring, preprocess=preprocess)
    assert hash(config)
    with pytest.raises(FrozenInstanceError):
        config.matching = MatchingConfig()
    with pytest.raises(FrozenInstanceError):
        matching.ratio_test = 0.5


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray]:
    return load_gray(EXAMPLE / "subset.png"), load_gray(EXAMPLE / "mosaic.png")


def test_locate_uses_config(pair: tuple[np.ndarray, np.ndarray]) -> None:
    assert locate(*pair).status == "matched"
    matched = Thresholds(features=1e9, spread=0.4, blocks=0.6, margin=2.0)
    config = LocateConfig(decision=DecisionConfig(matched=matched))
    assert locate(*pair, config=config).status == "review"


def test_scale_range_argument_overrides_config(
    pair: tuple[np.ndarray, np.ndarray],
) -> None:
    config = LocateConfig(matching=MatchingConfig(scale_range=(0.1, 0.2)))
    assert locate(*pair, config=config).status == "not_found"
    assert locate(*pair, (0.4, 0.5), config=config).status == "matched"
    with pytest.raises(ValueError, match="scale_range"):
        locate(*pair, (0.5, 0.4), config=config)


def test_clip_limit_bounds_normalize() -> None:
    image = np.full((64, 64), 100, np.uint8)
    image[32, 32] = 255
    mask = np.full(image.shape, 255, np.uint8)
    assert normalize(image, mask, PreprocessConfig()).max() == 4
    assert normalize(image, mask, PreprocessConfig(clip_limit=2)).max() == 2


def test_empty_area_size_decides_what_is_masked() -> None:
    image = np.full((64, 64), 100, np.uint8)
    image[20:40, 20:40] = 0
    assert content_mask(image, PreprocessConfig()).all()
    assert not content_mask(image, PreprocessConfig(empty_area_size=15))[30, 30]


def test_conversion_percentiles_change_load_gray(tmp_path: Path) -> None:
    path = tmp_path / "ramp.png"
    cv2.imwrite(str(path), np.arange(1, 1001, dtype=np.uint16).reshape(25, 40))
    config = LocateConfig(conversion=ConversionConfig(percentiles=(25, 75)))
    default, narrow = load_gray(path), load_gray(path, config)
    assert (default == 255).sum() < 5
    assert (narrow == 255).sum() >= 250


def test_display_percentiles_change_stretch_contrast() -> None:
    image = np.arange(200, dtype=np.uint8).reshape(10, 20)
    default, _ = stretch_contrast(image, DisplayConfig())
    narrow, note = stretch_contrast(image, DisplayConfig(percentiles=(25, 75)))
    assert (narrow == 255).sum() > (default == 255).sum()
    assert "50-149" in note


def test_same_seed_gives_equal_transforms(
    pair: tuple[np.ndarray, np.ndarray],
) -> None:
    config = LocateConfig(seed=7)
    first, second = (locate(*pair, config=config) for _ in range(2))
    assert first.transform is not None and second.transform is not None
    np.testing.assert_array_equal(first.transform, second.transform)
