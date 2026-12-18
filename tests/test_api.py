"""Tests for the public API."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import mosaic_inset_mapper as mim

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"
LOCATION_FIELDS = (
    "transform",
    "corners",
    "scale",
    "rotation_deg",
    "scores",
    "tile_shifts",
)


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray]:
    return (
        mim.load_gray(EXAMPLE / "subset.png"),
        mim.load_gray(EXAMPLE / "mosaic.png"),
    )


def layout(value: object) -> object:
    """Dict keys in order, with their nesting."""
    if not isinstance(value, dict):
        return None
    return [(key, layout(item)) for key, item in value.items()]


def test_public_names() -> None:
    assert sorted(mim.__all__) == sorted(
        [
            "locate",
            "locate_many",
            "Result",
            "Candidate",
            "LocateConfig",
            "ConversionConfig",
            "DecisionConfig",
            "DetectionConfig",
            "DisplayConfig",
            "FittingConfig",
            "GroupingConfig",
            "MatchingConfig",
            "PreprocessConfig",
            "ScoringConfig",
            "Thresholds",
            "to_gray8",
            "result_schema",
            "load_gray",
            "draw_overlay",
            "draw_check",
        ]
    )
    for name in mim.__all__:
        assert getattr(mim, name) is not None


def test_to_dict_layout(pair: tuple[np.ndarray, np.ndarray]) -> None:
    expected = json.loads((EXAMPLE / "output" / "result.json").read_text())
    del expected["schema_version"], expected["inputs"], expected["config"]
    report = mim.locate(*pair).to_dict()

    assert layout(report) == layout(expected)
    assert report["other_candidates"]
    for other in report["other_candidates"]:
        assert layout(other) == layout(expected["other_candidates"][0])
    assert json.loads(json.dumps(report)) == report


def test_not_found_keeps_rejected_candidates(
    pair: tuple[np.ndarray, np.ndarray],
) -> None:
    impossible = mim.Thresholds(features=1e9, spread=1, blocks=1, margin=1e9)
    config = mim.LocateConfig(
        scoring=mim.ScoringConfig(min_usable_blocks=10**6),
        decision=mim.DecisionConfig(matched=impossible, review=impossible),
    )
    result = mim.locate(*pair, config=config)

    assert result.status == "not_found"
    assert all(getattr(result, name) is None for name in LOCATION_FIELDS)
    assert result.other_candidates
    assert result.other_candidates[0].scores["features"] >= 20
    report = result.to_dict()
    assert all(report[name] is None for name in LOCATION_FIELDS)
    assert mim.draw_check(*pair, result, config).ndim == 3


def test_draw_check_needs_a_candidate(pair: tuple[np.ndarray, np.ndarray]) -> None:
    empty = dict.fromkeys(LOCATION_FIELDS)
    result = mim.Result(status="not_found", other_candidates=(), **empty)
    with pytest.raises(ValueError, match="candidate"):
        mim.draw_check(*pair, result)


def test_to_gray8_passes_uint8_through() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(mim.to_gray8(image), image)
    for channels in (1, 2):
        stacked = np.dstack([image, 255 - image][:channels])
        np.testing.assert_array_equal(mim.to_gray8(stacked), image)


@pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.float32, np.float64])
def test_to_gray8_stretches_and_keeps_zeros(dtype: type) -> None:
    image = np.linspace(500, 900, 1200).astype(dtype).reshape(30, 40)
    image[:3] = 0
    original = image.copy()
    gray = mim.to_gray8(image)

    assert gray.dtype == np.uint8
    assert not gray[:3].any()
    assert gray[3:].min() > 0
    assert gray.max() == 255
    full = mim.to_gray8(image[3:])
    assert (full.min(), full.max()) == (1, 255)
    np.testing.assert_array_equal(image, original)


def test_to_gray8_stretches_bool() -> None:
    image = np.eye(8, dtype=bool)
    np.testing.assert_array_equal(mim.to_gray8(image) > 0, image)


def test_to_gray8_turns_nan_into_zero() -> None:
    image = np.linspace(1, 2, 100, dtype=np.float32).reshape(10, 10)
    image[0, 0] = np.nan
    original = image.copy()
    gray = mim.to_gray8(image)
    assert gray[0, 0] == 0
    assert gray[1:].min() > 0
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float64])
def test_to_gray8_color_order_and_alpha(dtype: type) -> None:
    rgb = np.random.default_rng(0).integers(1, 200, (20, 30, 3)).astype(dtype)
    original = rgb.copy()
    gray = mim.to_gray8(rgb)

    np.testing.assert_array_equal(mim.to_gray8(rgb[..., ::-1], bgr=True), gray)
    assert not np.array_equal(mim.to_gray8(rgb, bgr=True), gray)
    alpha = np.random.default_rng(1).integers(0, 200, (20, 30)).astype(dtype)
    np.testing.assert_array_equal(mim.to_gray8(np.dstack([rgb, alpha])), gray)
    np.testing.assert_array_equal(rgb, original)


@pytest.mark.parametrize("shape", [(5,), (4, 4, 0), (4, 4, 5), (2, 4, 4, 3), (0, 4)])
def test_to_gray8_rejects_bad_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="image must be"):
        mim.to_gray8(np.zeros(shape, np.uint16))


def test_load_gray_matches_to_gray8(tmp_path: Path) -> None:
    image = np.random.default_rng(0).integers(0, 4000, (20, 30), np.uint16)
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), image)
    np.testing.assert_array_equal(mim.load_gray(path), mim.to_gray8(image))


@pytest.mark.parametrize(
    "image,error",
    [
        (np.zeros((40, 40), np.float32), TypeError),
        ([[0, 0], [0, 0]], TypeError),
        (np.zeros((40, 40, 3), np.uint8), ValueError),
        (np.zeros((0, 40), np.uint8), ValueError),
    ],
)
def test_locate_rejects_bad_input(image: object, error: type[Exception]) -> None:
    good = np.zeros((40, 40), np.uint8)
    for inputs in ((image, good), (good, image)):
        with pytest.raises(error, match="to_gray8"):
            mim.locate(*inputs)
