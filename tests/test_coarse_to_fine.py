"""Tests for the optional two-pass search."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import mosaic_inset_mapper as mim
from mosaic_inset_mapper import _core
from mosaic_inset_mapper._cli import main, parse_args
from mosaic_inset_mapper._geometry import outline
from mosaic_inset_mapper.config import CoarseConfig, LocateConfig

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"
SUBSET_PATH = str(EXAMPLE / "subset.png")
MOSAIC_PATH = str(EXAMPLE / "mosaic.png")


@pytest.fixture(scope="module")
def mosaic() -> np.ndarray:
    return mim.load_gray(MOSAIC_PATH)


@pytest.fixture(scope="module")
def example(mosaic: np.ndarray) -> np.ndarray:
    return mim.load_gray(SUBSET_PATH)


@pytest.fixture(scope="module")
def crop(mosaic: np.ndarray) -> np.ndarray:
    return mosaic[200:600, 150:650].copy()


@pytest.fixture(scope="module")
def noise() -> np.ndarray:
    return np.random.default_rng(0).integers(1, 255, (300, 400), np.uint8)


@pytest.fixture(scope="module")
def plain(example: np.ndarray, mosaic: np.ndarray) -> mim.Result:
    return mim.locate(example, mosaic)


@pytest.fixture(scope="module")
def plain_crop(crop: np.ndarray, mosaic: np.ndarray) -> mim.Result:
    return mim.locate(crop, mosaic)


@pytest.fixture
def prepared(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Shapes of the mosaics prepared, in order."""
    shapes: list[tuple[int, int]] = []
    prepare = _core.prepare_mosaic

    def counted(image: np.ndarray, *args: object) -> object:
        shapes.append(image.shape)
        return prepare(image, *args)

    monkeypatch.setattr(_core, "prepare_mosaic", counted)
    return shapes


def tiny_shrink() -> LocateConfig:
    return LocateConfig(coarse=CoarseConfig(shrink=0.02))


def empty_scale_range(monkeypatch: pytest.MonkeyPatch) -> LocateConfig:
    return LocateConfig(
        matching=replace(LocateConfig().matching, scale_range=(0.1, 0.2)),
        coarse=CoarseConfig(scale_tolerance=1.0001),
    )


def assert_same(a: mim.Result, b: mim.Result) -> None:
    assert a.to_dict() == b.to_dict()


def assert_close(a: mim.Result, b: mim.Result, tol: float = 2.0) -> None:
    assert a.status == b.status == "matched"
    assert np.abs(a.corners - b.corners).max() < tol


def assert_consistent(location: mim.Result | mim.Candidate, shape: tuple[int, ...]):
    mapped = outline(shape) @ location.transform[:, :2].T + location.transform[:, 2]
    assert np.abs(mapped - location.corners).max() < 1e-6


def test_flag_off_is_unchanged(
    example: np.ndarray, mosaic: np.ndarray, plain: mim.Result
) -> None:
    assert_same(mim.locate(example, mosaic, coarse_to_fine=False), plain)


def test_example_pair(
    example: np.ndarray, mosaic: np.ndarray, plain: mim.Result
) -> None:
    result = mim.locate(example, mosaic, coarse_to_fine=True)
    assert_close(result, plain)


def test_plain_crop_is_in_mosaic_coordinates(
    crop: np.ndarray, mosaic: np.ndarray, plain_crop: mim.Result
) -> None:
    result = mim.locate(crop, mosaic, coarse_to_fine=True)
    assert_close(result, plain_crop)
    assert result.corners.min() > 100
    assert result.corners[0] == pytest.approx([149.5, 199.5], abs=2)


@pytest.mark.parametrize("margin", [0.5, 2.0])
def test_shift_is_consistent(
    example: np.ndarray, crop: np.ndarray, mosaic: np.ndarray, margin: float
) -> None:
    config = LocateConfig(coarse=CoarseConfig(crop_margin=margin))
    for subset in (example, crop):
        result = mim.locate(subset, mosaic, config=config, coarse_to_fine=True)
        assert result.status == "matched"
        assert_consistent(result, subset.shape)
        for candidate in result.other_candidates:
            assert_consistent(candidate, subset.shape)


def test_shifts_other_candidates(
    crop: np.ndarray, mosaic: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    locate_prepared = _core._locate_prepared
    seen = []

    def spy(subset, image, prep, config):
        result = locate_prepared(subset, image, prep, config)
        seen.append(result)
        return result

    monkeypatch.setattr(_core, "_locate_prepared", spy)
    result = mim.locate(crop, mosaic, coarse_to_fine=True)
    second = seen[1]
    assert second.status == "matched"
    shift = result.corners - second.corners
    assert np.allclose(shift, shift[0])
    assert len(result.other_candidates) == len(second.other_candidates)
    for new, old in zip(result.other_candidates, second.other_candidates):
        assert np.allclose(new.corners - old.corners, shift[0])
        assert new.scores == old.scores
    assert result.scores == second.scores


def test_noise_is_not_found(noise: np.ndarray, mosaic: np.ndarray) -> None:
    assert mim.locate(noise, mosaic, coarse_to_fine=True).status == "not_found"


def fail_second_pass(monkeypatch: pytest.MonkeyPatch) -> LocateConfig:
    locate_prepared = _core._locate_prepared
    calls = []

    def spy(subset, image, prep, config):
        calls.append(image.shape)
        result = locate_prepared(subset, image, prep, config)
        if len(calls) == 2:
            return replace(result, status="review")
        return result

    monkeypatch.setattr(_core, "_locate_prepared", spy)
    return LocateConfig()


FAILURES: dict[str, Callable[[pytest.MonkeyPatch], LocateConfig]] = {
    "pass1": lambda monkeypatch: tiny_shrink(),
    "pass2": fail_second_pass,
    "scale_range": empty_scale_range,
}


@pytest.mark.parametrize("case", FAILURES)
def test_fallback_equals_flag_off(
    case: str,
    example: np.ndarray,
    mosaic: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
    prepared: list[tuple[int, int]],
) -> None:
    config = FAILURES[case](monkeypatch)
    expected = mim.locate(
        example, mosaic, config=replace(config, coarse=CoarseConfig())
    )
    prepared.clear()
    result = mim.locate(example, mosaic, config=config, coarse_to_fine=True)
    assert_same(result, expected)
    assert mosaic.shape in prepared
    assert prepared.count(mosaic.shape) == 1


@pytest.mark.parametrize("case", FAILURES)
def test_no_fallback_is_not_found(
    case: str,
    example: np.ndarray,
    mosaic: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
    prepared: list[tuple[int, int]],
) -> None:
    config = FAILURES[case](monkeypatch)
    result = mim.locate(
        example, mosaic, config=config, coarse_to_fine=True, fallback=False
    )
    assert result.status == "not_found"
    for name in ("transform", "corners", "scale", "rotation_deg", "scores"):
        assert getattr(result, name) is None
    assert result.tile_shifts is None
    assert result.other_candidates == ()
    assert mosaic.shape not in prepared


def test_fallback_false_needs_flag(example: np.ndarray, mosaic: np.ndarray) -> None:
    with pytest.raises(ValueError, match="coarse_to_fine"):
        mim.locate(example, mosaic, fallback=False)
    with pytest.raises(ValueError, match="coarse_to_fine"):
        mim.locate_many([example], mosaic, fallback=False)


def test_many_prepares_shrunken_mosaic_once(
    example: np.ndarray,
    crop: np.ndarray,
    mosaic: np.ndarray,
    prepared: list[tuple[int, int]],
) -> None:
    results = list(
        mim.locate_many([example, crop, example], mosaic, coarse_to_fine=True)
    )
    assert [r.status for r in results] == ["matched"] * 3
    assert prepared.count((600, 600)) == 1
    assert mosaic.shape not in prepared


def test_many_prepares_full_mosaic_lazily_once(
    example: np.ndarray,
    noise: np.ndarray,
    mosaic: np.ndarray,
    prepared: list[tuple[int, int]],
) -> None:
    taken = []

    def generate():
        for name, subset in (("a", example), ("b", noise), ("c", noise)):
            taken.append(name)
            yield subset

    found = mim.locate_many(generate(), mosaic, coarse_to_fine=True)
    next(found)
    assert mosaic.shape not in prepared
    assert [r.status for r in found] == ["not_found", "not_found"]
    assert prepared.count(mosaic.shape) == 1
    assert prepared.count((600, 600)) == 1


def test_many_without_fallback_never_prepares_full_mosaic(
    example: np.ndarray,
    noise: np.ndarray,
    mosaic: np.ndarray,
    prepared: list[tuple[int, int]],
) -> None:
    results = list(
        mim.locate_many([example, noise], mosaic, coarse_to_fine=True, fallback=False)
    )
    assert [r.status for r in results] == ["matched", "not_found"]
    assert mosaic.shape not in prepared


@pytest.mark.parametrize(
    "name,value",
    [
        ("shrink", 0),
        ("shrink", 1),
        ("shrink", 1.5),
        ("crop_margin", -0.1),
        ("scale_tolerance", 1),
        ("scale_tolerance", 0.9),
    ],
)
def test_coarse_config_rejects(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        CoarseConfig(**{name: value})


def test_coarse_config_round_trips() -> None:
    config = LocateConfig(coarse=CoarseConfig(shrink=0.35, crop_margin=1.0))
    assert LocateConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["coarse"]["shrink"] == 0.35


def test_set_coarse_shrink() -> None:
    _, config = parse_args(["--set", "coarse.shrink=0.35", "--dump-config"])
    assert config.coarse.shrink == 0.35


def test_dump_config_has_coarse_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dump-config"]) == 0
    assert "[coarse]" in capsys.readouterr().out


def test_cli_coarse_to_fine(tmp_path: Path, plain: mim.Result) -> None:
    out = tmp_path / "out"
    args = [SUBSET_PATH, MOSAIC_PATH, "--out-dir", str(out)]
    assert main([*args, "--coarse-to-fine"]) == 0
    data = json.loads((out / "result.json").read_text())
    assert data["status"] == "matched"
    assert np.abs(np.array(data["corners"]) - plain.corners).max() < 2.0
    assert data["config"]["coarse"]["shrink"] == 0.5


def test_cli_no_fallback(tmp_path: Path) -> None:
    out = tmp_path / "out"
    args = [SUBSET_PATH, MOSAIC_PATH, "--out-dir", str(out)]
    assert main([*args, "--coarse-to-fine", "--no-fallback"]) == 0
    assert json.loads((out / "result.json").read_text())["status"] == "matched"


def test_cli_no_fallback_alone_is_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [SUBSET_PATH, MOSAIC_PATH, "--out-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit) as info:
        main([*args, "--no-fallback"])
    assert info.value.code == 2
    assert "--no-fallback" in capsys.readouterr().err
