"""Tests for matching several subsets against one mosaic."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

import mosaic_inset_mapper as mim
from mosaic_inset_mapper import _cli, _core
from mosaic_inset_mapper._cli import main
from mosaic_inset_mapper._drawing import STATUS_COLOR, TOP_EDGE_COLOR, place_label

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"
MOSAIC = EXAMPLE / "mosaic.png"
NAMES = ("alpha", "noise", "crop")


@pytest.fixture(scope="module")
def mosaic() -> np.ndarray:
    return mim.load_gray(MOSAIC)


@pytest.fixture(scope="module")
def subsets(mosaic: np.ndarray) -> list[np.ndarray]:
    noise = np.random.default_rng(0).integers(1, 255, (300, 400), np.uint8)
    return [
        mim.load_gray(EXAMPLE / "subset.png"),
        noise,
        mosaic[200:600, 150:650].copy(),
    ]


@pytest.fixture(scope="module")
def results(subsets: list[np.ndarray], mosaic: np.ndarray) -> list[mim.Result]:
    return [mim.locate(subset, mosaic) for subset in subsets]


@pytest.fixture(scope="module")
def files(subsets: list[np.ndarray], tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("in")
    for name, image in zip(NAMES, subsets):
        cv2.imwrite(str(folder / f"{name}.png"), image)
    (folder / "broken.png").write_bytes(b"not an image")
    return folder


def test_statuses_cover_found_and_not_found(results: list[mim.Result]) -> None:
    assert [r.status for r in results] == ["matched", "not_found", "matched"]


@pytest.mark.parametrize("order", [1, -1])
def test_matches_separate_calls(
    subsets: list[np.ndarray],
    mosaic: np.ndarray,
    results: list[mim.Result],
    order: int,
) -> None:
    together = mim.locate_many(subsets[::order], mosaic)
    assert [r.to_dict() for r in together] == [r.to_dict() for r in results[::order]]


def test_prepares_mosaic_once(
    subsets: list[np.ndarray], mosaic: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    prepare = _core.prepare_mosaic

    def counted(*args: object) -> object:
        calls.append(args)
        return prepare(*args)

    monkeypatch.setattr(_core, "prepare_mosaic", counted)
    assert len(list(mim.locate_many(subsets, mosaic))) == len(subsets)
    assert len(calls) == 1


def test_takes_a_generator_one_at_a_time(
    subsets: list[np.ndarray], mosaic: np.ndarray
) -> None:
    taken = []

    def generate() -> Iterator[np.ndarray]:
        for index, subset in enumerate(subsets):
            taken.append(index)
            yield subset

    found = mim.locate_many(generate(), mosaic)
    assert taken == []
    for count, _ in enumerate(found, start=1):
        assert taken == list(range(count))


@pytest.mark.parametrize(
    "image,error",
    [
        (np.zeros((40, 40), np.float32), TypeError),
        (np.zeros((0, 4), np.uint8), ValueError),
    ],
)
def test_checks_mosaic_when_called(image: np.ndarray, error: type[Exception]) -> None:
    with pytest.raises(error, match="mosaic"):
        mim.locate_many([], image)


def test_checks_settings_when_called(mosaic: np.ndarray) -> None:
    with pytest.raises(ValueError, match="scale_range"):
        mim.locate_many([], mosaic, (2, 1))


def test_featureless_mosaic(subsets: list[np.ndarray]) -> None:
    blank = np.zeros((500, 500), np.uint8)
    found = list(mim.locate_many(subsets, blank))
    assert [r.status for r in found] == ["not_found"] * len(subsets)


def outlined(mosaic: np.ndarray, found: list[mim.Result]) -> np.ndarray:
    canvas = cv2.cvtColor(mosaic, cv2.COLOR_GRAY2BGR)
    width = max(2, round(max(mosaic.shape) / 800))
    for result in found:
        corners = np.round(result.corners).astype(np.int32)
        cv2.polylines(canvas, [corners], True, STATUS_COLOR[result.status], width)
        cv2.line(canvas, tuple(corners[0]), tuple(corners[1]), TOP_EDGE_COLOR, width)
    return canvas


def test_overlay(mosaic: np.ndarray, results: list[mim.Result]) -> None:
    first, missing, second = results
    np.testing.assert_array_equal(
        mim.draw_overlay(mosaic, first), outlined(mosaic, [first])
    )
    np.testing.assert_array_equal(
        mim.draw_overlay(mosaic, results), outlined(mosaic, [first, second])
    )
    labeled = mim.draw_overlay(mosaic, results, ["a", "b", "c"])
    assert not np.array_equal(labeled, outlined(mosaic, [first, second]))
    # A result with no location gets no label either.
    np.testing.assert_array_equal(
        labeled, mim.draw_overlay(mosaic, [first, second], ["a", "c"])
    )
    np.testing.assert_array_equal(
        mim.draw_overlay(mosaic, missing, ["b"]), outlined(mosaic, [])
    )
    with pytest.raises(ValueError, match="labels"):
        mim.draw_overlay(mosaic, results, ["a"])


def test_labels_stay_inside_and_apart() -> None:
    corners = np.array([[-50.0, -20], [500, -20], [500, 400], [-50, 400]])
    taken: list[tuple[int, int, int, int]] = []
    for _ in range(12):
        box = place_label((80, 20), corners, (300, 320), taken)
        assert 0 <= box[0] < box[2] <= 320
        assert 0 <= box[1] < box[3] <= 300
        for other in taken:
            assert (
                box[2] <= other[0]
                or other[2] <= box[0]
                or box[3] <= other[1]
                or other[3] <= box[1]
            )
        taken.append(box)


def run(files: Path, out: Path, *names: str, extra: tuple[str, ...] = ()) -> int:
    paths = [str(files / f"{name}.png") for name in names]
    return main([*paths, str(MOSAIC), "--out-dir", str(out), *extra])


def written(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def test_cli_several(
    files: Path,
    tmp_path: Path,
    mosaic: np.ndarray,
    results: list[mim.Result],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run(files, tmp_path, *NAMES) == 0

    names = written(tmp_path)
    assert [n for n in names if n.endswith("overlay.png")] == ["overlay.png"]
    for name, expected in zip(NAMES, results):
        report = json.loads((tmp_path / name / "result.json").read_text())
        assert report["status"] == expected.status
        assert report["inputs"] == {
            "subset": str((files / f"{name}.png").resolve()),
            "mosaic": str(MOSAIC.resolve()),
        }
    assert "alpha/check.png" in names
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == [r.status for r in results]
    np.testing.assert_array_equal(
        cv2.imread(str(tmp_path / "overlay.png")),
        mim.draw_overlay(mosaic, results, list(NAMES)),
    )


def test_cli_one(
    files: Path, tmp_path: Path, mosaic: np.ndarray, results: list[mim.Result]
) -> None:
    assert run(files, tmp_path, "alpha") == 0
    assert written(tmp_path) == ["check.png", "overlay.png", "result.json"]
    np.testing.assert_array_equal(
        cv2.imread(str(tmp_path / "overlay.png")),
        mim.draw_overlay(mosaic, results[0]),
    )


@pytest.mark.parametrize("names", [("alpha",), ("alpha", "crop")])
def test_cli_no_overlay(files: Path, tmp_path: Path, names: tuple[str, ...]) -> None:
    (tmp_path / "overlay.png").write_bytes(b"old")
    assert run(files, tmp_path, *names, extra=("--no-overlay",)) == 0
    outputs = written(tmp_path)
    assert not [n for n in outputs if n.endswith("overlay.png")]
    assert len([n for n in outputs if n.endswith("result.json")]) == len(names)


def test_cli_unreadable_subset(
    files: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(files, tmp_path, "alpha", "broken", "crop") == 2
    assert "broken.png" in capsys.readouterr().err
    assert (tmp_path / "alpha" / "result.json").exists()
    assert (tmp_path / "crop" / "result.json").exists()
    assert (tmp_path / "overlay.png").exists()
    assert not (tmp_path / "broken").exists()


def test_cli_no_readable_subset(files: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run(files, out, "broken", "absent") == 2
    assert not out.exists()


def test_cli_unreadable_mosaic(files: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    paths = [str(files / f"{n}.png") for n in ("alpha", "crop", "broken")]
    assert main([*paths, "--out-dir", str(out)]) == 2
    assert not out.exists()


@pytest.mark.parametrize(
    "paths,out,message",
    [
        (["a/x.png", "b/x.tif", "m.png"], "out", "different file names"),
        (["a/x.png", "b/X.png", "m.png"], "out", "different file names"),
        (["a/x.png", "a/x.png", "m.png"], "out", "different file names"),
        (["a/x.png", "b/y.png", "m.png"], "a", "holds an input"),
        (["a/x.png", "b/y.png", "out/m.png"], "out", "holds an input"),
        (["out/x/x.png", "b/y.png", "m.png"], "out", "holds an input"),
        (["a/x.png", "b/y.png", "out/y/m.png"], "out", "holds an input"),
    ],
)
def test_cli_usage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    paths: list[str],
    out: str,
    message: str,
) -> None:
    def fail(*args: object) -> None:
        raise AssertionError("an image was loaded")

    monkeypatch.setattr(_cli, "load_gray", fail)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main([*paths, "--out-dir", out])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
