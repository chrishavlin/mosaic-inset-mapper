"""Tests for the per-stage timing logs."""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import mosaic_inset_mapper as mim
from mosaic_inset_mapper import _core
from mosaic_inset_mapper._cli import main
from mosaic_inset_mapper._timing import timed

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"
SUBSET_PATH = str(EXAMPLE / "subset.png")
MOSAIC_PATH = str(EXAMPLE / "mosaic.png")
LOGGER = "mosaic_inset_mapper"
LINE = re.compile(r"timing stage=(\w+) seconds=\d+\.\d{3}( .*)?$")


@pytest.fixture(scope="module")
def mosaic() -> np.ndarray:
    return mim.load_gray(MOSAIC_PATH)


@pytest.fixture(scope="module")
def example() -> np.ndarray:
    return mim.load_gray(SUBSET_PATH)


def stages(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if hasattr(r, "stage")]


def names(caplog: pytest.LogCaptureFixture) -> Counter[str]:
    return Counter(r.stage for r in stages(caplog))


def with_fields(caplog: pytest.LogCaptureFixture, stage: str, **fields: object):
    return [
        r
        for r in stages(caplog)
        if r.stage == stage and all(r.__dict__.get(k) == v for k, v in fields.items())
    ]


def stderr_stages(text: str) -> list[str]:
    return [m.group(1) for line in text.splitlines() if (m := LINE.match(line))]


def test_timed_logs_record(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    with timed(logging.getLogger(LOGGER + ".x"), "work", subset=2, path="a.tif"):
        pass
    (record,) = caplog.records
    assert record.levelno == logging.INFO
    assert record.stage == "work"
    assert isinstance(record.seconds, float) and record.seconds >= 0
    assert record.subset == 2 and record.path == "a.tif"
    assert re.fullmatch(
        r"timing stage=work seconds=\d+\.\d{3} subset=2 path=a\.tif",
        record.getMessage(),
    )


def test_timed_logs_when_block_raises(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    with (
        pytest.raises(RuntimeError, match="boom"),
        timed(logging.getLogger(LOGGER), "work"),
    ):
        raise RuntimeError("boom")
    assert [r.stage for r in caplog.records] == ["work"]


def test_timed_is_silent_at_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    with timed(logging.getLogger(LOGGER), "work"):
        pass
    assert not caplog.records


def test_locate_logs_each_stage_once(
    example: np.ndarray, mosaic: np.ndarray, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    mim.locate(example, mosaic)
    assert names(caplog) == dict.fromkeys(
        ["prepare_mosaic", "match", "fit", "score", "decide", "locate_subset"], 1
    )
    assert with_fields(caplog, "prepare_mosaic", mosaic="full")


def test_locate_many_logs_per_subset(
    example: np.ndarray, mosaic: np.ndarray, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    list(mim.locate_many([example] * 3, mosaic))
    count = names(caplog)
    assert count["prepare_mosaic"] == 1
    for stage in ["match", "fit", "score", "decide", "locate_subset"]:
        assert count[stage] == 3
        assert [r.subset for r in with_fields(caplog, stage)] == [0, 1, 2]


def test_locate_subset_excludes_iteration(
    example: np.ndarray, mosaic: np.ndarray, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)

    def slow() -> Iterator[np.ndarray]:
        time.sleep(2)
        yield example

    list(mim.locate_many(slow(), mosaic))
    (record,) = with_fields(caplog, "locate_subset")
    inner = sum(r.seconds for r in stages(caplog) if r.stage != "locate_subset")
    assert record.seconds < inner + 1


def test_coarse_to_fine_stages(
    example: np.ndarray, mosaic: np.ndarray, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)
    mim.locate(example, mosaic, coarse_to_fine=True)
    count = names(caplog)
    assert count["pass1"] == count["pass2"] == 1
    assert count["fallback"] == 0
    assert with_fields(caplog, "prepare_mosaic", mosaic="coarse")
    assert with_fields(caplog, "prepare_mosaic", mosaic="crop")
    assert not with_fields(caplog, "prepare_mosaic", mosaic="full")
    assert with_fields(caplog, "match", subset=0, **{"pass": 1})
    assert with_fields(caplog, "match", subset=0, **{"pass": 2})


def test_fallback_stage(
    example: np.ndarray,
    mosaic: np.ndarray,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    locate_prepared = _core._locate_prepared
    calls = []

    def spy(subset, image, prepared, config):
        calls.append(image.shape)
        result = locate_prepared(subset, image, prepared, config)
        return replace(result, status="review") if len(calls) == 2 else result

    monkeypatch.setattr(_core, "_locate_prepared", spy)
    caplog.set_level(logging.INFO, logger=LOGGER)
    mim.locate(example, mosaic, coarse_to_fine=True)
    assert names(caplog)["fallback"] == 1
    assert with_fields(caplog, "prepare_mosaic", mosaic="full")


def test_results_do_not_depend_on_logging(
    example: np.ndarray, mosaic: np.ndarray, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    quiet = mim.locate(example, mosaic)
    caplog.set_level(logging.INFO, logger=LOGGER)
    loud = mim.locate(example, mosaic)
    assert loud.status == quiet.status
    assert np.array_equal(loud.transform, quiet.transform)
    assert loud.scores == quiet.scores


def run_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *extra: str
) -> tuple[str, str]:
    args = [SUBSET_PATH, MOSAIC_PATH, "--out-dir", str(tmp_path / "out"), *extra]
    assert main(args) == 0
    captured = capsys.readouterr()
    return captured.out, captured.err


def test_cli_quiet_without_verbose(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, err = run_cli(tmp_path, capsys)
    assert "timing" not in err
    assert out.startswith(("matched:", "review:", "not_found:"))


def test_cli_verbose(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plain_out, _ = run_cli(tmp_path, capsys)
    out, err = run_cli(tmp_path, capsys, "-v")
    assert out == plain_out
    lines = err.splitlines()
    assert "timing stage=load seconds=" in next(
        line for line in lines if "role=mosaic" in line
    )
    assert any(line.endswith("path=mosaic.png role=mosaic") for line in lines)
    assert any(line.endswith("path=subset.png role=subset") for line in lines)
    assert any(
        line.endswith("path=subset.png") and "stage=write" in line for line in lines
    )
    assert str(EXAMPLE) not in err
    found = set(stderr_stages(err))
    assert {
        "load",
        "write",
        "overlay",
        "run",
        "prepare_mosaic",
        "match",
        "fit",
        "score",
        "decide",
        "locate_subset",
    } <= found
    assert lines[-1].endswith("subsets=1") and "stage=run" in lines[-1]


def test_cli_verbose_no_overlay(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, err = run_cli(tmp_path, capsys, "-v", "--no-overlay")
    assert "overlay" not in stderr_stages(err)
    assert "write" in stderr_stages(err)


def test_cli_verbose_twice_adds_no_handlers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, first = run_cli(tmp_path, capsys, "-v")
    _, second = run_cli(tmp_path, capsys, "-v")
    assert stderr_stages(first) == stderr_stages(second)
    package = logging.getLogger(LOGGER)
    assert [type(h) for h in package.handlers] == [logging.NullHandler]
    assert package.propagate
