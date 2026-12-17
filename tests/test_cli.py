"""Tests for the command line and the config's dict and TOML forms."""

from __future__ import annotations

import json
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

from mosaic_inset_mapper import LocateConfig
from mosaic_inset_mapper._cli import main, parse_args

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"
IMAGES = [str(EXAMPLE / "subset.png"), str(EXAMPLE / "mosaic.png")]
CHANGED = {
    "preprocess": {"norm_sigma": 12.5, "border_margin": 4},
    "detection": {"tile_size": 1024},
    "matching": {"scale_range": [0.3, 0.7], "ratio_test": 0.8},
    "fitting": {"ransac_tol": 1e-05},
    "grouping": {"max_scale_ratio": 1.1},
    "scoring": {"block_grid": [4, 3]},
    "decision": {"matched": {"features": 25.0}, "review": {"margin": 1.5}},
    "conversion": {"percentiles": [1.0, 99.0]},
    "display": {"percentiles": [2.0, 98.0]},
    "seed": -7,
}


def write(tmp_path: Path, text: str) -> str:
    path = tmp_path / "run.toml"
    path.write_text(text)
    return str(path)


def dumped(capsys: pytest.CaptureFixture[str], *args: str) -> LocateConfig:
    assert main([*args, "--dump-config"]) == 0
    return LocateConfig.from_dict(tomllib.loads(capsys.readouterr().out))


@pytest.mark.parametrize("data", [{}, CHANGED])
def test_round_trips(data: dict[str, object], tmp_path: Path) -> None:
    config = LocateConfig.from_dict(data)
    assert LocateConfig.from_dict(config.to_dict()) == config
    assert LocateConfig.from_toml(write(tmp_path, config.to_toml())) == config


def test_to_dict_is_plain() -> None:
    data = LocateConfig().to_dict()
    assert data["matching"]["scale_range"] == [0.1, 1.5]
    assert json.loads(json.dumps(data)) == data
    assert LocateConfig().to_toml().startswith("seed = 0\n\n[preprocess]\n")


def test_partial_dict_keeps_defaults() -> None:
    config = LocateConfig.from_dict({"decision": {"matched": {"features": 30}}})
    expected = LocateConfig().to_dict()
    expected["decision"]["matched"]["features"] = 30.0
    assert config.to_dict() == expected


@pytest.mark.parametrize(
    "data,error,message",
    [
        ({"sed": 1}, ValueError, "unknown key sed"),
        ({"matching": {"ratio_tset": 1}}, ValueError, "matching.ratio_tset"),
        ({"decision": {"review": {"margn": 1}}}, ValueError, "decision.review.margn"),
        ({"seed": {"x": 1}}, TypeError, "seed must be a value"),
        ({"matching": {"ratio_test": {}}}, TypeError, "matching.ratio_test must be"),
        ({"matching": 1}, TypeError, "matching must be a table"),
        ({"decision": {"matched": 1}}, TypeError, "decision.matched must be a table"),
        ({"matching": {"ratio_test": 2}}, ValueError, "matching.ratio_test must be"),
        ({"matching": {"ratio_test": "a"}}, TypeError, "matching.ratio_test must be"),
        ([], TypeError, "config must be a table"),
    ],
)
def test_from_dict_errors(data: object, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        LocateConfig.from_dict(data)


def test_precedence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write(tmp_path, "seed = 1\n[matching]\nratio_test = 0.7\nflann_trees = 2\n")
    from_file = dumped(capsys, "--config", path)
    assert (from_file.seed, from_file.matching.ratio_test) == (1, 0.7)

    config = dumped(
        capsys,
        "--set",
        "matching.ratio_test=0.6",
        "--config",
        path,
        "--set",
        "matching.ratio_test = 0.65",
        "--set",
        "decision.review.margin=1.4",
        "--scale-range",
        "0.4",
        "0.6",
    )
    assert config.matching.ratio_test == 0.65
    assert config.matching.flann_trees == 2
    assert config.matching.scale_range == (0.4, 0.6)
    assert config.decision.review.margin == 1.4
    assert config.seed == 1


def test_set_parses_pairs(capsys: pytest.CaptureFixture[str]) -> None:
    config = dumped(capsys, "--set", "matching.scale_range=[0.4, 0.6]")
    assert config.matching.scale_range == (0.4, 0.6)


def test_dump_config_output_is_config_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--set", "seed=3", "--dump-config"]) == 0
    text = capsys.readouterr().out
    assert dumped(capsys, "--config", write(tmp_path, text)) == LocateConfig(seed=3)


def test_options_may_separate_the_images(tmp_path: Path) -> None:
    args, _ = parse_args([IMAGES[0], "--out-dir", str(tmp_path), IMAGES[1]])
    assert [str(p) for p in [*args.subsets, args.mosaic]] == IMAGES


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert version("mosaic-inset-mapper") in capsys.readouterr().out


def test_help_lists_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    text = capsys.readouterr().out
    for option in ("--config", "--set", "--scale-range", "--dump-config", "--version"):
        assert option in text


def assert_usage_error(
    capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(args)
    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert message in error
    assert "Traceback" not in error


@pytest.mark.parametrize(
    "args,message",
    [
        (["--set", "seed"], "KEY=VALUE"),
        (["--set", "=1"], "KEY=VALUE"),
        (["--set", "seed=abc"], "not a TOML value"),
        (["--set", "seed=1\nx=2"], "not a TOML value"),
        (["--set", "matching.ratio_tset=0.8"], "matching.ratio_tset"),
        (["--set", "matching=1"], "matching must be a table"),
        (["--set", "seed.x=1"], "seed must be a value"),
        (["--set", "matching.ratio_test=2"], "matching.ratio_test"),
        (["--scale-range", "2", "1"], "matching.scale_range"),
        (["--scale-range", "1", "inf"], "matching.scale_range"),
        (
            ["--scale-range", "1", "2", "--set", "matching.scale_range=[1, 2]"],
            "not both",
        ),
        (
            ["--scale-range", "1", "2", "--set", "matching={scale_range=[1, 2]}"],
            "not both",
        ),
        (["--config", "no-such-file.toml"], "no-such-file.toml"),
    ],
)
def test_bad_flags(
    capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    assert_usage_error(capsys, [*args, "--dump-config"], message)


@pytest.mark.parametrize(
    "content,message",
    [
        (b"seed = ", "run.toml"),
        (b"\xff\xfe", "run.toml"),
        (b"[matching]\nratio_tset = 1\n", "matching.ratio_tset"),
        (b"[matching]\nratio_test = 2\n", "matching.ratio_test"),
        (b"matching = 1\n", "matching must be a table"),
    ],
)
def test_bad_config_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: bytes,
    message: str,
) -> None:
    path = tmp_path / "run.toml"
    path.write_bytes(content)
    assert_usage_error(capsys, ["--config", str(path), "--dump-config"], message)


@pytest.mark.parametrize(
    "args,message",
    [
        ([], "required: subset, mosaic, --out-dir"),
        (IMAGES, "required: --out-dir"),
        (IMAGES[:1], "required: mosaic, --out-dir"),
    ],
)
def test_missing_arguments(
    capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    assert_usage_error(capsys, args, message)


def test_config_is_checked_before_images_are_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["missing.png", "missing.png", "--out-dir", str(tmp_path / "out")]
    assert_usage_error(capsys, [*args, "--set", "sed=1"], "unknown key sed")


def test_run_records_config(tmp_path: Path) -> None:
    args = [*IMAGES, "--out-dir", str(tmp_path), "--set", "matching.ratio_test=0.8"]
    assert main(args) == 0
    report = json.loads((tmp_path / "result.json").read_text())
    assert list(report)[-2:] == ["inputs", "config"]
    assert list(report["inputs"]) == ["subset", "mosaic"]
    assert report["config"]["matching"]["ratio_test"] == 0.8
    assert LocateConfig.from_dict(report["config"]) == parse_args(args)[1]


def test_committed_example_uses_defaults() -> None:
    report = json.loads((EXAMPLE / "output" / "result.json").read_text())
    assert report["config"] == LocateConfig().to_dict()
    assert list(report["inputs"]) == ["subset", "mosaic"]
