"""Tests that result.schema.json and the real result.json output stay in step."""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable
from importlib import resources
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from mosaic_inset_mapper import Candidate, LocateConfig, Result, result_schema
from mosaic_inset_mapper._cli import main
from mosaic_inset_mapper._io import write_result

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"
IMAGES = [str(EXAMPLE / "subset.png"), str(EXAMPLE / "mosaic.png")]
VALIDATOR = Draft202012Validator(result_schema())


def committed() -> dict[str, object]:
    return json.loads((EXAMPLE / "output" / "result.json").read_text())


def test_schema_is_valid() -> None:
    Draft202012Validator.check_schema(result_schema())


def test_result_schema_matches_file() -> None:
    path = resources.files("mosaic_inset_mapper").joinpath("result.schema.json")
    assert result_schema() == json.loads(path.read_text(encoding="utf-8"))


def test_committed_example_is_valid() -> None:
    report = committed()
    VALIDATOR.validate(report)
    assert next(iter(report)) == "schema_version"


def test_cli_output_is_valid(tmp_path: Path) -> None:
    assert main([*IMAGES, "--out-dir", str(tmp_path / "out")]) == 0
    report = json.loads((tmp_path / "out" / "result.json").read_text())
    VALIDATOR.validate(report)
    assert next(iter(report)) == "schema_version"


def test_cli_output_for_several_subsets_is_valid(tmp_path: Path) -> None:
    inputs = tmp_path / "in"
    inputs.mkdir()
    for name in ("a", "b"):
        shutil.copy(IMAGES[0], inputs / f"{name}.png")
    args = [
        str(inputs / "a.png"),
        str(inputs / "b.png"),
        IMAGES[1],
        "--out-dir",
        str(tmp_path / "out"),
    ]
    assert main(args) == 0
    for name in ("a", "b"):
        report = json.loads((tmp_path / "out" / name / "result.json").read_text())
        VALIDATOR.validate(report)


def test_not_found_result_is_valid(tmp_path: Path) -> None:
    candidate = Candidate(
        transform=np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 6.0]]),
        corners=np.array([[0.0, 0.0], [9.0, 0.0], [9.0, 9.0], [0.0, 9.0]]),
        scale=1.0,
        rotation_deg=0.0,
        scores={"features": 3.0, "spread": 0.1, "blocks": 0.0, "margin": 0.5},
        tile_shifts=[],
    )
    result = Result(
        status="not_found",
        transform=None,
        corners=None,
        scale=None,
        rotation_deg=None,
        scores=None,
        tile_shifts=None,
        other_candidates=(candidate,),
    )
    blank = np.zeros((20, 20), np.uint8)
    inputs = {"subset": "s.png", "mosaic": "m.png"}
    write_result(tmp_path, blank, blank, result, inputs, LocateConfig())
    report = json.loads((tmp_path / "result.json").read_text())
    assert report["corners"] is None
    assert len(report["other_candidates"]) == 1
    VALIDATOR.validate(report)


def null_corners(report: dict[str, object]) -> None:
    report["corners"] = None


def three_corners(report: dict[str, object]) -> None:
    report["corners"] = report["corners"][:3]  # type: ignore[index]


def drop_margin(report: dict[str, object]) -> None:
    del report["scores"]["margin"]  # type: ignore[call-overload]


def add_key(report: dict[str, object]) -> None:
    report["extra"] = 1


def drop_version(report: dict[str, object]) -> None:
    del report["schema_version"]


def not_found_with_corners(report: dict[str, object]) -> None:
    for key in ("rotation_deg", "scale", "transform", "scores", "tile_shifts"):
        report[key] = None
    report["status"] = "not_found"


@pytest.mark.parametrize(
    "change",
    [
        null_corners,
        not_found_with_corners,
        three_corners,
        drop_margin,
        add_key,
        drop_version,
    ],
)
def test_invalid_documents_are_rejected(
    change: Callable[[dict[str, object]], None],
) -> None:
    report = copy.deepcopy(committed())
    change(report)
    assert not VALIDATOR.is_valid(report)


def test_not_found_needs_null_location() -> None:
    report = copy.deepcopy(committed())
    report["status"] = "not_found"
    assert not VALIDATOR.is_valid(report)


def test_candidate_cannot_have_null_or_status() -> None:
    report = copy.deepcopy(committed())
    location = {
        k: report[k]
        for k in (
            "corners",
            "rotation_deg",
            "scale",
            "transform",
            "scores",
            "tile_shifts",
        )
    }
    report["other_candidates"] = [location]
    assert VALIDATOR.is_valid(report)
    report["other_candidates"] = [{**location, "corners": None}]
    assert not VALIDATOR.is_valid(report)
    report["other_candidates"] = [{**location, "status": "matched"}]
    assert not VALIDATOR.is_valid(report)
