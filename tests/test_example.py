"""Pin `locate` to the committed README example."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mosaic_inset_mapper import locate
from mosaic_inset_mapper.locate_inset import load_gray

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "example"


def test_example_matches_committed_result() -> None:
    expected = json.loads((EXAMPLE / "output" / "result.json").read_text())
    result = locate(
        load_gray(EXAMPLE / "subset.png"), load_gray(EXAMPLE / "mosaic.png")
    )

    assert result.status == expected["status"]
    assert result.best is not None
    fit = result.best.best
    np.testing.assert_allclose(result.best.corners, expected["corners"], atol=2)
    assert fit.rotation_deg == pytest.approx(expected["rotation_deg"], abs=0.3)
    assert fit.scale == pytest.approx(expected["scale"], rel=0.01)
    transform = np.array(expected["transform"])
    np.testing.assert_allclose(fit.transform[:, :2], transform[:, :2], atol=0.005)
    np.testing.assert_allclose(fit.transform[:, 2], transform[:, 2], atol=2)

    scores, pinned = result.best.scores, expected["scores"]
    assert scores.keys() == pinned.keys()
    assert scores["features"] == pytest.approx(pinned["features"], rel=0.1)
    assert scores["spread"] == pytest.approx(pinned["spread"], abs=0.1)
    assert scores["blocks"] == pytest.approx(pinned["blocks"], abs=0.1)
    assert scores["median_block_corr"] == pytest.approx(
        pinned["median_block_corr"], abs=0.02
    )
    assert scores["usable_blocks"] == pytest.approx(pinned["usable_blocks"], abs=1)
    # The runner-up has only a handful of features, so this ratio moves in big steps.
    assert scores["margin"] == pytest.approx(pinned["margin"], rel=0.5)
