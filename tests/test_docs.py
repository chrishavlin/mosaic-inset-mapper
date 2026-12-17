"""Keep the README and the configuration reference in step with the code."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

import mosaic_inset_mapper
from mosaic_inset_mapper import LocateConfig

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
REFERENCE = (ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")


def flatten(table: dict[str, object], prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in table.items():
        if isinstance(value, dict):
            flat |= flatten(value, f"{prefix}{key}.")
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def test_reference_lists_every_setting_with_its_default() -> None:
    # Rows of the summary table have no code span in the second column.
    rows = re.findall(r"^\| `([^`]+)` \| `([^`]+)` \|", REFERENCE, re.MULTILINE)
    documented = {key: tomllib.loads(f"v = {default}")["v"] for key, default in rows}

    assert len(documented) == len(rows), "a setting is listed twice"
    # JSON text tells 20 from 20.0, which compare equal.
    assert json.dumps(documented, sort_keys=True) == json.dumps(
        flatten(LocateConfig().to_dict()), sort_keys=True
    )


def test_reference_toml_example_loads(tmp_path: Path) -> None:
    (example,) = re.findall(r"^```toml\n(.*?)^```", REFERENCE, re.MULTILINE | re.DOTALL)
    path = tmp_path / "settings.toml"
    path.write_text(example, encoding="utf-8")

    assert LocateConfig.from_toml(path) != LocateConfig()


def test_readme_has_no_relative_links() -> None:
    targets = [
        *re.findall(r"\]\(\s*<?([^)\s>]+)", README),
        *re.findall(r"\b(?:src|href)\s*=\s*[\"']([^\"']*)", README),
        *re.findall(r"^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)", README, re.MULTILINE),
    ]

    assert targets
    assert [t for t in targets if not t.startswith(("https://", "#"))] == []


@pytest.mark.parametrize("name", mosaic_inset_mapper.__all__)
def test_public_name_has_a_docstring(name: str) -> None:
    doc = getattr(mosaic_inset_mapper, name).__doc__

    # Dataclasses without a docstring get their signature as one.
    assert doc and not doc.startswith(f"{name}(")
