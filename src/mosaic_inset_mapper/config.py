"""Tuning settings. Lengths are in mosaic pixels unless a name says otherwise."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Self, TypeVar

T = TypeVar("T")


def _to_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _to_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _check(
    config: object,
    name: str,
    convert: Callable[[str, object], T],
    valid: Callable[[T], bool],
    rule: str,
) -> None:
    """Convert a field of a frozen dataclass in place and validate it."""
    value = getattr(config, name)
    converted = convert(name, value)
    if not valid(converted):
        raise ValueError(f"{name} must be {rule}, got {value!r}")
    object.__setattr__(config, name, converted)


def _check_pair(
    config: object,
    name: str,
    convert: Callable[[str, object], T],
    valid: Callable[[tuple[T, T]], bool],
    rule: str,
) -> None:
    def convert_pair(name: str, value: object) -> tuple[T, T]:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{name} must be a list or tuple, got {value!r}")
        if len(value) != 2:
            raise ValueError(f"{name} must have two items, got {value!r}")
        return convert(f"{name}[0]", value[0]), convert(f"{name}[1]", value[1])

    _check(config, name, convert_pair, valid, rule)


def _check_percentiles(config: object, name: str) -> None:
    _check_pair(
        config,
        name,
        _to_float,
        lambda v: 0 <= v[0] < v[1] <= 100,
        "(low, high) with 0 <= low < high <= 100",
    )


def _check_type(config: object, name: str, expected: type) -> None:
    value = getattr(config, name)
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be a {expected.__name__}, got {value!r}")


def _merge(base: T, data: object, prefix: str = "") -> T:
    """Return `base` with the values from the nested dict `data`."""
    if not isinstance(data, dict):
        name = prefix.rstrip(".") or "config"
        raise TypeError(f"{name} must be a table, got {data!r}")
    known = {field.name for field in fields(base)}
    changes = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if key not in known:
            raise ValueError(f"unknown key {path}")
        current = getattr(base, key)
        if is_dataclass(current):
            value = _merge(current, value, f"{path}.")
        elif isinstance(value, dict):
            raise TypeError(f"{path} must be a value, not a table")
        changes[key] = value
    try:
        return replace(base, **changes)
    except (TypeError, ValueError) as error:
        raise type(error)(f"{prefix}{error}") from None


def _plain(value: object) -> object:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _toml_value(value: object) -> str:
    if type(value) in (int, float):
        return repr(value)
    if type(value) is list:
        return f"[{', '.join(map(_toml_value, value))}]"
    raise TypeError(f"cannot write {value!r} as TOML")


def _toml_tables(table: dict[str, object], name: str = "") -> list[str]:
    """One block of lines per table, each table's own values before its subtables."""
    values = [
        f"{key} = {_toml_value(value)}"
        for key, value in table.items()
        if not isinstance(value, dict)
    ]
    header = [f"[{name}]"] if name else []
    blocks = ["\n".join(header + values)] if values else []
    for key, value in table.items():
        if isinstance(value, dict):
            blocks += _toml_tables(value, f"{name}.{key}" if name else key)
    return blocks


@dataclass(frozen=True, kw_only=True)
class PreprocessConfig:
    """Empty-area masking and local normalization of both images."""

    norm_sigma: float = 20.0
    border_margin: int = 8
    empty_area_size: int = 25  # side of the smallest black square treated as empty
    std_floor: float = 1.0  # gray levels
    std_floor_fraction: float = 0.5  # of the typical local standard deviation
    clip_limit: float = 4.0  # in normalized units

    def __post_init__(self) -> None:
        _check(self, "norm_sigma", _to_float, lambda v: v > 0, "> 0")
        _check(self, "border_margin", _to_int, lambda v: v >= 0, ">= 0")
        _check(self, "empty_area_size", _to_int, lambda v: v >= 1, ">= 1")
        _check(self, "std_floor", _to_float, lambda v: v > 0, "> 0")
        _check(self, "std_floor_fraction", _to_float, lambda v: v >= 0, ">= 0")
        _check(self, "clip_limit", _to_float, lambda v: v > 0, "> 0")


@dataclass(frozen=True, kw_only=True)
class DetectionConfig:
    """SIFT feature detection, tile by tile."""

    tile_size: int = 2048
    tile_overlap: int = 128
    contrast_threshold: float = 0.02

    def __post_init__(self) -> None:
        _check(self, "tile_size", _to_int, lambda v: v >= 1, ">= 1")
        _check(self, "tile_overlap", _to_int, lambda v: v >= 0, ">= 0")
        _check(self, "contrast_threshold", _to_float, lambda v: v > 0, "> 0")


@dataclass(frozen=True, kw_only=True)
class MatchingConfig:
    """The scales to search and how features are matched."""

    scale_range: tuple[float, float] = (0.1, 1.5)  # mosaic pixels per subset pixel
    scale_step: float = math.sqrt(2)
    ratio_test: float = 0.85
    flann_trees: int = 4
    flann_checks: int = 128

    def __post_init__(self) -> None:
        _check_pair(
            self,
            "scale_range",
            _to_float,
            lambda v: 0 < v[0] <= v[1],
            "(min, max) with 0 < min <= max",
        )
        _check(self, "scale_step", _to_float, lambda v: v > 1, "> 1")
        _check(self, "ratio_test", _to_float, lambda v: 0 < v <= 1, "in (0, 1]")
        _check(self, "flann_trees", _to_int, lambda v: v >= 1, ">= 1")
        _check(self, "flann_checks", _to_int, lambda v: v >= 1, ">= 1")


@dataclass(frozen=True, kw_only=True)
class FittingConfig:
    """RANSAC fitting of candidate locations to the matches."""

    ransac_tol: float = 4.0
    ransac_iters: int = 20000
    min_matches: int = 5
    max_candidates: int = 5
    ransac_confidence: float = 0.9999
    attempts_per_candidate: int = 4

    def __post_init__(self) -> None:
        _check(self, "ransac_tol", _to_float, lambda v: v > 0, "> 0")
        _check(self, "ransac_iters", _to_int, lambda v: v >= 1, ">= 1")
        _check(self, "min_matches", _to_int, lambda v: v >= 2, ">= 2")
        _check(self, "max_candidates", _to_int, lambda v: v >= 1, ">= 1")
        _check(self, "ransac_confidence", _to_float, lambda v: 0 < v < 1, "in (0, 1)")
        _check(self, "attempts_per_candidate", _to_int, lambda v: v >= 1, ">= 1")


@dataclass(frozen=True, kw_only=True)
class GroupingConfig:
    """Limits on how far two fits may differ and still be related."""

    max_rotation_deg: float = 4.0
    max_scale_ratio: float = 1.06
    same_place_max_rotation_deg: float = 15.0
    same_place_max_scale_ratio: float = 1.25
    max_shift_fraction: float = 0.25  # of the outline's diagonal

    def __post_init__(self) -> None:
        for name in ("max_rotation_deg", "same_place_max_rotation_deg"):
            _check(self, name, _to_float, lambda v: 0 <= v <= 180, "in [0, 180]")
        for name in ("max_scale_ratio", "same_place_max_scale_ratio"):
            _check(self, name, _to_float, lambda v: v >= 1, ">= 1")
        _check(self, "max_shift_fraction", _to_float, lambda v: v >= 0, ">= 0")


@dataclass(frozen=True, kw_only=True)
class ScoringConfig:
    """How candidates are scored and ranked."""

    block_grid: tuple[int, int] = (6, 5)  # columns, rows
    block_search: int = 6
    block_min_std: float = 0.25  # in normalized units; flatter blocks are not scored
    block_min_corr: float = 0.5
    min_usable_blocks: int = 10
    spread_grid: tuple[int, int] = (4, 4)  # columns, rows
    block_blur_sigma: float = 1.0  # in pixels of the compared blocks
    block_min_size: int = 8  # in pixels of the compared blocks
    block_min_valid_fraction: float = 0.5
    rank_block_offset: float = 0.1  # added to the block score when ranking

    def __post_init__(self) -> None:
        for name in ("block_grid", "spread_grid"):
            _check_pair(self, name, _to_int, lambda v: min(v) >= 1, ">= 1 in both")
        _check(self, "block_search", _to_int, lambda v: v >= 0, ">= 0")
        _check(self, "block_min_std", _to_float, lambda v: v >= 0, ">= 0")
        _check(self, "block_min_corr", _to_float, lambda v: -1 <= v <= 1, "in [-1, 1]")
        _check(self, "min_usable_blocks", _to_int, lambda v: v >= 1, ">= 1")
        _check(self, "block_blur_sigma", _to_float, lambda v: v > 0, "> 0")
        _check(self, "block_min_size", _to_int, lambda v: v >= 1, ">= 1")
        name = "block_min_valid_fraction"
        _check(self, name, _to_float, lambda v: 0 <= v <= 1, "in [0, 1]")
        _check(self, "rank_block_offset", _to_float, lambda v: v >= 0, ">= 0")


@dataclass(frozen=True, kw_only=True)
class Thresholds:
    """Scores a candidate must reach."""

    features: float
    spread: float
    blocks: float
    margin: float

    def __post_init__(self) -> None:
        for name in ("features", "margin"):
            _check(self, name, _to_float, lambda v: v >= 0, ">= 0")
        for name in ("spread", "blocks"):
            _check(self, name, _to_float, lambda v: 0 <= v <= 1, "in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class DecisionConfig:
    """Thresholds for "matched" and "review".

    Provisional: set from a small number of samples.
    """

    matched: Thresholds = Thresholds(features=20, spread=0.4, blocks=0.6, margin=2.0)
    review: Thresholds = Thresholds(features=8, spread=0.2, blocks=0.3, margin=1.2)

    def __post_init__(self) -> None:
        _check_type(self, "matched", Thresholds)
        _check_type(self, "review", Thresholds)


@dataclass(frozen=True, kw_only=True)
class ConversionConfig:
    """How images that are not 8-bit are reduced to 8 bits."""

    percentiles: tuple[float, float] = (0.1, 99.9)

    def __post_init__(self) -> None:
        _check_percentiles(self, "percentiles")


@dataclass(frozen=True, kw_only=True)
class DisplayConfig:
    """Appearance of the check image; does not affect the result."""

    percentiles: tuple[float, float] = (0.5, 99.5)

    def __post_init__(self) -> None:
        _check_percentiles(self, "percentiles")


@dataclass(frozen=True, kw_only=True)
class CoarseConfig:
    """The optional two-pass search: a shrunken mosaic, then a full-resolution crop."""

    shrink: float = 0.5  # factor applied to the mosaic in the first pass
    crop_margin: float = 0.5  # on each side, as a fraction of the larger box side
    scale_tolerance: float = 1.25  # second pass scale is within this factor

    def __post_init__(self) -> None:
        _check(self, "shrink", _to_float, lambda v: 0 < v < 1, "in (0, 1)")
        _check(self, "crop_margin", _to_float, lambda v: v >= 0, ">= 0")
        _check(self, "scale_tolerance", _to_float, lambda v: v > 1, "> 1")


@dataclass(frozen=True, kw_only=True)
class LocateConfig:
    """All the settings of a run; every value has a default."""

    preprocess: PreprocessConfig = PreprocessConfig()
    detection: DetectionConfig = DetectionConfig()
    matching: MatchingConfig = MatchingConfig()
    fitting: FittingConfig = FittingConfig()
    grouping: GroupingConfig = GroupingConfig()
    scoring: ScoringConfig = ScoringConfig()
    decision: DecisionConfig = DecisionConfig()
    conversion: ConversionConfig = ConversionConfig()
    display: DisplayConfig = DisplayConfig()
    coarse: CoarseConfig = CoarseConfig()
    seed: int = 0  # for OpenCV's random number generator

    def __post_init__(self) -> None:
        _check_type(self, "preprocess", PreprocessConfig)
        _check_type(self, "detection", DetectionConfig)
        _check_type(self, "matching", MatchingConfig)
        _check_type(self, "fitting", FittingConfig)
        _check_type(self, "grouping", GroupingConfig)
        _check_type(self, "scoring", ScoringConfig)
        _check_type(self, "decision", DecisionConfig)
        _check_type(self, "conversion", ConversionConfig)
        _check_type(self, "display", DisplayConfig)
        _check_type(self, "coarse", CoarseConfig)
        rule = "a signed 32-bit integer"
        _check(self, "seed", _to_int, lambda v: -(2**31) <= v < 2**31, rule)

    def to_dict(self) -> dict[str, object]:
        """Nested plain values, with pairs as lists."""
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        """Build a config from nested dicts; missing keys keep their defaults."""
        return _merge(cls(), data)

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        with open(path, "rb") as file:
            return cls.from_dict(tomllib.load(file))

    def to_toml(self) -> str:
        return "\n\n".join(_toml_tables(self.to_dict())) + "\n"
