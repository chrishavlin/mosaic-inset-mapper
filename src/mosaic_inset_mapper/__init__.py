"""Find where a subset image sits inside a mosaic of the same modality."""

from mosaic_inset_mapper._core import locate, locate_many
from mosaic_inset_mapper._drawing import draw_check, draw_overlay
from mosaic_inset_mapper._io import load_gray, result_schema, to_gray8
from mosaic_inset_mapper._result import Candidate, Result
from mosaic_inset_mapper.config import (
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
)

__all__ = [
    "Candidate",
    "ConversionConfig",
    "DecisionConfig",
    "DetectionConfig",
    "DisplayConfig",
    "FittingConfig",
    "GroupingConfig",
    "LocateConfig",
    "MatchingConfig",
    "PreprocessConfig",
    "Result",
    "ScoringConfig",
    "Thresholds",
    "draw_check",
    "draw_overlay",
    "load_gray",
    "locate",
    "locate_many",
    "result_schema",
    "to_gray8",
]
