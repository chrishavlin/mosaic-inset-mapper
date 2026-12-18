"""Find where a subset image sits inside a mosaic of the same modality."""

import logging

from mosaic_inset_mapper._core import locate, locate_many
from mosaic_inset_mapper._drawing import draw_check, draw_overlay
from mosaic_inset_mapper._io import load_gray, to_gray8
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

logging.getLogger("mosaic_inset_mapper").addHandler(logging.NullHandler())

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
    "to_gray8",
]
