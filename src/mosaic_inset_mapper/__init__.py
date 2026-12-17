"""Find where a subset image sits inside a mosaic of the same modality."""

from mosaic_inset_mapper._core import locate
from mosaic_inset_mapper._geometry import Result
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
    "locate",
]
