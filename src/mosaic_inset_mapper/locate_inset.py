"""Compatibility re-exports; the code lives in the other modules."""

from mosaic_inset_mapper._cli import main
from mosaic_inset_mapper._core import locate
from mosaic_inset_mapper._drawing import describe_warp
from mosaic_inset_mapper._geometry import Fit, Result, outline
from mosaic_inset_mapper._io import load_gray, write_png

__all__ = [
    "Fit",
    "Result",
    "describe_warp",
    "load_gray",
    "locate",
    "main",
    "outline",
    "write_png",
]
