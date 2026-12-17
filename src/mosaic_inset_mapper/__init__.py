"""Find where a subset image sits inside a mosaic of the same modality."""

from mosaic_inset_mapper._core import locate
from mosaic_inset_mapper._geometry import Result

__all__ = ["Result", "locate"]
