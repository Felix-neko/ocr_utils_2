"""Запретные зоны для опорных линий распрямления: полигоны в сайдкарах ``*.baseline_exclusions.xmp``.

Чтение (``read_exclusions``, ``exclusion_polygons``) требует только ``pydantic``. Листы, сетки, оверлеи и запись —
extra ``review``.
"""

from ocr_utils_2.baseline_exclusions.model import (
    ExclusionSidecar,
    Region,
    RegionKind,
    RegionRow,
    RegionsError,
    SuspectReason,
    SuspectRow,
    schema,
)
from ocr_utils_2.baseline_exclusions.xmp import (
    ExclusionError,
    ExclusionReading,
    ExclusionState,
    exclusion_polygons,
    read_exclusions,
)

__all__ = [
    "ExclusionError",
    "ExclusionReading",
    "ExclusionSidecar",
    "ExclusionState",
    "Region",
    "RegionKind",
    "RegionRow",
    "RegionsError",
    "SuspectReason",
    "SuspectRow",
    "exclusion_polygons",
    "read_exclusions",
    "schema",
]
