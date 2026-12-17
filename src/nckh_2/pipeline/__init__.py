"""Pipeline package with dependency-safe lazy stage exports."""
from __future__ import annotations

from typing import Any

from nckh_2.pipeline.runner import (
    MODES,
    STEPS,
    STEPS_NEED_MODE,
    STEPS_NEED_SOURCE,
    STEP_TITLES,
    run_pipeline,
    run_step,
)


def __getattr__(name: str) -> Any:
    """Load heavy pipeline stages only when their public symbol is requested."""
    if name == "BlurFilterStage":
        from nckh_2.pipeline.blur_filter import BlurFilterStage

        return BlurFilterStage
    if name == "MaskingStage":
        from nckh_2.pipeline.masking import MaskingStage

        return MaskingStage
    if name == "ReconstructStage":
        from nckh_2.pipeline.reconstruct import ReconstructStage

        return ReconstructStage
    if name == "MeshExportStage":
        from nckh_2.pipeline.mesh_export import MeshExportStage

        return MeshExportStage
    if name == "MeshRefineStage":
        from nckh_2.pipeline.mesh_refine import MeshRefineStage

        return MeshRefineStage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BlurFilterStage",
    "MODES",
    "MaskingStage",
    "MeshExportStage",
    "MeshRefineStage",
    "ReconstructStage",
    "STEPS",
    "STEPS_NEED_MODE",
    "STEPS_NEED_SOURCE",
    "STEP_TITLES",
    "run_pipeline",
    "run_step",
]
