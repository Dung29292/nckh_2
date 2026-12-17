"""NCKH 2 - 3D Spatial Reconstruction Package."""
from __future__ import annotations

from typing import Any

__version__ = "0.2.0"

from nckh_2.core import config, interfaces, paths, types
from nckh_2.pipeline import runner


def __getattr__(name: str) -> Any:
    """Resolve capture helpers lazily so non-capture commands avoid camera/web dependencies."""
    if name in {"choose_sample", "list_samples"}:
        from nckh_2.capture.sample_store import choose_sample, list_samples

        return {"choose_sample": choose_sample, "list_samples": list_samples}[name]
    if name == "record_video":
        from nckh_2.capture.recorder import record_video

        return record_video
    if name == "MobileVideoCapture":
        from nckh_2.capture.mobile_camera import MobileVideoCapture

        return MobileVideoCapture
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "__version__",
    "MobileVideoCapture",
    "choose_sample",
    "config",
    "interfaces",
    "list_samples",
    "paths",
    "record_video",
    "runner",
    "types",
]
