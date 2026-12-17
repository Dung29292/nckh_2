"""Capture package with dependency-safe lazy public exports."""
from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    """Import only the capture backend required by the requested symbol."""
    camera_names = {
        "AsyncVideoWriter",
        "LiveCameraReader",
        "finalize_recorded_video",
        "is_mobile_cap",
        "is_mobile_source",
        "open_camera",
        "read_cam_props",
    }
    if name in camera_names:
        from nckh_2.capture import camera_io

        return getattr(camera_io, name)
    if name in {"MobileVideoCapture", "load_mobile_html"}:
        from nckh_2.capture import mobile_camera

        return getattr(mobile_camera, name)
    if name == "record_video":
        from nckh_2.capture.recorder import record_video

        return record_video
    if name in {"choose_sample", "list_samples", "unique_name"}:
        from nckh_2.capture import sample_store

        return getattr(sample_store, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AsyncVideoWriter",
    "LiveCameraReader",
    "MobileVideoCapture",
    "choose_sample",
    "finalize_recorded_video",
    "is_mobile_cap",
    "is_mobile_source",
    "list_samples",
    "load_mobile_html",
    "open_camera",
    "read_cam_props",
    "record_video",
    "unique_name",
]
