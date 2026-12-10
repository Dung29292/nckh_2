"""Offline monocular/temporal RGB depth estimation optimized for 6 GB VRAM GPUs.

Provides:
  - OfflineDepthEstimator: pure-GPU FP16/FP32 inference using local Depth Anything V2
    weights (100% offline via ``local_files_only=True``, zero CPU/PIL processor overhead).
  - AsyncDepthWorker: non-blocking producer-consumer thread with 1-slot overwrite buffer,
    adaptive frame stride, and temporal EMA smoothing so camera capture stays locked at
    19-30 FPS without dropping frames.
  - download_depth_weights: explicit one-time utility to cache weights into ``models/``.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from nckh_2.backends.adaptive import derive_depth_input_size
from nckh_2.backends.device import clear_cuda_cache, get_device
from nckh_2.core import paths

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_COLORMAP_TABLE: dict[str, int] = {
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "magma": cv2.COLORMAP_MAGMA,
    "plasma": cv2.COLORMAP_PLASMA,
    "viridis": cv2.COLORMAP_VIRIDIS,
}


def resolve_depth_model_dir(cfg_depth: dict[str, Any] | None = None) -> Path:
    """Resolve the local offline model directory relative to the project root."""
    rel = str((cfg_depth or {}).get("model_dir", "models/depth_anything_v2")).strip()
    p = Path(rel)
    return p if p.is_absolute() else (paths.ROOT / p)


def has_local_depth_weights(cfg_depth: dict[str, Any] | None = None) -> bool:
    """Return True if local offline depth weights exist in ``model_dir``."""
    model_dir = resolve_depth_model_dir(cfg_depth)
    if not model_dir.exists():
        return False
    has_cfg = (model_dir / "config.json").exists()
    has_weights = (
        (model_dir / "model.safetensors").exists()
        or (model_dir / "pytorch_model.bin").exists()
    )
    return has_cfg and has_weights


def download_depth_weights(cfg_depth: dict[str, Any] | None = None) -> Path:
    """One-time download of Depth Anything V2 weights into the project ``models/`` directory."""
    from transformers import AutoModelForDepthEstimation

    d = cfg_depth or {}
    model_id = str(d.get("model_id", "depth-anything/Depth-Anything-V2-Small-hf"))
    model_dir = resolve_depth_model_dir(d)
    model_dir.mkdir(parents=True, exist_ok=True)
    if has_local_depth_weights(d):
        return model_dir

    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.save_pretrained(str(model_dir))
    del model
    clear_cuda_cache()
    return model_dir


def normalize_depth_map(depth: np.ndarray) -> np.ndarray:
    """Robustly normalize a 2D depth map to ``[0.0, 1.0]`` float32 without NaN/Inf."""
    arr = np.asarray(depth, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros_like(arr, dtype=np.float32)
    valid_vals = arr[finite]
    lo = float(np.percentile(valid_vals, 2.0))
    hi = float(np.percentile(valid_vals, 98.0))
    span = hi - lo
    if span <= 1.0e-6:
        out = np.zeros_like(arr, dtype=np.float32)
        out[finite] = 0.5
        return out
    norm = (arr - lo) / span
    norm = np.where(finite, np.clip(norm, 0.0, 1.0), 0.0)
    return norm.astype(np.float32, copy=False)


def colorize_depth_map(depth_norm: np.ndarray, colormap: str = "inferno") -> np.ndarray:
    """Convert a normalized ``[0, 1]`` depth map into a BGR uint8 preview image."""
    arr = np.clip(np.asarray(depth_norm, dtype=np.float32), 0.0, 1.0)
    u8 = np.round(arr * 255.0).astype(np.uint8)
    cmap_id = _COLORMAP_TABLE.get(str(colormap).strip().lower(), cv2.COLORMAP_INFERNO)
    return cv2.applyColorMap(u8, cmap_id)


def compute_depth_foreground_contrast(
    depth_norm: np.ndarray,
    box_xyxy: list[float] | np.ndarray,
) -> float:
    """Compute signed foreground depth contrast of a candidate box vs its surrounding ring.

    For Depth Anything V2 (inverse-depth convention where larger values are closer to camera),
    a positive contrast indicates the box interior stands closer to the camera than its outer
    context ring (e.g. an object resting on a table/notebook), while a flat background slab
    has near-zero or negative contrast.
    """
    if depth_norm.ndim != 2 or depth_norm.size == 0:
        return 0.0
    h, w = depth_norm.shape
    x1 = int(np.clip(math.floor(float(box_xyxy[0])), 0, w - 1))
    y1 = int(np.clip(math.floor(float(box_xyxy[1])), 0, h - 1))
    x2 = int(np.clip(math.ceil(float(box_xyxy[2])), x1 + 1, w))
    y2 = int(np.clip(math.ceil(float(box_xyxy[3])), y1 + 1, h))

    # Inner core (central 60% of box) avoids border bleed onto background
    bw, bh = x2 - x1, y2 - y1
    ix1 = min(x2 - 1, x1 + int(0.20 * bw))
    ix2 = max(ix1 + 1, x2 - int(0.20 * bw))
    iy1 = min(y2 - 1, y1 + int(0.20 * bh))
    iy2 = max(iy1 + 1, y2 - int(0.20 * bh))
    inner_med = float(np.median(depth_norm[iy1:iy2, ix1:ix2]))

    # Context ring expanded by 25% around box
    pad_x = max(4, int(0.25 * bw))
    pad_y = max(4, int(0.25 * bh))
    ox1 = max(0, x1 - pad_x)
    oy1 = max(0, y1 - pad_y)
    ox2 = min(w, x2 + pad_x)
    oy2 = min(h, y2 + pad_y)

    ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    ring_mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
    ring_vals = depth_norm[oy1:oy2, ox1:ox2][ring_mask]
    if ring_vals.size < 16:
        return 0.0
    outer_med = float(np.median(ring_vals))
    return float(np.clip(inner_med - outer_med, -1.0, 1.0))


@dataclasses.dataclass
class DepthRuntimeStats:
    """Live telemetry snapshot for the asynchronous depth inference worker."""

    infer_ms: float = 0.0
    depth_fps: float = 0.0
    frame_stride: int = 1
    frames_processed: int = 0
    frames_dropped: int = 0
    vram_allocated_mb: float = 0.0
    input_size: int = 0
    device: str = "cpu"


class OfflineDepthEstimator:
    """Offline monocular RGB depth estimator running pure-GPU FP16/FP32 inference."""

    def __init__(self, cfg_depth: dict[str, Any] | None = None, device: str | None = None) -> None:
        self.cfg = dict(cfg_depth or {})
        self.device = device or get_device()
        self.precision = str(self.cfg.get("precision", "fp16")).strip().lower()
        self.use_fp16 = (self.device == "cuda") and (self.precision == "fp16")
        self.model_dir = resolve_depth_model_dir(self.cfg)
        self.input_size, self.vram_info = derive_depth_input_size(self.cfg)
        self._model: Any = None
        self._mean_t: Any = None
        self._std_t: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load local offline depth weights onto the target device."""
        if self._model is not None:
            return
        if not has_local_depth_weights(self.cfg):
            raise FileNotFoundError(
                f"Offline depth weights not found at '{self.model_dir}'. "
                "Run download_depth_weights() once or place Depth-Anything-V2-Small-hf files there."
            )
        import torch
        from transformers import AutoModelForDepthEstimation

        dtype = torch.float16 if self.use_fp16 else torch.float32
        model = AutoModelForDepthEstimation.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            torch_dtype=dtype,
        )
        model.eval()
        model.to(self.device)
        self._model = model
        self._mean_t = torch.tensor(_IMAGENET_MEAN, device=self.device, dtype=dtype).view(1, 3, 1, 1)
        self._std_t = torch.tensor(_IMAGENET_STD, device=self.device, dtype=dtype).view(1, 3, 1, 1)

    def predict(
        self,
        frame_bgr: np.ndarray,
        out_size: tuple[int, int] | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """Estimate normalized relative depth ``[0, 1]`` for a BGR uint8 frame.

        Args:
            frame_bgr: Input BGR uint8 image ``(H, W, 3)``.
            out_size: Optional ``(out_h, out_w)`` output size; defaults to input ``(H, W)``.
        """
        if self._model is None:
            self.load()

        import torch
        import torch.nn.functional as F

        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"Expected BGR image (H, W, 3), got shape {frame_bgr.shape}")

        orig_h, orig_w = frame_bgr.shape[:2]
        tgt_h, tgt_w = out_size if out_size is not None else (orig_h, orig_w)
        dtype = torch.float16 if self.use_fp16 else torch.float32

        # Preserve aspect ratio while fitting longest side to adaptive ViT patch multiple
        patch = max(int(self.cfg.get("patch_size", 14)), 1)
        scale = float(self.input_size) / float(max(orig_h, orig_w, 1))
        in_h = max(patch, int(round((orig_h * scale) / patch)) * patch)
        in_w = max(patch, int(round((orig_w * scale) / patch)) * patch)

        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(frame_bgr))
            if self.device == "cuda":
                t = t.to(self.device, non_blocking=True)
            # BGR -> RGB, HWC -> NCHW, [0, 255] -> [0, 1]
            t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).to(dtype=dtype) * (1.0 / 255.0)
            t = F.interpolate(t, size=(in_h, in_w), mode="bilinear", align_corners=False)
            t = (t - self._mean_t) / self._std_t

            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = self._model(pixel_values=t).predicted_depth
            else:
                pred = self._model(pixel_values=t).predicted_depth

            pred = F.interpolate(
                pred.unsqueeze(1).float(),
                size=(tgt_h, tgt_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            depth_raw = pred.detach().cpu().numpy()

        return normalize_depth_map(depth_raw) if normalize else depth_raw.astype(np.float32, copy=False)

    def unload(self) -> None:
        """Unload model weights and release GPU VRAM cleanly."""
        self._model = None
        self._mean_t = None
        self._std_t = None
        clear_cuda_cache()


class AsyncDepthWorker:
    """Non-blocking producer-consumer depth thread protecting 19-30 FPS camera capture.

    Uses a 1-slot overwrite buffer so the camera/UI loop never blocks on GPU inference.
    Automatically adapts ``frame_stride`` based on measured inference latency and applies
    temporal EMA smoothing to eliminate inter-frame depth flicker.
    """

    def __init__(
        self,
        cfg_depth: dict[str, Any] | None = None,
        estimator: OfflineDepthEstimator | None = None,
        predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.cfg = dict(cfg_depth or {})
        self._estimator = estimator
        self._predict_fn = predict_fn
        self._owns_estimator = (estimator is None) and (predict_fn is None)

        self._colormap = str(self.cfg.get("preview_colormap", "inferno"))
        self._adaptive_stride = bool(self.cfg.get("adaptive_stride", True))
        self._min_stride = max(1, int(self.cfg.get("min_frame_stride", 1)))
        self._ema_alpha = float(np.clip(float(self.cfg.get("temporal_ema_alpha", 0.35)), 0.0, 1.0))

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop_flag = False
        self._thread: threading.Thread | None = None

        self._pending_frame: np.ndarray | None = None
        self._pending_out_size: tuple[int, int] | None = None
        self._submit_counter = 0
        self._target_frame_ms = 1000.0 / 30.0
        self._current_stride = self._min_stride

        self._latest_depth: np.ndarray | None = None
        self._latest_vis: np.ndarray | None = None
        self._ema_depth: np.ndarray | None = None
        self._ema_infer_ms = 0.0
        self._error_msg: str | None = None
        self._stats = DepthRuntimeStats(frame_stride=self._min_stride)

    @property
    def error_message(self) -> str | None:
        with self._lock:
            return self._error_msg

    def start(self) -> None:
        """Start the background inference thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_flag = False
        self._error_msg = None
        self._thread = threading.Thread(target=self._run_loop, name="AsyncDepthWorker", daemon=True)
        self._thread.start()

    def submit(
        self,
        frame_bgr: np.ndarray,
        target_fps: float = 30.0,
        out_size: tuple[int, int] | None = None,
    ) -> bool:
        """Submit the latest camera frame without blocking. Returns True if queued."""
        if self._stop_flag:
            return False
        with self._lock:
            self._submit_counter += 1
            if target_fps > 1.0:
                self._target_frame_ms = 1000.0 / float(target_fps)
            if (self._submit_counter % self._current_stride) != 0:
                return False
            if self._pending_frame is not None:
                self._stats.frames_dropped += 1
            self._pending_frame = frame_bgr
            self._pending_out_size = out_size
        self._event.set()
        return True

    def get_latest(self) -> tuple[np.ndarray | None, np.ndarray | None, DepthRuntimeStats]:
        """Return ``(latest_depth_norm, latest_depth_vis_bgr, stats_snapshot)`` without blocking."""
        with self._lock:
            stats_copy = dataclasses.replace(self._stats)
            return self._latest_depth, self._latest_vis, stats_copy

    def _run_loop(self) -> None:
        try:
            if self._predict_fn is None:
                if self._estimator is None:
                    self._estimator = OfflineDepthEstimator(self.cfg)
                self._estimator.load()
                with self._lock:
                    self._stats.input_size = int(self._estimator.input_size)
                    self._stats.device = str(self._estimator.device)
        except Exception as exc:
            with self._lock:
                self._error_msg = str(exc)
            return

        while not self._stop_flag:
            if not self._event.wait(timeout=0.05):
                continue
            self._event.clear()

            with self._lock:
                frame = self._pending_frame
                out_size = self._pending_out_size
                self._pending_frame = None
                self._pending_out_size = None
            if frame is None:
                continue

            t0 = time.perf_counter()
            try:
                if self._predict_fn is not None:
                    depth_curr = normalize_depth_map(self._predict_fn(frame))
                else:
                    depth_curr = self._estimator.predict(frame, out_size=out_size)
            except Exception as exc:
                with self._lock:
                    self._error_msg = str(exc)
                continue
            infer_ms = (time.perf_counter() - t0) * 1000.0

            # Temporal EMA smoothing prevents inter-frame depth flicker
            if (
                self._ema_alpha > 0.0
                and self._ema_alpha < 1.0
                and self._ema_depth is not None
                and self._ema_depth.shape == depth_curr.shape
            ):
                depth_smooth = (
                    self._ema_alpha * depth_curr + (1.0 - self._ema_alpha) * self._ema_depth
                ).astype(np.float32, copy=False)
            else:
                depth_smooth = depth_curr
            self._ema_depth = depth_smooth

            vis_bgr = colorize_depth_map(depth_smooth, self._colormap)

            vram_mb = 0.0
            try:
                import torch
                if torch.cuda.is_available():
                    vram_mb = float(torch.cuda.memory_allocated() / (1024.0 ** 2))
            except Exception:
                pass

            with self._lock:
                if self._ema_infer_ms <= 0.0:
                    self._ema_infer_ms = infer_ms
                else:
                    self._ema_infer_ms = 0.25 * infer_ms + 0.75 * self._ema_infer_ms

                if self._adaptive_stride and self._target_frame_ms > 0.0:
                    needed = int(math.ceil(self._ema_infer_ms / self._target_frame_ms))
                    self._current_stride = max(self._min_stride, min(needed, 6))

                self._latest_depth = depth_smooth
                self._latest_vis = vis_bgr
                self._stats.infer_ms = round(self._ema_infer_ms, 2)
                self._stats.depth_fps = round(1000.0 / max(self._ema_infer_ms, 0.1), 1)
                self._stats.frame_stride = int(self._current_stride)
                self._stats.frames_processed += 1
                self._stats.vram_allocated_mb = round(vram_mb, 1)

        if self._owns_estimator and self._estimator is not None:
            self._estimator.unload()

    def stop(self) -> None:
        """Stop the background worker and release GPU memory cleanly."""
        self._stop_flag = True
        self._event.set()
        still_alive = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            still_alive = self._thread.is_alive()
        self._thread = None
        if not still_alive and self._owns_estimator and self._estimator is not None:
            self._estimator.unload()


def export_depth_frames(
    sample_name: str,
    cfg: dict[str, Any] | None = None,
    colormap: str | None = None,
    side_by_side: bool = False,
    out_dir: Path | None = None,
) -> Path:
    """Convert all sharp RGB frames of a sample into colorized depth frames for visual inspection.

    Never modifies original images in ``data/samples/<sample_name>/frames_sharp/``.
    Writes colorized depth frames and a 4x3 overview contact sheet into
    ``outputs/<sample_name>/frames_depth/`` (or ``out_dir`` if specified).
    """
    sdir = paths.sample_dir(sample_name)
    frames_dir = sdir / "frames_sharp"
    if not frames_dir.exists():
        raise FileNotFoundError(f"Missing frames_sharp directory for sample '{sample_name}': {frames_dir}")
    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No frame_*.jpg files found in {frames_dir}")

    depth_cfg = dict((cfg or {}).get("depth", {}) if isinstance(cfg, dict) else {})
    cmap = str(colormap or depth_cfg.get("preview_colormap", "inferno"))
    target_dir = Path(out_dir) if out_dir is not None else (paths.output_dir(sample_name) / "frames_depth")
    target_dir.mkdir(parents=True, exist_ok=True)

    est = OfflineDepthEstimator(depth_cfg)
    t_start = time.perf_counter()
    saved_paths: list[Path] = []
    try:
        for fp in frame_paths:
            bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            depth_norm = normalize_depth_map(est.predict(bgr))
            vis = colorize_depth_map(depth_norm, cmap)
            if side_by_side:
                if vis.shape[:2] != bgr.shape[:2]:
                    vis = cv2.resize(vis, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
                out_img = np.hstack([bgr, vis])
            else:
                out_img = vis
            out_fp = target_dir / fp.name
            cv2.imwrite(str(out_fp), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_paths.append(out_fp)
    finally:
        est.unload()

    # Build a 4x3 overview contact sheet of 12 evenly spaced depth frames
    if saved_paths:
        n_grid = min(12, len(saved_paths))
        idxs = np.linspace(0, len(saved_paths) - 1, n_grid, dtype=int)
        cols_g = 4
        rows_g = int(math.ceil(n_grid / float(cols_g)))
        tile_w = 640 if side_by_side else 400
        sample_img = cv2.imread(str(saved_paths[0]), cv2.IMREAD_COLOR)
        tile_h = max(1, int(round(tile_w * sample_img.shape[0] / max(sample_img.shape[1], 1))))
        canvas = np.zeros((rows_g * tile_h, cols_g * tile_w, 3), dtype=np.uint8)
        for pos, idx in enumerate(idxs):
            img_i = cv2.imread(str(saved_paths[int(idx)]), cv2.IMREAD_COLOR)
            if img_i is None:
                continue
            tile = cv2.resize(img_i, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            cv2.putText(
                tile,
                saved_paths[int(idx)].stem,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            r, c = divmod(pos, cols_g)
            canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile
        cv2.imwrite(str(target_dir / "depth_grid_overview.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])

    elapsed = time.perf_counter() - t_start
    print(
        f"[Depth Export] {sample_name}: converted {len(saved_paths)}/{len(frame_paths)} frames "
        f"({cmap}, side_by_side={side_by_side}) in {elapsed:.2f}s -> {target_dir}"
    )
    return target_dir


def _cli_main() -> None:
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Convert sample RGB frames into colorized offline depth frames.")
    parser.add_argument("--name", required=True, help="Sample name inside data/samples/<name>/frames_sharp/")
    parser.add_argument("--colormap", default=None, help="Colormap: inferno | turbo | magma")
    parser.add_argument("--side-by-side", action="store_true", help="Save RGB + Depth side by side")
    args = parser.parse_args()

    cfg_path = paths.ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    export_depth_frames(
        sample_name=args.name,
        cfg=cfg,
        colormap=args.colormap,
        side_by_side=bool(args.side_by_side),
    )


if __name__ == "__main__":
    _cli_main()
