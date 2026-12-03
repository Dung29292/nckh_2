"""Benchmark offline RGB monocular depth estimation FPS, latency, and VRAM on local GPU.

Run via:
    .\\.venv\\Scripts\\python.exe -m nckh_2.evaluation.benchmark_depth
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import yaml

from nckh_2.backends.depth_estimator import (
    AsyncDepthWorker,
    OfflineDepthEstimator,
    has_local_depth_weights,
)
from nckh_2.core import paths


def run_benchmark(
    num_sync_frames: int = 30,
    sim_camera_fps: float = 30.0,
    sim_duration_sec: float = 2.0,
    frame_size: tuple[int, int] = (720, 1280),
) -> dict[str, Any]:
    """Measure synchronous latency, peak VRAM, VRAM release, and 30 FPS async camera throughput."""
    cfg_path = paths.ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    depth_cfg = dict(cfg.get("depth", {}) or {})

    if not has_local_depth_weights(depth_cfg):
        raise FileNotFoundError(
            f"Local offline depth weights not found in '{depth_cfg.get('model_dir', 'models/depth_anything_v2')}'."
        )

    import torch

    h, w = frame_size
    rng = np.random.default_rng(42)
    dummy_frame = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        base_vram_mb = float(torch.cuda.memory_allocated() / (1024.0 ** 2))
    else:
        base_vram_mb = 0.0

    # 1. Synchronous pure-GPU FP16 inference latency + peak VRAM
    est = OfflineDepthEstimator(depth_cfg)
    est.load()
    # Warmup passes for cuDNN / SDPA kernel selection
    for _ in range(5):
        _ = est.predict(dummy_frame)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    for _ in range(num_sync_frames):
        t0 = time.perf_counter()
        _ = est.predict(dummy_frame)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0
    input_size = int(est.input_size)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    est.unload()
    after_unload_vram_mb = float(torch.cuda.memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0

    # 2. Simulated 30 FPS camera loop with AsyncDepthWorker (measures real camera FPS drop)
    period = 1.0 / float(sim_camera_fps)
    n_cam_frames = int(round(sim_camera_fps * sim_duration_sec))

    # Baseline camera loop (no depth)
    t_base0 = time.perf_counter()
    for i in range(n_cam_frames):
        target_t = t_base0 + (i + 1) * period
        rem = target_t - time.perf_counter()
        if rem > 0:
            time.sleep(rem)
    baseline_fps = n_cam_frames / max(time.perf_counter() - t_base0, 1.0e-6)

    # Camera loop with AsyncDepthWorker running concurrently on GPU
    worker = AsyncDepthWorker(depth_cfg)
    worker.start()
    # Wait briefly for worker model load before measuring live loop
    t_wait = time.perf_counter()
    worker.submit(dummy_frame, target_fps=sim_camera_fps)
    while worker.get_latest()[0] is None and (time.perf_counter() - t_wait) < 10.0:
        time.sleep(0.02)

    t_async0 = time.perf_counter()
    for i in range(n_cam_frames):
        worker.submit(dummy_frame, target_fps=sim_camera_fps)
        _ = worker.get_latest()
        target_t = t_async0 + (i + 1) * period
        rem = target_t - time.perf_counter()
        if rem > 0:
            time.sleep(rem)
    async_cam_fps = n_cam_frames / max(time.perf_counter() - t_async0, 1.0e-6)
    _, _, d_stats = worker.get_latest()
    worker.stop()
    final_vram_mb = float(torch.cuda.memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0

    report = {
        "device": device_name,
        "precision": depth_cfg.get("precision", "fp16"),
        "frame_size": [h, w],
        "derived_input_size": input_size,
        "sync_mean_ms": round(float(np.mean(latencies_ms)), 2),
        "sync_p95_ms": round(float(np.percentile(latencies_ms, 95.0)), 2),
        "sync_theoretical_fps": round(1000.0 / max(float(np.mean(latencies_ms)), 0.1), 1),
        "base_vram_mb": round(base_vram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "after_unload_vram_mb": round(after_unload_vram_mb, 1),
        "final_vram_after_worker_stop_mb": round(final_vram_mb, 1),
        "baseline_camera_fps": round(baseline_fps, 2),
        "async_camera_fps": round(async_cam_fps, 2),
        "fps_drop": round(max(0.0, baseline_fps - async_cam_fps), 2),
        "worker_infer_ms": d_stats.infer_ms,
        "worker_depth_fps": d_stats.depth_fps,
        "worker_frame_stride": d_stats.frame_stride,
        "worker_frames_processed": d_stats.frames_processed,
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_benchmark()
