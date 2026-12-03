"""Unit tests for offline RGB depth estimation, adaptive VRAM sizing, async worker, and masking prior."""
from __future__ import annotations

import time
import unittest

import numpy as np

from nckh_2.backends.adaptive import derive_depth_input_size
from nckh_2.backends.depth_estimator import (
    AsyncDepthWorker,
    colorize_depth_map,
    compute_depth_foreground_contrast,
    normalize_depth_map,
)
from nckh_2.pipeline.masking import score_detection_candidates
from nckh_2.pipeline.reconstruct import enhance_image_for_mvs


class TestDepthEstimator(unittest.TestCase):
    def test_derive_depth_input_size_respects_patch_multiple_and_vram_bounds(self) -> None:
        cfg = {"input_size_bounds": [336, 518], "patch_size": 14, "vram_budget_frac": 0.20, "precision": "fp16"}

        sz_cpu, info_cpu = derive_depth_input_size(cfg, free_bytes_override=0.0)
        self.assertEqual(sz_cpu, 336)
        self.assertEqual(sz_cpu % 14, 0)
        self.assertEqual(info_cpu["free_vram_gb"], 0.0)

        sz_6gb, info_6gb = derive_depth_input_size(cfg, free_bytes_override=5.5 * (1024.0 ** 3))
        self.assertGreaterEqual(sz_6gb, 336)
        self.assertLessEqual(sz_6gb, 518)
        self.assertEqual(sz_6gb % 14, 0)
        self.assertGreater(info_6gb["budget_gb"], 0.5)

        sz_2gb, _ = derive_depth_input_size(cfg, free_bytes_override=1.5 * (1024.0 ** 3))
        self.assertLessEqual(sz_2gb, sz_6gb)
        self.assertEqual(sz_2gb % 14, 0)

    def test_normalize_and_colorize_depth_map_handles_nan_inf_and_constant(self) -> None:
        raw = np.array([[0.0, np.nan, 10.0], [np.inf, 5.0, -np.inf]], dtype=np.float32)
        norm = normalize_depth_map(raw)
        self.assertEqual(norm.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(norm)))
        self.assertGreaterEqual(float(norm.min()), 0.0)
        self.assertLessEqual(float(norm.max()), 1.0)

        const_norm = normalize_depth_map(np.full((8, 8), 3.14, dtype=np.float32))
        self.assertTrue(np.allclose(const_norm, 0.5))

        vis = colorize_depth_map(norm, colormap="inferno")
        self.assertEqual(vis.shape, (2, 3, 3))
        self.assertEqual(vis.dtype, np.uint8)

    def test_depth_foreground_contrast_promotes_protruding_object_over_flat_support(self) -> None:
        h, w = 200, 300
        # Flat support background at relative inverse-depth 0.25; centered object closer at 0.85
        depth = np.full((h, w), 0.25, dtype=np.float32)
        depth[60:140, 120:180] = 0.85

        obj_box = [120.0, 60.0, 180.0, 140.0]
        support_box = [40.0, 30.0, 260.0, 180.0]
        c_obj = compute_depth_foreground_contrast(depth, obj_box)
        c_sup = compute_depth_foreground_contrast(depth, support_box)
        self.assertGreater(c_obj, 0.45)
        self.assertLess(c_sup, 0.10)

        # Even if both have identical detector confidence, depth prior ranks the protruding object first
        ranked = score_detection_candidates(
            boxes=[support_box, obj_box],
            scores=[0.60, 0.55],
            img_size=(w, h),
            cfg_m={},
            depth_map=depth,
            depth_weight=0.35,
        )
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0][1], obj_box)

    def test_async_depth_worker_non_blocking_at_30fps_with_adaptive_stride_and_ema(self) -> None:
        def mock_predict(frame: np.ndarray) -> np.ndarray:
            time.sleep(0.025)  # Simulate 25 ms inference
            val = float(frame[0, 0, 0]) / 255.0
            out = np.full((32, 32), val, dtype=np.float32)
            out[0, 0] = 0.0
            out[-1, -1] = 1.0
            return out

        worker = AsyncDepthWorker(
            cfg_depth={"adaptive_stride": True, "min_frame_stride": 1, "temporal_ema_alpha": 0.4},
            predict_fn=mock_predict,
        )
        worker.start()
        try:
            t_start = time.perf_counter()
            n_frames = 15
            for idx in range(n_frames):
                frame = np.full((64, 64, 3), min(255, 50 + idx * 10), dtype=np.uint8)
                worker.submit(frame, target_fps=30.0)
                _, _, _ = worker.get_latest()
                time.sleep(1.0 / 60.0)
            elapsed = time.perf_counter() - t_start
            # Wait briefly for at least 1 inference to finish
            deadline = time.perf_counter() + 1.0
            depth_norm, depth_vis, stats = worker.get_latest()
            while depth_norm is None and time.perf_counter() < deadline:
                time.sleep(0.01)
                depth_norm, depth_vis, stats = worker.get_latest()

            # Producer loop must stay responsive (never stall synchronously; allow Windows 15.6ms sleep granularity)
            self.assertLess(elapsed, 0.70)
            self.assertIsNotNone(depth_norm)
            self.assertIsNotNone(depth_vis)
            self.assertGreaterEqual(stats.frames_processed, 1)
            self.assertGreater(stats.infer_ms, 10.0)
            self.assertGreaterEqual(stats.frame_stride, 1)
        finally:
            worker.stop()

    def test_enhance_image_for_mvs_boosts_low_contrast_without_changing_shape(self) -> None:
        # Simulate a low-contrast white plastic mouse shell with faint micro-gradient
        yy, xx = np.mgrid[0:128, 0:128]
        base = np.clip(220 + 6 * np.sin(xx / 6.0) + 4 * np.cos(yy / 7.0), 0, 255).astype(np.uint8)
        bgr = np.stack([base, base, base], axis=-1)

        enh = enhance_image_for_mvs(bgr, clahe_clip=2.0, clahe_grid=8, unsharp_amount=0.35)
        self.assertEqual(enh.shape, bgr.shape)
        self.assertEqual(enh.dtype, np.uint8)
        self.assertGreater(float(enh.std()), float(bgr.std()))

        noop = enhance_image_for_mvs(bgr, clahe_clip=0.0, unsharp_amount=0.0)
        self.assertTrue(np.array_equal(noop, bgr))

    def test_fit_robust_disparity_scale_shift_rejects_outliers(self) -> None:
        from nckh_2.backends.depth_fusion import fit_robust_disparity_scale_shift

        rng = np.random.default_rng(7)
        d_rel = rng.uniform(0.1, 1.0, size=600)
        d_true = 0.45 * d_rel + 0.12 + rng.normal(0.0, 0.004, size=600)
        # Inject 20% gross outliers
        d_true[:120] += rng.uniform(0.4, 1.0, size=120)

        a, b, inlier_ratio, ok = fit_robust_disparity_scale_shift(
            d_rel, d_true, rel_tol=0.06, min_anchors=200, seed=42
        )
        self.assertTrue(ok)
        self.assertGreaterEqual(inlier_ratio, 0.78)
        self.assertAlmostEqual(a, 0.45, delta=0.015)
        self.assertAlmostEqual(b, 0.12, delta=0.015)

        # Negative correlation must be rejected
        _, _, _, ok_neg = fit_robust_disparity_scale_shift(
            d_rel, 1.0 - 0.5 * d_rel, rel_tol=0.06, min_anchors=200
        )
        self.assertFalse(ok_neg)

    def test_compute_void_and_smooth_mask_excludes_mvs_and_depth_jumps(self) -> None:
        from nckh_2.backends.depth_fusion import compute_void_and_smooth_mask

        fg = np.zeros((100, 100), dtype=bool)
        fg[10:90, 10:90] = True
        mvs = np.zeros((100, 100), dtype=bool)
        mvs[20:45, 20:45] = True

        depth_z = np.full((100, 100), 2.0, dtype=np.float32)
        # Sharp flying-pixel depth jump along x=70
        depth_z[:, 70:] = 4.0

        void_m = compute_void_and_smooth_mask(
            fg_mask=fg,
            mvs_pixel_mask=mvs,
            depth_z=depth_z,
            erode_px=4,
            mvs_radius_px=5,
            max_grad_rel=0.04,
        )
        # Existing MVS region must NOT be marked as void
        self.assertFalse(bool(void_m[30, 30]))
        # Eroded boundary must NOT be marked as void
        self.assertFalse(bool(void_m[11, 50]))
        # Sharp depth discontinuity (flying pixel) must NOT be marked as void
        self.assertFalse(bool(void_m[50, 70]))
        # Smooth MVS-empty interior region MUST be selected
        self.assertTrue(bool(void_m[60, 50]))

    def test_fit_robust_disparity_rejects_noisy_misaligned_views(self) -> None:
        from nckh_2.backends.depth_fusion import fit_robust_disparity_scale_shift

        rng = np.random.default_rng(11)
        d_rel = rng.uniform(0.2, 0.9, size=500)
        # Heavy noise simulating an uncalibrated / warped depth view
        d_true = 0.35 * d_rel + 0.20 + rng.normal(0.0, 0.08, size=500)
        _, _, inlier_ratio, ok = fit_robust_disparity_scale_shift(
            d_rel, d_true, rel_tol=0.02, min_anchors=200, seed=42
        )
        # Either rejected outright or inlier_ratio well below 0.75 gate
        self.assertTrue((not ok) or (inlier_ratio < 0.75))

    def test_orient_normals_multi_camera_prevents_top_surface_flip(self) -> None:
        import open3d as o3d
        from nckh_2.pipeline.mesh_export import _orient_normals

        # Low-height wide dome (mouse-like aspect ratio: X=1.4, Y=0.7, Z=0.45)
        rng = np.random.default_rng(3)
        u = rng.uniform(-0.65, 0.65, size=2500)
        v = rng.uniform(-0.32, 0.32, size=2500)
        r2 = (u / 0.70) ** 2 + (v / 0.35) ** 2
        keep = r2 < 0.92
        u, v, r2 = u[keep], v[keep], r2[keep]
        z = 0.45 * np.sqrt(np.maximum(1.0 - r2, 0.01))
        pts = np.column_stack([u, v, z])

        # Low-elevation orbiting camera ring (elev ~ 30 deg, radius ~ 3.5)
        angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        cams = np.column_stack([3.5 * np.cos(angles), 3.5 * np.sin(angles), np.full_like(angles, 2.0)])

        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        pc_o = _orient_normals(
            pc,
            cams,
            diag,
            {"recompute_normals": True, "normal_radius_frac": 0.03, "normal_nn": 30, "orient_k": 15},
        )
        nrm = np.asarray(pc_o.normals)
        top_mask = pts[:, 2] > 0.22
        upward_ratio = float(np.mean(nrm[top_mask, 2] > 0.0))
        self.assertGreater(upward_ratio, 0.98)

    def test_pre_poisson_stray_filter_removes_floating_nub_and_keeps_main_surface(self) -> None:
        import open3d as o3d
        from nckh_2.pipeline.mesh_export import _filter_pre_poisson_stray_outliers

        # Clean spherical shell (main surface) + 1 detached floating nub above +Z
        rng = np.random.default_rng(19)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=1800)
        cos_t = rng.uniform(-1.0, 1.0, size=1800)
        sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
        shell = np.column_stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])
        nrm_shell = shell.copy()

        # Detached floating nub of 20 pts hovering 0.25 above the top pole
        nub = rng.normal(loc=[0.0, 0.0, 1.25], scale=0.015, size=(20, 3))
        nrm_nub = np.tile(np.array([0.0, 0.0, 1.0]), (20, 1))

        pts = np.vstack([shell, nub])
        nrms = np.vstack([nrm_shell, nrm_nub])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pc.normals = o3d.utility.Vector3dVector(nrms)
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

        out_pc, _ = _filter_pre_poisson_stray_outliers(
            pc,
            diag,
            {"pre_poisson_stray_filter": True, "pre_poisson_sor_std_ratio": 2.0, "pre_poisson_min_cluster_frac": 0.02},
        )
        out_pts = np.asarray(out_pc.points)
        # Floating nub at Z ~ 1.25 must be completely removed
        self.assertLess(float(out_pts[:, 2].max()), 1.05)
        # Main surface must stay intact (>= 95% preserved)
        self.assertGreaterEqual(len(out_pts), int(0.95 * len(shell)))


if __name__ == "__main__":
    unittest.main()
