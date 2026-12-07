"""Unit tests for the offline multi-round self-training & optimization loop."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import open3d as o3d
import yaml

from nckh_2.pipeline.self_train import (
    BackupManager,
    ClipEvalMetrics,
    ExperienceEntry,
    ExperiencePool,
    SelfTrainConfig,
    run_self_training,
    score_and_validate_round,
    validate_all_clips,
)


def _create_synthetic_sample(
    samples_dir: Path,
    name: str,
    n_views: int = 5,
    missing_ply: bool = False,
    empty_masks: bool = False,
    corrupt_poses: bool = False,
) -> None:
    """Create a minimal valid (or intentionally broken) synthetic sample with Nerfstudio poses."""
    sdir = samples_dir / name
    frames_dir = sdir / "frames_sharp"
    masks_dir = sdir / "masks"
    ns_dir = sdir / "nerfstudio"
    dense_dir = ns_dir / "dense"
    frames_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)

    w, h = 160, 120
    fx = fy = 140.0
    cx, cy = w / 2.0, h / 2.0

    # Create synthetic sphere point cloud centered at origin (radius 0.5)
    rng = np.random.default_rng(123)
    phi = rng.uniform(0.0, 2.0 * math.pi, size=1200)
    costheta = rng.uniform(-1.0, 1.0, size=1200)
    sintheta = np.sqrt(np.maximum(0.0, 1.0 - costheta * costheta))
    pts = 0.45 * np.stack([sintheta * np.cos(phi), sintheta * np.sin(phi), costheta], axis=1)
    nrms = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1.0e-8)
    cols = np.full_like(pts, 0.7)

    if not missing_ply:
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        pc.normals = o3d.utility.Vector3dVector(nrms)
        pc.colors = o3d.utility.Vector3dVector(cols)
        o3d.io.write_point_cloud(str(dense_dir / "fused.ply"), pc)

    # Create ring of cameras looking at origin (OpenGL C2W convention for transforms.json)
    frames_meta = []
    radius = 2.0
    for i in range(n_views):
        ang = 2.0 * math.pi * i / float(n_views)
        cam_pos = np.array([radius * math.cos(ang), radius * math.sin(ang), 0.25], dtype=np.float64)
        # Camera looks toward origin
        forward = -cam_pos / np.linalg.norm(cam_pos)
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, up_ref)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)

        # OpenGL C2W: columns are [right, up, -forward, cam_pos]
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = cam_pos

        img = np.full((h, w, 3), 140, dtype=np.uint8)
        cv2.circle(img, (w // 2, h // 2), 34, (220, 210, 200), -1)
        fname = f"frame_{i:04d}.jpg"
        cv2.imwrite(str(frames_dir / fname), img)

        mask = np.zeros((h, w), dtype=np.uint8)
        if not empty_masks:
            cv2.circle(mask, (w // 2, h // 2), 36, 255, -1)
        cv2.imwrite(str(masks_dir / f"frame_{i:04d}.png"), mask)

        frames_meta.append(
            {
                "file_path": f"../frames_sharp/{fname}",
                "transform_matrix": c2w.tolist(),
            }
        )

    if not corrupt_poses:
        tf = {
            "fl_x": fx,
            "fl_y": fy,
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "frames": frames_meta,
        }
        (ns_dir / "transforms.json").write_text(json.dumps(tf), encoding="utf-8")
    else:
        (ns_dir / "transforms.json").write_text("{invalid json", encoding="utf-8")


def _write_minimal_default_yaml(cfg_path: Path) -> None:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "depth": {
            "model_dir": "models/depth_anything_v2",
            "void_fill_max_views": 8,
            "void_fill_pixel_stride": 3,
            "void_fill_mask_erode_px": 2,
            "void_fill_mvs_radius_px": 4,
            "void_fill_min_anchors": 50,
            "void_fill_min_inlier_ratio": 0.60,
            "void_fill_max_grad_rel": 0.08,
            "void_fill_min_consistent_views": 2,
            "void_fill_rel_depth_tol": 0.08,
            "void_fill_max_3d_depth_err_frac": 0.04,
            "void_fill_mask_min_consistency": 0.80,
            "void_fill_max_added_ratio": 0.45,
        },
        "mesh_export": {
            "pre_poisson_sor_std_ratio": 2.8,
            "mls_outlier_sigma": 2.5,
            "normal_smooth_sigma_deg": 24.0,
        },
        "profiles": {},
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


class TestSelfTrainingLoop(unittest.TestCase):
    def test_validate_all_clips_isolates_invalid_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            samples_dir = root / "data" / "samples"
            outputs_dir = root / "outputs"
            outputs_dir.mkdir(parents=True, exist_ok=True)

            _create_synthetic_sample(samples_dir, "valid_obj_01")
            _create_synthetic_sample(samples_dir, "missing_ply_02", missing_ply=True)
            _create_synthetic_sample(samples_dir, "empty_mask_03", empty_masks=True)
            _create_synthetic_sample(samples_dir, "bad_pose_04", corrupt_poses=True)

            valid, skipped = validate_all_clips(
                samples_dir=samples_dir,
                outputs_dir=outputs_dir,
                min_anchors=50,
                min_mask_fg_pixels=50,
            )
            self.assertEqual([c.sample_name for c in valid], ["valid_obj_01"])
            skipped_names = {c.sample_name for c in skipped}
            self.assertEqual(skipped_names, {"missing_ply_02", "empty_mask_03", "bad_pose_04"})
            for sc in skipped:
                self.assertFalse(sc.valid)
                self.assertIn("skipped_invalid", sc.reason)

    def test_experience_pool_deduplicates_and_enforces_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool_dir = Path(td) / "pool"
            pool = ExperiencePool(pool_dir=pool_dir, max_per_sample=2, max_total=3)

            for i, inl in enumerate([0.75, 0.85, 0.92]):
                npz = pool_dir / f"a_{i}.npz"
                np.savez_compressed(str(npz), anc_v=np.array([1]), anc_u=np.array([1]), d_true=np.array([0.5]), orig_hw=np.array([10, 10]))
                pool.add_or_update(
                    ExperienceEntry("sample_a", f"frame_{i}", "img.jpg", str(npz), inl, 100, 1)
                )
            # Per-sample cap = 2 -> keeps 0.85 and 0.92
            self.assertEqual(len(pool), 2)
            kept_inliers = sorted(e.inlier_ratio for e in pool.entries())
            self.assertEqual(kept_inliers, [0.85, 0.92])

            # Duplicate frame with lower inlier is rejected
            changed = pool.add_or_update(
                ExperienceEntry("sample_a", "frame_2", "img.jpg", str(pool_dir / "a_2.npz"), 0.80, 100, 2)
            )
            self.assertFalse(changed)

    def test_rollback_when_round_degrades_or_violates_safety_gate(self) -> None:
        st_cfg = SelfTrainConfig(through_hole_samples=("wheel_01",), through_hole_max_added_ratio=0.05)
        baseline = [
            ClipEvalMetrics(
                sample_name="mouse_36",
                views_evaluated=10,
                views_aligned=9,
                aligned_view_ratio=0.90,
                median_inlier_ratio=0.88,
                median_rel_depth_err=0.015,
                mvs_points_before=10000,
                depth_points_added=300,
                depth_added_ratio=0.03,
                mesh_evaluated=True,
                is_watertight=True,
                non_manifold_edges=0,
                bad_aspect_ratio_pct=0.05,
                max_axis_skew_deg=1.5,
            ),
            ClipEvalMetrics(
                sample_name="wheel_01",
                views_evaluated=10,
                views_aligned=8,
                aligned_view_ratio=0.80,
                median_inlier_ratio=0.85,
                median_rel_depth_err=0.018,
                mvs_points_before=10000,
                depth_points_added=20,
                depth_added_ratio=0.002,
                mesh_evaluated=True,
                is_watertight=True,
                non_manifold_edges=0,
                bad_aspect_ratio_pct=0.02,
                max_axis_skew_deg=1.0,
            ),
        ]
        base_score, base_ok, _, _ = score_and_validate_round(baseline, None, st_cfg)
        self.assertTrue(base_ok)
        self.assertGreater(base_score, 75.0)

        # Case A: Broken watertightness triggers hard safety rejection
        broken_wt = [
            ClipEvalMetrics(**{**baseline[0].to_dict(), "is_watertight": False}),
            baseline[1],
        ]
        _, ok_wt, reason_wt, _ = score_and_validate_round(broken_wt, baseline, st_cfg)
        self.assertFalse(ok_wt)
        self.assertIn("watertight", reason_wt.lower())

        # Case B: Through-hole flood on wheel_01 triggers hard safety rejection
        flooded_hole = [
            baseline[0],
            ClipEvalMetrics(**{**baseline[1].to_dict(), "depth_points_added": 2000, "depth_added_ratio": 0.20}),
        ]
        _, ok_hole, reason_hole, _ = score_and_validate_round(flooded_hole, baseline, st_cfg)
        self.assertFalse(ok_hole)
        self.assertIn("through-hole", reason_hole.lower())

        # Verify BackupManager restores best snapshot cleanly on rollback
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            adapted = root / "models" / "depth_anything_v2_adapted"
            learned = root / "configs" / "learned_profiles.yaml"
            default_cfg = root / "configs" / "default.yaml"
            adapted.mkdir(parents=True, exist_ok=True)
            (adapted / "weights.txt").write_text("best_v1", encoding="utf-8")
            learned.parent.mkdir(parents=True, exist_ok=True)
            learned.write_text("round: 1\n", encoding="utf-8")
            default_cfg.write_text("depth: {}\n", encoding="utf-8")

            bm = BackupManager(root, root / "outputs" / "self_train", adapted, learned, default_cfg)
            bm.create_initial_backup()

            # Mutate with worse round 2
            (adapted / "weights.txt").write_text("bad_v2", encoding="utf-8")
            learned.write_text("round: 2\n", encoding="utf-8")

            # Rollback must restore best_v1
            bm.restore_best_snapshot()
            self.assertEqual((adapted / "weights.txt").read_text(encoding="utf-8"), "best_v1")
            self.assertEqual(learned.read_text(encoding="utf-8"), "round: 1\n")

    def test_full_7_round_loop_with_invalid_clip_rollback_and_report_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            samples_dir = root / "data" / "samples"
            outputs_dir = root / "outputs"
            cfg_path = root / "configs" / "default.yaml"
            _write_minimal_default_yaml(cfg_path)

            # 2 valid clips + 1 invalid clip (missing ply)
            _create_synthetic_sample(samples_dir, "obj_good_01", n_views=4)
            _create_synthetic_sample(samples_dir, "obj_good_02", n_views=4)
            _create_synthetic_sample(samples_dir, "obj_broken_03", n_views=4, missing_ply=True)

            # Synthetic depth predictor whose quality varies by round to exercise BOTH accept and rollback
            state = {"round": 0}

            def mock_predict(bgr: np.ndarray) -> np.ndarray:
                h, w = bgr.shape[:2]
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                # Smooth dome centered on sphere -> correlated with 1 / Z_cam
                r2 = ((xx - w / 2.0) / 40.0) ** 2 + ((yy - h / 2.0) / 40.0) ** 2
                dome = np.clip(1.0 - 0.35 * r2, 0.1, 1.0)
                # Round 3 injects deliberate noise to trigger rollback; other rounds improve slightly
                if state["round"] == 3:
                    rng = np.random.default_rng(999)
                    return np.clip(dome + rng.normal(0.0, 0.35, size=dome.shape), 0.0, 1.0).astype(np.float32)
                return dome.astype(np.float32)

            def mock_trainer(
                base_model_dir: Path,
                out_model_dir: Path,
                pool_entries: list[ExperienceEntry],
                st_cfg: SelfTrainConfig,
                round_idx: int,
                deadline: float,
            ) -> dict[str, float | int | bool]:
                state["round"] = round_idx
                out_model_dir.mkdir(parents=True, exist_ok=True)
                (out_model_dir / "config.json").write_text(json.dumps({"round": round_idx}), encoding="utf-8")
                return {
                    "train_loss_before": 0.12,
                    "train_loss_after": max(0.02, 0.10 - 0.01 * round_idx),
                    "train_steps": 4,
                    "peak_vram_mb": 250.0,
                    "trained": True,
                }

            st_cfg = SelfTrainConfig(
                max_rounds=7,
                min_anchors=50,
                min_mask_fg_pixels=50,
                pool_min_inlier_ratio=0.50,
                eval_max_views=4,
                run_mesh_eval=False,
            )
            report = run_self_training(
                st_cfg=st_cfg,
                root_dir=root,
                samples_dir=samples_dir,
                outputs_dir=outputs_dir,
                base_config_path=cfg_path,
                predict_fn=mock_predict,
                trainer_fn=mock_trainer,
            )

            # Verify 7 rounds completed without crashing despite obj_broken_03
            self.assertEqual(report["total_rounds_executed"], 7)
            self.assertEqual(len(report["rounds"]), 7)
            self.assertEqual(len(report["dataset_audit"]["valid_clips"]), 2)
            self.assertEqual(len(report["dataset_audit"]["skipped_invalid_clips"]), 1)
            self.assertEqual(report["dataset_audit"]["skipped_invalid_clips"][0]["sample_name"], "obj_broken_03")

            # Verify round 3 was rolled back
            round3 = report["rounds"][2]
            self.assertEqual(round3["round_idx"], 3)
            self.assertFalse(round3["accepted"])

            # Verify summary JSON & Markdown files exist and have all 4 mandatory sections
            json_path = outputs_dir / "training_summary_report.json"
            md_path = outputs_dir / "training_summary_report.md"
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("## 1. Tiến trình qua từng lần lặp", md_text)
            self.assertIn("## 2. Những gì hệ thống ĐÃ HỌC ĐƯỢC", md_text)
            self.assertIn("## 3. Những lỗi / vấn đề ĐÃ SỬA ĐƯỢC", md_text)
            self.assertIn("## 4. Những lỗi hoặc giới hạn CÒN TỒN TẠI", md_text)
            self.assertIn("obj_broken_03", md_text)

            # Verify per-round summaries saved
            for r in range(0, 8):
                self.assertTrue((outputs_dir / "self_train" / f"round_{r}_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
