"""Regression tests covering P0/P1/P2 fixes from the full repository code audit."""
from __future__ import annotations

import json
import struct
import tempfile
import typing
import unittest
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from nckh_2.backends.colmap_io import CameraPoseRecord, estimate_elevation_invariant_up
from nckh_2.backends.geometry import clean_mesh_global, repair_mesh_watertight_direct
from nckh_2.backends.print_ready import (
    reconstruct_print_ready_symmetric_shell,
    reconstruct_print_ready_wheel,
)
from nckh_2.backends.smoothing import drift_monitored_smooth, taubin_volume_preserving_smooth
from nckh_2.core.config import load_config
from nckh_2.evaluation.mesh_audit import audit_mesh
from nckh_2.pipeline.reconstruct import _prepare_undistorted_masks


class TestAuditFixesRegression(unittest.TestCase):
    def test_f01_main_cli_imports_cleanly(self) -> None:
        from nckh_2 import main as cli_main
        self.assertTrue(callable(cli_main.main))

    def test_f02_prepare_undistorted_masks_runs_with_simple_radial_camera(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "sample"
            sparse = root / "sparse0"
            dense = root / "dense"
            (sdir / "masks").mkdir(parents=True)
            sparse.mkdir(parents=True)
            (dense / "images").mkdir(parents=True)
            (dense / "sparse").mkdir(parents=True)

            w, h = 160, 120
            img = np.full((h, w, 3), 128, dtype=np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[10:50, 15:60] = 255
            cv2.imwrite(str(dense / "images" / "frame_00001.jpg"), img)
            cv2.imwrite(str(sdir / "masks" / "frame_00001.png"), mask)

            # Write raw SIMPLE_RADIAL cameras.bin + images.bin
            with (sparse / "cameras.bin").open("wb") as fp:
                fp.write(struct.pack("<Q", 1))
                fp.write(struct.pack("<iiQQ", 1, 2, w, h))
                fp.write(struct.pack("<4d", 140.0, 80.0, 60.0, -0.35))
            with (sparse / "images.bin").open("wb") as fp:
                fp.write(struct.pack("<Q", 1))
                fp.write(struct.pack("<idddddddi", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1))
                fp.write(b"frame_00001.jpg\x00")
                fp.write(struct.pack("<Q", 0))

            # Write undistorted PINHOLE dense/sparse/cameras.bin + images.bin
            with (dense / "sparse" / "cameras.bin").open("wb") as fp:
                fp.write(struct.pack("<Q", 1))
                fp.write(struct.pack("<iiQQ", 1, 1, w, h))
                fp.write(struct.pack("<4d", 140.0, 140.0, 80.0, 60.0))
            with (dense / "sparse" / "images.bin").open("wb") as fp:
                fp.write(struct.pack("<Q", 1))
                fp.write(struct.pack("<idddddddi", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1))
                fp.write(b"frame_00001.jpg\x00")
                fp.write(struct.pack("<Q", 0))

            mask_dir, n_undist = _prepare_undistorted_masks(sdir, sparse, dense)
            self.assertIsNotNone(mask_dir)
            self.assertEqual(n_undist, 1)
            out_m = cv2.imread(str(mask_dir / "frame_00001.png"), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(out_m)
            self.assertEqual(out_m.shape, (h, w))
            # Must differ from raw distorted mask due to k1 = -0.35
            self.assertGreater(int(np.sum(out_m != mask)), 20)

    def test_f03_learned_profiles_keeps_print_ready_opt_in(self) -> None:
        for prompt, sname in [("white mouse", "mouse_36"), ("3-spoke wheel", "wheel_01"), ("storage box", "box_67")]:
            cfg = load_config(apply_learned=True, prompt=prompt, sample_name=sname)
            self.assertFalse(
                cfg["mesh_refine"]["print_ready"]["enable"],
                msg=f"print_ready.enable must stay opt-in (False) for {sname}",
            )

    def test_f08_f09_print_ready_preserves_colors_and_guards_degenerate(self) -> None:
        # Colored torus -> rebuilt wheel preserves vertex colors
        torus = o3d.geometry.TriangleMesh.create_torus(torus_radius=1.0, tube_radius=0.25, radial_resolution=24, tubular_resolution=14)
        torus.paint_uniform_color([0.2, 0.6, 0.9])
        w_out, w_stats = reconstruct_print_ready_wheel(torus, voxel_res=72, spoke_count_hint=3)
        self.assertTrue(w_stats["applied"])
        self.assertTrue(w_out.has_vertex_colors())
        self.assertEqual(len(w_out.vertex_colors), len(w_out.vertices))

        # Colored sphere-like shell -> rebuilt symmetric shell preserves vertex colors
        sph = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=18)
        sph.paint_uniform_color([0.8, 0.3, 0.1])
        s_out, s_stats = reconstruct_print_ready_symmetric_shell(sph, voxel_res=64)
        self.assertTrue(s_stats["applied"])
        self.assertTrue(s_out.has_vertex_colors())
        self.assertEqual(len(s_out.vertex_colors), len(s_out.vertices))

        # Collinear degenerate points -> graceful applied=False (no ZeroDivisionError)
        degen = o3d.geometry.TriangleMesh()
        pts = np.column_stack([np.zeros(120), np.zeros(120), np.linspace(0.0, 1.0, 120)])
        degen.vertices = o3d.utility.Vector3dVector(pts)
        _, d_stats = reconstruct_print_ready_wheel(degen, voxel_res=64)
        self.assertFalse(d_stats["applied"])

    def test_f10_up_axis_not_flipped_on_negative_elevation_partial_arc(self) -> None:
        # 180-deg partial arc at -5 deg elevation looking slightly UP at origin; world up is +Z
        poses: list[CameraPoseRecord] = []
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        elev = np.deg2rad(-5.0)
        for i, az in enumerate(np.linspace(0.0, np.pi, 12)):
            c = np.array([2.0 * np.cos(az) * np.cos(elev), 2.0 * np.sin(az) * np.cos(elev), 2.0 * np.sin(elev)])
            z_cam = -c / np.linalg.norm(c)  # camera forward
            x_cam = np.cross(z_cam, world_up)
            x_cam /= np.linalg.norm(x_cam)
            y_cam = np.cross(z_cam, x_cam)  # camera down (-world_up approx)
            R = np.vstack([x_cam, y_cam, z_cam])  # W2C
            t = -(R @ c)
            poses.append(CameraPoseRecord(f"f{i}.jpg", 1, R, t, c, z_cam, 100))

        up = estimate_elevation_invariant_up(poses, target=np.zeros(3))
        self.assertIsNotNone(up)
        self.assertGreater(float(np.dot(up, world_up)), 0.95)

    def test_f13_clean_mesh_global_preserves_uvs_and_watertight_preserves_colors(self) -> None:
        box = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
        n_t = len(box.triangles)
        box.triangle_uvs = o3d.utility.Vector2dVector(np.zeros((3 * n_t, 2), dtype=np.float64))
        cleaned, _ = clean_mesh_global(box, remove_non_manifold=True)
        self.assertTrue(cleaned.has_triangle_uvs())
        self.assertEqual(len(cleaned.triangle_uvs), 3 * len(cleaned.triangles))

        # Repair colored mesh without explicit pts_ref/colors_ref
        cbox = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
        cbox.paint_uniform_color([0.1, 0.9, 0.2])
        repaired = repair_mesh_watertight_direct(cbox)
        self.assertTrue(repaired.has_vertex_colors())
        self.assertEqual(len(repaired.vertex_colors), len(repaired.vertices))

    def test_f19_f23_f26_smoothing_rollback_json_and_type_hints(self) -> None:
        # F-26: typing.get_type_hints must not raise NameError for Any
        hints = typing.get_type_hints(taubin_volume_preserving_smooth)
        self.assertIn("feature_map", hints)

        # F-19: ultra-tight max_drift_frac reverts batch 1 instead of accepting over-budget mesh
        sph = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=12)
        v_in = np.asarray(sph.vertices, dtype=np.float64).copy()
        out, stats = drift_monitored_smooth(sph, mode="taubin", batch_iters=3, max_batches=2, max_drift_frac=1.0e-9)
        self.assertEqual(stats["batches_run"], 0)
        self.assertLess(float(np.max(np.abs(np.asarray(out.vertices) - v_in))), 1.0e-12)

        # F-23: all-degenerate mesh emits strict RFC-8259 JSON (no Infinity)
        degen = o3d.geometry.TriangleMesh()
        degen.vertices = o3d.utility.Vector3dVector(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64))
        degen.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2]], dtype=np.int32))
        rep = audit_mesh(degen, stage_label="degen_test")
        encoded = json.dumps(rep.to_dict(), allow_nan=False)
        self.assertIn("degen_test", encoded)


if __name__ == "__main__":
    unittest.main()
