"""Unit tests for support-plane safeguards, camera-up canonical alignment, and Step 1 bridge continuity.

Verifies:
  1. A plane lying between cameras and the object body (e.g. box_67 front/top face) is rejected,
     retaining 100% of object points.
  2. A top-down face plane closer to cameras than the object mass is rejected.
  3. A clean mask-filtered cloud with a large angular camera gap (like box_01) skips plane removal
     and aligns canonical +Z accurately (< 2 deg) using SfM camera world up-vectors.
  4. A genuine bottom support table (cameras and object on same side, cameras above object) IS removed.
  5. Step 1 keyframe selection enforces temporal/angular bridge frames across rapid-motion segments.
"""
from __future__ import annotations

import math
import unittest

import numpy as np
import open3d as o3d

from nckh_2.backends.colmap_io import CameraPoseRecord, estimate_elevation_invariant_up
from nckh_2.core.config import load_config
from nckh_2.pipeline.blur_filter import select_optimized_keyframes
from nckh_2.pipeline.mesh_export import (
    _clip_and_cap_planar_base,
    _establish_canonical_frame,
    _remove_plane_ransac,
    _smooth_2d_boundary_loop,
    _triangulate_uniform_solid_cap,
)


def _make_upright_camera_poses(
    angles_deg: np.ndarray,
    radius: float,
    z_height: float,
    R_world: np.ndarray,
    target: np.ndarray,
) -> list[CameraPoseRecord]:
    """Build realistic OpenCV COLMAP CameraPoseRecords looking at target with true gravity up."""
    world_up = R_world @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    poses: list[CameraPoseRecord] = []
    for i, ad in enumerate(angles_deg, 1):
        a = math.radians(float(ad))
        c_local = np.array([radius * math.cos(a), radius * math.sin(a), z_height], dtype=np.float64)
        center = (R_world @ c_local) + target
        z_cam = target - center
        z_cam /= max(float(np.linalg.norm(z_cam)), 1.0e-12)
        x_cam = np.cross(z_cam, world_up)
        x_cam /= max(float(np.linalg.norm(x_cam)), 1.0e-12)
        # OpenCV +Y points down
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= max(float(np.linalg.norm(y_cam)), 1.0e-12)
        # Rows of R (world-to-camera) are camera axes in world coordinates
        R_w2c = np.vstack([x_cam, y_cam, z_cam])
        t_w2c = -R_w2c @ center
        poses.append(
            CameraPoseRecord(
                name=f"frame_{i:05d}.jpg",
                camera_id=1,
                R=R_w2c,
                t=t_w2c,
                center=center,
                view_dir=z_cam,
                num_inliers_3d=250,
            )
        )
    return poses


class TestSupportPlaneAndAlignment(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.mc = dict(self.cfg["mesh_export"])
        self.alpha = float(self.cfg["adaptive"]["alpha"])

    def test_rejects_plane_between_cameras_and_object_like_box67(self):
        """Case 1: Plane sitting between cameras and object body (box_67 bug) must retain 100% of points."""
        rng = np.random.default_rng(101)
        # Dense orange front/top lid plane at z = 0 (45% of points), body behind it at z in [0.2, 1.4]
        lid_xy = rng.uniform(-1.0, 1.0, size=(2250, 2))
        lid = np.column_stack([lid_xy, rng.normal(0.0, 0.004, size=2250)])
        body = np.column_stack([
            rng.uniform(-1.0, 1.0, size=2750),
            rng.uniform(-0.7, 0.7, size=2750),
            rng.uniform(0.20, 1.40, size=2750),
        ])
        pts = np.vstack([lid, body])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

        # Cameras sit on the NEGATIVE z side (z = -3.2), facing the lid plane at z = 0 while body is at +z
        angs = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        cams = np.column_stack([2.5 * np.cos(angs), 2.5 * np.sin(angs), np.full(36, -3.2)])

        out_pc, plane = _remove_plane_ransac(pc, diag, self.mc, cam_centers=cams, alpha=self.alpha)
        self.assertIsNone(plane, "Plane between cameras and object body must be rejected!")
        self.assertEqual(len(out_pc.points), len(pts), "All 100% of object points must be preserved.")

    def test_rejects_top_down_lid_plane(self):
        """Case 2: Top-down cameras viewing the top face of a box must never delete the top lid."""
        rng = np.random.default_rng(102)
        # Top lid at z = 1.0 (50% of points), vertical walls below z in [0.0, 0.98]
        lid = np.column_stack([
            rng.uniform(-0.8, 0.8, size=2000),
            rng.uniform(-0.6, 0.6, size=2000),
            np.full(2000, 1.0) + rng.normal(0.0, 0.003, size=2000),
        ])
        walls_x = np.column_stack([
            rng.choice([-0.8, 0.8], size=1000),
            rng.uniform(-0.6, 0.6, size=1000),
            rng.uniform(0.0, 0.95, size=1000),
        ])
        walls_y = np.column_stack([
            rng.uniform(-0.8, 0.8, size=1000),
            rng.choice([-0.6, 0.6], size=1000),
            rng.uniform(0.0, 0.95, size=1000),
        ])
        pts = np.vstack([lid, walls_x, walls_y])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

        # High-elevation / top-down cameras above z = 2.8
        angs = np.linspace(0.0, 2.0 * math.pi, 30, endpoint=False)
        cams = np.column_stack([0.8 * np.cos(angs), 0.8 * np.sin(angs), np.full(30, 2.8)])
        cam_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        out_pc, plane = _remove_plane_ransac(
            pc, diag, self.mc, cam_centers=cams, cam_up_axis=cam_up, alpha=self.alpha
        )
        self.assertIsNone(plane, "Top lid in top-down view must never be removed as a table!")
        self.assertEqual(len(out_pc.points), len(pts))

    def test_clean_masked_partial_box_skips_plane_and_aligns_via_camera_up(self):
        """Case 3: Mask-cleaned box with 135 deg camera gap (like box_01) stays upright (< 2 deg skew)."""
        rng = np.random.default_rng(103)
        # Build partial L-shaped box shell (top lid + front + left walls, missing back/right due to 135 deg gap)
        top = np.column_stack([rng.uniform(-1.5, 1.5, 1800), rng.uniform(-1.0, 1.0, 1800), np.full(1800, 1.2)])
        front = np.column_stack([rng.uniform(-1.5, 1.5, 1200), np.full(1200, -1.0), rng.uniform(0.0, 1.2, 1200)])
        left = np.column_stack([np.full(900, -1.5), rng.uniform(-1.0, 1.0, 900), rng.uniform(0.0, 1.2, 900)])
        pts_local = np.vstack([top, front, left]) + rng.normal(0.0, 0.005, size=(3900, 3))

        # Apply an arbitrary 3D world tilt (like arbitrary COLMAP SfM world frame)
        R_world = o3d.geometry.get_rotation_matrix_from_xyz(
            (math.radians(28.0), math.radians(-19.0), math.radians(37.0))
        )
        pts_world = pts_local @ R_world.T
        true_up_world = R_world @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_world))
        diag = float(np.linalg.norm(pts_world.max(axis=0) - pts_world.min(axis=0)))

        # Partial camera arc covering only 225 deg (135 deg angular gap!)
        angles_deg = np.linspace(-110.0, 115.0, 40)
        poses = _make_upright_camera_poses(
            angles_deg, radius=4.0, z_height=2.2, R_world=R_world, target=pts_world.mean(axis=0)
        )
        cams = np.asarray([p.center for p in poses], dtype=np.float64)
        cam_up = estimate_elevation_invariant_up(poses, target=pts_world.mean(axis=0))

        # Must skip plane deletion on clean masked box
        pc_after, plane = _remove_plane_ransac(
            pc, diag, self.mc, cam_centers=cams, cam_up_axis=cam_up, alpha=self.alpha
        )
        self.assertIsNone(plane)
        self.assertEqual(len(pc_after.points), len(pts_world))

        # Canonical frame must align world true_up to +Z within < 2 deg despite 135 deg camera gap
        pc_can, _, info = _establish_canonical_frame(
            pc_after, support_plane=None, cam_centers=cams, cam_up_axis=cam_up
        )
        R_can = np.asarray(info["R"], dtype=np.float64)
        mapped_up = R_can @ true_up_world
        tilt_deg = math.degrees(math.acos(min(abs(float(mapped_up[2])), 1.0)))
        self.assertLess(tilt_deg, 2.0, f"Expected upright alignment < 2 deg, got {tilt_deg:.2f} deg")
        self.assertAlmostEqual(float(np.asarray(pc_can.points)[:, 2].min()), 0.0, places=4)

    def test_genuine_bottom_table_is_still_removed(self):
        """Case 4: A genuine bottom table below the object (same side as cameras) must still be removed."""
        rng = np.random.default_rng(104)
        # Large flat table at z = 0 (45% of points) + box sitting strictly above z in [0.05, 0.85]
        table = np.column_stack([
            rng.uniform(-1.5, 1.5, size=2200),
            rng.uniform(-1.5, 1.5, size=2200),
            rng.normal(0.0, 0.003, size=2200),
        ])
        obj = np.column_stack([
            rng.uniform(-0.5, 0.5, size=2800),
            rng.uniform(-0.4, 0.4, size=2800),
            rng.uniform(0.06, 0.85, size=2800),
        ])
        pts = np.vstack([table, obj])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

        angs = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        cams = np.column_stack([2.2 * np.cos(angs), 2.2 * np.sin(angs), np.full(36, 1.8)])
        cam_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        out_pc, plane = _remove_plane_ransac(
            pc, diag, self.mc, cam_centers=cams, cam_up_axis=cam_up, alpha=self.alpha
        )
        self.assertIsNotNone(plane, "Genuine bottom support table must be detected and removed.")
        out_pts = np.asarray(out_pc.points)
        self.assertGreater(len(out_pts), 2400)
        self.assertGreater(float(np.percentile(out_pts[:, 2], 5.0)), 0.03)

    def test_step1_angular_bridge_prevents_large_motion_gaps(self):
        """Case 5: Step 1 keyframe selector inserts bridge frames to prevent angular gaps in fast-pan regions."""
        n = 300
        scores = [500.0] * n
        # Simulate a fast-pan / slightly blurry middle segment (frames 120..180)
        flow = [2.0] * n
        jerks = [0.1] * n
        for i in range(120, 180):
            flow[i] = 8.0
            scores[i] = 180.0  # lower than median so naive blur filter would drop whole segment

        cfg_b = {
            "max_frames": 30,
            "min_ratio": 0.6,
            "enable_shake_filter": True,
            "jerk_penalty_strength": 1.0,
            "enable_motion_sampling": True,
            "max_bridge_gap_mult": 1.85,
        }
        cfg_p = {
            "target_frames": 30,
            "max_frames_cap": 35,
            "oversample_factor": 2.5,
            "min_sharpness_score": 100.0,
            "min_parallax_flow": 0.8,
        }
        chosen = select_optimized_keyframes(scores, flow, jerks, cfg_b, laplacians=scores, cfg_p=cfg_p)
        cum = np.cumsum(np.clip(np.asarray(flow, dtype=np.float64), 0.2, None))
        gaps = [float(cum[chosen[i + 1]] - cum[chosen[i]]) for i in range(len(chosen) - 1)]
        mean_step = float(cum[-1] - cum[0]) / max(len(chosen) - 1, 1)
        self.assertLessEqual(max(gaps), 2.1 * mean_step, "Bridge constraint must bound maximum motion gap.")
        # Ensure frames inside the fast-pan bridge region [120, 180] were retained
        in_fast_seg = [idx for idx in chosen if 120 <= idx <= 180]
        self.assertGreaterEqual(len(in_fast_seg), 5)

    def test_uniform_solid_cap_eliminates_sliver_streaks_and_smooths_jagged_contour(self):
        """Case 6: Uniform 2D Delaunay cap + bounded 1D Taubin contour smoothing removes long bottom slivers."""
        # Construct a jagged 64-vertex rectangular base loop on z = 0
        t = np.linspace(0.0, 1.0, 16, endpoint=False)
        zig = np.where(np.arange(16) % 2 == 0, 0.015, -0.015)
        e_bot = np.column_stack([-1.0 + 2.0 * t, -0.6 + zig])
        e_right = np.column_stack([1.0 + zig, -0.6 + 1.2 * t])
        e_top = np.column_stack([1.0 - 2.0 * t, 0.6 + zig])
        e_left = np.column_stack([-1.0 + zig, 0.6 - 1.2 * t])
        xy = np.vstack([e_bot, e_right, e_top, e_left])
        verts = np.column_stack([xy, np.zeros(len(xy), dtype=np.float64)])
        loop = list(range(len(verts)))
        diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))

        rough_before = float(np.std(verts[:16, 1] + 0.6))
        _smooth_2d_boundary_loop(verts, loop, max_shift=0.012 * diag, iterations=3)
        rough_after = float(np.std(verts[:16, 1] + 0.6))
        self.assertLess(rough_after, rough_before * 0.65, "1D Taubin contour smoothing must reduce jagged edge teeth.")

        ev, _, tris = _triangulate_uniform_solid_cap(verts, loop, z_cut=0.0, v_offset=len(verts), diag=diag)
        self.assertGreater(len(ev), 10, "Uniform cap must seed interior lattice vertices across wide bottoms.")
        self.assertGreater(len(tris), len(loop))

        all_v = np.vstack([verts, np.asarray(ev, dtype=np.float64)])
        t_arr = np.asarray(tris, dtype=np.int32)
        p0, p1, p2 = all_v[t_arr[:, 0]], all_v[t_arr[:, 1]], all_v[t_arr[:, 2]]
        a = np.linalg.norm(p1 - p0, axis=1)
        b = np.linalg.norm(p2 - p1, axis=1)
        c = np.linalg.norm(p0 - p2, axis=1)
        s = 0.5 * (a + b + c)
        denom = 8.0 * np.maximum(s - a, 1e-12) * np.maximum(s - b, 1e-12) * np.maximum(s - c, 1e-12)
        ar = (a * b * c) / denom
        self.assertLess(float(np.percentile(ar, 95)), 3.5, "Uniform bottom cap must avoid high-AR sliver streaks.")

    def test_tall_vertical_wall_hole_not_extruded_as_curtain_streak(self):
        """Case 7: A hole on a vertical wall must not be extruded down to z_cut by uneven_loops."""
        box = o3d.geometry.TriangleMesh.create_box(width=1.6, height=1.0, depth=1.0)
        box = box.subdivide_midpoint(2)
        verts = np.asarray(box.vertices, dtype=np.float64)
        tris = np.asarray(box.triangles, dtype=np.int32)
        tri_c = verts[tris].mean(axis=1)
        # Punch a vertical hole in the y=0 front wall (z in [0.15, 0.75], x in [0.4, 1.2])
        wall_hole = (tri_c[:, 1] < 0.02) & (tri_c[:, 0] > 0.4) & (tri_c[:, 0] < 1.2) & (tri_c[:, 2] > 0.15) & (tri_c[:, 2] < 0.75)
        box.remove_triangles_by_mask(wall_hole)
        box.remove_unreferenced_vertices()
        diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))

        e_cfg = dict(self.mc, preserve_holes=False, base_slice_frac=0.05)
        capped = _clip_and_cap_planar_base(box, diag, e_cfg)
        v_cap = np.asarray(capped.vertices, dtype=np.float64)
        t_cap = np.asarray(capped.triangles, dtype=np.int32)
        # No triangle should span vertically from z ~ 0.75 all the way down to z_cut ~ 0.05
        z_spans = np.ptp(v_cap[t_cap, 2], axis=1)
        self.assertLess(float(z_spans.max()), 0.35, "Tall vertical wall hole must not create stretched floor curtains.")

    def test_opt_in_bottom_preset_disabled_by_default(self):
        """Case 8: Preset-based bottom interpolation remains opt-in and disabled by default."""
        self.assertFalse(bool(self.mc.get("occluded_bottom_preset_enable", False)))
        self.assertTrue(bool(self.mc.get("bic_region_void_fill", True)))


if __name__ == "__main__":
    unittest.main()
