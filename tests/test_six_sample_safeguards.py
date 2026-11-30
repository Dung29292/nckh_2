"""Unit tests for unified Steps 2-5 safeguards across the six failure modes.

Covers:
  1. Center-prior + support-surface suppression and temporal keyframe box filtering (Step 2).
  2. Mask diagnostics warnings for excessive background coverage, area/aspect jumps, and low IoU.
  3. Pitch- and partial-arc-invariant gravity estimation via camera right-axis orthogonality (Step 3).
  4. Ray-geometry & elevation-aware DBSCAN cluster selection separating a denser support slab
     underneath from a sparser centered foreground object above (Step 4).
  5. Canonical +Z alignment stability without a support plane (including thin planar slab refinement
     under a 25-deg tilted dome pole without tipping upright wheels).
  6. Multi-axis C_3 rotational symmetry completion on an upright wheel (axis along Y).
"""
from __future__ import annotations

import unittest

import numpy as np
import open3d as o3d

from nckh_2.backends.colmap_io import CameraPoseRecord, estimate_elevation_invariant_up
from nckh_2.backends.geometry import is_mesh_watertight, solidify_mesh_watertight_marching_cubes
from nckh_2.pipeline.masking import (
    compute_mask_diagnostics,
    filter_consistent_keyframe_boxes,
    score_detection_candidates,
)
from nckh_2.pipeline.mesh_export import (
    _apply_verified_symmetry_completion,
    _establish_canonical_frame,
    _inject_solid_base_boundary_condition,
    _keep_significant_clusters,
    _remove_plane_ransac,
)
from nckh_2.pipeline.reconstruct import resolve_matching_method
from nckh_2.pipeline.refine.engine import refine_mesh_with_report


def _make_camera_pose(az_deg: float, elev_deg: float, radius: float = 3.0, idx: int = 0) -> CameraPoseRecord:
    """Build a genuine look-at OpenCV camera pose (zero roll, looking at origin)."""
    az = np.radians(az_deg)
    el = np.radians(elev_deg)
    c = np.array([
        radius * np.cos(el) * np.cos(az),
        radius * np.cos(el) * np.sin(az),
        radius * np.sin(el),
    ], dtype=np.float64)
    z_cam = -c / np.linalg.norm(c)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # OpenCV +Y points down
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ c
    return CameraPoseRecord(
        name=f"frame_{idx:05d}.jpg",
        camera_id=1,
        R=R,
        t=t,
        center=c,
        view_dir=z_cam,
        num_inliers_3d=50,
    )


class TestSixSampleSafeguards(unittest.TestCase):
    def test_center_prior_prefers_centered_bottle_over_larger_notebook_underneath(self) -> None:
        img_size = (1280, 720)
        # Large richly illustrated notebook covering bottom/center (~52% of frame) with higher raw score
        notebook_box = [140.0, 330.0, 1180.0, 695.0]
        # Smaller centered bottle standing on top of the notebook (~11% of frame) with slightly lower raw score
        bottle_box = [540.0, 150.0, 750.0, 540.0]

        ranked = score_detection_candidates(
            boxes=[notebook_box, bottle_box],
            scores=[0.78, 0.58],
            img_size=img_size,
        )
        self.assertGreaterEqual(len(ranked), 2)
        best_box = ranked[0][1]
        self.assertEqual(best_box, bottle_box)

    def test_temporal_keyframe_box_filter_rejects_sudden_support_jump(self) -> None:
        img_size = (1280, 720)
        # Frames 0, 10, 30 track the bottle; frame 20 jumped onto the huge notebook underneath
        kf_boxes = {
            0: [540.0, 150.0, 750.0, 540.0],
            10: [550.0, 155.0, 760.0, 545.0],
            20: [120.0, 310.0, 1180.0, 700.0],
            30: [535.0, 148.0, 745.0, 538.0],
        }
        filtered = filter_consistent_keyframe_boxes(kf_boxes, anchor_idx=0, img_size=img_size)
        self.assertIn(0, filtered)
        self.assertIn(10, filtered)
        self.assertIn(30, filtered)
        self.assertNotIn(20, filtered)

    def test_mask_diagnostics_warns_on_area_jump_and_background_bleed(self) -> None:
        m1 = np.zeros((100, 100), dtype=np.uint8)
        m1[30:70, 40:60] = 255  # 8% area, portrait aspect 0.5
        m2 = np.zeros((100, 100), dtype=np.uint8)
        m2[10:95, 5:95] = 255   # 76.5% area, wide slab bleed
        diag = compute_mask_diagnostics([m1, m2])
        joined = " ".join(diag["warnings"])
        self.assertIn("excessive_background_coverage", joined)
        self.assertIn("sudden_area_jump", joined)
        self.assertIn("sudden_aspect_jump", joined)
        self.assertIn("low_temporal_iou", joined)

    def test_partial_arc_pitched_cameras_recover_exact_vertical_up(self) -> None:
        # 150-deg partial arc with 30-deg downward pitch (like box_01 / box_67):
        # mean camera up-vector is tilted by ~20 deg, but right-axis orthogonality recovers exact [0,0,1].
        poses = [_make_camera_pose(az, elev_deg=30.0, idx=i) for i, az in enumerate(np.linspace(0.0, 150.0, 20))]
        up = estimate_elevation_invariant_up(poses, target=np.zeros(3))
        angle_err_deg = float(np.degrees(np.arccos(np.clip(abs(float(up[2])), 0.0, 1.0))))
        self.assertLess(angle_err_deg, 1.0)

    def test_cluster_selection_keeps_foreground_object_above_denser_flat_slab(self) -> None:
        rng = np.random.default_rng(7)
        # Dense flat notebook slab at z = 0.0 (2,000 pts, 4.0 x 3.0)
        xs = rng.uniform(-2.0, 2.0, 2000)
        ys = rng.uniform(-1.5, 1.5, 2000)
        zs = rng.normal(0.0, 0.005, 2000)
        slab = np.column_stack([xs, ys, zs])

        # Sparser volumetric cylinder/bottle centered above slab at z in [0.35, 1.35] (600 pts)
        ang = rng.uniform(0.0, 2.0 * np.pi, 600)
        zb = rng.uniform(0.35, 1.35, 600)
        bottle = np.column_stack([0.35 * np.cos(ang), 0.35 * np.sin(ang), zb])

        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([slab, bottle])))
        out = _keep_significant_clusters(
            pc,
            diag=5.0,
            e={"cluster_eps_frac": 0.04, "cluster_min_points": 20, "cluster_min_ratio": 0.10},
            cam_up_axis=np.array([0.0, 0.0, 1.0]),
            target_center=np.array([0.0, 0.0, 0.85]),
        )
        out_pts = np.asarray(out.points)
        self.assertGreater(len(out_pts), 400)
        # Must discard the flat slab at z=0 and keep the foreground bottle above z=0.3
        self.assertGreater(float(np.median(out_pts[:, 2])), 0.5)

    def test_thin_planar_slab_aligns_flat_under_25deg_tilted_dome_pole(self) -> None:
        rng = np.random.default_rng(11)
        # Flat open book lying in XY plane with thin thickness in Z (3.0 x 2.0 x 0.18)
        pts = np.column_stack([
            rng.uniform(-1.5, 1.5, 1500),
            rng.uniform(-1.0, 1.0, 1500),
            rng.uniform(0.0, 0.18, 1500),
        ])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        # Coarse dome pole biased 25 deg off true Z (as observed on book_01)
        tilted_pole = np.array([np.sin(np.radians(25.0)), 0.0, np.cos(np.radians(25.0))], dtype=np.float64)
        cams = np.array([[0.0, 0.0, 4.0], [2.0, 0.0, 3.0], [-2.0, 0.0, 3.0]], dtype=np.float64)

        pc_can, _, info = _establish_canonical_frame(
            pc, support_plane=None, cam_centers=cams, cam_up_axis=tilted_pole
        )
        p_can = np.asarray(pc_can.points)
        z_span = float(p_can[:, 2].max() - p_can[:, 2].min())
        self.assertLess(z_span, 0.25)
        self.assertIn("refine", info["source"])

    def test_upright_3spoke_wheel_completes_missing_spoke_around_y_axis(self) -> None:
        rng = np.random.default_rng(42)
        # Build a 3-spoke wheel standing upright in XZ plane (axis = Y, center = (0, 0, 0.6))
        pts_list = []
        # Full outer rim in XZ plane (R = 0.5, thickness along Y in [-0.12, 0.12])
        th = rng.uniform(0.0, 2.0 * np.pi, 1800)
        y_rim = rng.uniform(-0.12, 0.12, 1800)
        pts_list.append(np.column_stack([0.5 * np.cos(th), y_rim, 0.6 + 0.5 * np.sin(th)]))
        # 2 full spokes (0 deg, 120 deg) + broken 3rd spoke (240 deg missing outer half [0.22..0.48])
        for deg in (0.0, 120.0, 240.0):
            ang = np.radians(deg)
            if deg == 240.0:
                r_sp = rng.uniform(0.08, 0.20, 180)
                y_sp = rng.uniform(-0.08, 0.08, 180)
                t_sp = rng.uniform(-0.03, 0.03, 180)
            else:
                r_sp = rng.uniform(0.08, 0.48, 500)
                y_sp = rng.uniform(-0.08, 0.08, 500)
                t_sp = rng.uniform(-0.03, 0.03, 500)
            x_sp = r_sp * np.cos(ang) - t_sp * np.sin(ang)
            z_sp = 0.6 + r_sp * np.sin(ang) + t_sp * np.cos(ang)
            pts_list.append(np.column_stack([x_sp, y_sp, z_sp]))

        pts = np.vstack(pts_list)
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pc_out, conf = _apply_verified_symmetry_completion(
            pc,
            diag=1.2,
            e={
                "symmetry_completion_enable": True,
                "symmetry_rotational_orders": [2, 3, 4, 6],
                "symmetry_min_overlap": 0.72,
                "symmetry_inlier_spacing_mult": 6.0,
                "symmetry_gap_spacing_mult": 6.0,
            },
        )
        out_pts = np.asarray(pc_out.points)
        # Must inject completed points into the missing outer segment of the 240-deg spoke
        self.assertGreater(len(out_pts), len(pts) + 100)
        ang240 = np.radians(240.0)
        target_pt = np.array([0.36 * np.cos(ang240), 0.0, 0.6 + 0.36 * np.sin(ang240)])
        min_d_before = float(np.min(np.linalg.norm(pts - target_pt, axis=1)))
        min_d_after = float(np.min(np.linalg.norm(out_pts - target_pt, axis=1)))
        self.assertGreater(min_d_before, 0.12)
        self.assertLess(min_d_after, 0.05)

    def test_false_support_plane_between_camera_and_object_still_rejected(self) -> None:
        rng = np.random.default_rng(99)
        # Front wall at y=0 facing cameras at y=-3, with rest of box behind at y in [0.1, 1.0]
        front = np.column_stack([rng.uniform(-1, 1, 1000), rng.normal(0.0, 0.002, 1000), rng.uniform(0, 1, 1000)])
        body = np.column_stack([rng.uniform(-1, 1, 1200), rng.uniform(0.15, 1.0, 1200), rng.uniform(0, 1, 1200)])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([front, body])))
        cams = np.array([[0.0, -3.0, 0.5], [1.0, -3.0, 0.5], [-1.0, -3.0, 0.5]], dtype=np.float64)
        out_pc, plane = _remove_plane_ransac(
            pc, diag=2.5, e={"remove_table_plane": True}, cam_centers=cams
        )
        self.assertIsNone(plane)
        self.assertEqual(len(out_pc.points), len(pc.points))

    def test_auto_matching_method_prevents_turntable_symmetric_folding(self) -> None:
        self.assertEqual(
            resolve_matching_method({"matching_method": "auto", "capture_mode": "turntable"}),
            "sequential_ring",
        )
        self.assertEqual(
            resolve_matching_method({"matching_method": "auto", "capture_mode": "orbit"}),
            "exhaustive",
        )
        self.assertEqual(
            resolve_matching_method({"matching_method": "exhaustive", "capture_mode": "turntable"}),
            "exhaustive",
        )

    def test_solid_base_bc_and_voxel_mc_close_hovering_box_into_watertight_solid(self) -> None:
        rng = np.random.default_rng(101)
        # Box top lid at z=1.0 + upper walls z in [0.45, 1.0] + two corner legs touching z=0.0
        # (reproduces the hovering-wall hollow-bottom defect seen on box_67)
        top = np.column_stack([rng.uniform(-1.0, 1.0, 1200), rng.uniform(-0.5, 0.5, 1200), np.full(1200, 1.0)])
        top_n = np.tile([0.0, 0.0, 1.0], (1200, 1))
        w_f = np.column_stack([rng.uniform(-1.0, 1.0, 600), np.full(600, -0.5), rng.uniform(0.45, 1.0, 600)])
        w_fn = np.tile([0.0, -1.0, 0.0], (600, 1))
        w_b = np.column_stack([rng.uniform(-1.0, 1.0, 600), np.full(600, 0.5), rng.uniform(0.45, 1.0, 600)])
        w_bn = np.tile([0.0, 1.0, 0.0], (600, 1))
        w_l = np.column_stack([np.full(500, -1.0), rng.uniform(-0.5, 0.5, 500), rng.uniform(0.0, 1.0, 500)])
        w_ln = np.tile([-1.0, 0.0, 0.0], (500, 1))
        w_r = np.column_stack([np.full(500, 1.0), rng.uniform(-0.5, 0.5, 500), rng.uniform(0.0, 1.0, 500)])
        w_rn = np.tile([1.0, 0.0, 0.0], (500, 1))

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.vstack([top, w_f, w_b, w_l, w_r]))
        pc.normals = o3d.utility.Vector3dVector(np.vstack([top_n, w_fn, w_bn, w_ln, w_rn]))

        pc_bc, z_base = _inject_solid_base_boundary_condition(pc, diag=2.5, e={"solid_base_footprint_res": 80})
        self.assertGreater(len(pc_bc.points), len(pc.points) + 500)
        self.assertLess(z_base, 0.15)

        m_poi, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc_bc, depth=6, scale=1.1, linear_fit=True)
        s_pts = np.asarray(m_poi.sample_points_uniformly(40000).points, dtype=np.float64)
        mesh = solidify_mesh_watertight_marching_cubes(
            s_pts, diag=2.5, res=70, shell_frac=0.01, close_vox=1.5, smooth_sigma=0.7, z_clip=z_base
        )
        self.assertTrue(is_mesh_watertight(mesh))
        self.assertEqual(len(mesh.get_non_manifold_edges()), 0)
        self.assertEqual(len(mesh.cluster_connected_triangles()[1]), 1)
        # Solid block must span close to full expected volume (~2.0 * 1.0 * 1.0 = 2.0)
        v = np.asarray(mesh.vertices)
        t = np.asarray(mesh.triangles)
        vol = float(np.sum(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])))) / 6.0
        self.assertGreater(vol, 1.4)

    def test_voxel_mc_preserves_through_hole_while_staying_watertight(self) -> None:
        rng = np.random.default_rng(123)
        # Annular torus/ring standing in XZ plane (axis = Y): outer R=0.55, inner R=0.30, depth Y in [-0.15, 0.15]
        th = rng.uniform(0.0, 2.0 * np.pi, 3000)
        r_ring = rng.uniform(0.32, 0.55, 3000)
        y_ring = rng.uniform(-0.14, 0.14, 3000)
        ring = np.column_stack([r_ring * np.cos(th), y_ring, r_ring * np.sin(th)])

        mesh = solidify_mesh_watertight_marching_cubes(
            ring, diag=1.2, res=80, shell_frac=0.015, close_vox=1.5, smooth_sigma=0.8, z_clip=None
        )
        self.assertTrue(is_mesh_watertight(mesh))
        self.assertEqual(len(mesh.get_non_manifold_edges()), 0)
        self.assertEqual(len(mesh.cluster_connected_triangles()[1]), 1)
        # Central bore at (x=0, z=0) must remain open (no vertices within r_xz < 0.20)
        v = np.asarray(mesh.vertices)
        r_xz = np.hypot(v[:, 0], v[:, 2])
        self.assertGreater(float(r_xz.min()), 0.20)

    def test_step5_refine_preserves_watertightness(self) -> None:
        # Build a clean closed manifold box mesh and verify Step 5 remesh + smoothing keeps it watertight
        mesh = o3d.geometry.TriangleMesh.create_box(width=2.0, height=1.0, depth=0.8)
        mesh = mesh.subdivide_midpoint(3)
        mesh.compute_vertex_normals()
        self.assertTrue(is_mesh_watertight(mesh))

        cfg = {
            "align_upright": False,
            "alignment": {"align_mode": "preserve", "prune_ghost_shells": False},
            "cleanup": {
                "min_component_tri_ratio": 0.005,
                "min_component_area_ratio": 0.002,
                "min_component_triangles": 10,
                "repair_non_manifold": True,
                "orient_consistent": True,
                "peel_boundary_sliver_ar": 8.0,
                "suppress_spikes": True,
            },
            "remesh": {"enable": True, "target_edge_frac": 0.04, "iterations": 2, "feature_angle_deg": 32.0},
            "smoothing": {"mode": "hybrid", "batch_iters": 1, "max_batches": 2, "max_drift_frac": 0.004},
            "audit": {"enable_report": False, "render_visuals": False},
        }
        refined, report = refine_mesh_with_report(mesh, cfg)
        self.assertTrue(report.after.is_watertight)
        self.assertTrue(is_mesh_watertight(refined))
        self.assertEqual(len(refined.get_non_manifold_edges()), 0)

    def test_ergonomic_mouse_prefers_left_right_mirror_over_front_back_c2(self) -> None:
        rng = np.random.default_rng(77)
        # Asymmetric front-vs-back dome (sloped front at +X, taller rounded back at -X), symmetric left-right (Y)
        u = rng.uniform(-0.7, 0.7, 3000)
        v = rng.uniform(-0.35, 0.35, 3000)
        inside = (u / 0.7) ** 2 + (v / 0.35) ** 2 <= 1.0
        u, v = u[inside], v[inside]
        # Asymmetric height profile: high back (u < 0 -> z up to 0.42), low sloped front (u > 0 -> z down to 0.14)
        z = np.sqrt(np.maximum(0.0, 1.0 - (u / 0.7) ** 2 - (v / 0.35) ** 2)) * (0.28 - 0.14 * (u / 0.7))
        pts = np.column_stack([u, v, z])
        # Drop a small patch on the right side (v > 0.20, u in [-0.2, 0.2]) so mirror_Y has genuine gap points to fill
        keep = ~((pts[:, 1] > 0.22) & (np.abs(pts[:, 0]) < 0.2))
        pts = pts[keep]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pc_out, _ = _apply_verified_symmetry_completion(
            pc,
            diag=1.6,
            e={
                "symmetry_completion_enable": True,
                "symmetry_rotational_orders": [2, 3, 4, 6],
                "symmetry_min_overlap": 0.70,
                "symmetry_max_shift_frac": 0.04,
                "symmetry_solid_max_p95_frac": 0.018,
            },
        )
        out_pts = np.asarray(pc_out.points)
        # Front slope (+X > 0.45) must NOT receive high back-dome bump points (z > 0.28) from false C_2@Z!
        front_pts = out_pts[out_pts[:, 0] > 0.45]
        self.assertGreater(len(front_pts), 10)
        self.assertLess(float(front_pts[:, 2].max()), 0.25)


if __name__ == "__main__":
    unittest.main()
