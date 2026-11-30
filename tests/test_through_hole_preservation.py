"""Unit tests for Task A: object-agnostic through-hole preservation in masks and planar base capping."""
from __future__ import annotations

import unittest

import cv2
import numpy as np
import open3d as o3d

from nckh_2.pipeline.masking import fill_small_mask_holes
from nckh_2.pipeline.mesh_export import _clip_and_cap_planar_base


def _euler_chi(mesh: o3d.geometry.TriangleMesh) -> int:
    m = o3d.geometry.TriangleMesh(mesh)
    m.remove_duplicated_vertices()
    m.remove_duplicated_triangles()
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    v = np.asarray(m.vertices)
    f = np.asarray(m.triangles, dtype=np.int32)
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    n_e = len(np.unique(np.vstack([e01, e12, e20]), axis=0))
    return int(len(v) - n_e + len(f))


class TestThroughHolePreservation(unittest.TestCase):
    def test_mask_preserves_through_hole_while_filling_pinhole(self):
        # 200x200 image with a ring foreground (R_out=70, R_in=25 -> hole ~14.5% of fg) + tiny 3px pinhole
        mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(mask, (100, 100), 70, 255, -1)
        cv2.circle(mask, (100, 100), 25, 0, -1)  # genuine through-hole
        cv2.circle(mask, (145, 100), 3, 0, -1)   # tiny specular pinhole

        cleaned = fill_small_mask_holes(mask, max_hole_area_frac=0.015)
        # Center through-hole must remain open (0)
        self.assertEqual(int(cleaned[100, 100]), 0)
        # Tiny pinhole must be filled (255)
        self.assertEqual(int(cleaned[100, 145]), 255)

    def test_planar_base_cap_preserves_torus_through_hole_and_solid_box(self):
        # 1. Synthetic torus (wheel-like genus-1 surface) resting on Z=0
        torus = o3d.geometry.TriangleMesh.create_torus(
            torus_radius=0.60, tube_radius=0.22, radial_resolution=36, tubular_resolution=24
        )
        verts = np.asarray(torus.vertices, dtype=np.float64)
        verts[:, 2] -= verts[:, 2].min()
        torus.vertices = o3d.utility.Vector3dVector(verts)
        diag = float(np.linalg.norm(np.ptp(verts, axis=0)))

        cfg_e = {
            "base_slice_frac": 0.15,
            "poisson_cluster_keep_ratio": 0.10,
            "preserve_holes": True,
            "hole_min_area_frac": 0.02,
        }
        capped = _clip_and_cap_planar_base(torus, diag, cfg_e)
        self.assertTrue(capped.is_watertight())
        # Genus-1 watertight surface MUST have Euler characteristic chi = 0 (g = (2 - 0)/2 = 1)
        self.assertEqual(_euler_chi(capped), 0)

        # Verify center through-hole is genuinely open: no triangle covers (0, 0) on the base
        v_cap = np.asarray(capped.vertices)
        f_cap = np.asarray(capped.triangles)
        tri_centers = v_cap[f_cap].mean(axis=1)
        center_r = np.linalg.norm(tri_centers[:, :2], axis=1)
        self.assertGreater(float(center_r.min()), 0.25)

        # 2. Solid box MUST remain watertight genus-0 (chi = 2)
        box = o3d.geometry.TriangleMesh.create_box(width=1.2, height=0.8, depth=0.6).subdivide_midpoint(2)
        v_box = np.asarray(box.vertices, dtype=np.float64)
        diag_box = float(np.linalg.norm(np.ptp(v_box, axis=0)))
        capped_box = _clip_and_cap_planar_base(box, diag_box, cfg_e)
        self.assertTrue(capped_box.is_watertight())
        self.assertEqual(_euler_chi(capped_box), 2)

    def test_adaptive_clean_preserves_sparse_point_cloud(self):
        """Task B: On an 800-point sparse cloud (like box_67), adaptive ROR must retain >= 80% of valid points."""
        from nckh_2.core.config import load_config
        from nckh_2.pipeline.mesh_export import _clean

        box = o3d.geometry.TriangleMesh.create_box(width=1.3, height=1.1, depth=0.9)
        pc = box.sample_points_uniformly(number_of_points=800)
        cfg_e = load_config()["mesh_export"]

        pc_clean, diag = _clean(pc, cfg_e)
        self.assertGreater(diag, 0.0)
        self.assertGreaterEqual(len(pc_clean.points), 640)

    def test_icp_verified_rotational_symmetry_completes_chipped_rim_and_skips_asymmetric(self):
        """Verified C_3 completion fills occluded rim chunk while keeping holes open & skipping asymmetric objects."""
        from nckh_2.core.config import load_config
        from nckh_2.pipeline.mesh_export import _apply_verified_symmetry_completion

        # 1. Build C_3 symmetric 3-spoke wheel point cloud, then carve out a 35-deg chipped rim arc
        ring = o3d.geometry.TriangleMesh.create_torus(torus_radius=0.50, tube_radius=0.08, radial_resolution=48, tubular_resolution=16)
        wheel = o3d.geometry.TriangleMesh(ring)
        for k in range(3):
            ang = 2.0 * np.pi * k / 3.0
            spoke = o3d.geometry.TriangleMesh.create_box(width=0.45, height=0.08, depth=0.08)
            spoke.translate([0.05, -0.04, -0.04])
            spoke.rotate(spoke.get_rotation_matrix_from_xyz((0.0, 0.0, ang)), center=np.zeros(3))
            wheel += spoke
        pts_full = np.asarray(wheel.sample_points_uniformly(4500).points, dtype=np.float64)
        # Carve out a chipped rim arc in [20 deg, 55 deg]
        angs = np.degrees(np.arctan2(pts_full[:, 1], pts_full[:, 0]))
        chipped = (angs > 20.0) & (angs < 55.0) & (np.linalg.norm(pts_full[:, :2], axis=1) > 0.35)
        pts_obs = pts_full[~chipped]

        pc_obs = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_obs))
        pc_obs.estimate_normals()
        cfg_e = load_config()["mesh_export"]
        diag = float(np.linalg.norm(np.ptp(pts_obs, axis=0)))

        pc_done, conf = _apply_verified_symmetry_completion(pc_obs, diag, cfg_e)
        pts_done = np.asarray(pc_done.points)
        self.assertGreater(len(pts_done), len(pts_obs) + 50)
        self.assertEqual(len(conf), len(pts_done))
        # Center hub hole must remain empty (no points inside r < 0.04)
        self.assertEqual(int(np.sum(np.linalg.norm(pts_done[:, :2], axis=1) < 0.04)), 0)

        # 2. Asymmetric L-shaped bracket: must NOT add spurious points
        arm1 = o3d.geometry.TriangleMesh.create_box(width=1.0, height=0.25, depth=0.25)
        arm2 = o3d.geometry.TriangleMesh.create_box(width=0.25, height=0.75, depth=0.25)
        arm2.translate([0.0, 0.25, 0.0])
        l_shape = arm1 + arm2
        pts_asym = np.asarray(l_shape.sample_points_uniformly(2500).points, dtype=np.float64)
        pts_asym -= pts_asym.mean(axis=0)
        pc_asym = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_asym))
        pc_asym.estimate_normals()
        pc_asym_out, _ = _apply_verified_symmetry_completion(pc_asym, float(np.linalg.norm(np.ptp(pts_asym, axis=0))), cfg_e)
        self.assertEqual(len(pc_asym_out.points), len(pts_asym))


if __name__ == "__main__":
    unittest.main()
