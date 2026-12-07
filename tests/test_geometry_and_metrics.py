"""Kiem tra cac thuat toan hinh hoc, lam min va metrics tren mo hinh synthetic."""
import numpy as np
import open3d as o3d
import unittest

from nckh_2.backends.geometry import clean_mesh_topology, ground_mesh_z0, robust_diag
from nckh_2.backends.smoothing import (
    bilateral_normal_smooth,
    compute_discrete_curvature,
    suppress_surface_blisters,
)
from nckh_2.pipeline.completion.prior_parser import (
    derive_prompt_completion_overrides,
    parse_structural_prior,
)
from nckh_2.pipeline.mesh_export import _rectify_pre_poisson_normals
from nckh_2.evaluation.metrics import (
    build_synthetic_detailed_box,
    compute_surface_metrics,
    evaluate_detail_preservation,
)


class TestGeometryAndMetrics(unittest.TestCase):
    def setUp(self):
        self.box = build_synthetic_detailed_box(subdiv_iters=2)

    def test_ground_mesh_z0(self):
        grounded = ground_mesh_z0(self.box)
        v = np.asarray(grounded.vertices)
        self.assertAlmostEqual(float(v[:, 2].min()), 0.0, places=5)

    def test_robust_diag(self):
        v = np.asarray(self.box.vertices)
        diag = robust_diag(v)
        self.assertGreater(diag, 0.5)

    def test_smoothing_preserves_geometry(self):
        smoothed = bilateral_normal_smooth(self.box, normal_iter=2, vertex_iter=5)
        self.assertEqual(len(smoothed.vertices), len(self.box.vertices))
        self.assertEqual(len(smoothed.triangles), len(self.box.triangles))

    def test_surface_metrics(self):
        pts = np.asarray(self.box.vertices)
        norms = np.asarray(self.box.vertex_normals)
        metrics = compute_surface_metrics(pts, norms, pts, norms)
        self.assertAlmostEqual(metrics.chamfer, 0.0, places=5)
        self.assertAlmostEqual(metrics.normal_consistency, 1.0, places=5)

    def test_rectify_pre_poisson_normals_fixes_inward_pocket(self):
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=30)
        pts = np.asarray(mesh.vertices, dtype=np.float64)
        nrms = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1.0e-8)
        # Flip a pocket of normals inward on the +Y flank
        pocket = (pts[:, 1] > 0.75) & (np.abs(pts[:, 0]) < 0.35)
        nrms_bad = nrms.copy()
        nrms_bad[pocket] = -nrms_bad[pocket]

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        pc.normals = o3d.utility.Vector3dVector(nrms_bad)

        pc_fixed = _rectify_pre_poisson_normals(pc, diag=2.0, has_through_holes=False)
        nrms_fixed = np.asarray(pc_fixed.normals, dtype=np.float64)
        outward_dots = np.einsum("ij,ij->i", nrms_fixed, nrms)
        self.assertGreater(float(np.mean(outward_dots > 0.5)), 0.98)

    def test_suppress_surface_blisters_removes_pimple_and_keeps_elongated_ridge(self):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=40)
        verts = np.asarray(sphere.vertices, dtype=np.float64).copy()
        nrms = verts / np.maximum(np.linalg.norm(verts, axis=1, keepdims=True), 1.0e-8)

        # 1. Inject a small compact error pimple at (+1, 0, 0)
        pimple_center = np.array([1.0, 0.0, 0.0])
        d_pimple = np.linalg.norm(verts - pimple_center, axis=1)
        pimple_bump = 0.08 * np.exp(-((d_pimple / 0.07) ** 2))

        # 2. Inject a long elongated geometric ridge/seam across the top (Z > 0.3, |Y| < 0.06)
        ridge_mask = (verts[:, 2] > 0.35) & (np.abs(verts[:, 0]) < 0.80)
        ridge_bump = np.where(ridge_mask, 0.04 * np.exp(-((verts[:, 1] / 0.04) ** 2)), 0.0)

        verts_mod = verts + (pimple_bump + ridge_bump)[:, None] * nrms
        sphere.vertices = o3d.utility.Vector3dVector(verts_mod)
        sphere.compute_vertex_normals()

        pimple_peak_idx = int(np.argmin(d_pimple))
        ridge_mid_idx = int(np.argmin(np.linalg.norm(verts - np.array([0.0, 0.0, 1.0]), axis=1)))
        pimple_r_before = float(np.linalg.norm(verts_mod[pimple_peak_idx]))
        ridge_r_before = float(np.linalg.norm(verts_mod[ridge_mid_idx]))

        cleaned, n_patches, n_adj = suppress_surface_blisters(
            sphere,
            sigma_threshold=2.5,
            min_height_frac=0.0025,
            max_patch_frac=0.015,
            elongation_max=3.5,
            smooth_iters=8,
        )
        v_after = np.asarray(cleaned.vertices, dtype=np.float64)
        pimple_r_after = float(np.linalg.norm(v_after[pimple_peak_idx]))
        ridge_r_after = float(np.linalg.norm(v_after[ridge_mid_idx]))

        self.assertGreaterEqual(n_patches, 1)
        self.assertGreater(n_adj, 0)
        # Compact error pimple is significantly reduced
        self.assertLess(pimple_r_after, pimple_r_before - 0.015)
        # Elongated geometric ridge is preserved virtually untouched
        self.assertAlmostEqual(ridge_r_after, ridge_r_before, delta=0.003)

    def test_prompt_guided_completion_routes_object_categories_offline(self):
        # Symmetric curved object (English & Vietnamese)
        p_mouse = parse_structural_prior("white mouse", "mouse_36", backend="heuristic")
        o_mouse = derive_prompt_completion_overrides(p_mouse)
        self.assertEqual(p_mouse.object_category, "symmetric_object")
        self.assertTrue(o_mouse["visual_hull_surface_fill"])
        self.assertTrue(o_mouse["symmetry_completion_enable"])
        self.assertEqual(o_mouse["solid_base_erode_iters"], 1)

        p_chuot = parse_structural_prior("chuột trắng công thái học", "sample_01", backend="heuristic")
        self.assertEqual(p_chuot.object_category, "symmetric_object")

        # Through-hole spoked wheel -> strictly protects holes
        p_wheel = parse_structural_prior("bánh xe có lỗ xuyên tâm", "wheel_01", backend="heuristic")
        o_wheel = derive_prompt_completion_overrides(p_wheel)
        self.assertEqual(p_wheel.object_category, "wheel_spoked")
        self.assertFalse(p_wheel.planar_base)
        self.assertTrue(o_wheel["preserve_holes"])
        self.assertFalse(o_wheel["visual_hull_surface_fill"])
        self.assertFalse(o_wheel["solid_poisson_base_bc"])

        # Planar box / toolbox -> enables BIC planar fill
        p_box = parse_structural_prior("hộp nhựa nắp gờ", "box_67", backend="heuristic")
        o_box = derive_prompt_completion_overrides(p_box)
        self.assertEqual(p_box.object_category, "box_container")
        self.assertTrue(o_box["bic_region_void_fill"])

        # Cylindrical vessel -> enables rotational symmetry + BIC fill
        p_jar = parse_structural_prior("glass jar", "jar_01", backend="heuristic")
        o_jar = derive_prompt_completion_overrides(p_jar)
        self.assertEqual(p_jar.object_category, "cylinder_vessel")
        self.assertIn(8, o_jar["symmetry_rotational_orders"])


if __name__ == "__main__":
    unittest.main()
