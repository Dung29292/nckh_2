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

    def test_circular_angle_span_deg_cases(self):
        from nckh_2.backends.geometry import compute_circular_angle_span_deg

        # 1. Empty array & single angle & duplicate identical angles
        self.assertEqual(compute_circular_angle_span_deg([]), (0.0, 360.0))
        self.assertEqual(compute_circular_angle_span_deg([123.4]), (0.0, 360.0))
        span_dup, gap_dup = compute_circular_angle_span_deg([90.0, 90.0, 450.0])
        self.assertAlmostEqual(span_dup, 0.0, places=6)
        self.assertAlmostEqual(gap_dup, 360.0, places=6)

        # 2. Small arc not crossing 360 deg
        span_small, gap_small = compute_circular_angle_span_deg([15.0, 22.5, 45.0])
        self.assertAlmostEqual(span_small, 30.0, places=6)
        self.assertAlmostEqual(gap_small, 330.0, places=6)

        # 3. Arc crossing 350 -> 10 deg boundary (positive & negative input angles)
        span_wrap, gap_wrap = compute_circular_angle_span_deg([350.0, 355.0, 0.0, 5.0, 10.0])
        self.assertAlmostEqual(span_wrap, 20.0, places=6)
        self.assertAlmostEqual(gap_wrap, 340.0, places=6)

        span_neg, gap_neg = compute_circular_angle_span_deg([-10.0, 10.0])
        self.assertAlmostEqual(span_neg, 20.0, places=6)
        self.assertAlmostEqual(gap_neg, 340.0, places=6)

        # 4. Uniformly distributed around full 360-deg circle (36 points, step 10 deg)
        uniform_angles = np.linspace(0.0, 360.0, 36, endpoint=False)
        span_full, gap_full = compute_circular_angle_span_deg(uniform_angles)
        self.assertAlmostEqual(span_full, 350.0, places=6)
        self.assertAlmostEqual(gap_full, 10.0, places=6)
        self.assertGreaterEqual(span_full, 0.0)
        self.assertLessEqual(span_full, 360.0)

    def test_colmap_mask_undistortion_applies_radial_lens_model(self):
        import struct
        import tempfile
        from pathlib import Path
        import cv2
        from nckh_2.backends.colmap_io import read_cameras_bin_full, undistort_mask_to_camera

        w, h = 200, 160
        f, cx, cy, k1 = 180.0, 100.0, 80.0, -0.35
        with tempfile.TemporaryDirectory() as td:
            cam_bin = Path(td) / "cameras.bin"
            with cam_bin.open("wb") as fp:
                fp.write(struct.pack("<Q", 1))
                # cam_id=1, model_id=2 (SIMPLE_RADIAL), w, h, params=(f, cx, cy, k1)
                fp.write(struct.pack("<iiQQ", 1, 2, w, h))
                fp.write(struct.pack("<4d", f, cx, cy, k1))

            cams = read_cameras_bin_full(cam_bin)
            self.assertIn(1, cams)
            raw_cam = cams[1]
            self.assertEqual(raw_cam["model_name"], "SIMPLE_RADIAL")
            self.assertAlmostEqual(float(raw_cam["dist_coeffs"][0]), k1, places=6)

            # Create an off-center binary mask block near corner where radial distortion is strong
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[15:55, 20:65] = 255

            undist_cam = {
                "model_name": "PINHOLE",
                "width": w,
                "height": h,
                "K": raw_cam["K"].copy(),
                "dist_coeffs": np.zeros(4, dtype=np.float64),
                "is_fisheye": False,
            }
            out = undistort_mask_to_camera(mask, raw_cam=raw_cam, undist_cam=undist_cam, target_size=(160, 128))
            self.assertEqual(out.shape, (128, 160))
            # Output remains strictly binary (INTER_NEAREST)
            self.assertTrue(set(np.unique(out).tolist()).issubset({0, 255}))
            # Must differ measurably from naive linear cv2.resize because k1 = -0.35 bends corner pixels
            naive = cv2.resize(mask, (160, 128), interpolation=cv2.INTER_NEAREST)
            diff_px = int(np.sum(out != naive))
            self.assertGreater(diff_px, 50)


if __name__ == "__main__":
    unittest.main()
