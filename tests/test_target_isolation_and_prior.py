"""Unit tests for target-prompt object isolation, offline reference catalog,
controlled missing-face interpolation, and cumulative self-training memory.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from nckh_2.backends.geometry import (
    compute_mesh_diagnostics,
    interpolate_missing_surfaces_with_prior,
    is_mesh_watertight,
    isolate_target_component_by_prompt,
)
from nckh_2.pipeline.completion.prior_parser import (
    OFFLINE_REFERENCE_CATALOG,
    lookup_offline_reference_prior,
)
from nckh_2.pipeline.refine.engine import refine_mesh_with_report
from nckh_2.pipeline.self_train import (
    BackupManager,
    ClipEvalMetrics,
    ExperienceEntry,
    ExperiencePool,
    SelfTrainConfig,
    derive_surface_profiles,
    infer_clip_surface_type,
    score_and_validate_round,
)


def _make_flat_bottom_mouse_mesh() -> o3d.geometry.TriangleMesh:
    """Create a synthetic elongated flat-bottomed ergonomic shell (mouse-like solid)."""
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=18)
    v = np.asarray(mesh.vertices, dtype=np.float64).copy()
    v[:, 0] *= 1.80   # elongated length
    v[:, 1] *= 1.00   # width
    v[:, 2] *= 0.65   # height
    # Flatten bottom half cleanly at z = 0
    v[:, 2] = np.maximum(v[:, 2], 0.0)
    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    return mesh


def _make_spoked_wheel_mesh(offset_x: float = 4.0) -> o3d.geometry.TriangleMesh:
    """Create a synthetic torus/wheel with a genuine central through-hole."""
    torus = o3d.geometry.TriangleMesh.create_torus(
        torus_radius=1.0,
        tube_radius=0.25,
        radial_resolution=24,
        tubular_resolution=16,
    )
    torus.translate([offset_x, 0.0, 0.25])
    torus.compute_triangle_normals()
    torus.compute_vertex_normals()
    return torus


def _combine_meshes(a: o3d.geometry.TriangleMesh, b: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    va = np.asarray(a.vertices, dtype=np.float64)
    fa = np.asarray(a.triangles, dtype=np.int32)
    vb = np.asarray(b.vertices, dtype=np.float64)
    fb = np.asarray(b.triangles, dtype=np.int32) + len(va)
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(np.vstack([va, vb]))
    out.triangles = o3d.utility.Vector3iVector(np.vstack([fa, fb]))
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out


class TestTargetIsolationAndOfflinePrior(unittest.TestCase):
    def test_offline_reference_catalog_lookup_en_and_vi(self) -> None:
        self.assertIn("wheel_spoked", OFFLINE_REFERENCE_CATALOG)
        self.assertIn("symmetric_object", OFFLINE_REFERENCE_CATALOG)
        self.assertIn("box_container", OFFLINE_REFERENCE_CATALOG)
        self.assertIn("cylinder_vessel", OFFLINE_REFERENCE_CATALOG)

        s_mouse = lookup_offline_reference_prior("white ergonomic mouse", observed_extents=(1.8, 1.0, 0.6))
        self.assertEqual(s_mouse.category, "symmetric_object")
        self.assertTrue(s_mouse.planar_base)
        self.assertFalse(s_mouse.allow_through_holes)
        self.assertGreaterEqual(s_mouse.proportion_match_score, 0.9)

        s_wheel = lookup_offline_reference_prior("bánh xe 3 nan", observed_extents=(1.0, 0.98, 0.35))
        self.assertEqual(s_wheel.category, "wheel_spoked")
        self.assertTrue(s_wheel.allow_through_holes)
        self.assertFalse(s_wheel.planar_base)
        self.assertGreaterEqual(s_wheel.proportion_match_score, 0.9)

        # Contradictory proportions should lower proportion_match_score
        s_bad = lookup_offline_reference_prior("wheel", observed_extents=(5.0, 1.0, 0.1))
        self.assertLess(s_bad.proportion_match_score, 0.5)

    def test_isolate_target_component_mouse_vs_wheel(self) -> None:
        mouse = _make_flat_bottom_mouse_mesh()
        wheel = _make_spoked_wheel_mesh(offset_x=4.5)
        combined = _combine_meshes(mouse, wheel)

        diag_in = compute_mesh_diagnostics(combined)
        self.assertEqual(diag_in.num_components, 2)

        # Prompt = "white mouse" -> must select mouse (x centered near 0)
        iso_mouse, rep_m = isolate_target_component_by_prompt(combined, target_prompt="white mouse")
        self.assertTrue(rep_m["applied"])
        self.assertEqual(rep_m["target_category"], "symmetric_object")
        self.assertEqual(compute_mesh_diagnostics(iso_mouse).num_components, 1)
        m_cx = float(np.asarray(iso_mouse.vertices)[:, 0].mean())
        self.assertLess(abs(m_cx), 1.0)

        # Prompt = "3-spoke wheel" -> must select wheel (x centered near 4.5)
        iso_wheel, rep_w = isolate_target_component_by_prompt(combined, target_prompt="3-spoke wheel")
        self.assertTrue(rep_w["applied"])
        self.assertEqual(rep_w["target_category"], "wheel_spoked")
        self.assertEqual(compute_mesh_diagnostics(iso_wheel).num_components, 1)
        w_cx = float(np.asarray(iso_wheel.vertices)[:, 0].mean())
        self.assertGreater(w_cx, 3.0)

        # Generic prompt ("object") -> preserves both components by default
        iso_gen, rep_g = isolate_target_component_by_prompt(combined, target_prompt="object")
        self.assertFalse(rep_g["applied"])
        self.assertEqual(compute_mesh_diagnostics(iso_gen).num_components, 2)

    def test_controlled_missing_face_interpolation_underside_and_patch(self) -> None:
        # 1. Open underside on a box_container -> cleanly capped and watertight
        box = o3d.geometry.TriangleMesh.create_box(width=1.4, height=1.0, depth=0.8)
        v = np.asarray(box.vertices, dtype=np.float64)
        f = np.asarray(box.triangles, dtype=np.int32)
        bottom_tri = np.all(v[f, 2] < 1.0e-6, axis=1)
        open_box = o3d.geometry.TriangleMesh(box)
        open_box.remove_triangles_by_mask(bottom_tri)
        self.assertFalse(is_mesh_watertight(open_box))

        # Toggle disabled -> leaves mesh untouched
        untouched, rep_off = interpolate_missing_surfaces_with_prior(open_box, prompt="box", enable=False)
        self.assertFalse(rep_off["applied"])
        self.assertFalse(is_mesh_watertight(untouched))

        # Toggle enabled -> seals flat underside
        filled_box, rep_on = interpolate_missing_surfaces_with_prior(open_box, prompt="storage box", enable=True)
        self.assertTrue(rep_on["applied"])
        self.assertTrue(rep_on["underside_capped"])
        self.assertTrue(is_mesh_watertight(filled_box))

        # 2. Small missing patch on curved shell (mouse) -> smoothly interpolated
        sphere = _make_flat_bottom_mouse_mesh()
        sv = np.asarray(sphere.vertices, dtype=np.float64)
        sf = np.asarray(sphere.triangles, dtype=np.int32)
        tri_c = sv[sf].mean(axis=1)
        # Punch a small hole near the top-right dome
        hole_mask = (tri_c[:, 0] > 0.3) & (tri_c[:, 0] < 0.7) & (tri_c[:, 1] > 0.1) & (tri_c[:, 1] < 0.5) & (tri_c[:, 2] > 0.35)
        holed = o3d.geometry.TriangleMesh(sphere)
        holed.remove_triangles_by_mask(hole_mask)
        holed.remove_unreferenced_vertices()
        self.assertFalse(is_mesh_watertight(holed))

        healed, rep_h = interpolate_missing_surfaces_with_prior(holed, prompt="white mouse", enable=True)
        self.assertTrue(rep_h["applied"])
        self.assertGreater(rep_h["holes_filled"], 0)
        self.assertGreater(rep_h["triangles_added"], 0)

    def test_wheel_through_hole_strictly_preserved_during_interpolation(self) -> None:
        # Open cylinder ring (two large circular boundary loops representing a through-hole)
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=1.0, height=0.4, resolution=32, split=4)
        v = np.asarray(cyl.vertices, dtype=np.float64)
        f = np.asarray(cyl.triangles, dtype=np.int32)
        # Remove top and bottom caps -> 2 large 32-edge open through-hole loops
        cap_mask = np.all(np.abs(v[f, 2]) > 0.19, axis=1)
        ring = o3d.geometry.TriangleMesh(cyl)
        ring.remove_triangles_by_mask(cap_mask)
        ring.remove_unreferenced_vertices()

        out, rep = interpolate_missing_surfaces_with_prior(ring, prompt="3-spoke wheel", enable=True)
        self.assertEqual(rep["reference_category"], "wheel_spoked")
        self.assertFalse(rep["applied"])
        self.assertEqual(rep["holes_filled"], 0)
        self.assertGreaterEqual(rep["holes_preserved_as_through_holes"], 2)
        self.assertFalse(is_mesh_watertight(out))

    def test_refine_engine_end_to_end_target_isolation(self) -> None:
        combined = _combine_meshes(_make_flat_bottom_mouse_mesh(), _make_spoked_wheel_mesh(offset_x=4.5))
        r_cfg = {
            "target_isolation": {"enable": True, "min_component_triangles": 30},
            "missing_surface_interpolation": {"enable": True},
            "remesh": {"enable": False},
            "smoothing": {"mode": "taubin", "batch_iters": 1, "max_batches": 1, "max_drift_frac": 0.01},
            "audit": {"enable_report": False, "render_visuals": False},
        }
        refined, report = refine_mesh_with_report(combined, r_cfg=r_cfg, target_prompt="white mouse")
        self.assertEqual(report.before.num_components, 2)
        self.assertEqual(report.after.num_components, 1)
        self.assertTrue(report.stage_notes["target_isolation"]["applied"])
        self.assertLess(abs(float(np.asarray(refined.vertices)[:, 0].mean())), 1.0)


class TestCumulativeSelfTrainingMemory(unittest.TestCase):
    def test_experience_pool_persistence_and_surface_types(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool_dir = Path(td) / "pool"
            pool_dir.mkdir(parents=True, exist_ok=True)
            npz_m = pool_dir / "m1.npz"
            npz_w = pool_dir / "w1.npz"
            np.savez(npz_m, a=np.zeros(2))
            np.savez(npz_w, a=np.zeros(2))

            self.assertEqual(infer_clip_surface_type("mouse_36"), "glossy_curved")
            self.assertEqual(infer_clip_surface_type("wheel_01"), "matte_spoked_rim")
            self.assertEqual(infer_clip_surface_type("box_67"), "planar_box")

            pool1 = ExperiencePool(pool_dir=pool_dir, max_per_sample=4, max_total=10, load_existing=False)
            pool1.add_or_update(ExperienceEntry("mouse_36", "f001.jpg", "f001.jpg", str(npz_m), 0.91, 400, 1))
            pool1.add_or_update(ExperienceEntry("wheel_01", "f002.jpg", "f002.jpg", str(npz_w), 0.88, 350, 1))
            manifest = pool1.save_manifest()
            self.assertTrue(manifest.exists())
            self.assertEqual(pool1.surface_type_counts(), {"glossy_curved": 1, "matte_spoked_rim": 1})

            # Reload in a fresh pool instance -> cumulative memory restored
            pool2 = ExperiencePool(pool_dir=pool_dir, max_per_sample=4, max_total=10, load_existing=True)
            self.assertEqual(len(pool2), 2)
            self.assertEqual(pool2.surface_type_counts(), {"glossy_curved": 1, "matte_spoked_rim": 1})

    def test_derive_surface_profiles_and_rollback_safety(self) -> None:
        base_params = {
            "depth": {"void_fill_pixel_stride": 2},
            "mesh_export": {"pre_poisson_sor_std_ratio": 2.8},
        }
        metrics = [
            ClipEvalMetrics("mouse_36", views_evaluated=8, views_aligned=7, aligned_view_ratio=0.875, median_inlier_ratio=0.86, median_rel_depth_err=0.014, depth_added_ratio=0.03, mesh_evaluated=True, is_watertight=True),
            ClipEvalMetrics("wheel_01", views_evaluated=8, views_aligned=7, aligned_view_ratio=0.875, median_inlier_ratio=0.84, median_rel_depth_err=0.016, depth_added_ratio=0.02, mesh_evaluated=True, is_watertight=True),
        ]
        profiles = derive_surface_profiles(base_params, metrics)
        self.assertIn("glossy_curved", profiles)
        self.assertIn("matte_spoked_rim", profiles)
        self.assertTrue(profiles["matte_spoked_rim"]["mesh_export"]["preserve_holes"])
        self.assertFalse(profiles["matte_spoked_rim"]["mesh_export"]["planar_base_cap"])

        # Safety gate must reject through-hole flooding on wheel_01
        bad_metrics = [
            ClipEvalMetrics("wheel_01", views_evaluated=8, views_aligned=8, aligned_view_ratio=1.0, median_inlier_ratio=0.95, median_rel_depth_err=0.005, depth_added_ratio=0.18, mesh_evaluated=True, is_watertight=True),
        ]
        _, safe, reason, _ = score_and_validate_round(bad_metrics, metrics, SelfTrainConfig())
        self.assertFalse(safe)
        self.assertIn("through-hole", reason)


if __name__ == "__main__":
    unittest.main()
