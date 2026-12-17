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
    seal_micro_pinholes_preserve_through_holes,
)
from nckh_2.backends.smoothing import (
    apply_controlled_bilateral_symmetry_fairing,
    fair_high_curvature_pitting_and_silhouette,
    smooth_base_transition_seam,
)
from nckh_2.core.config import apply_learned_surface_profile, load_config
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

    def test_base_transition_seam_smoothing_pins_flat_base(self) -> None:
        mouse = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=36)
        v = np.asarray(mouse.vertices, dtype=np.float64).copy()
        v[:, 0] *= 1.80
        v[:, 1] *= 1.00
        v[:, 2] = np.maximum(v[:, 2] * 0.65, 0.0)
        z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
        dz = z_max - z_min
        # Inject an artificial horizontal pinch/step seam at z = 0.05..0.14 * dz
        band = (v[:, 2] >= z_min + 0.05 * dz) & (v[:, 2] <= z_min + 0.14 * dz)
        v[band, 0] *= 0.92
        v[band, 1] *= 0.92
        mouse.vertices = o3d.utility.Vector3dVector(v)
        mouse.remove_degenerate_triangles()
        mouse.remove_duplicated_vertices()
        mouse.compute_triangle_normals()
        mouse.compute_vertex_normals()

        smoothed, stats = smooth_base_transition_seam(mouse, iterations=8)
        self.assertTrue(stats["applied"])
        self.assertGreater(stats["vertices_smoothed"], 10)
        # Flat underside vertices must remain strictly pinned at z_min
        vs = np.asarray(smoothed.vertices, dtype=np.float64)
        bottom_orig = np.asarray(mouse.vertices, dtype=np.float64)[:, 2] <= z_min + 1.0e-6
        self.assertLess(float(np.max(np.abs(vs[bottom_orig, 2] - z_min))), 1.0e-6)

    def test_learned_remediation_memory_auto_reload(self) -> None:
        # Verify fresh load_config(apply_learned=True) reloads persisted learned_profiles.yaml
        cfg_mouse = load_config(apply_learned=True, prompt="white mouse", sample_name="mouse_36")
        info_m = cfg_mouse.get("_learned_profile_info", {})
        self.assertTrue(info_m.get("loaded"))
        self.assertEqual(info_m.get("surface_type"), "glossy_curved")
        self.assertTrue(cfg_mouse["mesh_refine"]["base_seam_smoothing"]["enable"])
        self.assertFalse(cfg_mouse["mesh_refine"]["pinhole_sealing"]["enable"])

        cfg_wheel = load_config(apply_learned=True, prompt="3-spoke wheel", sample_name="wheel_01")
        info_w = cfg_wheel.get("_learned_profile_info", {})
        self.assertTrue(info_w.get("loaded"))
        self.assertEqual(info_w.get("surface_type"), "matte_spoked_rim")
        self.assertTrue(cfg_wheel["mesh_refine"]["pinhole_sealing"]["enable"])
        self.assertFalse(cfg_wheel["mesh_refine"]["base_seam_smoothing"]["enable"])
        self.assertTrue(cfg_wheel["mesh_export"]["preserve_holes"])

    def test_micro_pinhole_sealing_preserves_large_torus_through_hole(self) -> None:
        # Clean torus has a large central through-hole and zero micro-pinholes -> untouched
        torus = _make_spoked_wheel_mesh(offset_x=0.0)
        out, stats = seal_micro_pinholes_preserve_through_holes(torus, voxel_res=72, close_vox=2)
        self.assertFalse(stats["applied"])
        self.assertEqual(stats["pinholes_sealed"], 0)
        self.assertTrue(is_mesh_watertight(out))

    def test_flank_pitting_cleanup_reduces_roughness_and_pins_base(self) -> None:
        mouse = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=28)
        v = np.asarray(mouse.vertices, dtype=np.float64).copy()
        v[:, 0] *= 1.8
        v[:, 2] = np.maximum(v[:, 2] * 0.65, 0.0)
        # Inject synthetic pitting along right flank (+Y > 0.75)
        rng = np.random.default_rng(7)
        flank = (v[:, 1] > 0.75) & (v[:, 2] > 0.05)
        v[flank, 1] += rng.normal(0.0, 0.035, size=int(np.sum(flank)))
        mouse.vertices = o3d.utility.Vector3dVector(v)
        mouse.remove_degenerate_triangles()
        mouse.remove_duplicated_vertices()

        out, stats = fair_high_curvature_pitting_and_silhouette(mouse, roughness_sigma=1.2, iterations=10)
        self.assertTrue(stats["applied"])
        self.assertGreater(stats["vertices_faired"], 20)
        self.assertLess(stats["active_roughness_after"], stats["active_roughness_before"])
        # Flat base remains pinned at Z=0
        vo = np.asarray(out.vertices, dtype=np.float64)
        self.assertAlmostEqual(float(vo[:, 2].min()), 0.0, places=5)

    def test_bilateral_symmetry_fairing_balances_one_sided_lump_and_skips_asymmetric(self) -> None:
        mouse = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=24)
        v = np.asarray(mouse.vertices, dtype=np.float64).copy()
        v[:, 0] *= 1.8
        v[:, 2] = np.maximum(v[:, 2] * 0.65, 0.0)
        # Inject a moderate one-sided dorsal lump on +Y side (<= 4% diag)
        lump = (v[:, 1] > 0.25) & (v[:, 1] < 0.65) & (np.abs(v[:, 0]) < 0.4) & (v[:, 2] > 0.35)
        v[lump, 2] += 0.08
        mouse.vertices = o3d.utility.Vector3dVector(v)
        mouse.remove_degenerate_triangles()
        mouse.remove_duplicated_vertices()

        out, stats = apply_controlled_bilateral_symmetry_fairing(mouse, symmetry_axis=1, blend_strength=0.60)
        self.assertTrue(stats["applied"])
        self.assertGreaterEqual(stats["symmetry_overlap"], 0.85)
        # Dorsal lump peak should be noticeably pulled down toward the clean opposite side
        self.assertLess(float(np.asarray(out.vertices)[:, 2].max()), float(v[:, 2].max()) - 0.015)

        # Genuinely asymmetric L-shaped object must be skipped by min_symmetry_overlap guardrail
        b1 = o3d.geometry.TriangleMesh.create_box(2.0, 0.5, 0.5).subdivide_midpoint(2)
        b2 = o3d.geometry.TriangleMesh.create_box(0.5, 1.8, 0.5).subdivide_midpoint(2)
        b2.translate([1.5, 0.5, 0.0])
        v1, f1 = np.asarray(b1.vertices), np.asarray(b1.triangles)
        v2, f2 = np.asarray(b2.vertices), np.asarray(b2.triangles) + len(v1)
        l_mesh = o3d.geometry.TriangleMesh()
        l_mesh.vertices = o3d.utility.Vector3dVector(np.vstack([v1, v2]))
        l_mesh.triangles = o3d.utility.Vector3iVector(np.vstack([f1, f2]))
        _, asym_stats = apply_controlled_bilateral_symmetry_fairing(l_mesh, symmetry_axis=1, min_symmetry_overlap=0.78)
        self.assertFalse(asym_stats["applied"])

    def test_flat_base_z0_lock_freezes_bottom_during_fairing(self) -> None:
        from nckh_2.backends.smoothing import (
            apply_controlled_bilateral_symmetry_fairing,
            fair_high_curvature_pitting_and_silhouette,
            lock_and_ground_flat_base,
        )

        # Build a shifted dome-on-flat-base mouse shell sitting at Z = 0.25
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=24)
        v = np.asarray(mesh.vertices, dtype=np.float64).copy()
        v[:, 0] *= 1.6
        v[:, 2] = np.maximum(v[:, 2] * 0.65, 0.0) + 0.25
        # Add deep localized pit on upper flank
        pit = (v[:, 1] > 0.65) & (np.abs(v[:, 0]) < 0.35) & (v[:, 2] > 0.35)
        v[pit, 1] -= 0.06
        mesh.vertices = o3d.utility.Vector3dVector(v)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_vertices()

        grounded, base_mask, base_coords, lock_stats = lock_and_ground_flat_base(mesh, align_z0=True)
        self.assertTrue(lock_stats["applied"])
        self.assertTrue(np.allclose(base_coords[:, 2], 0.0, atol=1e-9))

        faired, f_stats = fair_high_curvature_pitting_and_silhouette(
            grounded,
            roughness_sigma=1.2,
            iterations=10,
            envelope_rings=6,
            envelope_pull=0.60,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(f_stats["applied"])
        sym_out, s_stats = apply_controlled_bilateral_symmetry_fairing(
            faired,
            symmetry_axis=1,
            blend_strength=0.55,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(s_stats["applied"])
        # Flat base must have literally zero drift across both upper-body passes
        np.testing.assert_allclose(np.asarray(sym_out.vertices)[base_mask], base_coords, atol=1e-9)

    def test_anisotropic_groove_smoothing_preserves_depth_and_locks_base(self) -> None:
        from nckh_2.backends.smoothing import (
            lock_and_ground_flat_base,
            smooth_structural_grooves_anisotropic,
        )

        # Create a subdivided box with a continuous transverse groove across the top face
        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.6).subdivide_midpoint(3)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        top_groove = (v[:, 2] > 0.59) & (np.abs(v[:, 0] - 1.0) < 0.08)
        v[top_groove, 2] -= 0.08
        # Add small jagged X-wobble along the groove vertices
        rng = np.random.default_rng(7)
        v[top_groove, 0] += rng.uniform(-0.015, 0.015, size=int(np.sum(top_groove)))
        box.vertices = o3d.utility.Vector3dVector(v)
        box.compute_triangle_normals()
        box.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(box, align_z0=True)
        min_z_groove_before = float(np.asarray(grounded.vertices)[top_groove, 2].min())

        out, g_stats = smooth_structural_grooves_anisotropic(
            grounded,
            iterations=8,
            tangential_weight=0.65,
            normal_damping=0.92,
            min_groove_span_frac=0.08,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(g_stats["applied"])
        self.assertGreater(g_stats["groove_vertices"], 10)
        # Groove depth must be preserved (normal damping prevents shallowing)
        min_z_groove_after = float(np.asarray(out.vertices)[top_groove, 2].min())
        self.assertLess(abs(min_z_groove_after - min_z_groove_before), 0.015)
        # Flat base remains strictly locked at Z = 0
        np.testing.assert_allclose(np.asarray(out.vertices)[base_mask], base_coords, atol=1e-9)

    def test_axisymmetric_cylinder_fairing_repairs_bulge_and_skips_box(self) -> None:
        from nckh_2.backends.smoothing import (
            fair_axisymmetric_cylinder_and_nozzle,
            lock_and_ground_flat_base,
        )

        # Cylinder with a protruding front bulge patch on +Y side
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.30, height=1.20, resolution=48, split=24)
        cyl.translate([0.0, 0.0, 0.60])
        v = np.asarray(cyl.vertices, dtype=np.float64).copy()
        bulge = (v[:, 1] > 0.18) & (np.abs(v[:, 0]) < 0.18) & (v[:, 2] > 0.15) & (v[:, 2] < 1.05)
        v[bulge, 1] += 0.045
        cyl.vertices = o3d.utility.Vector3dVector(v)
        cyl.compute_triangle_normals()
        cyl.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(cyl, align_z0=True)
        out, stats = fair_axisymmetric_cylinder_and_nozzle(
            grounded,
            min_circularity_ratio=0.70,
            body_radial_strength=0.85,
            max_radial_disp_frac=0.065,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(stats["applied"])
        self.assertLess(stats["body_radial_rmse_after"], stats["body_radial_rmse_before"] * 0.45)
        np.testing.assert_allclose(np.asarray(out.vertices)[base_mask], base_coords, atol=1e-9)

        # Non-axisymmetric elongated box must be skipped automatically
        box = o3d.geometry.TriangleMesh.create_box(2.0, 0.7, 1.0).subdivide_midpoint(3)
        _, box_stats = fair_axisymmetric_cylinder_and_nozzle(box, min_circularity_ratio=0.70)
        self.assertFalse(box_stats["applied"])

    def test_regional_confidence_map_and_detail_preservation_guard(self) -> None:
        from nckh_2.evaluation.mesh_audit import (
            compute_regional_confidence_map,
            evaluate_detail_preservation_guard,
        )

        box = o3d.geometry.TriangleMesh.create_box(1.2, 0.8, 0.6).subdivide_midpoint(2)
        v = np.asarray(box.vertices, dtype=np.float64)
        # Provide dense reference points ONLY on the +Z top half, leaving bottom/sides sparse
        ref_pts = v[v[:, 2] > 0.35].copy()
        v_conf, reg_rep = compute_regional_confidence_map(box, ref_points=ref_pts)
        self.assertEqual(len(v_conf), len(v))
        self.assertGreater(reg_rep["sides"]["top_+Z"]["mean_support"], reg_rep["sides"]["bottom_-Z"]["mean_support"])
        self.assertIn("bottom_-Z", reg_rep["low_coverage_sides"])

        # Identity mesh must pass detail guard with sharpness_retention == 1.0
        g_ok = evaluate_detail_preservation_guard(box, o3d.geometry.TriangleMesh(box), vertex_confidence=v_conf)
        self.assertTrue(g_ok["passed"])
        self.assertGreaterEqual(g_ok["sharpness_retention"], 0.99)

        # Over-smoothed sphere-like collapse of the box must trigger detail guard failure
        over_smooth = box.filter_smooth_simple(number_of_iterations=20)
        g_fail = evaluate_detail_preservation_guard(
            box,
            over_smooth,
            vertex_confidence=np.ones(len(v)),
            min_sharpness_retention=0.75,
            max_detail_loss=0.25,
        )
        self.assertFalse(g_fail["passed"])
        self.assertGreater(len(g_fail["reasons"]), 0)

    def test_confidence_aware_planar_restoration_flattens_dents_and_keeps_recess(self) -> None:
        from nckh_2.backends.smoothing import (
            lock_and_ground_flat_base,
            restore_planar_faces_confidence_aware,
        )

        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.8).subdivide_midpoint(4)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        rng = np.random.default_rng(13)
        # Inject moderate dent noise (<= 2% diag) on front -Y wall
        front_m = (v[:, 1] < 0.01) & (v[:, 2] > 0.08) & (v[:, 2] < 0.72) & (v[:, 0] > 0.15) & (v[:, 0] < 1.85)
        v[front_m, 1] += rng.uniform(-0.025, 0.025, size=int(np.sum(front_m)))
        # Inject a deep real top recess (> 5% diag) that must NOT be flattened
        recess_m = (v[:, 2] > 0.79) & (np.abs(v[:, 0] - 1.0) < 0.25) & (np.abs(v[:, 1] - 0.5) < 0.20)
        v[recess_m, 2] -= 0.14
        box.vertices = o3d.utility.Vector3dVector(v)
        box.compute_triangle_normals()
        box.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(box, align_z0=True)
        # Assign low confidence to noisy front wall so it gets restored strongly
        v_conf = np.where(front_m, 0.25, 0.85)
        out, stats = restore_planar_faces_confidence_aware(
            grounded,
            vertex_confidence=v_conf,
            base_strength=0.70,
            max_planar_dev_frac=0.032,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(stats["applied"])
        front_entry = [p for p in stats["planes_restored"] if p["side"] == "front_-Y"]
        self.assertEqual(len(front_entry), 1)
        self.assertLess(front_entry[0]["planar_rmse_after"], front_entry[0]["planar_rmse_before"])
        # Deep real top recess must be preserved (not pulled flat up to 0.80)
        self.assertLess(float(np.asarray(out.vertices)[recess_m, 2].min()), 0.70)
        # Flat base remains strictly locked at Z = 0
        np.testing.assert_allclose(np.asarray(out.vertices)[base_mask], base_coords, atol=1e-9)

    def test_caution_lessons_persistence_and_auto_reload(self) -> None:
        from nckh_2.core.config import apply_learned_surface_profile, load_config
        from nckh_2.pipeline.self_train import load_caution_lessons, record_caution_lesson

        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "experience_pool"
            record_caution_lesson(
                pool_dir,
                {
                    "surface_type": "planar_box",
                    "sample_name": "box_test",
                    "tag": "low_coverage",
                    "avoid_setting": "unguarded_smoothing",
                },
            )
            loaded = load_caution_lessons(pool_dir)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["tag"], "low_coverage")

        # Verify real configs/learned_profiles.yaml surfaces caution_lessons and enables detail guard
        merged, info = apply_learned_surface_profile(load_config(), prompt="storage box", sample_name="box_67")
        self.assertTrue(info.get("loaded"))
        self.assertGreaterEqual(len(info.get("caution_lessons", [])), 1)
        self.assertTrue(merged["mesh_refine"]["detail_preservation_guard"]["enable"])
        self.assertTrue(merged["mesh_refine"]["planar_restoration"]["enable"])
        self.assertTrue(merged["mesh_refine"]["seam_artifact_suppression"]["enable"])

    def test_seam_artifact_classifier_and_selective_suppression(self) -> None:
        from nckh_2.backends.smoothing import (
            lock_and_ground_flat_base,
            suppress_misaligned_seam_artifacts,
        )

        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.8).subdivide_midpoint(4)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        rng = np.random.default_rng(29)

        # 1. Continuous high-confidence structural groove running all across the top face
        struct_groove = (v[:, 2] > 0.79) & (np.abs(v[:, 0] - 0.65) < 0.07)
        v[struct_groove, 2] -= 0.08

        # 2. Localized low-confidence misaligned seam crust/scar on the right half of top face
        scar_patch = (v[:, 2] > 0.79) & (v[:, 0] > 1.25) & (v[:, 0] < 1.75) & (v[:, 1] > 0.20) & (v[:, 1] < 0.80)
        v[scar_patch, 2] += rng.uniform(-0.035, 0.035, size=int(np.sum(scar_patch)))

        box.vertices = o3d.utility.Vector3dVector(v)
        box.compute_triangle_normals()
        box.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(box, align_z0=True)
        v_conf = np.where(scar_patch, 0.22, 0.90)

        out, stats = suppress_misaligned_seam_artifacts(
            grounded,
            vertex_confidence=v_conf,
            low_conf_threshold=0.58,
            structural_conf_threshold=0.62,
            envelope_rings=8,
            envelope_pull=0.75,
            taubin_iters=12,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(stats["applied"])
        cls = stats["classification"]
        self.assertGreater(cls["misaligned_seam_artifacts_count"], 10)
        self.assertGreater(cls["structural_details_count"], 10)
        # Artifact roughness & off-envelope deviation must drop significantly
        self.assertLess(stats["artifact_roughness_after"], stats["artifact_roughness_before"])
        self.assertLess(stats["artifact_env_dev_after"], stats["artifact_env_dev_before"])
        # Structural details and locked flat base must have literally zero displacement
        self.assertEqual(stats["structural_max_disp_frac_diag"], 0.0)
        np.testing.assert_allclose(np.asarray(out.vertices)[base_mask], base_coords, atol=1e-9)

    def test_planar_double_shell_plateau_flattened_past_3pct_cap_without_guard_rollback(self) -> None:
        from nckh_2.backends.smoothing import (
            classify_seam_artifacts_vs_structural_details,
            lock_and_ground_flat_base,
            restore_planar_faces_confidence_aware,
        )
        from nckh_2.evaluation.mesh_audit import evaluate_detail_preservation_guard

        # Subdivided box with a deep (>6% diag) low-confidence MVS double-shell plateau on front -Y wall
        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.8).subdivide_midpoint(4)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        diag = float(np.linalg.norm(v.max(0) - v.min(0)))
        plateau = (v[:, 1] < 0.01) & (v[:, 2] > 0.35) & (v[:, 2] < 0.74) & (v[:, 0] > 0.25) & (v[:, 0] < 1.35)
        v[plateau, 1] += 0.16  # 6.7% diag inward dent (exceeds 3.2% normal cap!)
        box.vertices = o3d.utility.Vector3dVector(v)
        box.compute_triangle_normals()
        box.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(box, align_z0=True)
        v_conf = np.where(plateau, 0.25, 0.90)
        labels, _, _, cls_rep = classify_seam_artifacts_vs_structural_details(
            grounded,
            vertex_confidence=v_conf,
            lock_flat_base_mask=base_mask,
            use_principal_planes=True,
        )
        art_m = labels == 2
        str_m = labels == 1
        self.assertGreater(int(np.sum(art_m & plateau)), int(0.7 * np.sum(plateau)))

        restored, r_stats = restore_planar_faces_confidence_aware(
            grounded,
            vertex_confidence=v_conf,
            lock_flat_base_mask=base_mask,
            artifact_mask=art_m,
            structural_mask=str_m,
            artifact_max_dev_frac=0.16,
            artifact_max_disp_frac=0.12,
            artifact_strength=0.90,
        )
        self.assertTrue(r_stats["applied"])
        self.assertGreater(r_stats["artifact_vertices_flattened"], 10)
        # The 6.7% diag double-shell plateau must be pulled noticeably back toward Y = 0
        mean_y_after = float(np.mean(np.asarray(restored.vertices)[plateau, 1]))
        self.assertLess(mean_y_after, 0.11)
        # Detail guard excluding artifact_mask must PASS without rolling back the plateau repair
        guard = evaluate_detail_preservation_guard(
            grounded,
            restored,
            vertex_confidence=v_conf,
            exclude_artifact_mask=art_m,
            structural_mask=str_m,
        )
        self.assertTrue(guard["passed"])
        np.testing.assert_allclose(np.asarray(restored.vertices)[base_mask], base_coords, atol=1e-9)

    def test_pointcloud_anti_spike_normal_unification_and_outlier_filter(self) -> None:
        from nckh_2.backends.geometry import clean_pointcloud_anti_spike_and_voids
        from nckh_2.evaluation.mesh_audit import diagnose_pointcloud_to_mesh_artifacts

        # Create a clean planar patch of points + stray hanging outliers + 15% flipped normals
        gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 20), np.linspace(0.0, 1.0, 20))
        pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        norms = np.tile(np.array([0.0, 0.0, 1.0]), (len(pts), 1))
        # Flip 40 scattered interior normals downward (simulating MVS divergent normal spikes)
        rng_n = np.random.default_rng(11)
        flip_idx = rng_n.choice(len(pts), size=40, replace=False)
        norms[flip_idx] = np.array([0.0, 0.0, -1.0])
        # Append 10 far hanging outlier specks below the patch
        outliers = np.column_stack([np.linspace(0.1, 0.9, 10), np.full(10, 0.5), np.full(10, -0.8)])
        pts_all = np.vstack([pts, outliers])
        norms_all = np.vstack([norms, np.tile(np.array([0.0, 0.0, 1.0]), (10, 1))])

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts_all)
        pc.normals = o3d.utility.Vector3dVector(norms_all)

        cleaned, stats = clean_pointcloud_anti_spike_and_voids(pc, sor_nb=16, sor_std_ratio=1.8, normal_k=12)
        self.assertTrue(stats["applied"])
        self.assertGreaterEqual(stats["sor_outliers_removed"], 8)
        self.assertLess(stats["bad_normal_gt_thr_after_pct"], stats["bad_normal_gt_thr_before_pct"] * 0.25)

        # Also verify pointcloud-to-mesh diagnostic helper runs cleanly
        box = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 0.2).subdivide_midpoint(2)
        diag_rep = diagnose_pointcloud_to_mesh_artifacts(cleaned, box)
        self.assertTrue(diag_rep["evaluated"])
        self.assertIn("pc_bad_normal_gt45deg_pct", diag_rep)

    def test_blend_occluded_reference_mesh_safely_preserves_high_conf_and_rolls_back_mismatch(self) -> None:
        from nckh_2.backends.geometry import (
            blend_occluded_reference_mesh_safely,
            discover_external_reference_mesh,
        )

        # Target box with an occluded dented +X side (low confidence) and clean -X side (high confidence)
        ref_box = o3d.geometry.TriangleMesh.create_box(1.2, 0.8, 0.6).subdivide_midpoint(3)
        target = o3d.geometry.TriangleMesh(ref_box)
        vt = np.asarray(target.vertices, dtype=np.float64).copy()
        occluded_m = (vt[:, 0] > 1.19) & (vt[:, 1] > 0.15) & (vt[:, 1] < 0.65) & (vt[:, 2] > 0.10) & (vt[:, 2] < 0.50)
        vt[occluded_m, 0] -= 0.05  # inward occluded dent
        target.vertices = o3d.utility.Vector3dVector(vt)
        target.compute_triangle_normals()
        target.compute_vertex_normals()

        v_conf = np.where(occluded_m, 0.15, 0.90)
        hi_conf_m = v_conf >= 0.45
        blended, b_stats = blend_occluded_reference_mesh_safely(
            target,
            ref_box,
            vertex_confidence=v_conf,
            low_conf_threshold=0.45,
            max_blend_strength=0.70,
        )
        self.assertTrue(b_stats["applied"])
        self.assertFalse(b_stats["rolled_back"])
        # High-confidence vertices must have literally zero displacement
        np.testing.assert_allclose(np.asarray(blended.vertices)[hi_conf_m], vt[hi_conf_m], atol=1e-9)
        # Occluded +X dent must move closer to X = 1.2
        self.assertGreater(float(np.mean(np.asarray(blended.vertices)[occluded_m, 0])), float(np.mean(vt[occluded_m, 0])))

        # Wildly mismatched proportion reference (thin stick) must be rejected & rolled back
        bad_ref = o3d.geometry.TriangleMesh.create_box(5.0, 0.2, 0.2).subdivide_midpoint(2)
        _, bad_stats = blend_occluded_reference_mesh_safely(target, bad_ref, vertex_confidence=v_conf)
        self.assertFalse(bad_stats["applied"])
        self.assertTrue(bad_stats["rolled_back"])

        # Verify discover_external_reference_mesh finds .glb/.obj in sample/reference/
        with tempfile.TemporaryDirectory() as tmp:
            s_dir = Path(tmp) / "sample_x"
            ref_d = s_dir / "reference"
            ref_d.mkdir(parents=True)
            glb_f = ref_d / "occluded_ref.glb"
            glb_f.write_bytes(b"glTF")
            found = discover_external_reference_mesh(s_dir, None)
            self.assertEqual(found, glb_f)

    def test_solid_cavity_sealing_and_density_biased_cylinder_pit_fairing(self) -> None:
        from nckh_2.backends.smoothing import (
            fair_axisymmetric_cylinder_and_nozzle,
            lock_and_ground_flat_base,
        )

        # 1. Closed outer sphere containing an inverted inner cavity shell -> filled solid when fill_internal_cavities=True
        outer = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=16)
        inner = o3d.geometry.TriangleMesh.create_sphere(radius=0.35, resolution=12)
        f_in = np.asarray(inner.triangles, dtype=np.int32)[:, [0, 2, 1]]
        inner.triangles = o3d.utility.Vector3iVector(f_in)
        hollow_solid = _combine_meshes(outer, inner)

        sealed, s_stats = seal_micro_pinholes_preserve_through_holes(
            hollow_solid, voxel_res=64, close_vox=2, fill_internal_cavities=True
        )
        self.assertTrue(s_stats["applied"])
        self.assertGreater(s_stats.get("internal_cavity_voxels_filled", 0), 20)
        self.assertTrue(is_mesh_watertight(sealed))
        self.assertEqual(compute_mesh_diagnostics(sealed).num_components, 1)

        # 2. Cylinder with steep horizontal pit gash + heavy vertex density on -Y side (simulating jar_36)
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.30, height=1.20, resolution=48, split=28)
        cyl.translate([0.0, 0.0, 0.60])
        v = np.asarray(cyl.vertices, dtype=np.float64).copy()
        pit = (v[:, 1] < -0.18) & (np.abs(v[:, 0]) < 0.14) & (v[:, 2] > 0.35) & (v[:, 2] < 0.65)
        v[pit, 1] += 0.065  # deep inward pit with steep horizontal top/bottom lips
        cyl.vertices = o3d.utility.Vector3dVector(v)
        cyl.compute_triangle_normals()
        cyl.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(cyl, align_z0=True)
        faired, c_stats = fair_axisymmetric_cylinder_and_nozzle(
            grounded,
            min_circularity_ratio=0.70,
            body_radial_strength=0.92,
            max_radial_disp_frac=0.085,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(c_stats["applied"])
        self.assertGreaterEqual(c_stats["circularity_ratio"], 0.85)
        self.assertLess(c_stats["body_radial_rmse_after"], c_stats["body_radial_rmse_before"] * 0.35)
        np.testing.assert_allclose(np.asarray(faired.vertices)[base_mask], base_coords, atol=1e-9)

    def test_planar_restoration_flattens_steep_interior_cliffs_and_skips_unobserved_side(self) -> None:
        from nckh_2.backends.smoothing import (
            classify_seam_artifacts_vs_structural_details,
            lock_and_ground_flat_base,
            restore_planar_faces_confidence_aware,
        )

        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 1.0).subdivide_midpoint(4)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        # Steep interior blob on front -Y wall (y ~ 0) AND dent on unobserved right +X wall (x ~ 2.0)
        blob_front = (v[:, 1] < 0.01) & (v[:, 0] > 0.45) & (v[:, 0] < 1.55) & (v[:, 2] > 0.25) & (v[:, 2] < 0.78)
        v[blob_front, 1] += 0.11  # steep cliff wall inside front face
        unobs_right = (v[:, 0] > 1.99) & (v[:, 1] > 0.20) & (v[:, 1] < 0.80) & (v[:, 2] > 0.20) & (v[:, 2] < 0.80)
        v[unobs_right, 0] -= 0.04
        box.vertices = o3d.utility.Vector3dVector(v)
        box.compute_triangle_normals()
        box.compute_vertex_normals()

        grounded, base_mask, _, _ = lock_and_ground_flat_base(box, align_z0=True)
        vg = np.asarray(grounded.vertices, dtype=np.float64)
        # Front wall has clean confident perimeter anchors (0.90) + low-conf interior blob (0.25);
        # entire +X wall has low confidence (0.35 < 0.55) simulating a 248-deg missing orbit gap.
        v_conf = np.full(len(vg), 0.90, dtype=np.float64)
        v_conf[blob_front] = 0.25
        v_conf[vg[:, 0] > 1.85] = 0.35

        labels, _, _, _ = classify_seam_artifacts_vs_structural_details(
            grounded,
            vertex_confidence=v_conf,
            lock_flat_base_mask=base_mask,
            use_principal_planes=True,
        )
        restored, stats = restore_planar_faces_confidence_aware(
            grounded,
            vertex_confidence=v_conf,
            lock_flat_base_mask=base_mask,
            artifact_mask=(labels == 2),
            structural_mask=(labels == 1),
            artifact_max_dev_frac=0.15,
            artifact_max_disp_frac=0.085,
            artifact_strength=0.90,
        )
        self.assertTrue(stats["applied"])
        restored_sides = {p["side"] for p in stats["planes_restored"]}
        self.assertIn("front_-Y", restored_sides)
        self.assertNotIn("right_+X", restored_sides)
        # Steep interior front cliff must flatten substantially toward Y = 0
        vr = np.asarray(restored.vertices, dtype=np.float64)
        self.assertLess(float(np.mean(vr[blob_front, 1])), 0.06)

    def test_remesh_ignores_dummy_single_material_and_engine_enforces_z0_degen0(self) -> None:
        from nckh_2.backends.remesh import isotropic_remesh
        from nckh_2.evaluation.mesh_audit import audit_mesh

        box = o3d.geometry.TriangleMesh.create_box(1.4, 1.0, 0.8).subdivide_midpoint(2)
        box.translate([0.0, 0.0, -0.012])
        n_t = len(box.triangles)
        # Dummy uniform [0]*n_t material IDs assigned by Open3D OBJ loader (no UVs, no textures)
        box.triangle_material_ids = o3d.utility.IntVector([0] * n_t)
        box.compute_vertex_normals()

        remeshed, r_stats = isotropic_remesh(box, target_edge_frac=0.08, iterations=2, preserve_uvs=True)
        self.assertTrue(r_stats.applied)

        # Multi-material mesh ([0..0, 1..1]) must still be protected when preserve_uvs=True
        multi_mat = o3d.geometry.TriangleMesh(box)
        multi_mat.triangle_material_ids = o3d.utility.IntVector([0] * (n_t // 2) + [1] * (n_t - n_t // 2))
        _, mm_stats = isotropic_remesh(multi_mat, target_edge_frac=0.08, iterations=2, preserve_uvs=True)
        self.assertFalse(mm_stats.applied)
        self.assertEqual(mm_stats.reason, "skipped_to_preserve_materials")

        # Engine must guarantee exact z_min == 0.0 and degenerate_triangles == 0 when base_lock.align_z0=True
        refined, _ = refine_mesh_with_report(
            box,
            r_cfg={
                "base_lock": {"enable": True, "align_z0": True},
                "remesh": {"enable": True, "target_edge_frac": 0.08, "iterations": 2},
                "smoothing": {"mode": "taubin", "batch_iters": 2, "max_batches": 2, "max_drift_frac": 0.01},
                "audit": {"enable_report": False, "render_visuals": False},
            },
        )
        aud = audit_mesh(refined, stage_label="check_z0_degen")
        self.assertTrue(aud.is_watertight)
        self.assertEqual(aud.non_manifold_edges, 0)
        self.assertEqual(aud.degenerate_triangles, 0)
        self.assertAlmostEqual(float(np.asarray(refined.vertices)[:, 2].min()), 0.0, places=7)

    def test_jar_upper_shoulder_z_top_leveling_fills_nozzle_collar_craters(self) -> None:
        from nckh_2.backends.smoothing import (
            fair_axisymmetric_cylinder_and_nozzle,
            lock_and_ground_flat_base,
        )

        # Cylinder with top shoulder ring (z = 1.20) + sunken collar pit on one side
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.30, height=1.20, resolution=24, split=12)
        cyl.translate([0.0, 0.0, 0.60])
        cyl = cyl.subdivide_midpoint(3)
        v = np.asarray(cyl.vertices, dtype=np.float64).copy()
        r = np.hypot(v[:, 0], v[:, 1])
        # Raise central nozzle tip (r < 0.10) to z = 1.35 and punch sunken pit on shoulder (r in [0.12, 0.24], y > 0)
        nozzle_top = (v[:, 2] > 1.18) & (r < 0.10)
        v[nozzle_top, 2] += 0.15
        collar_pit = (v[:, 2] > 1.15) & (r >= 0.12) & (r <= 0.24) & (v[:, 1] > 0.05)
        v[collar_pit, 2] -= 0.06
        cyl.vertices = o3d.utility.Vector3dVector(v)
        cyl.compute_triangle_normals()
        cyl.compute_vertex_normals()

        z_pit_before = float(np.mean(v[collar_pit, 2]))
        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(cyl, align_z0=True)
        faired, stats = fair_axisymmetric_cylinder_and_nozzle(
            grounded,
            min_circularity_ratio=0.70,
            lock_flat_base_mask=base_mask,
        )
        self.assertTrue(stats["applied"])
        self.assertGreater(stats.get("top_shoulder_pits_repaired", 0), 0)
        vf = np.asarray(faired.vertices, dtype=np.float64)
        # Sunken collar pit must be lifted noticeably toward the surrounding shoulder height
        self.assertGreater(float(np.mean(vf[collar_pit, 2])), z_pit_before + 0.015)
        np.testing.assert_allclose(vf[base_mask], base_coords, atol=1e-9)

    def test_planar_box_symmetry_support_repairs_dented_opposite_wall(self) -> None:
        from nckh_2.backends.smoothing import (
            apply_planar_box_symmetry_support,
            lock_and_ground_flat_base,
        )

        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.8).subdivide_midpoint(4)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        # Deeply dent low-confidence right +X wall while keeping left -X wall clean & high-confidence
        dent_r = (v[:, 0] > 1.99) & (v[:, 1] > 0.15) & (v[:, 1] < 0.85) & (v[:, 2] > 0.15) & (v[:, 2] < 0.68)
        v[dent_r, 0] -= 0.12
        box.vertices = o3d.utility.Vector3dVector(v)
        box.compute_triangle_normals()
        box.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(box, align_z0=True)
        vg = np.asarray(grounded.vertices, dtype=np.float64)
        v_conf = np.where(dent_r, 0.25, 0.90)

        repaired, stats = apply_planar_box_symmetry_support(
            grounded,
            vertex_confidence=v_conf,
            artifact_mask=dent_r,
            lock_flat_base_mask=base_mask,
            blend_strength=0.75,
        )
        self.assertTrue(stats["applied"])
        self.assertGreater(stats["symmetry_repaired_vertices"], 15)
        self.assertLessEqual(stats["bbox_dev_pct"], 4.0)
        vr = np.asarray(repaired.vertices, dtype=np.float64)
        # Dented +X wall must move outward back toward X = 2.0 using clean -X donor
        self.assertGreater(float(np.mean(vr[dent_r, 0])), float(np.mean(vg[dent_r, 0])) + 0.04)
        np.testing.assert_allclose(vr[base_mask], base_coords, atol=1e-9)

    def test_glossy_curved_profile_preserves_mouse_point_density(self) -> None:
        cfg_m = load_config(apply_learned=True, prompt="white mouse", sample_name="mouse_36")
        me = cfg_m["mesh_export"]
        self.assertGreaterEqual(float(me.get("stat_ratio", 0.0)), 2.0)
        self.assertGreaterEqual(float(me.get("stat_ratio_min", 0.0)), 1.8)
        self.assertGreaterEqual(float(me.get("mls_outlier_sigma", 0.0)), 3.5)
        self.assertGreaterEqual(float(me.get("anti_spike_preserve_min_ratio", 0.0)), 0.90)
        self.assertLessEqual(float(me.get("solid_base_max_skirt_frac", 1.0)), 0.20)

    def test_jar_nozzle_collar_concentric_radial_clamp_trims_flaring_spikes(self) -> None:
        from nckh_2.backends.smoothing import (
            fair_axisymmetric_cylinder_and_nozzle,
            lock_and_ground_flat_base,
        )

        # Synthetic bottle: cylindrical body (z in [0, 0.95], R=0.30) + narrower nozzle (z in [0.95, 1.25], R=0.12)
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.30, height=1.25, resolution=32, split=30)
        cyl.translate([0.0, 0.0, 0.625])
        v = np.asarray(cyl.vertices, dtype=np.float64).copy()
        r = np.hypot(v[:, 0], v[:, 1])
        ang = np.arctan2(v[:, 1], v[:, 0])
        # Narrow the upper nozzle band (z > 0.96) to R=0.14, then add outward star-petal spikes on 3 sectors
        noz = (v[:, 2] > 0.96) & (r > 0.02)
        scale_noz = np.where(noz, 0.14 / np.maximum(r, 1.0e-6), 1.0)
        v[:, 0] *= scale_noz
        v[:, 1] *= scale_noz
        r2 = np.hypot(v[:, 0], v[:, 1])
        flare = noz & (v[:, 2] < 1.18) & ((np.abs(ang) < 0.22) | (np.abs(ang - 2.1) < 0.22))
        v[flare, 0] *= 1.55
        v[flare, 1] *= 1.55
        cyl.vertices = o3d.utility.Vector3dVector(v)
        cyl.compute_triangle_normals()
        cyl.compute_vertex_normals()

        r_flare_before = float(np.mean(np.hypot(v[flare, 0], v[flare, 1])))
        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(cyl, align_z0=True)
        faired, stats = fair_axisymmetric_cylinder_and_nozzle(
            grounded,
            min_circularity_ratio=0.70,
            lock_flat_base_mask=base_mask,
            nozzle_collar_radial_clamp=True,
        )
        self.assertTrue(stats["applied"])
        self.assertGreater(stats.get("nozzle_collar_flares_trimmed", 0), 0)
        vf = np.asarray(faired.vertices, dtype=np.float64)
        r_flare_after = float(np.mean(np.hypot(vf[flare, 0], vf[flare, 1])))
        self.assertLess(r_flare_after, r_flare_before - 0.03)
        np.testing.assert_allclose(vf[base_mask], base_coords, atol=1e-9)

    def test_mouse_low_profile_canonical_leveling_and_snug_base_no_pedestal(self) -> None:
        from nckh_2.pipeline.mesh_export import (
            _establish_canonical_frame,
            _inject_solid_base_boundary_condition,
        )

        # Create a flat-bottomed dome (mouse proportions: 1.1 x 0.6 x 0.35), tilted 24 deg around Y
        rng = np.random.default_rng(42)
        u = rng.uniform(-0.55, 0.55, 2500)
        w = rng.uniform(-0.30, 0.30, 2500)
        inside = (u / 0.55) ** 2 + (w / 0.30) ** 2 <= 1.0
        u, w = u[inside], w[inside]
        h = 0.35 * np.sqrt(np.maximum(0.0, 1.0 - (u / 0.55) ** 2 - (w / 0.30) ** 2))
        pts_flat = np.column_stack([u, w, h])
        # Tilt by 24 deg around Y
        th = np.radians(24.0)
        R_tilt = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
        pts_tilted = pts_flat @ R_tilt.T
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_tilted))
        pc.estimate_normals()

        pc_can, _, info = _establish_canonical_frame(
            pc,
            support_plane=None,
            cam_centers=np.array([[0.0, 0.0, 3.0]]),
            cam_up_axis=np.array([0.0, 0.0, 1.0]),
        )
        p_can = np.asarray(pc_can.points, dtype=np.float64)
        # After leveling, Z height must match the real ~0.35 dome height (not ~0.65 tilted height)
        self.assertLess(float(p_can[:, 2].max() - p_can[:, 2].min()), 0.42)
        self.assertIn("low-profile", str(info.get("source", "")))

        pc_bc, z_base = _inject_solid_base_boundary_condition(
            pc_can,
            diag=float(np.linalg.norm(p_can.max(0) - p_can.min(0))),
            e={
                "solid_base_footprint_res": 80,
                "solid_base_max_skirt_frac": 0.14,
                "solid_base_z_percentile": 2.0,
                "solid_base_erode_iters": 1,
            },
        )
        p_bc = np.asarray(pc_bc.points, dtype=np.float64)
        # Underside must stay snug near Z=0 with no thick vertical pedestal beneath the belly
        self.assertLess(float(p_bc[:, 2].max() - z_base), 0.44)

    def test_multiview_coverage_gate_isolates_gap_over_180_deg(self) -> None:
        from nckh_2.pipeline.mesh_export import check_multiview_coverage_gate

        g_bad = check_multiview_coverage_gate(248.0, max_allowed_gap_deg=180.0)
        self.assertFalse(g_bad["passed"])
        self.assertTrue(g_bad["isolated"])
        self.assertEqual(g_bad["status"], "insufficient_multiview_coverage")

        g_ok = check_multiview_coverage_gate(62.5, max_allowed_gap_deg=180.0)
        self.assertTrue(g_ok["passed"])
        self.assertFalse(g_ok["isolated"])
        self.assertEqual(g_ok["status"], "passed")

    def test_pre_poisson_normal_rectification_flips_coherent_inverted_endcap(self) -> None:
        from nckh_2.pipeline.mesh_export import _rectify_pre_poisson_normals

        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=24)
        v = np.asarray(mesh.vertices, dtype=np.float64).copy()
        v[:, 0] *= 2.0  # elongated mouse-like ellipsoid
        v[:, 2] += 0.5
        mesh.vertices = o3d.utility.Vector3dVector(v)
        mesh.compute_vertex_normals()
        n = np.asarray(mesh.vertex_normals, dtype=np.float64).copy()
        # Coherently invert the entire +X endcap (x > 0.72)
        endcap = v[:, 0] > 0.72
        n[endcap] = -n[endcap]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v))
        pc.normals = o3d.utility.Vector3dVector(n)

        pc_fixed = _rectify_pre_poisson_normals(pc, diag=2.2, has_through_holes=False)
        nf = np.asarray(pc_fixed.normals, dtype=np.float64)
        # After rectification, >= 95% of +X endcap normals must point outward (+X)
        self.assertGreater(float(np.mean(nf[endcap, 0] > 0.0)), 0.95)

    def test_pre_smooth_trim_lumps_and_pits_preserves_structural_and_base(self) -> None:
        from nckh_2.backends.smoothing import (
            lock_and_ground_flat_base,
            pre_smooth_trim_lumps_and_pits,
        )

        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=24).subdivide_midpoint(1)
        v = np.asarray(sphere.vertices, dtype=np.float64).copy()
        # Flatten bottom (z < -0.25) to simulate flat-bottomed dome
        v[:, 2] = np.maximum(v[:, 2], -0.25)
        v[:, 2] += 0.25
        # Add a protruding lump at +Y and a sunken pit at -Y
        lump = (v[:, 2] > 0.40) & (v[:, 1] > 0.15) & (np.abs(v[:, 0]) < 0.12)
        pit = (v[:, 2] > 0.40) & (v[:, 1] < -0.15) & (np.abs(v[:, 0]) < 0.12)
        v[lump, 2] += 0.06
        v[pit, 2] -= 0.06
        sphere.vertices = o3d.utility.Vector3dVector(v)
        sphere.compute_triangle_normals()
        sphere.compute_vertex_normals()

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(sphere, align_z0=True)
        vg = np.asarray(grounded.vertices, dtype=np.float64)
        z_lump_b = float(np.mean(vg[lump, 2]))
        z_pit_b = float(np.mean(vg[pit, 2]))

        trimmed, stats = pre_smooth_trim_lumps_and_pits(
            grounded,
            lock_flat_base_mask=base_mask,
            silhouette_trim_enable=False,
        )
        self.assertTrue(stats["applied"])
        self.assertGreater(stats["lumps_trimmed"], 0)
        self.assertGreater(stats["pits_filled"], 0)
        vt = np.asarray(trimmed.vertices, dtype=np.float64)
        self.assertLess(float(np.mean(vt[lump, 2])), z_lump_b - 0.005)
        self.assertGreater(float(np.mean(vt[pit, 2])), z_pit_b + 0.005)
        np.testing.assert_allclose(vt[base_mask], base_coords, atol=1e-9)

    def test_auto_symmetry_discovery_detects_box_and_skips_asymmetric(self) -> None:
        from nckh_2.pipeline.mesh_export import discover_object_symmetries

        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.8)
        pts_box = np.asarray(box.sample_points_uniformly(4000).points, dtype=np.float64)
        diag_b = float(np.linalg.norm(pts_box.max(0) - pts_box.min(0)))
        res_b = discover_object_symmetries(pts_box, diag=diag_b, min_overlap=0.82)
        self.assertIn(0, res_b["verified_mirrors"])
        self.assertIn(1, res_b["verified_mirrors"])

        # Asymmetric L-shape: add a large side block on +X/+Y corner only
        b1 = o3d.geometry.TriangleMesh.create_box(2.0, 0.6, 0.8)
        b2 = o3d.geometry.TriangleMesh.create_box(0.6, 1.4, 0.8)
        b2.translate([1.4, 0.6, 0.0])
        pts_asym = np.vstack([
            np.asarray(b1.sample_points_uniformly(2000).points, dtype=np.float64),
            np.asarray(b2.sample_points_uniformly(2000).points, dtype=np.float64),
        ])
        diag_a = float(np.linalg.norm(pts_asym.max(0) - pts_asym.min(0)))
        res_a = discover_object_symmetries(pts_asym, diag=diag_a, min_overlap=0.82)
        self.assertEqual(res_a["verified_mirrors"], [])

    def test_planar_intersection_edge_sharpening_straightens_ragged_box_rim(self) -> None:
        from nckh_2.backends.features import classify_surface_curvature_zones
        from nckh_2.backends.smoothing import (
            lock_and_ground_flat_base,
            sharpen_planar_intersection_edges,
        )

        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.8).subdivide_midpoint(3)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        rng = np.random.default_rng(7)
        top_rim = (v[:, 2] > 0.76) & ((v[:, 0] < 0.04) | (v[:, 0] > 1.96))
        v[top_rim, 2] += rng.uniform(-0.035, 0.035, int(np.sum(top_rim)))
        box.vertices = o3d.utility.Vector3dVector(v)
        box.compute_triangle_normals()
        box.compute_vertex_normals()

        _, curv_stats = classify_surface_curvature_zones(box)
        self.assertGreater(curv_stats["planar_pct"], 30.0)

        grounded, base_mask, base_coords, _ = lock_and_ground_flat_base(box, align_z0=True)
        vg = np.asarray(grounded.vertices, dtype=np.float64)
        rim_std_before = float(np.std(vg[top_rim, 2]))
        sharp, stats = sharpen_planar_intersection_edges(grounded, lock_flat_base_mask=base_mask)
        self.assertTrue(stats["applied"])
        self.assertGreaterEqual(stats["edges_sharpened"], 4)
        self.assertLessEqual(stats["bbox_dev_pct"], 2.5)
        vs = np.asarray(sharp.vertices, dtype=np.float64)
        self.assertLess(float(np.std(vs[top_rim, 2])), rim_std_before)
        np.testing.assert_allclose(vs[base_mask], base_coords, atol=1e-9)

    def test_specular_glare_mask_flags_saturated_highlights(self) -> None:
        from nckh_2.backends.depth_fusion import detect_specular_glare_mask

        img = np.full((64, 64, 3), (40, 120, 200), dtype=np.uint8)  # saturated colored background
        img[20:32, 20:32] = (252, 250, 255)  # overexposed white glare patch
        fg = np.ones((64, 64), dtype=bool)
        glare = detect_specular_glare_mask(img, obj_mask=fg, v_thresh=240, s_thresh=22, dilate_px=0)
        self.assertTrue(bool(np.all(glare[20:32, 20:32])))
        self.assertFalse(bool(np.any(glare[:10, :10])))

    def test_viewing_sphere_feedback_reports_missing_azimuth_elevation(self) -> None:
        import types
        from nckh_2.pipeline.mesh_export import compute_viewing_sphere_coverage

        # Partial 90-deg arc at single elevation -> max gap ~270 deg > 180 deg -> isolated
        recs = []
        for ang in np.linspace(0.0, 90.0, 12):
            rad = np.radians(ang)
            c = np.array([2.0 * np.cos(rad), 2.0 * np.sin(rad), 0.3], dtype=np.float64)
            recs.append(types.SimpleNamespace(center=c, up=np.array([0.0, 0.0, 1.0]), view_dir=-(c / np.linalg.norm(c)), R=np.eye(3)))
        cov = compute_viewing_sphere_coverage(recs, max_allowed_gap_deg=180.0)
        self.assertFalse(cov["passed"])
        self.assertTrue(cov["isolated"])
        self.assertGreater(cov["max_angular_gap_deg"], 200.0)
        self.assertGreater(len(cov["missing_sectors"]), 5)

    def test_6view_visual_metric_gate_outputs_png_and_displacement(self) -> None:
        from nckh_2.evaluation.mesh_audit import render_6view_before_after_sheet

        m0 = o3d.geometry.TriangleMesh.create_box(1.0, 0.8, 0.6).subdivide_midpoint(1)
        m1 = o3d.geometry.TriangleMesh(m0)
        v1 = np.asarray(m1.vertices, dtype=np.float64).copy()
        v1[v1[:, 2] > 0.55, 2] += 0.04
        m1.vertices = o3d.utility.Vector3dVector(v1)
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "sheet.png"
            res = render_6view_before_after_sheet(m0, m1, out_png, title="Unit Test Sheet")
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 5000)
            self.assertGreater(res["max_disp_pct_diag"], 2.0)


if __name__ == "__main__":
    unittest.main()
