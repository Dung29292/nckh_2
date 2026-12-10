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

        box = o3d.geometry.TriangleMesh.create_box(2.0, 1.0, 0.8).subdivide_midpoint(3)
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
        self.assertLess(front_entry[0]["planar_rmse_after"], front_entry[0]["planar_rmse_before"] * 0.65)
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


if __name__ == "__main__":
    unittest.main()
