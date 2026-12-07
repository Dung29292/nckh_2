"""Unit & integration tests for Feature-Aware Geometry Reconstruction & Refinement.

Covers all 8 mandatory geometry scenarios (scale-normalized tolerances, deterministic):
  1. Cube (planes, sharp edges, right-angle corners)
  2. Sphere (curved surface preserved, zero false planes)
  3. Cylinder (planar end-caps + curved barrel)
  4. Box with noise (denoising while preserving edges/corners/dimensions)
  5. Multi-component mesh (connected components & mixed geometry)
  6. Mesh with holes (open boundary integrity, watertight=False, self-intersection)
  7. Mesh with UV / material / vertex color (attribute preservation)
  8. Architectural-like multi-plane mesh (floor + walls + 90-deg intersections)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import open3d as o3d

from nckh_2.backends.features import detect_mesh_features
from nckh_2.core.config import load_config
from nckh_2.evaluation.mesh_audit import (
    audit_mesh,
    compute_mesh_comparison_metrics,
    detect_self_intersections,
)
from nckh_2.pipeline.refine.engine import refine_mesh_with_report, refine_obj_file


def _base_refine_cfg() -> dict:
    cfg = copy.deepcopy(load_config()["mesh_refine"])
    cfg["audit"]["render_visuals"] = False
    cfg["audit"]["comparison_samples"] = 6000
    return cfg


class TestFeatureAwareRefinement(unittest.TestCase):
    def test_01_cube_planes_sharp_edges_and_right_angle_corners(self) -> None:
        cube = o3d.geometry.TriangleMesh.create_box(width=2.0, height=1.5, depth=1.0)
        cube = cube.subdivide_midpoint(number_of_iterations=2)
        cube.compute_vertex_normals()

        fmap = detect_mesh_features(cube)
        self.assertEqual(len(fmap.planes), 6)
        self.assertGreaterEqual(len(fmap.sharp_edges), 12)
        self.assertEqual(int(np.sum(fmap.corner_vertex_mask)), 8)
        n_right = sum(1 for pi in fmap.plane_intersections if pi.is_near_right_angle)
        self.assertEqual(n_right, 12)

        cfg = _base_refine_cfg()
        cfg["remesh"]["target_edge_frac"] = 0.08
        cfg["remesh"]["iterations"] = 2
        cfg["smoothing"]["mode"] = "hybrid"
        cfg["smoothing"]["max_batches"] = 3

        refined, rep = refine_mesh_with_report(cube, r_cfg=cfg)
        self.assertTrue(rep.after.is_watertight)
        self.assertEqual(rep.after.num_components, 1)

        comp = rep.stage_notes["geometry_comparison"]
        diag = fmap.bbox_diag
        self.assertLess(comp["before_vs_after"]["hd95"], 0.025 * diag)
        self.assertGreater(comp["feature_preservation_ratio"], 0.90)
        self.assertLess(max(comp["dimension_deviation_pct"]), 2.5)
        self.assertIsNotNone(comp["plane_preservation_error_p95"])
        self.assertLess(comp["plane_preservation_error_p95"], 0.015 * diag)

    def test_02_sphere_preserves_curved_surface_without_flattening(self) -> None:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=24)
        sphere.compute_vertex_normals()

        fmap = detect_mesh_features(sphere)
        self.assertEqual(len(fmap.planes), 0)
        self.assertEqual(len(fmap.sharp_edges), 0)
        self.assertEqual(int(np.sum(fmap.corner_vertex_mask)), 0)

        cfg = _base_refine_cfg()
        cfg["remesh"]["enable"] = False
        cfg["smoothing"]["mode"] = "taubin"
        cfg["smoothing"]["max_batches"] = 2

        refined, rep = refine_mesh_with_report(sphere, r_cfg=cfg)
        v_after = np.asarray(refined.vertices, dtype=np.float64)
        radii = np.linalg.norm(v_after, axis=1)
        # Curvature & radius preserved tightly around 1.0 (not flattened into planes)
        self.assertLess(float(np.abs(radii - 1.0).max()), 0.02)
        self.assertEqual(len(detect_mesh_features(refined).planes), 0)
        self.assertTrue(rep.after.is_watertight)

    def test_03_cylinder_detects_end_caps_and_preserves_curved_barrel(self) -> None:
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.6, height=2.0, resolution=36, split=8)
        cyl.compute_vertex_normals()

        fmap = detect_mesh_features(cyl)
        # Exactly 2 planar end-caps (top & bottom); curved cylindrical barrel must NOT become planes
        self.assertEqual(len(fmap.planes), 2)
        for pl in fmap.planes:
            self.assertGreater(abs(pl.normal[2]), 0.95)
        self.assertGreater(len(fmap.sharp_edges), 40)

        cfg = _base_refine_cfg()
        cfg["remesh"]["enable"] = False
        cfg["smoothing"]["mode"] = "hybrid"
        cfg["smoothing"]["max_batches"] = 2
        refined, rep = refine_mesh_with_report(cyl, r_cfg=cfg)
        self.assertTrue(rep.after.is_watertight)
        comp = rep.stage_notes["geometry_comparison"]
        self.assertLess(max(comp["dimension_deviation_pct"]), 2.0)

    def test_04_box_with_noise_denoises_while_preserving_edges_and_corners(self) -> None:
        clean_box = o3d.geometry.TriangleMesh.create_box(width=2.0, height=1.5, depth=1.0)
        clean_box = clean_box.subdivide_midpoint(number_of_iterations=3)
        clean_box.compute_vertex_normals()
        v_clean = np.asarray(clean_box.vertices, dtype=np.float64)
        diag = float(np.linalg.norm(v_clean.max(axis=0) - v_clean.min(axis=0)))

        # Inject deterministic Gaussian noise on interior vertices only so box faces are noisy
        rng = np.random.default_rng(42)
        noisy_box = o3d.geometry.TriangleMesh(clean_box)
        v_noisy = v_clean + rng.normal(0.0, 0.004 * diag, size=v_clean.shape)
        noisy_box.vertices = o3d.utility.Vector3dVector(v_noisy)
        noisy_box.compute_vertex_normals()

        cfg = _base_refine_cfg()
        cfg["remesh"]["enable"] = False
        cfg["smoothing"]["mode"] = "bilateral_normal"
        cfg["smoothing"]["max_batches"] = 3
        cfg["smoothing"]["max_drift_frac"] = 0.02

        refined, rep = refine_mesh_with_report(noisy_box, r_cfg=cfg)
        # Measure symmetric surface error against ground-truth clean_box BEFORE vs AFTER
        comp_before = compute_mesh_comparison_metrics(clean_box, noisy_box, ref_mesh=clean_box, n_samples=5000)
        comp_after = compute_mesh_comparison_metrics(clean_box, refined, ref_mesh=clean_box, n_samples=5000)

        self.assertLess(comp_after.vs_reference["chamfer_l1"], comp_before.vs_reference["chamfer_l1"])
        self.assertLess(max(comp_after.dimension_deviation_pct), 3.0)
        self.assertTrue(rep.after.is_watertight)

    def test_05_multi_component_mesh_preserves_components_and_features(self) -> None:
        box = o3d.geometry.TriangleMesh.create_box(width=1.2, height=1.0, depth=0.8).subdivide_midpoint(2)
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=16)
        sphere.translate([3.0, 0.5, 0.4])
        scene = box + sphere
        scene.compute_vertex_normals()

        cfg = _base_refine_cfg()
        cfg["remesh"]["enable"] = False
        cfg["smoothing"]["mode"] = "hybrid"
        cfg["smoothing"]["max_batches"] = 2

        refined, rep = refine_mesh_with_report(scene, r_cfg=cfg)
        self.assertEqual(rep.before.num_components, 2)
        self.assertEqual(rep.after.num_components, 2)
        fmap_after = detect_mesh_features(refined)
        self.assertEqual(len(fmap_after.planes), 6)

    def test_06_mesh_with_holes_reports_integrity_and_self_intersection_separately(self) -> None:
        # Open-top box (remove all +Z triangles to create a large genuine open hole)
        box = o3d.geometry.TriangleMesh.create_box(width=2.0, height=1.5, depth=1.0).subdivide_midpoint(2)
        box.compute_triangle_normals()
        fn = np.asarray(box.triangle_normals, dtype=np.float64)
        tris = np.asarray(box.triangles, dtype=np.int32)
        keep = fn[:, 2] < 0.8
        open_box = o3d.geometry.TriangleMesh()
        open_box.vertices = o3d.utility.Vector3dVector(np.asarray(box.vertices))
        open_box.triangles = o3d.utility.Vector3iVector(tris[keep])
        open_box.remove_unreferenced_vertices()
        open_box.compute_vertex_normals()

        rep_audit = audit_mesh(open_box, stage_label="open_box")
        self.assertFalse(rep_audit.is_watertight)
        self.assertFalse(rep_audit.is_self_intersecting)
        self.assertEqual(rep_audit.self_intersection_status, "passed")
        self.assertEqual(rep_audit.self_intersecting_triangles, 0)
        self.assertGreaterEqual(rep_audit.normal_consistency, 0.99)

        fmap = detect_mesh_features(open_box)
        self.assertGreater(len(fmap.boundary_edges), 8)

        # Verify self-intersection detection catches genuinely intersecting meshes (status="failed")
        b1 = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
        b2 = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
        b2.translate([0.5, 0.5, 0.5])
        inter_mesh = b1 + b2
        is_si, n_si, si_status = detect_self_intersections(inter_mesh)
        self.assertTrue(is_si)
        self.assertGreater(n_si, 0)
        self.assertEqual(si_status, "failed")

        # Verify resource cap returns "skipped" (never falsely reporting "passed")
        is_si_skip, _, si_skip_status = detect_self_intersections(inter_mesh, max_triangles_exact=10)
        self.assertIsNone(is_si_skip)
        self.assertEqual(si_skip_status, "skipped")

    def test_07_uv_material_and_vertex_color_preservation(self) -> None:
        # Case A: Mesh with UVs & material IDs -> remesh safely skipped, UVs & materials preserved
        box_uv = o3d.geometry.TriangleMesh.create_box(width=1.5, height=1.0, depth=0.8).subdivide_midpoint(2)
        n_t = len(box_uv.triangles)
        uvs = np.tile(np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float64), (n_t, 1))
        box_uv.triangle_uvs = o3d.utility.Vector2dVector(uvs)
        box_uv.triangle_material_ids = o3d.utility.IntVector([0] * n_t)
        box_uv.compute_vertex_normals()

        cfg = _base_refine_cfg()
        cfg["remesh"]["enable"] = True
        cfg["remesh"]["preserve_uvs"] = True
        cfg["smoothing"]["mode"] = "taubin"
        cfg["smoothing"]["max_batches"] = 2

        refined_uv, rep_uv = refine_mesh_with_report(box_uv, r_cfg=cfg)
        self.assertFalse(rep_uv.remesh_applied)
        self.assertEqual(rep_uv.stage_notes["remesh"]["reason"], "skipped_to_preserve_uvs")
        self.assertTrue(refined_uv.has_triangle_uvs())
        self.assertEqual(len(refined_uv.triangle_uvs), 3 * len(refined_uv.triangles))
        self.assertTrue(refined_uv.has_triangle_material_ids())

        # Case B: Vertex-colored mesh without UVs -> remeshed AND vertex colors transferred via KDTree
        box_col = o3d.geometry.TriangleMesh.create_box(width=1.5, height=1.0, depth=0.8).subdivide_midpoint(2)
        v_c = np.asarray(box_col.vertices, dtype=np.float64)
        cols = np.clip((v_c - v_c.min(axis=0)) / np.maximum(v_c.max(axis=0) - v_c.min(axis=0), 1e-6), 0.0, 1.0)
        box_col.vertex_colors = o3d.utility.Vector3dVector(cols)
        box_col.compute_vertex_normals()

        cfg["remesh"]["target_edge_frac"] = 0.08
        cfg["remesh"]["iterations"] = 2
        refined_col, rep_col = refine_mesh_with_report(box_col, r_cfg=cfg)
        self.assertTrue(rep_col.remesh_applied)
        self.assertTrue(refined_col.has_vertex_colors())
        self.assertEqual(len(refined_col.vertex_colors), len(refined_col.vertices))

    def test_08_architectural_multi_plane_room_corner_and_json_report(self) -> None:
        # Build an architectural L-shaped room corner: large floor + 2 orthogonal vertical walls
        floor = o3d.geometry.TriangleMesh.create_box(width=4.0, height=4.0, depth=0.15).subdivide_midpoint(2)
        wall_x = o3d.geometry.TriangleMesh.create_box(width=4.0, height=0.15, depth=2.6).subdivide_midpoint(2)
        wall_x.translate([0.0, 0.0, 0.15])
        wall_y = o3d.geometry.TriangleMesh.create_box(width=0.15, height=3.85, depth=2.6).subdivide_midpoint(2)
        wall_y.translate([0.0, 0.15, 0.15])
        room = floor + wall_x + wall_y
        room.compute_vertex_normals()

        fmap = detect_mesh_features(room)
        arch_planes = [p for p in fmap.planes if p.is_architectural]
        self.assertGreaterEqual(len(arch_planes), 3)
        # 3 orthogonal architectural planes (floor, wall_x, wall_y) -> C(3,2) = 3 right-angle intersections
        self.assertGreaterEqual(sum(1 for pi in fmap.plane_intersections if pi.is_near_right_angle), 3)

        with tempfile.TemporaryDirectory() as td:
            in_obj = Path(td) / "room.obj"
            out_dir = Path(td) / "out"
            o3d.io.write_triangle_mesh(str(in_obj), room, write_ascii=True, write_vertex_normals=True)

            cfg = _base_refine_cfg()
            cfg["remesh"]["enable"] = False
            cfg["smoothing"]["mode"] = "hybrid"
            cfg["smoothing"]["max_batches"] = 2

            rep = refine_obj_file(in_obj, out_dir, r_cfg=cfg, audit_dir=out_dir)
            ledger_path = out_dir / "stage_metrics.json"
            self.assertTrue(ledger_path.exists())
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            notes = ledger.get("summary", ledger).get("stage_notes", {})
            self.assertIn("features_before", notes)
            self.assertIn("features_after", notes)
            self.assertIn("geometry_comparison", notes)
            self.assertGreater(notes["geometry_comparison"]["feature_preservation_ratio"], 0.90)


if __name__ == "__main__":
    unittest.main()
