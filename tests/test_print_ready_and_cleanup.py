"""Unit tests for pre-Poisson cauliflower pruning, print-ready parametric/symmetric CAD
reconstruction, and the 3D Print Readiness Gate.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from nckh_2.backends.geometry import compute_mesh_diagnostics, is_mesh_watertight
from nckh_2.backends.print_ready import (
    flatten_box_planes_print_ready,
    measure_min_wall_thickness,
    prepare_mesh_for_3d_print,
    reconstruct_print_ready_symmetric_shell,
    reconstruct_print_ready_wheel,
)
from nckh_2.pipeline.mesh_export import _filter_pre_poisson_stray_outliers


class TestPrintReadyAndCauliflowerCleanup(unittest.TestCase):
    def test_pre_poisson_prunes_divergent_normal_cauliflower_points(self) -> None:
        # Flat square patch (400 pts, normal +Z) + 20 floating cauliflower points with inverted normals
        xs, ys = np.meshgrid(np.linspace(0.0, 1.0, 20), np.linspace(0.0, 1.0, 20))
        pts_clean = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(400)])
        nrm_clean = np.tile([0.0, 0.0, 1.0], (400, 1))

        rng = np.random.default_rng(42)
        pts_noise = np.column_stack([
            rng.uniform(0.2, 0.8, 20),
            rng.uniform(0.2, 0.8, 20),
            rng.uniform(0.06, 0.12, 20),
        ])
        nrm_noise = np.tile([0.0, 0.0, -1.0], (20, 1))

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.vstack([pts_clean, pts_noise]))
        pc.normals = o3d.utility.Vector3dVector(np.vstack([nrm_clean, nrm_noise]))

        cleaned, _ = _filter_pre_poisson_stray_outliers(
            pc,
            diag=1.414,
            e={"pre_poisson_normal_consistency_deg": 60.0, "pre_poisson_density_mad_sigma": 3.0},
        )
        # Most/all inverted cauliflower points must be pruned while preserving clean surface
        self.assertLess(len(cleaned.points), 415)
        self.assertGreaterEqual(len(cleaned.points), 380)

    def test_print_ready_spoked_wheel_reconstructs_clean_watertight_through_holes(self) -> None:
        # Synthetic torus + rough hub noise
        torus = o3d.geometry.TriangleMesh.create_torus(torus_radius=1.0, tube_radius=0.22, radial_resolution=32, tubular_resolution=16)
        rebuilt, stats = reconstruct_print_ready_wheel(torus, voxel_res=96, spoke_count_hint=3, smooth_sigma=0.8)
        self.assertTrue(stats["applied"])
        self.assertEqual(stats["measured_params"]["spoke_count"], 3)
        self.assertTrue(is_mesh_watertight(rebuilt))
        self.assertEqual(len(rebuilt.get_non_manifold_edges(allow_boundary_edges=False)), 0)
        # Resting flat on Z=0
        z_min = float(np.asarray(rebuilt.vertices)[:, 2].min())
        self.assertAlmostEqual(z_min, 0.0, places=4)
        # Genus >= 3 (3 open spoke through-holes)
        v = np.asarray(rebuilt.vertices)
        f = np.asarray(rebuilt.triangles)
        e_all = np.vstack([np.sort(f[:, [0, 1]], axis=1), np.sort(f[:, [1, 2]], axis=1), np.sort(f[:, [2, 0]], axis=1)])
        e_uniq = np.unique(e_all[:, 0].astype(np.int64) * len(v) + e_all[:, 1].astype(np.int64))
        genus = round((2 - (len(v) - len(e_uniq) + len(f))) / 2.0)
        self.assertGreaterEqual(genus, 3)

    def test_print_ready_symmetric_shell_removes_one_sided_cauliflower(self) -> None:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=24)
        v = np.asarray(sphere.vertices, dtype=np.float64).copy()
        v[:, 0] *= 1.6
        v[:, 2] = np.maximum(v[:, 2] * 0.6, 0.0)
        # Add one-sided bump on +Y side
        bump = (v[:, 1] > 0.7) & (np.abs(v[:, 0]) < 0.3) & (v[:, 2] > 0.15)
        v[bump, 1] += 0.25
        sphere.vertices = o3d.utility.Vector3dVector(v)
        sphere.remove_degenerate_triangles()
        sphere.remove_duplicated_vertices()

        rebuilt, stats = reconstruct_print_ready_symmetric_shell(sphere, voxel_res=84, symmetry_blend=0.8, smooth_sigma=1.0)
        self.assertTrue(stats["applied"])
        self.assertTrue(is_mesh_watertight(rebuilt))
        rv = np.asarray(rebuilt.vertices, dtype=np.float64)
        self.assertAlmostEqual(float(rv[:, 2].min()), 0.0, places=4)
        # Bilateral symmetry restored: |y_max| and |y_min| closely balanced
        self.assertLess(abs(abs(rv[:, 1].max()) - abs(rv[:, 1].min())), 0.08)

    def test_print_ready_box_flattening_and_3d_print_gate_stl_export(self) -> None:
        box = o3d.geometry.TriangleMesh.create_box(width=1.4, height=1.0, depth=0.8).subdivide_midpoint(2)
        v = np.asarray(box.vertices, dtype=np.float64).copy()
        # Add mild face ripple on interior +Z face
        top_int = (v[:, 2] > 0.79) & (v[:, 0] > 0.1) & (v[:, 0] < 1.3) & (v[:, 1] > 0.1) & (v[:, 1] < 0.9)
        v[top_int, 2] += 0.015 * np.sin(v[top_int, 0] * 10.0)
        box.vertices = o3d.utility.Vector3dVector(v)
        box.translate([0.0, 0.0, 0.5])  # floating above Z=0

        # Add a tiny trapped internal cavity cube inside
        cavity = o3d.geometry.TriangleMesh.create_box(width=0.1, height=0.1, depth=0.1)
        cavity.translate([0.65, 0.45, 0.85])
        vc, fc = np.asarray(cavity.vertices), np.asarray(cavity.triangles)
        vb, fb = np.asarray(box.vertices), np.asarray(box.triangles)
        combo = o3d.geometry.TriangleMesh()
        combo.vertices = o3d.utility.Vector3dVector(np.vstack([vb, vc]))
        combo.triangles = o3d.utility.Vector3iVector(np.vstack([fb, fc + len(vb)]))

        flat_box, f_stats = flatten_box_planes_print_ready(combo)
        self.assertTrue(f_stats["applied"])
        self.assertGreater(f_stats["planes_flattened"], 0)

        with tempfile.TemporaryDirectory() as td:
            stl_p = Path(td) / "box_print.stl"
            obj_p = Path(td) / "box_print.obj"
            ready, gate = prepare_mesh_for_3d_print(flat_box, stl_output_path=stl_p, obj_output_path=obj_p)
            self.assertTrue(gate["print_ready"])
            self.assertTrue(gate["watertight"])
            self.assertEqual(gate["non_manifold_edges"], 0)
            self.assertEqual(gate["internal_shells_removed"], 1)
            self.assertAlmostEqual(gate["z_min"], 0.0, places=5)
            self.assertGreater(gate["wall_thickness"]["p05_wall_thickness"], 0.1)
            self.assertTrue(stl_p.exists() and stl_p.stat().st_size > 100)
            self.assertTrue(obj_p.exists() and obj_p.stat().st_size > 100)
            self.assertEqual(compute_mesh_diagnostics(ready).num_components, 1)


if __name__ == "__main__":
    unittest.main()
