"""Generic stage-by-stage meshing bisection with data-derived 2D void ray-passage test.

Traces a point cloud from `point_cloud_clean.ply` through every sub-stage of Step 4
and Step 5, measuring connected components, outer/inner boundary loops, Euler
characteristic / genus, and vertical ray pass-through rate across genuine empty voids.

Usage:
    python -m nckh_2.evaluation.bisect_meshing <sample_name> [--save-meshes]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from nckh_2.backends.adaptive import compute_adaptive_point_stats
from nckh_2.backends.geometry import clean_mesh_topology, make_watertight, nn_query, robust_diag
from nckh_2.backends.remesh import isotropic_remesh
from nckh_2.backends.smoothing import drift_monitored_smooth
from nckh_2.core import paths
from nckh_2.core.config import load_config
from nckh_2.pipeline.mesh_export import (
    _clip_and_cap_planar_base,
    _extract_boundary_loops,
    _point_in_polygon_2d,
    _polygon_signed_area_2d,
)


def _extract_void_ray_targets(
    pts: np.ndarray,
    cfg_adapt: dict[str, Any],
    norm_eps: float = 1.0e-12,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, float]]:
    """Project points along +Z onto a 2D grid and locate empty void regions strictly inside the outer hull.

    All length thresholds are derived from the cloud's measured spacing s_bar and noise sigma_hat.
    Returns ``(ray_xy_points, void_regions_info, meta_stats)``.
    """
    stats = compute_adaptive_point_stats(pts, cfg_adapt, norm_eps=norm_eps)
    xy = pts[:, :2]
    cell = max(2.0 * stats.point_spacing, stats.diag / 220.0, norm_eps)
    void_dist_thr = max(3.5 * stats.point_spacing, 2.0 * stats.inlier_tol)

    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    nx = int(np.clip(math.ceil((x_max - x_min) / cell), 16, 260))
    ny = int(np.clip(math.ceil((y_max - y_min) / cell), 16, 260))

    gx = np.linspace(x_min, x_max, nx)
    gy = np.linspace(y_min, y_max, ny)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    grid_xy = np.column_stack([xx.ravel(), yy.ravel()])

    # Outer envelope via 2D convex hull of projected points
    hull = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2)
    poly_px = np.column_stack([
        np.round((hull[:, 0] - x_min) / max(x_max - x_min, norm_eps) * (nx - 1)),
        np.round((hull[:, 1] - y_min) / max(y_max - y_min, norm_eps) * (ny - 1)),
    ]).astype(np.int32)
    hull_mask = np.zeros((ny, nx), dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, poly_px, 1)
    inside_hull = hull_mask.T > 0  # (nx, ny)

    d_2d, _ = cKDTree(xy).query(grid_xy, k=1, workers=-1)
    is_void = inside_hull & (d_2d.reshape(nx, ny) > void_dist_thr)

    n_lbl, lbl_img, cc_stats, _ = cv2.connectedComponentsWithStats(is_void.astype(np.uint8), connectivity=8)
    min_void_cells = max(4, int(round(0.002 * float(np.sum(inside_hull)))))

    void_regions: list[dict[str, Any]] = []
    all_ray_xy: list[np.ndarray] = []
    for lbl in range(1, n_lbl):
        area_cells = int(cc_stats[lbl, cv2.CC_STAT_AREA])
        if area_cells < min_void_cells:
            continue
        coords = np.argwhere(lbl_img == lbl)
        r_xy = np.column_stack([gx[coords[:, 0]], gy[coords[:, 1]]])
        # Subsample evenly if a void region has many cells
        if len(r_xy) > 250:
            idx = np.linspace(0, len(r_xy) - 1, 250, dtype=int)
            r_xy = r_xy[idx]
        start_i = sum(len(a) for a in all_ray_xy)
        all_ray_xy.append(r_xy)
        void_regions.append({
            "void_id": len(void_regions),
            "cells": area_cells,
            "centroid_xy": [round(float(r_xy[:, 0].mean()), 4), round(float(r_xy[:, 1].mean()), 4)],
            "ray_slice": (start_i, start_i + len(r_xy)),
        })

    ray_xy = np.vstack(all_ray_xy) if all_ray_xy else np.empty((0, 2), dtype=np.float64)
    meta = {
        "s_bar": stats.point_spacing,
        "sigma_hat": stats.noise_sigma,
        "inlier_tol": stats.inlier_tol,
        "void_dist_thr": void_dist_thr,
        "num_void_regions": len(void_regions),
        "num_rays": len(ray_xy),
    }
    return ray_xy, void_regions, meta


def _ray_pass_through_rate(
    mesh: o3d.geometry.TriangleMesh,
    ray_xy: np.ndarray,
    z_origin: float,
) -> tuple[float, np.ndarray]:
    """Cast rays parallel to -Z through ray_xy and return (% rays passing through cleanly, pass_mask)."""
    n = len(ray_xy)
    if n == 0 or len(mesh.triangles) == 0:
        return 100.0, np.ones(n, dtype=bool)
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    rays = np.zeros((n, 6), dtype=np.float32)
    rays[:, 0] = ray_xy[:, 0].astype(np.float32)
    rays[:, 1] = ray_xy[:, 1].astype(np.float32)
    rays[:, 2] = float(z_origin)
    rays[:, 5] = -1.0  # shoot downward along -Z
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = ans["t_hit"].numpy()
    passed = ~np.isfinite(t_hit)
    return 100.0 * float(np.mean(passed)), passed


def _measure_stage(
    label: str,
    mesh: o3d.geometry.TriangleMesh,
    ray_xy: np.ndarray,
    void_regions: list[dict[str, Any]],
    z_origin: float,
) -> dict[str, Any]:
    m = o3d.geometry.TriangleMesh(mesh)
    m.remove_duplicated_vertices()
    m.remove_duplicated_triangles()
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()

    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.triangles, dtype=np.int32)
    n_v, n_f = len(v), len(f)
    if n_v == 0 or n_f == 0:
        return {
            "stage": label, "verts": 0, "tris": 0, "comps": 0, "wt": False,
            "outer_loops": 0, "inner_loops": 0, "chi": 0, "genus": None,
            "ray_pass_pct": 100.0, "per_void_pct": [],
        }

    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    n_e = int(len(np.unique(np.vstack([e01, e12, e20]), axis=0)))
    chi = n_v - n_e + n_f

    wt = bool(m.is_watertight())
    tri_clusters, _, _ = m.cluster_connected_triangles()
    n_comps = int(len(np.unique(np.asarray(tri_clusters)))) if len(tri_clusters) else 0
    genus = (2 - chi) / 2.0 if (wt and n_comps == 1) else None

    loops = _extract_boundary_loops(f)
    outer_cnt, inner_cnt = 0, 0
    if loops:
        areas = [abs(_polygon_signed_area_2d(v[:, :2], lp)) for lp in loops]
        order = sorted(range(len(loops)), key=lambda i: areas[i], reverse=True)
        for pos_c, ci in enumerate(order):
            pt = v[loops[ci][0], :2]
            is_inner = any(
                _point_in_polygon_2d(pt, v[loops[order[pos_p]], :2])
                for pos_p in range(pos_c)
            )
            if is_inner:
                inner_cnt += 1
            else:
                outer_cnt += 1

    pass_pct, pass_mask = _ray_pass_through_rate(m, ray_xy, z_origin)
    per_void = []
    for vr in void_regions:
        s0, s1 = vr["ray_slice"]
        per_void.append(round(100.0 * float(np.mean(pass_mask[s0:s1])), 1) if s1 > s0 else 0.0)

    return {
        "stage": label,
        "verts": n_v,
        "tris": n_f,
        "comps": n_comps,
        "wt": wt,
        "outer_loops": outer_cnt,
        "inner_loops": inner_cnt,
        "chi": chi,
        "genus": genus,
        "ray_pass_pct": round(pass_pct, 1),
        "per_void_pct": per_void,
    }


def run_bisection(sample_name: str, save_meshes: bool = False) -> list[dict[str, Any]]:
    cfg = load_config()
    e = cfg["mesh_export"]
    r_cfg = cfg["mesh_refine"]
    cfg_adapt = cfg.get("adaptive", {"alpha": 0.01, "k_min": 12, "k_max": 48, "k_radius_mult": 3.5, "spacing_floor_mult": 0.5, "gap_spacing_mult": 2.5, "poisson_cell_spacing_mult": 3.5, "poisson_depth_bounds": [6, 8]})

    out_dir = paths.output_dir(sample_name)
    clean_ply = out_dir / "point_cloud_clean.ply"
    if not clean_ply.exists():
        raise FileNotFoundError(f"Missing {clean_ply}; run Step 4 first.")

    pc = o3d.io.read_point_cloud(str(clean_ply))
    pts = np.asarray(pc.points, dtype=np.float64)
    diag = max(robust_diag(pts), 1.0e-6)
    z_origin = float(pts[:, 2].max()) + diag

    ray_xy, void_regions, meta = _extract_void_ray_targets(pts, cfg_adapt, norm_eps=float(cfg["numerical"]["norm_eps"]))
    print(f"=== Bisection on '{sample_name}' (source: point_cloud_clean.ply, {len(pts):,} pts) ===")
    print(
        f"  Void detector: s_bar={meta['s_bar']:.5f}, sigma_hat={meta['sigma_hat']:.5f}, "
        f"void_thr={meta['void_dist_thr']:.5f}, voids={meta['num_void_regions']}, rays={meta['num_rays']}"
    )
    for vr in void_regions:
        print(f"    void #{vr['void_id']}: cells={vr['cells']}, centroid_xy={vr['centroid_xy']}")

    bisect_dir = out_dir / "bisect"
    if save_meshes:
        bisect_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    def _record(tag: str, m: o3d.geometry.TriangleMesh) -> None:
        row = _measure_stage(tag, m, ray_xy, void_regions, z_origin)
        rows.append(row)
        if save_meshes and len(m.triangles) > 0:
            o3d.io.write_triangle_mesh(str(bisect_dir / f"{tag}.obj"), m)

    # (a) Raw Screened Poisson
    depth = int(e.get("poisson_depth", 7))
    scale = float(e.get("poisson_scale", 1.1))
    pw = float(e.get("poisson_point_weight", 2.0))
    linear_fit = bool(e.get("poisson_linear_fit", True))

    dens = np.empty(0, dtype=np.float64)
    try:
        import pymeshlab
        ms_p = pymeshlab.MeshSet()
        ms_p.add_mesh(pymeshlab.Mesh(
            vertex_matrix=np.asarray(pc.points, dtype=np.float64),
            v_normals_matrix=np.asarray(pc.normals, dtype=np.float64),
        ))
        ms_p.generate_surface_reconstruction_screened_poisson(
            depth=depth, scale=scale, pointweight=pw, preclean=True
        )
        res_p = ms_p.current_mesh()
        m_raw = o3d.geometry.TriangleMesh()
        m_raw.vertices = o3d.utility.Vector3dVector(np.asarray(res_p.vertex_matrix(), dtype=np.float64))
        m_raw.triangles = o3d.utility.Vector3iVector(np.asarray(res_p.face_matrix(), dtype=np.int32))
        if res_p.has_vertex_scalar():
            dens = np.asarray(res_p.vertex_scalar_array(), dtype=np.float64)
    except Exception:
        m_raw, d_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pc, depth=depth, scale=scale, linear_fit=linear_fit
        )
        dens = np.asarray(d_o3d, dtype=np.float64)
    _record("a_poisson_raw", m_raw)

    # (b) Density trim + bbox clamp + flare prune + topo clean + Taubin
    m_b = o3d.geometry.TriangleMesh(m_raw)
    q = float(e.get("poisson_density_quantile", 0.05))
    if 0.0 < q < 1.0 and len(dens) == len(m_b.vertices):
        m_b.remove_vertices_by_mask(dens < float(np.quantile(dens, q)))
    bbox = pc.get_axis_aligned_bounding_box()
    pad = float(e.get("poisson_hull_pad_frac", 0.01)) * float(np.linalg.norm(bbox.get_extent()))
    crop_min = bbox.min_bound - pad
    crop_min[2] = bbox.min_bound[2]
    m_b = m_b.crop(o3d.geometry.AxisAlignedBoundingBox(crop_min, bbox.max_bound + pad))
    max_dist_frac = float(e.get("poisson_max_dist_frac", 0.05))
    if max_dist_frac > 0.0 and len(m_b.vertices) > 0:
        max_dist = max_dist_frac * diag
        if bool(e.get("preserve_holes", True)) and len(pts) >= 5000:
            max_dist = min(max_dist, max(7.0 * meta["s_bar"], 0.015 * diag))
        d_v, _ = nn_query(pts, np.asarray(m_b.vertices, dtype=np.float64))
        far = d_v > max_dist
        if 0 < int(np.sum(far)) < len(m_b.vertices):
            m_b.remove_vertices_by_mask(far)
    m_b = clean_mesh_topology(m_b, keep_ratio=float(e.get("poisson_cluster_keep_ratio", 0.15)))
    s_iter = int(e.get("smooth_iter", 12))
    if s_iter > 0 and len(m_b.vertices) > 0:
        m_b = m_b.filter_smooth_taubin(
            number_of_iterations=s_iter,
            lambda_filter=float(e.get("smooth_lambda", 0.5)),
            mu=float(e.get("smooth_mu", -0.53)),
        )
    _record("b_post_trim_prune", m_b)

    # (c1) Planar base cap (footprint-supported)
    m_c1 = _clip_and_cap_planar_base(o3d.geometry.TriangleMesh(m_b), diag, e, obs_pts=pts)
    _record("c1_planar_base_cap", m_c1)

    # (c2) make_watertight (bounded to small noise pinholes when preserve_holes is active)
    m_c2 = o3d.geometry.TriangleMesh(m_c1)
    if not m_c2.is_watertight() and bool(e.get("make_watertight", True)):
        max_h_diam = max(6.0 * meta["s_bar"], 0.02 * diag) if bool(e.get("preserve_holes", True)) else None
        max_h_edges = 12 if bool(e.get("preserve_holes", True)) else None
        m_c2 = make_watertight(m_c2, point_weight=pw, max_hole_edges=max_h_edges, max_hole_diam=max_h_diam)
    _record("c2_make_watertight", m_c2)

    # (d1) Step 5 cleanup (topology + non-manifold repair)
    m_d1 = clean_mesh_topology(o3d.geometry.TriangleMesh(m_c2), keep_ratio=0.003)
    _record("d1_step5_cleanup", m_d1)

    # (d2) Step 5 isotropic remesh
    rm_cfg = r_cfg.get("remesh", {})
    if bool(rm_cfg.get("enable", True)) and len(m_d1.triangles) > 0:
        m_d2, _ = isotropic_remesh(
            o3d.geometry.TriangleMesh(m_d1),
            target_edge_frac=float(rm_cfg.get("target_edge_frac", 0.005)),
            iterations=int(rm_cfg.get("iterations", 3)),
            feature_angle_deg=float(rm_cfg.get("feature_angle_deg", 32.0)),
            adaptive=bool(rm_cfg.get("adaptive", True)),
        )
    else:
        m_d2 = o3d.geometry.TriangleMesh(m_d1)
    _record("d2_step5_remesh", m_d2)

    # (d3) Step 5 drift-monitored smooth
    sm_cfg = r_cfg.get("smoothing", {})
    m_d3, _ = drift_monitored_smooth(
        o3d.geometry.TriangleMesh(m_d2),
        mode=str(sm_cfg.get("mode", "hybrid")),
        batch_iters=int(sm_cfg.get("batch_iters", 2)),
        max_batches=int(sm_cfg.get("max_batches", 5)),
        max_drift_frac=float(sm_cfg.get("max_drift_frac", 0.008)),
        taubin_lambda=float(sm_cfg.get("taubin_lambda", 0.35)),
        taubin_mu=float(sm_cfg.get("taubin_mu", -0.37)),
        bilateral_sigma_s_scale=float(sm_cfg.get("bilateral_sigma_s_scale", 1.5)),
        bilateral_sigma_r=float(sm_cfg.get("bilateral_sigma_r", 0.28)),
        bilateral_anchor_weight=float(sm_cfg.get("bilateral_anchor_weight", 0.08)),
    )
    _record("d3_step5_smooth", m_d3)

    # Print summary table
    hdr = f"{'Stage':<20} | {'Verts':>8} | {'Comps':>5} | {'WT':>2} | {'Loops(out/in)':>13} | {'Chi':>6} | {'Genus':>5} | {'RayPass%':>8} | {'Per-Void Pass%'}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        g_s = f"{r['genus']:.1f}" if r["genus"] is not None else "-"
        lp_s = f"{r['outer_loops']}/{r['inner_loops']}"
        print(
            f"{r['stage']:<20} | {r['verts']:>8,} | {r['comps']:>5} | {int(r['wt']):>2} | "
            f"{lp_s:>13} | {r['chi']:>6} | {g_s:>5} | {r['ray_pass_pct']:>7.1f}% | {r['per_void_pct']}"
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-by-stage meshing bisection with void ray test.")
    ap.add_argument("sample", help="Sample name under outputs/")
    ap.add_argument("--save-meshes", action="store_true", help="Save intermediate meshes under outputs/<sample>/bisect/")
    args = ap.parse_args()
    run_bisection(args.sample, save_meshes=args.save_meshes)


if __name__ == "__main__":
    main()
