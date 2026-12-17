"""Buoc 4: Don sach point cloud (Open3D) + Dung mesh 3D tong quat -> .obj."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import open3d as o3d

from nckh_2.backends.adaptive import compute_plane_mad_tolerance
from nckh_2.backends.colmap_io import (
    _estimate_ray_intersection_target,
    analyze_spherical_trajectory,
    estimate_elevation_invariant_up,
    load_camera_centers,
    load_camera_pose_records,
    orbit_normal,
)
from nckh_2.backends.geometry import (
    clean_mesh_topology,
    clean_pointcloud_anti_spike_and_voids,
    export_obj,
    ground_mesh_z0,
    is_mesh_watertight,
    load_gaussian_ply,
    make_watertight,
    mls_smooth_point_cloud,
    nn_query,
    repair_mesh_watertight_direct,
    robust_diag,
    smooth_point_cloud_normals,
    solidify_mesh_watertight_marching_cubes,
)
from nckh_2.core import paths
from nckh_2.core.types import SceneContext, StageResult


def _keep_significant_clusters(
    pc: o3d.geometry.PointCloud,
    diag: float,
    e: dict[str, Any],
    cam_centers: np.ndarray | None = None,
    cam_up_axis: np.ndarray | None = None,
    target_center: np.ndarray | None = None,
) -> o3d.geometry.PointCloud:
    """Keep foreground object cluster(s) while preventing dense flat support slabs below from dominating.

    When camera up-axis / ray geometry is available and multiple DBSCAN clusters exist, evaluates
    cluster flatness, vertical elevation along cam_up_axis, and proximity to camera ray intersection
    so a denser flat support surface (e.g. notebook/mat) strictly beneath a centered volumetric object
    never replaces the target object.
    """
    if len(pc.points) < 100:
        return pc
    min_pts = int(e.get("cluster_min_points", 40))
    eps = max(float(e.get("cluster_eps_frac", 0.02)) * diag, 1e-6)

    labels = np.array(pc.cluster_dbscan(eps=eps, min_points=min_pts, print_progress=False))
    if len(labels) == 0 or not np.any(labels >= 0):
        return pc

    counts = np.bincount(labels[labels >= 0])
    largest_cid = int(np.argmax(counts))
    largest_count = int(counts[largest_cid])
    ratio = float(e.get("cluster_min_ratio", 0.10))
    thr = max(min_pts, int(largest_count * ratio))

    # Ray-geometry & elevation disambiguation when a dense flat support slab sits below a foreground cluster
    pts = np.asarray(pc.points, dtype=np.float64)
    excluded_support_cids: set[int] = set()
    if (
        len(counts) >= 2
        and cam_up_axis is not None
        and float(np.linalg.norm(cam_up_axis)) > 1.0e-8
    ):
        up_u = np.asarray(cam_up_axis, dtype=np.float64)
        up_u = up_u / float(np.linalg.norm(up_u))
        min_fg_pts = max(min_pts, int(0.06 * len(pts)))

        c_stats: dict[int, dict[str, float]] = {}
        for cid, cnt in enumerate(counts):
            if int(cnt) < min_fg_pts:
                continue
            p_c = pts[labels == cid]
            cent_c = p_c.mean(axis=0)
            z_c = p_c @ up_u
            z_med = float(np.median(z_c))
            z_p05 = float(np.percentile(z_c, 5.0))
            z_p95 = float(np.percentile(z_c, 95.0))
            z_span = max(z_p95 - z_p05, 1.0e-9)
            cov_c = np.cov((p_c - cent_c).T)
            ev_c = np.maximum(np.linalg.eigvalsh(cov_c), 1.0e-12)
            flatness = float(ev_c[0] / ev_c[1])
            xy_span = float(np.sqrt(ev_c[1] + ev_c[2]))
            dist_tgt = (
                float(np.linalg.norm(cent_c - target_center))
                if target_center is not None
                else 0.0
            )
            c_stats[cid] = {
                "count": float(cnt),
                "z_med": z_med,
                "z_p05": z_p05,
                "z_p95": z_p95,
                "z_span": z_span,
                "flatness": flatness,
                "xy_span": xy_span,
                "dist_tgt": dist_tgt,
            }

        if largest_cid in c_stats and len(c_stats) >= 2:
            st_max = c_stats[largest_cid]
            is_flat_slab = (st_max["flatness"] < 0.04) and (st_max["z_span"] < 0.25 * max(st_max["xy_span"], 1e-6))
            if is_flat_slab:
                # Look for a volumetric foreground cluster sitting strictly above the flat slab
                above_cids = []
                for cid, st in c_stats.items():
                    if cid == largest_cid:
                        continue
                    strictly_above = st["z_med"] > st_max["z_p95"] and st["z_p05"] >= st_max["z_med"] - 0.02 * diag
                    more_volumetric = st["flatness"] > 2.0 * st_max["flatness"] or st["z_span"] > 1.5 * st_max["z_span"]
                    ray_closer = (target_center is None) or (st["dist_tgt"] <= st_max["dist_tgt"] * 1.15)
                    if strictly_above and more_volumetric and ray_closer:
                        above_cids.append(cid)
                if above_cids:
                    excluded_support_cids.add(largest_cid)
                    print(
                        f"  DBSCAN support-slab filter: excluded denser flat slab below "
                        f"(cid={largest_cid}, n={int(st_max['count']):,}, flatness={st_max['flatness']:.4f}) "
                        f"in favor of foreground cluster(s) above: {above_cids}"
                    )

    if excluded_support_cids:
        rem_counts = [int(cnt) for c, cnt in enumerate(counts) if c not in excluded_support_cids]
        rem_max = max(rem_counts) if rem_counts else largest_count
        rem_thr = max(min_pts, int(rem_max * ratio))
        keep_clusters = [c for c, cnt in enumerate(counts) if c not in excluded_support_cids and cnt >= rem_thr]
    else:
        keep_clusters = [c for c, cnt in enumerate(counts) if cnt >= thr]

    keep = np.nonzero(np.isin(labels, keep_clusters))[0]
    print(f"  DBSCAN (eps={eps:.4f}): kept {len(keep_clusters)}/{len(counts)} clusters "
          f"({len(keep):,}/{len(labels):,} pts)")
    return pc.select_by_index(keep)


def _clean(
    pc: o3d.geometry.PointCloud,
    e: dict[str, Any],
    cam_centers: np.ndarray | None = None,
    cam_up_axis: np.ndarray | None = None,
    target_center: np.ndarray | None = None,
) -> tuple[o3d.geometry.PointCloud, float]:
    """Density-adaptive statistical, radius, DBSCAN, and voxel cleaning.

    When a point cloud is sparse (e.g. low-texture MVS output), radius outlier removal
    adapts radius to the cloud's measured median point spacing s_bar and scales nb_points
    down so valid object points are not wiped out.
    """
    pts = np.asarray(pc.points, dtype=np.float64)
    if len(pts) == 0:
        return pc, 0.0
    diag = robust_diag(pts)
    print(f"  robust diag = {diag:.4f} (n={len(pts):,})")

    warn_pts = int(e.get("sparse_cloud_warn_points", 3000))
    is_sparse = len(pts) < warn_pts
    if is_sparse:
        print(
            f"  [WARNING] Sparse input point cloud ({len(pts):,} < {warn_pts:,} pts): "
            "relaxing SOR/ROR thresholds to match measured point density."
        )

    before = len(pc.points)
    sor_nb = min(int(e["stat_nb"]), max(8, len(pts) // 20)) if is_sparse else int(e["stat_nb"])
    sor_ratio = max(float(e["stat_ratio"]), 1.5) if is_sparse else float(e["stat_ratio"])
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=sor_nb, std_ratio=sor_ratio)
    print(f"  SOR (nb={sor_nb}, ratio={sor_ratio:.2f}): {before:,} -> {len(pc.points):,}")
    if len(pc.points) == 0:
        raise RuntimeError("Statistical outlier removal removed all points.")

    pts_sor = np.asarray(pc.points, dtype=np.float64)
    rad = float(e["rad_radius_frac"]) * diag
    rad_nb = int(e["rad_nb"])
    if bool(e.get("adaptive_ror_enable", True)) and len(pts_sor) >= 10:
        from scipy.spatial import cKDTree
        d_nn2, _ = cKDTree(pts_sor).query(pts_sor[: min(len(pts_sor), 4000)], k=2)
        s_bar = float(np.median(d_nn2[:, 1]))
        rad_adapt = float(e.get("adaptive_ror_spacing_mult", 4.0)) * s_bar
        rad = max(rad, rad_adapt)
        if is_sparse:
            rad_nb = min(rad_nb, max(3, int(round(len(pts_sor) ** 0.28))))

    before = len(pc.points)
    pc, _ = pc.remove_radius_outlier(nb_points=rad_nb, radius=max(rad, 1.0e-6))
    print(f"  ROR (nb={rad_nb}, r={rad:.4f}): {before:,} -> {len(pc.points):,}")
    if len(pc.points) == 0:
        raise RuntimeError("Radius outlier removal removed all points.")

    pc = _keep_significant_clusters(
        pc,
        diag,
        e,
        cam_centers=cam_centers,
        cam_up_axis=cam_up_axis,
        target_center=target_center,
    )

    if not is_sparse and e.get("voxel_frac", 0):
        vox = float(e["voxel_frac"]) * diag
        before = len(pc.points)
        pc = pc.voxel_down_sample(vox)
        print(f"  voxel downsample: {before:,} -> {len(pc.points):,}")

    min_viable = int(e.get("min_viable_mesh_points", 300))
    if len(pc.points) < min_viable:
        print(
            f"  [WARNING] Cleaned cloud has only {len(pc.points):,} points (< {min_viable}). "
            "Mesh fidelity will be severely degraded; consider re-capturing with slower orbit, "
            "diffuse lighting, multi-elevation views (0->45 deg), and textured background."
        )
    return pc, diag


def _remove_plane_ransac(
    pc: o3d.geometry.PointCloud,
    diag: float,
    e: dict[str, Any],
    cam_centers: np.ndarray | None = None,
    cam_up_axis: np.ndarray | None = None,
    alpha: float = 0.01,
) -> tuple[o3d.geometry.PointCloud, tuple[np.ndarray, float] | None]:
    """Detect and remove a genuine bottom support/table plane while strictly protecting object faces.

    Mathematical safeguards (zero hardcoded object-name branches):
      1. Camera-facing orientation: orient plane normal n toward camera centroid (median(cam @ n + d) > 0).
      2. Same-side constraint: cameras and the object body must lie on the SAME side of a real support
         plane (cam_med * obj_med > 0) with cameras strictly farther from the plane than the object body
         (0 < obj_med < cam_med). Rejects planes lying between cameras and object (e.g., front wall or
         top lid in oblique/top-down captures).
      3. Boundary support constraint (MAD-derived thickness): using sigma_hat = 1.4826 * MAD(r_inliers),
         rejects planes with substantial object mass below them (below_ratio > 1 - min_one_sided).
      4. Up-axis alignment & mask-aware skip: rejects planes not aligned with camera orbit/up normal,
         skipping plane removal cleanly when masks from Step 2-3 already removed the table.
    """
    if not e.get("remove_table_plane", True) or len(pc.points) < 100:
        return pc, None

    pts = np.asarray(pc.points, dtype=np.float64)
    # Estimate data-derived point spacing floor for MAD tolerance
    from scipy.spatial import cKDTree
    sub = pts[: min(len(pts), 4000)]
    d_nn2, _ = cKDTree(pts).query(sub, k=2, workers=-1)
    s_bar = float(np.median(d_nn2[:, 1])) if len(d_nn2) > 0 else max(1.0e-5 * diag, 1.0e-6)

    dist_thresh = max(float(e.get("plane_dist_threshold_frac", 0.015)) * diag, 3.0 * s_bar, 1.0e-6)
    ransac_iters = int(e.get("plane_ransac_iterations", 1500))
    try:
        model, inliers = pc.segment_plane(distance_threshold=dist_thresh, ransac_n=3, num_iterations=ransac_iters)
    except Exception:
        return pc, None

    ratio = len(inliers) / max(len(pts), 1)
    min_ratio, max_ratio = e.get("plane_inlier_ratio_range", [0.25, 0.70])
    if not (min_ratio <= ratio <= max_ratio):
        return pc, None

    a, b, c, d = model
    n = np.array([a, b, c], dtype=np.float64)
    nl = float(np.linalg.norm(n))
    if nl < 1.0e-8:
        return pc, None
    n /= nl
    d = float(d) / nl

    dists = pts @ n + d
    inl_arr = np.asarray(inliers, dtype=np.int64)
    inl_mask = np.zeros(len(pts), dtype=bool)
    inl_mask[inl_arr] = True
    non_inl_mask = ~inl_mask
    if int(np.sum(non_inl_mask)) < 20:
        return pc, None

    # Data-derived MAD tolerance on candidate plane residuals (adaptive.py)
    _sigma_plane, mad_tol = compute_plane_mad_tolerance(
        dists[inl_mask],
        alpha=alpha,
        spacing_floor=max(2.0 * s_bar, 0.5 * dist_thresh),
    )
    eff_tol = max(dist_thresh, mad_tol)

    cams = (
        np.asarray(cam_centers, dtype=np.float64)
        if cam_centers is not None and len(cam_centers) > 0
        else np.empty((0, 3), dtype=np.float64)
    )

    # 1. Orient plane normal toward the camera hemisphere whenever cameras are available
    if len(cams) > 0:
        cam_dists = cams @ n + d
        if float(np.median(cam_dists)) < 0.0:
            n, d = -n, -d
            dists = -dists
            cam_dists = -cam_dists
        cam_med = float(np.median(cam_dists))
        cam_pos_ratio = float(np.mean(cam_dists > 0.0))
    else:
        pos_tmp = int(np.sum(dists > eff_tol))
        neg_tmp = int(np.sum(dists < -eff_tol))
        if neg_tmp > pos_tmp:
            n, d = -n, -d
            dists = -dists
        cam_dists = np.empty(0, dtype=np.float64)
        cam_med = 0.0
        cam_pos_ratio = 1.0

    # 2. Same-side & boundary support constraints
    non_inl_dists = dists[non_inl_mask]
    obj_med = float(np.median(non_inl_dists))
    above_ratio = float(np.mean(non_inl_dists > -eff_tol))
    below_ratio = float(np.mean(non_inl_dists < -eff_tol))
    min_one_sided = float(e.get("plane_one_sided_min_ratio", 0.75))

    if len(cams) > 0:
        # Both cameras and object body must lie strictly on the +n side of a genuine support table,
        # and cameras must sit farther from the table than the object's median height (never behind a lid/wall).
        if cam_med <= 0.0 or obj_med <= 0.0 or cam_pos_ratio < 0.80:
            print(
                f"  RANSAC Plane rejected: plane lies between cameras and object "
                f"(cam_med={cam_med:.3f}, obj_med={obj_med:.3f}, same_side=False)"
            )
            return pc, None
        if cam_med <= obj_med:
            print(
                f"  RANSAC Plane rejected: candidate is closer to cameras than object mass "
                f"(top/front face, cam_med={cam_med:.3f} <= obj_med={obj_med:.3f})"
            )
            return pc, None

    if above_ratio < min_one_sided or below_ratio > (1.0 - min_one_sided):
        print(
            f"  RANSAC Plane rejected: not a bottom boundary plane "
            f"(above={above_ratio:.1%}, below={below_ratio:.1%}, mad_tol={eff_tol:.4f})"
        )
        return pc, None

    # 3. Verify normal alignment with camera up-axis / orbit normal
    up_ref = cam_up_axis if cam_up_axis is not None else orbit_normal(cams if len(cams) >= 3 else None)
    min_orbit_cos = float(e.get("plane_orbit_min_cos", 0.65))
    if up_ref is not None:
        up_u = np.asarray(up_ref, dtype=np.float64)
        up_u = up_u / max(float(np.linalg.norm(up_u)), 1.0e-12)
        if abs(float(n @ up_u)) < min_orbit_cos:
            print(
                f"  RANSAC Plane rejected: normal not aligned with camera up-axis "
                f"(|n.up|={abs(float(n @ up_u)):.2f} < {min_orbit_cos:.2f})"
            )
            return pc, None

    # 4. Mask-aware skip: if plane inliers occupy only a tiny interior slice with high MAD thickness
    #    relative to object height (or do not protrude/extend at the base), guard against slicing object base.
    obj_height = float(np.percentile(dists, 99.0) - np.percentile(dists, 1.0))
    if obj_height > 1.0e-6 and (eff_tol / obj_height) > 0.25:
        print(f"  RANSAC Plane skipped: excessive MAD thickness ratio ({eff_tol / obj_height:.2f})")
        return pc, None

    print(
        f"  RANSAC Plane: removed {len(inliers):,}/{len(pts):,} table pts ({ratio:.1%}, "
        f"above={above_ratio:.1%}, mad_tol={eff_tol:.4f})"
    )

    clearance = max(float(e.get("table_clearance_frac", 0.006)) * diag, 1.5 * s_bar)
    above_table = dists > clearance
    out_pc = pc.select_by_index(np.where(above_table)[0])
    if len(out_pc.points) >= 50:
        out_pc = _keep_significant_clusters(out_pc, diag, e)
    else:
        out_pc = pc.select_by_index(inliers, invert=True)

    return out_pc, (n, float(d))


def _orient_normals(
    pc: o3d.geometry.PointCloud,
    cam_centers: np.ndarray,
    diag: float,
    e: dict[str, Any],
) -> o3d.geometry.PointCloud:
    pts = np.asarray(pc.points)
    n_pts = len(pts)
    if n_pts == 0:
        return pc

    recompute = bool(e.get("recompute_normals", True))
    if not recompute and pc.has_normals() and len(pc.normals) == n_pts:
        lens = np.linalg.norm(np.asarray(pc.normals), axis=1)
        if np.mean(lens > 0.5) > 0.99:
            print(f"  giu phap tuyen co san ({n_pts:,} vector)")
            return pc

    rad = max(float(e.get("normal_radius_frac", 0.02)) * diag, 1e-6)
    nn = int(e.get("normal_nn", 30))
    pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=rad, max_nn=nn))

    orient_k = min(int(e.get("orient_k", 15)), max(n_pts - 1, 1))
    tangent_oriented = False
    if orient_k >= 3:
        try:
            pc.orient_normals_consistent_tangent_plane(k=orient_k)
            tangent_oriented = True
            print(f"  dong bo phap tuyen theo mat tiep dien (k={orient_k})")
        except Exception as err:
            print(f"  [Canh bao] orient_normals_consistent_tangent_plane(k={orient_k}) loi: {err}")

    norms = np.asarray(pc.normals).copy()
    if len(cam_centers) == 1:
        pc.orient_normals_towards_camera_location(camera_location=cam_centers[0])
        print("  dinh huong phap tuyen ve phia camera")
    elif len(cam_centers) >= 2:
        # Use inverse-square weighted top-K nearest cameras (chunked for low RAM) instead of
        # a single nearest camera so grazing/low-elevation cameras cannot flip top or side
        # normals inward and cause Screened Poisson mushroom bubbles / pinched creases.
        cams = np.asarray(cam_centers, dtype=np.float64)
        k_cam = min(len(cams), 12)
        vis_field = np.empty_like(pts, dtype=np.float64)
        chunk = 40000
        for s_idx in range(0, n_pts, chunk):
            e_idx = min(s_idx + chunk, n_pts)
            p_blk = pts[s_idx:e_idx]
            diff = cams[None, :, :] - p_blk[:, None, :]  # (B, M, 3)
            dist = np.linalg.norm(diff, axis=2)          # (B, M)
            if k_cam < len(cams):
                top_idx = np.argpartition(dist, k_cam - 1, axis=1)[:, :k_cam]
                rows = np.arange(len(p_blk))[:, None]
                d_k = dist[rows, top_idx]
                v_k = diff[rows, top_idx] / np.maximum(d_k[:, :, None], 1.0e-6)
            else:
                d_k = dist
                v_k = diff / np.maximum(d_k[:, :, None], 1.0e-6)
            w = 1.0 / np.maximum(d_k * d_k, 1.0e-4)
            vis_field[s_idx:e_idx] = np.sum(w[:, :, None] * v_k, axis=1)

        inward = np.einsum("ij,ij->i", norms, vis_field) < 0.0
        n_flip = int(inward.sum())
        if n_flip > 0:
            norms[inward] *= -1.0

        # 1-pass k-NN normal sign consensus removes isolated inverted normals on noisy seams
        if n_pts >= 20:
            try:
                from scipy.spatial import cKDTree as _cKDTree

                k_sig = min(15, n_pts)
                _, nbr_idx = _cKDTree(pts).query(pts, k=k_sig, workers=-1)
                mean_nbr_n = norms[nbr_idx].mean(axis=1)
                disagree = np.einsum("ij,ij->i", norms, mean_nbr_n) < 0.0
                n_cons_flip = int(disagree.sum())
                if n_cons_flip > 0:
                    norms[disagree] *= -1.0
                    n_flip += n_cons_flip
            except Exception:
                pass

        pc.normals = o3d.utility.Vector3dVector(norms)
        print(f"  dinh huong phap tuyen theo {len(cams)} camera (top-{k_cam} weighted, lat {n_flip:,}/{n_pts:,})")
    else:
        view = pts - pts.mean(axis=0)
        inward = np.einsum("ij,ij->i", norms, view) < 0
        if tangent_oriented:
            if float(np.mean(inward)) > 0.5:
                norms *= -1.0
                pc.normals = o3d.utility.Vector3dVector(norms)
                print("  lat toan cuc phap tuyen ra ngoai tam vat")
        else:
            norms[inward] *= -1.0
            pc.normals = o3d.utility.Vector3dVector(norms)
            print("  dinh huong phap tuyen ra ngoai tam vat (khong co camera)")
    return pc


def _rodrigues_align_to_z(normal: np.ndarray) -> np.ndarray:
    """Compute exact Rodrigues rotation matrix R_gravity mapping unit `normal` strictly to (0, 0, 1)."""
    n = np.asarray(normal, dtype=np.float64)
    nl = float(np.linalg.norm(n))
    if nl < 1e-12:
        return np.eye(3, dtype=np.float64)
    n = n / nl
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(n, z_axis)
    s = float(np.linalg.norm(v))
    c = float(np.dot(n, z_axis))
    if s < 1e-10:
        if c >= 0.0:
            return np.eye(3, dtype=np.float64)
        return np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _fit_2d_min_area_yaw(xy: np.ndarray) -> float:
    """Fit 2D Minimum Area Bounding Box on XY convex hull and return yaw (rad) aligning major axis to +X."""
    if len(xy) < 3:
        return 0.0
    try:
        import cv2
        pts_2d = np.asarray(xy, dtype=np.float32).reshape(-1, 1, 2)
        hull = cv2.convexHull(pts_2d)
        (_, _), (w_rect, h_rect), angle_deg = cv2.minAreaRect(hull)
        # Align major (longer) dimension strictly parallel to X axis
        major_angle_deg = float(angle_deg) if w_rect >= h_rect else float(angle_deg) + 90.0
        return float(np.radians(major_angle_deg))
    except Exception:
        # Fallback: 2D covariance major axis
        cov2 = np.cov(xy, rowvar=False)
        _, ev2 = np.linalg.eigh(cov2)
        major = ev2[:, 1]
        return float(np.arctan2(major[1], major[0]))


def _establish_canonical_frame(
    pc: o3d.geometry.PointCloud,
    support_plane: tuple[np.ndarray, float] | None = None,
    cam_centers: np.ndarray | None = None,
    cylinder_axis: np.ndarray | None = None,
    cam_up_axis: np.ndarray | None = None,
) -> tuple[o3d.geometry.PointCloud, np.ndarray, dict[str, Any]]:
    """Establish STRICTLY ONE global canonical transformation T = [R | t].

    Up-axis priority (prevents sideways/tilted frames when table was removed by masks):
      1. Validated RANSAC support plane normal (when a true bottom table was detected).
      2. BIC cylinder symmetry axis (when explicitly provided for tall cylindrical geometry).
      3. SfM camera up-axis / elevation-invariant spherical pole (never overridden by object PCA thin axis).
      4. Orbit normal / PCA thin axis fallback only when no camera poses exist.

    Returns (pc_canonical, cam_centers_canonical, align_info).
    """
    pts = np.asarray(pc.points, dtype=np.float64)
    cams = np.asarray(cam_centers, dtype=np.float64) if cam_centers is not None and len(cam_centers) > 0 else np.empty((0, 3), dtype=np.float64)
    if len(pts) == 0:
        return pc, cams, {"source": "empty", "R": np.eye(3, dtype=np.float64)}

    m_cent = pts.mean(axis=0).copy()
    centered = pts - m_cent

    fitted_plane_d: float | None = None
    if support_plane is not None:
        n_z = np.asarray(support_plane[0], dtype=np.float64).copy()
        n_z /= max(float(np.linalg.norm(n_z)), 1.0e-12)
        fitted_plane_d = float(support_plane[1])
        align_src = "RANSAC table plane"
    elif cylinder_axis is not None and float(np.linalg.norm(cylinder_axis)) > 1.0e-8:
        n_z = np.asarray(cylinder_axis, dtype=np.float64).copy()
        n_z /= float(np.linalg.norm(n_z))
        align_src = "BIC cylinder axis"
    else:
        if cam_up_axis is not None and float(np.linalg.norm(cam_up_axis)) > 1.0e-8:
            up_hint = np.asarray(cam_up_axis, dtype=np.float64).copy()
            up_hint /= float(np.linalg.norm(up_hint))
            align_src = "SfM camera up-axis"
        else:
            orb_z = orbit_normal(cams)
            if orb_z is not None:
                up_hint = orb_z.copy()
                if len(cams) > 0 and float(np.dot(up_hint, cams.mean(axis=0) - m_cent)) < 0.0:
                    up_hint = -up_hint
                align_src = "camera orbit normal"
            else:
                _, ev = np.linalg.eigh(np.cov(centered, rowvar=False))
                spans = [float(np.ptp(centered @ ev[:, i])) for i in range(3)]
                up_hint = ev[:, int(np.argmin(spans))].copy()
                align_src = "PCA thin axis (no cameras)"
        up_hint /= max(float(np.linalg.norm(up_hint)), 1.0e-12)
        n_z = up_hint.copy()

        # Refine +Z using lowest 30% base plane (tight 15 deg gate), or dominant thin-slab plane
        # (up to 40 deg gate ONLY when the whole cloud is a thin flat slab resting on a table, e.g., an open book,
        # whose multi-elevation handheld dome pole has 20-35 deg elevation bias).
        z_proj = centered @ up_hint
        z_p30 = float(np.percentile(z_proj, 30.0))
        z_span = max(float(np.percentile(z_proj, 99.0) - np.percentile(z_proj, 1.0)), 1.0e-6)
        low_idx = np.nonzero(z_proj <= z_p30)[0]
        refined_plane = False
        if len(low_idx) >= 50:
            low_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(centered[low_idx]))
            try:
                dist_thr = max(0.02 * z_span, 1.0e-5)
                p_model, p_inl = low_pc.segment_plane(distance_threshold=dist_thr, ransac_n=3, num_iterations=1000)
                p_n = np.asarray(p_model[:3], dtype=np.float64)
                p_nl = float(np.linalg.norm(p_n))
                if p_nl > 1.0e-8 and len(p_inl) >= max(30, int(0.25 * len(low_idx))):
                    p_n /= p_nl
                    if float(np.dot(p_n, up_hint)) < 0.0:
                        p_n = -p_n
                    # Tight 15 deg gate prevents tilted/partial vertical walls from skewing +Z
                    if float(np.dot(p_n, up_hint)) >= 0.965:
                        n_z = p_n
                        align_src = f"{align_src} + base-plane refine"
                        refined_plane = True
            except Exception:
                pass

        if not refined_plane and len(centered) >= 100:
            cov_all = np.cov(centered, rowvar=False)
            ev_all, vec_all = np.linalg.eigh(cov_all)
            slab_ratio = float(ev_all[0]) / max(float(ev_all[1]), 1.0e-12)
            # Level thin flat slabs (< 0.08, up to 40 deg) and low-profile flat-bottomed objects
            # (< 0.38, e.g. computer mouse filmed handheld with 20-35 deg dome tilt),
            # STRICTLY gating low-profile objects on full azimuth coverage (max_az_gap <= 95 deg)
            # and genuinely flat height/width ratio so partial-arc boxes keep SfM camera up-axis.
            if slab_ratio < 0.38:
                slab_n = vec_all[:, 0].copy()
                slab_n /= max(float(np.linalg.norm(slab_n)), 1.0e-12)
                if float(np.dot(slab_n, up_hint)) < 0.0:
                    slab_n = -slab_n
                allow_low_profile = True
                if slab_ratio >= 0.08:
                    # Check CAMERA azimuth coverage around up_hint: partial-arc boxes (e.g. 135 deg gap)
                    # must keep SfM camera up-axis rather than tilting toward an L-shaped missing-wall PCA.
                    R_u = _rodrigues_align_to_z(up_hint)
                    az_src = (cams - m_cent) if len(cams) >= 10 else centered
                    p_u = az_src @ R_u.T
                    az_u = np.sort(np.mod(np.degrees(np.arctan2(p_u[:, 1], p_u[:, 0])), 360.0))
                    if len(az_u) >= 10:
                        gaps = np.diff(az_u)
                        wrap_g = 360.0 - (az_u[-1] - az_u[0])
                        max_az_gap = float(max(float(gaps.max()), float(wrap_g)))
                    else:
                        max_az_gap = 360.0
                    # Check aspect ratio along slab_n vs mid axis
                    s_thin = float(np.percentile(centered @ slab_n, 98) - np.percentile(centered @ slab_n, 2))
                    s_mid = float(np.percentile(centered @ vec_all[:, 1], 98) - np.percentile(centered @ vec_all[:, 1], 2))
                    allow_low_profile = (max_az_gap <= 95.0) and ((s_thin / max(s_mid, 1.0e-6)) < 0.72)
                min_cos = 0.766 if slab_ratio < 0.08 else 0.819  # 40 deg for thin slab, 35 deg for low-profile
                if allow_low_profile and float(np.dot(slab_n, up_hint)) >= min_cos:
                    n_z = slab_n
                    align_src = f"{align_src} + {'thin-slab' if slab_ratio < 0.08 else 'low-profile'} refine"

    # Step 2: Rodrigues rotation R_gravity aligning n_z strictly to (0, 0, 1)
    if len(cams) > 0:
        ref_vec = cam_up_axis if cam_up_axis is not None else (cams.mean(axis=0) - m_cent)
        if float(np.dot(n_z, ref_vec)) < 0.0:
            n_z = -n_z
            if fitted_plane_d is not None:
                fitted_plane_d = -fitted_plane_d
    R_gravity = _rodrigues_align_to_z(n_z)

    # Step 3: Transform all points immediately relative to centroid on support plane
    if support_plane is not None and fitted_plane_d is not None:
        dist_cent = float(n_z @ m_cent) + fitted_plane_d
        centroid_on_plane = m_cent - dist_cent * n_z
    else:
        p_tmp = centered @ R_gravity.T
        z_floor = float(np.percentile(p_tmp[:, 2], 0.5))
        centroid_on_plane = m_cent + z_floor * n_z

    p_grav = (pts - centroid_on_plane[None, :]) @ R_gravity.T

    # Step 4: Lock in-plane yaw angle theta around Z via 2D Minimum Area Rectangle (longer edge -> +X)
    yaw = _fit_2d_min_area_yaw(p_grav[:, :2])
    cos_y, sin_y = float(np.cos(-yaw)), float(np.sin(-yaw))
    R_z = np.array([
        [cos_y, -sin_y, 0.0],
        [sin_y,  cos_y, 0.0],
        [0.0,    0.0,   1.0],
    ], dtype=np.float64)

    R = R_z @ R_gravity
    p_can = (pts - centroid_on_plane[None, :]) @ R.T

    if float(np.ptp(p_can[:, 1])) > float(np.ptp(p_can[:, 0])):
        R_90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = R_90 @ R
        p_can = (pts - centroid_on_plane[None, :]) @ R.T

    xy_shift = np.array([
        0.5 * (float(p_can[:, 0].min()) + float(p_can[:, 0].max())),
        0.5 * (float(p_can[:, 1].min()) + float(p_can[:, 1].max())),
        0.0,
    ], dtype=np.float64)
    p_can -= xy_shift[None, :]
    z_min_can = float(p_can[:, 2].min())
    if z_min_can < 0.0 or support_plane is None:
        p_can[:, 2] -= z_min_can
        xy_shift[2] = z_min_can

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(p_can)
    if pc.has_colors():
        out.colors = pc.colors
    if pc.has_normals():
        out.normals = o3d.utility.Vector3dVector(np.asarray(pc.normals, dtype=np.float64) @ R.T)

    cams_can = ((cams - centroid_on_plane[None, :]) @ R.T) - xy_shift[None, :] if len(cams) > 0 else cams
    align_info = {
        "source": align_src,
        "up_axis_world": n_z.tolist(),
        "R": R,
        "origin_world": centroid_on_plane,
        "xy_shift": xy_shift,
    }

    print(
        f"  Single Canonical Frame ({align_src} + Rodrigues + 2D minAreaRect): "
        f"X={np.ptp(p_can[:,0]):.3f} Y={np.ptp(p_can[:,1]):.3f} "
        f"Z=[{p_can[:,2].min():.3f}, {p_can[:,2].max():.3f}]"
    )
    return out, cams_can, align_info


def _reconstruct_bpa(pc: o3d.geometry.PointCloud, diag: float, e: dict[str, Any]) -> o3d.geometry.TriangleMesh:
    if len(pc.points) < 10:
        return o3d.geometry.TriangleMesh()

    pcd = pc
    max_bpa_pts = int(e.get("bpa_max_points", 250000))
    if len(pc.points) > max_bpa_pts:
        vox = float(e.get("bpa_voxel_frac", 0.004)) * diag
        if vox > 0:
            pcd = pc.voxel_down_sample(vox)
            print(f"  BPA voxel downsample: {len(pc.points):,} -> {len(pcd.points):,}")
    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(float(e.get("normal_radius_frac", 0.02)) * diag, 1e-6),
            max_nn=int(e.get("normal_nn", 30)),
        ))

    avg = float(np.mean(pcd.compute_nearest_neighbor_distance()))
    radii = [avg * float(e.get(k, m)) for k, m in
             (("bpa_r1_mult", 1.2), ("bpa_r2_mult", 2.5), ("bpa_r3_mult", 5.0))]
    print(f"  BPA: avg_dist={avg:.5f} radii={[round(r, 5) for r in radii]}")

    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii))
    mesh = clean_mesh_topology(mesh)
    mesh.compute_vertex_normals()
    print(f"  BPA: {len(mesh.vertices):,} dinh, {len(mesh.triangles):,} tam giac")
    return mesh


def _detect_genuine_through_holes(
    obs_pts: np.ndarray,
    diag: float,
    sample_name: str,
    e: dict[str, Any],
) -> tuple[bool, str]:
    """Classify whether the object has genuine through-holes vs local textureless MVS surface gaps.

    Object-agnostic evidence gate combining two independent geometric cues:
      1. Multi-view 2D mask evidence: >= 20% of sampled masks contain interior holes >= 1% of object area.
      2. 2D through-column void evidence: projecting observed 3D points onto the canonical XY plane reveals
         an enclosed interior void with inscribed radius >= 0.045 * diag and area >= 2.5% of footprint.
    When neither cue fires, the object is solid (local MVS voids on glossy/textureless faces are bridged
    smoothly by Screened Poisson + watertight hole closing instead of punched open).
    """
    if not bool(e.get("preserve_holes", True)):
        return False, "disabled_by_config"

    from scipy.ndimage import binary_fill_holes, label
    from scipy.spatial import cKDTree

    # Cue 1: Multi-view 2D mask interior holes (authoritative when masks exist)
    masks_checked = False
    try:
        import cv2
        masks_dir = paths.sample_dir(sample_name) / "masks"
        mfiles = sorted(masks_dir.glob("frame_*.png"))
        if mfiles:
            step = max(1, len(mfiles) // 12)
            sampled = mfiles[::step][:12]
            n_hole_views = 0
            n_valid = 0
            for mf in sampled:
                im = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
                if im is None:
                    continue
                fg = im > 127
                fg_area = int(fg.sum())
                if fg_area < 100:
                    continue
                n_valid += 1
                holes = binary_fill_holes(fg) & (~fg)
                if int(holes.sum()) >= 0.01 * fg_area:
                    n_hole_views += 1
            if n_valid >= 3:
                masks_checked = True
                if (n_hole_views / float(n_valid)) >= 0.20:
                    return True, f"mask_holes={n_hole_views}/{n_valid}"
                # Solid silhouettes across >=80% of views prove any 3D gap is a textureless MVS void, not a hole
                return False, f"solid(mask_holes={n_hole_views}/{n_valid})"
    except Exception:
        pass

    # Cue 2: 2D XY through-column void geometry (fallback when multi-view masks are unavailable)
    if not masks_checked and len(obs_pts) >= 200 and diag > 1e-6:
        xy = np.asarray(obs_pts[:, :2], dtype=np.float64)
        xmin, ymin = float(xy[:, 0].min()), float(xy[:, 1].min())
        xmax, ymax = float(xy[:, 0].max()), float(xy[:, 1].max())
        if (xmax - xmin) > 1e-6 and (ymax - ymin) > 1e-6:
            res = 160
            gx = np.linspace(xmin, xmax, res)
            gy = np.linspace(ymin, ymax, res)
            xx, yy = np.meshgrid(gx, gy, indexing="ij")
            grid = np.column_stack([xx.ravel(), yy.ravel()])
            dxy, _ = cKDTree(xy).query(grid, k=1, workers=-1)
            dxy = dxy.reshape(res, res)
            occ = dxy <= 0.015 * diag
            filled = binary_fill_holes(occ)
            filled_area = max(int(filled.sum()), 1)
            void_mask = filled & (~occ)
            lbl, n_c = label(void_mask)
            max_r_frac = 0.0
            max_a_frac = 0.0
            for i in range(1, n_c + 1):
                m_i = lbl == i
                r_frac = float(dxy[m_i].max()) / diag
                a_frac = float(m_i.sum()) / float(filled_area)
                if r_frac > max_r_frac:
                    max_r_frac = r_frac
                    max_a_frac = a_frac
                if r_frac >= 0.045 and a_frac >= 0.025:
                    return True, f"2d_void(r={r_frac:.3f}D, area={a_frac:.1%})"
            return False, f"solid(max_r={max_r_frac:.3f}D, area={max_a_frac:.1%})"

    return False, "solid(insufficient_pts)"


def check_multiview_coverage_gate(
    max_angular_gap_deg: float | None,
    max_allowed_gap_deg: float = 180.0,
) -> dict[str, Any]:
    """Early-stage multi-view angular coverage gate.

    Flags samples whose largest unobserved azimuth gap exceeds ``max_allowed_gap_deg`` (default 180 deg,
    i.e., less than half a full orbit around the object) as ``insufficient_multiview_coverage`` so
    downstream stages isolate them instead of hallucinating severely distorted geometry.
    """
    if max_angular_gap_deg is None or not np.isfinite(float(max_angular_gap_deg)):
        return {
            "status": "not_evaluated",
            "passed": True,
            "isolated": False,
            "max_angular_gap_deg": None,
            "max_allowed_gap_deg": float(max_allowed_gap_deg),
        }
    gap = float(np.clip(max_angular_gap_deg, 0.0, 360.0))
    passed = gap <= float(max_allowed_gap_deg)
    return {
        "status": "passed" if passed else "insufficient_multiview_coverage",
        "passed": passed,
        "isolated": not passed,
        "max_angular_gap_deg": round(gap, 2),
        "max_allowed_gap_deg": float(max_allowed_gap_deg),
        "reason": "" if passed else f"largest_unobserved_azimuth_gap_{gap:.1f}deg_exceeds_{float(max_allowed_gap_deg):.1f}deg",
    }


def compute_viewing_sphere_coverage(
    pose_records: list[Any],
    n_az_bins: int = 12,
    n_el_bins: int = 4,
    max_allowed_gap_deg: float = 180.0,
) -> dict[str, Any]:
    """Compute active 3D viewing-sphere (azimuth x elevation) coverage feedback right after SfM.

    Returns coverage grid, largest unobserved azimuth gap, missing azimuth/elevation zones,
    coverage gate status, and actionable capture recommendations.
    """
    if not pose_records or len(pose_records) < 3:
        max_gap = 360.0
        return {
            "num_poses": len(pose_records) if pose_records else 0,
            "status": "insufficient_poses",
            "passed": False,
            "isolated": True,
            "azimuth_coverage_deg": 0.0,
            "max_angular_gap_deg": max_gap,
            "max_allowed_gap_deg": float(max_allowed_gap_deg),
            "elevation_span_deg": 0.0,
            "grid_coverage_pct": 0.0,
            "missing_sectors": [],
            "reason": "at_least_3_calibrated_poses_required",
            "recommendation": "Need at least 15-30 calibrated views orbiting around the object.",
        }

    traj = analyze_spherical_trajectory(pose_records)
    centers = np.array([r.center for r in pose_records], dtype=np.float64)
    target = np.asarray(traj.target_center, dtype=np.float64)
    up = np.asarray(traj.up_axis, dtype=np.float64)
    up /= max(float(np.linalg.norm(up)), 1.0e-12)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, up))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    axis_x = np.cross(up, ref)
    axis_x /= max(float(np.linalg.norm(axis_x)), 1.0e-12)
    axis_y = np.cross(up, axis_x)
    axis_y /= max(float(np.linalg.norm(axis_y)), 1.0e-12)

    rel = centers - target[None, :]
    horizontal_x = rel @ axis_x
    horizontal_y = rel @ axis_y
    vertical = rel @ up
    horizontal_radius = np.hypot(horizontal_x, horizontal_y)
    az_deg = np.mod(np.degrees(np.arctan2(horizontal_y, horizontal_x)), 360.0)
    el_deg = np.degrees(np.arctan2(vertical, np.maximum(horizontal_radius, 1.0e-9)))

    az_idx = np.clip((az_deg / 360.0 * n_az_bins).astype(np.int32), 0, n_az_bins - 1)
    el_lo, el_hi = -10.0, 80.0
    el_idx = np.clip(((el_deg - el_lo) / (el_hi - el_lo) * n_el_bins).astype(np.int32), 0, n_el_bins - 1)

    grid = np.zeros((n_el_bins, n_az_bins), dtype=np.int32)
    for ei, ai in zip(el_idx, az_idx):
        grid[int(ei), int(ai)] += 1

    theta_cov = float(traj.theta_cov_deg)
    max_gap = float(traj.max_angular_gap_deg)
    gate = check_multiview_coverage_gate(max_gap, max_allowed_gap_deg=max_allowed_gap_deg)

    missing_sectors: list[dict[str, Any]] = []
    az_step = 360.0 / float(n_az_bins)
    for ai in range(n_az_bins):
        if int(grid[:, ai].sum()) == 0:
            missing_sectors.append({
                "azimuth_range_deg": [round(ai * az_step, 1), round((ai + 1) * az_step, 1)],
                "severity": "critical_no_views",
            })

    el_span = float(np.percentile(el_deg, 95) - np.percentile(el_deg, 5))
    recs: list[str] = []
    if not gate["passed"]:
        recs.append(f"Missing {max_gap:.0f} deg azimuth arc (> {max_allowed_gap_deg:.0f} deg): recapture a full 360 deg orbit.")
    elif missing_sectors:
        rng_txt = ", ".join(f"{s['azimuth_range_deg'][0]:.0f}-{s['azimuth_range_deg'][1]:.0f} deg" for s in missing_sectors[:3])
        recs.append(f"Add views covering missing azimuth sector(s): {rng_txt}.")
    if el_span < 20.0:
        recs.append(f"Single-elevation capture (span={el_span:.1f} deg): add a higher 40-60 deg elevation ring for top surface.")
    if not recs:
        recs.append("Multi-view spherical coverage is well-balanced.")

    return {
        "num_poses": len(pose_records),
        "status": gate["status"],
        "passed": gate["passed"],
        "isolated": gate["isolated"],
        "azimuth_coverage_deg": round(theta_cov, 2),
        "max_angular_gap_deg": round(max_gap, 2),
        "elevation_span_deg": round(el_span, 2),
        "grid_counts": grid.tolist(),
        "grid_coverage_pct": round(float(np.mean(grid > 0) * 100.0), 1),
        "missing_sectors": missing_sectors,
        "recommendation": " ".join(recs),
    }


def export_viewing_sphere_heatmap(cov_report: dict[str, Any], out_png: Path) -> Path | None:
    """Export a 2D azimuth-vs-elevation viewing-sphere coverage heatmap PNG (CPU-only)."""
    grid_list = cov_report.get("grid_counts")
    if not grid_list:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.asarray(grid_list, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=130)
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="YlGnBu", interpolation="nearest")
    ax.set_xlabel("Azimuth Sector (0..360 deg)")
    ax.set_ylabel("Elevation Band (-10..80 deg)")
    ax.set_title(
        f"Viewing-Sphere Coverage: {cov_report.get('azimuth_coverage_deg', 0):.1f} deg "
        f"| Max Gap: {cov_report.get('max_angular_gap_deg', 360):.1f} deg | {cov_report.get('status')}"
    )
    fig.colorbar(im, ax=ax, label="Camera Views")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)
    return out_png


def _reconstruct_poisson(
    pc: o3d.geometry.PointCloud,
    diag: float,
    e: dict[str, Any],
) -> o3d.geometry.TriangleMesh:
    pcd = o3d.geometry.PointCloud(pc)
    if not pcd.has_normals() or len(pcd.normals) != len(pcd.points):
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(float(e.get("normal_radius_frac", 0.02)) * diag, 1e-6),
            max_nn=int(e.get("normal_nn", 30)),
        ))
        orient_k = min(int(e.get("orient_k", 15)), max(len(pcd.points) - 1, 1))
        if orient_k >= 3:
            pcd.orient_normals_consistent_tangent_plane(k=orient_k)

    depth = int(e.get("poisson_depth", 8))
    scale = float(e.get("poisson_scale", 1.1))
    point_weight = float(e.get("poisson_point_weight", 4.0))
    linear_fit = bool(e.get("poisson_linear_fit", True))
    print(f"  Poisson depth={depth}, scale={scale}, point_weight={point_weight}, linear_fit={linear_fit}...")

    # Use Open3D Kazhdan Screened Poisson directly (fast ~1-2s, avoids Windows OpenMP runtime
    # contention between Open3D/SciPy and PyMeshLab's bundled libiomp5md).
    mesh, dens_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, scale=scale, linear_fit=linear_fit
    )
    dens = np.asarray(dens_o3d, dtype=np.float64)

    print(f"  Poisson raw: {len(mesh.vertices):,} dinh, {len(mesh.triangles):,} tam giac")

    q = float(e.get("poisson_density_quantile", 0.0))
    if q <= 0.0:
        q = float(e.get("poisson_density_trim_percentile", 0.0)) / 100.0
    if 0.0 < q < 1.0 and len(dens) == len(mesh.vertices) and len(dens) > 0:
        dens_thr = float(np.quantile(dens, q))
        low_dens_mask = dens < dens_thr
        n_pruned = int(np.sum(low_dens_mask))
        if 0 < n_pruned < len(mesh.vertices):
            mesh.remove_vertices_by_mask(low_dens_mask)
            print(f"  Poisson density trim (q={q:.3f}, thr={dens_thr:.4f}): loai {n_pruned:,} dinh mat do thap")

    # Bounding hull clamp: keep slightly below Z_min when planar_base_cap is enabled so
    # _clip_and_cap_planar_base slices a clean on-plane loop at z_cut instead of ragged crop edges.
    bbox = pcd.get_axis_aligned_bounding_box()
    pad = float(e.get("poisson_hull_pad_frac", 0.01)) * float(np.linalg.norm(bbox.get_extent()))
    crop_min = bbox.min_bound - pad
    if not bool(e.get("planar_base_cap", True)):
        crop_min[2] = bbox.min_bound[2]
    mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(crop_min, bbox.max_bound + pad))

    # Prune any spurious flare/membrane vertices farther than data-derived distance from genuine points
    max_dist_frac = float(e.get("poisson_max_dist_frac", 0.05))
    if max_dist_frac > 0.0 and len(mesh.vertices) > 0:
        obs_pts = np.asarray(pcd.points, dtype=np.float64)
        v_mesh = np.asarray(mesh.vertices, dtype=np.float64)
        max_dist = max_dist_frac * diag
        if bool(e.get("preserve_holes", True)) and len(obs_pts) >= 5000:
            from scipy.spatial import cKDTree
            sub = obs_pts[: min(len(obs_pts), 6000)]
            d_nn2, _ = cKDTree(obs_pts).query(sub, k=2, workers=-1)
            s_bar = float(np.median(d_nn2[:, 1]))
            # Balanced membrane pruning: opens wide through-holes (spokes/hub bore) while avoiding
            # swiss-cheese holes on sparse dark matte outer rims (e.g. black rubber tires).
            max_dist = min(max_dist, max(10.0 * s_bar, 0.028 * diag))
        v_dists, _ = nn_query(obs_pts, v_mesh)
        far_mask = v_dists > max_dist
        n_far = int(np.sum(far_mask))
        if 0 < n_far < len(v_mesh):
            mesh.remove_vertices_by_mask(far_mask)
            print(f"  Poisson flare/membrane prune (>{max_dist:.4f}): removed {n_far:,} extrapolated vertices")

    # Giu moi vat the hop le (>= 5% cum lon nhat) de ho tro canh 2+ vat the khac hinh dang
    keep_ratio = float(e.get("poisson_cluster_keep_ratio", 0.05))
    mesh = clean_mesh_topology(mesh, keep_ratio=keep_ratio)

    s_iter = int(e.get("smooth_iter", 10))
    if s_iter > 0 and len(mesh.vertices) > 0:
        lam = float(e.get("smooth_lambda", 0.35))
        mu = float(e.get("smooth_mu", -0.37))
        if lam <= 0.0 or mu >= -lam:
            print(f"  [Canh bao] Tham so Taubin (lambda={lam}, mu={mu}) khong thoa man lambda > 0 va mu < -lambda")
        mesh = mesh.filter_smooth_taubin(
            number_of_iterations=s_iter,
            lambda_filter=lam,
            mu=mu,
        )

    p_iter = int(e.get("polish_iter", 0))
    if p_iter > 0 and len(mesh.vertices) > 0:
        mesh = mesh.filter_smooth_simple(number_of_iterations=p_iter)

    if pc.has_colors() and len(mesh.vertices) > 0:
        _, idx = nn_query(np.asarray(pc.points), np.asarray(mesh.vertices))
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(pc.colors)[idx])

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    print(f"  Poisson cuoi: {len(mesh.vertices):,} dinh, {len(mesh.triangles):,} tam giac")
    return mesh


def _triangulate_2d_ear_clipping(pts_2d: np.ndarray, loop_indices: list[int]) -> list[tuple[int, int, int]]:
    """Triangulate a simple 2D polygon using ear-clipping on exact boundary vertex indices."""
    m = len(loop_indices)
    if m < 3:
        return []
    if m == 3:
        return [(loop_indices[0], loop_indices[1], loop_indices[2])]

    # Compute signed 2D area to determine polygon winding (CCW > 0, CW < 0)
    poly = pts_2d[loop_indices]
    x, y = poly[:, 0], poly[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    sign = 1.0 if area2 >= 0.0 else -1.0

    rem = list(loop_indices)
    tris: list[tuple[int, int, int]] = []
    max_guard = m * m + 16
    guard = 0

    while len(rem) > 3 and guard < max_guard:
        guard += 1
        ear_found = False
        k = len(rem)
        for i in range(k):
            v_prev = rem[(i - 1) % k]
            v_curr = rem[i]
            v_next = rem[(i + 1) % k]

            a = pts_2d[v_prev]
            b = pts_2d[v_curr]
            c = pts_2d[v_next]

            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if sign * cross <= 1e-12:
                continue

            # Check no other polygon vertex lies strictly inside triangle (a, b, c)
            other_idx = [v for v in rem if v != v_prev and v != v_curr and v != v_next]
            if other_idx:
                p = pts_2d[other_idx]
                c1 = (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])
                c2 = (c[0] - b[0]) * (p[:, 1] - b[1]) - (c[1] - b[1]) * (p[:, 0] - b[0])
                c3 = (a[0] - c[0]) * (p[:, 1] - c[1]) - (a[1] - c[1]) * (p[:, 0] - c[0])
                inside = (sign * c1 >= -1e-12) & (sign * c2 >= -1e-12) & (sign * c3 >= -1e-12)
                if np.any(inside):
                    continue

            tris.append((v_prev, v_curr, v_next))
            rem.pop(i)
            ear_found = True
            break

        if not ear_found:
            # Relaxed ear fallback for near-collinear / slightly self-touching boundary
            best_i = 0
            best_val = -np.inf
            for i in range(k):
                a = pts_2d[rem[(i - 1) % k]]
                b = pts_2d[rem[i]]
                c = pts_2d[rem[(i + 1) % k]]
                cross = sign * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                if cross > best_val:
                    best_val = cross
                    best_i = i
            tris.append((rem[(best_i - 1) % k], rem[best_i], rem[(best_i + 1) % k]))
            rem.pop(best_i)

    if len(rem) == 3:
        tris.append((rem[0], rem[1], rem[2]))
    return tris


def _extract_boundary_loops(tris: np.ndarray) -> list[list[int]]:
    """Extract closed boundary half-edge loops from a triangle mesh."""
    directed: dict[tuple[int, int], int] = {}
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            directed[(u, v)] = directed.get((u, v), 0) + 1

    adj: dict[int, list[int]] = {}
    for (u, v), cnt in directed.items():
        if cnt == 1 and (v, u) not in directed:
            adj.setdefault(u, []).append(v)

    loops: list[list[int]] = []
    while adj:
        start = next(iter(adj))
        if not adj[start]:
            adj.pop(start)
            continue
        cur = adj[start].pop()
        if not adj[start]:
            adj.pop(start)
        loop = [start]
        visited_pos = {start: 0}
        while cur != start:
            if cur in visited_pos:
                # Split off inner simple sub-loop at pinch vertex
                sub_start = visited_pos[cur]
                sub_loop = loop[sub_start:]
                if len(sub_loop) >= 3:
                    loops.append(sub_loop)
                loop = loop[:sub_start]
                visited_pos = {v: i for i, v in enumerate(loop)}
            visited_pos[cur] = len(loop)
            loop.append(cur)
            if cur not in adj or not adj[cur]:
                break
            nxt = adj[cur].pop()
            if not adj[cur]:
                adj.pop(cur)
            cur = nxt
        if cur == start and len(loop) >= 3:
            loops.append(loop)
    return loops


def _polygon_signed_area_2d(pts_2d: np.ndarray, loop: list[int]) -> float:
    """Compute signed 2D area of a closed polygon loop (positive = CCW, negative = CW)."""
    if len(loop) < 3:
        return 0.0
    poly = pts_2d[loop]
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_polygon_2d(pt: np.ndarray, poly: np.ndarray) -> bool:
    """Standard ray-casting 2D point-in-polygon test."""
    px, py = float(pt[0]), float(pt[1])
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1.0e-18) + xi):
            inside = not inside
        j = i
    return inside


def _splice_holes_into_outer_loop(
    pts_2d: np.ndarray,
    outer_loop: list[int],
    hole_loops: list[list[int]],
) -> list[int]:
    """Splice enclosed 2D hole loops into an outer boundary loop via bridge edges (Eberly, 2002).

    Ensures outer_loop and hole_loops have opposite 2D winding so ear-clipping triangulates
    strictly the multiply-connected region (e.g. annulus) while leaving every hole open.
    """
    if not hole_loops:
        return list(outer_loop)

    outer_area = _polygon_signed_area_2d(pts_2d, outer_loop)
    merged = list(outer_loop)
    # Process holes from rightmost maximum X to leftmost so bridges never cross unprocessed holes
    sorted_holes = sorted(hole_loops, key=lambda h: float(np.max(pts_2d[h, 0])), reverse=True)

    for h_raw in sorted_holes:
        h_loop = list(h_raw)
        h_area = _polygon_signed_area_2d(pts_2d, h_loop)
        # Hole must have opposite winding to outer loop
        if (outer_area >= 0.0 and h_area > 0.0) or (outer_area < 0.0 and h_area < 0.0):
            h_loop = list(reversed(h_loop))

        # Pick rightmost vertex on hole, connect to nearest vertex on current merged outer polygon
        h_idx = int(np.argmax(pts_2d[h_loop, 0]))
        h_v = h_loop[h_idx]
        p_h = pts_2d[h_v]

        m_pts = pts_2d[merged]
        dists = np.linalg.norm(m_pts - p_h[None, :], axis=1)
        m_idx = int(np.argmin(dists))

        # Rotate hole loop so h_v is first, then splice bridge: ... m_v -> h_v -> ... -> h_v -> m_v ...
        h_rot = h_loop[h_idx:] + h_loop[:h_idx]
        merged = merged[: m_idx + 1] + h_rot + [h_v, merged[m_idx]] + merged[m_idx + 1 :]
    return merged


def _smooth_2d_boundary_loop(
    v_arr: np.ndarray,
    loop: list[int],
    max_shift: float,
    iterations: int = 3,
) -> None:
    """Apply volume-preserving 1D Taubin smoothing to a 2D base boundary loop in-place.

    Eliminates jagged Marching-Cubes contour teeth along z_cut while bounding every vertex's
    XY displacement to <= max_shift so corners and outer dimensions remain intact.
    """
    m = len(loop)
    if m < 6 or max_shift <= 1.0e-12 or iterations <= 0:
        return
    idx = np.asarray(loop, dtype=np.int64)
    xy0 = v_arr[idx, :2].copy()
    xy = xy0.copy()
    lam, mu = 0.35, -0.37
    for _ in range(int(iterations)):
        avg = 0.5 * (np.roll(xy, -1, axis=0) + np.roll(xy, 1, axis=0))
        xy = xy + lam * (avg - xy)
        avg = 0.5 * (np.roll(xy, -1, axis=0) + np.roll(xy, 1, axis=0))
        xy = xy + mu * (avg - xy)
    delta = xy - xy0
    d_norm = np.linalg.norm(delta, axis=1, keepdims=True)
    scale = np.minimum(1.0, float(max_shift) / np.maximum(d_norm, 1.0e-12))
    v_arr[idx, :2] = xy0 + delta * scale


def _triangulate_uniform_solid_cap(
    v_arr: np.ndarray,
    outer_loop: list[int],
    z_cut: float,
    v_offset: int,
    diag: float,
    c_arr: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[int, int, int]]]:
    """Triangulate a solid 2D planar base using interior-grid Delaunay triangulation.

    Eliminates long skinny ear-clipping sliver triangles (streaks) across wide flat bottoms by
    seeding a uniform interior lattice inside `outer_loop` before Delaunay triangulation.
    """
    from scipy.spatial import Delaunay, cKDTree

    poly_xy = v_arr[outer_loop, :2]
    if len(poly_xy) < 3:
        return [], [], []
    if len(poly_xy) <= 8:
        tris_ec = _triangulate_2d_ear_clipping(v_arr[:, :2], list(reversed(outer_loop)))
        return [], [], tris_ec

    x_min, y_min = float(poly_xy[:, 0].min()), float(poly_xy[:, 1].min())
    x_max, y_max = float(poly_xy[:, 0].max()), float(poly_xy[:, 1].max())
    span = max(x_max - x_min, y_max - y_min, 1.0e-6)
    step = max(span / 32.0, 0.018 * diag, 1.0e-5)

    extra_v: list[np.ndarray] = []
    extra_c: list[np.ndarray] = []
    extra_xy: list[np.ndarray] = []

    try:
        import cv2
        poly_f32 = poly_xy.astype(np.float32).reshape(-1, 1, 2)
        gx = np.arange(x_min + step, x_max, step)
        gy = np.arange(y_min + step, y_max, step)
        if len(gx) > 0 and len(gy) > 0:
            xx, yy = np.meshgrid(gx, gy, indexing="ij")
            cand_xy = np.column_stack([xx.ravel(), yy.ravel()])
            bnd_tree = cKDTree(poly_xy)
            d_bnd, b_idx = bnd_tree.query(cand_xy, k=1)
            for pt_xy, db, bi in zip(cand_xy, d_bnd, b_idx):
                if db < 0.55 * step:
                    continue
                if cv2.pointPolygonTest(poly_f32, (float(pt_xy[0]), float(pt_xy[1])), False) > 0:
                    extra_xy.append(pt_xy)
                    extra_v.append(np.array([pt_xy[0], pt_xy[1], z_cut], dtype=np.float64))
                    if c_arr is not None:
                        extra_c.append(c_arr[outer_loop[int(bi)]].copy())

        all_xy = np.vstack([poly_xy, np.asarray(extra_xy, dtype=np.float64)]) if extra_xy else poly_xy
        idx_map = list(outer_loop) + list(range(v_offset, v_offset + len(extra_v)))
        tri = Delaunay(all_xy)
        simplices = tri.simplices
        centroids = (all_xy[simplices[:, 0]] + all_xy[simplices[:, 1]] + all_xy[simplices[:, 2]]) / 3.0

        cap_tris: list[tuple[int, int, int]] = []
        for k in range(len(simplices)):
            cx, cy = float(centroids[k, 0]), float(centroids[k, 1])
            if cv2.pointPolygonTest(poly_f32, (cx, cy), False) < 0:
                continue
            ia, ib, ic = int(simplices[k, 0]), int(simplices[k, 1]), int(simplices[k, 2])
            cross = (all_xy[ib, 0] - all_xy[ia, 0]) * (all_xy[ic, 1] - all_xy[ia, 1]) - (
                all_xy[ib, 1] - all_xy[ia, 1]
            ) * (all_xy[ic, 0] - all_xy[ia, 0])
            if cross > 0.0:
                ib, ic = ic, ib
            cap_tris.append((idx_map[ia], idx_map[ib], idx_map[ic]))
        if cap_tris:
            return extra_v, extra_c, cap_tris
    except Exception:
        pass

    return [], [], _triangulate_2d_ear_clipping(v_arr[:, :2], list(reversed(outer_loop)))


def _triangulate_footprint_supported_cap(
    v_arr: np.ndarray,
    outer_loop: list[int],
    obs_xy: np.ndarray,
    void_thr: float,
    z_cut: float,
    v_offset: int,
    c_arr: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[int, int, int]]]:
    """Triangulate a 2D planar base strictly over XY regions supported by observed points.

    Uses Delaunay triangulation over boundary vertices plus an interior grid at spacing
    ~2 * void_thr, retaining ONLY triangles whose vertices and centroid lie inside the
    outer loop AND within `void_thr` of observed XY points. Solid objects stay 100%
    capped; objects with vertical through-holes/windows stay open all the way through.
    """
    from scipy.spatial import Delaunay, cKDTree

    poly_xy = v_arr[outer_loop, :2]
    x_min, y_min = float(poly_xy[:, 0].min()), float(poly_xy[:, 1].min())
    x_max, y_max = float(poly_xy[:, 0].max()), float(poly_xy[:, 1].max())
    step = max(0.85 * void_thr, (max(x_max - x_min, y_max - y_min)) / 90.0, 1.0e-5)

    gx = np.arange(x_min + step, x_max, step)
    gy = np.arange(y_min + step, y_max, step)
    obs_tree = cKDTree(obs_xy)

    extra_v: list[np.ndarray] = []
    extra_c: list[np.ndarray] = []
    extra_xy: list[np.ndarray] = []

    if len(gx) > 0 and len(gy) > 0:
        xx, yy = np.meshgrid(gx, gy, indexing="ij")
        cand_xy = np.column_stack([xx.ravel(), yy.ravel()])
        d_cand, _ = obs_tree.query(cand_xy, k=1, workers=-1)
        cand_xy = cand_xy[d_cand <= void_thr]
        if len(cand_xy) > 0:
            # Keep only interior grid points strictly inside outer_loop
            import cv2
            poly_f32 = poly_xy.astype(np.float32).reshape(-1, 1, 2)
            # Filter away points too close to boundary to avoid sliver triangles
            bnd_tree = cKDTree(poly_xy)
            d_bnd, _ = bnd_tree.query(cand_xy, k=1)
            for pt_xy, db in zip(cand_xy, d_bnd):
                if db < 0.45 * step:
                    continue
                if cv2.pointPolygonTest(poly_f32, (float(pt_xy[0]), float(pt_xy[1])), False) > 0:
                    extra_xy.append(pt_xy)
                    extra_v.append(np.array([pt_xy[0], pt_xy[1], z_cut], dtype=np.float64))
                    if c_arr is not None:
                        _, b_i = bnd_tree.query(pt_xy, k=1)
                        extra_c.append(c_arr[outer_loop[int(b_i)]].copy())

    all_xy = np.vstack([poly_xy, np.asarray(extra_xy, dtype=np.float64)]) if extra_xy else poly_xy
    idx_map = list(outer_loop) + list(range(v_offset, v_offset + len(extra_v)))
    if len(all_xy) < 3:
        return [], [], []

    try:
        tri = Delaunay(all_xy)
    except Exception:
        return [], [], []

    import cv2
    poly_f32 = poly_xy.astype(np.float32).reshape(-1, 1, 2)
    simplices = tri.simplices
    p0 = all_xy[simplices[:, 0]]
    p1 = all_xy[simplices[:, 1]]
    p2 = all_xy[simplices[:, 2]]
    centroids = (p0 + p1 + p2) / 3.0
    m01 = 0.5 * (p0 + p1)
    m12 = 0.5 * (p1 + p2)
    m20 = 0.5 * (p2 + p0)

    d_c, _ = obs_tree.query(centroids, k=1, workers=-1)
    d_m01, _ = obs_tree.query(m01, k=1, workers=-1)
    d_m12, _ = obs_tree.query(m12, k=1, workers=-1)
    d_m20, _ = obs_tree.query(m20, k=1, workers=-1)
    supported = (d_c <= void_thr) & (d_m01 <= void_thr) & (d_m12 <= void_thr) & (d_m20 <= void_thr)

    cap_tris: list[tuple[int, int, int]] = []
    for k in np.nonzero(supported)[0]:
        cx, cy = float(centroids[k, 0]), float(centroids[k, 1])
        if cv2.pointPolygonTest(poly_f32, (cx, cy), False) < 0:
            continue
        ia, ib, ic = int(simplices[k, 0]), int(simplices[k, 1]), int(simplices[k, 2])
        # Orient triangle normal downward (-Z) for bottom cap: CW in XY -> cross < 0
        cross = (all_xy[ib, 0] - all_xy[ia, 0]) * (all_xy[ic, 1] - all_xy[ia, 1]) - (
            all_xy[ib, 1] - all_xy[ia, 1]
        ) * (all_xy[ic, 0] - all_xy[ia, 0])
        if cross > 0.0:
            ib, ic = ic, ib
        cap_tris.append((idx_map[ia], idx_map[ib], idx_map[ic]))
    return extra_v, extra_c, cap_tris


def _clip_and_cap_planar_base(
    mesh: o3d.geometry.TriangleMesh,
    diag: float,
    e: dict[str, Any],
    obs_pts: np.ndarray | None = None,
    obs_normals: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    """Object-agnostic planar base slicing at z = z_cut + 2D ear-clipping planar triangulation + welding."""
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return mesh

    preserve_holes_pre = bool(e.get("preserve_holes", True))
    work_mesh = mesh
    if not preserve_holes_pre and obs_pts is not None and len(obs_pts) >= 50:
        # Strip unsupported downward-facing Poisson closure shells (bulges/cavities that curl
        # upward inside an occluded bottom, or concave back-sheets on thin flat objects like open books)
        # BEFORE slicing at z_cut so the planar base cap closes a single clean flat underside.
        from scipy.spatial import cKDTree

        v_pre = np.asarray(mesh.vertices, dtype=np.float64)
        t_pre = np.asarray(mesh.triangles, dtype=np.int32)
        v0, v1, v2 = v_pre[t_pre[:, 0]], v_pre[t_pre[:, 1]], v_pre[t_pre[:, 2]]
        cr = np.cross(v1 - v0, v2 - v0)
        cr_len = np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1.0e-12)
        tn_pre = cr / cr_len
        tc_pre = (v0 + v1 + v2) / 3.0

        obs_arr = np.asarray(obs_pts, dtype=np.float64)
        obs_tree_pre = cKDTree(obs_arr)
        sub_o_pre = obs_arr[: min(len(obs_arr), 4000)]
        d_nn2_pre, _ = obs_tree_pre.query(sub_o_pre, k=2, workers=-1)
        s_bar_pre = float(np.median(d_nn2_pre[:, 1]))
        unsup_thr = max(4.0 * s_bar_pre, 0.014 * diag)
        d_tc, nn_tc = obs_tree_pre.query(tc_pre, k=1, workers=-1)

        fake_bottom = (tn_pre[:, 2] < -0.25) & (d_tc > unsup_thr)
        # On thin flat-resting objects (e.g., an open book), Poisson's occluded underside sits close
        # to the observed top surface (d_tc <= unsup_thr) yet has NO downward-facing observed points.
        if obs_normals is not None and len(obs_normals) == len(obs_arr):
            z_lo_pre = float(v_pre[:, 2].min())
            h_pre = max(float(v_pre[:, 2].max() - z_lo_pre), 1.0e-6)
            obs_nz_near = np.asarray(obs_normals, dtype=np.float64)[nn_tc, 2]
            thin_occluded_back = (
                (tn_pre[:, 2] < -0.35)
                & (tc_pre[:, 2] < z_lo_pre + 0.55 * h_pre)
                & (obs_nz_near > -0.15)
            )
            fake_bottom = fake_bottom | thin_occluded_back

        n_fake = int(np.sum(fake_bottom))
        if 0 < n_fake < int(0.65 * len(t_pre)):
            tmp_m = o3d.geometry.TriangleMesh(mesh)
            tmp_m.remove_triangles_by_mask(fake_bottom)
            tmp_m.remove_unreferenced_vertices()
            tmp_m = clean_mesh_topology(tmp_m, keep_ratio=0.25)
            if len(tmp_m.triangles) >= 50:
                work_mesh = tmp_m
                print(
                    f"  Stripped {n_fake:,} unsupported occluded-bottom Poisson tris "
                    f"(nz<-0.25, d>{unsup_thr:.4f} or unobserved underside) prior to planar base cap"
                )

    verts = np.asarray(work_mesh.vertices, dtype=np.float64).copy()
    tris = np.asarray(work_mesh.triangles, dtype=np.int32).copy()
    has_col = work_mesh.has_vertex_colors() and len(work_mesh.vertex_colors) == len(verts)
    cols = np.asarray(work_mesh.vertex_colors, dtype=np.float64).copy() if has_col else None

    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    height = max(z_max - z_min, 1e-6)
    slice_frac = float(e.get("base_slice_frac", 0.035))

    # Guard curved/standing rolling objects (e.g. an upright wheel resting on a narrow tire tangent arc):
    # if the bottom 4% band covers < 50% of the object's major horizontal span, shrink slice_frac so we
    # do not flatten a curved circular rim into a wide horizontal flat spot.
    x_span_all = max(float(verts[:, 0].max() - verts[:, 0].min()), 1.0e-6)
    y_span_all = max(float(verts[:, 1].max() - verts[:, 1].min()), 1.0e-6)
    low_band = verts[:, 2] <= (z_min + 0.04 * height)
    if int(np.sum(low_band)) >= 10:
        low_x_ratio = float(verts[low_band, 0].max() - verts[low_band, 0].min()) / x_span_all
        low_y_ratio = float(verts[low_band, 1].max() - verts[low_band, 1].min()) / y_span_all
        if min(low_x_ratio, low_y_ratio) < 0.48 and (height / max(min(x_span_all, y_span_all), 1.0e-6)) > 1.8:
            slice_frac = min(slice_frac, 0.012)

    z_cut = z_min + slice_frac * height

    # Nudge any vertex lying exactly on z_cut upward to avoid degenerate on-plane splits
    eps = max(1e-7 * diag, 1e-9)
    on_cut = np.abs(verts[:, 2] - z_cut) <= eps
    verts[on_cut, 2] = z_cut + eps

    above = verts[:, 2] > z_cut
    new_verts = list(verts)
    new_cols = list(cols) if has_col else None
    edge_cache: dict[tuple[int, int], int] = {}

    def _get_split_vertex(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        if key in edge_cache:
            return edge_cache[key]
        p_u, p_v = verts[u], verts[v]
        t = (z_cut - p_u[2]) / (p_v[2] - p_u[2])
        p_new = p_u + t * (p_v - p_u)
        p_new[2] = z_cut
        idx_new = len(new_verts)
        new_verts.append(p_new)
        if has_col and new_cols is not None:
            new_cols.append(cols[u] + t * (cols[v] - cols[u]))
        edge_cache[key] = idx_new
        return idx_new

    out_tris: list[tuple[int, int, int]] = []
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        ab_flags = (bool(above[ia]), bool(above[ib]), bool(above[ic]))
        n_above = int(ab_flags[0]) + int(ab_flags[1]) + int(ab_flags[2])
        if n_above == 3:
            out_tris.append((ia, ib, ic))
        elif n_above == 0:
            continue
        elif n_above == 1:
            # Rotate cyclic order so first vertex is above
            if ab_flags[1]:
                ia, ib, ic = ib, ic, ia
            elif ab_flags[2]:
                ia, ib, ic = ic, ia, ib
            v_ab = _get_split_vertex(ia, ib)
            v_ac = _get_split_vertex(ia, ic)
            out_tris.append((ia, v_ab, v_ac))
        else:
            # 2 vertices above: rotate cyclic order so third vertex is below
            if not ab_flags[0]:
                ia, ib, ic = ib, ic, ia
            elif not ab_flags[1]:
                ia, ib, ic = ic, ia, ib
            v_bc = _get_split_vertex(ib, ic)
            v_ca = _get_split_vertex(ic, ia)
            out_tris.append((ia, ib, v_bc))
            out_tris.append((ia, v_bc, v_ca))

    if not out_tris:
        return mesh

    clipped = o3d.geometry.TriangleMesh()
    clipped.vertices = o3d.utility.Vector3dVector(np.asarray(new_verts, dtype=np.float64))
    clipped.triangles = o3d.utility.Vector3iVector(np.asarray(out_tris, dtype=np.int32))
    if has_col and new_cols is not None:
        clipped.vertex_colors = o3d.utility.Vector3dVector(np.asarray(new_cols, dtype=np.float64))

    clipped.remove_degenerate_triangles()
    clipped.remove_duplicated_triangles()
    clipped.remove_duplicated_vertices()
    clipped.remove_non_manifold_edges()
    clipped.remove_unreferenced_vertices()

    # Keep largest consolidated body before capping
    keep_ratio = float(e.get("poisson_cluster_keep_ratio", 0.15))
    clipped = clean_mesh_topology(clipped, keep_ratio=keep_ratio)

    v_arr = np.asarray(clipped.vertices, dtype=np.float64)
    t_arr = np.asarray(clipped.triangles, dtype=np.int32)
    c_arr = (
        np.asarray(clipped.vertex_colors, dtype=np.float64)
        if clipped.has_vertex_colors() and len(clipped.vertex_colors) == len(v_arr)
        else None
    )
    loops = _extract_boundary_loops(t_arr)

    extra_verts: list[np.ndarray] = []
    extra_cols: list[np.ndarray] = []
    cap_tris: list[tuple[int, int, int]] = []
    plane_tol = max(1e-3 * diag, 1e-4)
    v_offset = len(v_arr)
    preserve_holes = bool(e.get("preserve_holes", True))
    hole_min_area_frac = float(e.get("hole_min_area_frac", 0.02))

    # Separate on-plane z_cut loops from uneven lower-rim loops
    on_plane_loops: list[list[int]] = []
    uneven_loops: list[list[int]] = []
    # For thin solid objects whose occluded underside was stripped, the outer bottom rim can vary slightly
    # in Z (up to ~30% of thin height) while still forming the horizontal bottom perimeter.
    uneven_med_max = 0.30 if (not preserve_holes and height < 0.25 * diag) else 0.18
    uneven_span_max = 0.35 if (not preserve_holes and height < 0.25 * diag) else 0.15
    for loop in loops:
        z_vals = v_arr[loop, 2]
        z_dev = float(np.max(np.abs(z_vals - z_cut)))
        if z_dev <= plane_tol:
            on_plane_loops.append(loop)
        elif (
            float(np.median(z_vals)) <= z_min + uneven_med_max * height
            and float(z_vals.max() - z_vals.min()) <= uneven_span_max * height
        ):
            # Only drop near-horizontal low loops onto z_cut; never extrude tall vertical wall holes
            # down to the floor (which creates stretched vertical curtain streaks).
            uneven_loops.append(loop)

    # For thin solid objects whose occluded underside was stripped (e.g. an open book),
    # if the flat z_cut loops cover < 25% of the XY footprint, promote the single largest
    # horizontal-footprint boundary loop (>= 50% XY bbox area) as the outer underside rim.
    if not preserve_holes and height < 0.25 * diag and loops:
        bbox_xy_area = max(
            (float(v_arr[:, 0].max() - v_arr[:, 0].min())) * (float(v_arr[:, 1].max() - v_arr[:, 1].min())),
            1.0e-9,
        )
        capped_xy = sum(
            abs(_polygon_signed_area_2d(v_arr[:, :2], lp)) for lp in (on_plane_loops + uneven_loops)
        )
        if capped_xy < 0.25 * bbox_xy_area:
            best_lp = max(loops, key=lambda lp: abs(_polygon_signed_area_2d(v_arr[:, :2], lp)))
            if (
                abs(_polygon_signed_area_2d(v_arr[:, :2], best_lp)) >= 0.50 * bbox_xy_area
                and best_lp not in on_plane_loops
                and best_lp not in uneven_loops
            ):
                uneven_loops.append(best_lp)

    # Compute data-derived 2D footprint void threshold when observed points are available
    obs_xy: np.ndarray | None = None
    void_thr = 0.0
    if preserve_holes and obs_pts is not None and len(obs_pts) >= 50:
        from scipy.spatial import cKDTree
        obs_xy = np.asarray(obs_pts[:, :2], dtype=np.float64)
        sub_o = obs_pts[: min(len(obs_pts), 6000)]
        d_nn2, _ = cKDTree(obs_pts).query(sub_o, k=2, workers=-1)
        s_bar = float(np.median(d_nn2[:, 1]))
        void_thr = max(4.5 * s_bar, 0.012 * diag)

    if on_plane_loops:
        if preserve_holes and obs_xy is not None and void_thr > 0.0:
            # Footprint-supported base capping: only caps regions with actual observed support above/at z_cut,
            # automatically leaving through-holes / spoke windows open even when they sit above z_cut.
            areas_abs = [abs(_polygon_signed_area_2d(v_arr[:, :2], lp)) for lp in on_plane_loops]
            order = sorted(range(len(on_plane_loops)), key=lambda idx: areas_abs[idx], reverse=True)
            parent_of: dict[int, int] = {}
            for pos_c in range(len(order)):
                ci = order[pos_c]
                pt_test = v_arr[on_plane_loops[ci][0], :2]
                for pos_p in range(pos_c - 1, -1, -1):
                    pi = order[pos_p]
                    if _point_in_polygon_2d(pt_test, v_arr[on_plane_loops[pi], :2]):
                        parent_of[ci] = pi
                        break

            for oi in order:
                if oi in parent_of:
                    continue
                ev, ec, ct = _triangulate_footprint_supported_cap(
                    v_arr, on_plane_loops[oi], obs_xy, void_thr, z_cut, v_offset, c_arr=c_arr
                )
                extra_verts.extend(ev)
                extra_cols.extend(ec)
                cap_tris.extend(ct)
                v_offset += len(ev)
        elif preserve_holes and len(on_plane_loops) >= 2:
            # Classify on-plane loops into outer perimeters vs enclosed inner through-holes
            areas_abs = [abs(_polygon_signed_area_2d(v_arr[:, :2], lp)) for lp in on_plane_loops]
            order = sorted(range(len(on_plane_loops)), key=lambda idx: areas_abs[idx], reverse=True)
            parent_of: dict[int, int] = {}
            for pos_c in range(len(order)):
                ci = order[pos_c]
                pt_test = v_arr[on_plane_loops[ci][0], :2]
                for pos_p in range(pos_c - 1, -1, -1):
                    pi = order[pos_p]
                    if _point_in_polygon_2d(pt_test, v_arr[on_plane_loops[pi], :2]):
                        parent_of[ci] = pi
                        break

            holes_by_outer: dict[int, list[list[int]]] = {}
            noise_inner: list[list[int]] = []
            for ci, pi in parent_of.items():
                area_ratio = areas_abs[ci] / max(areas_abs[pi], 1.0e-12)
                if area_ratio >= hole_min_area_frac:
                    holes_by_outer.setdefault(pi, []).append(on_plane_loops[ci])
                else:
                    noise_inner.append(on_plane_loops[ci])

            for oi in order:
                if oi in parent_of:
                    continue
                outer_rev = list(reversed(on_plane_loops[oi]))
                enc_holes = holes_by_outer.get(oi, [])
                if enc_holes:
                    spliced = _splice_holes_into_outer_loop(v_arr[:, :2], outer_rev, enc_holes)
                    cap_tris.extend(_triangulate_2d_ear_clipping(v_arr[:, :2], spliced))
                    print(f"  Planar base cap: preserved {len(enc_holes)} genuine inner through-hole(s) on z_cut")
                else:
                    cap_tris.extend(_triangulate_2d_ear_clipping(v_arr[:, :2], outer_rev))

            for nl in noise_inner:
                cap_tris.extend(_triangulate_2d_ear_clipping(v_arr[:, :2], list(reversed(nl))))
        else:
            # Cap only outermost non-nested loops on z_cut to avoid double-sheet base artifacts
            areas_abs = [abs(_polygon_signed_area_2d(v_arr[:, :2], lp)) for lp in on_plane_loops]
            order = sorted(range(len(on_plane_loops)), key=lambda idx: areas_abs[idx], reverse=True)
            parent_of: dict[int, int] = {}
            for pos_c in range(len(order)):
                ci = order[pos_c]
                pt_test = v_arr[on_plane_loops[ci][0], :2]
                for pos_p in range(pos_c - 1, -1, -1):
                    pi = order[pos_p]
                    if _point_in_polygon_2d(pt_test, v_arr[on_plane_loops[pi], :2]):
                        parent_of[ci] = pi
                        break
            for oi in order:
                if oi in parent_of:
                    continue
                loop = on_plane_loops[oi]
                _smooth_2d_boundary_loop(v_arr, loop, max_shift=0.008 * diag, iterations=3)
                ev, ec, ct = _triangulate_uniform_solid_cap(
                    v_arr, loop, z_cut, v_offset, diag, c_arr=c_arr
                )
                extra_verts.extend(ev)
                extra_cols.extend(ec)
                cap_tris.extend(ct)
                v_offset += len(ev)

    for loop in uneven_loops:
        m_loop = len(loop)
        proj_indices: list[int] = []
        for vi in loop:
            p_proj = v_arr[vi].copy()
            p_proj[2] = z_cut
            extra_verts.append(p_proj)
            if c_arr is not None:
                extra_cols.append(c_arr[vi].copy())
            proj_indices.append(v_offset)
            v_offset += 1
        for i in range(m_loop):
            u_top = loop[i]
            v_top = loop[(i + 1) % m_loop]
            u_bot = proj_indices[i]
            v_bot = proj_indices[(i + 1) % m_loop]
            cap_tris.append((v_top, u_top, u_bot))
            cap_tris.append((v_top, u_bot, v_bot))
        all_v = np.vstack([v_arr, np.asarray(extra_verts, dtype=np.float64)])
        all_c = np.vstack([c_arr, np.asarray(extra_cols, dtype=np.float64)]) if (c_arr is not None and extra_cols) else c_arr
        if preserve_holes and obs_xy is not None and void_thr > 0.0:
            ev, ec, ct = _triangulate_footprint_supported_cap(
                all_v, proj_indices, obs_xy, void_thr, z_cut, v_offset, c_arr=all_c
            )
            extra_verts.extend(ev)
            extra_cols.extend(ec)
            cap_tris.extend(ct)
            v_offset += len(ev)
        else:
            ev, ec, ct = _triangulate_uniform_solid_cap(
                all_v, proj_indices, z_cut, v_offset, diag, c_arr=all_c
            )
            extra_verts.extend(ev)
            extra_cols.extend(ec)
            cap_tris.extend(ct)
            v_offset += len(ev)

    if cap_tris:
        if extra_verts:
            v_arr = np.vstack([v_arr, np.asarray(extra_verts, dtype=np.float64)])
            clipped.vertices = o3d.utility.Vector3dVector(v_arr)
            if c_arr is not None and extra_cols:
                c_arr = np.vstack([c_arr, np.asarray(extra_cols, dtype=np.float64)])
                clipped.vertex_colors = o3d.utility.Vector3dVector(c_arr)
        all_tris = np.vstack([t_arr, np.asarray(cap_tris, dtype=np.int32)])
        clipped.triangles = o3d.utility.Vector3iVector(all_tris)
        clipped.remove_degenerate_triangles()
        clipped.remove_duplicated_triangles()
        clipped.remove_non_manifold_edges()
        clipped.remove_unreferenced_vertices()
        print(f"  Planar base cap (z_cut={z_cut:.4f}): +{len(cap_tris):,} cap tris, watertight={is_mesh_watertight(clipped)}")

    return clipped


def _denoise_verified_planar_faces(
    pc: o3d.geometry.PointCloud,
    diag: float,
    e: dict[str, Any],
) -> o3d.geometry.PointCloud:
    """Flatten MVS depth-noise ripples strictly on verified canonical planar faces while preserving ribs/edges.

    Object-agnostic and data-driven:
      - Iteratively tests dominant RANSAC planes inside the canonical frame.
      - Accepts a plane ONLY when it has large support (>= 5.5% of cloud), tight normal consensus
        (median |n_i . n_p| >= 0.86), tight planar thickness (MAD <= 0.009 * diag), and aligns
        with a canonical principal axis (max(|n_p|) >= 0.94), leaving curved domes/tires untouched.
      - Softly projects only normal-aligned inliers (|n_i . n_p| >= 0.85) toward the fitted plane,
        preserving 90-deg edges, stepped ribs, latches, and recessed handles at full sharpness.
    """
    if not bool(e.get("planar_face_denoise_enable", True)) or len(pc.points) < 1000 or not pc.has_normals():
        return pc

    pts = np.asarray(pc.points, dtype=np.float64).copy()
    nrms = np.asarray(pc.normals, dtype=np.float64).copy()
    n_total = len(pts)
    dist_thr = float(e.get("planar_denoise_dist_frac", 0.018)) * diag
    min_pts = max(800, int(float(e.get("planar_denoise_min_ratio", 0.055)) * n_total))
    blend = float(e.get("planar_denoise_strength", 0.80))

    rem = np.arange(n_total, dtype=np.int64)
    n_planes = 0
    n_projected = 0

    for _ in range(8):
        if len(rem) < min_pts:
            break
        sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[rem]))
        try:
            model, inl = sub.segment_plane(
                distance_threshold=max(dist_thr, 1.0e-5), ransac_n=3, num_iterations=800
            )
        except Exception:
            break
        if len(inl) < min_pts:
            break

        g_inl = rem[inl]
        n_p = np.asarray(model[:3], dtype=np.float64)
        n_len = float(np.linalg.norm(n_p))
        if n_len < 1.0e-8:
            break
        n_p /= n_len
        d_p = float(model[3]) / n_len

        dots = nrms[g_inl] @ n_p
        cos_med = float(np.median(np.abs(dots)))
        d_inl = pts[g_inl] @ n_p + d_p
        mad_d = float(np.median(np.abs(d_inl))) * 1.4826
        axis_aligned = float(np.max(np.abs(n_p))) >= 0.94

        if cos_med >= 0.86 and mad_d <= 0.009 * diag and axis_aligned:
            # Project ONLY points whose local normal agrees with the flat face (protects edges/ribs)
            aligned_local = np.abs(dots) >= 0.85
            if int(np.sum(aligned_local)) >= min_pts // 2:
                idx_proj = g_inl[aligned_local]
                d_proj = d_inl[aligned_local]
                sgn = np.where(dots[aligned_local] >= 0.0, 1.0, -1.0)
                pts[idx_proj] -= (blend * d_proj)[:, None] * n_p[None, :]
                new_n = (1.0 - blend) * nrms[idx_proj] + blend * (sgn[:, None] * n_p[None, :])
                new_n /= np.maximum(np.linalg.norm(new_n, axis=1, keepdims=True), 1.0e-12)
                nrms[idx_proj] = new_n
                n_planes += 1
                n_projected += len(idx_proj)

        keep_rem = np.ones(len(rem), dtype=bool)
        keep_rem[inl] = False
        rem = rem[keep_rem]

    if n_planes > 0:
        pc.points = o3d.utility.Vector3dVector(pts)
        pc.normals = o3d.utility.Vector3dVector(nrms)
        print(
            f"  Planar-face MVS denoising: flattened {n_planes} verified flat face(s) "
            f"({n_projected:,}/{n_total:,} inliers, strength={blend:.2f}; edges/ribs preserved)"
        )
    return pc


def _filter_pre_poisson_stray_outliers(
    pc: o3d.geometry.PointCloud,
    diag: float,
    e: dict[str, Any],
    point_conf: np.ndarray | None = None,
) -> tuple[o3d.geometry.PointCloud, np.ndarray | None]:
    """Remove stray floating specks, orphaned nubs, and protruding micro-spikes right before Poisson.

    Runs after Visual Hull, MLS Monge, Symmetry completion, and Bilateral Normal Smoothing so any
    stray cluster introduced or orphaned during those stages is stripped cleanly without cutting
    valid connected geometry (spokes, handles, or crisp 90-deg edges).
    """
    if not bool(e.get("pre_poisson_stray_filter", True)):
        return pc, point_conf

    pts = np.asarray(pc.points, dtype=np.float64)
    n_start = len(pts)
    if n_start < 200 or diag <= 1.0e-6:
        return pc, point_conf

    from scipy.spatial import cKDTree as _cKDTree

    keep_idx = np.arange(n_start, dtype=np.int64)
    cur = pc

    # Compute robust median 1-NN spacing for scale-adaptive radius / DBSCAN thresholds
    d_nn, _ = _cKDTree(pts).query(pts, k=min(4, n_start), workers=-1)
    s_1nn = float(np.median(d_nn[:, 1])) if d_nn.ndim == 2 and d_nn.shape[1] > 1 else 0.004 * diag

    # 1. Scale-floored statistical outlier removal: protects sparser Visual Hull / Symmetry
    #    patches (~0.010-0.018*diag spacing) while stripping true sparse floating specks (>0.025*diag).
    n_sor = n_ror = n_db = n_spk = 0
    sor_ratio = float(e.get("pre_poisson_sor_std_ratio", 2.8))
    if sor_ratio > 0.0 and len(cur.points) >= 100:
        c_pts0 = np.asarray(cur.points, dtype=np.float64)
        k_sor = min(16, len(c_pts0))
        d_sor, _ = _cKDTree(c_pts0).query(c_pts0, k=k_sor, workers=-1)
        mean_d = d_sor[:, 1:].mean(axis=1)
        thr_sor = max(float(mean_d.mean()) + sor_ratio * float(mean_d.std()), 0.025 * diag)
        ok_sor = mean_d <= thr_sor
        if np.any(~ok_sor) and int(np.sum(ok_sor)) >= int(0.95 * len(c_pts0)):
            n_sor = int(np.sum(~ok_sor))
            sel = np.nonzero(ok_sor)[0]
            keep_idx = keep_idx[sel]
            cur = cur.select_by_index(sel)

    # 2. Gentle radius outlier removal (strips isolated 1-3 pt stray specks, preserves sparser filled patches)
    r_ror = min(max(5.0 * s_1nn, 0.020 * diag), 0.06 * diag)
    if len(cur.points) >= 100:
        cur_ror, ind_ror = cur.remove_radius_outlier(nb_points=4, radius=r_ror)
        if len(ind_ror) >= int(0.95 * len(cur.points)):
            n_ror = len(cur.points) - len(ind_ror)
            keep_idx = keep_idx[np.asarray(ind_ror, dtype=np.int64)]
            cur = cur_ror

    # 3. Connected-component guard (drops ONLY tiny disconnected floating nubs < min_cluster_frac
    #    that are genuinely detached in 3D space > 0.035*diag from the main surface, preserving
    #    valid Symmetry / Visual Hull void-fill patches sitting directly inside MVS surface gaps)
    min_c_frac = float(e.get("pre_poisson_min_cluster_frac", 0.005))
    eps_db = min(max(6.0 * s_1nn, 0.025 * diag), 0.055 * diag)
    if len(cur.points) >= 200 and min_c_frac > 0.0:
        labels = np.asarray(cur.cluster_dbscan(eps=eps_db, min_points=4, print_progress=False))
        valid_lbl = labels >= 0
        if np.any(valid_lbl):
            uniq, counts = np.unique(labels[valid_lbl], return_counts=True)
            min_cnt = max(20, int(round(min_c_frac * len(cur.points))))
            kept_lbls = set(int(u) for u, c in zip(uniq, counts) if int(c) >= min_cnt)
            if not kept_lbls:
                kept_lbls = {int(uniq[int(np.argmax(counts))])}
            c_pts_db = np.asarray(cur.points, dtype=np.float64)
            main_mask = np.isin(labels, list(kept_lbls))
            if np.any(main_mask) and np.any(~main_mask):
                main_pts = c_pts_db[main_mask]
                main_lo = main_pts.min(axis=0)
                main_hi = main_pts.max(axis=0)
                main_tree = _cKDTree(main_pts)
                for u, c in zip(uniq, counts):
                    ui = int(u)
                    if ui in kept_lbls:
                        continue
                    sub_pts = c_pts_db[labels == ui]
                    d_to_main, _ = main_tree.query(sub_pts, k=1, workers=-1)
                    in_bbox_frac = float(
                        np.mean(np.all((sub_pts >= main_lo[None, :]) & (sub_pts <= main_hi[None, :]), axis=1))
                    )
                    # Keep surface-adjacent fill patches OR substantial interior void-fill patches
                    # (e.g. Symmetry/Visual Hull patches bridging a wide MVS gap inside the object AABB).
                    # Drop genuinely detached floating nubs outside the main surface.
                    if float(np.percentile(d_to_main, 25.0)) <= 0.035 * diag or (
                        int(c) >= 100 and in_bbox_frac >= 0.85
                    ):
                        kept_lbls.add(ui)
            c_mask = np.isin(labels, list(kept_lbls))
            # Also retain sparse surface-adjacent fill points labeled -1 by DBSCAN (within 0.035*diag
            # of main surface), while still dropping genuinely detached floating specks (> 0.035*diag).
            noise_idx = np.nonzero(labels < 0)[0]
            if len(noise_idx) > 0 and np.any(main_mask):
                d_noise, _ = main_tree.query(c_pts_db[noise_idx], k=1, workers=-1)
                c_mask[noise_idx[d_noise <= 0.035 * diag]] = True
            if int(np.sum(c_mask)) >= int(0.95 * len(cur.points)) and int(np.sum(c_mask)) < len(cur.points):
                n_db = len(cur.points) - int(np.sum(c_mask))
                sel = np.nonzero(c_mask)[0]
                keep_idx = keep_idx[sel]
                cur = cur.select_by_index(sel)

    # 4. Local surface-plane, normal-deviation & isotropic error-blob guard
    #    Distinguishes real sharp creases (anisotropic planar ridges) from protruding MVS pimples/blobs.
    if cur.has_normals() and len(cur.normals) == len(cur.points) and len(cur.points) >= 100:
        c_pts = np.asarray(cur.points, dtype=np.float64)
        c_nrm = np.asarray(cur.normals, dtype=np.float64)
        k_loc = min(25, len(c_pts))
        d_nbr, nbr_i = _cKDTree(c_pts).query(c_pts, k=k_loc, workers=-1)
        nbr_cent = c_pts[nbr_i].mean(axis=1)
        nbr_nrm = c_nrm[nbr_i].mean(axis=1)
        nbr_nl = np.linalg.norm(nbr_nrm, axis=1, keepdims=True)
        nbr_nrm_u = nbr_nrm / np.maximum(nbr_nl, 1.0e-8)
        plane_dev = np.abs(np.einsum("ij,ij->i", c_pts - nbr_cent, nbr_nrm_u))
        n_agree = np.einsum("ij,ij->i", c_nrm, nbr_nrm_u)
        max_n_deg = float(e.get("pre_poisson_normal_consistency_deg", 65.0))
        cos_n_thr = float(np.cos(np.deg2rad(np.clip(max_n_deg, 20.0, 120.0))))
        bad_spike = (plane_dev > 0.025 * diag) & (n_agree < 0.25)
        # Prune inverted/divergent cauliflower wisps & sparse floating noise
        bad_spike |= (plane_dev > 0.008 * diag) & (n_agree < cos_n_thr)
        dens_sigma = float(e.get("pre_poisson_density_mad_sigma", 3.5))
        if dens_sigma > 0.0 and d_nbr.shape[1] >= 4:
            mean_d = d_nbr[:, 1:].mean(axis=1)
            med_d = float(np.median(mean_d))
            mad_d = max(1.4826 * float(np.median(np.abs(mean_d - med_d))), 1.0e-9)
            bad_spike |= (mean_d > med_d + dens_sigma * mad_d) & (n_agree < 0.70)

        # Secondary check for compact isotropic MVS error blobs (high plane deviation + 3D ball scatter)
        cand_blob = np.nonzero((~bad_spike) & (plane_dev > 0.015 * diag))[0]
        if len(cand_blob) > 0 and len(cand_blob) <= int(0.10 * len(c_pts)):
            for bi in cand_blob:
                loc_p = c_pts[nbr_i[bi]]
                loc_c = loc_p - loc_p.mean(axis=0, keepdims=True)
                ev = np.linalg.eigvalsh((loc_c.T @ loc_c) / float(len(loc_p)))
                ev = np.maximum(ev, 1.0e-12)
                # Real crease/edge has small ev[0]/ev[1]; isotropic noise pimple has ev[0]/ev[1] > 0.35
                if (ev[0] / ev[1]) > 0.35 and n_agree[bi] < 0.65:
                    bad_spike[bi] = True

        if np.any(bad_spike) and int(np.sum(~bad_spike)) >= int(0.88 * len(c_pts)):
            n_spk = int(np.sum(bad_spike))
            sel = np.nonzero(~bad_spike)[0]
            keep_idx = keep_idx[sel]
            cur = cur.select_by_index(sel)

    # 5. Optional outer-silhouette protrusion/nub trim before Poisson (removes protruding extra lumps/ears
    #    on the XY silhouette before meshing so downstream smoothing never blurs them into real details).
    n_sil = 0
    if bool(e.get("pre_poisson_silhouette_trim_enable", False)) and len(cur.points) >= 500:
        from scipy import ndimage as _ndi
        c_pts = np.asarray(cur.points, dtype=np.float64)
        x_lo, x_hi = float(c_pts[:, 0].min()), float(c_pts[:, 0].max())
        x_span = max(x_hi - x_lo, 1.0e-6)
        n_xb = 28
        xb = np.clip(((c_pts[:, 0] - x_lo) / x_span * (n_xb - 1)).astype(np.int32), 0, n_xb - 1)
        y_hi_p = np.full(n_xb, np.nan, dtype=np.float64)
        y_lo_p = np.full(n_xb, np.nan, dtype=np.float64)
        for b in range(n_xb):
            mb = xb == b
            if int(np.sum(mb)) >= 30:
                y_hi_p[b] = float(np.percentile(c_pts[mb, 1], 97.5))
                y_lo_p[b] = float(np.percentile(c_pts[mb, 1], 2.5))
        val_x = np.isfinite(y_hi_p) & np.isfinite(y_lo_p)
        if int(np.sum(val_x)) >= 6:
            xg = np.arange(n_xb, dtype=np.float64)
            y_hi_s = _ndi.median_filter(np.interp(xg, xg[val_x], y_hi_p[val_x]), size=5, mode="nearest")
            y_lo_s = _ndi.median_filter(np.interp(xg, xg[val_x], y_lo_p[val_x]), size=5, mode="nearest")
            xf = np.clip((c_pts[:, 0] - x_lo) / x_span * (n_xb - 1), 0.0, float(n_xb - 1))
            y_hi_v = np.interp(xf, xg, y_hi_s)
            y_lo_v = np.interp(xf, xg, y_lo_s)
            sil_margin = float(e.get("pre_poisson_silhouette_margin_frac", 0.018)) * diag
            out_nub = (c_pts[:, 1] > y_hi_v + sil_margin) | (c_pts[:, 1] < y_lo_v - sil_margin)
            if np.any(out_nub) and int(np.sum(~out_nub)) >= int(0.95 * len(c_pts)):
                n_sil = int(np.sum(out_nub))
                sel = np.nonzero(~out_nub)[0]
                keep_idx = keep_idx[sel]
                cur = cur.select_by_index(sel)

    n_removed = n_start - len(cur.points)
    if n_removed > 0:
        print(
            f"  Pre-Poisson stray filter (sor=-{n_sor:,}, ror=-{n_ror:,}, dbscan=-{n_db:,}, spike=-{n_spk:,}, sil=-{n_sil:,}): "
            f"{n_start:,} -> {len(cur.points):,} pts (-{n_removed:,} stray/nub pts)"
        )
    out_conf = point_conf[keep_idx] if (point_conf is not None and len(point_conf) == n_start) else point_conf
    return cur, out_conf


def _rectify_pre_poisson_normals(
    pc: o3d.geometry.PointCloud,
    diag: float,
    has_through_holes: bool = False,
) -> o3d.geometry.PointCloud:
    """Rectify inverted normal pockets right before Poisson to prevent flank craters and blister bumps.

    Two object-agnostic passes:
      1. k-NN neighborhood sign consensus (all objects): flips isolated/pocket normals contradicting
         their local 25-NN tangent neighborhood.
      2. Solid-shell outward consistency (solid objects only, ``has_through_holes=False``): flips
         strongly inward-pointing outer-shell pockets relative to the object's interior medial axis
         while preserving genuine concave recesses whose neighborhood normals are coherent.
    """
    if not pc.has_normals() or len(pc.points) < 200 or diag <= 1.0e-6:
        return pc

    from scipy.spatial import cKDTree as _cKDTree

    pts = np.asarray(pc.points, dtype=np.float64)
    nrms = np.asarray(pc.normals, dtype=np.float64).copy()
    n_len = np.linalg.norm(nrms, axis=1, keepdims=True)
    nrms /= np.maximum(n_len, 1.0e-12)

    k_nn = min(25, len(pts))
    tree = _cKDTree(pts)
    _, nbr_i = tree.query(pts, k=k_nn, workers=-1)

    total_flipped = 0

    # Pass 1: Local k-NN sign consensus (2 passes)
    for _ in range(2):
        nbr_mean = nrms[nbr_i].mean(axis=1)
        nbr_coherence = np.linalg.norm(nbr_mean, axis=1)
        nbr_u = nbr_mean / np.maximum(nbr_coherence[:, None], 1.0e-12)
        contradict = (np.einsum("ij,ij->i", nrms, nbr_u) < 0.0) & (nbr_coherence > 0.20)
        n_flip = int(np.sum(contradict))
        if n_flip == 0:
            break
        nrms[contradict] = -nrms[contradict]
        total_flipped += n_flip

    # Pass 2: Solid-shell medial-axis outward consistency (NEVER applied to through-hole objects)
    if not has_through_holes:
        x_lo, x_hi = float(pts[:, 0].min()), float(pts[:, 0].max())
        x_span = max(x_hi - x_lo, 1.0e-6)
        y_med = float(np.median(pts[:, 1]))
        z_ref = float(np.percentile(pts[:, 2], 25.0))
        ref_x = np.clip(pts[:, 0], x_lo + 0.15 * x_span, x_hi - 0.15 * x_span)
        medial_pt = np.column_stack([ref_x, np.full(len(pts), y_med), np.full(len(pts), z_ref)])
        v_out = pts - medial_pt
        v_out_len = np.linalg.norm(v_out, axis=1, keepdims=True)
        v_out_u = v_out / np.maximum(v_out_len, 1.0e-12)

        r_dot = np.einsum("ij,ij->i", nrms, v_out_u)
        nbr_mean = nrms[nbr_i].mean(axis=1)
        nbr_coherence = np.linalg.norm(nbr_mean, axis=1)
        # Flip strongly inward flank pockets AND coherent inverted endcaps on solid shells
        # (a solid convex/dome endcap pointing strictly inward toward the medial axis causes
        # Screened Poisson to carve a deep concave cavity right into the nose/tail).
        r_p80 = float(np.percentile(v_out_len[:, 0], 80.0))
        z_p10 = float(np.percentile(pts[:, 2], 10.0))
        inv_endcap = (pts[:, 2] >= z_p10) & (
            ((pts[:, 0] >= x_hi - 0.18 * x_span) & (nrms[:, 0] < -0.15))
            | ((pts[:, 0] <= x_lo + 0.18 * x_span) & (nrms[:, 0] > 0.15))
            | (r_dot < -0.38)
        )
        inward_bad = ((r_dot < -0.25) & ((nbr_coherence < 0.85) | (v_out_len[:, 0] >= r_p80))) | inv_endcap
        n_inward = int(np.sum(inward_bad))
        if n_inward > 0:
            nrms[inward_bad] = -nrms[inward_bad]
            total_flipped += n_inward
            # One final local consensus cleanup after medial flip
            nbr_mean2 = nrms[nbr_i].mean(axis=1)
            nbr_coh2 = np.linalg.norm(nbr_mean2, axis=1)
            nbr_u2 = nbr_mean2 / np.maximum(nbr_coh2[:, None], 1.0e-12)
            fix2 = (np.einsum("ij,ij->i", nrms, nbr_u2) < 0.0) & (nbr_coh2 > 0.25)
            if np.any(fix2):
                nrms[fix2] = -nrms[fix2]
                total_flipped += int(np.sum(fix2))

    if total_flipped > 0:
        pc.normals = o3d.utility.Vector3dVector(nrms)
        print(f"  Pre-Poisson normal rectification: rectified {total_flipped:,} inverted normal(s)")
    return pc


def _inject_solid_base_boundary_condition(
    pc: o3d.geometry.PointCloud,
    diag: float,
    e: dict[str, Any],
) -> tuple[o3d.geometry.PointCloud, float]:
    """Inject smooth-footprint flat-base + lower-perimeter skirt boundary conditions before Poisson.

    Object-agnostic formulation for solid objects resting on a flat support plane (`Z ~ 0`):
      1. Builds a 2D XY occupied footprint mask, morphologically closes & fills interior gaps,
         and applies Gaussian level-set smoothing so lower perimeter walls stay smooth.
      2. Seeds uniform flat underside points at `z_base = percentile(z, 1.5)` inside the eroded
         footprint with exact outward downward normal `(0, 0, -1)`.
      3. Along the outer 2D perimeter where the lowest locally observed wall point hovers above
         `z_base + 1.5 * step` (occluded lower walls), seeds vertical skirt points down to
         `z_base` with outward horizontal normals derived from `-grad(smooth_occ)`.
    """
    from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes, gaussian_filter, minimum_filter

    pts = np.asarray(pc.points, dtype=np.float64)
    if len(pts) < 100 or not pc.has_normals():
        z0 = float(np.percentile(pts[:, 2], 1.5)) if len(pts) > 0 else 0.0
        return pc, z0
    nrms = np.asarray(pc.normals, dtype=np.float64)
    has_col = pc.has_colors() and len(pc.colors) == len(pts)
    cols = np.asarray(pc.colors, dtype=np.float64) if has_col else None

    xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    if (xmax - xmin) < 1.0e-6 or (ymax - ymin) < 1.0e-6:
        return pc, float(pts[:, 2].min())

    grid_res = int(e.get("solid_base_footprint_res", 160))
    step = max((xmax - xmin) / float(grid_res), (ymax - ymin) / float(grid_res), 1.0e-5)
    z_min_raw = float(pts[:, 2].min())
    z_span_obs = max(float(pts[:, 2].max()) - z_min_raw, 1.0e-6)
    z_base_pct = float(e.get("solid_base_z_percentile", 0.0))
    if z_base_pct > 0.0:
        # Close right at the real underside contact rim (e.g. P2) and drop stray low floaters
        # below the contact plane so low-belly objects (e.g. mouse) never extrude a thick pedestal.
        z_contact = float(np.percentile(pts[:, 2], z_base_pct))
        keep_above = pts[:, 2] >= (z_contact - 0.008 * z_span_obs)
        if int(np.sum(keep_above)) >= int(0.90 * len(pts)):
            pts = pts[keep_above]
            nrms = nrms[keep_above]
            if cols is not None:
                cols = cols[keep_above]
        z_min_obs = z_contact
        z_base = z_contact - max(0.006 * z_span_obs, 0.5 * step)
    else:
        z_min_obs = z_min_raw
        # Place z_base strictly below the lowest observed surface (e.g. a recessed book spine)
        # so the observed top surface (+Z) can NEVER dip below the flat bottom BC (-Z) and punch a pinhole.
        z_base = z_min_obs - max(0.015 * z_span_obs, step)
    gx = np.arange(xmin, xmax + 0.5 * step, step)
    gy = np.arange(ymin, ymax + 0.5 * step, step)
    nx, ny = len(gx), len(gy)
    ix = np.clip(np.round((pts[:, 0] - xmin) / step).astype(int), 0, nx - 1)
    iy = np.clip(np.round((pts[:, 1] - ymin) / step).astype(int), 0, ny - 1)

    occ_full = np.zeros((nx, ny), dtype=bool)
    occ_full[ix, iy] = True
    occ_full = binary_fill_holes(binary_closing(occ_full, iterations=6))

    # Optional gentle perimeter inset (for tapered curved objects whose belly is wider than
    # the base contact pad) avoids a protruding pedestal lip without chopping curved overhanging tails.
    erode_iters = max(0, int(e.get("solid_base_erode_iters", 0)))
    if erode_iters > 0:
        occ_er = binary_erosion(occ_full, iterations=erode_iters)
        occ = occ_er if int(np.sum(occ_er)) >= int(0.50 * int(np.sum(occ_full))) else occ_full
    else:
        occ = occ_full
    # Smooth the 2D footprint contour strongly (sigma=3.0) so overhanging bumps/latches
    # do not create corrugated vertical curtain ripples along the lower skirt.
    occ = gaussian_filter(occ.astype(np.float64), sigma=3.0) >= 0.5
    occ = binary_fill_holes(occ)
    occ_in = binary_erosion(occ, iterations=1)

    bi, bj = np.nonzero(occ_in)
    if len(bi) < 10:
        return pc, z_base
    base_pts = np.column_stack([gx[bi], gy[bj], np.full(len(bi), z_base, dtype=np.float64)])
    base_nrms = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float64), (len(bi), 1))

    z_min_grid = np.full((nx, ny), np.inf, dtype=np.float64)
    np.minimum.at(z_min_grid, (ix, iy), pts[:, 2])
    z_low_local = minimum_filter(z_min_grid, size=7)
    perim = occ & (~occ_in)
    sm_occ = gaussian_filter(occ.astype(np.float64), sigma=3.5)
    grad_x, grad_y = np.gradient(sm_occ)
    # Cap skirt height from config (default 60% H for tall boxes/jars; <= 14% H for low-belly curved objects
    # like a mouse so the underside never extrudes a thick vertical pedestal block).
    max_skirt_frac = float(np.clip(e.get("solid_base_max_skirt_frac", 0.60), 0.02, 0.75))
    z_skirt_max = z_min_obs + max_skirt_frac * z_span_obs

    skirt_p_list: list[np.ndarray] = []
    skirt_n_list: list[np.ndarray] = []
    pi, pj = np.nonzero(perim)
    for i, j in zip(pi, pj):
        zl = float(z_low_local[i, j])
        if not np.isfinite(zl):
            zl = z_skirt_max
        else:
            zl = min(zl, z_skirt_max)
        if zl > z_base + 1.5 * step:
            zs = np.arange(z_base + step, zl, step)
            if len(zs) > 0:
                gnx, gny = float(-grad_x[i, j]), float(-grad_y[i, j])
                gn = max(float(np.hypot(gnx, gny)), 1.0e-9)
                skirt_p_list.append(
                    np.column_stack([
                        np.full(len(zs), gx[i], dtype=np.float64),
                        np.full(len(zs), gy[j], dtype=np.float64),
                        zs,
                    ])
                )
                skirt_n_list.append(
                    np.tile(np.array([gnx / gn, gny / gn, 0.0], dtype=np.float64), (len(zs), 1))
                )

    add_p_all = [pts, base_pts] + skirt_p_list
    add_n_all = [nrms, base_nrms] + skirt_n_list
    p_comb = np.vstack(add_p_all)
    n_comb = np.vstack(add_n_all)

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(p_comb)
    out.normals = o3d.utility.Vector3dVector(n_comb)
    if cols is not None:
        n_syn = len(p_comb) - len(pts)
        _, nn_idx = nn_query(pts, p_comb[len(pts):])
        out.colors = o3d.utility.Vector3dVector(np.vstack([cols, cols[nn_idx]]))

    n_skirt = sum(len(s) for s in skirt_p_list)
    print(
        f"  Solid base boundary condition (z_base={z_base:.4f}): "
        f"+{len(base_pts):,} flat base + {n_skirt:,} lower-skirt pts -> {len(p_comb):,} pts"
    )
    return out, z_base


def discover_object_symmetries(
    pts: np.ndarray,
    diag: float,
    min_overlap: float = 0.82,
    inlier_frac: float = 0.035,
    p50_max_frac: float = 0.025,
    rotational_orders: tuple[int, ...] = (2, 3, 4, 6),
) -> dict[str, Any]:
    """Automatically discover verified mirror (X, Y) and rotational (C_n) symmetries on a canonical Z-up point cloud.

    Never forces symmetry on asymmetric objects: each candidate transform is accepted ONLY when
    its nearest-neighbor overlap >= ``min_overlap`` within ``inlier_frac * diag`` and median error <= ``p50_max_frac * diag``.
    """
    from scipy.spatial import cKDTree

    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 120 or diag <= 1.0e-6:
        return {"verified_mirrors": [], "verified_rotations": [], "center_xy": [0.0, 0.0], "details": {}}

    sub_n = min(len(p), 6000)
    sub_idx = np.linspace(0, len(p) - 1, sub_n, dtype=np.int64)
    p_sub = p[sub_idx]
    tree = cKDTree(p)

    p_lo = np.percentile(p, 2.0, axis=0)
    p_hi = np.percentile(p, 98.0, axis=0)
    cx = 0.5 * float(p_lo[0] + p_hi[0])
    cy = 0.5 * float(p_lo[1] + p_hi[1])
    thr = float(inlier_frac) * diag

    verified_mirrors: list[int] = []
    verified_rotations: list[int] = []
    details: dict[str, Any] = {}

    for ax, c_val, name in ((0, cx, "mirror_X"), (1, cy, "mirror_Y")):
        q = p_sub.copy()
        q[:, ax] = 2.0 * c_val - q[:, ax]
        d, _ = tree.query(q, k=1, workers=-1)
        ov = float(np.mean(d <= thr))
        p50 = float(np.median(d) / diag)
        ok = (ov >= float(min_overlap)) and (p50 <= float(p50_max_frac))
        details[name] = {"axis": ax, "overlap": round(ov, 4), "p50_frac": round(p50, 5), "verified": ok}
        if ok:
            verified_mirrors.append(ax)

    for order in rotational_orders:
        if int(order) < 2:
            continue
        ang = 2.0 * np.pi / float(order)
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        dx = p_sub[:, 0] - cx
        dy = p_sub[:, 1] - cy
        q = p_sub.copy()
        q[:, 0] = cx + ca * dx - sa * dy
        q[:, 1] = cy + sa * dx + ca * dy
        d, _ = tree.query(q, k=1, workers=-1)
        ov = float(np.mean(d <= thr))
        p50 = float(np.median(d) / diag)
        ok = (ov >= float(min_overlap)) and (p50 <= float(p50_max_frac))
        details[f"rot_C{order}"] = {"order": int(order), "overlap": round(ov, 4), "p50_frac": round(p50, 5), "verified": ok}
        if ok:
            verified_rotations.append(int(order))

    return {
        "verified_mirrors": verified_mirrors,
        "verified_rotations": verified_rotations,
        "center_xy": [round(cx, 5), round(cy, 5)],
        "details": details,
    }


def _apply_verified_symmetry_completion(
    pc: o3d.geometry.PointCloud,
    diag: float,
    e: dict[str, Any],
) -> tuple[o3d.geometry.PointCloud, np.ndarray]:
    """Complete occluded surface gaps via ICP-verified discrete rotational (C_n) or mirror symmetry.

    Object-agnostic and evidence-gated:
      - Tests candidate C_n rotations around canonical +Z and bilateral mirrors (X, Y).
      - Accepts a symmetry transform ONLY if ICP overlap on observed points >= `symmetry_min_overlap`.
      - Injects points strictly into genuine voids (distance > gap_thr), preserving all observed
        points (confidence = 1.0) and all genuine through-holes (holes map onto holes).
    """
    pts = np.asarray(pc.points, dtype=np.float64)
    n_obs = len(pts)
    conf_obs = np.ones(n_obs, dtype=np.float64)
    if not bool(e.get("symmetry_completion_enable", False)) or n_obs < 200:
        return pc, conf_obs

    from scipy.spatial import cKDTree

    obs_tree = cKDTree(pts)
    sub_n = min(n_obs, 8000)
    sub_idx = np.linspace(0, n_obs - 1, sub_n, dtype=np.int64)
    sub_pts = pts[sub_idx]
    d_nn2, _ = obs_tree.query(sub_pts, k=2, workers=-1)
    s_bar = float(np.median(d_nn2[:, 1]))

    inlier_thr = max(
        float(e.get("symmetry_inlier_spacing_mult", 6.0)) * s_bar,
        float(e.get("symmetry_inlier_diag_frac", 0.025)) * diag,
    )
    gap_thr = max(
        float(e.get("symmetry_gap_spacing_mult", 6.0)) * s_bar,
        float(e.get("symmetry_gap_diag_frac", 0.025)) * diag,
    )
    min_overlap = float(e.get("symmetry_min_overlap", 0.75))
    max_added = int(round(float(e.get("symmetry_max_added_ratio", 0.50)) * n_obs))
    orders = [int(o) for o in e.get("symmetry_rotational_orders", [2, 3, 4, 6]) if int(o) >= 2]

    def _fit_axis_kasa(ax_idx: int) -> tuple[np.ndarray, float, np.ndarray, bool]:
        """Fit Kasa outer-rim circle in the plane perpendicular to canonical axis `ax_idx`."""
        u_ax, v_ax = [a for a in (0, 1, 2) if a != ax_idx]
        uv_all = pts[:, [u_ax, v_ax]]
        uv_mid = 0.5 * (uv_all.min(axis=0) + uv_all.max(axis=0))
        uv_c = uv_all - uv_mid[None, :]
        r_all = np.linalg.norm(uv_c, axis=1)
        r95 = float(np.percentile(r_all, 95)) if n_obs > 0 else 1.0
        center = np.zeros(3, dtype=np.float64)
        center[u_ax] = float(uv_mid[0])
        center[v_ax] = float(uv_mid[1])
        center[ax_idx] = float(np.median(pts[:, ax_idx]))
        r_ref_loc = max(r95, 1e-6)
        outer_uv = uv_c[r_all > 0.80 * r95]
        if len(outer_uv) >= 30:
            A_kasa = np.column_stack([2.0 * outer_uv[:, 0], 2.0 * outer_uv[:, 1], np.ones(len(outer_uv))])
            b_kasa = outer_uv[:, 0] ** 2 + outer_uv[:, 1] ** 2
            sol, *_ = np.linalg.lstsq(A_kasa, b_kasa, rcond=None)
            cu_k, cv_k = float(sol[0]), float(sol[1])
            r_fit_sq = float(sol[2]) + cu_k * cu_k + cv_k * cv_k
            if r_fit_sq > 1e-10:
                r_fit = float(np.sqrt(r_fit_sq))
                rad_res = np.abs(np.linalg.norm(outer_uv - np.array([cu_k, cv_k]), axis=1) - r_fit)
                if float(np.median(rad_res)) < 0.15 * r_fit and np.hypot(cu_k, cv_k) < 0.35 * diag:
                    center[u_ax] = float(uv_mid[0]) + cu_k
                    center[v_ax] = float(uv_mid[1]) + cv_k
                    r_ref_loc = r_fit
        r_sub_loc = np.linalg.norm(sub_pts[:, [u_ax, v_ax]] - center[[u_ax, v_ax]], axis=1)
        in_mask = (r_sub_loc > 0.12 * r_ref_loc) & (r_sub_loc < 0.72 * r_ref_loc)
        has_in = float(np.mean(in_mask)) >= 0.08
        return center, r_ref_loc, in_mask, has_in

    def _rot_matrix_axis(ax_idx: int, ang: float) -> np.ndarray:
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        if ax_idx == 2:
            return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        if ax_idx == 1:
            return np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)
        return np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)

    # Choose candidate rotational symmetry axes: prioritize circular cross-section axes
    # (e.g. an upright standing wheel around Y or flat disc around Z) over non-circular axes.
    ext_all = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1.0e-6)
    circular_axes: list[int] = []
    other_axes: list[int] = []
    for ax_cand in (2, 1, 0):
        u_a, v_a = [a for a in (0, 1, 2) if a != ax_cand]
        circ_ratio = min(float(ext_all[u_a]), float(ext_all[v_a])) / max(float(ext_all[u_a]), float(ext_all[v_a]))
        is_circular = circ_ratio >= 0.72 and (ax_cand == 2 or float(ext_all[ax_cand]) < 0.70 * max(float(ext_all[u_a]), float(ext_all[v_a])))
        if is_circular:
            circular_axes.append(ax_cand)
        elif ax_cand == 2:
            other_axes.append(ax_cand)
    cand_rot_axes = circular_axes + other_axes

    pc_obs_sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sub_pts))
    has_nrm = pc.has_normals() and len(pc.normals) == n_obs
    has_col = pc.has_colors() and len(pc.colors) == n_obs
    nrms = np.asarray(pc.normals, dtype=np.float64) if has_nrm else None
    cols = np.asarray(pc.colors, dtype=np.float64) if has_col else None

    def _verify_icp(
        cand_sub: np.ndarray,
        inner_mask_loc: np.ndarray,
        has_inner_loc: bool,
        ax_idx: int = 2,
        max_refine_deg: float = 12.0,
        max_tilt_deg: float = 7.5,
        max_shift_frac: float = 0.04,
    ) -> tuple[float, float, float, float, float, np.ndarray]:
        pc_c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cand_sub))
        reg = o3d.pipelines.registration.registration_icp(
            pc_c,
            pc_obs_sub,
            max_correspondence_distance=2.0 * inlier_thr,
            init=np.eye(4),
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
        )
        T = np.asarray(reg.transformation, dtype=np.float64).copy()
        # Reject if ICP drifted far from the tested symmetry transform (prevents ghost/double overlays!)
        cos_ang = np.clip(0.5 * (float(np.trace(T[:3, :3])) - 1.0), -1.0, 1.0)
        refine_deg = float(np.degrees(np.arccos(cos_ang)))
        axis_tilt_deg = float(np.degrees(np.arccos(np.clip(float(T[ax_idx, ax_idx]), -1.0, 1.0))))
        if refine_deg > max_refine_deg or axis_tilt_deg > max_tilt_deg or float(np.linalg.norm(T[:3, 3])) > max_shift_frac * diag:
            return 0.0, 0.0, 0.0, 1.0, 1.0, np.eye(4, dtype=np.float64)
        # Clamp axial shift so completed segments stay flush with the canonical support/axial plane
        T[ax_idx, 3] = float(np.clip(T[ax_idx, 3], -0.02 * diag, 0.02 * diag))
        aligned = (cand_sub @ T[:3, :3].T) + T[:3, 3]
        d_to_obs, _ = obs_tree.query(aligned, k=1, workers=-1)
        g_ov = float(np.mean(d_to_obs <= inlier_thr))
        i_ov = float(np.mean(d_to_obs[inner_mask_loc] <= inlier_thr)) if has_inner_loc else g_ov
        p50_frac = float(np.percentile(d_to_obs, 50.0)) / max(diag, 1.0e-6)
        p95_frac = float(np.percentile(d_to_obs, 95.0)) / max(diag, 1.0e-6)
        # Require BOTH global perimeter and interior structure (spokes/ribs/cutouts) to agree
        eff_ov = min(g_ov, i_ov) if has_inner_loc else g_ov
        return eff_ov, g_ov, i_ov, p50_frac, p95_frac, T

    max_shift_frac = float(e.get("symmetry_max_shift_frac", 0.04))
    solid_max_p95_frac = float(e.get("symmetry_solid_max_p95_frac", 0.018))

    # Build axis Kasa/center cache; when a circular axis exists (e.g. an upright spoked wheel),
    # evaluate inner spoke/interior structure on that circular plane for ALL candidates so a
    # non-circular 180-deg flip cannot mask mismatched spokes.
    axis_cache: dict[int, tuple[np.ndarray, float, np.ndarray, bool]] = {}
    for ax_idx in set(cand_rot_axes) | {2}:
        axis_cache[ax_idx] = _fit_axis_kasa(ax_idx)
    primary_circ_ax = circular_axes[0] if circular_axes else None
    circ_in_mask = axis_cache[primary_circ_ax][2] if primary_circ_ax is not None else None
    circ_has_in = axis_cache[primary_circ_ax][3] if primary_circ_ax is not None else False

    # 1. Evaluate discrete rotational symmetries C_n AND bilateral mirrors (mirror_X, mirror_Y)
    #    on equal footing using both overlap AND tight geometric surface error (P50 / P95).
    #    This prevents an oval solid object (like an ergonomic mouse or latched box) from picking
    #    a loose 180-deg front-to-back C_2@Z over its exact left-to-right bilateral mirror.
    best_kind = "none"  # "rot" | "mirror"
    best_order = 0
    best_axis = 2
    best_score = -1.0e9
    best_stats = (0.0, 0.0, 1.0, 1.0)
    best_mirror_T = np.eye(4, dtype=np.float64)

    for ax_idx in cand_rot_axes:
        rot_c_ax, _r_ref_ax, in_mask_ax, has_in_ax = axis_cache[ax_idx]
        eval_in_mask = circ_in_mask if (primary_circ_ax is not None and circ_has_in) else in_mask_ax
        eval_has_in = circ_has_in if (primary_circ_ax is not None and circ_has_in) else has_in_ax
        for n_ord in sorted(orders):
            ang = 2.0 * np.pi / float(n_ord)
            R_ax = _rot_matrix_axis(ax_idx, ang)
            cand_sub = ((sub_pts - rot_c_ax) @ R_ax.T) + rot_c_ax
            eff_ov, g_ov, i_ov, p50_f, p95_f, _ = _verify_icp(
                cand_sub, eval_in_mask, eval_has_in, ax_idx=ax_idx, max_shift_frac=max_shift_frac
            )
            if eff_ov < min_overlap:
                continue
            is_circ_higher = (ax_idx in circular_axes) and (n_ord >= 3)
            if not is_circ_higher and primary_circ_ax is None and p95_f > solid_max_p95_frac:
                continue
            bonus = 0.25 if is_circ_higher else 0.0
            score_cand = eff_ov - 6.0 * p50_f - 1.5 * p95_f + bonus
            if score_cand > best_score + 0.003:
                best_score = score_cand
                best_kind = "rot"
                best_order = n_ord
                best_axis = ax_idx
                best_stats = (g_ov, i_ov, p50_f, p95_f)

    # Bilateral mirrors across X=cx or Y=cy evaluated in the SAME competition.
    # For non-circular objects, use the canonical bounding-box midpoint rather than a Kasa
    # circle center (a missing corner bite biases circle fits away from the true mirror plane).
    rot_c_m = (
        axis_cache[primary_circ_ax][0]
        if primary_circ_ax is not None
        else 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    )
    in_m = circ_in_mask if (primary_circ_ax is not None and circ_has_in) else axis_cache[2][2]
    has_in_m = circ_has_in if (primary_circ_ax is not None and circ_has_in) else axis_cache[2][3]
    for m_ax in (0, 1):
        mir_sub = sub_pts.copy()
        mir_sub[:, m_ax] = 2.0 * rot_c_m[m_ax] - mir_sub[:, m_ax]
        eff_m, g_m, i_m, p50_m, p95_m, T_m = _verify_icp(
            mir_sub, in_m, has_in_m, ax_idx=m_ax, max_shift_frac=max_shift_frac
        )
        if eff_m < min_overlap:
            continue
        if primary_circ_ax is None and p95_m > solid_max_p95_frac:
            continue
        score_m = eff_m - 6.0 * p50_m - 1.5 * p95_m
        if score_m > best_score + 0.003:
            best_score = score_m
            best_kind = "mirror"
            best_order = 2
            best_axis = m_ax
            best_stats = (g_m, i_m, p50_m, p95_m)
            best_mirror_T = T_m

    rot_center, _r_ref, inner_mask, has_inner_struct = axis_cache[best_axis if best_kind == "rot" else (primary_circ_ax if primary_circ_ax is not None else 2)]
    axis_names = {0: "X", 1: "Y", 2: "Z"}

    add_pts_list: list[np.ndarray] = []
    add_nrms_list: list[np.ndarray] = []
    add_cols_list: list[np.ndarray] = []
    sym_label = "none"

    def _circular_non_ghost_mask(
        cand_pts: np.ndarray,
        ref_pts: np.ndarray,
        center: np.ndarray,
        c_ax: int,
        r_fit: float,
    ) -> np.ndarray:
        """Prevent circular C_n symmetry from creating a floating ghost ring outside already-observed rim sectors.

        Partitions the circular plane (u, v) into 72 angular sectors (5 deg each). In any sector
        where the observed outer rim is already well-captured (r_p95 >= 0.85 * r_fit), rejects
        shifted rotated points protruding beyond the observed sector envelope. Missing sectors
        (r_p95 < 0.85 * r_fit) remain unconstrained up to global r_obs_96 so genuine notches fill cleanly.
        """
        u_a, v_a = [a for a in (0, 1, 2) if a != c_ax]
        du_ref = ref_pts[:, u_a] - center[u_a]
        dv_ref = ref_pts[:, v_a] - center[v_a]
        r_ref_all = np.hypot(du_ref, dv_ref)
        ang_ref = np.arctan2(dv_ref, du_ref)
        n_bins = 72
        bin_ref = np.clip(((ang_ref + np.pi) / (2.0 * np.pi) * n_bins).astype(np.int64), 0, n_bins - 1)
        r_global_cap = float(np.percentile(r_ref_all, 96.0)) + 0.002 * diag
        bin_cap = np.full(n_bins, r_global_cap, dtype=np.float64)
        for b in range(n_bins):
            rb = r_ref_all[bin_ref == b]
            if len(rb) >= 20:
                rb95 = float(np.percentile(rb, 95.0))
                if rb95 >= 0.85 * r_fit:
                    bin_cap[b] = min(r_global_cap, rb95 + 0.002 * diag)

        du_c = cand_pts[:, u_a] - center[u_a]
        dv_c = cand_pts[:, v_a] - center[v_a]
        r_c = np.hypot(du_c, dv_c)
        ang_c = np.arctan2(dv_c, du_c)
        bin_c = np.clip(((ang_c + np.pi) / (2.0 * np.pi) * n_bins).astype(np.int64), 0, n_bins - 1)
        ax_lo = float(np.percentile(ref_pts[:, c_ax], 0.5)) - 0.01 * diag
        ax_hi = float(np.percentile(ref_pts[:, c_ax], 99.5)) + 0.01 * diag
        return (r_c <= bin_cap[bin_c]) & (cand_pts[:, c_ax] >= ax_lo) & (cand_pts[:, c_ax] <= ax_hi)

    if best_kind == "rot" and best_order >= 2:
        ax_tag = "" if best_axis == 2 else f"@{axis_names[best_axis]}"
        sym_label = (
            f"C_{best_order}{ax_tag} (global={best_stats[0]:.1%}, inner={best_stats[1]:.1%}, "
            f"p50={best_stats[2]:.4f}D, p95={best_stats[3]:.4f}D)"
        )
        r_fit_ba = axis_cache[best_axis][1]
        eff_gap_thr = min(gap_thr, 0.015 * diag) if (best_axis in circular_axes and best_order >= 3) else gap_thr

        for k in range(1, best_order):
            ang = 2.0 * np.pi * float(k) / float(best_order)
            R_ax = _rot_matrix_axis(best_axis, ang)
            cand_sub_k = ((sub_pts - rot_center) @ R_ax.T) + rot_center
            eval_in = circ_in_mask if (primary_circ_ax is not None and circ_has_in) else inner_mask
            eval_has_in = circ_has_in if (primary_circ_ax is not None and circ_has_in) else has_inner_struct
            eff_k, _, _, _, _, T_k = _verify_icp(
                cand_sub_k, eval_in, eval_has_in, ax_idx=best_axis, max_shift_frac=max_shift_frac
            )
            if eff_k < min_overlap:
                continue
            R_tot = T_k[:3, :3] @ R_ax
            rot_pts = ((pts - rot_center) @ R_ax.T) + rot_center
            cand_pts = (rot_pts @ T_k[:3, :3].T) + T_k[:3, 3][None, :]
            d_obs, _ = obs_tree.query(cand_pts, k=1, workers=-1)
            gap_mask = d_obs > eff_gap_thr
            if best_axis in circular_axes and best_order >= 3:
                gap_mask &= _circular_non_ghost_mask(cand_pts, pts, rot_center, best_axis, r_fit_ba)
            if np.any(gap_mask):
                add_pts_list.append(cand_pts[gap_mask])
                if nrms is not None:
                    add_nrms_list.append(nrms[gap_mask] @ R_tot.T)
                if cols is not None:
                    add_cols_list.append(cols[gap_mask])
    elif best_kind == "mirror":
        sym_label = (
            f"mirror_{axis_names[best_axis]} (global={best_stats[0]:.1%}, inner={best_stats[1]:.1%}, "
            f"p50={best_stats[2]:.4f}D, p95={best_stats[3]:.4f}D)"
        )
        cand_pts = pts.copy()
        cand_pts[:, best_axis] = 2.0 * rot_c_m[best_axis] - cand_pts[:, best_axis]
        cand_pts = (cand_pts @ best_mirror_T[:3, :3].T) + best_mirror_T[:3, 3][None, :]
        d_obs, _ = obs_tree.query(cand_pts, k=1, workers=-1)
        gap_mask = d_obs > gap_thr
        if np.any(gap_mask):
            add_pts_list.append(cand_pts[gap_mask])
            if nrms is not None:
                cand_n = nrms[gap_mask].copy()
                cand_n[:, best_axis] *= -1.0
                add_nrms_list.append(cand_n @ best_mirror_T[:3, :3].T)
            if cols is not None:
                add_cols_list.append(cols[gap_mask])

    if not add_pts_list:
        print(f"  Symmetry completion: no verified tight symmetry >= {min_overlap:.0%} (skipped)")
        return pc, conf_obs

    add_pts = np.vstack(add_pts_list)
    add_nrms = np.vstack(add_nrms_list) if add_nrms_list else None
    add_cols = np.vstack(add_cols_list) if add_cols_list else None

    if len(add_pts) > max_added > 0:
        keep_idx = np.linspace(0, len(add_pts) - 1, max_added, dtype=np.int64)
        add_pts = add_pts[keep_idx]
        if add_nrms is not None:
            add_nrms = add_nrms[keep_idx]
        if add_cols is not None:
            add_cols = add_cols[keep_idx]

    comb_pts = np.vstack([pts, add_pts])
    comb_nrms = np.vstack([nrms, add_nrms]) if (nrms is not None and add_nrms is not None) else nrms
    comb_cols = np.vstack([cols, add_cols]) if (cols is not None and add_cols is not None) else cols
    total_added = len(add_pts)

    # Strict Dihedral orthogonal cascade:
    #   Only cascade when a circular axis exists AND the secondary symmetry ALSO passes strict
    #   translation (<= 3.5% diag), inner spoke overlap (>= min_overlap), and radial non-protrusion bounds.
    if bool(e.get("symmetry_cascade_orthogonal", True)) and primary_circ_ax is not None:
        if best_kind == "rot" and best_order >= 3 and best_axis in circular_axes:
            orth_tree = cKDTree(comb_pts)
            orth_sub_n = min(len(comb_pts), 8000)
            orth_sub_idx = np.linspace(0, len(comb_pts) - 1, orth_sub_n, dtype=np.int64)
            orth_sub = comb_pts[orth_sub_idx]
            orth_pc_sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(orth_sub))
            u_ca, v_ca = [a for a in (0, 1, 2) if a != best_axis]
            r_s_ca = np.linalg.norm(orth_sub[:, [u_ca, v_ca]] - rot_center[[u_ca, v_ca]], axis=1)
            r_ref_ca = axis_cache[best_axis][1]
            in_ca = (r_s_ca > 0.12 * r_ref_ca) & (r_s_ca < 0.72 * r_ref_ca)
            has_in_ca = float(np.mean(in_ca)) >= 0.08
            r_obs_98 = float(np.percentile(np.linalg.norm(pts[:, [u_ca, v_ca]] - rot_center[[u_ca, v_ca]], axis=1), 98.5))
            ax_lo = float(np.percentile(pts[:, best_axis], 0.5)) - 0.01 * diag
            ax_hi = float(np.percentile(pts[:, best_axis], 99.5)) + 0.01 * diag

            # Test bilateral mirrors perpendicular to the circular plane first (preserves front vs back hub!)
            best_o_score = -1.0e9
            best_o_spec = None
            for m_ax in (u_ca, v_ca):
                cand_o = orth_sub.copy()
                cand_o[:, m_ax] = 2.0 * rot_center[m_ax] - cand_o[:, m_ax]
                reg_o = o3d.pipelines.registration.registration_icp(
                    o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cand_o)),
                    orth_pc_sub,
                    max_correspondence_distance=2.0 * inlier_thr,
                    init=np.eye(4),
                    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
                )
                T_o = np.asarray(reg_o.transformation, dtype=np.float64).copy()
                cos_o = np.clip(0.5 * (float(np.trace(T_o[:3, :3])) - 1.0), -1.0, 1.0)
                if float(np.degrees(np.arccos(cos_o))) > 10.0 or float(np.linalg.norm(T_o[:3, 3])) > 0.035 * diag:
                    continue
                al_o = (cand_o @ T_o[:3, :3].T) + T_o[:3, 3]
                d_o, _ = orth_tree.query(al_o, k=1, workers=-1)
                g_o_ov = float(np.mean(d_o <= inlier_thr))
                i_o_ov = float(np.mean(d_o[in_ca] <= inlier_thr)) if has_in_ca else g_o_ov
                eff_o = min(g_o_ov, i_o_ov) if has_in_ca else g_o_ov
                p50_o = float(np.percentile(d_o, 50.0)) / max(diag, 1.0e-6)
                if eff_o >= min_overlap and (eff_o - 6.0 * p50_o) > best_o_score:
                    best_o_score = eff_o - 6.0 * p50_o
                    best_o_spec = ("mirror", m_ax, T_o, g_o_ov, i_o_ov)

            if best_o_spec is not None:
                _, m_ax, T_o, g_o_ov, i_o_ov = best_o_spec
                cand_o_all = comb_pts.copy()
                cand_o_all[:, m_ax] = 2.0 * rot_center[m_ax] - cand_o_all[:, m_ax]
                cand_o_all = (cand_o_all @ T_o[:3, :3].T) + T_o[:3, 3][None, :]
                d_all_o, _ = orth_tree.query(cand_o_all, k=1, workers=-1)
                r_co = np.linalg.norm(cand_o_all[:, [u_ca, v_ca]] - rot_center[[u_ca, v_ca]], axis=1)
                g_o = (
                    (d_all_o > min(gap_thr, 0.015 * diag))
                    & (r_co <= 1.015 * r_obs_98)
                    & (cand_o_all[:, best_axis] >= ax_lo)
                    & (cand_o_all[:, best_axis] <= ax_hi)
                )
                if np.any(g_o):
                    ap_o = cand_o_all[g_o]
                    an_o = None
                    if comb_nrms is not None:
                        cn_o = comb_nrms[g_o].copy()
                        cn_o[:, m_ax] *= -1.0
                        an_o = cn_o @ T_o[:3, :3].T
                    ac_o = comb_cols[g_o] if comb_cols is not None else None
                    max_orth_add = int(round(0.30 * n_obs))
                    if len(ap_o) > max_orth_add > 0:
                        ki_o = np.linspace(0, len(ap_o) - 1, max_orth_add, dtype=np.int64)
                        ap_o = ap_o[ki_o]
                        if an_o is not None:
                            an_o = an_o[ki_o]
                        if ac_o is not None:
                            ac_o = ac_o[ki_o]
                    comb_pts = np.vstack([comb_pts, ap_o])
                    if comb_nrms is not None and an_o is not None:
                        comb_nrms = np.vstack([comb_nrms, an_o])
                    if comb_cols is not None and ac_o is not None:
                        comb_cols = np.vstack([comb_cols, ac_o])
                    total_added += len(ap_o)
                    sym_label += f" + mirror_{axis_names[m_ax]} (g={g_o_ov:.1%}, i={i_o_ov:.1%})"
        elif best_order == 2:
            # Primary was a 2-fold mirror/rot; check if circular-axis C_n (n >= 3) now verifies tightly
            orth_tree = cKDTree(comb_pts)
            orth_sub_n = min(len(comb_pts), 8000)
            orth_sub_idx = np.linspace(0, len(comb_pts) - 1, orth_sub_n, dtype=np.int64)
            orth_sub = comb_pts[orth_sub_idx]
            orth_pc_sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(orth_sub))
            c_ax = primary_circ_ax
            c_cen, c_rref, _, _ = axis_cache[c_ax]
            u_a, v_a = [a for a in (0, 1, 2) if a != c_ax]
            r_s = np.linalg.norm(orth_sub[:, [u_a, v_a]] - c_cen[[u_a, v_a]], axis=1)
            c_in = (r_s > 0.12 * c_rref) & (r_s < 0.72 * c_rref)
            c_has_in = float(np.mean(c_in)) >= 0.08
            r_obs_98 = float(np.percentile(np.linalg.norm(pts[:, [u_a, v_a]] - c_cen[[u_a, v_a]], axis=1), 98.5))
            ax_lo = float(np.percentile(pts[:, c_ax], 0.5)) - 0.01 * diag
            ax_hi = float(np.percentile(pts[:, c_ax], 99.5)) + 0.01 * diag

            best_c_ord = 0
            best_c_eff = 0.0
            best_c_stats = (0.0, 0.0)
            for n_c in sorted(o for o in orders if o >= 3):
                R_c = _rot_matrix_axis(c_ax, 2.0 * np.pi / float(n_c))
                cand_c_sub = ((orth_sub - c_cen) @ R_c.T) + c_cen
                reg_c = o3d.pipelines.registration.registration_icp(
                    o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cand_c_sub)),
                    orth_pc_sub,
                    max_correspondence_distance=2.0 * inlier_thr,
                    init=np.eye(4),
                    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
                )
                T_c = np.asarray(reg_c.transformation, dtype=np.float64).copy()
                cos_c = np.clip(0.5 * (float(np.trace(T_c[:3, :3])) - 1.0), -1.0, 1.0)
                if float(np.degrees(np.arccos(cos_c))) > 10.0:
                    continue
                if float(np.degrees(np.arccos(np.clip(float(T_c[c_ax, c_ax]), -1.0, 1.0)))) > 7.5:
                    continue
                if float(np.linalg.norm(T_c[:3, 3])) > 0.035 * diag:
                    continue
                T_c[c_ax, 3] = float(np.clip(T_c[c_ax, 3], -0.02 * diag, 0.02 * diag))
                al_c = (cand_c_sub @ T_c[:3, :3].T) + T_c[:3, 3]
                d_c, _ = orth_tree.query(al_c, k=1, workers=-1)
                g_c = float(np.mean(d_c <= inlier_thr))
                i_c = float(np.mean(d_c[c_in] <= inlier_thr)) if c_has_in else g_c
                eff_c = min(g_c, i_c) if c_has_in else g_c
                if eff_c >= min_overlap and eff_c > best_c_eff + 0.005:
                    best_c_eff = eff_c
                    best_c_ord = n_c
                    best_c_stats = (g_c, i_c)
            if best_c_ord >= 3:
                c_add_p, c_add_n, c_add_c = [], [], []
                c_gap_thr = min(gap_thr, 0.015 * diag)
                for k in range(1, best_c_ord):
                    R_ck = _rot_matrix_axis(c_ax, 2.0 * np.pi * float(k) / float(best_c_ord))
                    cand_ck = ((orth_sub - c_cen) @ R_ck.T) + c_cen
                    reg_ck = o3d.pipelines.registration.registration_icp(
                        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cand_ck)),
                        orth_pc_sub,
                        max_correspondence_distance=2.0 * inlier_thr,
                        init=np.eye(4),
                        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
                    )
                    T_ck = np.asarray(reg_ck.transformation, dtype=np.float64).copy()
                    if float(np.linalg.norm(T_ck[:3, 3])) > 0.035 * diag:
                        continue
                    T_ck[c_ax, 3] = float(np.clip(T_ck[c_ax, 3], -0.02 * diag, 0.02 * diag))
                    R_tot_ck = T_ck[:3, :3] @ R_ck
                    cp_ck = (((comb_pts - c_cen) @ R_ck.T) + c_cen) @ T_ck[:3, :3].T + T_ck[:3, 3][None, :]
                    d_ck, _ = orth_tree.query(cp_ck, k=1, workers=-1)
                    gm_ck = (d_ck > c_gap_thr) & _circular_non_ghost_mask(cp_ck, comb_pts, c_cen, c_ax, c_rref)
                    if np.any(gm_ck):
                        c_add_p.append(cp_ck[gm_ck])
                        if comb_nrms is not None:
                            c_add_n.append(comb_nrms[gm_ck] @ R_tot_ck.T)
                        if comb_cols is not None:
                            c_add_c.append(comb_cols[gm_ck])
                if c_add_p:
                    ap_c = np.vstack(c_add_p)
                    an_c = np.vstack(c_add_n) if c_add_n else None
                    ac_c = np.vstack(c_add_c) if c_add_c else None
                    max_c_add = int(round(0.50 * n_obs))
                    if len(ap_c) > max_c_add > 0:
                        ki_c = np.linspace(0, len(ap_c) - 1, max_c_add, dtype=np.int64)
                        ap_c = ap_c[ki_c]
                        if an_c is not None:
                            an_c = an_c[ki_c]
                        if ac_c is not None:
                            ac_c = ac_c[ki_c]
                    comb_pts = np.vstack([comb_pts, ap_c])
                    if comb_nrms is not None and an_c is not None:
                        comb_nrms = np.vstack([comb_nrms, an_c])
                    if comb_cols is not None and ac_c is not None:
                        comb_cols = np.vstack([comb_cols, ac_c])
                    total_added += len(ap_c)
                    sym_label += f" + C_{best_c_ord}@{axis_names[c_ax]} (g={best_c_stats[0]:.1%}, i={best_c_stats[1]:.1%})"

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(comb_pts)
    if comb_nrms is not None and len(comb_nrms) == len(comb_pts):
        out.normals = o3d.utility.Vector3dVector(comb_nrms)
    if comb_cols is not None and len(comb_cols) == len(comb_pts):
        out.colors = o3d.utility.Vector3dVector(comb_cols)
    out_conf = np.concatenate([conf_obs, np.full(total_added, 0.75, dtype=np.float64)])
    print(f"  Symmetry completion [{sym_label}]: +{total_added:,} occluded pts -> {len(out.points):,} pts")
    return out, out_conf


def _cap_bottom_mesh(
    mesh: o3d.geometry.TriangleMesh,
    diag: float,
    e: dict[str, Any],
    obs_pts: np.ndarray | None = None,
    obs_normals: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    if len(mesh.vertices) == 0:
        return mesh
    pw = float(e.get("poisson_point_weight", 4.0))
    if bool(e.get("planar_base_cap", True)):
        mesh = _clip_and_cap_planar_base(mesh, diag, e, obs_pts=obs_pts, obs_normals=obs_normals)
        # Preserve exact coordinate alignment with point_cloud_clean.ply (no duplicate ground_mesh_z0 offset)
        if not is_mesh_watertight(mesh) and bool(e.get("make_watertight", True)):
            max_h_edges: int | None = None
            max_h_diam: float | None = None
            if bool(e.get("preserve_holes", True)) and obs_pts is not None and len(obs_pts) >= 50:
                from scipy.spatial import cKDTree
                sub_o = obs_pts[: min(len(obs_pts), 6000)]
                d_nn2, _ = cKDTree(obs_pts).query(sub_o, k=2, workers=-1)
                s_bar = float(np.median(d_nn2[:, 1]))
                max_h_diam = max(8.0 * s_bar, 0.035 * diag)
                max_h_edges = int(e.get("hole_close_max_edges", 18))
            mesh = make_watertight(mesh, point_weight=pw, max_hole_edges=max_h_edges, max_hole_diam=max_h_diam)
        return mesh

    tol = float(e.get("floor_snap_frac", 0.02)) * diag
    v = np.asarray(mesh.vertices).copy()
    v[v[:, 2] < tol, 2] = 0.0
    mesh.vertices = o3d.utility.Vector3dVector(v)

    tris = np.asarray(mesh.triangles)
    on_floor = np.all(v[tris, 2] <= 0.0, axis=1)
    mesh.remove_triangles_by_mask(on_floor)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    return make_watertight(mesh, point_weight=pw)


def _finalize_mesh(
    mesh: o3d.geometry.TriangleMesh,
    diag: float,
    e: dict[str, Any],
    has_plane: bool,
    obs_pts: np.ndarray | None = None,
    obs_normals: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    if has_plane or bool(e.get("planar_base_cap", True)):
        mesh = _cap_bottom_mesh(mesh, diag, e, obs_pts=obs_pts, obs_normals=obs_normals)
    else:
        mesh = ground_mesh_z0(mesh)
        if e.get("make_watertight", True):
            mesh = make_watertight(mesh)
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    print(f"  mesh cuoi: {len(mesh.vertices):,} dinh, {len(mesh.triangles):,} tam giac "
          f"watertight={is_mesh_watertight(mesh)}")
    return mesh


def _fill_textureless_voids_with_visual_hull(
    pc: o3d.geometry.PointCloud,
    sample_name: str,
    diag: float,
    e: dict[str, Any],
    cam_up_axis: np.ndarray | None = None,
    theta_cov_deg: float | None = None,
) -> o3d.geometry.PointCloud:
    """Fill textureless MVS voids using genuine multi-view 3D Visual Hull silhouette carving (object-agnostic, 0 VRAM).

    Only inserts Visual Hull boundary points where MVS has no points (distance > gap_frac * diag),
    leaving all observed MVS surface geometry untouched. Automatically skips partial-arc captures
    (< visual_hull_min_cov_deg, default 180 deg) where uncarved viewing cones would extrude a fake slab.
    """
    if not bool(e.get("visual_hull_surface_fill", False)) or len(pc.points) < 50:
        return pc
    min_cov_deg = float(e.get("visual_hull_min_cov_deg", 180.0))
    if theta_cov_deg is not None and theta_cov_deg < min_cov_deg:
        print(
            f"  Visual Hull void-fill skipped: partial azimuth coverage "
            f"({theta_cov_deg:.1f} deg < {min_cov_deg:.1f} deg; avoids extruded uncarved slab)"
        )
        return pc
    sdir = paths.sample_dir(sample_name)
    if not sdir.exists():
        return pc

    # Skip Visual Hull if Step 2 mask diagnostics flagged excessive background bleed
    mask_diag_p = paths.output_dir(sample_name) / "mask_diagnostics.json"
    if mask_diag_p.exists():
        try:
            import json
            md = json.loads(mask_diag_p.read_text(encoding="utf-8"))
            if any("excessive_background_coverage" in str(w) for w in md.get("warnings", [])):
                print("  Visual Hull void-fill skipped: Step 2 flagged excessive background coverage")
                return pc
        except Exception:
            pass

    try:
        from scipy.ndimage import binary_erosion, gaussian_filter
        from nckh_2.pipeline.completion.visibility import (
            build_visual_hull,
            load_calibrated_views,
            select_consistent_stationary_views,
        )

        all_views = load_calibrated_views(sdir)
        views = select_consistent_stationary_views(all_views)
        if len(views) < 3:
            return pc

        pts = np.asarray(pc.points, dtype=np.float64)
        # Skip Visual Hull void-filling on objects with multi-view mask through-holes (e.g. wheels)
        has_holes, _ = _detect_genuine_through_holes(pts, diag, sample_name, e)
        if has_holes:
            return pc

        res = int(e.get("visual_hull_res", 80))
        pad = 0.01  # Stay strictly within the observed MVS bounding volume (prevents bottom wedge protrusion)
        cons = float(e.get("visual_hull_consistency", 0.90))
        vh = build_visual_hull(pts, views, grid_res=res, pad_frac=pad, min_mask_consistency=cons)
        if vh is None:
            return pc
        occ = vh.occupied
        if int(occ.sum()) < 50:
            return pc

        # Extract smooth sub-voxel outer isosurface via Marching Cubes (eliminates diagonal voxel staircasing)
        from skimage.measure import marching_cubes
        smooth_occ = gaussian_filter(occ.astype(np.float64), sigma=1.0)
        mc_v, _, mc_n, _ = marching_cubes(
            smooth_occ, level=0.5, spacing=tuple(float(v) for v in vh.voxel_size)
        )
        if len(mc_v) < 20:
            return pc

        surf_pts = vh.origin[None, :] + np.asarray(mc_v, dtype=np.float64) + 0.5 * vh.voxel_size[None, :]
        # Marching Cubes normals point toward decreasing scalar field (outward for occ=1 inside, 0 outside)
        surf_nrms = np.asarray(mc_n, dtype=np.float64)
        n_len_all = np.maximum(np.linalg.norm(surf_nrms, axis=1, keepdims=True), 1e-12)
        surf_nrms = surf_nrms / n_len_all
        # Verify outward sign relative to Visual Hull centroid
        vh_cent = surf_pts.mean(axis=0)
        if float(np.median(np.sum(surf_nrms * (surf_pts - vh_cent[None, :]), axis=1))) < 0.0:
            surf_nrms = -surf_nrms

        # Clamp Visual Hull points strictly inside observed MVS point bounds (1% margin)
        p_lo = np.percentile(pts, 0.5, axis=0) - 0.01 * diag
        p_hi = np.percentile(pts, 99.5, axis=0) + 0.01 * diag
        in_bounds = np.all((surf_pts >= p_lo[None, :]) & (surf_pts <= p_hi[None, :]), axis=1)
        # Strictly forbid Visual Hull from protruding below the observed support base along cam_up_axis
        if cam_up_axis is not None and float(np.linalg.norm(cam_up_axis)) > 1.0e-8:
            up_u = np.asarray(cam_up_axis, dtype=np.float64)
            up_u = up_u / float(np.linalg.norm(up_u))
            z_obs = pts @ up_u
            z_lo_obs = float(np.percentile(z_obs, 1.0))
            z_hi_obs = float(np.percentile(z_obs, 99.5))
            z_h = max(z_hi_obs - z_lo_obs, 1.0e-6)
            z_vh = surf_pts @ up_u
            in_bounds &= (z_vh >= z_lo_obs + 0.02 * z_h) & (z_vh <= z_hi_obs + 0.01 * z_h)
        surf_pts = surf_pts[in_bounds]
        surf_nrms = surf_nrms[in_bounds]
        if len(surf_pts) < 20:
            return pc

        # Keep only Visual Hull points that lie inside genuine MVS voids (not overwriting observed surfaces)
        gap_rad = max(float(e.get("visual_hull_gap_frac", 0.035)) * diag, 1e-6)
        dists, nn_idx = nn_query(pts, surf_pts)
        void_mask = dists > gap_rad
        n_add = int(np.sum(void_mask))
        if n_add == 0:
            return pc
        max_vh_add = int(round(float(e.get("visual_hull_max_added_ratio", 0.50)) * len(pts)))
        add_idx_sel = np.nonzero(void_mask)[0]
        if max_vh_add > 0 and len(add_idx_sel) > max_vh_add:
            add_idx_sel = add_idx_sel[np.linspace(0, len(add_idx_sel) - 1, max_vh_add, dtype=np.int64)]
            n_add = len(add_idx_sel)

        add_pts = surf_pts[add_idx_sel]
        add_nrms = surf_nrms[add_idx_sel]

        out = o3d.geometry.PointCloud()
        out.points = o3d.utility.Vector3dVector(np.vstack([pts, add_pts]))
        if pc.has_colors() and len(pc.colors) == len(pts):
            cols = np.asarray(pc.colors, dtype=np.float64)
            out.colors = o3d.utility.Vector3dVector(np.vstack([cols, cols[nn_idx[add_idx_sel]]]))
        if pc.has_normals() and len(pc.normals) == len(pts):
            nrms = np.asarray(pc.normals, dtype=np.float64)
            out.normals = o3d.utility.Vector3dVector(np.vstack([nrms, add_nrms]))

        print(f"  Visual Hull void-fill ({len(views)} views, res={res}, cons={cons:.2f}): +{n_add:,} occluded surface pts -> {len(out.points):,} pts")
        return out
    except Exception as err:
        print(f"  [Canh bao] Visual Hull void-fill bo qua: {err}")
        return pc


def run(
    sample_name: str,
    cfg: dict[str, Any],
    out_dir_override: Path | None = None,
    ply_path_override: Path | None = None,
    export_figures: bool = True,
) -> None:
    e = dict(cfg["mesh_export"])
    # Optional offline prompt-guided completion prior: reads --prompt or sample meta.json
    # and routes verified void-fill / symmetry / hole-preservation strategies automatically.
    if bool(e.get("prompt_guided_completion", True)):
        try:
            from nckh_2.core.types import SampleMetadata
            from nckh_2.pipeline.completion.prior_parser import (
                derive_prompt_completion_overrides,
                parse_structural_prior,
            )

            sdir_p = paths.sample_dir(sample_name)
            meta_prompt = ""
            if sdir_p.exists():
                meta_prompt = str(SampleMetadata.load(sdir_p).prompt or "").strip()
            cfg_prompt = str(cfg.get("masking", {}).get("prompt", "") or "").strip()
            eff_prompt = (
                cfg_prompt
                if cfg_prompt and cfg_prompt.lower() not in ("object", "box")
                else (meta_prompt or cfg_prompt)
            )
            if eff_prompt:
                prior = parse_structural_prior(
                    prompt=eff_prompt,
                    sample_name=sample_name,
                    sample_dir=None,
                    backend="heuristic",
                )
                p_over = derive_prompt_completion_overrides(prior)
                e.update(p_over)
                print(
                    f"  [Prompt Prior] prompt='{eff_prompt}' -> category='{prior.object_category}' "
                    f"(bilateral={prior.bilateral_axes}, rot={prior.rotational_order}, planar_base={prior.planar_base})"
                )
        except Exception as err:
            print(f"  [Prompt Prior] skipped ({err})")
    mode = str(e.get("mesh_mode", "poisson")).strip().lower()
    if mode not in ("bpa", "poisson", "both"):
        print(f"  mesh_mode '{mode}' khong hop le -> dung 'poisson'")
        mode = "poisson"

    out_dir = Path(out_dir_override) if out_dir_override is not None else paths.output_dir(sample_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    ply_path = Path(ply_path_override) if ply_path_override is not None else (out_dir / "point_cloud.ply")
    if not ply_path.exists():
        raise FileNotFoundError(f"Khong thay {ply_path}, chay Buoc 3 truoc.")

    obj_path = out_dir / f"{sample_name}.obj"
    clean_ply = out_dir / "point_cloud_clean.ply"
    aligned_ply = out_dir / f"{sample_name}_point_cloud_aligned.ply"
    bpa_path = out_dir / f"{sample_name}_bpa.obj"
    poi_path = out_dir / f"{sample_name}_poisson.obj"

    print(f"[Buoc 4] Doc point cloud tu {ply_path.name}...")
    pc = load_gaussian_ply(ply_path, opacity_min=float(e.get("gaussian_opacity_min", 0.20)))
    print(f"  {len(pc.points):,} diem ban dau")
    if len(pc.points) == 0:
        raise RuntimeError("Khong co diem nao trong point cloud.")

    # Check if Step 3 fell back to 2-view MVS fusion so we tighten density-invariant floater filtering
    e_clean = dict(e)
    pose_diag_path = out_dir / "pose_diagnostics.json"
    if pose_diag_path.exists():
        try:
            import json
            pdiag = json.loads(pose_diag_path.read_text(encoding="utf-8"))
            if int(pdiag.get("fusion_min_num_pixels_used", 3)) <= 2:
                sr_floor = float(e.get("stat_ratio_min", 0.75))
                e_clean["stat_ratio"] = max(sr_floor, min(float(e.get("stat_ratio", 0.9)), max(sr_floor, 0.75)))
                print(
                    f"  [Step 4] Detected 2-view MVS fusion -> SOR std_ratio={e_clean['stat_ratio']:.2f} "
                    f"(floor={sr_floor:.2f} to preserve glossy/low-texture surfaces)"
                )
        except Exception:
            pass

    # Load camera pose records before cleaning so cluster selection can disambiguate
    # a denser flat support slab underneath from a centered volumetric object above.
    raw_pts_init = np.asarray(pc.points, dtype=np.float64)
    raw_center_init = np.median(raw_pts_init, axis=0)
    pose_records_pre = load_camera_pose_records(sample_name, raw_center_init)
    cam_centers_pre = (
        np.asarray([p.center for p in pose_records_pre], dtype=np.float64)
        if pose_records_pre
        else load_camera_centers(sample_name, raw_center_init)
    )
    target_pre = _estimate_ray_intersection_target(pose_records_pre) if pose_records_pre else None
    cam_up_pre = estimate_elevation_invariant_up(pose_records_pre, target=target_pre) if pose_records_pre else None

    # 1. Strip faraway dust floaters first (Euclidean rigid-invariant SOR/ROR/DBSCAN) so outliers cannot skew RANSAC or 2D OBB
    print("[Step 4] Outlier filtering (Statistical + Radius + Ray-Aware DBSCAN)...")
    pc, diag = _clean(
        pc,
        e_clean,
        cam_centers=cam_centers_pre,
        cam_up_axis=cam_up_pre,
        target_center=target_pre,
    )

    pc_center = np.asarray(pc.points, dtype=np.float64).mean(axis=0)
    cam_centers = load_camera_centers(sample_name, pc_center)
    pose_records = load_camera_pose_records(sample_name, pc_center)
    pose_traj = analyze_spherical_trajectory(pose_records) if len(pose_records) >= 3 else None
    cam_up_axis = estimate_elevation_invariant_up(pose_records, target=pc_center) if pose_records else None
    theta_cov_deg = float(pose_traj.theta_cov_deg) if pose_traj is not None else None
    max_gap_deg = float(pose_traj.max_angular_gap_deg) if pose_traj is not None else None
    if pose_records:
        coverage_report = compute_viewing_sphere_coverage(
            pose_records,
            n_az_bins=int(e.get("coverage_azimuth_bins", 12)),
            n_el_bins=int(e.get("coverage_elevation_bins", 4)),
            max_allowed_gap_deg=float(e.get("max_allowed_angular_gap_deg", 180.0)),
        )
        sample_output_dir = out_dir
        sample_output_dir.mkdir(parents=True, exist_ok=True)
        coverage_path = sample_output_dir / "viewing_sphere_coverage.json"
        coverage_path.write_text(
            json.dumps(coverage_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if bool(e.get("coverage_heatmap_enable", True)):
            export_viewing_sphere_heatmap(
                coverage_report,
                sample_output_dir / "viewing_sphere_coverage.png",
            )
        cov_gate = coverage_report
    else:
        cov_gate = check_multiview_coverage_gate(
            max_gap_deg,
            max_allowed_gap_deg=float(e.get("max_allowed_angular_gap_deg", 180.0)),
        )
    if not cov_gate["passed"]:
        print(
            f"  [Coverage Gate WARNING] {sample_name}: status={cov_gate['status']} "
            f"(max_angular_gap={cov_gate['max_angular_gap_deg']:.1f} deg > {cov_gate['max_allowed_gap_deg']:.1f} deg)"
        )
        if bool(e.get("abort_on_insufficient_coverage", False)):
            raise RuntimeError(
                f"Isolated sample '{sample_name}': {cov_gate['status']} ({cov_gate['reason']})"
            )
    adapt_alpha = float(cfg.get("adaptive", {}).get("alpha", 0.01))
    print(f"[Step 4] Cameras: {len(cam_centers)}")
    print("[Step 4] Support-plane check (RANSAC)...")
    pc, support_plane = _remove_plane_ransac(
        pc, diag, e, cam_centers, cam_up_axis=cam_up_axis, alpha=adapt_alpha
    )

    # Refine Visual Hull vertical clamp axis for thin planar slabs before Visual Hull runs
    # (prevents a coarse dome pole from leaving a tilted Visual Hull wedge below flat objects like open books).
    vh_up_axis = cam_up_axis
    if support_plane is not None:
        vh_up_axis = np.asarray(support_plane[0], dtype=np.float64)
    elif cam_up_axis is not None and len(pc.points) >= 100:
        pts_vh_ref = np.asarray(pc.points, dtype=np.float64)
        ev_ref, vec_ref = np.linalg.eigh(np.cov((pts_vh_ref - pts_vh_ref.mean(axis=0)).T))
        if float(ev_ref[0]) / max(float(ev_ref[1]), 1.0e-12) < 0.08:
            slab_n = vec_ref[:, 0].copy()
            slab_n /= max(float(np.linalg.norm(slab_n)), 1.0e-12)
            up_u = cam_up_axis / max(float(np.linalg.norm(cam_up_axis)), 1.0e-12)
            if float(np.dot(slab_n, up_u)) < 0.0:
                slab_n = -slab_n
            if float(np.dot(slab_n, up_u)) >= 0.766:
                vh_up_axis = slab_n

    # 1b. Fill textureless MVS voids using genuine multi-view Visual Hull silhouettes (in COLMAP frame,
    #     strictly gated on wide azimuth coverage >= 180 deg and clamped along refined up-axis)
    pc = _fill_textureless_voids_with_visual_hull(
        pc, sample_name, diag, e, cam_up_axis=vh_up_axis, theta_cov_deg=theta_cov_deg
    )

    # 2. Establish STRICTLY ONE global canonical frame T = [R | t] on clean inliers, then discard camera frame
    if e.get("align_upright", True):
        print("[Buoc 4] Thiet lap he toa do chuan duy nhat (Single Canonical Frame T = [R | t])...")
        pc, cam_centers, _ = _establish_canonical_frame(
            pc, support_plane, cam_centers, cam_up_axis=cam_up_axis
        )
        diag = max(robust_diag(np.asarray(pc.points, dtype=np.float64)), 1e-6)
    else:
        support_plane = None

    symmetry_report = discover_object_symmetries(
        np.asarray(pc.points, dtype=np.float64),
        diag=diag,
        min_overlap=float(e.get("symmetry_min_overlap", 0.75)),
        inlier_frac=float(e.get("symmetry_inlier_diag_frac", 0.025)),
        p50_max_frac=float(e.get("symmetry_p50_max_frac", 0.025)),
        rotational_orders=tuple(int(v) for v in e.get("symmetry_rotational_orders", [2, 3, 4, 6])),
    )
    symmetry_path = out_dir / "symmetry_diagnostics.json"
    symmetry_path.write_text(
        json.dumps(symmetry_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 3. ALL normals, symmetry completion, MLS, Poisson & planar base capping run EXCLUSIVELY inside P_canonical
    print("[Buoc 4] Dinh huong phap tuyen trong he chuan...")
    pc = _orient_normals(pc, cam_centers, diag, e)
    cam_centers = np.empty((0, 3), dtype=np.float64)  # Camera frame discarded after outward sign check

    mls_iter = int(e.get("mls_iter", 2))
    if mls_iter > 0:
        print("[Buoc 4] Lam muot MLS Monge point cloud...")
        num_cfg = cfg.get("numerical", {})
        pc = mls_smooth_point_cloud(
            pc,
            iterations=mls_iter,
            k=int(e.get("mls_neighbors", 30)),
            alpha=float(e.get("mls_alpha", 0.80)),
            outlier_sigma=float(e.get("mls_outlier_sigma", 3.0)),
            polynomial_order=int(e.get("mls_polynomial_order", 2)),
            radius=float(e.get("mls_radius_frac", 0.035)) * diag,
            bandwidth=float(e.get("mls_weight_bandwidth_frac", 0.020)) * diag,
            reg_eps=float(num_cfg.get("svd_reg_eps", 1.0e-6)),
            recompute_normals=bool(e.get("mls_recompute_normals", True)),
            chunk_size=int(e.get("mls_chunk_size", 40000)),
        )

    # 3b. Optional ICP-verified rotational/mirror completion strictly inside unobserved gaps
    #     (run after MLS outlier rejection so noisy floaters do not inflate P95 symmetry error)
    pc, point_conf = _apply_verified_symmetry_completion(pc, diag, e)

    ns_iter = int(e.get("normal_smooth_iter", 3))
    if ns_iter > 0:
        print("[Buoc 4] Lam muot truong phap tuyen k-NN...")
        pc = smooth_point_cloud_normals(
            pc,
            iterations=ns_iter,
            k=int(e.get("normal_smooth_k", 25)),
            sigma_angle_deg=float(e.get("normal_smooth_sigma_deg", 45.0)),
        )

    # 3c. Strip stray floating specks, orphaned nubs & sharp protruding spikes right before Poisson
    pc, point_conf = _filter_pre_poisson_stray_outliers(pc, diag, e, point_conf=point_conf)
    if bool(e.get("anti_spike_clean_enable", True)) and len(pc.points) >= 120:
        pts_prev = np.asarray(pc.points, dtype=np.float64)
        pc_as, as_stats = clean_pointcloud_anti_spike_and_voids(
            pc,
            sor_nb=int(e.get("pre_poisson_sor_nb", 24)),
            sor_std_ratio=float(e.get("pre_poisson_sor_std_ratio", 2.6)),
            normal_k=int(e.get("normal_smooth_k", 20)),
            max_normal_div_deg=float(e.get("pre_poisson_normal_consistency_deg", 55.0)),
            smooth_normal_iters=2,
            preserve_min_ratio=float(e.get("anti_spike_preserve_min_ratio", 0.85)),
        )
        if as_stats.get("applied", False) and len(pc_as.points) >= 100:
            if point_conf is not None and len(point_conf) == len(pts_prev) and len(pc_as.points) != len(pts_prev):
                _, nn_i = nn_query(pts_prev, np.asarray(pc_as.points, dtype=np.float64))
                point_conf = point_conf[nn_i]
            pc = pc_as
            print(
                f"  Pre-Poisson anti-spike & normal guard: {as_stats.get('points_before'):,} -> "
                f"{as_stats.get('points_after'):,} pts (bad_normals {as_stats.get('bad_normal_gt_thr_before_pct')}% -> "
                f"{as_stats.get('bad_normal_gt_thr_after_pct')}%)"
            )

    o3d.io.write_point_cloud(str(clean_ply), pc)
    o3d.io.write_point_cloud(str(aligned_ply), pc)
    if point_conf is not None and len(point_conf) == len(pc.points):
        np.save(str(out_dir / "point_confidence.npy"), point_conf)
    print(f"  da luu {clean_ply.name}")
    has_plane = support_plane is not None
    obs_pts_can = np.asarray(pc.points, dtype=np.float64)
    diag = max(robust_diag(obs_pts_can), 1.0e-6)

    has_through_holes, hole_reason = _detect_genuine_through_holes(obs_pts_can, diag, sample_name, e)
    e_mesh = dict(e)
    e_mesh["preserve_holes"] = bool(e.get("preserve_holes", True)) and has_through_holes
    if not has_through_holes:
        # Solid object: bridge local textureless MVS gaps on BIC-validated planar/cylindrical regions
        # before Screened Poisson so flat faces stay streak-free without synthesizing full primitives.
        if bool(e.get("bic_region_void_fill", True)) and len(obs_pts_can) >= 500 and pc.has_normals():
            try:
                from nckh_2.backends.adaptive import compute_adaptive_point_stats
                from nckh_2.backends.region_models import fill_analytic_region_voids, segment_and_select_regions

                cfg_adapt = cfg.get("adaptive", {})
                num_cfg = cfg.get("numerical", {"norm_eps": 1.0e-12})
                stats = compute_adaptive_point_stats(
                    obs_pts_can, cfg_adapt, norm_eps=float(num_cfg.get("norm_eps", 1.0e-12))
                )
                nrms_can = np.asarray(pc.normals, dtype=np.float64)
                cols_can = np.asarray(pc.colors, dtype=np.float64) if pc.has_colors() and len(pc.colors) == len(obs_pts_can) else None
                regions = segment_and_select_regions(obs_pts_can, nrms_can, stats, cfg_adapt, num_cfg)
                if regions:
                    aug_pts, aug_nrms, aug_cols, aug_conf, fill_info = fill_analytic_region_voids(
                        obs_pts_can,
                        nrms_can,
                        cols_can,
                        regions,
                        stats,
                        visual_hull=None,
                        cfg_adapt=cfg_adapt,
                        norm_eps=float(num_cfg.get("norm_eps", 1.0e-12)),
                    )
                    n_added_bic = int(fill_info.get("added_points", 0))
                    if n_added_bic > 0:
                        pc_aug = o3d.geometry.PointCloud()
                        pc_aug.points = o3d.utility.Vector3dVector(aug_pts)
                        pc_aug.normals = o3d.utility.Vector3dVector(aug_nrms)
                        if aug_cols is not None:
                            pc_aug.colors = o3d.utility.Vector3dVector(aug_cols)
                        pc = pc_aug
                        obs_pts_can = aug_pts
                        if point_conf is not None and len(point_conf) == len(aug_conf) - n_added_bic:
                            point_conf = np.concatenate([point_conf, aug_conf[-n_added_bic:]])
                        else:
                            point_conf = aug_conf
                        np.save(str(out_dir / "point_confidence.npy"), point_conf)
                        o3d.io.write_point_cloud(str(clean_ply), pc)
                        print(
                            f"  BIC region void-fill ({fill_info.get('filled_regions', 0)} regions): "
                            f"+{n_added_bic:,} planar/cylindrical gap pts -> {len(aug_pts):,} pts"
                        )
            except Exception as err:
                print(f"  [Warning] BIC region void-fill skipped: {err}")

        # Solid object: allow Screened Poisson + watertight hole closing to bridge remaining local gaps
        e_mesh["poisson_density_quantile"] = min(float(e.get("poisson_density_quantile", 0.05)), 0.02)
        e_mesh["poisson_max_dist_frac"] = max(float(e.get("poisson_max_dist_frac", 0.05)), 0.08)
    else:
        # Through-hole object: gentler density trim avoids punching holes in sparse dark matte rims
        e_mesh["poisson_density_quantile"] = min(float(e.get("poisson_density_quantile", 0.05)), 0.03)
    print(f"  Hole topology gate: through_holes={has_through_holes} ({hole_reason})")

    # Rectify residual inverted normal pockets right before Poisson so flanks stay smooth without craters/blisters
    pc = _rectify_pre_poisson_normals(pc, diag, has_through_holes=has_through_holes)
    obs_pts_can = np.asarray(pc.points, dtype=np.float64)

    obs_nrms_can = (
        np.asarray(pc.normals, dtype=np.float64)
        if pc.has_normals() and len(pc.normals) == len(obs_pts_can)
        else None
    )
    obs_cols_can = (
        np.asarray(pc.colors, dtype=np.float64)
        if pc.has_colors() and len(pc.colors) == len(obs_pts_can)
        else None
    )

    def _build_poisson_mesh() -> o3d.geometry.TriangleMesh:
        use_print_mc = bool(e_mesh.get("watertight_print_repair", True))
        p_res = int(e_mesh.get("print_voxel_res", 170))
        p_shell = float(e_mesh.get("print_shell_frac", 0.010))
        p_close = float(e_mesh.get("print_close_vox", 2.0))
        p_sigma = float(e_mesh.get("print_smooth_sigma", 0.85))

        if use_print_mc and has_through_holes:
            # Through-hole objects (e.g. spoked wheels): NEVER run unbounded PyMeshLab hole-closing
            # (which stretches a flat drumhead membrane across open spoke windows). Instead, run
            # Screened Poisson first to obtain a smooth, trimmed surface, then solidify densely
            # sampled Poisson surface points via high-res genus-preserving 3D flood-fill Marching Cubes.
            print(
                f"  Through-hole solid detected -> Smooth Poisson + high-res genus-preserving Voxel-SDF "
                f"(res={p_res}, shell={p_shell:.4f}D, close={p_close:.1f}v, sigma={p_sigma:.2f})..."
            )
            m_poi_h = _reconstruct_poisson(pc, diag, e_mesh)
            if len(m_poi_h.triangles) >= 100:
                n_samp_h = min(max(len(m_poi_h.triangles), 180000), 260000)
                src_pts_h = np.asarray(m_poi_h.sample_points_uniformly(n_samp_h).points, dtype=np.float64)
            else:
                src_pts_h = obs_pts_can
            mc_mesh = solidify_mesh_watertight_marching_cubes(
                src_pts_h,
                diag,
                res=p_res,
                shell_frac=p_shell,
                close_vox=p_close,
                smooth_sigma=p_sigma,
                z_clip=None,
                pts_ref=obs_pts_can,
                colors_ref=obs_cols_can,
            )
            if len(mc_mesh.triangles) >= 100 and is_mesh_watertight(mc_mesh):
                print(
                    f"  mesh cuoi (through-hole smooth Voxel-SDF): {len(mc_mesh.vertices):,} dinh, "
                    f"{len(mc_mesh.triangles):,} tam giac watertight=True"
                )
                return mc_mesh

        z_span_obj = float(obs_pts_can[:, 2].max() - obs_pts_can[:, 2].min()) if len(obs_pts_can) > 0 else 0.0
        is_thin_slab = (z_span_obj / max(diag, 1.0e-6)) < 0.15

        if (
            use_print_mc
            and not has_through_holes
            and is_thin_slab
            and bool(e_mesh.get("planar_base_cap", True))
        ):
            # Thin flat-resting slab (e.g. an open book): do NOT inject synthetic -Z points right
            # beneath a thin +Z surface (which can tunnel through tiny MVS glare gaps). Instead,
            # run Direct Screened Poisson -> planar base cap -> watertight manifold repair.
            print("  Thin solid slab detected -> Direct Screened Poisson + planar base cap + watertight repair...")
            m_thin = _finalize_mesh(
                _reconstruct_poisson(pc, diag, e_mesh),
                diag,
                e_mesh,
                has_plane,
                obs_pts=obs_pts_can,
                obs_normals=obs_nrms_can,
            )
            m_thin = repair_mesh_watertight_direct(m_thin, pts_ref=obs_pts_can, colors_ref=obs_cols_can)
            if len(m_thin.triangles) >= 100:
                print(
                    f"  mesh cuoi (thin slab direct Poisson): {len(m_thin.vertices):,} dinh, "
                    f"{len(m_thin.triangles):,} tam giac watertight={is_mesh_watertight(m_thin)}"
                )
                return m_thin

        if (
            use_print_mc
            and not has_through_holes
            and not is_thin_slab
            and bool(e_mesh.get("solid_poisson_base_bc", True))
            and bool(e_mesh.get("planar_base_cap", True))
        ):
            pc_bc, z_base = _inject_solid_base_boundary_condition(pc, diag, e_mesh)
            e_solid = dict(e_mesh)
            e_solid["poisson_density_quantile"] = 0.0
            e_solid["poisson_density_trim_percentile"] = 0.0
            e_solid["poisson_max_dist_frac"] = 0.0
            e_solid["poisson_cluster_keep_ratio"] = 0.50
            m_poi = _reconstruct_poisson(pc_bc, diag, e_solid)
            if len(m_poi.triangles) >= 100:
                # Primary solid path: preserve 100% of Screened Poisson depth-8 crispness by
                # repairing topology directly to closed 2-manifold watertightness (NO voxelization!).
                print("  Direct Screened Poisson watertight manifold repair (preserving full detail)...")
                m_direct = repair_mesh_watertight_direct(
                    m_poi,
                    pts_ref=obs_pts_can,
                    colors_ref=obs_cols_can,
                )
                if len(m_direct.triangles) >= 100 and is_mesh_watertight(m_direct):
                    print(
                        f"  mesh cuoi (direct Poisson): {len(m_direct.vertices):,} dinh, "
                        f"{len(m_direct.triangles):,} tam giac watertight=True"
                    )
                    return m_direct

                # Fallback ONLY if direct Poisson closure could not close a complex crack
                print(
                    f"  [Fallback] Direct Poisson not watertight -> high-res Voxel-SDF Marching Cubes "
                    f"(res={max(p_res, 200)}, z_clip={z_base:.4f})..."
                )
                n_samp = min(max(len(m_poi.triangles), 150000), 280000)
                s_pts = np.asarray(m_poi.sample_points_uniformly(n_samp).points, dtype=np.float64)
                mc_mesh = solidify_mesh_watertight_marching_cubes(
                    s_pts,
                    diag,
                    res=max(p_res, 200),
                    shell_frac=0.004,
                    close_vox=1.2,
                    smooth_sigma=min(p_sigma, 0.70),
                    z_clip=z_base,
                    pts_ref=obs_pts_can,
                    colors_ref=obs_cols_can,
                )
                if len(mc_mesh.triangles) >= 100 and is_mesh_watertight(mc_mesh):
                    print(
                        f"  mesh cuoi: {len(mc_mesh.vertices):,} dinh, {len(mc_mesh.triangles):,} tam giac "
                        f"watertight={is_mesh_watertight(mc_mesh)}"
                    )
                    return mc_mesh

        return _finalize_mesh(
            _reconstruct_poisson(pc, diag, e_mesh),
            diag,
            e_mesh,
            has_plane,
            obs_pts=obs_pts_can,
            obs_normals=obs_nrms_can,
        )

    if mode == "bpa":
        print("[Buoc 4] BPA...")
        mesh = _finalize_mesh(_reconstruct_bpa(pc, diag, e_mesh), diag, e_mesh, has_plane, obs_pts=obs_pts_can, obs_normals=obs_nrms_can)
    elif mode == "poisson":
        print("[Buoc 4] Poisson...")
        mesh = _build_poisson_mesh()
    else:
        print("[Buoc 4] BPA + Poisson...")
        mesh_bpa = _finalize_mesh(_reconstruct_bpa(pc, diag, e_mesh), diag, e_mesh, has_plane, obs_pts=obs_pts_can, obs_normals=obs_nrms_can)
        mesh_poi = _build_poisson_mesh()
        export_obj(mesh_bpa, bpa_path)
        export_obj(mesh_poi, poi_path)
        print(f"  da luu {bpa_path.name} va {poi_path.name}")
        mesh = mesh_poi

    print(f"[Buoc 4] Xuat {obj_path.name}...")
    export_obj(mesh, obj_path)
    print(f"[Buoc 4] Hoan tat -> {obj_path} ({obj_path.stat().st_size/1024:.1f} KB)")
    shutil.copyfile(str(obj_path), str(out_dir / f"{sample_name}_raw.obj"))
    shutil.copyfile(str(obj_path), str(out_dir / "mesh_raw.obj"))

    if export_figures:
        try:
            from nckh_2.evaluation import spec_figures
            spec_figures.export_all_specification_figures(sample_name, out_dir, mesh, pc, cfg=cfg)
        except Exception as err:
            print(f"  [Canh bao] Xuat hinh thong so: {err}")

    if out_dir_override is None and cfg.get("mesh_refine", {}).get("auto_run", True):
        from nckh_2.pipeline import mesh_refine
        mesh_refine.run(sample_name, cfg)
    else:
        print(f"  Blender: File > Import > Wavefront (.obj) > {obj_path.name}")


class MeshExportStage:
    stage_id = 4
    title = "Dung mesh khoi tao (Poisson)"

    def execute(self, ctx: SceneContext) -> StageResult:
        run(ctx.sample_name, ctx.config)
        ctx.artifacts["mesh"] = ctx.output_dir / f"{ctx.sample_name}.obj"
        return StageResult(stage_id=self.stage_id, stage_name=self.title, success=True, artifacts=ctx.artifacts)
