"""Stage 1 & 5: Comprehensive 3D mesh diagnostics, 6-side breakdown, reference deviation & visual audit.

Provides scene-agnostic quantitative metrics for arbitrary .obj meshes:
  - Topology health: vertices, triangles, spatially-welded connected components,
    non-manifold edges/vertices, degenerate triangles, watertightness, Euler characteristic.
  - Triangle quality: aspect ratio (AR), minimum interior angle, bad-triangle percentages.
  - 6-Side canonical breakdown (+Z Top, -Z Bottom, -X Left, +X Right, -Y Front, +Y Back):
    per-side triangle count, surface area, density (tris/area), density CV across sides,
    and per-side surface deviation against an optional reference mesh or point cloud.
  - Visual inspection: 6-view shaded orthographic figure + per-side density/error bar charts.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from nckh_2.backends.alignment import compute_pose_skew
from nckh_2.backends.geometry import _spatial_connected_components, is_mesh_watertight
from nckh_2.backends.smoothing import _compute_face_geometry
from nckh_2.evaluation.metrics import (
    evaluate_detail_preservation,
)


SIDE_AXES: tuple[tuple[str, np.ndarray], ...] = (
    ("top_+Z", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    ("bottom_-Z", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
    ("left_-X", np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
    ("right_+X", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
    ("front_-Y", np.array([0.0, -1.0, 0.0], dtype=np.float64)),
    ("back_+Y", np.array([0.0, 1.0, 0.0], dtype=np.float64)),
)


@dataclasses.dataclass
class SideMetrics:
    side: str
    triangle_count: int
    triangle_share_pct: float
    surface_area: float
    area_share_pct: float
    density_tris_per_area: float
    mean_aspect_ratio: float
    bad_ar_pct: float
    dev_mean: float | None = None
    dev_p95: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class MeshAuditReport:
    stage_label: str
    num_vertices: int
    num_triangles: int
    num_components: int
    non_manifold_edges: int
    non_manifold_vertices: int
    degenerate_triangles: int
    is_watertight: bool
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    bbox_extents: tuple[float, float, float]
    bbox_diag: float
    surface_area: float
    mean_aspect_ratio: float
    p95_aspect_ratio: float
    bad_aspect_ratio_pct: float
    min_angle_p05_deg: float
    bad_min_angle_pct: float
    density_cv_6sides: float
    max_axis_skew_deg: float
    obb_aabb_volume_ratio: float
    is_skewed: bool
    ref_dev_mean: float | None
    ref_dev_p95: float | None
    ref_dev_p99: float | None
    sides: dict[str, dict[str, Any]]
    is_self_intersecting: bool | None = False
    self_intersecting_triangles: int = 0
    self_intersection_status: str = "not_evaluated"  # passed | failed | skipped | not_evaluated
    normal_consistency: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class SurfaceDistanceStats:
    """Symmetric surface-sampled distance metrics (Chamfer, Hausdorff, HD95, mean/P95)."""

    chamfer_l1: float
    chamfer_l2: float
    hausdorff: float
    hd95: float
    surface_dist_mean: float
    surface_dist_p95: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class GeometryComparisonReport:
    """Quantitative comparison cleanly separating before-vs-after and vs-reference metrics."""

    before_vs_after: dict[str, Any]
    vs_reference: dict[str, Any] | None
    dimension_deviation_abs: tuple[float, float, float]
    dimension_deviation_pct: tuple[float, float, float]
    plane_preservation_error_mean: float | None
    plane_preservation_error_p95: float | None
    sharp_edge_preservation_error_mean: float | None
    sharp_edge_preservation_error_p95: float | None
    feature_preservation_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def detect_self_intersections(
    mesh: o3d.geometry.TriangleMesh,
    max_triangles_exact: int = 50000,
) -> tuple[bool | None, int, str]:
    """Detect self-intersecting triangles with resource cap and explicit 4-state status.

    Returns ``(is_self_intersecting, num_intersecting_pairs, status)`` where ``status`` is
    strictly one of ``"passed" | "failed" | "skipped" | "not_evaluated"``.
    Never reports ``"passed"`` when skipped due to resource limits or errors.
    """
    n_t = len(mesh.triangles)
    if n_t < 2:
        return False, 0, "not_evaluated"
    if n_t > int(max_triangles_exact):
        return None, 0, "skipped"
    try:
        pairs = np.asarray(mesh.get_self_intersecting_triangles(), dtype=np.int32)
        n_pairs = int(len(pairs))
        if n_pairs > 0:
            return True, n_pairs, "failed"
        return False, 0, "passed"
    except Exception:
        return None, 0, "not_evaluated"


def compute_normal_consistency(mesh: o3d.geometry.TriangleMesh) -> float:
    """Compute fraction of adjacent interior triangle pairs with consistent edge winding.

    A consistently oriented manifold surface has opposite half-edge directions ``(u->v)``
    and ``(v->u)`` across every shared interior edge. Returns a score in ``[0.0, 1.0]``.
    """
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    n_v = len(mesh.vertices)
    if len(tris) < 2 or n_v < 3:
        return 1.0

    # Directed half-edges (u -> v)
    he = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    u_min = np.minimum(he[:, 0], he[:, 1])
    u_max = np.maximum(he[:, 0], he[:, 1])
    direction = he[:, 0] < he[:, 1]  # True if u -> v is ascending, False if descending

    stride = int(n_v) + 1
    keys = u_min * stride + u_max
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    dir_s = direction[order]

    change = np.empty(len(keys_s) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = keys_s[1:] != keys_s[:-1]
    starts = np.nonzero(change[:-1])[0]
    counts = np.diff(np.nonzero(change)[0])

    int_starts = starts[counts == 2]
    if len(int_starts) == 0:
        return 1.0
    # Consistent winding across a shared interior edge means opposite half-edge directions
    consistent = dir_s[int_starts] != dir_s[int_starts + 1]
    return round(float(np.mean(consistent)), 4)


def _batched_kdtree_distances(
    tree: cKDTree,
    query_pts: np.ndarray,
    batch_size: int = 25000,
) -> np.ndarray:
    """Query nearest-neighbor distances in fixed-size batches to bound RAM on large meshes."""
    n = len(query_pts)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n <= batch_size:
        d, _ = tree.query(query_pts, k=1)
        return np.asarray(d, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        d_b, _ = tree.query(query_pts[start:end], k=1)
        out[start:end] = d_b
    return out


def _compute_symmetric_surface_distances(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    batch_size: int = 25000,
) -> SurfaceDistanceStats:
    """Compute true symmetric Chamfer (L1/L2), Hausdorff, HD95, and mean/P95 via batched KDTree."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return SurfaceDistanceStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    d_ab = _batched_kdtree_distances(cKDTree(pts_b), pts_a, batch_size=batch_size)
    d_ba = _batched_kdtree_distances(cKDTree(pts_a), pts_b, batch_size=batch_size)

    chamfer_l1 = 0.5 * (float(np.mean(d_ab)) + float(np.mean(d_ba)))
    chamfer_l2 = float(np.sqrt(0.5 * (float(np.mean(d_ab ** 2)) + float(np.mean(d_ba ** 2)))))
    hausdorff = max(float(np.max(d_ab)), float(np.max(d_ba)))
    hd95 = max(float(np.percentile(d_ab, 95.0)), float(np.percentile(d_ba, 95.0)))
    surf_mean = float(np.mean(d_ab))
    surf_p95 = float(np.percentile(d_ab, 95.0))
    return SurfaceDistanceStats(
        chamfer_l1=round(chamfer_l1, 6),
        chamfer_l2=round(chamfer_l2, 6),
        hausdorff=round(hausdorff, 6),
        hd95=round(hd95, 6),
        surface_dist_mean=round(surf_mean, 6),
        surface_dist_p95=round(surf_p95, 6),
    )


def compute_mesh_comparison_metrics(
    before_mesh: o3d.geometry.TriangleMesh,
    after_mesh: o3d.geometry.TriangleMesh,
    ref_points: np.ndarray | None = None,
    ref_mesh: o3d.geometry.TriangleMesh | None = None,
    before_features: Any | None = None,
    after_features: Any | None = None,
    n_samples: int = 20000,
    feature_tol_frac: float = 0.015,
) -> GeometryComparisonReport:
    """Compare before-vs-after refinement and optional reference using uniform surface sampling."""
    from nckh_2.backends.features import detect_mesh_features, evaluate_feature_preservation

    v_bef = np.asarray(before_mesh.vertices, dtype=np.float64)
    v_aft = np.asarray(after_mesh.vertices, dtype=np.float64)
    if len(v_bef) > 0 and len(v_aft) > 0:
        ext_b = v_bef.max(axis=0) - v_bef.min(axis=0)
        ext_a = v_aft.max(axis=0) - v_aft.min(axis=0)
        dim_abs = tuple(round(float(abs(a - b)), 6) for a, b in zip(ext_a, ext_b))
        dim_pct = tuple(
            round(100.0 * float(abs(a - b)) / max(float(b), 1.0e-9), 4) for a, b in zip(ext_a, ext_b)
        )
    else:
        dim_abs = (0.0, 0.0, 0.0)
        dim_pct = (0.0, 0.0, 0.0)

    n_s = min(max(1000, int(n_samples)), 50000)
    pts_bef = (
        np.asarray(before_mesh.sample_points_uniformly(number_of_points=n_s).points, dtype=np.float64)
        if len(before_mesh.triangles) > 0
        else v_bef
    )
    pts_aft = (
        np.asarray(after_mesh.sample_points_uniformly(number_of_points=n_s).points, dtype=np.float64)
        if len(after_mesh.triangles) > 0
        else v_aft
    )
    ba_stats = _compute_symmetric_surface_distances(pts_aft, pts_bef)

    vs_ref_dict: dict[str, Any] | None = None
    if ref_mesh is not None and len(ref_mesh.triangles) > 0:
        pts_ref = np.asarray(ref_mesh.sample_points_uniformly(number_of_points=n_s).points, dtype=np.float64)
        vs_ref_dict = _compute_symmetric_surface_distances(pts_aft, pts_ref).to_dict()
        vs_ref_dict["reference_type"] = "mesh_surface"
    elif ref_points is not None and len(ref_points) > 0:
        pts_ref = np.asarray(ref_points, dtype=np.float64)
        if len(pts_ref) > n_s:
            idx = np.linspace(0, len(pts_ref) - 1, n_s, dtype=int)
            pts_ref = pts_ref[idx]
        vs_ref_dict = _compute_symmetric_surface_distances(pts_aft, pts_ref).to_dict()
        vs_ref_dict["reference_type"] = "point_cloud"

    bf = before_features if before_features is not None else detect_mesh_features(before_mesh)
    af = after_features if after_features is not None else detect_mesh_features(after_mesh)
    feat_eval = evaluate_feature_preservation(
        before_mesh=before_mesh,
        after_mesh=after_mesh,
        before_features=bf,
        after_features=af,
        feature_tol_frac=feature_tol_frac,
    )

    return GeometryComparisonReport(
        before_vs_after=ba_stats.to_dict(),
        vs_reference=vs_ref_dict,
        dimension_deviation_abs=dim_abs,
        dimension_deviation_pct=dim_pct,
        plane_preservation_error_mean=feat_eval["plane_preservation_error_mean"],
        plane_preservation_error_p95=feat_eval["plane_preservation_error_p95"],
        sharp_edge_preservation_error_mean=feat_eval["sharp_edge_preservation_error_mean"],
        sharp_edge_preservation_error_p95=feat_eval["sharp_edge_preservation_error_p95"],
        feature_preservation_ratio=feat_eval["feature_preservation_ratio"],
    )


def compute_triangle_quality(
    verts: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-triangle (aspect_ratio, min_angle_deg, areas) in vectorized NumPy.

    Aspect ratio AR = (a*b*c) / (8*(s-a)*(s-b)*(s-c)) normalized so equilateral = 1.0.
    Degenerate triangles receive AR = inf and min_angle = 0.0.
    """
    n_t = len(tris)
    if n_t == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2

    a = np.linalg.norm(e0, axis=1)
    b = np.linalg.norm(e1, axis=1)
    c = np.linalg.norm(e2, axis=1)

    cross = np.cross(e0, -e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    s = 0.5 * (a + b + c)
    denom = 8.0 * np.maximum(s - a, 0.0) * np.maximum(s - b, 0.0) * np.maximum(s - c, 0.0)
    ar = np.where(denom > 1e-18, (a * b * c) / np.maximum(denom, 1e-18), np.inf)

    # Interior angles via law of cosines
    def _angle(u: np.ndarray, v: np.ndarray, lu: np.ndarray, lv: np.ndarray) -> np.ndarray:
        dot = np.sum(u * v, axis=1)
        cos_val = np.clip(dot / np.maximum(lu * lv, 1e-12), -1.0, 1.0)
        return np.degrees(np.arccos(cos_val))

    ang0 = _angle(e0, -e2, a, c)
    ang1 = _angle(-e0, e1, a, b)
    ang2 = np.maximum(0.0, 180.0 - ang0 - ang1)
    min_ang = np.minimum(np.minimum(ang0, ang1), ang2)
    min_ang = np.where(areas > 1e-14, min_ang, 0.0)

    return ar, min_ang, areas


def load_reference_points(ref_path: Path, n_samples: int = 60000) -> np.ndarray:
    """Load reference .obj/.ply mesh or point cloud into an (N, 3) surface point array."""
    suffix = ref_path.suffix.lower()
    if suffix in (".obj", ".stl", ".off", ".gltf", ".glb"):
        m = o3d.io.read_triangle_mesh(str(ref_path), enable_post_processing=False)
        if len(m.triangles) > 0:
            pc = m.sample_points_uniformly(number_of_points=n_samples)
            return np.asarray(pc.points, dtype=np.float64)
        return np.asarray(m.vertices, dtype=np.float64)
    pc = o3d.io.read_point_cloud(str(ref_path))
    pts = np.asarray(pc.points, dtype=np.float64)
    if len(pts) > n_samples:
        idx = np.linspace(0, len(pts) - 1, n_samples, dtype=np.int64)
        pts = pts[idx]
    return pts


def audit_mesh(
    mesh: o3d.geometry.TriangleMesh,
    stage_label: str = "input",
    ref_points: np.ndarray | None = None,
    aspect_ratio_bad_thr: float = 4.0,
    min_angle_bad_deg: float = 15.0,
) -> MeshAuditReport:
    """Run full topology, triangle-quality, 6-side density, and reference-deviation audit."""
    n_v = len(mesh.vertices)
    n_t = len(mesh.triangles)
    if n_v == 0 or n_t == 0:
        zeros = (0.0, 0.0, 0.0)
        return MeshAuditReport(
            stage_label=stage_label,
            num_vertices=n_v,
            num_triangles=n_t,
            num_components=0,
            non_manifold_edges=0,
            non_manifold_vertices=0,
            degenerate_triangles=0,
            is_watertight=False,
            bbox_min=zeros,
            bbox_max=zeros,
            bbox_extents=zeros,
            bbox_diag=0.0,
            surface_area=0.0,
            mean_aspect_ratio=0.0,
            p95_aspect_ratio=0.0,
            bad_aspect_ratio_pct=0.0,
            min_angle_p05_deg=0.0,
            bad_min_angle_pct=0.0,
            density_cv_6sides=0.0,
            max_axis_skew_deg=0.0,
            obb_aabb_volume_ratio=1.0,
            is_skewed=False,
            ref_dev_mean=None,
            ref_dev_p95=None,
            ref_dev_p99=None,
            sides={},
        )

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))

    _, tri_counts_comp, _ = _spatial_connected_components(verts, tris)
    num_comp = len(tri_counts_comp)

    nm_edges = len(mesh.get_non_manifold_edges(allow_boundary_edges=True))
    nm_verts = len(mesh.get_non_manifold_vertices())
    watertight = is_mesh_watertight(mesh)
    is_self_int, n_self_int, si_status = detect_self_intersections(mesh)
    norm_cons = compute_normal_consistency(mesh)

    ar, min_ang, areas = compute_triangle_quality(verts, tris)
    eps_area = max(1e-12, 1e-10 * diag * diag)
    degen_mask = (areas <= eps_area) | ~np.isfinite(ar)
    n_degen = int(np.sum(degen_mask))

    finite_ar = ar[np.isfinite(ar)]
    mean_ar = float(np.mean(finite_ar)) if len(finite_ar) > 0 else 999.0
    p95_ar = float(np.percentile(finite_ar, 95)) if len(finite_ar) > 0 else 999.0
    bad_ar_pct = 100.0 * float(np.mean(ar > aspect_ratio_bad_thr))
    min_ang_p05 = float(np.percentile(min_ang, 5))
    bad_ang_pct = 100.0 * float(np.mean(min_ang < min_angle_bad_deg))
    total_area = float(np.sum(areas))

    # Face centroids & normals for 6-side partitioning
    centroids, _, f_norms = _compute_face_geometry(verts, tris)

    # Reference distance per triangle centroid (if reference points supplied)
    tri_dev = None
    ref_mean = ref_p95 = ref_p99 = None
    if ref_points is not None and len(ref_points) > 0:
        tree = cKDTree(ref_points)
        tri_dev, _ = tree.query(centroids, k=1)
        ref_mean = round(float(np.mean(tri_dev)), 6)
        ref_p95 = round(float(np.percentile(tri_dev, 95)), 6)
        ref_p99 = round(float(np.percentile(tri_dev, 99)), 6)

    # Assign each triangle to its dominant canonical side (+Z, -Z, -X, +X, -Y, +Y)
    axes_mat = np.vstack([vec for _, vec in SIDE_AXES])  # (6, 3)
    dots = f_norms @ axes_mat.T  # (F, 6)
    side_idx = np.argmax(dots, axis=1)

    sides_dict: dict[str, dict[str, Any]] = {}
    densities: list[float] = []
    for s_i, (s_name, _) in enumerate(SIDE_AXES):
        smask = side_idx == s_i
        s_tris = int(np.sum(smask))
        s_area = float(np.sum(areas[smask])) if s_tris > 0 else 0.0
        s_dens = (s_tris / s_area) if s_area > 1e-12 else 0.0
        if s_tris > 0 and s_area > 1e-12:
            densities.append(s_dens)
        s_ar_vals = ar[smask]
        s_ar_fin = s_ar_vals[np.isfinite(s_ar_vals)]
        s_mean_ar = float(np.mean(s_ar_fin)) if len(s_ar_fin) > 0 else 0.0
        s_bad_ar = 100.0 * float(np.mean(s_ar_vals > aspect_ratio_bad_thr)) if s_tris > 0 else 0.0

        s_dev_mean = round(float(np.mean(tri_dev[smask])), 6) if (tri_dev is not None and s_tris > 0) else None
        s_dev_p95 = round(float(np.percentile(tri_dev[smask], 95)), 6) if (tri_dev is not None and s_tris > 0) else None

        sides_dict[s_name] = SideMetrics(
            side=s_name,
            triangle_count=s_tris,
            triangle_share_pct=round(100.0 * s_tris / max(n_t, 1), 2),
            surface_area=round(s_area, 5),
            area_share_pct=round(100.0 * s_area / max(total_area, 1e-12), 2),
            density_tris_per_area=round(s_dens, 2),
            mean_aspect_ratio=round(s_mean_ar, 3),
            bad_ar_pct=round(s_bad_ar, 2),
            dev_mean=s_dev_mean,
            dev_p95=s_dev_p95,
        ).to_dict()

    density_cv = (
        float(np.std(densities) / max(float(np.mean(densities)), 1e-12))
        if len(densities) >= 2
        else 0.0
    )
    pose_skew = compute_pose_skew(mesh)

    return MeshAuditReport(
        stage_label=stage_label,
        num_vertices=n_v,
        num_triangles=n_t,
        num_components=num_comp,
        non_manifold_edges=nm_edges,
        non_manifold_vertices=nm_verts,
        degenerate_triangles=n_degen,
        is_watertight=watertight,
        bbox_min=tuple(round(float(x), 5) for x in bmin),
        bbox_max=tuple(round(float(x), 5) for x in bmax),
        bbox_extents=tuple(round(float(x), 5) for x in ext),
        bbox_diag=round(diag, 5),
        surface_area=round(total_area, 5),
        mean_aspect_ratio=round(mean_ar, 4),
        p95_aspect_ratio=round(p95_ar, 4),
        bad_aspect_ratio_pct=round(bad_ar_pct, 2),
        min_angle_p05_deg=round(min_ang_p05, 2),
        bad_min_angle_pct=round(bad_ang_pct, 2),
        density_cv_6sides=round(density_cv, 4),
        max_axis_skew_deg=pose_skew.max_axis_skew_deg,
        obb_aabb_volume_ratio=pose_skew.obb_aabb_volume_ratio,
        is_skewed=pose_skew.is_skewed,
        ref_dev_mean=ref_mean,
        ref_dev_p95=ref_p95,
        ref_dev_p99=ref_p99,
        sides=sides_dict,
        is_self_intersecting=is_self_int,
        self_intersecting_triangles=n_self_int,
        self_intersection_status=si_status,
        normal_consistency=norm_cons,
    )


def print_audit_summary(report: MeshAuditReport) -> None:
    """Print a compact human-readable audit summary to stdout."""
    print(f"\n=== Mesh Audit [{report.stage_label}] ===")
    print(
        f"  Topology : verts={report.num_vertices:,} | tris={report.num_triangles:,} | "
        f"comps={report.num_components} | non_manifold_e={report.non_manifold_edges} | "
        f"degen={report.degenerate_triangles} | watertight={report.is_watertight} | "
        f"self_intersect={report.self_intersection_status}({report.self_intersecting_triangles}) | "
        f"norm_cons={report.normal_consistency:.3f}"
    )
    print(
        f"  Quality  : mean_AR={report.mean_aspect_ratio:.2f} | P95_AR={report.p95_aspect_ratio:.2f} | "
        f"bad_AR(>4)={report.bad_aspect_ratio_pct:.2f}% | P05_min_angle={report.min_angle_p05_deg:.1f} deg | "
        f"6-side density CV={report.density_cv_6sides:.3f}"
    )
    print(
        f"  Geometry : extents={report.bbox_extents} | diag={report.bbox_diag:.4f} | "
        f"area={report.surface_area:.4f} | skew={report.max_axis_skew_deg:.1f} deg "
        f"(OBB/AABB={report.obb_aabb_volume_ratio:.2f}, skewed={report.is_skewed})"
    )
    if report.ref_dev_mean is not None:
        print(
            f"  Ref Dev  : mean={report.ref_dev_mean:.5f} | P95={report.ref_dev_p95:.5f} | P99={report.ref_dev_p99:.5f}"
        )
    print("  6-Side Breakdown:")
    for s_name, sd in report.sides.items():
        dev_str = f" | dev_P95={sd['dev_p95']:.5f}" if sd["dev_p95"] is not None else ""
        print(
            f"    {s_name:10s}: tris={sd['triangle_count']:7,} ({sd['triangle_share_pct']:5.1f}%) | "
            f"area={sd['surface_area']:7.3f} | dens={sd['density_tris_per_area']:8.1f} | "
            f"bad_AR={sd['bad_ar_pct']:5.1f}%{dev_str}"
        )


def save_audit_comparison_figure(
    before_mesh: o3d.geometry.TriangleMesh,
    after_mesh: o3d.geometry.TriangleMesh,
    before_rep: MeshAuditReport,
    after_rep: MeshAuditReport,
    out_png: Path,
    dpi: int = 150,
) -> None:
    """Save side-by-side shaded inspection + 6-side density & quality comparison chart."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 10))

    def _plot_shaded(ax, mesh: o3d.geometry.TriangleMesh, title: str, elev: float, azim: float):
        if len(mesh.triangles) == 0:
            ax.set_title(f"{title} (empty)")
            return
        m_vis = (
            mesh.simplify_quadric_decimation(target_number_of_triangles=20000)
            if len(mesh.triangles) > 20000
            else mesh
        )
        v = np.asarray(m_vis.vertices)
        t = np.asarray(m_vis.triangles)
        ax.plot_trisurf(v[:, 0], v[:, 1], v[:, 2], triangles=t, color="lightgray", edgecolor="none", shade=True)
        ax.view_init(elev=elev, azim=azim)
        ext = np.maximum(np.ptp(v, axis=0), 1e-4)
        ax.set_box_aspect(ext)
        ax.set_title(title)

    _plot_shaded(fig.add_subplot(231, projection="3d"), before_mesh, f"Before: {before_rep.stage_label} (Iso)", 30, -55)
    _plot_shaded(fig.add_subplot(232, projection="3d"), after_mesh, f"After: {after_rep.stage_label} (Iso)", 30, -55)
    _plot_shaded(fig.add_subplot(233, projection="3d"), after_mesh, f"After: {after_rep.stage_label} (Top-Back)", 45, 125)

    # Bar chart 1: 6-side triangle density before vs after
    side_names = [s for s, _ in SIDE_AXES]
    x = np.arange(len(side_names))
    w = 0.36
    ax_d = fig.add_subplot(234)
    d_before = [before_rep.sides.get(s, {}).get("density_tris_per_area", 0.0) for s in side_names]
    d_after = [after_rep.sides.get(s, {}).get("density_tris_per_area", 0.0) for s in side_names]
    ax_d.bar(x - w / 2, d_before, w, label=f"Before (CV={before_rep.density_cv_6sides:.3f})", color="#64748b")
    ax_d.bar(x + w / 2, d_after, w, label=f"After (CV={after_rep.density_cv_6sides:.3f})", color="#2563eb")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(side_names, rotation=25, ha="right")
    ax_d.set_ylabel("Triangles / Area")
    ax_d.set_title("6-Side Triangle Density Balance")
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_d.legend()

    # Bar chart 2: 6-side bad aspect ratio % before vs after
    ax_q = fig.add_subplot(235)
    q_before = [before_rep.sides.get(s, {}).get("bad_ar_pct", 0.0) for s in side_names]
    q_after = [after_rep.sides.get(s, {}).get("bad_ar_pct", 0.0) for s in side_names]
    ax_q.bar(x - w / 2, q_before, w, label=f"Before ({before_rep.bad_aspect_ratio_pct:.1f}%)", color="#dc2626")
    ax_q.bar(x + w / 2, q_after, w, label=f"After ({after_rep.bad_aspect_ratio_pct:.1f}%)", color="#16a34a")
    ax_q.set_xticks(x)
    ax_q.set_xticklabels(side_names, rotation=25, ha="right")
    ax_q.set_ylabel("Bad Triangles (AR > 4) %")
    ax_q.set_title("6-Side Jagged/Sliver Triangle Ratio")
    ax_q.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_q.legend()

    # Bar chart 3: 6-side P95 deviation vs reference (if available)
    ax_e = fig.add_subplot(236)
    e_before = [before_rep.sides.get(s, {}).get("dev_p95") or 0.0 for s in side_names]
    e_after = [after_rep.sides.get(s, {}).get("dev_p95") or 0.0 for s in side_names]
    ax_e.bar(x - w / 2, e_before, w, label="Before P95 Dev", color="#f59e0b")
    ax_e.bar(x + w / 2, e_after, w, label="After P95 Dev", color="#0ea5e9")
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(side_names, rotation=25, ha="right")
    ax_e.set_ylabel("P95 Surface Deviation")
    ax_e.set_title("6-Side Reference Deviation (P95)")
    ax_e.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_e.legend()

    plt.tight_layout()
    fig.savefig(str(out_png), dpi=dpi)
    plt.close(fig)


def save_stage_ledger(
    reports: list[MeshAuditReport],
    out_json: Path,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist structured JSON ledger of all stage diagnostics."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "stages": [r.to_dict() for r in reports],
    }
    if extra:
        payload["summary"] = extra
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def compute_regional_confidence_map(
    mesh: o3d.geometry.TriangleMesh,
    ref_points: np.ndarray | None = None,
    ref_confidence: np.ndarray | None = None,
    low_conf_threshold: float = 0.45,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a per-vertex & 6-side regional confidence/coverage map in [0, 1].

    Combines:
      1. Local MVS/point-cloud support density & proximity (weighted by ``ref_confidence`` when present).
      2. 1-ring surface normal consistency (penalizes localized pitting/cauliflower noise).
    """
    from scipy import sparse

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v == 0 or len(tris) == 0:
        return np.zeros(0, dtype=np.float64), {
            "num_vertices": 0,
            "mean_confidence": 0.0,
            "low_confidence_ratio": 0.0,
            "low_coverage_sides": [],
            "high_noise_sides": [],
            "sides": {},
        }

    mesh.compute_vertex_normals()
    v_norms = np.asarray(mesh.vertex_normals, dtype=np.float64)
    vn_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.divide(v_norms, np.maximum(vn_len, 1.0e-12))

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1.0e-6)

    # 1. Local 1-ring normal consistency in [0, 1]
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj
    n_avg = W @ v_norms
    norm_consistency = np.clip(np.linalg.norm(n_avg, axis=1), 0.0, 1.0)
    # 2-ring smoothed normal consistency separates pitted patches from single-edge creases
    norm_cons_2 = W @ norm_consistency

    # 2. Point-cloud support proximity & local density score in [0, 1]
    has_ref = ref_points is not None and len(ref_points) >= 10
    if has_ref:
        pts_ref = np.asarray(ref_points, dtype=np.float64)
        tree = cKDTree(pts_ref)
        k_q = min(6, len(pts_ref))
        dists, nn_idx = tree.query(verts, k=k_q, workers=-1)
        if k_q == 1:
            d_near = np.asarray(dists, dtype=np.float64)
            d_knn = d_near
            idx_near = np.asarray(nn_idx, dtype=np.int64)
        else:
            d_near = dists[:, 0]
            d_knn = np.mean(dists, axis=1)
            idx_near = nn_idx[:, 0]

        # Scale-relative exponential decay: 1.0 when on observed points, drops when > 1.2% diag away
        prox_score = np.exp(-np.square(d_near / max(0.012 * diag, 1.0e-6)))
        med_knn = max(float(np.median(d_knn)), 1.0e-6)
        density_score = np.clip(med_knn / np.maximum(d_knn, 1.0e-6), 0.15, 1.0)
        support_score = 0.65 * prox_score + 0.35 * density_score
        if ref_confidence is not None and len(ref_confidence) == len(pts_ref):
            c_ref = np.clip(np.asarray(ref_confidence, dtype=np.float64), 0.0, 1.0)
            support_score = support_score * (0.35 + 0.65 * c_ref[idx_near])
        v_conf = np.clip(0.60 * support_score + 0.40 * np.square(norm_cons_2), 0.0, 1.0)
    else:
        support_score = np.ones(n_v, dtype=np.float64)
        v_conf = np.clip(np.square(norm_cons_2), 0.0, 1.0)

    # 3. Per-direction 6-side regional breakdown
    axis_vecs = np.asarray([ax for _, ax in SIDE_AXES], dtype=np.float64)
    side_idx = np.argmax(v_norms @ axis_vecs.T, axis=1)
    sides_report: dict[str, dict[str, Any]] = {}
    low_cov_sides: list[str] = []
    high_noise_sides: list[str] = []

    for si, (s_name, _) in enumerate(SIDE_AXES):
        sm = side_idx == si
        cnt = int(np.sum(sm))
        if cnt == 0:
            sides_report[s_name] = {
                "vertices": 0,
                "mean_confidence": 0.0,
                "mean_support": 0.0,
                "mean_normal_consistency": 0.0,
                "low_confidence_pct": 100.0,
            }
            low_cov_sides.append(s_name)
            continue
        m_conf = float(np.mean(v_conf[sm]))
        m_sup = float(np.mean(support_score[sm]))
        m_nc = float(np.mean(norm_cons_2[sm]))
        low_pct = 100.0 * float(np.mean(v_conf[sm] < float(low_conf_threshold)))
        sides_report[s_name] = {
            "vertices": cnt,
            "mean_confidence": round(m_conf, 4),
            "mean_support": round(m_sup, 4),
            "mean_normal_consistency": round(m_nc, 4),
            "low_confidence_pct": round(low_pct, 2),
        }
        if m_sup < 0.58 or low_pct > 35.0:
            low_cov_sides.append(s_name)
        if m_nc < 0.90:
            high_noise_sides.append(s_name)

    report = {
        "num_vertices": n_v,
        "has_reference_points": bool(has_ref),
        "mean_confidence": round(float(np.mean(v_conf)), 4),
        "p10_confidence": round(float(np.percentile(v_conf, 10)), 4),
        "low_confidence_ratio": round(float(np.mean(v_conf < float(low_conf_threshold))), 4),
        "low_coverage_sides": low_cov_sides,
        "high_noise_sides": high_noise_sides,
        "sides": sides_report,
    }
    return v_conf, report


def evaluate_detail_preservation_guard(
    before_mesh: o3d.geometry.TriangleMesh,
    after_mesh: o3d.geometry.TriangleMesh,
    vertex_confidence: np.ndarray | None = None,
    high_conf_threshold: float = 0.60,
    sharp_angle_deg: float = 25.0,
    max_detail_loss: float = 0.38,
    min_sharpness_retention: float = 0.58,
    max_confident_p95_drift_frac: float = 0.025,
    exclude_artifact_mask: np.ndarray | None = None,
    structural_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate detail preservation strictly on clean high-confidence & structural regions before vs. after fairing.

    Vertices tagged as ``misaligned_seam_artifacts`` (``exclude_artifact_mask``) are excluded
    so flattening verified MVS double-shell artifacts never triggers a false rollback.
    """
    vb = np.asarray(before_mesh.vertices, dtype=np.float64)
    tb = np.asarray(before_mesh.triangles, dtype=np.int32)
    va = np.asarray(after_mesh.vertices, dtype=np.float64)
    ta = np.asarray(after_mesh.triangles, dtype=np.int32)
    if len(vb) == 0 or len(tb) == 0 or len(va) == 0 or len(ta) == 0:
        return {"evaluated": False, "passed": True, "reason": "empty_mesh"}

    diag = max(float(np.linalg.norm(vb.max(axis=0) - vb.min(axis=0))), 1.0e-6)
    if vertex_confidence is not None and len(vertex_confidence) == len(vb):
        v_conf = np.asarray(vertex_confidence, dtype=np.float64)
    else:
        v_conf = np.ones(len(vb), dtype=np.float64)

    high_conf_v = v_conf >= float(high_conf_threshold)
    if structural_mask is not None and len(structural_mask) == len(vb):
        high_conf_v = high_conf_v | np.asarray(structural_mask, dtype=bool)
    if exclude_artifact_mask is not None and len(exclude_artifact_mask) == len(vb):
        high_conf_v = high_conf_v & (~np.asarray(exclude_artifact_mask, dtype=bool))
    if int(np.sum(high_conf_v)) < 20:
        return {
            "evaluated": False,
            "passed": True,
            "action": "skipped",
            "reason": "insufficient_clean_vertices",
            "clean_vertices": int(np.sum(high_conf_v)),
        }

    def _mean_sharp_dihedral_deg(
        verts: np.ndarray,
        tris: np.ndarray,
        v_mask: np.ndarray | None = None,
        thr_deg: float = 25.0,
    ) -> tuple[float, int]:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        tn = np.cross(v1 - v0, v2 - v0)
        tl = np.linalg.norm(tn, axis=1, keepdims=True)
        tn = np.divide(tn, np.maximum(tl, 1.0e-12))

        e0 = np.sort(tris[:, [0, 1]], axis=1)
        e1 = np.sort(tris[:, [1, 2]], axis=1)
        e2 = np.sort(tris[:, [2, 0]], axis=1)
        all_e = np.vstack([e0, e1, e2])
        tids = np.tile(np.arange(len(tris), dtype=np.int32), 3)
        order = np.lexsort((all_e[:, 1], all_e[:, 0]))
        es = all_e[order]
        ts = tids[order]
        same = (es[:-1, 0] == es[1:, 0]) & (es[:-1, 1] == es[1:, 1])
        idx = np.nonzero(same)[0]
        if len(idx) == 0:
            return 0.0, 0
        e_u = es[idx, 0]
        e_v = es[idx, 1]
        if v_mask is not None:
            keep_m = v_mask[e_u] & v_mask[e_v]
            idx = idx[keep_m]
            if len(idx) == 0:
                return 0.0, 0
        dots = np.clip(np.sum(tn[ts[idx]] * tn[ts[idx + 1]], axis=1), -1.0, 1.0)
        angs = np.degrees(np.arccos(dots))
        sharp = angs >= float(thr_deg)
        if not np.any(sharp):
            return 0.0, 0
        return float(np.mean(angs[sharp])), int(np.sum(sharp))

    sharp_before_deg, n_sharp_before = _mean_sharp_dihedral_deg(vb, tb, high_conf_v, thr_deg=sharp_angle_deg)
    # Map confident mask to after_mesh if vertex count matches, else evaluate globally
    if len(va) == len(vb):
        sharp_after_deg, n_sharp_after = _mean_sharp_dihedral_deg(va, ta, high_conf_v, thr_deg=sharp_angle_deg)
        disp_conf = np.linalg.norm(va[high_conf_v] - vb[high_conf_v], axis=1)
        conf_p95_drift = float(np.percentile(disp_conf, 95))
    else:
        sharp_after_deg, n_sharp_after = _mean_sharp_dihedral_deg(va, ta, None, thr_deg=sharp_angle_deg)
        tree_a = cKDTree(va)
        d_ba, _ = tree_a.query(vb[high_conf_v], k=1, workers=-1)
        conf_p95_drift = float(np.percentile(d_ba, 95))

    conf_p95_drift_frac = conf_p95_drift / diag
    if n_sharp_before >= 10 and sharp_before_deg > 1.0:
        sharpness_retention = float(np.clip(sharp_after_deg / sharp_before_deg, 0.0, 1.5))
    else:
        sharpness_retention = 1.0

    # Detail loss score in [0, 1]: penalizes sharpness drop + excessive drift on high-confidence regions
    sharp_loss = max(0.0, 1.0 - min(1.0, sharpness_retention))
    drift_pen = min(1.0, conf_p95_drift_frac / max(float(max_confident_p95_drift_frac), 1.0e-6))
    detail_loss_score = float(np.clip(0.65 * sharp_loss + 0.35 * max(0.0, drift_pen - 0.5) * 0.5, 0.0, 1.0))

    reasons: list[str] = []
    if sharpness_retention < float(min_sharpness_retention):
        reasons.append(f"sharpness_retention={sharpness_retention:.3f}<{min_sharpness_retention:.2f}")
    if detail_loss_score > float(max_detail_loss):
        reasons.append(f"detail_loss={detail_loss_score:.3f}>{max_detail_loss:.2f}")
    if conf_p95_drift_frac > float(max_confident_p95_drift_frac):
        reasons.append(f"conf_p95_drift={conf_p95_drift_frac:.4f}>{max_confident_p95_drift_frac:.4f}")

    return {
        "evaluated": True,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "confident_vertices": int(np.sum(high_conf_v)),
        "sharp_edges_before": n_sharp_before,
        "sharp_edges_after": n_sharp_after,
        "sharp_dihedral_before_deg": round(sharp_before_deg, 2),
        "sharp_dihedral_after_deg": round(sharp_after_deg, 2),
        "sharpness_retention": round(sharpness_retention, 4),
        "confident_p95_drift_frac": round(conf_p95_drift_frac, 5),
        "detail_loss_score": round(detail_loss_score, 4),
    }


def diagnose_sample_upstream_inputs(
    sample_name: str,
    sample_dir: Path,
    output_dir: Path,
    mesh: o3d.geometry.TriangleMesh | None = None,
    ref_points: np.ndarray | None = None,
    ref_confidence: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate a factual upstream diagnostic report across frames, masks, poses, MVS, depth, and mesh."""
    import csv

    diag: dict[str, Any] = {
        "sample_name": sample_name,
        "issues_detected": [],
        "pose": {},
        "mask": {},
        "frames": {},
        "point_cloud": {},
        "regional_confidence": {},
    }

    # 1. Pose & MVS/Depth diagnostics
    pose_path = output_dir / "pose_diagnostics.json"
    if pose_path.exists():
        try:
            pose_d = json.loads(pose_path.read_text(encoding="utf-8"))
            diag["pose"] = pose_d
            if float(pose_d.get("max_angular_gap_deg", 0.0)) > 30.0:
                diag["issues_detected"].append(
                    f"missing_viewpoints_angular_gap({pose_d.get('max_angular_gap_deg'):.1f}deg)"
                )
            if float(pose_d.get("elevation_span_deg", 0.0)) < 12.0:
                diag["issues_detected"].append(
                    f"single_ring_low_elevation_span({pose_d.get('elevation_span_deg'):.1f}deg)"
                )
            if int(pose_d.get("fusion_min_num_pixels_used", 3)) <= 2:
                diag["issues_detected"].append("weak_2view_mvs_fusion_noise_risk")
            fused_n = max(int(pose_d.get("fused_points", 0)), 0)
            void_n = int(pose_d.get("depth_void_fill_points_added", 0))
            diag["point_cloud"]["fused_points"] = fused_n
            diag["point_cloud"]["depth_void_fill_points_added"] = void_n
            diag["point_cloud"]["depth_void_fill_ratio_pct"] = (
                round(100.0 * void_n / fused_n, 3) if fused_n > 0 else None
            )
            if fused_n == 0:
                diag["issues_detected"].append("empty_mvs_fusion")
        except Exception:
            pass

    # 2. Mask diagnostics
    mask_path = output_dir / "mask_diagnostics.json"
    if mask_path.exists():
        try:
            mask_d = json.loads(mask_path.read_text(encoding="utf-8"))
            diag["mask"] = mask_d
            if float(mask_d.get("consecutive_iou_min", 1.0)) < 0.25:
                diag["issues_detected"].append(
                    f"fast_camera_jump_low_mask_iou(min={mask_d.get('consecutive_iou_min'):.2f})"
                )
        except Exception:
            pass

    # 3. Frame blur & specular glare/highlight check on sampled sharp frames
    blur_csv = sample_dir / "blur_scores.csv"
    if blur_csv.exists():
        try:
            scores: list[float] = []
            with blur_csv.open("r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for key in ("laplacian_var", "sharpness", "score", "blur_score"):
                        if key in row and row[key]:
                            try:
                                scores.append(float(row[key]))
                            except ValueError:
                                pass
                            break
            if scores:
                arr = np.asarray(scores, dtype=np.float64)
                diag["frames"]["blur_csv_rows"] = int(len(arr))
                diag["frames"]["sharpness_p10"] = round(float(np.percentile(arr, 10)), 2)
                diag["frames"]["sharpness_median"] = round(float(np.median(arr)), 2)
                diag["frames"]["sharpness_p90"] = round(float(np.percentile(arr, 90)), 2)
        except Exception:
            pass

    frames_dir = sample_dir / "frames_sharp"
    if frames_dir.exists():
        try:
            import cv2

            imgs = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")))
            diag["frames"]["num_sharp_frames"] = len(imgs)
            if imgs:
                step = max(1, len(imgs) // 12)
                glare_ratios: list[float] = []
                for p in imgs[::step][:12]:
                    im = cv2.imread(str(p))
                    if im is None:
                        continue
                    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
                    # Specular glare proxy: very high brightness (V >= 242) with low saturation (S <= 35)
                    glare_mask = (hsv[:, :, 2] >= 242) & (hsv[:, :, 1] <= 35)
                    glare_ratios.append(float(np.mean(glare_mask)))
                if glare_ratios:
                    mean_g = float(np.mean(glare_ratios))
                    max_g = float(np.max(glare_ratios))
                    diag["frames"]["specular_glare_mean_pct"] = round(100.0 * mean_g, 2)
                    diag["frames"]["specular_glare_max_pct"] = round(100.0 * max_g, 2)
                    if mean_g > 0.04 or max_g > 0.08:
                        diag["issues_detected"].append(
                            f"high_specular_glare_frames(mean={100.0 * mean_g:.1f}%,max={100.0 * max_g:.1f}%)"
                        )
        except Exception:
            pass

    # 4. Regional confidence map & misaligned-seam vs. structural-detail classification
    if mesh is not None and len(mesh.vertices) > 0:
        v_conf_map, reg_rep = compute_regional_confidence_map(mesh, ref_points=ref_points, ref_confidence=ref_confidence)
        diag["regional_confidence"] = reg_rep
        if reg_rep.get("low_coverage_sides"):
            diag["issues_detected"].append(
                f"low_coverage_sides({','.join(reg_rep['low_coverage_sides'])})"
            )
        if reg_rep.get("high_noise_sides"):
            diag["issues_detected"].append(
                f"high_noise_sides({','.join(reg_rep['high_noise_sides'])})"
            )
        try:
            from nckh_2.backends.smoothing import classify_seam_artifacts_vs_structural_details

            _, _, _, cls_rep = classify_seam_artifacts_vs_structural_details(
                mesh,
                vertex_confidence=v_conf_map,
            )
            diag["seam_artifact_classification"] = cls_rep
            if float(cls_rep.get("misaligned_seam_artifacts_pct", 0.0)) >= 5.0:
                diag["issues_detected"].append(
                    f"misaligned_seam_artifacts({cls_rep.get('misaligned_seam_artifacts_pct'):.1f}%)"
                )
        except Exception:
            pass

    return diag


def diagnose_pointcloud_to_mesh_artifacts(
    pc: o3d.geometry.PointCloud,
    raw_mesh: o3d.geometry.TriangleMesh,
    refined_mesh: o3d.geometry.TriangleMesh | None = None,
) -> dict[str, Any]:
    """Compare input point cloud density/normals against reconstructed mesh to isolate spike/void causes."""
    pts = np.asarray(pc.points, dtype=np.float64)
    if len(pts) < 30 or len(raw_mesh.vertices) == 0:
        return {"evaluated": False, "reason": "insufficient_points_or_mesh"}

    tree = cKDTree(pts)
    k_nn = min(16, len(pts))
    d_nn, idx = tree.query(pts, k=k_nn, workers=-1)
    mean_nn = np.mean(d_nn[:, 1:], axis=1) if k_nn > 1 else d_nn.ravel()
    med_nn = max(float(np.median(mean_nn)), 1.0e-9)
    sparse_pct = 100.0 * float(np.mean(mean_nn > 2.5 * med_nn))

    if not pc.has_normals() or len(pc.normals) != len(pts):
        pc_tmp = o3d.geometry.PointCloud(pc)
        pc_tmp.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=min(20, len(pts))))
        pnorm = np.asarray(pc_tmp.normals, dtype=np.float64)
    else:
        pnorm = np.asarray(pc.normals, dtype=np.float64)
    pnorm = np.divide(pnorm, np.maximum(np.linalg.norm(pnorm, axis=1, keepdims=True), 1.0e-12))

    if k_nn > 1:
        n_avg = np.mean(pnorm[idx[:, 1:]], axis=1)
        n_avg = np.divide(n_avg, np.maximum(np.linalg.norm(n_avg, axis=1, keepdims=True), 1.0e-12))
        n_ang = np.degrees(np.arccos(np.clip(np.sum(pnorm * n_avg, axis=1), -1.0, 1.0)))
        bad_norm_pct = 100.0 * float(np.mean(n_ang > 45.0))
        norm_p95_deg = float(np.percentile(n_ang, 95))
    else:
        bad_norm_pct = 0.0
        norm_p95_deg = 0.0

    vr = np.asarray(raw_mesh.vertices, dtype=np.float64)
    tr = np.asarray(raw_mesh.triangles, dtype=np.int32)
    diag = max(float(np.linalg.norm(vr.max(axis=0) - vr.min(axis=0))), 1.0e-6)
    dr, _ = tree.query(vr, k=1, workers=-1)
    ar_r, _, _ = compute_triangle_quality(vr, tr)
    raw_spike_pct = 100.0 * float(np.mean(ar_r > 6.0)) if len(ar_r) > 0 else 0.0

    rep: dict[str, Any] = {
        "evaluated": True,
        "pc_num_points": int(len(pts)),
        "pc_median_spacing": round(med_nn, 5),
        "pc_sparse_void_border_pct": round(sparse_pct, 2),
        "pc_bad_normal_gt45deg_pct": round(bad_norm_pct, 2),
        "pc_normal_div_p95_deg": round(norm_p95_deg, 2),
        "raw_mesh_far_from_pc_gt2pct_diag_pct": round(100.0 * float(np.mean(dr > 0.02 * diag)), 2),
        "raw_mesh_p95_dist_to_pc": round(float(np.percentile(dr, 95)), 5),
        "raw_mesh_spike_tris_ar_gt6_pct": round(raw_spike_pct, 2),
    }
    if refined_mesh is not None and len(refined_mesh.vertices) > 0:
        vf = np.asarray(refined_mesh.vertices, dtype=np.float64)
        tf = np.asarray(refined_mesh.triangles, dtype=np.int32)
        df, _ = tree.query(vf, k=1, workers=-1)
        ar_f, _, _ = compute_triangle_quality(vf, tf)
        rep["refined_mesh_p95_dist_to_pc"] = round(float(np.percentile(df, 95)), 5)
        rep["refined_mesh_spike_tris_ar_gt6_pct"] = round(
            100.0 * float(np.mean(ar_f > 6.0)) if len(ar_f) > 0 else 0.0, 2
        )
    return rep


def compute_actual_mesh_displacement(
    mesh_before: o3d.geometry.TriangleMesh,
    mesh_after: o3d.geometry.TriangleMesh,
) -> dict[str, Any]:
    """Measure true vertex/surface displacement between before & after meshes (prevents silent no-op edits)."""
    v0 = np.asarray(mesh_before.vertices, dtype=np.float64)
    v1 = np.asarray(mesh_after.vertices, dtype=np.float64)
    if len(v0) == 0 or len(v1) == 0:
        return {"mean_disp_pct_diag": 0.0, "p95_disp_pct_diag": 0.0, "max_disp_pct_diag": 0.0, "moved_gt_1pct_diag_pct": 0.0}
    diag = max(float(np.linalg.norm(v0.max(axis=0) - v0.min(axis=0))), 1.0e-6)
    n0 = min(len(v0), 25000)
    n1 = min(len(v1), 25000)
    v0_s = v0[np.linspace(0, len(v0) - 1, n0, dtype=np.int64)]
    v1_s = v1[np.linspace(0, len(v1) - 1, n1, dtype=np.int64)]
    d_0_to_1, _ = cKDTree(v1).query(v0_s, k=1, workers=-1)
    d_1_to_0, _ = cKDTree(v0).query(v1_s, k=1, workers=-1)
    d = np.concatenate([d_0_to_1, d_1_to_0])
    return {
        "mean_disp_pct_diag": round(float(np.mean(d) / diag * 100.0), 3),
        "p95_disp_pct_diag": round(float(np.percentile(d, 95) / diag * 100.0), 3),
        "max_disp_pct_diag": round(float(np.max(d) / diag * 100.0), 3),
        "moved_gt_1pct_diag_pct": round(float(np.mean(d > 0.01 * diag) * 100.0), 2),
        "before_to_after_mean_pct_diag": round(float(np.mean(d_0_to_1) / diag * 100.0), 3),
        "after_to_before_mean_pct_diag": round(float(np.mean(d_1_to_0) / diag * 100.0), 3),
    }


def render_6view_before_after_sheet(
    mesh_before: o3d.geometry.TriangleMesh,
    mesh_after: o3d.geometry.TriangleMesh,
    out_png: Path,
    title: str = "",
) -> dict[str, Any]:
    """Render a 6-view orthographic shaded Before-vs-After comparison PNG on CPU (0 MB VRAM).

    Returns actual displacement stats plus path to saved PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    views = [
        ("top_+Z", (0, 1, 2, 1.0), np.array([0.2, 0.3, 0.93]), 2, 1.0),
        ("front_-Y", (0, 2, 1, -1.0), np.array([0.2, -0.92, 0.33]), 1, -1.0),
        ("back_+Y", (0, 2, 1, 1.0), np.array([0.2, 0.92, 0.33]), 1, 1.0),
        ("left_-X", (1, 2, 0, -1.0), np.array([-0.92, 0.25, 0.30]), 0, -1.0),
        ("right_+X", (1, 2, 0, 1.0), np.array([0.92, 0.25, 0.30]), 0, 1.0),
        ("bottom_-Z", (0, 1, 2, -1.0), np.array([0.2, 0.3, -0.93]), 2, -1.0),
    ]

    def _draw_one(ax: Any, mesh: o3d.geometry.TriangleMesh, spec: tuple[Any, ...], label: str) -> None:
        _, (ax_x, ax_y, ax_z, z_sign), light, n_ax, n_sign = spec
        m = o3d.geometry.TriangleMesh(mesh)
        m.compute_triangle_normals()
        v = np.asarray(m.vertices, dtype=np.float64)
        t = np.asarray(m.triangles, dtype=np.int32)
        tn = np.asarray(m.triangle_normals, dtype=np.float64)
        if len(v) == 0 or len(t) == 0:
            ax.set_title(f"{label} (empty)", fontsize=8)
            return
        vis = (tn[:, n_ax] * n_sign) > -0.05
        t_vis = t[vis]
        tn_vis = tn[vis]
        if len(t_vis) == 0:
            t_vis, tn_vis = t, tn
        # Cap drawn triangles for fast CPU rendering while keeping crisp shading
        if len(t_vis) > 45000:
            stride = max(1, len(t_vis) // 45000)
            t_vis = t_vis[::stride]
            tn_vis = tn_vis[::stride]
        x2, y2, zd = v[:, ax_x], v[:, ax_y], v[:, ax_z] * z_sign
        order = np.argsort(zd[t_vis].mean(axis=1))
        t_ord = t_vis[order]
        tn_ord = tn_vis[order]
        lu = light / np.linalg.norm(light)
        shade = np.clip(0.22 + 0.78 * np.abs(tn_ord @ lu), 0.15, 0.98)
        polys = np.stack([x2[t_ord], y2[t_ord]], axis=-1)
        cols = np.column_stack([shade, shade, shade, np.ones_like(shade)])
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", antialiased=False))
        ax.set_xlim(float(x2.min()) - 0.05, float(x2.max()) + 0.05)
        ax.set_ylim(float(y2.min()) - 0.05, float(y2.max()) + 0.05)
        ax.set_aspect("equal")
        ax.set_facecolor("#3a3a3a")
        ax.set_title(label, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.2), dpi=120)
    for idx, sp in enumerate(views):
        _draw_one(axes[0, idx], mesh_before, sp, f"BEFORE: {sp[0]}")
        _draw_one(axes[1, idx], mesh_after, sp, f"AFTER: {sp[0]}")
    if title:
        fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)

    disp = compute_actual_mesh_displacement(mesh_before, mesh_after)
    disp["output_png"] = str(out_png)
    return disp
