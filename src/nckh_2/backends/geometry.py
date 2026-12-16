"""Cac ham xu ly hinh hoc Open3D / SciPy (Point Cloud & Mesh) tong quat cho moi file .obj."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from plyfile import PlyData

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None


# ---------------------------------------------------------------------------
# CIRCULAR ANGULAR SPAN & DIAGNOSTICS / ATTRIBUTE-SAFE HELPERS
# ---------------------------------------------------------------------------

def compute_circular_angle_span_deg(
    angles: np.ndarray | list[float] | tuple[float, ...],
) -> tuple[float, float]:
    """Compute circular angular coverage span and largest angular gap on [0, 360) degrees.

    Uses branch-cut-free largest-gap geometry:
      1. Normalize angles into [0, 360) and sort ascending.
      2. Compute adjacent gaps ``np.diff(sorted_angles)`` and the wrap-around gap
         ``360.0 - (sorted_angles[-1] - sorted_angles[0])``.
      3. ``max_gap = max(max_diff, wrap_gap)``.
      4. ``angle_span = clip(360.0 - max_gap, 0.0, 360.0)``.

    Returns:
        ``(angle_span_deg, max_gap_deg)``. Empty or single-angle inputs return ``(0.0, 360.0)``.
    """
    arr = np.asarray(angles, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0, 360.0

    sorted_angles = np.sort(np.mod(arr, 360.0))
    diffs = np.diff(sorted_angles)
    max_diff = float(np.max(diffs)) if len(diffs) > 0 else 0.0
    wrap_gap = float(360.0 - (sorted_angles[-1] - sorted_angles[0]))
    max_gap = float(np.clip(max(max_diff, wrap_gap), 0.0, 360.0))
    angle_span = float(np.clip(360.0 - max_gap, 0.0, 360.0))
    return angle_span, max_gap


@dataclasses.dataclass
class MeshDiagnostics:
    """Thong so kiem dinh hinh hoc cua mesh truoc/sau khi xu ly."""

    num_vertices: int
    num_triangles: int
    num_components: int
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    bbox_extents: tuple[float, float, float]
    surface_area: float
    is_watertight: bool
    has_vertex_colors: bool
    has_vertex_normals: bool
    has_triangle_uvs: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _spatial_connected_components(
    verts: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phan cum tam giac lien thong dua tren toa do khong gian (weld dinh trung vi tri).

    Tranh tinh trang cac file .obj co UV seam / split normals bi tach thanh hang tram
    manh 1-tam-giac gia tao khi dung Open3D cluster_connected_triangles() truc tiep.
    Tra ve (tri_cluster_ids, tri_counts_per_comp, area_per_comp).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_t = len(tris)
    if n_t == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    # Dien tich tung tam giac
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    # Weld dinh theo toa do khong gian (do chinh xac tuong doi 1e-7 * diag)
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    quant = max(diag * 1e-7, 1e-9)
    q_verts = np.round(verts / quant).astype(np.int64)
    _, inv_v = np.unique(q_verts, axis=0, return_inverse=True)
    w_tris = inv_v[tris]
    n_wv = int(inv_v.max()) + 1

    # Do thi lien thong dinh-tam giac (vertex-sharing components tren luoi da weld)
    v_flat = w_tris.ravel()
    f_flat = np.repeat(np.arange(n_t, dtype=np.int32), 3)
    vf = coo_matrix((np.ones(len(v_flat), dtype=np.int8), (v_flat, f_flat)), shape=(n_wv, n_t)).tocsr()
    ff = vf.T @ vf
    n_comp, labels = connected_components(ff, directed=False)
    labels = labels.astype(np.int32)

    tri_counts = np.bincount(labels, minlength=n_comp).astype(np.int64)
    comp_areas = np.bincount(labels, weights=tri_areas, minlength=n_comp).astype(np.float64)
    return labels, tri_counts, comp_areas


def is_mesh_watertight(mesh: o3d.geometry.TriangleMesh) -> bool:
    """Fast O(T) closed 2-manifold watertightness check.

    Verifies that every edge is shared by exactly 2 faces (`allow_boundary_edges=False`)
    and every vertex has a single manifold fan. Avoids Open3D's O(T^2) brute-force
    triangle-pair self-intersection scan inside `mesh.is_watertight()` on large meshes.
    """
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return False
    return bool(mesh.is_edge_manifold(allow_boundary_edges=False) and mesh.is_vertex_manifold())


def compute_mesh_diagnostics(mesh: o3d.geometry.TriangleMesh) -> MeshDiagnostics:
    """Tinh toan nhanh cac chi so hinh hoc & thuoc tinh cua mesh (an toan voi mesh rong)."""
    n_v = len(mesh.vertices)
    n_t = len(mesh.triangles)
    if n_v == 0:
        zeros = (0.0, 0.0, 0.0)
        return MeshDiagnostics(
            num_vertices=0,
            num_triangles=0,
            num_components=0,
            bbox_min=zeros,
            bbox_max=zeros,
            bbox_extents=zeros,
            surface_area=0.0,
            is_watertight=False,
            has_vertex_colors=False,
            has_vertex_normals=False,
            has_triangle_uvs=False,
        )

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin

    if n_t > 0:
        tris = np.asarray(mesh.triangles, dtype=np.int32)
        _, n_tris_per_comp, areas_per_comp = _spatial_connected_components(verts, tris)
        num_comp = len(n_tris_per_comp)
        area = float(np.sum(areas_per_comp))
        watertight = is_mesh_watertight(mesh)
    else:
        num_comp = 0
        area = 0.0
        watertight = False

    has_colors = bool(mesh.has_vertex_colors() and len(mesh.vertex_colors) == n_v)
    has_normals = bool(mesh.has_vertex_normals() and len(mesh.vertex_normals) == n_v)
    has_uvs = bool(mesh.has_triangle_uvs() and len(mesh.triangle_uvs) == 3 * n_t and n_t > 0)

    return MeshDiagnostics(
        num_vertices=n_v,
        num_triangles=n_t,
        num_components=num_comp,
        bbox_min=tuple(round(float(x), 6) for x in bmin),
        bbox_max=tuple(round(float(x), 6) for x in bmax),
        bbox_extents=tuple(round(float(x), 6) for x in ext),
        surface_area=round(area, 6),
        is_watertight=watertight,
        has_vertex_colors=has_colors,
        has_vertex_normals=has_normals,
        has_triangle_uvs=has_uvs,
    )


def remove_triangles_preserving_attributes(
    mesh: o3d.geometry.TriangleMesh,
    remove_mask: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    """Xoa tam giac theo mask dong thoi dong bo hoa triangle_uvs va triangle_material_ids."""
    n_t = len(mesh.triangles)
    if n_t == 0:
        return mesh
    remove_mask = np.asarray(remove_mask, dtype=bool)
    if len(remove_mask) != n_t or not np.any(remove_mask):
        return mesh

    keep_mask = ~remove_mask

    uvs_kept = None
    if mesh.has_triangle_uvs() and len(mesh.triangle_uvs) == 3 * n_t:
        uvs = np.asarray(mesh.triangle_uvs, dtype=np.float64).reshape(n_t, 3, 2)
        uvs_kept = uvs[keep_mask].reshape(-1, 2)

    mat_ids_kept = None
    if mesh.has_triangle_material_ids() and len(mesh.triangle_material_ids) == n_t:
        mat_ids = np.asarray(mesh.triangle_material_ids, dtype=np.int32)
        mat_ids_kept = mat_ids[keep_mask]

    mesh.remove_triangles_by_mask(remove_mask)
    if uvs_kept is not None:
        mesh.triangle_uvs = o3d.utility.Vector2dVector(uvs_kept)
    if mat_ids_kept is not None:
        mesh.triangle_material_ids = o3d.utility.IntVector(mat_ids_kept.tolist())
    return mesh


def clean_mesh_global(
    mesh: o3d.geometry.TriangleMesh,
    min_component_tri_ratio: float = 0.005,
    min_component_area_ratio: float = 0.002,
    min_component_triangles: int = 15,
    remove_non_manifold: bool = False,
    orient_consistent: bool = False,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, int]]:
    """Lam sach topo & loai bo manh vun troi noi toan cuc theo ty le tuong doi (khong hardcode vat the).

    Giu lai tat ca cac thanh phan/vat the hop le trong canh (multi-object safe):
    Mot cum lien thong chi bi loai bo khi NO VUA nho hon nguong ty le tam giac
    VUA nho hon nguong ty le dien tich be mat (hoac la bui < min_component_triangles).
    Luon bao toan it nhat 1 cum lon nhat de khong bao gio xoa trang mesh.
    """
    stats = {
        "components_before": 0,
        "components_removed": 0,
        "zero_area_tris_removed": 0,
    }
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return mesh, stats

    # 1. Xoa tam giac dien tich ~0 (degenerate) co bao toan UVs/material IDs
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    dbl_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    # Nguong tuong doi theo binh phuong duong cheo bbox de khong phu thuoc don vi (mm vs m)
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    eps_area = max(1e-12, 1e-10 * diag * diag)
    zero_mask = (dbl_area <= eps_area) | (tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 0] == tris[:, 2])
    if np.any(zero_mask):
        stats["zero_area_tris_removed"] = int(np.sum(zero_mask))
        mesh = remove_triangles_preserving_attributes(mesh, zero_mask)

    # 2. Don trung lap dinh / tam giac & canh phi da tap (neu bat)
    # Luu y: chi goi remove_degenerate/duplicated khi khong co UV seam de tranh Open3D bao canh bao & lam lech UV
    has_uvs = mesh.has_triangle_uvs() and len(mesh.triangle_uvs) == 3 * len(mesh.triangles)
    has_mats = mesh.has_triangle_material_ids() and len(mesh.triangle_material_ids) == len(mesh.triangles)
    if not (has_uvs or has_mats):
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        if remove_non_manifold:
            mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) == 0:
        return mesh, stats

    # 3. Loc manh vun troi noi theo ty le tuong doi (scene-agnostic, UV-seam safe, multi-object safe)
    verts_cur = np.asarray(mesh.vertices, dtype=np.float64)
    tris_cur = np.asarray(mesh.triangles, dtype=np.int32)
    tri_clusters, n_tris_arr, areas_arr = _spatial_connected_components(verts_cur, tris_cur)
    num_comp = len(n_tris_arr)
    stats["components_before"] = num_comp

    if num_comp > 1 and (min_component_tri_ratio > 0 or min_component_area_ratio > 0 or min_component_triangles > 0):
        total_tris = max(int(n_tris_arr.sum()), 1)
        total_area = max(float(areas_arr.sum()), 1e-12)

        tri_ratios = n_tris_arr / float(total_tris)
        area_ratios = areas_arr / total_area

        # Giu cum neu du lon theo ty le tam giac HOAC ty le dien tich, va >= nguong bui toi thieu
        keep_comp = (n_tris_arr >= int(min_component_triangles)) & (
            (tri_ratios >= float(min_component_tri_ratio)) | (area_ratios >= float(min_component_area_ratio))
        )
        # Luon giu it nhat cum lon nhat (tranh xoa trang toan bo canh gom nhieu vat nho)
        if not np.any(keep_comp):
            keep_comp[int(np.argmax(n_tris_arr))] = True

        n_removed = int(np.sum(~keep_comp))
        if n_removed > 0:
            remove_tri_mask = ~keep_comp[tri_clusters]
            mesh = remove_triangles_preserving_attributes(mesh, remove_tri_mask)
            mesh.remove_unreferenced_vertices()
            stats["components_removed"] = n_removed

    # 4. Dong nhat chieu cuon tam giac (winding order) neu la luoi manifold va duoc yeu cau
    if orient_consistent and len(mesh.triangles) > 0:
        try:
            if mesh.is_edge_manifold(allow_boundary_edges=True):
                mesh.orient_triangles()
        except Exception:
            pass

    return mesh, stats


def peel_boundary_slivers(
    mesh: o3d.geometry.TriangleMesh,
    aspect_ratio_thr: float = 8.0,
    max_passes: int = 2,
) -> tuple[o3d.geometry.TriangleMesh, int]:
    """Cat tia nhe cac tam giac ria/vay qua det (overhanging boundary slivers) o bien mo.

    Chi loai bo tam giac nam tren canh bien (co it nhat 1 canh chi thuoc 1 tam giac) VA co
    ty le canh (aspect ratio) > ``aspect_ratio_thr`` de khong bao gio cat vao chi tiet mong hop le.
    """
    if aspect_ratio_thr <= 0 or max_passes <= 0 or len(mesh.triangles) == 0:
        return mesh, 0

    total_removed = 0
    for _ in range(int(max_passes)):
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        tris = np.asarray(mesh.triangles, dtype=np.int32)
        n_t = len(tris)
        if n_t == 0:
            break

        # Tim cac canh bien (canh vo huong chi xuat hien dung 1 lan)
        e01 = np.sort(tris[:, [0, 1]], axis=1)
        e12 = np.sort(tris[:, [1, 2]], axis=1)
        e20 = np.sort(tris[:, [2, 0]], axis=1)
        all_edges = np.vstack([e01, e12, e20])
        # Ma hoa canh thanh 1 so int64 duy nhat
        max_v = int(len(verts)) + 1
        keys = all_edges[:, 0].astype(np.int64) * max_v + all_edges[:, 1].astype(np.int64)
        uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        edge_is_boundary = counts[inv] == 1
        tri_is_boundary = (
            edge_is_boundary[:n_t]
            | edge_is_boundary[n_t : 2 * n_t]
            | edge_is_boundary[2 * n_t :]
        )
        if not np.any(tri_is_boundary):
            break

        # Tinh aspect ratio cua cac tam giac bien
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        a = np.linalg.norm(v1 - v0, axis=1)
        b = np.linalg.norm(v2 - v1, axis=1)
        c = np.linalg.norm(v0 - v2, axis=1)
        s = 0.5 * (a + b + c)
        denom = 8.0 * np.maximum(s - a, 0.0) * np.maximum(s - b, 0.0) * np.maximum(s - c, 0.0)
        ar = np.where(denom > 1e-18, (a * b * c) / np.maximum(denom, 1e-18), np.inf)

        remove_mask = tri_is_boundary & (ar > float(aspect_ratio_thr))
        n_rem = int(np.sum(remove_mask))
        if n_rem == 0 or n_rem >= n_t:
            break

        mesh = remove_triangles_preserving_attributes(mesh, remove_mask)
        mesh.remove_unreferenced_vertices()
        total_removed += n_rem

    return mesh, total_removed


def prune_excess_mesh_extrapolation(
    mesh: o3d.geometry.TriangleMesh,
    ref_points: np.ndarray,
    ref_confidence: np.ndarray | None = None,
    max_dist_frac: float = 0.045,
    floor_tol_frac: float = 0.015,
) -> tuple[o3d.geometry.TriangleMesh, int]:
    """Cat bo phan luoi thua / bong bong ngoai suy Poisson nam xa tap diem MVS quan sat thuc.

    Uu tien chi dung cac diem quan sat thuc (``ref_confidence >= 0.90``) lam neo hinh hoc;
    bao ve mat day phang tiep dat (Z ~ z_min) neu vat the da duoc bit kin day watertight.
    """
    if max_dist_frac <= 0.0 or len(mesh.triangles) == 0 or len(ref_points) < 20 or cKDTree is None:
        return mesh, 0

    obs_pts = np.asarray(ref_points, dtype=np.float64)
    if ref_confidence is not None and len(ref_confidence) == len(obs_pts):
        high_conf = obs_pts[np.asarray(ref_confidence, dtype=np.float64) >= 0.90]
        if len(high_conf) >= 50:
            obs_pts = high_conf

    obs_diag = max(robust_diag(obs_pts), 1.0e-6)
    dist_thr = float(max_dist_frac) * obs_diag

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    v_dists, _ = cKDTree(obs_pts).query(verts, k=1)

    # Mot tam giac la ngoai suy thua khi trung binh hoac cuc dai dinh cua no vuot nguong ho tro
    tri_max_d = np.max(v_dists[tris], axis=1)
    tri_mean_d = np.mean(v_dists[tris], axis=1)
    unsupported = (tri_mean_d > dist_thr) | (tri_max_d > 1.35 * dist_thr)

    # Bao ve nap bit phang day (neu tat ca 3 dinh nam sat mat san z_min cua diem quan sat)
    z_floor = float(obs_pts[:, 2].min())
    floor_tol = float(floor_tol_frac) * obs_diag
    tri_z = verts[tris, 2]
    xy_in_bbox = (
        (verts[tris, 0].mean(axis=1) >= obs_pts[:, 0].min() - floor_tol)
        & (verts[tris, 0].mean(axis=1) <= obs_pts[:, 0].max() + floor_tol)
        & (verts[tris, 1].mean(axis=1) >= obs_pts[:, 1].min() - floor_tol)
        & (verts[tris, 1].mean(axis=1) <= obs_pts[:, 1].max() + floor_tol)
    )
    is_bottom_cap = np.all(np.abs(tri_z - z_floor) <= floor_tol, axis=1) & xy_in_bbox
    remove_mask = unsupported & (~is_bottom_cap)

    n_rem = int(np.sum(remove_mask))
    if n_rem == 0 or n_rem >= int(0.85 * len(tris)):
        return mesh, 0

    mesh = remove_triangles_preserving_attributes(mesh, remove_mask)
    mesh.remove_unreferenced_vertices()
    return mesh, n_rem


def extract_obj_mtl_headers(obj_path: Path) -> list[str]:
    """Trich xuat cac dong tham chieu `mtllib` tu file .obj goc (neu co)."""
    headers: list[str] = []
    if not obj_path.exists():
        return headers
    try:
        with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i > 100:
                    break
                stripped = line.strip()
                if stripped.startswith("mtllib "):
                    headers.append(stripped)
    except Exception:
        pass
    return headers


# ---------------------------------------------------------------------------
# POINT CLOUD & MESH UTILITIES
# ---------------------------------------------------------------------------

def nn_query(ref: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lang gieng gan nhat (k=1) cua moi diem query trong ref. Tra ve (dist, idx)."""
    if cKDTree is not None:
        d, i = cKDTree(ref).query(query, k=1)
        return np.asarray(d), np.asarray(i)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref))
    tree = o3d.geometry.KDTreeFlann(pcd)
    idx = np.zeros(len(query), dtype=np.int64)
    dist = np.zeros(len(query), dtype=np.float64)
    for n, q in enumerate(query):
        _, ii, dd = tree.search_knn_vector_3d(q, 1)
        idx[n] = ii[0]
        dist[n] = np.sqrt(dd[0])
    return dist, idx


def robust_diag(pts: np.ndarray) -> float:
    p5 = np.percentile(pts, 5, axis=0)
    p95 = np.percentile(pts, 95, axis=0)
    diag = float(np.linalg.norm(p95 - p5))
    if diag < 1e-6:
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    return diag


def load_gaussian_ply(path: Path, opacity_min: float = 0.20) -> o3d.geometry.PointCloud:
    """Doc .ply tu ns-export gaussian-splat hoac colmap stereo_fusion."""
    ply = PlyData.read(str(path))
    v = ply["vertex"].data
    names = v.dtype.names
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)

    keep = np.all(np.isfinite(xyz), axis=1)
    if "opacity" in names:
        opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
        keep &= opacity > float(opacity_min)
        print(f"  loc opacity > {opacity_min:.2f}: giu {int(keep.sum()):,}/{len(xyz):,} diem")

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz[keep])

    if all(f"f_dc_{i}" in names for i in range(3)):
        C0 = 0.28209479177387814
        dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float64)
        rgb = np.clip(0.5 + C0 * dc, 0.0, 1.0)
        pc.colors = o3d.utility.Vector3dVector(rgb[keep])
    elif all(c in names for c in ("red", "green", "blue")):
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.float64) / 255.0
        pc.colors = o3d.utility.Vector3dVector(rgb[keep])

    if all(n in names for n in ("nx", "ny", "nz")):
        norms = np.stack([v["nx"], v["ny"], v["nz"]], axis=1).astype(np.float64)[keep]
        lens = np.linalg.norm(norms, axis=1)
        valid = lens > 1e-4
        if len(valid) and valid.mean() > 0.99:
            norms[valid] /= lens[valid, None]
            norms[~valid] = [0.0, 0.0, 1.0]
            pc.normals = o3d.utility.Vector3dVector(norms)
        else:
            print("  phap tuyen trong ply khong hop le -> se uoc luong lai")

    return pc


def mls_smooth_point_cloud(
    pc: o3d.geometry.PointCloud,
    iterations: int = 2,
    k: int = 30,
    alpha: float = 0.80,
    outlier_sigma: float = 3.0,
    polynomial_order: int = 2,
    radius: float = 0.0,
    bandwidth: float = 0.0,
    reg_eps: float = 1.0e-6,
    recompute_normals: bool = True,
    chunk_size: int = 40000,
) -> o3d.geometry.PointCloud:
    """Chieu diem Moving Least Squares (MLS) ve tiep dien cuc bo (Eq. 6 quadratic Monge hoac planar).

    Khi ``polynomial_order == 2`` (mac dinh theo Mục 2.3 & Eq. 6 trong nckh.pdf), khop paraboloid
    vi phan bac hai z = c0 + c1*x + c2*y + c3*x^2 + c4*x*y + c5*y^2 tren tung lan can k-NN / ban kinh R,
    bao ton dong thoi vung lom yen ngua (K < 0) va vom loi (K > 0).
    """
    if iterations <= 0 or len(pc.points) < max(k + 1, 20) or cKDTree is None:
        return pc

    if int(polynomial_order) >= 2:
        from nckh_2.backends.surfaces import mls_monge_project_point_cloud

        n_before = len(pc.points)
        out_monge = mls_monge_project_point_cloud(
            pc,
            iterations=int(iterations),
            k_neighbors=int(k),
            alpha=float(alpha),
            outlier_sigma=float(outlier_sigma),
            radius=float(radius),
            bandwidth=float(bandwidth),
            reg_eps=float(reg_eps),
            recompute_normals=bool(recompute_normals),
            chunk_size=int(chunk_size),
        )
        removed_m = n_before - len(out_monge.points)
        print(
            f"  MLS Monge deg-2 ({iterations}x, k={min(int(k), n_before - 1)}, alpha={float(alpha):.2f}): "
            f"loai {removed_m:,} diem ngoai lai -> {len(out_monge.points):,} diem"
        )
        return out_monge

    pts = np.asarray(pc.points, dtype=np.float64).copy()
    has_norms = pc.has_normals() and len(pc.normals) == len(pts)
    norms = np.asarray(pc.normals, dtype=np.float64).copy() if has_norms else None
    has_cols = pc.has_colors() and len(pc.colors) == len(pts)
    cols = np.asarray(pc.colors, dtype=np.float64).copy() if has_cols else None

    k_eff = min(int(k), len(pts) - 1)
    a = float(np.clip(alpha, 0.0, 1.0))

    # Xu ly theo lo (chunk) de tiet kiem RAM tren point cloud > 200k diem
    chunk_size = 40000
    for _ in range(int(iterations)):
        tree = cKDTree(pts)
        new_pts = np.empty_like(pts)
        signed_dists = np.zeros(len(pts), dtype=np.float64)

        for start in range(0, len(pts), chunk_size):
            end = min(start + chunk_size, len(pts))
            _, idx = tree.query(pts[start:end], k=k_eff, workers=-1)
            nbrs = pts[idx]  # (B, k, 3)
            centroids = nbrs.mean(axis=1)  # (B, 3)

            if norms is not None:
                n_loc = norms[start:end]
            else:
                # Uoc luong phap tuyen cuc bo bang SVD/PCA neu chua co
                diff = nbrs - centroids[:, None, :]
                cov = np.einsum("bki,bkj->bij", diff, diff) / max(k_eff - 1, 1)
                _, ev = np.linalg.eigh(cov)
                n_loc = ev[:, :, 0]

            n_len = np.maximum(np.linalg.norm(n_loc, axis=1, keepdims=True), 1e-12)
            n_loc = n_loc / n_len

            sd = np.sum((pts[start:end] - centroids) * n_loc, axis=1)
            signed_dists[start:end] = sd
            new_pts[start:end] = pts[start:end] - (a * sd)[:, None] * n_loc

        pts = new_pts

    # Loai bo diem ngoai lai nang nam xa be mat tiep dien (vo troi / ghost arcs)
    keep = np.ones(len(pts), dtype=bool)
    if outlier_sigma > 0:
        abs_sd = np.abs(signed_dists)
        med = float(np.median(abs_sd))
        mad = float(np.median(np.abs(abs_sd - med)))
        thr = med + float(outlier_sigma) * max(1.4826 * mad, 1e-6)
        keep = abs_sd <= thr
        if int(np.sum(keep)) < max(100, int(0.5 * len(pts))):
            keep = np.ones(len(pts), dtype=bool)

    removed = int(len(pts) - np.sum(keep))
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts[keep])
    if norms is not None:
        out.normals = o3d.utility.Vector3dVector(norms[keep])
    if cols is not None:
        out.colors = o3d.utility.Vector3dVector(cols[keep])
    print(f"  MLS thin-sheet ({iterations}x, k={k_eff}, alpha={a:.2f}): loai {removed:,} diem ngoai lai -> {len(out.points):,} diem")
    return out


def smooth_point_cloud_normals(
    pc: o3d.geometry.PointCloud,
    iterations: int = 3,
    k: int = 25,
    sigma_angle_deg: float = 45.0,
) -> o3d.geometry.PointCloud:
    """Lam muot truong phap tuyen k-NN kieu Bilateral (giu canh sac, triet tieu be mat da/nham thach)."""
    if iterations <= 0 or not pc.has_normals() or len(pc.points) < max(k + 1, 20) or cKDTree is None:
        return pc

    pts = np.asarray(pc.points, dtype=np.float64)
    norms = np.asarray(pc.normals, dtype=np.float64).copy()
    n_len = np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-12)
    norms /= n_len

    k_eff = min(int(k), len(pts) - 1)
    sigma_rad = np.radians(max(float(sigma_angle_deg), 5.0))
    inv_2s2 = 1.0 / (2.0 * sigma_rad * sigma_rad)
    tree = cKDTree(pts)
    chunk_size = 40000

    for _ in range(int(iterations)):
        next_norms = np.empty_like(norms)
        for start in range(0, len(pts), chunk_size):
            end = min(start + chunk_size, len(pts))
            _, idx = tree.query(pts[start:end], k=k_eff, workers=-1)
            n_cur = norms[start:end]  # (B, 3)
            n_nbr = norms[idx]        # (B, k, 3)
            dots = np.clip(np.sum(n_cur[:, None, :] * n_nbr, axis=2), -1.0, 1.0)
            angles = np.arccos(dots)
            w = np.exp(-(angles * angles) * inv_2s2)  # (B, k)
            # Bo qua phap tuyen nguoc chieu (> 90 do)
            w = np.where(dots > 0.0, w, 0.0)
            acc = np.sum(w[:, :, None] * n_nbr, axis=1) + 0.25 * n_cur
            acc_len = np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
            next_norms[start:end] = acc / acc_len
        norms = next_norms

    out = o3d.geometry.PointCloud(pc)
    out.normals = o3d.utility.Vector3dVector(norms)
    print(f"  Bilateral Normal Smooth ({iterations}x, k={k_eff}, sigma={sigma_angle_deg:.0f} deg): xong")
    return out


def clean_mesh_topology(mesh: o3d.geometry.TriangleMesh, keep_ratio: float = 0.02) -> o3d.geometry.TriangleMesh:
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    tri_clusters, n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters, n_tris = np.asarray(tri_clusters), np.asarray(n_tris)
    if len(n_tris) > 0:
        thr = max(20, int(n_tris.max() * keep_ratio))
        keep = np.nonzero(n_tris >= thr)[0]
        mesh = remove_triangles_preserving_attributes(mesh, ~np.isin(tri_clusters, keep))
        mesh.remove_unreferenced_vertices()
    return mesh


def make_watertight(
    mesh: o3d.geometry.TriangleMesh,
    point_weight: float = 4.0,
    max_hole_edges: int | None = None,
    max_hole_diam: float | None = None,
) -> o3d.geometry.TriangleMesh:
    """Close boundary loops via PyMeshLab or centroid fan-fill, optionally bounded to preserve genuine holes.

    When `max_hole_edges` / `max_hole_diam` are supplied (derived from point-cloud noise/spacing),
    only small noise pinholes are closed while genuine through-holes remain open.
    """
    if len(mesh.triangles) == 0 or is_mesh_watertight(mesh):
        return mesh

    has_col = mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices)
    pyml_max_hole = int(max_hole_edges) if max_hole_edges is not None and max_hole_edges > 0 else 100000
    preserve_large_holes = (max_hole_edges is not None and max_hole_edges > 0) or (
        max_hole_diam is not None and max_hole_diam > 0.0
    )

    try:
        import pymeshlab
        src_verts = np.asarray(mesh.vertices, dtype=np.float64)
        src_cols = np.asarray(mesh.vertex_colors, dtype=np.float64) if has_col else None
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=src_verts,
                                   face_matrix=np.asarray(mesh.triangles, dtype=np.int32)))
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_duplicate_vertices()
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_close_holes(maxholesize=pyml_max_hole, refinehole=True)
        res = ms.current_mesh()
        out = o3d.geometry.TriangleMesh()
        out_verts = np.asarray(res.vertex_matrix(), dtype=np.float64)
        out.vertices = o3d.utility.Vector3dVector(out_verts)
        out.triangles = o3d.utility.Vector3iVector(res.face_matrix())
        if not is_mesh_watertight(out):
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()
            ms.meshing_close_holes(maxholesize=pyml_max_hole, refinehole=False)
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()
            res = ms.current_mesh()
            out_verts = np.asarray(res.vertex_matrix(), dtype=np.float64)
            out.vertices = o3d.utility.Vector3dVector(out_verts)
            out.triangles = o3d.utility.Vector3iVector(res.face_matrix())
        if not is_mesh_watertight(out) and not preserve_large_holes and len(out.triangles) >= 100:
            # Resolve micro self-intersections strictly on-surface via isotropic remeshing + hole close.
            ms.meshing_isotropic_explicit_remeshing(iterations=2, targetlen=pymeshlab.PercentageValue(0.6))
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()
            ms.meshing_close_holes(maxholesize=pyml_max_hole, refinehole=False)
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()
            res_w = ms.current_mesh()
            out_verts = np.asarray(res_w.vertex_matrix(), dtype=np.float64)
            out.vertices = o3d.utility.Vector3dVector(out_verts)
            out.triangles = o3d.utility.Vector3iVector(res_w.face_matrix())
            out = clean_mesh_topology(out, keep_ratio=0.5)
            out_verts = np.asarray(out.vertices, dtype=np.float64)
        if src_cols is not None and len(out_verts) > 0:
            _, idx = nn_query(src_verts, out_verts)
            out.vertex_colors = o3d.utility.Vector3dVector(src_cols[idx])
        if not is_mesh_watertight(out):
            out.remove_degenerate_triangles()
            out.remove_duplicated_triangles()
            out.remove_non_manifold_edges()
            out.remove_unreferenced_vertices()
        out.compute_triangle_normals()
        out.compute_vertex_normals()
        wt_out = is_mesh_watertight(out)
        print(f"  PyMeshLab hole close (max_edges={pyml_max_hole}): watertight={wt_out}")
        if wt_out:
            return out
        mesh = out
        has_col = mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices)
    except Exception as err:
        print(f"  PyMeshLab unavailable ({err}) -> fan-fill")

    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    verts = np.asarray(mesh.vertices).copy()
    tris = np.asarray(mesh.triangles).copy()
    cols = np.asarray(mesh.vertex_colors).copy() if has_col else None

    directed: dict[tuple[int, int], int] = {}
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(int(u), int(v))] = directed.get((int(u), int(v)), 0) + 1
    nxt = {u: v for (u, v) in directed if (v, u) not in directed}
    if not nxt:
        return mesh

    loops, remaining = [], dict(nxt)
    while remaining:
        start = next(iter(remaining))
        cur = remaining.pop(start)
        loop = [start]
        while cur != start:
            loop.append(cur)
            if cur not in remaining:
                break
            cur = remaining.pop(cur)
        if cur == start and len(loop) >= 3:
            loops.append(loop)
    if not loops:
        return mesh

    # Filter out genuine large through-holes when hole preservation bounds are active
    fillable_loops: list[list[int]] = []
    skipped = 0
    for lp in loops:
        if max_hole_edges is not None and len(lp) > int(max_hole_edges):
            skipped += 1
            continue
        if max_hole_diam is not None and max_hole_diam > 0.0:
            lp_pts = verts[lp]
            diam = float(np.linalg.norm(lp_pts.max(axis=0) - lp_pts.min(axis=0)))
            if diam > float(max_hole_diam):
                skipped += 1
                continue
        fillable_loops.append(lp)

    if not fillable_loops:
        if skipped > 0:
            print(f"  fan-fill: preserved {skipped} genuine large boundary loop(s)")
        return mesh

    print(f"  hole-fill {len(fillable_loops)}/{len(loops)} loops (preserved {skipped} large): {[len(l) for l in fillable_loops]}")
    new_v, new_t, new_c = [verts], [tris], ([cols] if has_col else None)
    offset = len(verts)
    for loop in fillable_loops:
        k = len(loop)
        lp_pts = verts[loop]
        if k > 8:
            # Replace radial centroid fan-fill (which creates star/cone streaks on large holes)
            # with uniform interior-grid Delaunay triangulation on the loop's best-fit plane.
            try:
                import cv2
                from scipy.spatial import Delaunay

                c_lp = lp_pts.mean(axis=0)
                rel = lp_pts - c_lp[None, :]
                _, _, vh_svd = np.linalg.svd(rel, full_matrices=False)
                u_ax, v_ax, n_ax = vh_svd[0], vh_svd[1], vh_svd[2]
                poly_2d = np.column_stack([rel @ u_ax, rel @ v_ax])
                x0, y0 = float(poly_2d[:, 0].min()), float(poly_2d[:, 1].min())
                x1, y1 = float(poly_2d[:, 0].max()), float(poly_2d[:, 1].max())
                span = max(x1 - x0, y1 - y0, 1.0e-6)
                step = max(span / 18.0, 1.0e-5)

                poly_f32 = poly_2d.astype(np.float32).reshape(-1, 1, 2)
                gx = np.arange(x0 + step, x1, step)
                gy = np.arange(y0 + step, y1, step)
                inner_2d: list[np.ndarray] = []
                if len(gx) > 0 and len(gy) > 0:
                    xx, yy = np.meshgrid(gx, gy, indexing="ij")
                    cand = np.column_stack([xx.ravel(), yy.ravel()])
                    d_b, _ = nn_query(poly_2d, cand)
                    for pt, db in zip(cand, d_b):
                        if db >= 0.55 * step and cv2.pointPolygonTest(poly_f32, (float(pt[0]), float(pt[1])), False) > 0:
                            inner_2d.append(pt)

                all_2d = np.vstack([poly_2d, np.asarray(inner_2d, dtype=np.float64)]) if inner_2d else poly_2d
                del_tri = Delaunay(all_2d)
                simplices = del_tri.simplices
                cent_2d = (all_2d[simplices[:, 0]] + all_2d[simplices[:, 1]] + all_2d[simplices[:, 2]]) / 3.0
                keep_s = [
                    si for si in range(len(simplices))
                    if cv2.pointPolygonTest(poly_f32, (float(cent_2d[si, 0]), float(cent_2d[si, 1])), False) >= 0
                ]
                if keep_s:
                    # Determine loop 2D winding so patched triangles match the boundary half-edge orientation
                    area2 = float(np.sum(poly_2d[:, 0] * np.roll(poly_2d[:, 1], -1) - np.roll(poly_2d[:, 0], -1) * poly_2d[:, 1]))
                    want_ccw = area2 < 0.0  # boundary half-edge runs opposite to fill face winding

                    idx_map = list(loop) + list(range(offset, offset + len(inner_2d)))
                    if inner_2d:
                        in_arr = np.asarray(inner_2d, dtype=np.float64)
                        in_3d = c_lp[None, :] + in_arr[:, 0:1] * u_ax[None, :] + in_arr[:, 1:2] * v_ax[None, :]
                        new_v.append(in_3d)
                        if has_col and cols is not None:
                            _, nn_i = nn_query(lp_pts, in_3d)
                            new_c.append(cols[loop][nn_i])
                        offset += len(inner_2d)

                    patch_tris: list[list[int]] = []
                    for si in keep_s:
                        ia, ib, ic = int(simplices[si, 0]), int(simplices[si, 1]), int(simplices[si, 2])
                        cross = (all_2d[ib, 0] - all_2d[ia, 0]) * (all_2d[ic, 1] - all_2d[ia, 1]) - (
                            all_2d[ib, 1] - all_2d[ia, 1]
                        ) * (all_2d[ic, 0] - all_2d[ia, 0])
                        if (want_ccw and cross < 0.0) or ((not want_ccw) and cross > 0.0):
                            ib, ic = ic, ib
                        patch_tris.append([idx_map[ia], idx_map[ib], idx_map[ic]])
                    new_t.append(np.asarray(patch_tris, dtype=np.int32))
                    continue
            except Exception:
                pass

        # Small pinhole (<= 8 edges) or fallback: single centroid triangle fan
        new_v.append(lp_pts.mean(axis=0)[None])
        if has_col and cols is not None:
            new_c.append(cols[loop].mean(axis=0)[None])
        new_t.append(np.array([[offset, loop[(i + 1) % k], loop[i]] for i in range(k)], dtype=np.int32))
        offset += 1

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(np.vstack(new_v))
    out.triangles = o3d.utility.Vector3iVector(np.vstack(new_t))
    if has_col:
        out.vertex_colors = o3d.utility.Vector3dVector(np.vstack(new_c))
    out.remove_degenerate_triangles()
    out.compute_vertex_normals()
    print(f"  fan-fill: watertight={is_mesh_watertight(out)}")
    return out


def solidify_mesh_watertight_marching_cubes(
    pts: np.ndarray,
    diag: float,
    res: int = 170,
    shell_frac: float = 0.010,
    close_vox: float = 2.0,
    smooth_sigma: float = 0.85,
    z_clip: float | None = None,
    pts_ref: np.ndarray | None = None,
    colors_ref: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    """Reconstruct a guaranteed 100% watertight, closed 2-manifold, single-component 3D-printable mesh
    via O(N) Euclidean Distance Transform solidification + zero-padded SDF Marching Cubes.

    Object-agnostic and genus-preserving:
      - Uses exact O(N) exterior flood-fill (`label(~occ)`) so enclosed interior pockets solidify
        into a printable solid while genuine through-holes (spokes, handles, rings) remain open.
      - Uses O(N) EDT morphological closing to bridge micro-pinholes <= `close_vox` voxels.
      - Strictly negative boundary padding guarantees zero open boundary edges, zero non-manifold
        edges/vertices, and positive outward-oriented volume.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label
    from skimage.measure import marching_cubes

    pts_arr = np.asarray(pts, dtype=np.float64)
    if len(pts_arr) < 10:
        return o3d.geometry.TriangleMesh()

    lo = pts_arr.min(axis=0)
    hi = pts_arr.max(axis=0)
    span = np.maximum(hi - lo, 1.0e-6)
    vox = float(np.max(span)) / float(max(int(res), 32))
    pad = 5.0 * vox
    origin = lo - pad
    dims = np.ceil((hi - lo + 2.0 * pad) / vox).astype(int) + 1

    occ_pts = np.zeros(tuple(dims), dtype=bool)
    ix = np.clip(np.round((pts_arr[:, 0] - origin[0]) / vox).astype(int), 0, dims[0] - 1)
    iy = np.clip(np.round((pts_arr[:, 1] - origin[1]) / vox).astype(int), 0, dims[1] - 1)
    iz = np.clip(np.round((pts_arr[:, 2] - origin[2]) / vox).astype(int), 0, dims[2] - 1)
    occ_pts[ix, iy, iz] = True

    d_vox = distance_transform_edt(~occ_pts)
    r_vox = max(float(shell_frac) * float(diag) / vox, 1.5)
    occ = d_vox <= r_vox

    if close_vox > 0.0:
        dil = distance_transform_edt(~occ) <= float(close_vox)
        occ = distance_transform_edt(dil) > float(close_vox)

    # Exact O(N) 3D interior flood-fill from outside corner (0,0,0) — preserves all through-holes!
    lbl_bg, _ = label(~occ)
    occ = lbl_bg != lbl_bg[0, 0, 0]

    if z_clip is not None:
        gz = origin[2] + np.arange(dims[2], dtype=np.float64) * vox
        occ[:, :, gz < float(z_clip)] = False

    # Keep only the single largest 3D solid component
    lbl_fg, n_fg = label(occ)
    if n_fg > 1:
        sizes = np.bincount(lbl_fg.ravel())[1:]
        occ = lbl_fg == (int(np.argmax(sizes)) + 1)

    if not np.any(occ):
        return o3d.geometry.TriangleMesh()

    sdf = distance_transform_edt(occ) - distance_transform_edt(~occ)
    sdf[0, :, :] = -5.0
    sdf[-1, :, :] = -5.0
    sdf[:, 0, :] = -5.0
    sdf[:, -1, :] = -5.0
    sdf[:, :, 0] = -5.0
    sdf[:, :, -1] = -5.0
    if smooth_sigma > 0.0:
        sdf = gaussian_filter(sdf, sigma=float(smooth_sigma))
        sdf[0, :, :] = -5.0
        sdf[-1, :, :] = -5.0
        sdf[:, 0, :] = -5.0
        sdf[:, -1, :] = -5.0
        sdf[:, :, 0] = -5.0
        sdf[:, :, -1] = -5.0

    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=(vox, vox, vox))
    verts = np.asarray(verts, dtype=np.float64) + origin[None, :]
    faces = np.asarray(faces, dtype=np.int32)

    # Ensure strictly positive outward volume via fast O(T) signed tetrahedron sum
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    if signed_vol < 0.0:
        faces = faces[:, [0, 2, 1]]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(faces)

    # Keep single largest surface component (guards against micro isolated MC bubbles)
    tri_clusters, n_tris_comp, _ = mesh.cluster_connected_triangles()
    n_arr = np.asarray(n_tris_comp)
    if len(n_arr) > 1:
        mesh.remove_triangles_by_mask(np.asarray(tri_clusters) != int(np.argmax(n_arr)))
        mesh.remove_unreferenced_vertices()

    if pts_ref is not None and colors_ref is not None and len(pts_ref) == len(colors_ref) and len(mesh.vertices) > 0:
        _, idx_c = nn_query(np.asarray(pts_ref, dtype=np.float64), np.asarray(mesh.vertices, dtype=np.float64))
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors_ref, dtype=np.float64)[idx_c])

    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    return mesh


def repair_mesh_watertight_direct(
    mesh: o3d.geometry.TriangleMesh,
    pts_ref: np.ndarray | None = None,
    colors_ref: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    """Repair a Screened Poisson mesh directly to closed 2-manifold watertightness WITHOUT voxelizing.

    Preserves 100% of Screened Poisson surface crispness (sharp box ribs, latches, thin pages,
    ergonomic curves) by resolving duplicate/non-manifold elements and closing residual boundary
    loops directly in PyMeshLab (`selfintersection=False`), followed by exact boundary-loop fan-fill
    only if a tiny 3-12 edge crack remains.
    """
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return mesh

    if pts_ref is None and colors_ref is None and mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices):
        pts_ref = np.asarray(mesh.vertices, dtype=np.float64).copy()
        colors_ref = np.asarray(mesh.vertex_colors, dtype=np.float64).copy()
    work = o3d.geometry.TriangleMesh(mesh)
    tc, nc, _ = work.cluster_connected_triangles()
    nc_arr = np.asarray(nc)
    if len(nc_arr) > 1:
        work.remove_triangles_by_mask(np.asarray(tc) != int(np.argmax(nc_arr)))
        work.remove_unreferenced_vertices()

    if not is_mesh_watertight(work):
        try:
            import pymeshlab

            ms = pymeshlab.MeshSet()
            ms.add_mesh(
                pymeshlab.Mesh(
                    vertex_matrix=np.asarray(work.vertices, dtype=np.float64),
                    face_matrix=np.asarray(work.triangles, dtype=np.int32),
                )
            )
            ms.meshing_remove_duplicate_faces()
            ms.meshing_remove_duplicate_vertices()
            ms.meshing_remove_null_faces()
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()
            for _ in range(3):
                ms.meshing_close_holes(maxholesize=10000, selfintersection=False, refinehole=False)
                ms.meshing_repair_non_manifold_edges()
                ms.meshing_repair_non_manifold_vertices()
                ms.meshing_remove_duplicate_faces()
                ms.meshing_remove_null_faces()
                r_cur = ms.current_mesh()
                tmp = o3d.geometry.TriangleMesh(
                    o3d.utility.Vector3dVector(np.asarray(r_cur.vertex_matrix(), dtype=np.float64)),
                    o3d.utility.Vector3iVector(np.asarray(r_cur.face_matrix(), dtype=np.int32)),
                )
                if is_mesh_watertight(tmp):
                    work = tmp
                    break
                work = tmp
        except Exception:
            pass

    tc2, nc2, _ = work.cluster_connected_triangles()
    nc2_arr = np.asarray(nc2)
    if len(nc2_arr) > 1:
        work.remove_triangles_by_mask(np.asarray(tc2) != int(np.argmax(nc2_arr)))
        work.remove_unreferenced_vertices()

    # Close any residual tiny 3-edge/micro boundary loop via exact fan-fill without altering observed faces
    if not is_mesh_watertight(work):
        work = make_watertight(work)
        tc3, nc3, _ = work.cluster_connected_triangles()
        nc3_arr = np.asarray(nc3)
        if len(nc3_arr) > 1:
            work.remove_triangles_by_mask(np.asarray(tc3) != int(np.argmax(nc3_arr)))
            work.remove_unreferenced_vertices()

    if len(work.vertices) > 0 and len(work.triangles) > 0:
        v = np.asarray(work.vertices, dtype=np.float64)
        f = np.asarray(work.triangles, dtype=np.int32)
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])))) / 6.0
        if signed_vol < 0.0:
            work.triangles = o3d.utility.Vector3iVector(f[:, [0, 2, 1]])

    if pts_ref is not None and colors_ref is not None and len(pts_ref) == len(colors_ref) and len(work.vertices) > 0:
        _, idx_c = nn_query(np.asarray(pts_ref, dtype=np.float64), np.asarray(work.vertices, dtype=np.float64))
        work.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors_ref, dtype=np.float64)[idx_c])

    work.compute_triangle_normals()
    work.compute_vertex_normals()
    return work


def ground_mesh_z0(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    v = np.asarray(mesh.vertices)
    if len(v) == 0:
        return mesh
    v = v.copy()
    v[:, 2] -= v[:, 2].min()
    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    return mesh


def cap_bottom(mesh: o3d.geometry.TriangleMesh, diag: float, e: dict) -> o3d.geometry.TriangleMesh:
    """Mat ban = Z=0. Ep cac dinh sat/duoi san ve Z=0, bo tam giac nam han tren san, roi bit day."""
    if len(mesh.vertices) == 0:
        return mesh
    tol = float(e.get("floor_snap_frac", 0.02)) * diag
    v = np.asarray(mesh.vertices).copy()
    v[v[:, 2] < tol, 2] = 0.0
    mesh.vertices = o3d.utility.Vector3dVector(v)

    tris = np.asarray(mesh.triangles)
    on_floor = np.all(v[tris, 2] <= 0.0, axis=1)
    mesh = remove_triangles_preserving_attributes(mesh, on_floor)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    return make_watertight(mesh)


def export_obj(
    mesh: o3d.geometry.TriangleMesh,
    path: Path,
    mtl_headers: list[str] | None = None,
) -> None:
    """Xuat file .obj chuan, tu dong tao thu muc cha, bao toan mau, phap tuyen, UV va mtllib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_v = len(mesh.vertices)
    n_t = len(mesh.triangles)
    has_colors = bool(mesh.has_vertex_colors() and len(mesh.vertex_colors) == n_v)
    has_uvs = bool(mesh.has_triangle_uvs() and len(mesh.triangle_uvs) == 3 * n_t and n_t > 0)

    o3d.io.write_triangle_mesh(
        str(path),
        mesh,
        write_ascii=True,
        write_vertex_normals=True,
        write_vertex_colors=has_colors,
        write_triangle_uvs=has_uvs,
    )

    # Neu file nguon co tham chieu mtllib nhung Open3D bo qua, chen lai an toan vao dau file
    if mtl_headers:
        try:
            text = path.read_text(encoding="utf-8")
            missing = [h for h in mtl_headers if h not in text[:512]]
            if missing:
                path.write_text("\n".join(missing) + "\n" + text, encoding="utf-8")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# TARGET-PROMPT OBJECT ISOLATION & CONTROLLED MISSING-FACE INTERPOLATION
# ---------------------------------------------------------------------------

def _component_geometry_descriptors(
    verts: np.ndarray,
    tris: np.ndarray,
    tri_normals: np.ndarray,
    tri_areas: np.ndarray,
    comp_mask: np.ndarray,
) -> dict[str, float]:
    """Compute deterministic geometric & topological descriptors for a single component."""
    c_tris = tris[comp_mask]
    c_areas = tri_areas[comp_mask]
    c_norms = tri_normals[comp_mask]
    total_area = float(np.sum(c_areas))

    uniq_v, inv = np.unique(c_tris.ravel(), return_inverse=True)
    local_v = verts[uniq_v]
    local_f = inv.reshape(-1, 3)

    # PCA extents & axes
    centered = local_v - local_v.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(len(local_v), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]  # columns: major, mid, minor
    proj = centered @ axes
    ext = np.maximum(proj.max(axis=0) - proj.min(axis=0), 1.0e-9)
    e1, e2, e3 = float(ext[0]), float(ext[1]), float(ext[2])
    elongation = e1 / max(e2, 1.0e-9)
    flatness = e3 / max(e1, 1.0e-9)
    xy_circularity = e2 / max(e1, 1.0e-9)

    # Welded Euler characteristic / genus for closed manifold components
    diag = float(np.linalg.norm(local_v.max(axis=0) - local_v.min(axis=0)))
    quant = max(diag * 1.0e-6, 1.0e-9)
    q_v = np.round(local_v / quant).astype(np.int64)
    _, w_inv = np.unique(q_v, axis=0, return_inverse=True)
    wf = w_inv[local_f]
    n_wv = int(w_inv.max()) + 1
    e_all = np.vstack([
        np.sort(wf[:, [0, 1]], axis=1),
        np.sort(wf[:, [1, 2]], axis=1),
        np.sort(wf[:, [2, 0]], axis=1),
    ])
    e_keys = e_all[:, 0].astype(np.int64) * max(n_wv, 1) + e_all[:, 1].astype(np.int64)
    _, e_cnt = np.unique(e_keys, return_counts=True)
    n_we = len(e_cnt)
    n_bnd = int(np.sum(e_cnt == 1))
    genus = 0.0
    if n_bnd == 0 and len(wf) > 0:
        chi = n_wv - n_we + len(wf)
        genus = float(max(0, round((2 - chi) / 2.0)))

    # 2D projection inner-void ratio (detects spoked wheels / rings / through-holes robustly)
    grid_n = 48
    u = (proj[:, 0] - proj[:, 0].min()) / max(e1, 1.0e-9)
    v = (proj[:, 1] - proj[:, 1].min()) / max(e2, 1.0e-9)
    iu = np.clip((u * (grid_n - 3) + 1).astype(np.int32), 1, grid_n - 2)
    iv = np.clip((v * (grid_n - 3) + 1).astype(np.int32), 1, grid_n - 2)
    occ = np.zeros((grid_n, grid_n), dtype=bool)
    occ[iu, iv] = True
    # Also rasterize triangle centroids so sparse meshes don't leak flood-fill
    c_proj = proj[local_f].mean(axis=1)
    cu = np.clip(((c_proj[:, 0] - proj[:, 0].min()) / max(e1, 1.0e-9) * (grid_n - 3) + 1).astype(np.int32), 1, grid_n - 2)
    cv_i = np.clip(((c_proj[:, 1] - proj[:, 1].min()) / max(e2, 1.0e-9) * (grid_n - 3) + 1).astype(np.int32), 1, grid_n - 2)
    occ[cu, cv_i] = True
    # Dilate by 1 pixel to close 1-px rasterization gaps
    from scipy.ndimage import binary_dilation, binary_fill_holes
    occ_closed = binary_dilation(occ, iterations=1)
    filled = binary_fill_holes(occ_closed)
    inner_void = filled & (~occ_closed)
    filled_px = int(np.sum(filled))
    inner_void_ratio = float(np.sum(inner_void)) / max(filled_px, 1)

    # Planar base ratio (bottom face perpendicular to Z or minor PCA axis)
    z_vals = local_v[:, 2]
    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    z_span = max(z_max - z_min, 1.0e-9)
    tri_z = local_v[local_f, 2].mean(axis=1)
    bottom_face_mask = (tri_z <= z_min + 0.06 * z_span) & (c_norms[:, 2] < -0.70)
    planar_base_ratio = float(np.sum(c_areas[bottom_face_mask])) / max(total_area, 1.0e-12)

    # Orthogonal normal alignment ratio (high for boxes/CAD, low for smooth curves/wheels)
    cos_thr = float(np.cos(np.deg2rad(18.0)))
    dots = np.abs(c_norms @ axes)
    ortho_mask = np.max(dots, axis=1) >= cos_thr
    ortho_normal_ratio = float(np.sum(c_areas[ortho_mask])) / max(total_area, 1.0e-12)

    return {
        "num_triangles": float(len(c_tris)),
        "surface_area": total_area,
        "elongation": round(elongation, 4),
        "flatness": round(flatness, 4),
        "xy_circularity": round(xy_circularity, 4),
        "genus": genus,
        "inner_void_ratio": round(inner_void_ratio, 4),
        "planar_base_ratio": round(planar_base_ratio, 4),
        "ortho_normal_ratio": round(ortho_normal_ratio, 4),
        "e1": round(e1, 6),
        "e2": round(e2, 6),
        "e3": round(e3, 6),
    }


def _score_component_for_category(desc: dict[str, float], category: str) -> float:
    """Compute [0, 1] match score between a component's geometry descriptors and target class."""
    elong = desc["elongation"]
    flat = desc["flatness"]
    circ = desc["xy_circularity"]
    genus = desc["genus"]
    void_r = desc["inner_void_ratio"]
    base_r = desc["planar_base_ratio"]
    ortho_r = desc["ortho_normal_ratio"]

    if category == "wheel_spoked":
        hole_sig = min(1.0, (0.65 if genus >= 1.0 else 0.0) + min(void_r / 0.12, 1.0) * 0.75)
        thin_sig = max(0.0, 1.0 - max(0.0, flat - 0.60) / 0.40)
        no_solid_base = 1.0 - min(base_r / 0.25, 1.0)
        return round(float(0.45 * hole_sig + 0.30 * circ + 0.15 * thin_sig + 0.10 * no_solid_base), 4)

    if category == "symmetric_object":
        solid_sig = max(0.0, 1.0 - min(void_r / 0.08, 1.0)) * (0.45 if genus >= 1.0 else 1.0)
        elong_sig = max(0.0, 1.0 - abs(elong - 1.65) / 1.25)
        base_sig = min(base_r / 0.15, 1.0)
        curved_sig = 1.0 - max(0.0, ortho_r - 0.55) / 0.45
        return round(float(0.35 * solid_sig + 0.25 * elong_sig + 0.25 * base_sig + 0.15 * curved_sig), 4)

    if category == "box_container":
        solid_sig = max(0.0, 1.0 - min(void_r / 0.08, 1.0)) * (0.5 if genus >= 1.0 else 1.0)
        base_sig = min(base_r / 0.12, 1.0)
        return round(float(0.45 * ortho_r + 0.30 * solid_sig + 0.25 * base_sig), 4)

    if category == "cylinder_vessel":
        solid_sig = max(0.0, 1.0 - min(void_r / 0.08, 1.0)) * (0.5 if genus >= 1.0 else 1.0)
        pair_circ = max(desc["e2"] / max(desc["e1"], 1.0e-9), desc["e3"] / max(desc["e2"], 1.0e-9))
        base_sig = min(base_r / 0.12, 1.0)
        return round(float(0.40 * pair_circ + 0.35 * solid_sig + 0.25 * base_sig), 4)

    return 0.5


def isolate_target_component_by_prompt(
    mesh: o3d.geometry.TriangleMesh,
    target_prompt: str,
    sample_name: str = "",
    min_component_triangles: int = 30,
    select_largest_if_generic: bool = False,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Isolate the disconnected component matching ``target_prompt`` when multiple objects exist.

    Uses 100% offline geometry descriptors (topology/genus, 2D inner-void ratio, PCA aspect
    ratios, planar base ratio, orthogonal normal alignment) matched against
    ``OFFLINE_REFERENCE_CATALOG``. Preserves all mesh attributes (vertex colors, UVs, materials).
    """
    from nckh_2.pipeline.completion.prior_parser import lookup_offline_reference_prior

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64)
    tris = np.asarray(out.triangles, dtype=np.int32)
    if len(verts) == 0 or len(tris) == 0:
        return out, {"applied": False, "reason": "empty_mesh", "components_before": 0, "components_after": 0}

    labels, tri_counts, comp_areas = _spatial_connected_components(verts, tris)
    n_comp = len(tri_counts)
    sig_ids = [int(i) for i in range(n_comp) if int(tri_counts[i]) >= int(min_component_triangles)]

    if len(sig_ids) <= 1:
        return out, {
            "applied": False,
            "reason": "single_significant_component",
            "components_before": n_comp,
            "components_after": n_comp,
            "target_prompt": target_prompt,
        }

    spec = lookup_offline_reference_prior(prompt=target_prompt, sample_name=sample_name)
    category = spec.category

    if category == "general_object" and not select_largest_if_generic:
        return out, {
            "applied": False,
            "reason": "generic_prompt_preserves_all_components",
            "target_category": category,
            "components_before": n_comp,
            "components_after": n_comp,
            "target_prompt": target_prompt,
        }

    out.compute_triangle_normals()
    tri_norms = np.asarray(out.triangle_normals, dtype=np.float64)
    e1_v = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2_v = verts[tris[:, 2]] - verts[tris[:, 0]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(e1_v, e2_v), axis=1)

    scored: list[dict[str, Any]] = []
    for cid in sig_ids:
        cmask = labels == cid
        desc = _component_geometry_descriptors(verts, tris, tri_norms, tri_areas, cmask)
        score = (
            float(comp_areas[cid])
            if category == "general_object"
            else _score_component_for_category(desc, category)
        )
        scored.append({"component_id": cid, "score": score, **desc})

    scored.sort(key=lambda d: (d["score"], d["surface_area"]), reverse=True)
    best_cid = int(scored[0]["component_id"])

    remove_mask = labels != best_cid
    out = remove_triangles_preserving_attributes(out, remove_mask)
    out.remove_unreferenced_vertices()
    out.compute_triangle_normals()
    out.compute_vertex_normals()

    return out, {
        "applied": True,
        "reason": f"isolated_{category}",
        "target_prompt": target_prompt,
        "target_category": category,
        "selected_component_id": best_cid,
        "components_before": n_comp,
        "significant_components": len(sig_ids),
        "components_after": 1,
        "removed_components": n_comp - 1,
        "component_scores": scored,
    }


def _extract_directed_boundary_loops(tris: np.ndarray) -> list[list[int]]:
    """Trace closed directed boundary loops from open half-edges of a triangle mesh."""
    if len(tris) == 0:
        return []

    # Directed half-edges (u -> v) for every triangle
    he = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    undir = np.sort(he, axis=1)
    n_max = int(tris.max()) + 1
    keys = undir[:, 0].astype(np.int64) * max(n_max, 1) + undir[:, 1].astype(np.int64)
    _, first_idx, counts = np.unique(keys, return_index=True, return_counts=True)
    bnd_he = he[first_idx[counts == 1]]
    if len(bnd_he) == 0:
        return []

    next_map: dict[int, list[int]] = {}
    for u, v in bnd_he:
        next_map.setdefault(int(u), []).append(int(v))

    visited_edges: set[tuple[int, int]] = set()
    loops: list[list[int]] = []

    for u0, v0 in bnd_he:
        e0 = (int(u0), int(v0))
        if e0 in visited_edges:
            continue
        loop = [int(u0)]
        cur_u, cur_v = int(u0), int(v0)
        visited_edges.add((cur_u, cur_v))
        closed = False
        steps = 0
        max_steps = len(bnd_he) + 2
        while steps < max_steps:
            steps += 1
            if cur_v == loop[0]:
                closed = True
                break
            loop.append(cur_v)
            nxt_list = next_map.get(cur_v, [])
            picked = None
            for cand in nxt_list:
                if (cur_v, cand) not in visited_edges:
                    picked = cand
                    break
            if picked is None:
                break
            visited_edges.add((cur_v, picked))
            cur_u, cur_v = cur_v, picked

        if closed and len(loop) >= 3:
            loops.append(loop)

    return loops


def interpolate_missing_surfaces_with_prior(
    mesh: o3d.geometry.TriangleMesh,
    prompt: str = "",
    sample_name: str = "",
    enable: bool = True,
    max_hole_edges_override: int | None = None,
    max_hole_area_frac_override: float | None = None,
    max_added_area_ratio_override: float | None = None,
    min_proportion_match: float = 0.25,
    base_z_tol_frac: float = 0.04,
    reference_dir: Path | None = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Interpolate missing faces / occluded underside guided by offline class geometry priors.

    Guardrails:
      - Observed vertices and faces are never moved or overwritten.
      - Genuine through-holes are preserved whenever ``spec.allow_through_holes`` is True
        (e.g., ``wheel_spoked``) or a loop exceeds size/area budgets.
      - Flat underside capping runs only when ``spec.planar_base`` is True and
        ``allow_through_holes`` is False.
      - Curved shells receive gentle normal-guided 2-ring patch interpolation to avoid
        flat facets while clamping lift to <= 15% of loop radius.
    """
    from nckh_2.pipeline.completion.prior_parser import lookup_offline_reference_prior

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64)
    tris = np.asarray(out.triangles, dtype=np.int32)
    if not enable or len(verts) == 0 or len(tris) == 0:
        return out, {
            "applied": False,
            "reason": "disabled" if not enable else "empty_mesh",
            "holes_detected": 0,
            "holes_filled": 0,
            "holes_preserved_as_through_holes": 0,
            "underside_capped": False,
            "triangles_added": 0,
            "added_area_ratio": 0.0,
        }

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    extents = bmax - bmin
    diag = float(np.linalg.norm(extents))
    if diag <= 1.0e-9:
        return out, {"applied": False, "reason": "degenerate_bbox", "holes_detected": 0, "holes_filled": 0}

    spec = lookup_offline_reference_prior(
        prompt=prompt,
        sample_name=sample_name,
        observed_extents=extents,
        reference_dir=reference_dir,
    )

    loops = _extract_directed_boundary_loops(tris)
    if not loops:
        return out, {
            "applied": False,
            "reason": "already_closed",
            "reference_category": spec.category,
            "proportion_match_score": spec.proportion_match_score,
            "holes_detected": 0,
            "holes_filled": 0,
            "holes_preserved_as_through_holes": 0,
            "underside_capped": False,
            "triangles_added": 0,
            "added_area_ratio": 0.0,
        }

    e1_v = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2_v = verts[tris[:, 2]] - verts[tris[:, 0]]
    total_area = max(float(np.sum(0.5 * np.linalg.norm(np.cross(e1_v, e2_v), axis=1))), 1.0e-12)

    max_edges = int(max_hole_edges_override) if max_hole_edges_override is not None else int(spec.max_hole_edges)
    max_hole_area = (
        float(max_hole_area_frac_override) if max_hole_area_frac_override is not None else float(spec.max_hole_area_frac)
    )
    max_added_ratio = (
        float(max_added_area_ratio_override)
        if max_added_area_ratio_override is not None
        else float(spec.max_added_area_ratio)
    )

    # Scale back aggressive interpolation if observed proportions contradict the prompt class
    if spec.proportion_match_score < float(min_proportion_match):
        max_edges = min(max_edges, 24)
        max_hole_area = min(max_hole_area, 0.03)
        max_added_ratio = min(max_added_ratio, 0.10)

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    has_colors = bool(out.has_vertex_colors() and len(out.vertex_colors) == len(verts))
    v_cols = np.asarray(out.vertex_colors, dtype=np.float64) if has_colors else None

    new_verts_list: list[np.ndarray] = [verts]
    new_cols_list: list[np.ndarray] = [v_cols] if v_cols is not None else []
    new_tris_list: list[np.ndarray] = [tris]
    next_vid = len(verts)

    holes_filled = 0
    holes_preserved = 0
    underside_capped = False
    added_area = 0.0
    triangles_added = 0
    z_min = float(bmin[2])

    for loop in loops:
        k = len(loop)
        pts_l = verts[loop]
        centroid = pts_l.mean(axis=0)
        # Estimate loop area via fan from centroid
        p_next = np.roll(pts_l, -1, axis=0)
        fan_areas = 0.5 * np.linalg.norm(np.cross(pts_l - centroid, p_next - centroid), axis=1)
        loop_area = float(np.sum(fan_areas))
        loop_area_frac = loop_area / total_area

        # Check if loop is an occluded flat underside (planar_base=True, solid object)
        loop_span_xy = float(max(pts_l[:, 0].max() - pts_l[:, 0].min(), pts_l[:, 1].max() - pts_l[:, 1].min()))
        is_bottom_loop = (
            spec.planar_base
            and (not spec.allow_through_holes)
            and float(pts_l[:, 2].max()) <= z_min + float(base_z_tol_frac) * diag
            and loop_span_xy >= 0.18 * max(float(extents[0]), float(extents[1]), 1.0e-9)
        )

        if is_bottom_loop:
            if (added_area + loop_area) / total_area <= max(max_added_ratio, 0.45):
                c_pt = centroid.copy()
                c_pt[2] = z_min
                c_id = next_vid
                next_vid += 1
                new_verts_list.append(c_pt.reshape(1, 3))
                if v_cols is not None:
                    new_cols_list.append(v_cols[loop].mean(axis=0, keepdims=True))
                # Reverse boundary direction (v_{i+1}, v_i) to maintain consistent outward winding
                cap_tris = np.array(
                    [[loop[(i + 1) % k], loop[i], c_id] for i in range(k)],
                    dtype=np.int32,
                )
                # Ensure downward normal (-Z) on bottom cap
                v_all_tmp = np.vstack(new_verts_list)
                n_check = np.cross(
                    v_all_tmp[cap_tris[:, 1]] - v_all_tmp[cap_tris[:, 0]],
                    v_all_tmp[cap_tris[:, 2]] - v_all_tmp[cap_tris[:, 0]],
                ).mean(axis=0)
                if float(n_check[2]) > 0.0:
                    cap_tris = cap_tris[:, [0, 2, 1]]
                new_tris_list.append(cap_tris)
                added_area += loop_area
                triangles_added += len(cap_tris)
                holes_filled += 1
                underside_capped = True
            else:
                holes_preserved += 1
            continue

        # Strictly guard genuine through-holes and oversized openings
        if k > max_edges or loop_area_frac > max_hole_area or (added_area + loop_area) / total_area > max_added_ratio:
            holes_preserved += 1
            continue

        # Smooth 2-ring dome patch for curved shells vs direct fan for small/planar gaps
        if spec.prefer_smooth_patch and k >= 6:
            avg_n = v_norms[loop].mean(axis=0)
            n_len = float(np.linalg.norm(avg_n))
            avg_n = (avg_n / n_len) if n_len > 1.0e-9 else np.zeros(3, dtype=np.float64)
            loop_rad = float(np.mean(np.linalg.norm(pts_l - centroid, axis=1)))
            # Compute gentle dome lift from outward normal tilt, clamped <= 15% of loop radius
            rad_vecs = pts_l - centroid
            rad_norm = np.linalg.norm(rad_vecs, axis=1, keepdims=True)
            rad_unit = rad_vecs / np.maximum(rad_norm, 1.0e-9)
            outward_tilt = float(np.clip(np.mean(np.einsum("ij,ij->i", v_norms[loop], rad_unit)), -0.35, 0.35))
            lift = float(np.clip(0.25 * outward_tilt * loop_rad, -0.15 * loop_rad, 0.15 * loop_rad))

            mid_pts = 0.55 * pts_l + 0.45 * centroid + (0.65 * lift) * avg_n
            c_pt = centroid + lift * avg_n
            mid_ids = np.arange(next_vid, next_vid + k, dtype=np.int32)
            c_id = next_vid + k
            next_vid += k + 1
            new_verts_list.append(np.vstack([mid_pts, c_pt.reshape(1, 3)]))
            if v_cols is not None:
                c_col = v_cols[loop].mean(axis=0, keepdims=True)
                mid_cols = 0.55 * v_cols[loop] + 0.45 * c_col
                new_cols_list.append(np.vstack([mid_cols, c_col]))

            patch_tris: list[list[int]] = []
            for i in range(k):
                i_n = (i + 1) % k
                # Outer quad split (boundary reversed: loop[i_n] -> loop[i])
                patch_tris.append([loop[i_n], loop[i], int(mid_ids[i])])
                patch_tris.append([loop[i_n], int(mid_ids[i]), int(mid_ids[i_n])])
                # Inner fan
                patch_tris.append([int(mid_ids[i_n]), int(mid_ids[i]), c_id])
            arr_t = np.asarray(patch_tris, dtype=np.int32)
            new_tris_list.append(arr_t)
            triangles_added += len(arr_t)
        else:
            c_id = next_vid
            next_vid += 1
            new_verts_list.append(centroid.reshape(1, 3))
            if v_cols is not None:
                new_cols_list.append(v_cols[loop].mean(axis=0, keepdims=True))
            arr_t = np.array([[loop[(i + 1) % k], loop[i], c_id] for i in range(k)], dtype=np.int32)
            new_tris_list.append(arr_t)
            triangles_added += len(arr_t)

        added_area += loop_area
        holes_filled += 1

    if holes_filled == 0:
        return out, {
            "applied": False,
            "reason": "all_holes_preserved_by_guardrails",
            "reference_category": spec.category,
            "proportion_match_score": spec.proportion_match_score,
            "holes_detected": len(loops),
            "holes_filled": 0,
            "holes_preserved_as_through_holes": holes_preserved,
            "underside_capped": False,
            "triangles_added": 0,
            "added_area_ratio": 0.0,
        }

    out.vertices = o3d.utility.Vector3dVector(np.vstack(new_verts_list))
    out.triangles = o3d.utility.Vector3iVector(np.vstack(new_tris_list))
    if v_cols is not None and new_cols_list:
        out.vertex_colors = o3d.utility.Vector3dVector(np.vstack(new_cols_list))
    out.compute_triangle_normals()
    out.compute_vertex_normals()

    return out, {
        "applied": True,
        "reason": "prior_guided_interpolation_applied",
        "reference_category": spec.category,
        "proportion_match_score": spec.proportion_match_score,
        "holes_detected": len(loops),
        "holes_filled": holes_filled,
        "holes_preserved_as_through_holes": holes_preserved,
        "underside_capped": underside_capped,
        "triangles_added": triangles_added,
        "added_area_ratio": round(added_area / total_area, 4),
    }


def seal_micro_pinholes_preserve_through_holes(
    mesh: o3d.geometry.TriangleMesh,
    voxel_res: int = 160,
    close_vox: int = 2,
    max_pinhole_diam_frac: float = 0.045,
    max_pinhole_vol_frac: float = 0.004,
    smooth_sigma: float = 0.85,
    fill_internal_cavities: bool = False,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Seal tiny closed-manifold pinholes piercing thin rims/spokes while strictly keeping large through-holes open.

    Uses Open3D RaycastingScene exact 3D occupancy + bounded morphological closing:
      - Only disconnected void components bridged by ``close_vox`` whose physical diameter is
        ``<= max_pinhole_diam_frac * diag`` AND volume ``<= max_pinhole_vol_frac * solid_voxels``
        are sealed.
      - When ``fill_internal_cavities=True`` (for closed solid classes without through-holes such
        as bottles/cylinders/boxes), any fully enclosed interior parity cavities created by
        self-intersecting MVS folds are also flood-filled solid via ``binary_fill_holes``.
      - Large spoke/hub through-holes remain completely untouched when ``fill_internal_cavities=False``.
      - If zero micro-pinholes/cavities are detected (or if reconstruction would degrade watertightness),
        returns the original mesh untouched.
    """
    from scipy.ndimage import (
        binary_closing,
        binary_fill_holes,
        distance_transform_edt,
        gaussian_filter,
        label as nd_label,
    )

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64)
    tris = np.asarray(out.triangles, dtype=np.int32)
    if len(verts) < 100 or len(tris) < 50:
        return out, {"applied": False, "reason": "mesh_too_small", "pinholes_sealed": 0}
    if not is_mesh_watertight(out):
        return out, {"applied": False, "reason": "mesh_not_watertight", "pinholes_sealed": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    max_ext = float(ext.max())
    if diag <= 1.0e-6 or max_ext <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "pinholes_sealed": 0}

    try:
        from skimage.measure import marching_cubes
    except ImportError:
        return out, {"applied": False, "reason": "skimage_unavailable", "pinholes_sealed": 0}

    res = max(64, int(voxel_res))
    pitch = max_ext / float(res)
    pad = (int(close_vox) + 3) * pitch
    origin = bmin - pad
    dims = np.ceil((ext + 2.0 * pad) / pitch).astype(np.int32) + 1
    if int(dims[0]) * int(dims[1]) * int(dims[2]) > 20_000_000:
        scale_down = (20_000_000.0 / float(int(dims[0]) * int(dims[1]) * int(dims[2]))) ** (1.0 / 3.0)
        pitch = pitch / max(scale_down, 0.25)
        pad = (int(close_vox) + 3) * pitch
        origin = bmin - pad
        dims = np.ceil((ext + 2.0 * pad) / pitch).astype(np.int32) + 1

    # Exact 3D occupancy via Open3D C++ BVH RaycastingScene
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(out)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    xs = origin[0] + np.arange(dims[0], dtype=np.float32) * np.float32(pitch)
    ys = origin[1] + np.arange(dims[1], dtype=np.float32) * np.float32(pitch)
    zs = origin[2] + np.arange(dims[2], dtype=np.float32) * np.float32(pitch)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    q_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    occ_flat = scene.compute_occupancy(o3d.core.Tensor(q_pts, dtype=o3d.core.Dtype.Float32)).numpy()
    occ = (occ_flat > 0.5).reshape(tuple(dims))

    solid_vox = int(np.sum(occ))
    if solid_vox < 100:
        return out, {"applied": False, "reason": "empty_occupancy", "pinholes_sealed": 0}

    closed = binary_closing(occ, iterations=max(1, int(close_vox)))
    internal_cavities_filled = 0
    if bool(fill_internal_cavities):
        filled_solid = binary_fill_holes(closed)
        cavity_vox = filled_solid & (~closed)
        internal_cavities_filled = int(np.sum(cavity_vox))
        closed = filled_solid
    diff = closed & (~occ)
    if not np.any(diff):
        return out, {"applied": False, "reason": "no_micro_pinholes_found", "pinholes_sealed": 0}

    if bool(fill_internal_cavities):
        # For closed genus-0 solids (bottles/cylinders/boxes), seal both micro-pinholes and enclosed parity cavities
        occ_sealed = binary_fill_holes(closed)
        pinhole_mask = occ_sealed & (~occ)
        n_sealed = int(nd_label(pinhole_mask)[1])
        n_skipped_large = 0
    else:
        labeled, n_comp = nd_label(diff)
        max_vox = max(8, int(round(float(max_pinhole_vol_frac) * solid_vox)))
        max_diam_vox = max(2.0, (float(max_pinhole_diam_frac) * diag) / pitch)

        pinhole_mask = np.zeros_like(occ, dtype=bool)
        n_sealed = 0
        n_skipped_large = 0
        for cid in range(1, n_comp + 1):
            cm = labeled == cid
            cnt = int(np.sum(cm))
            if cnt < 2:
                continue
            coords = np.argwhere(cm)
            span = (coords.max(axis=0) - coords.min(axis=0) + 1).astype(np.float64)
            diam_vox = float(np.linalg.norm(span))
            if cnt <= max_vox and diam_vox <= max_diam_vox:
                pinhole_mask |= cm
                n_sealed += 1
            else:
                n_skipped_large += 1

        if n_sealed == 0:
            return out, {
                "applied": False,
                "reason": "no_qualifying_micro_pinholes",
                "pinholes_sealed": 0,
                "large_voids_preserved": n_skipped_large,
            }

        occ_sealed = occ | pinhole_mask
    sdf = distance_transform_edt(~occ_sealed) - distance_transform_edt(occ_sealed)
    if float(smooth_sigma) > 0.0:
        sdf = gaussian_filter(sdf, sigma=float(smooth_sigma))

    mc_v, mc_f, _, _ = marching_cubes(sdf, level=0.0, spacing=(pitch, pitch, pitch))
    mc_v = mc_v + origin

    rebuilt = o3d.geometry.TriangleMesh()
    rebuilt.vertices = o3d.utility.Vector3dVector(mc_v.astype(np.float64))
    rebuilt.triangles = o3d.utility.Vector3iVector(mc_f.astype(np.int32))
    rebuilt.remove_degenerate_triangles()
    rebuilt.remove_duplicated_triangles()
    rebuilt.remove_duplicated_vertices()
    rebuilt.remove_non_manifold_edges()

    # Keep primary connected component
    tc, nc, _ = rebuilt.cluster_connected_triangles()
    if len(nc) > 1:
        rebuilt.remove_triangles_by_mask(np.asarray(tc) != int(np.argmax(np.asarray(nc))))
        rebuilt.remove_unreferenced_vertices()

    if not is_mesh_watertight(rebuilt) or len(rebuilt.triangles) == 0:
        return out, {
            "applied": False,
            "reason": "rollback_non_watertight_rebuild",
            "pinholes_sealed": 0,
        }

    # Ensure positive outward orientation
    rv = np.asarray(rebuilt.vertices, dtype=np.float64)
    rf = np.asarray(rebuilt.triangles, dtype=np.int32)
    signed_vol = float(np.sum(np.einsum("ij,ij->i", rv[rf[:, 0]], np.cross(rv[rf[:, 1]], rv[rf[:, 2]])))) / 6.0
    if signed_vol < 0.0:
        rebuilt.triangles = o3d.utility.Vector3iVector(rf[:, [0, 2, 1]])

    # Transfer vertex colors if present
    if out.has_vertex_colors() and len(out.vertex_colors) == len(verts) and cKDTree is not None:
        tree = cKDTree(verts)
        _, nn_idx = tree.query(rv, k=1)
        rebuilt.vertex_colors = o3d.utility.Vector3dVector(np.asarray(out.vertex_colors, dtype=np.float64)[nn_idx])

    rebuilt.compute_triangle_normals()
    rebuilt.compute_vertex_normals()
    return rebuilt, {
        "applied": True,
        "reason": "micro_pinholes_sealed_through_holes_preserved",
        "pinholes_sealed": n_sealed,
        "pinhole_voxels_filled": int(np.sum(pinhole_mask)),
        "internal_cavity_voxels_filled": internal_cavities_filled,
        "large_voids_preserved": n_skipped_large,
        "tris_before": len(tris),
        "tris_after": len(rebuilt.triangles),
    }


def clean_pointcloud_anti_spike_and_voids(
    pc: o3d.geometry.PointCloud,
    sor_nb: int = 24,
    sor_std_ratio: float = 2.2,
    normal_k: int = 20,
    max_normal_div_deg: float = 45.0,
    smooth_normal_iters: int = 2,
    preserve_min_ratio: float = 0.70,
) -> tuple[o3d.geometry.PointCloud, dict[str, Any]]:
    """Filter stray hanging wisps/outliers and unify divergent local normals before Poisson meshing.

    Prevents Poisson surface reconstruction from inflating stray floating dots or flipped
    normals (> ``max_normal_div_deg``) into sharp spikes, creases, or folded pockets, while
    guaranteeing at least ``preserve_min_ratio`` of the input points survive.
    """
    pts = np.asarray(pc.points, dtype=np.float64)
    n_in = len(pts)
    if n_in < 60:
        return o3d.geometry.PointCloud(pc), {"applied": False, "reason": "too_few_points", "points_before": n_in}

    # 1. Statistical outlier filter removes hanging wisps & isolated floating specks
    k_sor = min(int(sor_nb), max(6, n_in - 1))
    cleaned, ind_sor = pc.remove_statistical_outlier(nb_neighbors=k_sor, std_ratio=float(sor_std_ratio))
    if len(cleaned.points) < int(float(preserve_min_ratio) * n_in):
        cleaned = o3d.geometry.PointCloud(pc)
        n_sor_removed = 0
    else:
        n_sor_removed = n_in - len(cleaned.points)

    pts_c = np.asarray(cleaned.points, dtype=np.float64)
    n_c = len(pts_c)
    if not cleaned.has_normals() or len(cleaned.normals) != n_c:
        cleaned.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=min(int(normal_k), n_c)))
        cleaned.orient_normals_consistent_tangent_plane(min(15, n_c - 1))

    norms = np.asarray(cleaned.normals, dtype=np.float64).copy()
    norms = np.divide(norms, np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1.0e-12))

    # 2. Bilateral k-NN normal unification + pruning severely inverted/divergent normals
    n_norm_removed = 0
    bad_before_pct = 0.0
    bad_after_pct = 0.0
    if cKDTree is not None and n_c >= 30:
        tree = cKDTree(pts_c)
        k_n = min(int(normal_k), n_c)
        _, idx = tree.query(pts_c, k=k_n, workers=-1)
        nbr_idx = idx[:, 1:] if k_n > 1 else idx

        n_avg = np.mean(norms[nbr_idx], axis=1)
        n_avg = np.divide(n_avg, np.maximum(np.linalg.norm(n_avg, axis=1, keepdims=True), 1.0e-12))
        ang_b = np.degrees(np.arccos(np.clip(np.sum(norms * n_avg, axis=1), -1.0, 1.0)))
        bad_before_pct = 100.0 * float(np.mean(ang_b > float(max_normal_div_deg)))

        # Bilateral normal smoothing: blends normals smoothly while preserving crisp 90-deg edges
        cos_edge = float(np.cos(np.radians(35.0)))
        for _ in range(max(1, int(smooth_normal_iters))):
            n_nbr = norms[nbr_idx]  # (N, K-1, 3)
            dots = np.einsum("ij,ikj->ik", norms, n_nbr)
            # Align only neighbors on the same side of a crisp edge, or re-orient flipped outliers
            w_bilat = np.where(dots >= cos_edge, np.maximum(dots, 0.0) ** 2, 0.05)
            w_sum = np.maximum(np.sum(w_bilat, axis=1, keepdims=True), 1.0e-9)
            n_new = np.sum(n_nbr * w_bilat[:, :, None], axis=1) / w_sum
            n_new = np.divide(n_new, np.maximum(np.linalg.norm(n_new, axis=1, keepdims=True), 1.0e-12))
            # Flip severely inverted single-point normals (dot < -0.2) toward local neighborhood mean
            avg_all = np.mean(n_nbr, axis=1)
            avg_all = np.divide(avg_all, np.maximum(np.linalg.norm(avg_all, axis=1, keepdims=True), 1.0e-12))
            flipped = np.sum(norms * avg_all, axis=1) < -0.2
            norms = np.where(flipped[:, None], avg_all, n_new)

        n_avg_a = np.mean(norms[nbr_idx], axis=1)
        n_avg_a = np.divide(n_avg_a, np.maximum(np.linalg.norm(n_avg_a, axis=1, keepdims=True), 1.0e-12))
        ang_a = np.degrees(np.arccos(np.clip(np.sum(norms * n_avg_a, axis=1), -1.0, 1.0)))
        bad_after_pct = 100.0 * float(np.mean(ang_a > float(max_normal_div_deg)))

        # Prune remaining severely divergent outlier points (> 75 deg after smoothing) if safe
        keep_n = ang_a <= 75.0
        if int(np.sum(keep_n)) >= int(float(preserve_min_ratio) * n_in) and int(np.sum(~keep_n)) > 0:
            n_norm_removed = int(np.sum(~keep_n))
            cleaned = cleaned.select_by_index(np.nonzero(keep_n)[0].tolist())
            cleaned.normals = o3d.utility.Vector3dVector(norms[keep_n])
        else:
            cleaned.normals = o3d.utility.Vector3dVector(norms)

    return cleaned, {
        "applied": True,
        "points_before": n_in,
        "points_after": len(cleaned.points),
        "sor_outliers_removed": n_sor_removed,
        "divergent_normal_points_removed": n_norm_removed,
        "bad_normal_gt_thr_before_pct": round(bad_before_pct, 2),
        "bad_normal_gt_thr_after_pct": round(bad_after_pct, 2),
    }


def discover_external_reference_mesh(
    sample_dir: Path | None,
    output_dir: Path | None,
) -> Path | None:
    """Auto-detect an optional external reference mesh (.obj/.ply/.glb) for occluded-surface interpolation."""
    exts = (".obj", ".ply", ".glb")
    search_dirs: list[Path] = []
    for base in (sample_dir, output_dir):
        if base is None or not Path(base).exists():
            continue
        p = Path(base)
        search_dirs.extend([p / "reference", p / "references", p / "ref_mesh", p])

    for d in search_dirs:
        if not d.exists() or not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.suffix.lower() not in exts:
                continue
            low = f.stem.lower()
            if d.name.lower() in ("reference", "references", "ref_mesh") or any(
                tok in low for tok in ("reference", "ref_mesh", "occluded_ref", "prior_ref")
            ):
                return f
    return None


def blend_occluded_reference_mesh_safely(
    target_mesh: o3d.geometry.TriangleMesh,
    ref_mesh: o3d.geometry.TriangleMesh,
    vertex_confidence: np.ndarray | None = None,
    structural_mask: np.ndarray | None = None,
    lock_flat_base_mask: np.ndarray | None = None,
    low_conf_threshold: float = 0.45,
    max_blend_strength: float = 0.55,
    max_disp_frac: float = 0.05,
    max_bbox_dev_pct: float = 4.5,
    max_scale_mismatch_ratio: float = 1.35,
    min_icp_fitness: float = 0.40,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Align an external reference mesh and blend ONLY into occluded/low-confidence regions.

    Safety guardrails:
      1. Treats external reference geometry as strictly lower-confidence than direct MVS data:
         high-confidence vertices (``conf >= low_conf_threshold``), ``structural_mask``, and
         ``lock_flat_base_mask`` receive zero displacement.
      2. Rejects reference meshes whose aspect-ratio proportions contradict the target mesh
         or whose post-ICP overlap fitness is below ``min_icp_fitness``.
      3. Automatically rolls back if watertightness, non-manifold count, or bounding-box
         deviation exceeds ``max_bbox_dev_pct``.
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(target_mesh)
    vt = np.asarray(out.vertices, dtype=np.float64).copy()
    tt = np.asarray(out.triangles, dtype=np.int32)
    vr_orig = np.asarray(ref_mesh.vertices, dtype=np.float64)
    n_v = len(vt)
    if n_v < 50 or len(tt) < 30 or len(vr_orig) < 50:
        return out, {"applied": False, "rolled_back": False, "reason": "mesh_too_small"}

    t_min, t_max = vt.min(axis=0), vt.max(axis=0)
    t_ext = np.maximum(t_max - t_min, 1.0e-6)
    t_diag = float(np.linalg.norm(t_ext))
    t_center = 0.5 * (t_min + t_max)

    r_min, r_max = vr_orig.min(axis=0), vr_orig.max(axis=0)
    r_ext = np.maximum(r_max - r_min, 1.0e-6)
    r_diag = float(np.linalg.norm(r_ext))
    r_center = 0.5 * (r_min + r_max)

    # 1. Proportion compatibility check (sorted axis ratios) before scaling
    t_ratios = np.sort(t_ext) / max(float(np.max(t_ext)), 1.0e-6)
    r_ratios = np.sort(r_ext) / max(float(np.max(r_ext)), 1.0e-6)
    prop_mismatch = float(np.max(np.maximum(t_ratios / np.maximum(r_ratios, 1.0e-4), r_ratios / np.maximum(t_ratios, 1.0e-4))))
    if prop_mismatch > float(max_scale_mismatch_ratio):
        return out, {
            "applied": False,
            "rolled_back": True,
            "reason": f"reference_proportion_mismatch({prop_mismatch:.2f}>{max_scale_mismatch_ratio:.2f})",
            "proportion_mismatch": round(prop_mismatch, 3),
        }

    # 2. Uniform scale + centroid alignment + ICP refinement
    scale_f = t_diag / max(r_diag, 1.0e-6)
    vr_aligned = (vr_orig - r_center) * scale_f + t_center

    pc_t = o3d.geometry.PointCloud()
    pc_t.points = o3d.utility.Vector3dVector(vt[:: max(1, n_v // 6000)])
    pc_r = o3d.geometry.PointCloud()
    pc_r.points = o3d.utility.Vector3dVector(vr_aligned[:: max(1, len(vr_aligned) // 6000)])
    reg = o3d.pipelines.registration.registration_icp(
        pc_r,
        pc_t,
        max_correspondence_distance=0.06 * t_diag,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=35),
    )
    if float(reg.fitness) < float(min_icp_fitness):
        return out, {
            "applied": False,
            "rolled_back": True,
            "reason": f"low_icp_alignment_fitness({reg.fitness:.3f}<{min_icp_fitness:.2f})",
            "icp_fitness": round(float(reg.fitness), 4),
        }

    T = np.asarray(reg.transformation, dtype=np.float64)
    vr_icp = (vr_aligned @ T[:3, :3].T) + T[:3, 3]

    # 3. Strict confidence gating: ONLY blend vertices with v_conf < low_conf_threshold
    if vertex_confidence is not None and len(vertex_confidence) == n_v:
        vc = np.clip(np.asarray(vertex_confidence, dtype=np.float64), 0.0, 1.0)
    else:
        vc = np.full(n_v, 0.5, dtype=np.float64)

    pinned = vc >= float(low_conf_threshold)
    if structural_mask is not None and len(structural_mask) == n_v:
        pinned |= np.asarray(structural_mask, dtype=bool)
    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        pinned |= np.asarray(lock_flat_base_mask, dtype=bool)

    low_m = ~pinned
    n_low = int(np.sum(low_m))
    if n_low < 10:
        return out, {
            "applied": False,
            "rolled_back": False,
            "reason": "no_occluded_low_confidence_vertices",
            "icp_fitness": round(float(reg.fitness), 4),
        }

    if cKDTree is None:
        return out, {"applied": False, "rolled_back": False, "reason": "scipy_kdtree_unavailable"}

    tree_ref = cKDTree(vr_icp)
    dists, nn_idx = tree_ref.query(vt, k=1, workers=-1)
    disp_vec = vr_icp[nn_idx] - vt

    # Build 1-ring adjacency for smooth boundary feathering
    edges = np.vstack([tt[:, [0, 1]], tt[:, [1, 2]], tt[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    W = sparse.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)) @ adj

    raw_w = np.where(low_m, float(max_blend_strength) * np.clip(1.0 - vc / max(float(low_conf_threshold), 1e-6), 0.0, 1.0), 0.0)
    # 2-ring smooth of blend weight for seamless transition, then strictly zero pinned vertices
    smooth_w = W @ (W @ raw_w)
    smooth_w = np.where(pinned, 0.0, smooth_w)

    max_disp = float(max_disp_frac) * t_diag
    step = smooth_w[:, None] * disp_vec
    step_n = np.linalg.norm(step, axis=1, keepdims=True)
    step = step * np.minimum(1.0, max_disp / np.maximum(step_n, 1.0e-12))

    v_new = vt + step
    v_new[pinned] = vt[pinned]

    cand = o3d.geometry.TriangleMesh(out)
    cand.vertices = o3d.utility.Vector3dVector(v_new)
    cand.compute_triangle_normals()
    cand.compute_vertex_normals()

    # 4. Hard rollback gate (watertight, non-manifold, bbox deviation)
    wt_before = is_mesh_watertight(out)
    wt_after = is_mesh_watertight(cand)
    nm_after = len(cand.get_non_manifold_edges(allow_boundary_edges=True))
    new_ext = cand.get_axis_aligned_bounding_box().get_extent()
    dim_dev_pct = [
        abs(float(new_ext[i]) - float(t_ext[i])) / max(float(t_ext[i]), 1e-9) * 100.0
        for i in range(3)
    ]
    if (wt_before and not wt_after) or nm_after > 0 or max(dim_dev_pct) > float(max_bbox_dev_pct):
        return out, {
            "applied": False,
            "rolled_back": True,
            "reason": f"post_blend_gate_failed(wt={wt_after},nm={nm_after},max_dim_dev={max(dim_dev_pct):.2f}%)",
            "icp_fitness": round(float(reg.fitness), 4),
        }

    p95_disp = float(np.percentile(np.linalg.norm(v_new[low_m] - vt[low_m], axis=1), 95))
    return cand, {
        "applied": True,
        "rolled_back": False,
        "icp_fitness": round(float(reg.fitness), 4),
        "icp_inlier_rmse": round(float(reg.inlier_rmse), 5),
        "scale_factor": round(float(scale_f), 4),
        "occluded_vertices_blended": n_low,
        "pinned_high_conf_vertices": int(np.sum(pinned)),
        "p95_disp_frac_diag": round(p95_disp / t_diag, 5),
        "max_dim_dev_pct": round(max(dim_dev_pct), 2),
    }
