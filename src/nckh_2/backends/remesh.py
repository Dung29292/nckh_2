"""Stage 3: Controlled isotropic explicit remeshing & non-destructive reference alignment.

Equalizes triangle density across all 6 sides and eliminates sliver/jagged triangles using
PyMeshLab's isotropic explicit remeshing with crease-angle protection, while preserving
vertex colors (via cKDTree transfer) and monitoring geometric drift against the input mesh.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from nckh_2.backends.geometry import _spatial_connected_components, is_mesh_watertight


@dataclasses.dataclass
class RemeshStats:
    applied: bool
    reason: str
    target_edge_len: float
    verts_before: int
    verts_after: int
    tris_before: int
    tris_after: int
    p95_drift: float
    p95_drift_frac_diag: float
    corners_snapped: int = 0
    comps_before: int = 1
    comps_after: int = 1
    uvs_preserved: bool = True
    materials_preserved: bool = True
    colors_preserved: bool = True
    geometry_preserved: bool = True


def isotropic_remesh(
    mesh: o3d.geometry.TriangleMesh,
    target_edge_frac: float = 0.004,
    iterations: int = 3,
    feature_angle_deg: float = 35.0,
    adaptive: bool = True,
    preserve_uvs: bool = True,
    feature_map: Any | None = None,
    max_drift_frac: float = 0.0,
    max_triangles_cap: int = 350000,
    snap_corners: bool = True,
) -> tuple[o3d.geometry.TriangleMesh, RemeshStats]:
    """Apply feature-preserving isotropic explicit remeshing via PyMeshLab.

    Automatically skips remeshing if ``preserve_uvs=True`` and the mesh carries valid UVs
    (since remeshing rebuilds topology). Transfers vertex colors from the source mesh via k-NN.
    """
    n_v = len(mesh.vertices)
    n_t = len(mesh.triangles)
    if n_v == 0 or n_t == 0:
        return o3d.geometry.TriangleMesh(mesh), RemeshStats(False, "empty_mesh", 0.0, n_v, n_v, n_t, n_t, 0.0, 0.0)

    has_uvs = bool(mesh.has_triangle_uvs() and len(mesh.triangle_uvs) == 3 * n_t)
    mat_arr = (
        np.asarray(mesh.triangle_material_ids, dtype=np.int32)
        if (mesh.has_triangle_material_ids() and len(mesh.triangle_material_ids) == n_t)
        else np.empty(0, dtype=np.int32)
    )
    # Open3D assigns a dummy uniform [0, ..., 0] triangle_material_ids array when loading plain
    # untextured .obj files; only treat material IDs as genuine when textures exist or >1 material group is used.
    has_mats = bool(
        len(mat_arr) == n_t
        and (mesh.has_textures() or len(np.unique(mat_arr[mat_arr >= 0])) > 1)
    )
    if preserve_uvs and (has_uvs or has_mats):
        reason = "skipped_to_preserve_uvs" if has_uvs else "skipped_to_preserve_materials"
        return o3d.geometry.TriangleMesh(mesh), RemeshStats(
            False, reason, 0.0, n_v, n_v, n_t, n_t, 0.0, 0.0,
            uvs_preserved=True, materials_preserved=True, colors_preserved=True, geometry_preserved=True,
        )

    try:
        import pymeshlab
    except ImportError:
        return o3d.geometry.TriangleMesh(mesh), RemeshStats(
            False, "pymeshlab_not_installed", 0.0, n_v, n_v, n_t, n_t, 0.0, 0.0
        )

    verts_in = np.asarray(mesh.vertices, dtype=np.float64)
    tris_in = np.asarray(mesh.triangles, dtype=np.int32)
    diag = max(float(np.linalg.norm(verts_in.max(axis=0) - verts_in.min(axis=0))), 1e-6)
    target_len = float(target_edge_frac) * diag

    # Density safety cap for very large meshes: ensure target_len does not explode triangle count
    if int(max_triangles_cap) > 0:
        surf_area = max(float(mesh.get_surface_area()), 1.0e-12)
        est_tris = surf_area / max(0.433 * target_len * target_len, 1.0e-12)
        if est_tris > float(max_triangles_cap):
            target_len = float(np.sqrt(surf_area / (0.433 * float(max_triangles_cap))))

    # When a feature map provides a tighter sharp-edge threshold, respect it in PyMeshLab featuredeg
    eff_feature_deg = float(feature_angle_deg)
    if feature_map is not None:
        fm_thr = float(getattr(feature_map, "sharp_edge_angle_thr_deg", eff_feature_deg))
        eff_feature_deg = min(eff_feature_deg, fm_thr)

    has_colors = bool(mesh.has_vertex_colors() and len(mesh.vertex_colors) == n_v)
    cols_in = np.asarray(mesh.vertex_colors, dtype=np.float64) if has_colors else None

    was_watertight = is_mesh_watertight(mesh)

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=verts_in, face_matrix=tris_in))
    ms.meshing_isotropic_explicit_remeshing(
        iterations=int(iterations),
        adaptive=bool(adaptive),
        targetlen=pymeshlab.PureValue(target_len),
        featuredeg=eff_feature_deg,
        checksurfdist=True,
        maxsurfdist=pymeshlab.PureValue(max(0.75 * target_len, 1e-6)),
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True,
    )
    if was_watertight:
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_duplicate_vertices()
        ms.meshing_remove_null_faces()
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_close_holes(maxholesize=200, refinehole=False)
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_close_holes(maxholesize=200, refinehole=False)
    res = ms.current_mesh()
    verts_out = np.asarray(res.vertex_matrix(), dtype=np.float64)
    tris_out = np.asarray(res.face_matrix(), dtype=np.int32)

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(verts_out)
    out.triangles = o3d.utility.Vector3iVector(tris_out)
    if not is_mesh_watertight(out):
        out.remove_degenerate_triangles()
        out.remove_duplicated_triangles()
        out.remove_non_manifold_edges()
        out.remove_unreferenced_vertices()
    verts_out = np.asarray(out.vertices, dtype=np.float64)
    tris_out = np.asarray(out.triangles, dtype=np.int32)

    # If isotropic remesh broke a previously watertight mesh into an open/non-manifold mesh,
    # fall back to the original watertight mesh rather than degrading 3D printability.
    if was_watertight and not is_mesh_watertight(out):
        return o3d.geometry.TriangleMesh(mesh), RemeshStats(
            False, "reverted_to_preserve_watertightness", round(target_len, 6), n_v, n_v, n_t, n_t, 0.0, 0.0
        )

    # Snap closest remeshed vertex to detected sharp corners (within 0.45 * target_len)
    # so corner sharpness is preserved without introducing foldovers.
    corners_snapped = 0
    if (
        snap_corners
        and feature_map is not None
        and len(verts_out) > 0
        and len(getattr(feature_map, "corner_vertex_mask", [])) == n_v
        and np.any(feature_map.corner_vertex_mask)
    ):
        corner_pts = verts_in[feature_map.corner_vertex_mask]
        tree_out = cKDTree(verts_out)
        c_dists, c_idxs = tree_out.query(corner_pts, k=1)
        snap_tol = 0.45 * target_len
        used_v: set[int] = set()
        verts_snap = verts_out.copy()
        for ci, (cd, vi) in enumerate(zip(c_dists, c_idxs)):
            v_id = int(vi)
            if float(cd) <= snap_tol and v_id not in used_v:
                verts_snap[v_id] = corner_pts[ci]
                used_v.add(v_id)
                corners_snapped += 1
        if corners_snapped > 0:
            out.vertices = o3d.utility.Vector3dVector(verts_snap)
            verts_out = verts_snap

    # Measure surface-sampled P95 geometric drift against input surface & transfer vertex colors
    n_surf = min(max(n_v * 2, 8000), 30000)
    surf_in = np.asarray(mesh.sample_points_uniformly(number_of_points=n_surf).points, dtype=np.float64)
    ref_surf_pts = np.vstack([verts_in, surf_in]) if len(surf_in) > 0 else verts_in
    dists_surf, _ = cKDTree(ref_surf_pts).query(verts_out, k=1)
    p95_drift = float(np.percentile(dists_surf, 95)) if len(dists_surf) > 0 else 0.0
    p95_drift_frac = p95_drift / diag

    if float(max_drift_frac) > 0.0 and p95_drift_frac > float(max_drift_frac):
        return o3d.geometry.TriangleMesh(mesh), RemeshStats(
            False,
            f"reverted_drift_exceeded({p95_drift_frac:.4f}>{max_drift_frac:.4f})",
            round(target_len, 6),
            n_v,
            n_v,
            n_t,
            n_t,
            round(p95_drift, 6),
            round(p95_drift_frac, 6),
            0,
        )

    if cols_in is not None and len(verts_out) > 0:
        _, color_idxs = cKDTree(verts_in).query(verts_out, k=1)
        out.vertex_colors = o3d.utility.Vector3dVector(cols_in[color_idxs])

    out.compute_triangle_normals()
    out.compute_vertex_normals()

    _, tc_bef, _ = _spatial_connected_components(verts_in, tris_in)
    comps_before = len(tc_bef)
    _, tc_aft, _ = _spatial_connected_components(verts_out, tris_out)
    comps_after = len(tc_aft)

    colors_ok = (not has_colors) or (out.has_vertex_colors() and len(out.vertex_colors) == len(verts_out))
    uvs_ok = not has_uvs
    mats_ok = not has_mats
    geom_ok = (
        (comps_after == comps_before)
        and (not was_watertight or is_mesh_watertight(out))
        and (p95_drift_frac <= (float(max_drift_frac) if float(max_drift_frac) > 0.0 else 0.03))
    )

    stats = RemeshStats(
        applied=True,
        reason="ok",
        target_edge_len=round(target_len, 6),
        verts_before=n_v,
        verts_after=len(verts_out),
        tris_before=n_t,
        tris_after=len(tris_out),
        p95_drift=round(p95_drift, 6),
        p95_drift_frac_diag=round(p95_drift_frac, 6),
        corners_snapped=corners_snapped,
        comps_before=comps_before,
        comps_after=comps_after,
        uvs_preserved=uvs_ok,
        materials_preserved=mats_ok,
        colors_preserved=colors_ok,
        geometry_preserved=geom_ok,
    )
    return out, stats


def align_mesh_to_reference_copy(
    source_mesh: o3d.geometry.TriangleMesh,
    ref_points: np.ndarray,
    n_samples: int = 20000,
    max_corr_frac: float = 0.05,
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """Return an ICP-aligned COPY of ``source_mesh`` for non-destructive comparison.

    Does NOT mutate ``source_mesh``. Uses centroid translation + Point-to-Point ICP.
    """
    aligned = o3d.geometry.TriangleMesh(source_mesh)
    if len(aligned.vertices) == 0 or len(ref_points) == 0:
        return aligned, np.eye(4, dtype=np.float64)

    src_pc = aligned.sample_points_uniformly(number_of_points=min(n_samples, max(len(aligned.vertices), 1000)))
    ref_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref_points))

    src_cent = np.asarray(src_pc.points).mean(axis=0)
    ref_cent = ref_points.mean(axis=0)
    init_T = np.eye(4, dtype=np.float64)
    init_T[:3, 3] = ref_cent - src_cent

    diag = max(float(np.linalg.norm(ref_points.max(axis=0) - ref_points.min(axis=0))), 1e-6)
    reg = o3d.pipelines.registration.registration_icp(
        src_pc,
        ref_pc,
        max_correspondence_distance=max_corr_frac * diag,
        init=init_T,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
    )
    T = np.asarray(reg.transformation, dtype=np.float64)
    aligned.transform(T)
    aligned.compute_triangle_normals()
    aligned.compute_vertex_normals()
    return aligned, T
