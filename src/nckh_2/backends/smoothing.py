"""Bilateral normal filtering, PyMeshLab two-step smoothing, va detail residual transfer."""
from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d
from scipy import sparse
from scipy.spatial import cKDTree


def _compute_face_geometry(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    normals = np.zeros_like(cross)
    valid = dbl_area > 1e-12
    normals[valid] = cross[valid] / dbl_area[valid, None]
    return centroids, areas, normals


def _build_face_adjacency(num_verts: int, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_faces = len(tris)
    v_idx = tris.ravel()
    f_idx = np.repeat(np.arange(num_faces, dtype=np.int32), 3)
    vf = sparse.coo_matrix(
        (np.ones(len(v_idx), dtype=np.int8), (v_idx, f_idx)),
        shape=(num_verts, num_faces),
    ).tocsr()
    ff = (vf.T @ vf).tocoo()
    mask = ff.row != ff.col
    return ff.row[mask].astype(np.int32), ff.col[mask].astype(np.int32)


def _mean_edge_length(verts: np.ndarray, tris: np.ndarray) -> float:
    e0 = np.linalg.norm(verts[tris[:, 1]] - verts[tris[:, 0]], axis=1)
    e1 = np.linalg.norm(verts[tris[:, 2]] - verts[tris[:, 1]], axis=1)
    e2 = np.linalg.norm(verts[tris[:, 0]] - verts[tris[:, 2]], axis=1)
    return float(np.mean(np.concatenate([e0, e1, e2])))


def compute_discrete_curvature(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    """Compute per-vertex discrete normal-variation curvature proxy in [0, 2]."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v == 0 or len(tris) == 0:
        return np.zeros(n_v, dtype=np.float64)

    _, _, f_norms = _compute_face_geometry(verts, tris)
    v_flat = tris.ravel()
    f_flat = np.repeat(np.arange(len(tris), dtype=np.int32), 3)

    v_norms = np.zeros((n_v, 3), dtype=np.float64)
    for ax in range(3):
        v_norms[:, ax] = np.bincount(v_flat, weights=f_norms[f_flat, ax], minlength=n_v)
    vn_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.where(vn_len > 1e-12, v_norms / np.maximum(vn_len, 1e-12), 0.0)

    diffs = np.linalg.norm(f_norms[f_flat] - v_norms[v_flat], axis=1)
    deg = np.maximum(np.bincount(v_flat, minlength=n_v).astype(np.float64), 1.0)
    curv = np.bincount(v_flat, weights=diffs, minlength=n_v) / deg
    return curv


def interpolate_point_confidence_to_mesh(
    mesh: o3d.geometry.TriangleMesh,
    ref_points: np.ndarray,
    ref_confidence: np.ndarray,
    k: int = 3,
) -> np.ndarray:
    """Interpolate per-point confidence values w in [0, 1] onto mesh vertices via k-NN."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) == 0 or len(ref_points) == 0:
        return np.ones(len(verts), dtype=np.float64)

    tree = cKDTree(ref_points)
    k_eff = min(k, len(ref_points))
    dists, idxs = tree.query(verts, k=k_eff)
    if k_eff == 1:
        return np.clip(ref_confidence[idxs], 0.0, 1.0).astype(np.float64)
    w = 1.0 / (dists + 1e-6)
    w /= np.sum(w, axis=1, keepdims=True)
    v_conf = np.sum(ref_confidence[idxs] * w, axis=1)
    return np.clip(v_conf, 0.0, 1.0).astype(np.float64)


def bilateral_normal_smooth(
    mesh: o3d.geometry.TriangleMesh,
    normal_iter: int = 6,
    vertex_iter: int = 20,
    sigma_s_scale: float = 1.5,
    sigma_r: float = 0.38,
    vertex_confidence: np.ndarray | None = None,
    vertex_edge_strength: np.ndarray | None = None,
    anchor_weight: float = 0.06,
    step_size: float = 0.85,
) -> o3d.geometry.TriangleMesh:
    """Apply detail-preserving Bilateral Normal Filtering + confidence-anchored vertex update."""
    out = o3d.geometry.TriangleMesh(mesh)
    verts_orig = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v, n_f = len(verts_orig), len(tris)
    if n_v == 0 or n_f == 0:
        return out

    has_colors = out.has_vertex_colors() and len(out.vertex_colors) == n_v
    v_colors = np.asarray(out.vertex_colors, dtype=np.float64).copy() if has_colors else None

    v_conf = (
        np.clip(np.asarray(vertex_confidence, dtype=np.float64), 0.0, 1.0)
        if vertex_confidence is not None and len(vertex_confidence) == n_v
        else np.ones(n_v, dtype=np.float64)
    )
    v_edge = (
        np.clip(np.asarray(vertex_edge_strength, dtype=np.float64), 0.0, 1.0)
        if vertex_edge_strength is not None and len(vertex_edge_strength) == n_v
        else np.zeros(n_v, dtype=np.float64)
    )

    face_conf = v_conf[tris].mean(axis=1)
    face_edge = v_edge[tris].mean(axis=1)

    sigma_r_face = np.full(n_f, float(sigma_r), dtype=np.float64)
    # Smooth occluded/interpolated regions (face_conf < 0.85) more strongly to eliminate streaks
    # while preserving sharp observed edges (face_conf >= 0.85).
    sigma_r_face *= np.where(face_conf >= 0.85, 0.88, 1.0 + 0.85 * (1.0 - face_conf))
    sigma_r_face *= np.clip(1.0 - 0.45 * face_edge, 0.45, 1.0)
    sigma_r_face = np.maximum(sigma_r_face, 0.08)

    centroids, areas, normals = _compute_face_geometry(verts_orig, tris)
    mean_edge = max(_mean_edge_length(verts_orig, tris), 1e-6)
    sigma_s = max(sigma_s_scale * mean_edge, 1e-6)

    row, col = _build_face_adjacency(n_v, tris)
    if len(row) == 0:
        return out

    dist_s2 = np.sum((centroids[row] - centroids[col]) ** 2, axis=1)
    w_spatial = areas[col] * np.exp(-dist_s2 / (2.0 * sigma_s * sigma_s))

    n_filt = normals.copy()
    inv_2sr2 = 1.0 / (2.0 * sigma_r_face[row] ** 2)
    self_weight = (areas * 0.25)[:, None]

    for _ in range(max(0, int(normal_iter))):
        dist_n2 = np.sum((n_filt[row] - n_filt[col]) ** 2, axis=1)
        w = w_spatial * np.exp(-dist_n2 * inv_2sr2)

        n_next = np.zeros_like(n_filt)
        for ax in range(3):
            n_next[:, ax] = np.bincount(row, weights=w * n_filt[col, ax], minlength=n_f)
        n_next += self_weight * n_filt
        norms = np.linalg.norm(n_next, axis=1, keepdims=True)
        n_filt = np.where(norms > 1e-12, n_next / np.maximum(norms, 1e-12), n_filt)

    verts_cur = verts_orig.copy()
    v_flat = tris.ravel()
    f_flat = np.repeat(np.arange(n_f, dtype=np.int32), 3)
    med_area = max(float(np.median(areas)), 1e-12)
    valid_face_w = np.where(areas > 1e-4 * med_area, areas, 0.0)
    w_face = valid_face_w[f_flat]
    area_sum = np.maximum(np.bincount(v_flat, weights=w_face, minlength=n_v), 1e-12)
    max_step = 0.30 * mean_edge

    curv0 = compute_discrete_curvature(out)
    curv_scale = max(float(np.percentile(curv0, 90)), 1e-4)
    crease_factor = np.clip(np.maximum(curv0 / curv_scale, v_edge), 0.0, 1.0)
    # Anchor open boundary vertices so thin rims, spoke cutouts, and open borders do not curl or shrink
    edges_all = np.vstack([
        np.sort(tris[:, [0, 1]], axis=1),
        np.sort(tris[:, [1, 2]], axis=1),
        np.sort(tris[:, [2, 0]], axis=1),
    ])
    edge_keys = edges_all[:, 0].astype(np.int64) * int(n_v) + edges_all[:, 1].astype(np.int64)
    uniq_k, uniq_idx, uniq_cnt = np.unique(edge_keys, return_index=True, return_counts=True)
    bnd_mask = np.zeros(n_v, dtype=bool)
    bnd_edges = edges_all[uniq_idx[uniq_cnt == 1]]
    if len(bnd_edges) > 0:
        bnd_mask[bnd_edges.ravel()] = True
    eff_anchor_1d = anchor_weight * v_conf * (0.10 + 0.90 * crease_factor)
    if np.any(bnd_mask):
        eff_anchor_1d = np.where(bnd_mask, np.maximum(eff_anchor_1d, 0.45), eff_anchor_1d)
    eff_anchor = eff_anchor_1d[:, None]

    for _ in range(max(0, int(vertex_iter))):
        c_cur = verts_cur[tris].mean(axis=1)
        diff = c_cur[f_flat] - verts_cur[v_flat]
        proj = np.sum(n_filt[f_flat] * diff, axis=1) * w_face

        disp = np.zeros_like(verts_cur)
        for ax in range(3):
            disp[:, ax] = np.bincount(v_flat, weights=proj * n_filt[f_flat, ax], minlength=n_v)
        disp /= area_sum[:, None]

        disp_len = np.linalg.norm(disp, axis=1, keepdims=True)
        scale = np.minimum(1.0, max_step / np.maximum(disp_len, 1e-12))
        verts_cur = verts_cur + (step_size * scale) * disp

        if anchor_weight > 0.0:
            verts_cur += eff_anchor * (verts_orig - verts_cur)

    out.vertices = o3d.utility.Vector3dVector(verts_cur)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    if v_colors is not None and len(v_colors) == len(out.vertices):
        out.vertex_colors = o3d.utility.Vector3dVector(v_colors)
    if mesh.has_triangle_uvs() and len(mesh.triangle_uvs) == 3 * len(out.triangles):
        out.triangle_uvs = o3d.utility.Vector2dVector(np.asarray(mesh.triangle_uvs))
    if mesh.has_triangle_material_ids() and len(mesh.triangle_material_ids) == len(out.triangles):
        out.triangle_material_ids = o3d.utility.IntVector(list(mesh.triangle_material_ids))
    return out


def suppress_mesh_spikes(
    mesh: o3d.geometry.TriangleMesh,
    sigma_threshold: float = 3.5,
    pull_strength: float = 0.85,
) -> tuple[o3d.geometry.TriangleMesh, int]:
    """Triet tieu cac dinh gai nhon dot bien (isolated spikes / needle artifacts) bang loc 1-ring MAD.

    Chi dieu chinh cac dinh ngoai lai co do lech so voi tam lang gieng 1-ring vuot qua
    ``sigma_threshold * MAD`` (va >= 1.5x do dai canh trung binh cuc bo), giu nguyen 100%
    canh sac, goc vuong va hinh hoc hop le cua toan canh.
    """
    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 4 or len(tris) == 0:
        return out, 0

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    adj = np.vstack([edges, edges[:, ::-1]])
    src, dst = adj[:, 0], adj[:, 1]

    deg = np.bincount(src, minlength=n_v).astype(np.float64)
    valid = deg >= 3.0
    deg_safe = np.maximum(deg, 1.0)

    # Tinh tam 1-ring cua moi dinh (vectorized)
    nbr_centroid = np.zeros_like(verts)
    for ax in range(3):
        nbr_centroid[:, ax] = np.bincount(src, weights=verts[dst, ax], minlength=n_v) / deg_safe

    # Do dai canh trung vi toan cuc de phan biet gai nhon thuc su voi nhieu vi mo
    edge_lens = np.linalg.norm(verts[src] - verts[dst], axis=1)
    med_edge = max(float(np.median(edge_lens)), 1e-9)

    # Do lech Laplacian tu dinh den tam 1-ring
    disp = nbr_centroid - verts
    disp_norm = np.linalg.norm(disp, axis=1)
    med_disp = float(np.median(disp_norm[valid])) if np.any(valid) else 0.0
    mad = float(np.median(np.abs(disp_norm[valid] - med_disp))) if np.any(valid) else 0.0
    robust_sigma = max(1.4826 * mad, 1e-9)

    # Chi xem la gai nhon khi do lech vuot xa phan phoi toan cuc VA lon hon 1.5x do dai canh trung vi
    global_thr = med_disp + float(sigma_threshold) * robust_sigma
    spike_mask = valid & (disp_norm > global_thr) & (disp_norm > 1.5 * med_edge)
    n_spikes = int(np.sum(spike_mask))

    if n_spikes > 0:
        alpha = float(np.clip(pull_strength, 0.0, 1.0))
        verts[spike_mask] += alpha * disp[spike_mask]
        out.vertices = o3d.utility.Vector3dVector(verts)
        out.compute_triangle_normals()
        out.compute_vertex_normals()

    return out, n_spikes


def suppress_surface_blisters(
    mesh: o3d.geometry.TriangleMesh,
    sigma_threshold: float = 2.8,
    min_height_frac: float = 0.0025,
    max_patch_frac: float = 0.015,
    elongation_max: float = 4.5,
    smooth_iters: int = 6,
    protect_boundary: bool = True,
    max_disp_frac: float = 0.015,
) -> tuple[o3d.geometry.TriangleMesh, int, int]:
    """Selectively suppress small compact reconstruction blisters/pits while preserving real creases.

    Distinguishes small localized MVS/Poisson artifacts (bean-like bumps, micro-craters) from
    genuine geometric details (button seams, edges, handles, ribs) using connected-component
    size AND 3D eigenvalue elongation ratio:
      - Extended features (``patch_verts > max_patch_frac * N``) or elongated ridge/groove lines
        (``lambda_max / lambda_mid > elongation_max``) are preserved untouched.
      - Open boundary vertices (e.g., thin wheel rims / through-hole edges) are anchored when
        ``protect_boundary=True`` so spoke geometry is never thinned or collapsed.
      - Compact small anomaly patches are selectively faired toward the local Taubin reference
        surface with a 1-ring feather blend and hard ``max_disp_frac * diag`` displacement cap.

    Returns:
        ``(cleaned_mesh, num_artifact_patches, num_vertices_adjusted)``.
    """
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 100 or len(tris) < 50:
        return out, 0, 0

    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if diag <= 1.0e-6:
        return out, 0, 0

    # Build symmetric 1-ring adjacency matrix (excluding self-loops)
    e0 = tris[:, [0, 1]]
    e1 = tris[:, [1, 2]]
    e2 = tris[:, [2, 0]]
    edges = np.vstack([e0, e1, e2])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_v, n_v),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    # Scale-adaptive volume-preserving Taubin reference surface so multi-ring blisters on
    # high-density meshes (200k-700k tris) are properly separated from the underlying dome/rim.
    e_lens = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    med_edge = max(float(np.median(e_lens)), 1.0e-9)
    est_ring_radius = (0.015 * diag) / med_edge
    ref_iters = int(np.clip(round(est_ring_radius * 4.5), 12, 32))
    ref_mesh = out.filter_smooth_taubin(number_of_iterations=ref_iters, lambda_filter=0.45, mu=-0.47)
    ref_mesh.compute_vertex_normals()
    v_ref = np.asarray(ref_mesh.vertices, dtype=np.float64)
    n_ref = np.asarray(ref_mesh.vertex_normals, dtype=np.float64)
    if len(v_ref) != n_v or len(n_ref) != n_v:
        return out, 0, 0

    # Signed normal residual relative to smooth reference surface
    h = np.einsum("ij,ij->i", verts - v_ref, n_ref)
    abs_h = np.abs(h)
    med_h = float(np.median(abs_h))
    mad_h = max(1.4826 * float(np.median(np.abs(abs_h - med_h))), 1.0e-9)
    thr_h = max(med_h + float(sigma_threshold) * mad_h, float(min_height_frac) * diag)

    cand_mask = abs_h > thr_h
    if not np.any(cand_mask):
        return out, 0, 0

    # Connected components among candidate anomaly vertices
    cand_idx = np.nonzero(cand_mask)[0]
    sub_adj = adj[cand_idx][:, cand_idx]
    n_comp, labels = connected_components(sub_adj, directed=False)

    max_patch_verts = max(8, int(round(float(max_patch_frac) * n_v)))
    artifact_mask = np.zeros(n_v, dtype=bool)
    n_patches = 0

    for cid in range(n_comp):
        loc = np.nonzero(labels == cid)[0]
        cnt = len(loc)
        if cnt < 3 or cnt > max_patch_verts:
            continue
        v_ids = cand_idx[loc]
        # Compute 3D eigenvalue elongation: elongated crease lines have ev_max / ev_mid > elongation_max
        p_c = verts[v_ids]
        p_c = p_c - p_c.mean(axis=0, keepdims=True)
        ev = np.sort(np.maximum(np.linalg.eigvalsh((p_c.T @ p_c) / float(cnt)), 1.0e-12))
        elong = float(np.sqrt(ev[2] / ev[1]))
        if elong > float(elongation_max):
            # Preserve genuine elongated ridges / button seams / CAD edges
            continue
        artifact_mask[v_ids] = True
        n_patches += 1

    n_adj = int(np.sum(artifact_mask))
    if n_adj == 0:
        return out, 0, 0

    # 1-ring feather weights so fairing transitions seamlessly into untouched geometry
    feather = (W @ artifact_mask.astype(np.float64)) > 0.0
    weights = np.where(artifact_mask, 1.0, np.where(feather, 0.45, 0.0))

    # Protect open boundary edges (e.g., thin wheel spokes / through-hole rims)
    if protect_boundary:
        undir = np.sort(edges, axis=1)
        ek = undir[:, 0].astype(np.int64) * max(n_v, 1) + undir[:, 1].astype(np.int64)
        _, first_i, e_cnt = np.unique(ek, return_index=True, return_counts=True)
        bnd_e = undir[first_i[e_cnt == 1]]
        if len(bnd_e) > 0:
            bnd_v = np.zeros(n_v, dtype=bool)
            bnd_v[bnd_e.ravel()] = True
            weights = np.where(bnd_v, 0.0, weights)

    # Selective localized Laplacian fairing ONLY on detected artifact patches with hard displacement clamp
    max_disp = max(float(max_disp_frac) * diag, 1.0e-9)
    v_cur = verts.copy()
    for _ in range(max(1, int(smooth_iters))):
        v_avg = W @ v_cur
        v_cur = v_cur + (0.65 * weights)[:, None] * (v_avg - v_cur)
        delta = v_cur - verts
        d_norm = np.linalg.norm(delta, axis=1, keepdims=True)
        clamp = np.minimum(1.0, max_disp / np.maximum(d_norm, 1.0e-12))
        v_cur = verts + delta * clamp

    out.vertices = o3d.utility.Vector3dVector(v_cur)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, n_patches, n_adj


def smooth_base_transition_seam(
    mesh: o3d.geometry.TriangleMesh,
    band_z_lo_frac: float = 0.02,
    band_z_hi_frac: float = 0.16,
    flat_pin_frac: float = 0.015,
    max_normal_z: float = 0.72,
    iterations: int = 8,
    max_disp_frac: float = 0.012,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Soften the horizontal pinch/step seam above a flat planar base without warping the base.

    Targets lateral wall vertices inside ``z in [z_min + band_z_lo_frac * dz, z_min + band_z_hi_frac * dz]``
    using cosine-tapered volume-preserving Taubin fairing while strictly pinning the flat underside
    (``z <= z_min + flat_pin_frac * dz``) and capping per-vertex displacement to ``max_disp_frac * diag``.
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 50 or len(tris) < 20:
        return out, {"applied": False, "reason": "mesh_too_small", "vertices_smoothed": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    dz = float(ext[2])
    diag = float(np.linalg.norm(ext))
    if dz <= 1.0e-6 or diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_height", "vertices_smoothed": 0}

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)

    z_rel = (verts[:, 2] - float(bmin[2])) / dz
    # Verify object actually has a flat planar base before smoothing a base transition seam
    bottom_flat = (z_rel <= float(flat_pin_frac)) & (v_norms[:, 2] < -0.75)
    if int(np.sum(bottom_flat)) < max(10, int(0.01 * n_v)):
        return out, {"applied": False, "reason": "no_planar_base_detected", "vertices_smoothed": 0}

    # Cosine bell weight peaking in the middle of [band_z_lo_frac, band_z_hi_frac]
    lo = float(band_z_lo_frac)
    hi = max(float(band_z_hi_frac), lo + 1.0e-3)
    in_band = (z_rel >= lo) & (z_rel <= hi) & (np.abs(v_norms[:, 2]) < float(max_normal_z))
    n_band = int(np.sum(in_band))
    if n_band < 10:
        return out, {"applied": False, "reason": "empty_transition_band", "vertices_smoothed": 0}

    t = np.clip((z_rel - lo) / (hi - lo), 0.0, 1.0)
    bell = np.sin(np.pi * t)
    weights = np.where(in_band, bell, 0.0)
    # Strictly pin flat bottom vertices so the base plane stays completely flat
    weights = np.where(z_rel <= float(flat_pin_frac), 0.0, weights)

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_v, n_v),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    max_disp = max(float(max_disp_frac) * diag, 1.0e-9)
    v_cur = verts.copy()
    lam, mu = 0.42, -0.44
    for _ in range(max(1, int(iterations))):
        # Taubin shrink step
        v_avg = W @ v_cur
        v_cur = v_cur + (lam * weights)[:, None] * (v_avg - v_cur)
        # Taubin inflate step (volume-preserving)
        v_avg2 = W @ v_cur
        v_cur = v_cur + (mu * weights)[:, None] * (v_avg2 - v_cur)
        # Hard displacement clamp & flat-base Z pin
        delta = v_cur - verts
        d_norm = np.linalg.norm(delta, axis=1, keepdims=True)
        clamp = np.minimum(1.0, max_disp / np.maximum(d_norm, 1.0e-12))
        v_cur = verts + delta * clamp
        v_cur[bottom_flat, 2] = float(bmin[2])

    p95_disp = float(np.percentile(np.linalg.norm(v_cur[in_band] - verts[in_band], axis=1), 95))
    out.vertices = o3d.utility.Vector3dVector(v_cur)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": True,
        "vertices_smoothed": n_band,
        "iterations": int(iterations),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def _compute_local_normal_roughness(
    W: Any,
    v_norms: np.ndarray,
) -> np.ndarray:
    """Compute per-vertex local normal dispersion (1 - ||mean_1ring_normal||) in [0, 1]."""
    n_avg = W @ v_norms
    n_len = np.linalg.norm(n_avg, axis=1)
    return np.clip(1.0 - n_len, 0.0, 1.0)


def lock_and_ground_flat_base(
    mesh: o3d.geometry.TriangleMesh,
    flat_pin_frac: float = 0.015,
    normal_z_max: float = -0.75,
    align_z0: bool = True,
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray, np.ndarray, dict[str, Any]]:
    """Detect and lock the flat bottom face (optionally grounding it to exact Z = 0.0).

    Returns ``(mesh_out, base_mask, base_coords_snapshot, stats)`` so downstream upper-body
    cleanup, symmetry, and smoothing stages can strictly freeze all base vertices.
    """
    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    n_v = len(verts)
    if n_v < 20 or len(out.triangles) < 10:
        empty_m = np.zeros(n_v, dtype=bool)
        return out, empty_m, np.zeros((0, 3), dtype=np.float64), {"applied": False, "reason": "mesh_too_small"}

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    dz = max(float(bmax[2] - bmin[2]), 1.0e-9)

    z_rel = (verts[:, 2] - float(bmin[2])) / dz
    base_mask = (z_rel <= float(flat_pin_frac)) & (v_norms[:, 2] < float(normal_z_max))
    n_base = int(np.sum(base_mask))
    if n_base < max(10, int(0.01 * n_v)):
        empty_m = np.zeros(n_v, dtype=bool)
        return out, empty_m, np.zeros((0, 3), dtype=np.float64), {
            "applied": False,
            "reason": "no_planar_base_detected",
            "base_vertices": n_base,
        }

    z_shift = 0.0
    if align_z0:
        z_base = float(np.median(verts[base_mask, 2]))
        z_shift = -z_base
        verts[:, 2] += z_shift
        verts[base_mask, 2] = 0.0
        # Also clamp any tiny sub-zero micro-protrusions just adjacent to the base plane
        verts[:, 2] = np.maximum(verts[:, 2], 0.0)
    else:
        z_base = float(np.median(verts[base_mask, 2]))
        verts[base_mask, 2] = z_base

    out.vertices = o3d.utility.Vector3dVector(verts)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, base_mask, verts[base_mask].copy(), {
        "applied": True,
        "base_vertices": n_base,
        "aligned_to_z0": bool(align_z0),
        "z_shift": round(z_shift, 6),
    }


def _extract_structural_groove_mask(
    verts: np.ndarray,
    tris: np.ndarray,
    feature_map: Any | None = None,
    dihedral_deg_thr: float = 28.0,
    min_chain_edges: int = 12,
    min_span_frac: float = 0.08,
    diag: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate continuous structural grooves/creases from localized chaotic pit rims.

    A structural groove (e.g., transverse button cut or scroll-wheel border) forms a
    connected chain of sharp dihedral edges whose spatial span is >= ``min_span_frac * diag``
    and edge count >= ``min_chain_edges``. Short tangled pit rims are excluded so pit
    compression can flatten them freely.
    """
    n_v = len(verts)
    if n_v == 0 or len(tris) == 0:
        return np.zeros(n_v, dtype=bool), np.zeros((0, 2), dtype=np.int32)

    sharp_edges: np.ndarray | None = None
    if feature_map is not None:
        cand = getattr(feature_map, "sharp_edges", None)
        if cand is not None and len(cand) > 0:
            arr = np.asarray(cand, dtype=np.int32)
            if arr.ndim == 2 and arr.shape[1] == 2 and int(arr.max()) < n_v:
                sharp_edges = arr

    if sharp_edges is None:
        # Compute manifold sharp edges directly from triangle normals
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        tn = np.cross(v1 - v0, v2 - v0)
        tlen = np.linalg.norm(tn, axis=1, keepdims=True)
        tn = np.divide(tn, np.maximum(tlen, 1.0e-12))

        e0 = np.sort(tris[:, [0, 1]], axis=1)
        e1 = np.sort(tris[:, [1, 2]], axis=1)
        e2 = np.sort(tris[:, [2, 0]], axis=1)
        all_e = np.vstack([e0, e1, e2])
        tri_ids = np.tile(np.arange(len(tris), dtype=np.int32), 3)
        order = np.lexsort((all_e[:, 1], all_e[:, 0]))
        e_s = all_e[order]
        t_s = tri_ids[order]
        same = (e_s[:-1, 0] == e_s[1:, 0]) & (e_s[:-1, 1] == e_s[1:, 1])
        idx = np.nonzero(same)[0]
        if len(idx) == 0:
            return np.zeros(n_v, dtype=bool), np.zeros((0, 2), dtype=np.int32)
        dots = np.clip(np.sum(tn[t_s[idx]] * tn[t_s[idx + 1]], axis=1), -1.0, 1.0)
        cos_thr = float(np.cos(np.radians(dihedral_deg_thr)))
        keep = dots < cos_thr
        sharp_edges = e_s[idx[keep]].astype(np.int32)

    if len(sharp_edges) == 0:
        return np.zeros(n_v, dtype=bool), np.zeros((0, 2), dtype=np.int32)

    # Filter out chaotic high-branching pit webs (vertices with degree > 4 in sharp graph)
    deg_s = np.bincount(sharp_edges.ravel(), minlength=n_v)
    clean_edge_mask = (deg_s[sharp_edges[:, 0]] <= 4) & (deg_s[sharp_edges[:, 1]] <= 4)
    cand_edges = sharp_edges[clean_edge_mask]
    if len(cand_edges) == 0:
        return np.zeros(n_v, dtype=bool), np.zeros((0, 2), dtype=np.int32)

    # Connected components of candidate sharp edges via union-find
    parent = np.arange(n_v, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for u, v in cand_edges:
        ru, rv = _find(int(u)), _find(int(v))
        if ru != rv:
            parent[ru] = rv

    comp_edges: dict[int, list[int]] = {}
    for ei, (u, _v) in enumerate(cand_edges):
        r = _find(int(u))
        comp_edges.setdefault(r, []).append(ei)

    min_span = float(min_span_frac) * max(float(diag), 1.0e-6)
    groove_mask = np.zeros(n_v, dtype=bool)
    groove_edge_indices: list[int] = []
    for _r, e_list in comp_edges.items():
        if len(e_list) < int(min_chain_edges):
            continue
        sub_e = cand_edges[e_list]
        u_verts = np.unique(sub_e.ravel())
        pts = verts[u_verts]
        span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        if span >= min_span:
            groove_mask[u_verts] = True
            groove_edge_indices.extend(e_list)

    groove_edges = cand_edges[groove_edge_indices] if groove_edge_indices else np.zeros((0, 2), dtype=np.int32)
    return groove_mask, groove_edges


def fair_high_curvature_pitting_and_silhouette(
    mesh: o3d.geometry.TriangleMesh,
    roughness_sigma: float = 1.6,
    iterations: int = 10,
    max_disp_frac: float = 0.018,
    flat_pin_frac: float = 0.015,
    protect_boundary: bool = True,
    feature_map: Any | None = None,
    envelope_rings: int = 8,
    envelope_pull: float = 0.55,
    groove_protect_weight: float = 0.10,
    min_groove_span_frac: float = 0.08,
    lock_flat_base_mask: np.ndarray | None = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Selectively compress localized pits/ridges and fair wavy silhouettes while preserving structural grooves.

    Two-stage cleanup:
      1. Separates continuous structural grooves (long low-branching sharp-edge chains) from
         chaotic localized pit/ridge clusters along flanks, tail, and dorsal shell.
      2. Computes an ``envelope_rings``-hop smooth local surface envelope ``V_env = W^k @ V``
         to pull multi-triangle-wide pits and protruding ridges smoothly back to the shell
         envelope, followed by volume-preserving Taubin fairing, while strictly freezing the
         flat base and protecting structural grooves & open boundaries.
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 100 or len(tris) < 50:
        return out, {"applied": False, "reason": "mesh_too_small", "vertices_faired": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    dz = max(float(ext[2]), 1.0e-9)
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "vertices_faired": 0}

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_v, n_v),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)

    # Separate continuous structural grooves from localized noisy pits
    groove_mask, _ = _extract_structural_groove_mask(
        verts,
        tris,
        feature_map=feature_map,
        min_span_frac=min_groove_span_frac,
        diag=diag,
    )
    # 1-ring halo around structural grooves also gets partial protection
    groove_halo = (W @ groove_mask.astype(np.float64)) > 0.05

    # 2-ring smoothed roughness energy: peaks strongly on pitted/bubbly flank & tail crusts
    rough_1 = _compute_local_normal_roughness(W, v_norms)
    rough_2 = W @ rough_1
    med_r = float(np.median(rough_2))
    mad_r = max(1.4826 * float(np.median(np.abs(rough_2 - med_r))), 1.0e-6)
    thr_r = med_r + float(roughness_sigma) * mad_r

    # Multi-scale smooth local envelope (bridges across 6-10-triangle-wide pits/bumps)
    k_env = max(0, int(envelope_rings))
    v_env = verts.copy()
    v_norms_s = v_norms.copy()
    for _ in range(k_env):
        v_env = W @ v_env
    for _ in range(2):
        v_norms_s = W @ v_norms_s
    vn_len = np.linalg.norm(v_norms_s, axis=1, keepdims=True)
    v_norms_s = np.where(vn_len > 1.0e-8, v_norms_s / np.maximum(vn_len, 1.0e-8), v_norms)

    env_signed = np.einsum("ij,ij->i", v_env - verts, v_norms_s)
    env_abs = np.abs(env_signed)
    med_e = float(np.median(env_abs))
    mad_e = max(1.4826 * float(np.median(np.abs(env_abs - med_e))), 1.0e-6)
    thr_e = med_e + max(float(roughness_sigma) + 0.4, 1.5) * mad_e

    w_rough = np.clip((rough_2 - thr_r) / max(3.0 * mad_r, 1.0e-5), 0.0, 1.0)
    w_env = np.clip((env_abs - thr_e) / max(3.5 * mad_e, 1.0e-5), 0.0, 1.0)
    weights = np.maximum(w_rough, 0.85 * w_env)
    # Feather weights 2 rings outward for seamless pit-border transitions
    weights = np.maximum(weights, 0.60 * (W @ weights))
    weights = np.maximum(weights, 0.35 * (W @ weights))

    # Protect continuous structural grooves so button/transverse cuts are not shallowed
    g_prot = float(np.clip(groove_protect_weight, 0.0, 1.0))
    if np.any(groove_mask):
        weights = np.where(groove_halo, weights * min(1.0, g_prot + 0.25), weights)
        weights = np.where(groove_mask, weights * g_prot, weights)

    # Strictly freeze flat bottom vertices if a planar base exists
    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        bottom_flat = np.asarray(lock_flat_base_mask, dtype=bool)
        has_flat_base = bool(np.any(bottom_flat))
    else:
        z_rel = (verts[:, 2] - float(bmin[2])) / dz
        bottom_flat = (z_rel <= float(flat_pin_frac)) & (v_norms[:, 2] < -0.75)
        has_flat_base = int(np.sum(bottom_flat)) >= max(10, int(0.01 * n_v))
    if has_flat_base:
        z_rel = (verts[:, 2] - float(bmin[2])) / dz
        base_pin = bottom_flat | (z_rel <= float(flat_pin_frac))
        weights = np.where(base_pin, 0.0, weights)

    # Protect open boundary edges (wheels / through-holes)
    if protect_boundary:
        undir = np.sort(edges, axis=1)
        ek = undir[:, 0].astype(np.int64) * max(n_v, 1) + undir[:, 1].astype(np.int64)
        _, first_i, e_cnt = np.unique(ek, return_index=True, return_counts=True)
        bnd_e = undir[first_i[e_cnt == 1]]
        if len(bnd_e) > 0:
            bnd_v = np.zeros(n_v, dtype=bool)
            bnd_v[bnd_e.ravel()] = True
            weights = np.where(bnd_v, 0.0, weights)

    active = weights > 0.05
    n_active = int(np.sum(active))
    if n_active < 10:
        return out, {"applied": False, "reason": "surface_already_clean", "vertices_faired": 0}

    max_disp = max(float(max_disp_frac) * diag, 1.0e-9)
    v_cur = verts.copy()

    # Stage A: Multi-scale pit/ridge compression toward the smooth local envelope
    pull = float(np.clip(envelope_pull, 0.0, 0.90))
    if k_env > 0 and pull > 0.0:
        env_step = pull * weights * env_signed
        env_step = W @ (W @ env_step)
        env_step = np.where(weights > 0.01, np.clip(env_step, -max_disp, max_disp), 0.0)
        v_cur = v_cur + env_step[:, None] * v_norms_s
        if has_flat_base:
            v_cur[bottom_flat] = verts[bottom_flat]

    # Stage B: Volume-preserving Taubin fairing on pitted regions
    lam, mu = 0.45, -0.47
    for _ in range(max(1, int(iterations))):
        v_avg = W @ v_cur
        v_cur = v_cur + (lam * weights)[:, None] * (v_avg - v_cur)
        v_avg2 = W @ v_cur
        v_cur = v_cur + (mu * weights)[:, None] * (v_avg2 - v_cur)
        delta = v_cur - verts
        d_norm = np.linalg.norm(delta, axis=1, keepdims=True)
        clamp = np.minimum(1.0, max_disp / np.maximum(d_norm, 1.0e-12))
        v_cur = verts + delta * clamp
        if has_flat_base:
            v_cur[bottom_flat] = verts[bottom_flat]

    p95_disp = float(np.percentile(np.linalg.norm(v_cur[active] - verts[active], axis=1), 95))
    out.vertices = o3d.utility.Vector3dVector(v_cur)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    rough_after = _compute_local_normal_roughness(W, np.asarray(out.vertex_normals, dtype=np.float64))
    return out, {
        "applied": True,
        "vertices_faired": n_active,
        "structural_groove_vertices_protected": int(np.sum(groove_mask)),
        "envelope_rings": k_env,
        "iterations": int(iterations),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
        "active_roughness_before": round(float(np.mean(rough_1[active])), 5),
        "active_roughness_after": round(float(np.mean(rough_after[active])), 5),
    }


def apply_controlled_bilateral_symmetry_fairing(
    mesh: o3d.geometry.TriangleMesh,
    symmetry_axis: int = 1,
    blend_strength: float = 0.50,
    max_asym_blend_frac: float = 0.04,
    max_disp_frac: float = 0.018,
    min_symmetry_overlap: float = 0.78,
    flat_pin_frac: float = 0.015,
    post_taubin_iters: int = 3,
    lock_flat_base_mask: np.ndarray | None = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Apply controlled left-right bilateral symmetry fairing on verified symmetric objects (e.g. mouse).

    Guardrails:
      1. Verifies global mirror overlap across ``symmetry_axis`` (>= ``min_symmetry_overlap``
         within ``0.04 * diag``); genuinely asymmetric objects are skipped untouched.
      2. Only blends deviations ``|d_asym| <= max_asym_blend_frac * diag`` so genuine large
         asymmetric features are never erased.
      3. Roughness-aware weighting pulls noisy/lumpy vertices more strongly toward the cleaner
         opposite side, straightening transverse grooves, balancing left/right buttons, and
         suppressing one-sided dorsal lumps while strictly freezing the flat base.
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 100 or len(tris) < 50:
        return out, {"applied": False, "reason": "mesh_too_small", "vertices_adjusted": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    dz = max(float(ext[2]), 1.0e-9)
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "vertices_adjusted": 0}

    ax = int(symmetry_axis) if int(symmetry_axis) in (0, 1) else 1
    mid_coord = float(np.median(verts[:, ax]))
    # Refine symmetry plane center by minimizing median mirror distance over 7 offsets
    tree_orig = cKDTree(verts)
    best_mid = mid_coord
    best_med_d = float("inf")
    sub_idx = np.linspace(0, n_v - 1, min(n_v, 6000), dtype=np.int32)
    v_sub = verts[sub_idx]
    for delta_m in np.linspace(-0.03 * float(ext[ax]), 0.03 * float(ext[ax]), 7):
        cand_m = mid_coord + float(delta_m)
        mir_sub = v_sub.copy()
        mir_sub[:, ax] = 2.0 * cand_m - mir_sub[:, ax]
        d_sub, _ = tree_orig.query(mir_sub, k=1)
        med_d = float(np.median(d_sub))
        if med_d < best_med_d:
            best_med_d = med_d
            best_mid = cand_m

    # Verify global symmetry overlap before modifying any vertex
    mir_verts = verts.copy()
    mir_verts[:, ax] = 2.0 * best_mid - mir_verts[:, ax]
    dists, nn_idx = tree_orig.query(mir_verts, k=1)
    overlap_thr = 0.04 * diag
    overlap_ratio = float(np.mean(dists <= overlap_thr))
    if overlap_ratio < float(min_symmetry_overlap):
        return out, {
            "applied": False,
            "reason": f"asymmetric_object_skipped(overlap={overlap_ratio:.3f}<{min_symmetry_overlap:.2f})",
            "symmetry_overlap": round(overlap_ratio, 4),
            "vertices_adjusted": 0,
        }

    # Build 1-ring normalized adjacency for roughness-aware asymmetric weighting & gentle fairing
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_v, n_v),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    rough = W @ _compute_local_normal_roughness(W, v_norms)

    # Opposite-side mirror target point mapped back to current vertex's side
    opp_pts = verts[nn_idx].copy()
    opp_pts[:, ax] = 2.0 * best_mid - opp_pts[:, ax]
    opp_rough = rough[nn_idx]

    # Signed normal deviation toward the mirrored opposite surface
    diff_vec = opp_pts - verts
    d_norm_signed = np.einsum("ij,ij->i", diff_vec, v_norms)
    abs_d = np.abs(d_norm_signed)

    max_blend_d = float(max_asym_blend_frac) * diag
    max_disp = float(max_disp_frac) * diag
    base_alpha = float(np.clip(blend_strength, 0.0, 0.85))

    # Pull rougher/lumpier side stronger toward the cleaner opposite side; protect large genuine asymmetries
    rough_ratio = (rough + 1.0e-5) / (rough + opp_rough + 2.0e-5)  # >0.5 means current vertex is rougher
    adaptive_alpha = np.clip(base_alpha * (0.60 + 0.90 * rough_ratio), 0.15, 0.78)

    # Taper smoothly to 0 as |d| approaches max_asym_blend_frac * diag
    taper = np.clip(1.0 - np.maximum(abs_d - 0.65 * max_blend_d, 0.0) / max(0.35 * max_blend_d, 1.0e-9), 0.0, 1.0)
    eligible = (abs_d > 1.0e-6) & (abs_d <= max_blend_d)

    # Strictly freeze flat base if present
    z_rel = (verts[:, 2] - float(bmin[2])) / dz
    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        bottom_flat = np.asarray(lock_flat_base_mask, dtype=bool)
        has_flat_base = bool(np.any(bottom_flat))
    else:
        bottom_flat = (z_rel <= float(flat_pin_frac)) & (v_norms[:, 2] < -0.75)
        has_flat_base = int(np.sum(bottom_flat)) >= max(10, int(0.01 * n_v))
    if has_flat_base:
        eligible &= (~bottom_flat) & (z_rel > float(flat_pin_frac))

    step_scalar = np.where(eligible, adaptive_alpha * taper * d_norm_signed, 0.0)
    # Smooth the scalar displacement field and use 1-ring smoothed normals so adjacent
    # vertices move coherently without introducing micro-creasing on pitted regions.
    step_scalar = W @ (W @ step_scalar)
    step_scalar = np.where(eligible, np.clip(step_scalar, -max_disp, max_disp), 0.0)
    v_norms_s = W @ v_norms
    vn_len = np.linalg.norm(v_norms_s, axis=1, keepdims=True)
    v_norms_s = np.where(vn_len > 1.0e-8, v_norms_s / np.maximum(vn_len, 1.0e-8), v_norms)
    v_new = verts + step_scalar[:, None] * v_norms_s
    if has_flat_base:
        v_new[bottom_flat] = verts[bottom_flat]

    # Gentle volume-preserving Taubin polish on adjusted vertices so symmetry transitions are seamless
    if int(post_taubin_iters) > 0 and np.any(eligible):
        w_el = eligible.astype(np.float64)
        for _ in range(max(int(post_taubin_iters), 4)):
            v_new = v_new + (0.35 * w_el)[:, None] * ((W @ v_new) - v_new)
            v_new = v_new + (-0.37 * w_el)[:, None] * ((W @ v_new) - v_new)
            delta = v_new - verts
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            v_new = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
            if has_flat_base:
                v_new[bottom_flat] = verts[bottom_flat]

    n_adj = int(np.sum(eligible))
    p95_disp = float(np.percentile(np.linalg.norm(v_new[eligible] - verts[eligible], axis=1), 95)) if n_adj > 0 else 0.0
    out.vertices = o3d.utility.Vector3dVector(v_new)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": n_adj > 0,
        "symmetry_axis": ax,
        "symmetry_plane_coord": round(best_mid, 6),
        "symmetry_overlap": round(overlap_ratio, 4),
        "vertices_adjusted": n_adj,
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def smooth_structural_grooves_anisotropic(
    mesh: o3d.geometry.TriangleMesh,
    feature_map: Any | None = None,
    iterations: int = 8,
    tangential_weight: float = 0.65,
    normal_damping: float = 0.92,
    max_disp_frac: float = 0.012,
    min_groove_span_frac: float = 0.08,
    lock_flat_base_mask: np.ndarray | None = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Apply anisotropic groove-following smoothing along continuous structural creases.

    Moves groove vertices toward the average of their adjacent groove-chain neighbors
    while damping displacement along the surface normal (``normal_damping``) so transverse
    cuts and button/scroll-wheel borders become straighter and cleaner without losing depth.
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 100 or len(tris) < 50:
        return out, {"applied": False, "reason": "mesh_too_small", "groove_vertices": 0}

    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "groove_vertices": 0}

    groove_mask, groove_edges = _extract_structural_groove_mask(
        verts,
        tris,
        feature_map=feature_map,
        min_span_frac=min_groove_span_frac,
        diag=diag,
    )
    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        base_m = np.asarray(lock_flat_base_mask, dtype=bool)
        groove_mask &= ~base_m
    else:
        base_m = np.zeros(n_v, dtype=bool)

    n_gv = int(np.sum(groove_mask))
    if n_gv < 10 or len(groove_edges) < 10:
        return out, {"applied": False, "reason": "no_structural_grooves_detected", "groove_vertices": n_gv}

    # Build normalized adjacency restricted strictly to groove-chain edges
    g_rows = np.concatenate([groove_edges[:, 0], groove_edges[:, 1]])
    g_cols = np.concatenate([groove_edges[:, 1], groove_edges[:, 0]])
    g_adj = sparse.csr_matrix(
        (np.ones(len(g_rows), dtype=np.float64), (g_rows, g_cols)),
        shape=(n_v, n_v),
    )
    g_adj.sum_duplicates()
    g_adj.data[:] = 1.0
    g_deg = np.asarray(g_adj.sum(axis=1)).ravel()
    # Smooth interior groove vertices (degree >= 2) while keeping chain endpoints anchored
    active_g = groove_mask & (g_deg >= 2.0)
    if int(np.sum(active_g)) < 6:
        return out, {"applied": False, "reason": "insufficient_interior_groove_vertices", "groove_vertices": n_gv}

    inv_g_deg = np.where(g_deg > 0, 1.0 / np.maximum(g_deg, 1.0), 0.0)
    W_g = sparse.diags(inv_g_deg) @ g_adj

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)

    max_disp = float(max_disp_frac) * diag
    w_t = float(np.clip(tangential_weight, 0.05, 0.85))
    n_damp = float(np.clip(normal_damping, 0.0, 1.0))
    v_cur = verts.copy()
    w_act = active_g.astype(np.float64)[:, None]

    for _ in range(max(1, int(iterations))):
        g_avg = W_g @ v_cur
        disp = g_avg - v_cur
        # Remove most of the normal-direction component so groove depth is preserved
        n_comp = np.einsum("ij,ij->i", disp, v_norms)[:, None] * v_norms
        disp_aniso = disp - n_damp * n_comp
        v_cur = v_cur + (w_t * w_act) * disp_aniso
        delta = v_cur - verts
        dn = np.linalg.norm(delta, axis=1, keepdims=True)
        v_cur = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
        if np.any(base_m):
            v_cur[base_m] = verts[base_m]

    p95_disp = float(np.percentile(np.linalg.norm(v_cur[active_g] - verts[active_g], axis=1), 95))
    out.vertices = o3d.utility.Vector3dVector(v_cur)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": True,
        "groove_vertices": int(np.sum(active_g)),
        "groove_edges": int(len(groove_edges)),
        "iterations": int(iterations),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def fair_axisymmetric_cylinder_and_nozzle(
    mesh: o3d.geometry.TriangleMesh,
    min_circularity_ratio: float = 0.70,
    n_z_bins: int = 120,
    body_radial_strength: float = 0.85,
    nozzle_radial_strength: float = 0.68,
    max_radial_disp_frac: float = 0.065,
    flat_pin_frac: float = 0.015,
    post_taubin_iters: int = 8,
    lock_flat_base_mask: np.ndarray | None = None,
    vertex_confidence: np.ndarray | None = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Recover clean cylindrical curvature, lower-rim circularity, and concentric nozzle steps.

    Designed for axisymmetric cylinders, spray cans, bottles, and jars (``curved_cylinder``):
      1. Fits the central vertical axis ``(cx, cy)`` and main radius ``R_body`` using a
         36-sector median circle objective on the mid-body band ``[0.20, 0.72]`` so a large
         flat or bulging front patch cannot bias the fitted axis.
      2. Verifies circularity (>= ``min_circularity_ratio`` of populated sectors within
         ±12% of ``R_body``); non-axisymmetric shapes (boxes, mice) are skipped untouched.
      3. Extracts a per-slice edge-preserving radial profile ``R_prof(z)`` across ``n_z_bins``
         horizontal slices so sharp horizontal steps on top nozzles/caps remain crisp while
         crooked/wrinkled rings become concentric and lower-rim cauliflower lumps are pulled
         smoothly back to the true cylinder radius.
      4. Strictly freezes flat bottom vertices (``Z = 0``) and dampens horizontal step-top
         faces (``|n_z| > 0.85``) while polishing seams with volume-preserving Taubin steps.
    """
    from scipy import ndimage, optimize, sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 150 or len(tris) < 100:
        return out, {"applied": False, "reason": "mesh_too_small", "vertices_adjusted": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    dz = max(float(ext[2]), 1.0e-9)
    if diag <= 1.0e-6 or dz <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "vertices_adjusted": 0}

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    z_rel = (verts[:, 2] - float(bmin[2])) / dz

    # Fit robust cylinder axis (cx, cy) on mid-body lateral vertices
    mid_mask = (z_rel >= 0.20) & (z_rel <= 0.72) & (np.abs(v_norms[:, 2]) < 0.70)
    if int(np.sum(mid_mask)) < 60:
        mid_mask = (z_rel >= 0.15) & (z_rel <= 0.75)
    if int(np.sum(mid_mask)) < 60:
        return out, {"applied": False, "reason": "insufficient_mid_body_vertices", "vertices_adjusted": 0}

    xy_mid = verts[mid_mask, :2]
    # Subsample deterministically for ultra-fast Nelder-Mead sector fit
    if len(xy_mid) > 12000:
        step_s = max(1, len(xy_mid) // 12000)
        xy_fit = xy_mid[::step_s]
    else:
        xy_fit = xy_mid

    c0 = np.median(xy_fit, axis=0)
    n_sectors = 36

    def _sector_radii(xy_pts: np.ndarray, cx: float, cy: float, n_sec: int = n_sectors) -> np.ndarray:
        dx = xy_pts[:, 0] - cx
        dy = xy_pts[:, 1] - cy
        r = np.hypot(dx, dy)
        ang = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
        sec = np.minimum((ang / (2.0 * np.pi) * n_sec).astype(np.int32), n_sec - 1)
        meds = []
        for s_i in range(n_sec):
            m = sec == s_i
            if int(np.sum(m)) >= 3:
                meds.append(float(np.median(r[m])))
        return np.asarray(meds, dtype=np.float64)

    def _circle_loss(c_xy: np.ndarray) -> float:
        sr = _sector_radii(xy_fit, float(c_xy[0]), float(c_xy[1]), n_sec=n_sectors)
        if len(sr) < 12:
            return 1.0e9
        rm = float(np.median(sr))
        if rm <= 1.0e-6:
            return 1.0e9
        # Robust Huber-like MAD loss ignores a large 90-deg flat/bulging patch
        dev = np.abs(sr - rm)
        return float(np.median(dev) + 0.25 * np.percentile(dev, 75))

    res_opt = optimize.minimize(
        _circle_loss,
        x0=c0,
        method="Nelder-Mead",
        options={"maxiter": 80, "xatol": 1.0e-4, "fatol": 1.0e-5},
    )
    cx, cy = float(res_opt.x[0]), float(res_opt.x[1])
    sec_r = _sector_radii(xy_mid, cx, cy, n_sec=n_sectors)
    if len(sec_r) < 24:
        return out, {
            "applied": False,
            "reason": f"insufficient_angular_coverage({len(sec_r)}/{n_sectors})",
            "vertices_adjusted": 0,
        }
    r_body = float(np.median(sec_r))
    if r_body <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_radius", "vertices_adjusted": 0}

    circ_ratio = float(np.mean(np.abs(sec_r - r_body) <= 0.12 * r_body))
    if circ_ratio < float(min_circularity_ratio):
        return out, {
            "applied": False,
            "reason": f"non_axisymmetric_skipped(circ={circ_ratio:.3f}<{min_circularity_ratio:.2f})",
            "circularity_ratio": round(circ_ratio, 4),
            "vertices_adjusted": 0,
        }

    # Build per-slice robust radial profile R_prof(z) across [z_min, z_max]
    nb = max(32, int(n_z_bins))
    dx_all = verts[:, 0] - cx
    dy_all = verts[:, 1] - cy
    r_all = np.hypot(dx_all, dy_all)
    ang_all = np.mod(np.arctan2(dy_all, dx_all), 2.0 * np.pi)
    bin_idx = np.clip((z_rel * nb).astype(np.int32), 0, nb - 1)

    r_prof_raw = np.full(nb, np.nan, dtype=np.float64)
    n_sec_slice = 24
    sec_all = np.minimum((ang_all / (2.0 * np.pi) * n_sec_slice).astype(np.int32), n_sec_slice - 1)
    lateral_for_prof = np.abs(v_norms[:, 2]) < 0.80

    for b in range(nb):
        m_b = (bin_idx == b) & lateral_for_prof
        if int(np.sum(m_b)) < 12:
            m_b = bin_idx == b
        if int(np.sum(m_b)) < 6:
            continue
        rb = r_all[m_b]
        sb = sec_all[m_b]
        s_meds = []
        for si in range(n_sec_slice):
            ms = sb == si
            if int(np.sum(ms)) >= 2:
                s_meds.append(float(np.median(rb[ms])))
        if len(s_meds) >= 6:
            r_prof_raw[b] = float(np.median(s_meds))
        else:
            r_prof_raw[b] = float(np.median(rb))

    # Fill any sparse empty slices via linear interpolation
    valid_b = np.isfinite(r_prof_raw)
    if int(np.sum(valid_b)) < 8:
        return out, {"applied": False, "reason": "insufficient_profile_slices", "vertices_adjusted": 0}
    b_grid = np.arange(nb, dtype=np.float64)
    r_prof = np.interp(b_grid, b_grid[valid_b], r_prof_raw[valid_b])
    # Edge-preserving 1D median filter removes single-slice bumps while keeping nozzle steps crisp
    r_prof = ndimage.median_filter(r_prof, size=3, mode="nearest")

    # Stabilize main cylindrical body band (including lower rim) to uniform circular radius R_body
    body_band_bins = (np.abs(r_prof - r_body) <= 0.075 * r_body) & (b_grid / nb <= 0.82)
    r_prof = np.where(body_band_bins, 0.85 * r_body + 0.15 * r_prof, r_prof)

    # Regularize upper shoulder/nozzle profile above main body band: suppress outward jagged collar overhangs
    # while keeping genuine downward concentric steps crisp.
    body_indices = np.nonzero(body_band_bins)[0]
    if len(body_indices) > 0:
        shoulder_start = int(body_indices[-1]) + 1
        max_step_up = 0.015 * r_body
        for b in range(max(1, shoulder_start), nb):
            if r_prof[b] > r_prof[b - 1] + max_step_up:
                r_prof[b] = r_prof[b - 1] + 0.25 * max_step_up

    # Interpolate target radius smoothly for every vertex
    z_bin_f = np.clip(z_rel * (nb - 1), 0.0, float(nb - 1))
    r_target = np.interp(z_bin_f, b_grid, r_prof)
    in_body_band = body_band_bins[bin_idx]

    # Build 1-ring normalized adjacency for seamless transition smoothing
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_v, n_v),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    # Strictly freeze flat bottom face & dampen horizontal step-top rings
    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        bottom_flat = np.asarray(lock_flat_base_mask, dtype=bool)
        has_flat_base = bool(np.any(bottom_flat))
    else:
        bottom_flat = (z_rel <= float(flat_pin_frac)) & (v_norms[:, 2] < -0.75)
        has_flat_base = int(np.sum(bottom_flat)) >= max(10, int(0.01 * n_v))

    lateral_w = np.clip((0.88 - np.abs(v_norms[:, 2])) / 0.28, 0.0, 1.0)
    if has_flat_base:
        lateral_w = np.where(bottom_flat | (z_rel <= float(flat_pin_frac)), 0.0, lateral_w)

    # Avoid singularity near the exact top center axis
    valid_r = r_all > (0.04 * r_body)
    radial_err = r_target - r_all
    strength = np.where(
        in_body_band,
        float(np.clip(body_radial_strength, 0.0, 0.95)),
        float(np.clip(nozzle_radial_strength, 0.0, 0.85)),
    )

    # Extra pull on anomalous flat/bulging front patches or lower-rim lumps (|err| > 3% R_body)
    anomalous = np.abs(radial_err) > (0.03 * r_body)
    strength = np.where(anomalous & in_body_band, np.minimum(0.95, strength + 0.10), strength)

    # Confidence-aware modulation: protect well-supported clean arcs while pulling low-confidence scars harder
    if vertex_confidence is not None and len(vertex_confidence) == n_v:
        vc = np.clip(np.asarray(vertex_confidence, dtype=np.float64), 0.0, 1.0)
        conf_mod = np.where(anomalous, 1.0, 1.15 - 0.35 * vc)
        strength = np.clip(strength * conf_mod, 0.25, 0.96)

    max_disp = float(max_radial_disp_frac) * diag
    step_r = np.where(valid_r, strength * lateral_w * radial_err, 0.0)
    # 2-ring smooth of scalar radial shift eliminates vertical seams along former patch borders
    step_r = W @ (W @ step_r)
    step_r = np.where(valid_r & (lateral_w > 0.02), np.clip(step_r, -max_disp, max_disp), 0.0)

    ux = np.where(valid_r, dx_all / np.maximum(r_all, 1.0e-12), 0.0)
    uy = np.where(valid_r, dy_all / np.maximum(r_all, 1.0e-12), 0.0)

    v_new = verts.copy()
    v_new[:, 0] += step_r * ux
    v_new[:, 1] += step_r * uy
    if has_flat_base:
        v_new[bottom_flat] = verts[bottom_flat]

    # Post-projection volume-preserving Taubin polish to iron out vertical scars & right-edge teeth,
    # followed by a gentle radial re-projection keeping the circular silhouette crisp.
    active_m = (lateral_w > 0.05) & valid_r
    if int(post_taubin_iters) > 0 and np.any(active_m):
        w_t = (lateral_w * valid_r.astype(np.float64))[:, None]
        for _ in range(int(post_taubin_iters)):
            v_new = v_new + (0.42 * w_t) * ((W @ v_new) - v_new)
            v_new = v_new + (-0.44 * w_t) * ((W @ v_new) - v_new)
            delta = v_new - verts
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            v_new = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
            if has_flat_base:
                v_new[bottom_flat] = verts[bottom_flat]

        # Gentle radial re-projection onto R_prof(z) after seam ironing
        dx_p = v_new[:, 0] - cx
        dy_p = v_new[:, 1] - cy
        r_p = np.hypot(dx_p, dy_p)
        reproj_err = r_target - r_p
        reproj_step = np.where(active_m, 0.65 * lateral_w * reproj_err, 0.0)
        reproj_step = W @ reproj_step
        reproj_step = np.where(active_m, np.clip(reproj_step, -0.5 * max_disp, 0.5 * max_disp), 0.0)
        ux_p = np.where(r_p > 1.0e-9, dx_p / np.maximum(r_p, 1.0e-9), 0.0)
        uy_p = np.where(r_p > 1.0e-9, dy_p / np.maximum(r_p, 1.0e-9), 0.0)
        v_new[:, 0] += reproj_step * ux_p
        v_new[:, 1] += reproj_step * uy_p
        delta = v_new - verts
        dn = np.linalg.norm(delta, axis=1, keepdims=True)
        v_new = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
        if has_flat_base:
            v_new[bottom_flat] = verts[bottom_flat]

    n_adj = int(np.sum(active_m))
    # Compute radial RMSE before vs after on main cylindrical body
    body_lat = in_body_band & (lateral_w > 0.5) & valid_r
    r_after = np.hypot(v_new[:, 0] - cx, v_new[:, 1] - cy)
    rmse_before = float(np.sqrt(np.mean((r_all[body_lat] - r_body) ** 2))) if np.any(body_lat) else 0.0
    rmse_after = float(np.sqrt(np.mean((r_after[body_lat] - r_body) ** 2))) if np.any(body_lat) else 0.0
    p95_disp = float(np.percentile(np.linalg.norm(v_new[active_m] - verts[active_m], axis=1), 95)) if n_adj > 0 else 0.0

    out.vertices = o3d.utility.Vector3dVector(v_new)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": n_adj > 0,
        "axis_center_xy": [round(cx, 5), round(cy, 5)],
        "body_radius": round(r_body, 5),
        "circularity_ratio": round(circ_ratio, 4),
        "vertices_adjusted": n_adj,
        "anomalous_patch_vertices": int(np.sum(anomalous & active_m)),
        "body_radial_rmse_before": round(rmse_before, 5),
        "body_radial_rmse_after": round(rmse_after, 5),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def restore_planar_faces_confidence_aware(
    mesh: o3d.geometry.TriangleMesh,
    vertex_confidence: np.ndarray | None = None,
    feature_map: Any | None = None,
    base_strength: float = 0.65,
    max_planar_dev_frac: float = 0.032,
    max_disp_frac: float = 0.022,
    min_side_support_ratio: float = 0.32,
    normal_align_cos: float = 0.82,
    flat_pin_frac: float = 0.015,
    post_taubin_iters: int = 4,
    lock_flat_base_mask: np.ndarray | None = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Selectively restore face flatness & crisp edges on supported planar boxes without wiping out real recesses.

    Uses regional confidence to pull noisy/low-confidence dented planar walls stronger toward
    their supported principal plane while applying gentle damping on high-confidence regions
    and leaving deep real recesses/handles (``|d| > max_planar_dev_frac * diag``) untouched.
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 100 or len(tris) < 50:
        return out, {"applied": False, "reason": "mesh_too_small", "vertices_adjusted": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    dz = max(float(ext[2]), 1.0e-9)
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "vertices_adjusted": 0}

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    vn_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.divide(v_norms, np.maximum(vn_len, 1.0e-12))

    # Build 1-ring normalized adjacency
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    if vertex_confidence is not None and len(vertex_confidence) == n_v:
        vc = np.clip(np.asarray(vertex_confidence, dtype=np.float64), 0.0, 1.0)
    else:
        vc = np.full(n_v, 0.5, dtype=np.float64)

    # Strictly freeze flat bottom face
    z_rel = (verts[:, 2] - float(bmin[2])) / dz
    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        bottom_flat = np.asarray(lock_flat_base_mask, dtype=bool)
        has_flat_base = bool(np.any(bottom_flat))
    else:
        bottom_flat = (z_rel <= float(flat_pin_frac)) & (v_norms[:, 2] < -0.75)
        has_flat_base = int(np.sum(bottom_flat)) >= max(10, int(0.01 * n_v))

    # Identify sharp crease/corner vertices to preserve crisp box edges
    sharp_v = np.zeros(n_v, dtype=bool)
    if feature_map is not None and len(getattr(feature_map, "sharp_vertex_mask", [])) == n_v:
        sharp_v |= np.asarray(feature_map.sharp_vertex_mask, dtype=bool)
        sharp_v |= np.asarray(feature_map.corner_vertex_mask, dtype=bool)

    max_dev = float(max_planar_dev_frac) * diag
    max_disp = float(max_disp_frac) * diag
    inlier_tol = 0.018 * diag

    # Evaluate the 5 upper/lateral principal box directions (+Z, -X, +X, -Y, +Y; -Z is locked base)
    principal_axes = [
        ("top_+Z", np.array([0.0, 0.0, 1.0])),
        ("left_-X", np.array([-1.0, 0.0, 0.0])),
        ("right_+X", np.array([1.0, 0.0, 0.0])),
        ("front_-Y", np.array([0.0, -1.0, 0.0])),
        ("back_+Y", np.array([0.0, 1.0, 0.0])),
    ]

    v_new = verts.copy()
    total_adj_mask = np.zeros(n_v, dtype=bool)
    planes_restored: list[dict[str, Any]] = []

    for s_name, n_axis in principal_axes:
        align = v_norms @ n_axis
        side_m = align >= float(normal_align_cos)
        if has_flat_base:
            side_m &= ~bottom_flat
        n_side = int(np.sum(side_m))
        if n_side < max(40, int(0.015 * n_v)):
            continue

        proj = verts[side_m] @ n_axis
        # Prefer high-confidence vertices to anchor the true planar offset
        hi_m = vc[side_m] >= 0.55
        if int(np.sum(hi_m)) >= max(25, int(0.20 * n_side)):
            plane_d = float(np.median(proj[hi_m]))
        else:
            plane_d = float(np.median(proj))

        signed_err = plane_d - proj  # positive moves outward along n_axis
        inlier_ratio = float(np.mean(np.abs(signed_err) <= inlier_tol))
        if inlier_ratio < float(min_side_support_ratio):
            continue

        # Only pull vertices within max_dev (protects real deep lid recesses, handles & ribs)
        side_idx = np.nonzero(side_m)[0]
        within_dev = np.abs(signed_err) <= max_dev
        taper = np.clip(
            1.0 - np.maximum(np.abs(signed_err) - 0.60 * max_dev, 0.0) / max(0.40 * max_dev, 1.0e-9),
            0.0,
            1.0,
        )
        # Confidence-aware strength: noisy/low-confidence zones pulled harder, high-confidence zones gentler
        conf_w = np.clip(1.25 - 0.65 * vc[side_idx], 0.40, 1.15)
        # Protect sharp feature borders partially so 90-deg edges stay crisp
        edge_w = np.where(sharp_v[side_idx], 0.35, 1.0)
        raw_step = np.where(within_dev, float(base_strength) * conf_w * edge_w * taper * signed_err, 0.0)

        # Scatter into full array and blend with 1-ring neighbor average to avoid transition ridges
        full_step = np.zeros(n_v, dtype=np.float64)
        full_step[side_idx] = raw_step
        full_step = 0.55 * full_step + 0.45 * (W @ full_step)
        active_s = np.zeros(n_v, dtype=bool)
        active_s[side_idx[within_dev]] = True
        full_step = np.where(active_s, np.clip(full_step, -max_disp, max_disp), 0.0)

        v_new += full_step[:, None] * n_axis[None, :]
        total_adj_mask |= active_s

        rmse_b = float(np.sqrt(np.mean(signed_err[within_dev] ** 2))) if np.any(within_dev) else 0.0
        err_after = plane_d - (v_new[side_idx[within_dev]] @ n_axis)
        rmse_a = float(np.sqrt(np.mean(err_after ** 2))) if np.any(within_dev) else 0.0
        planes_restored.append({
            "side": s_name,
            "vertices": int(np.sum(within_dev)),
            "inlier_ratio": round(inlier_ratio, 3),
            "planar_rmse_before": round(rmse_b, 5),
            "planar_rmse_after": round(rmse_a, 5),
        })

    if has_flat_base:
        v_new[bottom_flat] = verts[bottom_flat]

    if not planes_restored:
        return out, {"applied": False, "reason": "no_supported_planar_sides", "vertices_adjusted": 0}

    # Gentle tangential-weighted Taubin polish on restored planar interiors (locking sharp edges & base)
    if int(post_taubin_iters) > 0 and np.any(total_adj_mask):
        w_t = np.where(total_adj_mask & (~sharp_v), 0.85, np.where(total_adj_mask, 0.15, 0.0))[:, None]
        for _ in range(int(post_taubin_iters)):
            v_new = v_new + (0.35 * w_t) * ((W @ v_new) - v_new)
            v_new = v_new + (-0.37 * w_t) * ((W @ v_new) - v_new)
            delta = v_new - verts
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            v_new = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
            if has_flat_base:
                v_new[bottom_flat] = verts[bottom_flat]

    n_adj = int(np.sum(total_adj_mask))
    p95_disp = float(np.percentile(np.linalg.norm(v_new[total_adj_mask] - verts[total_adj_mask], axis=1), 95))
    out.vertices = o3d.utility.Vector3dVector(v_new)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": True,
        "planes_restored": planes_restored,
        "vertices_adjusted": n_adj,
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def transfer_observed_detail_residuals(
    smoothed_mesh: o3d.geometry.TriangleMesh,
    observed_points: np.ndarray,
    vertex_confidence: np.ndarray | None = None,
    strength: float = 0.55,
    max_disp_frac: float = 0.015,
) -> o3d.geometry.TriangleMesh:
    out = o3d.geometry.TriangleMesh(smoothed_mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v == 0 or len(tris) == 0 or len(observed_points) < 10:
        return out

    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)

    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    max_disp = max_disp_frac * max(diag, 1e-4)

    tree = cKDTree(observed_points)
    dists, idxs = tree.query(verts, k=1)
    near_obs = observed_points[idxs]
    raw_res = np.sum((near_obs - verts) * v_norms, axis=1)

    valid_obs = dists < (2.5 * max_disp)
    if vertex_confidence is not None and len(vertex_confidence) == n_v:
        valid_obs &= np.asarray(vertex_confidence) >= 0.85
    raw_res = np.where(valid_obs, np.clip(raw_res, -max_disp, max_disp), 0.0)

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    adj = np.vstack([edges, edges[:, ::-1]])
    deg = np.maximum(np.bincount(adj[:, 0], minlength=n_v).astype(np.float64), 1.0)
    nbr_mean = np.bincount(adj[:, 0], weights=raw_res[adj[:, 1]], minlength=n_v) / deg
    coherent_res = np.where(
        np.sign(raw_res) == np.sign(nbr_mean),
        0.5 * (raw_res + nbr_mean),
        0.25 * nbr_mean,
    )

    verts += (strength * coherent_res)[:, None] * v_norms
    out.vertices = o3d.utility.Vector3dVector(verts)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out


def pymeshlab_two_step_smooth(
    mesh: o3d.geometry.TriangleMesh,
    steps: int = 3,
    normal_thr_deg: float = 45.0,
    normal_steps: int = 12,
    vertex_steps: int = 6,
) -> o3d.geometry.TriangleMesh:
    try:
        import pymeshlab
    except ImportError:
        return bilateral_normal_smooth(mesh)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    has_colors = mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(verts)
    v_cols = np.asarray(mesh.vertex_colors, dtype=np.float64) if has_colors else None

    ms = pymeshlab.MeshSet()
    if has_colors:
        rgba = np.column_stack([np.clip(v_cols, 0.0, 1.0), np.ones(len(verts))])
        pm = pymeshlab.Mesh(vertex_matrix=verts, face_matrix=tris, v_color_matrix=rgba)
    else:
        pm = pymeshlab.Mesh(vertex_matrix=verts, face_matrix=tris)
    ms.add_mesh(pm)

    ms.apply_coord_two_steps_smoothing(
        stepsmoothnum=int(steps),
        normalthr=float(normal_thr_deg),
        stepnormalnum=int(normal_steps),
        stepfitnum=int(vertex_steps),
    )
    res = ms.current_mesh()
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(res.vertex_matrix())
    out.triangles = o3d.utility.Vector3iVector(res.face_matrix())
    if has_colors and len(res.vertex_matrix()) == len(verts):
        out.vertex_colors = o3d.utility.Vector3dVector(v_cols)
    out.remove_degenerate_triangles()
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out


def taubin_volume_preserving_smooth(
    mesh: o3d.geometry.TriangleMesh,
    iterations: int = 10,
    lambda_pos: float = 0.35,
    mu_neg: float = -0.37,
    feature_map: Any | None = None,
    sharp_edge_weight: float = 0.12,
    plane_normal_damping: float = 0.90,
) -> o3d.geometry.TriangleMesh:
    """Volume-preserving two-step alternating Taubin smoothing (Section 3.4 of nckh.pdf).

    Alternates a shrinking pass (lambda > 0) with an opposing inflation pass (mu < -lambda):
        Step 1: V^(t + 1/2) = V^(t)     + lambda * L_umbrella * V^(t)
        Step 2: V^(t + 1)   = V^(t+1/2) + mu     * L_umbrella * V^(t+1/2)
    Spectral transfer function f(k) = (1 - lambda*k)*(1 - mu*k) suppresses high-frequency
    Marching Cubes staircase noise while preserving global ergonomic volume without shrinkage.
    """
    if lambda_pos <= 0.0 or mu_neg >= -lambda_pos:
        raise ValueError(
            f"Taubin smoothing requires lambda > 0 and mu < -lambda, got lambda={lambda_pos}, mu={mu_neg}"
        )

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if iterations <= 0 or n_v == 0 or len(tris) == 0:
        return out

    has_colors = bool(out.has_vertex_colors() and len(out.vertex_colors) == n_v)
    v_colors = np.asarray(out.vertex_colors, dtype=np.float64).copy() if has_colors else None
    has_uvs = bool(out.has_triangle_uvs() and len(out.triangle_uvs) == 3 * len(tris))
    tri_uvs = np.asarray(out.triangle_uvs, dtype=np.float64).copy() if has_uvs else None
    has_mat = bool(out.has_triangle_material_ids() and len(out.triangle_material_ids) == len(tris))
    mat_ids = list(out.triangle_material_ids) if has_mat else None

    # Build sparse random-walk umbrella Laplacian operator L_rw = D^(-1) A - I
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    undir = np.vstack([edges, edges[:, ::-1]])
    max_v = n_v + 1
    keys = undir[:, 0].astype(np.int64) * max_v + undir[:, 1].astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    src, dst = undir[uniq_idx, 0], undir[uniq_idx, 1]

    adj = sparse.coo_matrix((np.ones(len(src), dtype=np.float64), (src, dst)), shape=(n_v, n_v)).tocsr()
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    inv_deg = sparse.diags(1.0 / deg, format="csr")
    lap_umbrella = inv_deg @ adj - sparse.eye(n_v, format="csr")

    # Optional feature-aware per-vertex modulation (locks corners, protects sharp edges,
    # and suppresses normal-direction drift on large detected planar regions)
    v_weight = np.ones(n_v, dtype=np.float64)
    plane_normals_v: np.ndarray | None = None
    planar_interior_mask: np.ndarray | None = None
    if feature_map is not None and len(getattr(feature_map, "sharp_vertex_mask", [])) == n_v:
        sharp_m = np.asarray(feature_map.sharp_vertex_mask, dtype=bool)
        corner_m = np.asarray(feature_map.corner_vertex_mask, dtype=bool)
        inter_m = np.asarray(feature_map.intersection_vertex_mask, dtype=bool)
        planar_m = np.asarray(feature_map.planar_vertex_mask, dtype=bool)
        v_pid = np.asarray(feature_map.vertex_plane_id, dtype=np.int32)

        edge_prot = sharp_m | inter_m
        v_weight[edge_prot] = float(np.clip(sharp_edge_weight, 0.0, 1.0))
        v_weight[corner_m] = 0.0

        planar_interior_mask = planar_m & (~edge_prot) & (~corner_m) & (v_pid >= 0)
        if np.any(planar_interior_mask) and getattr(feature_map, "planes", None):
            plane_normals_v = np.zeros((n_v, 3), dtype=np.float64)
            for pl in feature_map.planes:
                m_pl = planar_interior_mask & (v_pid == pl.plane_id)
                if np.any(m_pl):
                    plane_normals_v[m_pl] = np.asarray(pl.normal, dtype=np.float64)

    def _apply_step(v_cur: np.ndarray, scale: float) -> np.ndarray:
        disp = scale * (lap_umbrella @ v_cur)
        if plane_normals_v is not None and planar_interior_mask is not None and np.any(planar_interior_mask):
            # Allow tangential relaxation on large planes while damping normal-direction drift
            n_pl = plane_normals_v[planar_interior_mask]
            n_comp = np.einsum("ij,ij->i", disp[planar_interior_mask], n_pl)[:, None] * n_pl
            disp[planar_interior_mask] = disp[planar_interior_mask] - float(plane_normal_damping) * n_comp
        return v_cur + v_weight[:, None] * disp

    lam = float(lambda_pos)
    mu = float(mu_neg)
    for _ in range(int(iterations)):
        # Pass 1: shrinking filter (lambda > 0)
        verts = _apply_step(verts, lam)
        # Pass 2: anti-shrinking inflation filter (mu < -lambda)
        verts = _apply_step(verts, mu)

    out.vertices = o3d.utility.Vector3dVector(verts)
    if v_colors is not None:
        out.vertex_colors = o3d.utility.Vector3dVector(v_colors)
    if tri_uvs is not None:
        out.triangle_uvs = o3d.utility.Vector2dVector(tri_uvs)
    if mat_ids is not None:
        out.triangle_material_ids = o3d.utility.IntVector(mat_ids)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out


def drift_monitored_smooth(
    mesh: o3d.geometry.TriangleMesh,
    mode: str = "taubin",
    batch_iters: int = 2,
    max_batches: int = 5,
    max_drift_frac: float = 0.004,
    taubin_lambda: float = 0.35,
    taubin_mu: float = -0.37,
    bilateral_sigma_s_scale: float = 1.5,
    bilateral_sigma_r: float = 0.25,
    bilateral_anchor_weight: float = 0.08,
    vertex_confidence: np.ndarray | None = None,
    feature_map: Any | None = None,
    sharp_edge_weight: float = 0.12,
    plane_normal_damping: float = 0.90,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, object]]:
    """Apply volume-preserving smoothing in small micro-batches while bounding P95 geometric drift.

    Stops early if P95 surface drift against the pre-smoothed input mesh exceeds
    ``max_drift_frac * bbox_diag``, preventing over-smoothing and silhouette shrinkage.
    """
    out = o3d.geometry.TriangleMesh(mesh)
    verts_ref = np.asarray(out.vertices, dtype=np.float64).copy()
    if len(verts_ref) == 0 or len(out.triangles) == 0 or mode == "none":
        return out, {"mode": mode, "batches_run": 0, "stopped_reason": "noop", "p95_drift": 0.0, "p95_drift_frac": 0.0}

    diag = max(float(np.linalg.norm(verts_ref.max(axis=0) - verts_ref.min(axis=0))), 1e-6)
    max_drift = float(max_drift_frac) * diag
    tree_ref = cKDTree(verts_ref)

    has_colors = bool(out.has_vertex_colors() and len(out.vertex_colors) == len(verts_ref))
    v_colors = np.asarray(out.vertex_colors, dtype=np.float64).copy() if has_colors else None
    has_uvs = bool(out.has_triangle_uvs() and len(out.triangle_uvs) == 3 * len(out.triangles))
    tri_uvs = np.asarray(out.triangle_uvs, dtype=np.float64).copy() if has_uvs else None

    history: list[dict[str, float]] = []
    batches_run = 0
    stopped_reason = "max_batches_reached"
    p95_drift = 0.0

    # Build per-vertex confidence boost on detected features so bilateral normal smoothing also
    # strongly anchors corners, sharp edges, and planar intersections.
    eff_conf = vertex_confidence
    corner_lock_mask: np.ndarray | None = None
    if feature_map is not None and len(getattr(feature_map, "sharp_vertex_mask", [])) == len(verts_ref):
        sharp_m = np.asarray(feature_map.sharp_vertex_mask, dtype=bool)
        corner_m = np.asarray(feature_map.corner_vertex_mask, dtype=bool)
        inter_m = np.asarray(feature_map.intersection_vertex_mask, dtype=bool)
        corner_lock_mask = corner_m
        base_c = (
            np.asarray(vertex_confidence, dtype=np.float64).copy()
            if (vertex_confidence is not None and len(vertex_confidence) == len(verts_ref))
            else np.full(len(verts_ref), 0.5, dtype=np.float64)
        )
        base_c[sharp_m | inter_m] = np.maximum(base_c[sharp_m | inter_m], 0.95)
        base_c[corner_m] = 1.0
        eff_conf = base_c

    for b_idx in range(1, max(1, int(max_batches)) + 1):
        prev_verts = np.asarray(out.vertices, dtype=np.float64).copy()
        if mode == "bilateral_normal":
            cand = bilateral_normal_smooth(
                out,
                normal_iter=max(1, int(batch_iters)),
                vertex_iter=max(2, int(batch_iters) * 3),
                sigma_s_scale=bilateral_sigma_s_scale,
                sigma_r=bilateral_sigma_r,
                vertex_confidence=eff_conf,
                anchor_weight=bilateral_anchor_weight,
            )
        elif mode == "hybrid":
            # Cong thuc tong quat cho canh hon hop (vat cong + vat canh sac):
            # 1) Taubin nhe khu gon song tren be mat cong (bao ve goc/canh/mat phang qua feature_map)
            # 2) Bilateral normal lam min tiep va giu sac canh goc >= 30 do
            cand = taubin_volume_preserving_smooth(
                out,
                iterations=max(1, int(batch_iters) // 2),
                lambda_pos=float(taubin_lambda),
                mu_neg=float(taubin_mu),
                feature_map=feature_map,
                sharp_edge_weight=sharp_edge_weight,
                plane_normal_damping=plane_normal_damping,
            )
            cand = bilateral_normal_smooth(
                cand,
                normal_iter=max(1, int(batch_iters)),
                vertex_iter=max(2, int(batch_iters) * 2),
                sigma_s_scale=bilateral_sigma_s_scale,
                sigma_r=bilateral_sigma_r,
                vertex_confidence=eff_conf,
                anchor_weight=bilateral_anchor_weight,
            )
        else:
            cand = taubin_volume_preserving_smooth(
                out,
                iterations=max(1, int(batch_iters)),
                lambda_pos=float(taubin_lambda),
                mu_neg=float(taubin_mu),
                feature_map=feature_map,
                sharp_edge_weight=sharp_edge_weight,
                plane_normal_damping=plane_normal_damping,
            )

        cand_verts = np.asarray(cand.vertices, dtype=np.float64).copy()
        if corner_lock_mask is not None and np.any(corner_lock_mask):
            # Strictly preserve detected corner vertices without rounding
            cand_verts[corner_lock_mask] = verts_ref[corner_lock_mask]
            cand.vertices = o3d.utility.Vector3dVector(cand_verts)

        # Evaluate displacement globally AND separately on plane, sharp-edge, and corner vertices
        disp_vec = np.linalg.norm(cand_verts - verts_ref, axis=1)
        dists, _ = tree_ref.query(cand_verts, k=1)
        cand_p95 = float(np.percentile(dists, 95))
        cand_mean = float(np.mean(dists))

        plane_p95 = edge_p95 = corner_p95 = 0.0
        if feature_map is not None and len(getattr(feature_map, "sharp_vertex_mask", [])) == len(verts_ref):
            pl_m = np.asarray(feature_map.planar_vertex_mask, dtype=bool)
            ed_m = np.asarray(feature_map.sharp_vertex_mask, dtype=bool) | np.asarray(
                feature_map.intersection_vertex_mask, dtype=bool
            )
            co_m = np.asarray(feature_map.corner_vertex_mask, dtype=bool)
            if np.any(pl_m):
                plane_p95 = float(np.percentile(disp_vec[pl_m], 95))
            if np.any(ed_m):
                edge_p95 = float(np.percentile(disp_vec[ed_m], 95))
            if np.any(co_m):
                corner_p95 = float(np.percentile(disp_vec[co_m], 95))

        exceeded = (
            cand_p95 > max_drift
            or (edge_p95 > 1.25 * max_drift)
            or (corner_p95 > 0.5 * max_drift)
        )
        if exceeded:
            # Revert to previous safe batch (including batch 1) so global & feature-region drift stay strictly within budget
            out.vertices = o3d.utility.Vector3dVector(prev_verts)
            stopped_reason = f"drift_budget_exceeded_at_batch_{b_idx}"
            break

        out = cand
        batches_run = b_idx
        p95_drift = cand_p95
        history.append({
            "batch": b_idx,
            "mean_drift": round(cand_mean, 6),
            "p95_drift": round(cand_p95, 6),
            "p95_drift_frac": round(cand_p95 / diag, 6),
            "plane_p95_drift": round(plane_p95, 6),
            "edge_p95_drift": round(edge_p95, 6),
            "corner_p95_drift": round(corner_p95, 6),
        })

        if exceeded:
            stopped_reason = f"drift_budget_reached_at_batch_{b_idx}"
            break

    if v_colors is not None and len(v_colors) == len(out.vertices):
        out.vertex_colors = o3d.utility.Vector3dVector(v_colors)
    if tri_uvs is not None and len(tri_uvs) == 3 * len(out.triangles):
        out.triangle_uvs = o3d.utility.Vector2dVector(tri_uvs)
    out.compute_triangle_normals()
    out.compute_vertex_normals()

    return out, {
        "mode": mode,
        "batches_run": batches_run,
        "total_iters": batches_run * int(batch_iters),
        "stopped_reason": stopped_reason,
        "p95_drift": round(p95_drift, 6),
        "p95_drift_frac": round(p95_drift / diag, 6),
        "history": history,
    }
