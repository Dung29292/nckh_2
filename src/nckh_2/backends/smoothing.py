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
    nozzle_collar_radial_clamp: bool = True,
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

    c_med = np.median(xy_fit, axis=0)
    c_box = 0.5 * (np.percentile(xy_fit, 2.0, axis=0) + np.percentile(xy_fit, 98.0, axis=0))
    r_est = max(0.25 * float((np.percentile(xy_fit[:, 0], 98.0) - np.percentile(xy_fit[:, 0], 2.0)) + (np.percentile(xy_fit[:, 1], 98.0) - np.percentile(xy_fit[:, 1], 2.0))), 1.0e-4)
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
                meds.append(float(np.percentile(r[m], 60.0)))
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

    # Deterministic multi-start coarse search around bbox center & median prevents Nelder-Mead
    # from getting trapped when one camera side has denser vertices or deep pits.
    best_c0 = c_box.copy()
    best_loss0 = _circle_loss(best_c0)
    for cand_base in (c_box, c_med):
        for ox in (-0.12, -0.05, 0.0, 0.05, 0.12):
            for oy in (-0.12, -0.05, 0.0, 0.05, 0.12):
                cand_c = np.array([cand_base[0] + ox * r_est, cand_base[1] + oy * r_est], dtype=np.float64)
                l_val = _circle_loss(cand_c)
                if l_val < best_loss0:
                    best_loss0 = l_val
                    best_c0 = cand_c

    step_s0 = max(0.05 * r_est, 1.0e-3)
    init_simplex = np.array([
        best_c0,
        [best_c0[0] + step_s0, best_c0[1]],
        [best_c0[0], best_c0[1] + step_s0],
    ], dtype=np.float64)
    res_opt = optimize.minimize(
        _circle_loss,
        x0=best_c0,
        method="Nelder-Mead",
        options={"maxiter": 90, "xatol": 1.0e-4, "fatol": 1.0e-5, "initial_simplex": init_simplex},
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
    # On the main vertical cylindrical body wall (strictly above flat base and below shoulder),
    # steep horizontal pit rims (|n_z| > 0.85) are MVS scars/craters—not genuine horizontal shelves.
    # Keep lateral_w active across the cylindrical body wall (down close to base rim & up to shoulder)
    # and on downward nozzle overhangs (n_z < -0.25).
    shoulder_z_rel = 0.80
    if len(body_indices) > 0:
        z_body_lo = max(1.25 * float(flat_pin_frac), 0.018)
        shoulder_z_rel = float(body_indices[-1]) / float(nb)
        z_body_hi = max(z_body_lo + 0.05, shoulder_z_rel - 0.008)
        taper_lo = np.clip((z_rel - z_body_lo) / 0.018, 0.0, 1.0)
        taper_hi = np.clip((z_body_hi - z_rel) / 0.020, 0.0, 1.0)
        body_wall_w = taper_lo * taper_hi * (r_all > 0.30 * r_body).astype(np.float64)
        lateral_w = np.maximum(lateral_w, 0.96 * body_wall_w)
    nozzle_overhang = (z_rel > 0.74) & (v_norms[:, 2] < -0.20) & (r_all > 0.10 * r_body)
    lateral_w = np.where(nozzle_overhang, np.maximum(lateral_w, 0.85), lateral_w)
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

        # Volume-preserving XY-tangential Taubin relaxation + radial re-projection onto R_prof(z)
        # keeps Z spacing untouched (preventing top/base boundary ring stretching) while equalizing triangles.
        for _ in range(3):
            lap_xy = (W @ v_new[:, :2]) - v_new[:, :2]
            v_new[:, :2] = v_new[:, :2] + (0.36 * w_t) * lap_xy
            lap_xy2 = (W @ v_new[:, :2]) - v_new[:, :2]
            v_new[:, :2] = v_new[:, :2] + (-0.38 * w_t) * lap_xy2
            dx_p = v_new[:, 0] - cx
            dy_p = v_new[:, 1] - cy
            r_p = np.hypot(dx_p, dy_p)
            reproj_err = r_target - r_p
            reproj_step = np.where(active_m, 0.68 * lateral_w * reproj_err, 0.0)
            reproj_step = W @ reproj_step
            ux_p = np.where(r_p > 1.0e-9, dx_p / np.maximum(r_p, 1.0e-9), 0.0)
            uy_p = np.where(r_p > 1.0e-9, dy_p / np.maximum(r_p, 1.0e-9), 0.0)
            v_new[:, 0] += reproj_step * ux_p
            v_new[:, 1] += reproj_step * uy_p
            delta = v_new - verts
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            v_new = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
            if has_flat_base:
                v_new[bottom_flat] = verts[bottom_flat]

    # Axisymmetric upper shoulder & nozzle-top height profile Z_top(r) leveling:
    # seals sunken ring craters/slits around the nozzle collar without collapsing nozzle height.
    z_top_repaired = 0
    z_sh_lo = max(0.70, shoulder_z_rel - 0.07)
    r_cur = np.hypot(v_new[:, 0] - cx, v_new[:, 1] - cy)
    z_rel_cur = (v_new[:, 2] - float(bmin[2])) / dz
    top_zone = (z_rel_cur >= z_sh_lo) & (~bottom_flat if has_flat_base else True)
    if int(np.sum(top_zone)) >= 60:
        tmp_z = o3d.geometry.TriangleMesh(out)
        tmp_z.vertices = o3d.utility.Vector3dVector(v_new)
        tmp_z.compute_triangle_normals()
        tmp_z.compute_vertex_normals()
        vn_z = np.asarray(tmp_z.vertex_normals, dtype=np.float64)
        top_facing = top_zone & (vn_z[:, 2] > 0.25)
        if int(np.sum(top_facing)) >= 40:
            n_rb = 36
            r_max_top = max(1.06 * r_body, float(np.percentile(r_cur[top_facing], 99.0)))
            r_grid = np.linspace(0.0, r_max_top, n_rb)
            r_bin = np.clip((r_cur / max(r_max_top, 1.0e-6) * (n_rb - 1)).astype(np.int32), 0, n_rb - 1)
            z_prof_raw = np.full(n_rb, np.nan, dtype=np.float64)
            for rb in range(n_rb):
                m_rb = top_facing & (r_bin == rb)
                if int(np.sum(m_rb)) >= 5:
                    # 75th percentile resists sunken ring craters around the nozzle collar
                    z_prof_raw[rb] = float(np.percentile(v_new[m_rb, 2], 75.0))
            val_rb = np.isfinite(z_prof_raw)
            if int(np.sum(val_rb)) >= 6:
                idx_rb = np.arange(n_rb, dtype=np.float64)
                z_prof = np.interp(idx_rb, idx_rb[val_rb], z_prof_raw[val_rb])
                # Enforce non-increasing upper envelope from center nozzle (r=0) to outer shoulder (r=R_body)
                # so sunken collar trenches are lifted cleanly without flattening genuine downward steps.
                for rb in range(n_rb - 2, -1, -1):
                    if z_prof[rb] < z_prof[rb + 1]:
                        z_prof[rb] = z_prof[rb + 1]
                z_prof = ndimage.median_filter(z_prof, size=3, mode="nearest")
                z_tgt = np.interp(np.clip(r_cur, 0.0, r_max_top), r_grid, z_prof)

                # Weight vertices on horizontal top/shoulder OR sunken inside collar craters (z < z_tgt - 0.008*dz)
                z_err = z_tgt - v_new[:, 2]
                is_sunken_pit = top_zone & (z_err > 0.006 * dz) & (r_cur < 0.97 * r_body)
                is_collar_burr = top_facing & (z_err < -0.008 * dz) & (r_cur > 0.14 * r_body)
                top_w = np.where(
                    is_sunken_pit,
                    0.90,
                    np.where(is_collar_burr, 0.65, np.where(top_facing, 0.45 * np.clip((vn_z[:, 2] - 0.25) / 0.55, 0.0, 1.0), 0.0)),
                )
                step_z = top_w * z_err
                step_z = W @ (W @ step_z)
                max_z_step = min(max_disp, 0.065 * dz)
                step_z = np.where(top_zone, np.clip(step_z, -0.5 * max_z_step, max_z_step), 0.0)
                v_new[:, 2] += step_z
                z_top_repaired = int(np.sum(is_sunken_pit | is_collar_burr))

                # Gentle Taubin polish on the upper shoulder/nozzle dome to erase residual collar ridges
                top_polish_w = (np.where(top_zone & (r_cur < 0.98 * r_body), 0.60, 0.0))[:, None]
                for _ in range(5):
                    v_new = v_new + (0.35 * top_polish_w) * ((W @ v_new) - v_new)
                    v_new = v_new + (-0.37 * top_polish_w) * ((W @ v_new) - v_new)
                    if has_flat_base:
                        v_new[bottom_flat] = verts[bottom_flat]

    # Concentric radial flare/spike trim on upper nozzle collar & tip (z_rel > shoulder_z_rel):
    # slices the nozzle region by height, computes sector-median radius + MAD per slice, and pulls
    # outward-flaring star petals/spikes smoothly onto the concentric nozzle circle.
    nozzle_flares_trimmed = 0
    if bool(nozzle_collar_radial_clamp):
        z_noz_lo = max(0.76, shoulder_z_rel + 0.018)
        z_rel_n = (v_new[:, 2] - float(bmin[2])) / dz
        dx_n = v_new[:, 0] - cx
        dy_n = v_new[:, 1] - cy
        r_n = np.hypot(dx_n, dy_n)
        noz_mask = (z_rel_n >= z_noz_lo) & (r_n > 0.04 * r_body) & (~bottom_flat if has_flat_base else True)
        if int(np.sum(noz_mask)) >= 40:
            n_zb_noz = 24
            z_span_noz = max(1.0 - z_noz_lo, 1.0e-4)
            z_idx_noz = np.clip(((z_rel_n - z_noz_lo) / z_span_noz * (n_zb_noz - 1)).astype(np.int32), 0, n_zb_noz - 1)
            r_noz_raw = np.full(n_zb_noz, np.nan, dtype=np.float64)
            mad_noz_raw = np.full(n_zb_noz, np.nan, dtype=np.float64)
            ang_n = np.arctan2(dy_n, dx_n)
            for b in range(n_zb_noz):
                mb = noz_mask & (z_idx_noz == b)
                if int(np.sum(mb)) < 8:
                    continue
                rb = r_n[mb]
                ab = ang_n[mb]
                s_id = np.clip(((ab + np.pi) / (2.0 * np.pi) * 18.0).astype(np.int32), 0, 17)
                # Use 40th percentile per sector so outward-flaring star petals never bias target radius outward
                s_vals = [float(np.percentile(rb[s_id == s], 40.0)) for s in range(18) if int(np.sum(s_id == s)) >= 1]
                r_med_b = float(np.median(s_vals)) if len(s_vals) >= 6 else float(np.percentile(rb, 45.0))
                r_noz_raw[b] = r_med_b
                mad_noz_raw[b] = float(np.median(np.abs(rb - r_med_b)))
            val_nz = np.isfinite(r_noz_raw)
            if int(np.sum(val_nz)) >= 4:
                g_nz = np.arange(n_zb_noz, dtype=np.float64)
                r_noz_prof = np.interp(g_nz, g_nz[val_nz], r_noz_raw[val_nz])
                mad_noz_prof = np.interp(g_nz, g_nz[val_nz], mad_noz_raw[val_nz])
                r_noz_prof = ndimage.median_filter(r_noz_prof, size=3, mode="nearest")
                # Enforce non-increasing radius upward along nozzle/cap (prevents mushrooming flares)
                for b in range(1, n_zb_noz):
                    if r_noz_prof[b] > r_noz_prof[b - 1] + 0.008 * r_body:
                        r_noz_prof[b] = r_noz_prof[b - 1] + 0.004 * r_body
                zf_noz = np.clip((z_rel_n - z_noz_lo) / z_span_noz * (n_zb_noz - 1), 0.0, float(n_zb_noz - 1))
                r_noz_tgt = np.interp(zf_noz, g_nz, r_noz_prof)
                mad_noz_v = np.interp(zf_noz, g_nz, mad_noz_prof)

                r_noz_err = r_noz_tgt - r_n
                flare_thr = np.maximum(1.5 * mad_noz_v, 0.012 * r_body)
                is_flare = noz_mask & (r_n > r_noz_tgt + flare_thr)
                is_dent_n = noz_mask & (r_n < r_noz_tgt - np.maximum(1.5 * mad_noz_v, 0.015 * r_body))
                noz_taper = np.clip((z_rel_n - z_noz_lo) / 0.025, 0.0, 1.0)
                noz_w = noz_taper * np.where(is_flare, 0.90, np.where(is_dent_n, 0.72, np.where(noz_mask, 0.45, 0.0)))
                step_rn = W @ (noz_w * r_noz_err)
                max_noz_step = max(max_disp, 0.14 * r_body)
                step_rn = np.where(noz_mask, np.clip(step_rn, -max_noz_step, max_noz_step), 0.0)
                ux_n = np.where(r_n > 1.0e-9, dx_n / np.maximum(r_n, 1.0e-9), 0.0)
                uy_n = np.where(r_n > 1.0e-9, dy_n / np.maximum(r_n, 1.0e-9), 0.0)
                v_new[:, 0] += step_rn * ux_n
                v_new[:, 1] += step_rn * uy_n
                nozzle_flares_trimmed = int(np.sum(is_flare | is_dent_n))

                # 6-iter circumferential Taubin polish + gentle concentric re-projection on nozzle collar
                w_np = (0.65 * noz_taper * noz_mask.astype(np.float64))[:, None]
                for _ in range(6):
                    v_new[:, :2] = v_new[:, :2] + (0.38 * w_np) * ((W @ v_new[:, :2]) - v_new[:, :2])
                    v_new[:, :2] = v_new[:, :2] + (-0.40 * w_np) * ((W @ v_new[:, :2]) - v_new[:, :2])
                    dx_np = v_new[:, 0] - cx
                    dy_np = v_new[:, 1] - cy
                    r_np = np.hypot(dx_np, dy_np)
                    re_np = np.where(noz_mask, 0.55 * noz_taper * (r_noz_tgt - r_np), 0.0)
                    re_np = W @ re_np
                    v_new[:, 0] += re_np * np.where(r_np > 1.0e-9, dx_np / np.maximum(r_np, 1.0e-9), 0.0)
                    v_new[:, 1] += re_np * np.where(r_np > 1.0e-9, dy_np / np.maximum(r_np, 1.0e-9), 0.0)
                    if has_flat_base:
                        v_new[bottom_flat] = verts[bottom_flat]

        # Outer shoulder-rim bump trim (z_rel in [0.68, 0.86]): shave protruding rim bulges (> 1.012*R_body)
        # back onto R_body while keeping the outer rim circular.
        z_rel_sh = (v_new[:, 2] - float(bmin[2])) / dz
        dx_sh = v_new[:, 0] - cx
        dy_sh = v_new[:, 1] - cy
        r_sh = np.hypot(dx_sh, dy_sh)
        rim_bulge = (z_rel_sh >= 0.68) & (z_rel_sh <= 0.86) & (r_sh > 1.012 * r_body)
        if np.any(rim_bulge):
            rb_step = np.where(rim_bulge, 0.88 * (r_body - r_sh), 0.0)
            rb_step = W @ (W @ rb_step)
            rb_step = np.where((z_rel_sh >= 0.66) & (z_rel_sh <= 0.88), np.clip(rb_step, -max_disp, 0.0), 0.0)
            v_new[:, 0] += rb_step * np.where(r_sh > 1.0e-9, dx_sh / np.maximum(r_sh, 1.0e-9), 0.0)
            v_new[:, 1] += rb_step * np.where(r_sh > 1.0e-9, dy_sh / np.maximum(r_sh, 1.0e-9), 0.0)

        # Collar-base ring smoothing (strictly freezes the already-good nozzle tip z_rel >= 0.89):
        # irons out folded/wrinkled triangles around the base of the nozzle collar.
        r_cb = np.hypot(v_new[:, 0] - cx, v_new[:, 1] - cy)
        z_rel_cb = (v_new[:, 2] - float(bmin[2])) / dz
        taper_z_lo = np.clip((z_rel_cb - 0.71) / 0.03, 0.0, 1.0)
        taper_z_hi = np.clip((0.89 - z_rel_cb) / 0.03, 0.0, 1.0)
        taper_r_in = np.clip((r_cb - 0.16 * r_body) / (0.08 * r_body), 0.0, 1.0)
        taper_r_out = np.clip((0.95 * r_body - r_cb) / (0.06 * r_body), 0.0, 1.0)
        cb_w = (0.72 * taper_z_lo * taper_z_hi * taper_r_in * taper_r_out)[:, None]
        if float(cb_w.max()) > 0.05:
            for _ in range(10):
                v_new = v_new + (0.40 * cb_w) * ((W @ v_new) - v_new)
                v_new = v_new + (-0.42 * cb_w) * ((W @ v_new) - v_new)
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
        "top_shoulder_pits_repaired": z_top_repaired,
        "nozzle_collar_flares_trimmed": nozzle_flares_trimmed,
        "body_radial_rmse_before": round(rmse_before, 5),
        "body_radial_rmse_after": round(rmse_after, 5),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def apply_planar_box_symmetry_support(
    mesh: o3d.geometry.TriangleMesh,
    vertex_confidence: np.ndarray | None = None,
    artifact_mask: np.ndarray | None = None,
    structural_mask: np.ndarray | None = None,
    lock_flat_base_mask: np.ndarray | None = None,
    low_conf_threshold: float = 0.56,
    high_conf_threshold: float = 0.62,
    blend_strength: float = 0.40,
    max_disp_frac: float = 0.045,
    post_taubin_iters: int = 10,
    allow_envelope_fallback: bool = False,
    transition_smooth_rings: int = 12,
    max_rough_increase_ratio: float = 1.05,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Use high-confidence symmetric opposite faces of a planar box to repair dented/occluded sides.

    For each low-confidence or artifact vertex on a box wall/lid:
      1. Queries its mirrored counterpart across the modal X-center (left <-> right) and Y-center
         (front <-> back).
      2. ONLY when the mirrored counterpart is high-confidence (``vc >= high_conf_threshold``) and
         clean (not an artifact), smoothly blends the dented/missing vertex toward the mirrored
         surface, strictly locking flat base (``Z = 0``) and straight structural ribs.
      3. Optionally (when ``allow_envelope_fallback=True`` on severely under-observed boxes such as
         a 248-deg missing-orbit gap), gently regularizes unobserved outer walls toward the 6-plane
         modal bounding box envelope so pillowed Poisson extrapolations recover clean planar walls.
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
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "vertices_adjusted": 0}

    out.compute_triangle_normals()
    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    vn_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.divide(v_norms, np.maximum(vn_len, 1.0e-12))

    # Build 1-ring normalized adjacency W
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    vc = (
        np.clip(np.asarray(vertex_confidence, dtype=np.float64), 0.0, 1.0)
        if (vertex_confidence is not None and len(vertex_confidence) == n_v)
        else np.full(n_v, 0.5, dtype=np.float64)
    )
    art_v = (
        np.asarray(artifact_mask, dtype=bool)
        if (artifact_mask is not None and len(artifact_mask) == n_v)
        else np.zeros(n_v, dtype=bool)
    )
    struct_v = (
        np.asarray(structural_mask, dtype=bool)
        if (structural_mask is not None and len(structural_mask) == n_v)
        else np.zeros(n_v, dtype=bool)
    )
    base_m = (
        np.asarray(lock_flat_base_mask, dtype=bool)
        if (lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v)
        else ((verts[:, 2] - float(bmin[2])) <= 0.015 * max(float(ext[2]), 1.0e-6)) & (v_norms[:, 2] < -0.75)
    )
    pinned = base_m | struct_v
    z_rel_b = (verts[:, 2] - float(bmin[2])) / max(float(ext[2]), 1.0e-6)
    # Smoothly taper symmetry displacement to 0 near the bottom rim (Z < 6% H) so the base never flares/pleats
    base_rim_taper = np.clip((z_rel_b - 0.02) / 0.06, 0.0, 1.0)
    rough_v = _compute_local_normal_roughness(W, v_norms)
    rough_before = float(np.mean(rough_v))
    # 8-ring smoothed roughness identifies entire cratered/deformed patches (e.g. rough opposite wall)
    rough_s = rough_v.copy()
    for _ in range(8):
        rough_s = W @ rough_s

    # Robust box center from 2nd/98th percentile (unaffected by single-side craters)
    p_lo = np.percentile(verts, 2.0, axis=0)
    p_hi = np.percentile(verts, 98.0, axis=0)
    cx = 0.5 * float(p_lo[0] + p_hi[0])
    cy = 0.5 * float(p_lo[1] + p_hi[1])

    # Include low-confidence, classified artifacts, AND rough/cratered patches (even if MVS produced noisy points)
    weak_mask = ((vc < float(low_conf_threshold)) | art_v | (rough_s > 0.028)) & (~pinned)
    clean_donor = (vc >= float(high_conf_threshold)) & (~art_v) & (~base_m) & (rough_s < 0.055)

    max_disp = float(max_disp_frac) * diag
    n_rings = max(3, int(transition_smooth_rings))

    def _run_symmetry_pass(cur_blend: float) -> tuple[np.ndarray, np.ndarray, int, int]:
        v_cur = verts.copy()
        sym_adj = np.zeros(n_v, dtype=bool)
        n_sym = 0
        if int(np.sum(weak_mask)) >= 20 and int(np.sum(clean_donor)) >= 100:
            disp_acc = np.zeros((n_v, 3), dtype=np.float64)
            w_acc = np.zeros(n_v, dtype=np.float64)

            for ax_i, c_val, perp_axes in ((0, cx, (1, 2)), (1, cy, (0, 2))):
                # Match opposite faces strictly by 2D in-plane coordinates (y,z) or (x,z) on opposite half-spaces
                # so deep inward craters (up to 16% D) STILL find their clean flat opposite donor!
                for sign_t in (-1.0, 1.0):
                    # Target vertices on side sign_t (facing outward along sign_t * e_{ax_i})
                    t_side = weak_mask & ((verts[:, ax_i] - c_val) * sign_t > 0.18 * float(ext[ax_i])) & (v_norms[:, ax_i] * sign_t > 0.25)
                    # Clean donor vertices on the exact OPPOSITE side (-sign_t)
                    d_side = clean_donor & ((verts[:, ax_i] - c_val) * (-sign_t) > 0.18 * float(ext[ax_i])) & (v_norms[:, ax_i] * (-sign_t) > 0.45)
                    if int(np.sum(t_side)) < 15 or int(np.sum(d_side)) < 40:
                        continue
                    t_idx = np.nonzero(t_side)[0]
                    d_idx = np.nonzero(d_side)[0]
                    d_2d = verts[d_idx][:, list(perp_axes)]
                    t_2d = verts[t_idx][:, list(perp_axes)]
                    d2_dist, nn_2d = cKDTree(d_2d).query(t_2d, k=1, workers=-1)
                    d_matched = d_idx[nn_2d]

                    # Target mirrored coordinate along ax_i from the opposite clean face
                    x_mir = 2.0 * c_val - verts[d_matched, ax_i]
                    ax_err = x_mir - verts[t_idx, ax_i]
                    # Quality gate: opposite donor must be aligned in 2D (<= 5% D), within max_disp*1.5,
                    # AND provably smoother/higher-confidence than the deformed target vertex!
                    donor_cleaner = (rough_s[d_matched] <= rough_s[t_idx] * 0.85 + 0.010) | (
                        (vc[t_idx] < float(low_conf_threshold)) & (vc[d_matched] >= float(high_conf_threshold))
                    )
                    valid_m = (
                        (d2_dist <= 0.05 * diag)
                        & (np.abs(ax_err) >= 0.002 * diag)
                        & (np.abs(ax_err) <= min(0.24 * diag, max_disp * 1.5))
                        & donor_cleaner
                    )
                    if int(np.sum(valid_m)) < 15:
                        continue
                    v_ids = t_idx[valid_m]
                    err_v = ax_err[valid_m]
                    # Strong direct replacement on clearly rougher/cratered opposite regions
                    r_ratio = np.clip((rough_s[v_ids] - rough_s[d_matched[valid_m]]) / np.maximum(rough_s[v_ids], 0.015), 0.55, 1.0)
                    c_boost = np.clip((0.75 - vc[v_ids]) / 0.40, 0.55, 1.0)
                    w_i = cur_blend * base_rim_taper[v_ids] * np.maximum(r_ratio, c_boost)
                    disp_acc[v_ids, ax_i] += w_i * err_v
                    w_acc[v_ids] += w_i

            has_sym = w_acc > 1.0e-6
            if np.any(has_sym):
                step = np.zeros((n_v, 3), dtype=np.float64)
                step[has_sym] = disp_acc[has_sym] / np.maximum(w_acc[has_sym, None], 1.0)
                for _ in range(min(n_rings, 6)):
                    step = W @ step
                step *= base_rim_taper[:, None]
                step[pinned] = 0.0
                sn = np.linalg.norm(step, axis=1, keepdims=True)
                step = step * np.minimum(1.0, max_disp / np.maximum(sn, 1.0e-12))
                v_cur = verts + step
                sym_adj = np.linalg.norm(step, axis=1) > (1.0e-4 * diag)
                n_sym = int(np.sum(sym_adj))

        env_n = 0
        if bool(allow_envelope_fallback):
            axes_5 = [
                np.array([0.0, 0.0, 1.0]),
                np.array([-1.0, 0.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, -1.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            ]
            n_unobs = 0
            for n_ax in axes_5:
                sm = (v_norms @ n_ax) >= 0.72
                if int(np.sum(sm)) >= 30 and float(np.mean(vc[sm] >= 0.55)) < 0.15:
                    n_unobs += 1
            if n_unobs >= 2:
                env_step = np.zeros((n_v, 3), dtype=np.float64)
                for n_ax in axes_5:
                    align = v_norms @ n_ax
                    sm = (align >= 0.72) & (~pinned)
                    if int(np.sum(sm)) < 30 or float(np.mean(vc[sm] >= 0.55)) >= 0.15:
                        continue
                    proj = v_cur[sm] @ n_ax
                    p_env = float(np.percentile(proj, 75.0))
                    err_e = p_env - proj
                    within_e = np.abs(err_e) <= 0.08 * diag
                    ramp = np.clip((align[sm] - 0.72) / 0.24, 0.0, 1.0) ** 2
                    s_idx = np.nonzero(sm)[0]
                    env_step[s_idx] += (np.where(within_e, cur_blend * ramp * err_e, 0.0))[:, None] * n_ax[None, :]
                for _ in range(n_rings):
                    env_step = W @ env_step
                env_step *= base_rim_taper[:, None]
                env_step[pinned] = 0.0
                en = np.linalg.norm(env_step, axis=1, keepdims=True)
                env_step = env_step * np.minimum(1.0, max_disp / np.maximum(en, 1.0e-12))
                v_cur = v_cur + env_step
                e_m = np.linalg.norm(env_step, axis=1) > (1.0e-4 * diag)
                sym_adj |= e_m
                env_n = int(np.sum(e_m))

        if np.any(sym_adj) and int(post_taubin_iters) > 0:
            w_t = (np.where(sym_adj & (~pinned), 0.75, 0.0) * base_rim_taper)[:, None]
            for _ in range(int(post_taubin_iters)):
                v_cur = v_cur + (0.38 * w_t) * ((W @ v_cur) - v_cur)
                v_cur = v_cur + (-0.40 * w_t) * ((W @ v_cur) - v_cur)
                delta = v_cur - verts
                dn = np.linalg.norm(delta, axis=1, keepdims=True)
                v_cur = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
                v_cur[pinned] = verts[pinned]
        return v_cur, sym_adj, n_sym, env_n

    # Auto-damp blend_strength if symmetry transition increases surface roughness/creasing
    v_new = verts.copy()
    total_sym_adj = np.zeros(n_v, dtype=bool)
    n_sym_verts = 0
    env_adj = 0
    used_blend = float(blend_strength)
    rough_after = rough_before
    accepted_sym = False

    for attempt_scale in (1.0, 0.5, 0.25):
        cur_b = float(blend_strength) * attempt_scale
        v_cand, adj_cand, n_s_cand, n_e_cand = _run_symmetry_pass(cur_b)
        if not np.any(adj_cand):
            continue
        ext_cand = v_cand.max(axis=0) - v_cand.min(axis=0)
        bdev_cand = float(np.max(np.abs(ext_cand - ext) / np.maximum(ext, 1.0e-6)) * 100.0)
        if bdev_cand > 4.0:
            continue
        tmp_r = o3d.geometry.TriangleMesh(out)
        tmp_r.vertices = o3d.utility.Vector3dVector(v_cand)
        tmp_r.compute_triangle_normals()
        tmp_r.compute_vertex_normals()
        vn_c = np.asarray(tmp_r.vertex_normals, dtype=np.float64)
        vn_c = np.divide(vn_c, np.maximum(np.linalg.norm(vn_c, axis=1, keepdims=True), 1.0e-12))
        r_cand = float(np.mean(_compute_local_normal_roughness(W, vn_c)))
        if r_cand <= rough_before * float(max_rough_increase_ratio) + 0.005:
            v_new, total_sym_adj, n_sym_verts, env_adj = v_cand, adj_cand, n_s_cand, n_e_cand
            used_blend = cur_b
            rough_after = r_cand
            accepted_sym = True
            break

    if not accepted_sym or not np.any(total_sym_adj):
        return out, {
            "applied": False,
            "reason": "rollback_symmetry_roughness_or_crease_guard",
            "vertices_adjusted": 0,
            "rough_before": round(rough_before, 5),
        }

    ext_after = v_new.max(axis=0) - v_new.min(axis=0)
    bbox_dev_pct = float(np.max(np.abs(ext_after - ext) / np.maximum(ext, 1.0e-6)) * 100.0)

    p95_disp = float(np.percentile(np.linalg.norm(v_new[total_sym_adj] - verts[total_sym_adj], axis=1), 95))
    out.vertices = o3d.utility.Vector3dVector(v_new)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": True,
        "vertices_adjusted": int(np.sum(total_sym_adj)),
        "symmetry_repaired_vertices": n_sym_verts,
        "envelope_regularized_vertices": env_adj,
        "used_blend_strength": round(used_blend, 3),
        "rough_before": round(rough_before, 5),
        "rough_after": round(rough_after, 5),
        "bbox_dev_pct": round(bbox_dev_pct, 3),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def pre_smooth_trim_lumps_and_pits(
    mesh: o3d.geometry.TriangleMesh,
    structural_mask: np.ndarray | None = None,
    lock_flat_base_mask: np.ndarray | None = None,
    envelope_rings: int = 12,
    mad_sigma: float = 1.8,
    min_dev_frac: float = 0.003,
    pull_strength: float = 0.85,
    max_disp_frac: float = 0.025,
    silhouette_trim_enable: bool = True,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Trim protruding surface lumps, fill localized sunken pits, and shave outer silhouette nubs BEFORE smoothing.

    Runs strictly prior to global/flank fairing so protruding bumps and deep specular pits are removed cleanly
    instead of being smeared across adjacent real features (scroll wheel, button seams, flat base).
    """
    from scipy import ndimage, sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 200 or len(tris) < 100:
        return out, {"applied": False, "reason": "mesh_too_small", "vertices_trimmed": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "vertices_trimmed": 0}

    out.compute_triangle_normals()
    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    v_norms = np.divide(v_norms, np.maximum(np.linalg.norm(v_norms, axis=1, keepdims=True), 1.0e-12))

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    W = sparse.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)) @ adj

    base_m = (
        np.asarray(lock_flat_base_mask, dtype=bool)
        if (lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v)
        else ((verts[:, 2] - float(bmin[2])) <= 0.015 * max(float(ext[2]), 1.0e-6)) & (v_norms[:, 2] < -0.75)
    )
    struct_v = (
        np.asarray(structural_mask, dtype=bool)
        if (structural_mask is not None and len(structural_mask) == n_v)
        else np.zeros(n_v, dtype=bool)
    )
    pinned = base_m | struct_v

    # Compute fine (8-ring) envelope for narrow linear-groove detection, and a true physical-scale
    # smooth macro envelope so wide craters (10-15% diag) on dense 90k+ meshes are bridged flush
    # rather than having graph diffusion dip into the crater floor.
    eff_rings = max(4, int(envelope_rings))
    fine_rings = min(8, eff_rings)
    v_env = verts.copy()
    v_env_fine = verts.copy()
    for ring_i in range(eff_rings):
        v_env = W @ v_env
        if ring_i + 1 == fine_rings:
            v_env_fine = v_env.copy()
    n_env = W @ (W @ v_norms)
    n_env = np.divide(n_env, np.maximum(np.linalg.norm(n_env, axis=1, keepdims=True), 1.0e-12))

    # On dense meshes with macro envelope requested (eff_rings >= 24), upgrade v_env to a true
    # physical-radius (0.085*diag) upper-shell smooth dome via coarse voxel-grid MLS so wide
    # MVS craters (e.g. mouse button dimples and glossy rear-shell ripples) are bridged cleanly.
    if n_v >= 15000 and eff_rings >= 24:
        from scipy.spatial import cKDTree as _cKDTree

        upper_m = (~base_m) & (n_env[:, 2] > -0.10)
        if int(np.sum(upper_m)) >= 500:
            vox = max(0.022 * diag, 1.0e-5)
            u_idx = np.nonzero(upper_m)[0]
            u_pts = verts[u_idx]
            u_nrm = n_env[u_idx]
            # Voxel-grid downsample to ~1,500-3,000 coarse anchors
            v_keys = np.floor(u_pts / vox).astype(np.int64)
            # Hash 3D voxel keys into unique bins
            k_min = v_keys.min(axis=0)
            v_rel = v_keys - k_min
            dims = v_rel.max(axis=0) + 1
            flat_k = v_rel[:, 0] * (dims[1] * dims[2]) + v_rel[:, 1] * dims[2] + v_rel[:, 2]
            _, inv_k, counts_k = np.unique(flat_k, return_inverse=True, return_counts=True)
            n_bins = len(counts_k)
            if n_bins >= 8:
                c_pts = np.zeros((n_bins, 3), dtype=np.float64)
                c_nrm = np.zeros((n_bins, 3), dtype=np.float64)
                np.add.at(c_pts, inv_k, u_pts)
                np.add.at(c_nrm, inv_k, u_nrm)
                c_pts /= counts_k[:, None]
                c_nrm = np.divide(c_nrm, np.maximum(np.linalg.norm(c_nrm, axis=1, keepdims=True), 1.0e-12))

                # Smooth coarse anchors iteratively using physical Gaussian weights (sigma = 0.055*diag)
                # with outward-biased P70 elevation preference to bridge inward craters flush with the shell.
                tree_c = _cKDTree(c_pts)
                sigma_p = 0.055 * diag
                k_nbr = min(28, n_bins)
                d_c, idx_c = tree_c.query(c_pts, k=k_nbr)
                # Precompute normal-similarity * Gaussian spatial weights
                n_dot_c = np.einsum("ij,ikj->ik", c_nrm, c_nrm[idx_c])
                w_c = np.exp(-0.5 * (d_c / sigma_p) ** 2) * np.clip(n_dot_c, 0.0, 1.0) ** 2
                w_c_sum = np.maximum(w_c.sum(axis=1, keepdims=True), 1.0e-12)
                w_c_norm = w_c / w_c_sum

                c_smooth = c_pts.copy()
                for _ in range(4):
                    c_avg = np.einsum("ik,ikj->ij", w_c_norm, c_smooth[idx_c])
                    # Outward-biased crater bridging: pull inward pits up toward the local smooth shell
                    s_c = np.einsum("ij,ij->i", c_avg - c_smooth, c_nrm)
                    c_smooth = c_smooth + np.where(s_c[:, None] > 0.0, 0.92, 0.55) * (c_avg - c_smooth)

                # Query smooth physical dome back onto all upper-shell vertices via k=8 Gaussian interpolation
                tree_s = _cKDTree(c_pts)
                d_u, idx_u = tree_s.query(u_pts, k=min(8, n_bins))
                n_dot_u = np.einsum("ij,ikj->ik", u_nrm, c_nrm[idx_u])
                w_u = np.exp(-0.5 * (d_u / (0.040 * diag)) ** 2) * np.clip(n_dot_u, 0.05, 1.0) ** 2
                w_u /= np.maximum(w_u.sum(axis=1, keepdims=True), 1.0e-12)
                v_dome_u = np.einsum("ik,ikj->ij", w_u, c_smooth[idx_u])
                # Project onto local tangent plane of smooth dome along n_env so XY silhouette doesn't shrink
                dome_shift = np.einsum("ij,ij->i", v_dome_u - u_pts, u_nrm)
                v_env[u_idx] = u_pts + dome_shift[:, None] * u_nrm
                # Smooth transition between upper dome and lower skirt
                for _ in range(4):
                    v_env = W @ v_env

    s_dev_fine = np.einsum("ij,ij->i", verts - v_env_fine, n_env)
    diff_env = verts - v_env
    s_dev = np.einsum("ij,ij->i", diff_env, n_env)

    # Detect elongated linear grooves (concave valleys that form long thin lines) vs compact/blobby pits
    linear_groove_m = np.zeros(n_v, dtype=bool)
    if n_v >= 2000 and eff_rings >= 16:
        concave_cand = (~base_m) & (v_norms[:, 2] > 0.15) & (s_dev_fine < -max(0.0012 * diag, 1.5 * float(np.median(np.abs(s_dev_fine[~base_m])))))
        if int(np.sum(concave_cand)) >= 20:
            from scipy.sparse.csgraph import connected_components as _cc_sparse

            cand_idx = np.nonzero(concave_cand)[0]
            sub_adj = W[cand_idx][:, cand_idx]
            n_comp_g, labels_g = _cc_sparse(sub_adj, directed=False)
            for cid in range(n_comp_g):
                c_verts_idx = cand_idx[labels_g == cid]
                if len(c_verts_idx) < 18:
                    continue
                pts_c = verts[c_verts_idx]
                span_c = float(np.linalg.norm(pts_c.max(axis=0) - pts_c.min(axis=0)))
                if span_c < 0.07 * diag:
                    continue
                cov_c = np.cov(pts_c - pts_c.mean(axis=0), rowvar=False)
                ev_c = np.sort(np.linalg.eigvalsh(cov_c))[::-1]
                elong_c = float(ev_c[0]) / max(float(ev_c[1]), 1.0e-12)
                if elong_c >= 3.2:
                    linear_groove_m[c_verts_idx] = True

    # When physical macro dome fairing is active on dense curved shells (eff_rings >= 24),
    # rely on linear_groove_m + base_m rather than broad struct_v (which can falsely pin
    # steep walls of round MVS button craters and glossy rear-shell wrinkles).
    effective_pinned = base_m if (n_v >= 15000 and eff_rings >= 24) else pinned
    free_m = (~effective_pinned) & (~linear_groove_m)
    if not np.any(free_m):
        return out, {"applied": False, "reason": "no_free_vertices", "vertices_trimmed": 0}

    med_s = float(np.median(s_dev[free_m]))
    mad_s = max(1.4826 * float(np.median(np.abs(s_dev[free_m] - med_s))), 1.0e-9)
    thr = max(float(mad_sigma) * mad_s, float(min_dev_frac) * diag)
    is_lump = free_m & ((s_dev - med_s) > thr)
    is_pit = free_m & ((s_dev - med_s) < -thr)
    # On physical macro dome mode, smoothly fair ALL non-groove upper-shell vertices toward the dome
    if n_v >= 15000 and eff_rings >= 24:
        outlier_m = is_lump | is_pit | (free_m & (n_env[:, 2] > 0.15) & (np.abs(s_dev) > 0.0008 * diag))
    else:
        outlier_m = is_lump | is_pit

    v_new = verts.copy()
    max_disp = float(max_disp_frac) * diag
    n_lumps = int(np.sum(is_lump))
    n_pits = int(np.sum(is_pit))

    if np.any(outlier_m):
        # Pull unreasonable lumps and craters/pits strongly onto smooth macro v_env
        step = np.where(outlier_m[:, None], float(pull_strength) * (v_env - verts), 0.0)
        for _ in range(4):
            step = W @ step
        step[effective_pinned | linear_groove_m] = 0.0
        sn = np.linalg.norm(step, axis=1, keepdims=True)
        step = step * np.minimum(1.0, max_disp / np.maximum(sn, 1.0e-12))
        v_new = verts + step

        # Post-trim Taubin fairing on trimmed zones & their smooth collar (strictly protects linear grooves & base)
        polish_w = np.clip(outlier_m.astype(np.float64) + 0.55 * (W @ (W @ outlier_m.astype(np.float64))), 0.0, 1.0)
        polish_w = np.where(effective_pinned | linear_groove_m, 0.0, 0.88 * polish_w)[:, None]
        n_polish = 24 if (n_v >= 20000 and eff_rings >= 24) else (10 if n_v >= 20000 else 6)
        for _ in range(n_polish):
            v_new = v_new + (0.45 * polish_w) * ((W @ v_new) - v_new)
            v_new = v_new + (-0.46 * polish_w) * ((W @ v_new) - v_new)
            delta_p = v_new - verts
            dn_p = np.linalg.norm(delta_p, axis=1, keepdims=True)
            v_new = verts + delta_p * np.minimum(1.0, max_disp / np.maximum(dn_p, 1.0e-12))
            v_new[effective_pinned | linear_groove_m] = verts[effective_pinned | linear_groove_m]

    # Cleanly regularize detected linear grooves into a crisp, uniform recessed crease line
    if np.any(linear_groove_m):
        g_depth = np.clip(s_dev_fine, -0.0085 * diag, -0.0035 * diag)
        g_depth_s = W @ (W @ np.where(linear_groove_m, g_depth, 0.0))
        v_groove_tgt = v_env + g_depth_s[:, None] * n_env
        g_step = np.where(linear_groove_m[:, None], 0.65 * (v_groove_tgt - v_new), 0.0)
        gn = np.linalg.norm(g_step, axis=1, keepdims=True)
        g_step = g_step * np.minimum(1.0, (0.012 * diag) / np.maximum(gn, 1.0e-12))
        v_new = v_new + g_step

    # 360-degree polar XY silhouette nub shave: shaves protruding spikes/lumps around the ENTIRE
    # 360-degree outer outline (both X ends and Y flanks) without touching top-surface details (scroll wheel/buttons).
    n_sil_v = 0
    if bool(silhouette_trim_enable) and n_v >= 500:
        cx_s = 0.5 * float(np.percentile(v_new[:, 0], 2.0) + np.percentile(v_new[:, 0], 98.0))
        cy_s = 0.5 * float(np.percentile(v_new[:, 1], 2.0) + np.percentile(v_new[:, 1], 98.0))
        dx_s = v_new[:, 0] - cx_s
        dy_s = v_new[:, 1] - cy_s
        r_s = np.hypot(dx_s, dy_s)
        ang_s = np.mod(np.degrees(np.arctan2(dy_s, dx_s)), 360.0)
        n_sec = 72
        sec_id = np.clip((ang_s / 360.0 * n_sec).astype(np.int32), 0, n_sec - 1)
        r_env_raw = np.full(n_sec, np.nan, dtype=np.float64)
        for s in range(n_sec):
            ms = (sec_id == s) & (~base_m)
            if int(np.sum(ms)) >= 12:
                # 96th percentile ignores isolated protruding border spikes
                r_env_raw[s] = float(np.percentile(r_s[ms], 96.0))
        val_s = np.isfinite(r_env_raw)
        if int(np.sum(val_s)) >= 12:
            # Circular interpolation + wrap-around median filter across 360 deg
            idx_s = np.arange(n_sec, dtype=np.float64)
            r_interp = np.interp(idx_s, idx_s[val_s], r_env_raw[val_s], period=float(n_sec))
            r_smooth = ndimage.median_filter(r_interp, size=5, mode="wrap")
            r_smooth = ndimage.uniform_filter1d(r_smooth, size=3, mode="wrap")
            ang_f = ang_s / 360.0 * n_sec
            r_lim = np.interp(ang_f, idx_s, r_smooth, period=float(n_sec))
            # Only shave outer-silhouette vertices (lateral normals |n_z| < 0.72) protruding past r_lim
            out_spike = free_m & (np.abs(v_norms[:, 2]) < 0.72) & (r_s > r_lim + 0.004 * diag)
            if np.any(out_spike):
                dr_s = np.where(out_spike, r_lim - r_s, 0.0)
                dr_s = W @ (W @ (0.90 * dr_s))
                dr_s = np.where(free_m & (r_s > 1.0e-6), np.clip(dr_s, -1.5 * max_disp, 0.0), 0.0)
                v_new[:, 0] += dr_s * (dx_s / np.maximum(r_s, 1.0e-9))
                v_new[:, 1] += dr_s * (dy_s / np.maximum(r_s, 1.0e-9))
                n_sil_v = int(np.sum(out_spike))

    v_new[effective_pinned] = verts[effective_pinned]
    disp_all = np.linalg.norm(v_new - verts, axis=1)
    adj_m = disp_all > (1.0e-4 * diag)
    if not np.any(adj_m):
        return out, {"applied": False, "reason": "no_outliers_detected", "vertices_trimmed": 0}

    out.vertices = o3d.utility.Vector3dVector(v_new)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": True,
        "vertices_trimmed": int(np.sum(adj_m)),
        "lumps_trimmed": n_lumps,
        "pits_filled": n_pits,
        "linear_grooves_preserved": int(np.sum(linear_groove_m)),
        "silhouette_nubs_shaved": n_sil_v,
        "p95_disp_frac_diag": round(float(np.percentile(disp_all[adj_m], 95) / diag), 6),
    }


def reconstruct_symmetric_clean_half(
    mesh: o3d.geometry.TriangleMesh,
    symmetry_axis: int = 0,
    min_roughness_ratio: float = 1.12,
    seam_taubin_iters: int = 6,
    max_bbox_dev_pct: float = 4.0,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Exact watertight clean-half mirror reconstruction for symmetric boxes/objects with one degraded half.

    Compares mean local normal roughness on the two half-spaces across the modal symmetry plane
    (``axis = c_mid``). Only when one half is measurably cleaner (``rough_dirty >= min_roughness_ratio * rough_clean``):
      1. Slices every triangle crossing ``axis == c_mid`` exactly onto the symmetry plane.
      2. Keeps only the clean half, mirrors it across ``axis == c_mid`` with reversed winding,
         and welds the shared seam vertices into a closed 2-manifold watertight mesh.
      3. Runs gentle Taubin smoothing strictly on the ``c_mid`` seam band, locks ``z_min == 0.0``,
         and rolls back automatically if watertightness, manifoldness, or bbox deviation fails.
    """
    from scipy import sparse
    from nckh_2.backends.geometry import is_mesh_watertight

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64)
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 200 or len(tris) < 100 or symmetry_axis not in (0, 1):
        return out, {"applied": False, "reason": "mesh_too_small_or_bad_axis"}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    if diag <= 1.0e-6 or float(ext[symmetry_axis]) <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox"}

    out.compute_triangle_normals()
    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    v_norms = np.divide(v_norms, np.maximum(np.linalg.norm(v_norms, axis=1, keepdims=True), 1.0e-12))

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    W = sparse.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)) @ adj
    rough_v = _compute_local_normal_roughness(W, v_norms)

    p_lo = np.percentile(verts[:, symmetry_axis], 2.0)
    p_hi = np.percentile(verts[:, symmetry_axis], 98.0)
    c_mid = 0.5 * float(p_lo + p_hi)

    neg_m = verts[:, symmetry_axis] < (c_mid - 0.05 * float(ext[symmetry_axis]))
    pos_m = verts[:, symmetry_axis] > (c_mid + 0.05 * float(ext[symmetry_axis]))
    if int(np.sum(neg_m)) < 50 or int(np.sum(pos_m)) < 50:
        return out, {"applied": False, "reason": "insufficient_half_vertices"}

    r_neg = float(np.mean(rough_v[neg_m]))
    r_pos = float(np.mean(rough_v[pos_m]))
    keep_sign = 1.0 if r_pos <= r_neg else -1.0
    r_clean = min(r_neg, r_pos)
    r_dirty = max(r_neg, r_pos)
    ratio = r_dirty / max(r_clean, 1.0e-6)
    if ratio < float(min_roughness_ratio):
        return out, {
            "applied": False,
            "reason": f"halves_already_balanced(ratio={ratio:.3f}<{min_roughness_ratio:.2f})",
            "rough_neg": round(r_neg, 5),
            "rough_pos": round(r_pos, 5),
        }

    # Exact plane-clipping of triangles to keep half-space: (v[ax] - c_mid) * keep_sign >= 0
    s_val = (verts[:, symmetry_axis] - c_mid) * keep_sign
    eps = 1.0e-9
    new_verts: list[np.ndarray] = [verts.copy()]
    edge_vert_cache: dict[tuple[int, int], int] = {}
    next_vid = n_v
    extra_v_list: list[np.ndarray] = []

    def _interp_edge(i0: int, i1: int) -> int:
        nonlocal next_vid
        key = (i0, i1) if i0 < i1 else (i1, i0)
        cached = edge_vert_cache.get(key)
        if cached is not None:
            return cached
        s0, s1 = float(s_val[i0]), float(s_val[i1])
        denom = s0 - s1
        t_param = 0.5 if abs(denom) < 1.0e-12 else float(np.clip(s0 / denom, 0.0, 1.0))
        p_new = verts[i0] + t_param * (verts[i1] - verts[i0])
        p_new[symmetry_axis] = c_mid  # exact plane coordinate for lossless seam welding
        vid = next_vid
        next_vid += 1
        extra_v_list.append(p_new)
        edge_vert_cache[key] = vid
        return vid

    kept_tris: list[tuple[int, int, int]] = []
    # Fast vectorized separation: strictly inside vs crossing
    t_s = s_val[tris]
    all_in = (t_s[:, 0] >= -eps) & (t_s[:, 1] >= -eps) & (t_s[:, 2] >= -eps)
    all_out = (t_s[:, 0] < -eps) & (t_s[:, 1] < -eps) & (t_s[:, 2] < -eps)
    in_tris = tris[all_in]
    cross_tris = tris[~(all_in | all_out)]

    for tri in cross_tris:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        sa, sb, sc = float(s_val[a]), float(s_val[b]), float(s_val[c])
        ins = [idx for idx, sv in ((a, sa), (b, sb), (c, sc)) if sv >= -eps]
        if len(ins) == 1:
            # Rotate triangle so v0 is the single inside vertex
            if sa >= -eps:
                v0, v1, v2 = a, b, c
            elif sb >= -eps:
                v0, v1, v2 = b, c, a
            else:
                v0, v1, v2 = c, a, b
            m01 = _interp_edge(v0, v1)
            m02 = _interp_edge(v0, v2)
            kept_tris.append((v0, m01, m02))
        elif len(ins) == 2:
            # Rotate triangle so v2 is the single outside vertex
            if sc < -eps:
                v0, v1, v2 = a, b, c
            elif sa < -eps:
                v0, v1, v2 = b, c, a
            else:
                v0, v1, v2 = c, a, b
            m02 = _interp_edge(v0, v2)
            m12 = _interp_edge(v1, v2)
            kept_tris.append((v0, v1, m12))
            kept_tris.append((v0, m12, m02))

    if extra_v_list:
        v_half = np.vstack([verts, np.asarray(extra_v_list, dtype=np.float64)])
    else:
        v_half = verts.copy()
    t_half = np.vstack([in_tris, np.asarray(kept_tris, dtype=np.int32)]) if kept_tris else in_tris.copy()
    if len(t_half) < 50:
        return out, {"applied": False, "reason": "empty_clean_half"}

    # Compact clean half and build exact mirrored twin
    half_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v_half),
        o3d.utility.Vector3iVector(t_half),
    )
    half_mesh.remove_unreferenced_vertices()
    vh = np.asarray(half_mesh.vertices, dtype=np.float64)
    th = np.asarray(half_mesh.triangles, dtype=np.int32)
    nh = len(vh)

    vm = vh.copy()
    vm[:, symmetry_axis] = 2.0 * c_mid - vm[:, symmetry_axis]
    # Flip triangle winding on mirrored copy so outward normals remain consistent
    tm = th[:, [0, 2, 1]] + nh

    v_full = np.vstack([vh, vm])
    t_full = np.vstack([th, tm])
    sym_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v_full),
        o3d.utility.Vector3iVector(t_full),
    )
    sym_mesh.merge_close_vertices(max(1.0e-7 * diag, 1.0e-9))
    sym_mesh.remove_duplicated_vertices()
    sym_mesh.remove_duplicated_triangles()
    sym_mesh.remove_degenerate_triangles()
    sym_mesh.remove_unreferenced_vertices()

    # Gentle Taubin smoothing strictly on the center seam band (|x - c_mid| < 2.5% diag), locking Z=0 base
    vs = np.asarray(sym_mesh.vertices, dtype=np.float64).copy()
    ts = np.asarray(sym_mesh.triangles, dtype=np.int32)
    if int(seam_taubin_iters) > 0 and len(vs) > 100 and len(ts) > 50:
        e_s = np.vstack([ts[:, [0, 1]], ts[:, [1, 2]], ts[:, [2, 0]]])
        rs = np.concatenate([e_s[:, 0], e_s[:, 1]])
        cs = np.concatenate([e_s[:, 1], e_s[:, 0]])
        as_m = sparse.csr_matrix((np.ones(len(rs), dtype=np.float64), (rs, cs)), shape=(len(vs), len(vs)))
        as_m.sum_duplicates()
        as_m.data[:] = 1.0
        ds_m = np.asarray(as_m.sum(axis=1)).ravel()
        Ws = sparse.diags(np.where(ds_m > 0, 1.0 / np.maximum(ds_m, 1.0), 0.0)) @ as_m
        seam_w = np.clip(1.0 - np.abs(vs[:, symmetry_axis] - c_mid) / (0.025 * diag), 0.0, 1.0)
        z0_pin = (vs[:, 2] - float(vs[:, 2].min())) <= 0.012 * max(float(ext[2]), 1.0e-6)
        seam_w = np.where(z0_pin, 0.0, 0.65 * seam_w)[:, None]
        for _ in range(int(seam_taubin_iters)):
            vs = vs + (0.38 * seam_w) * ((Ws @ vs) - vs)
            vs = vs + (-0.40 * seam_w) * ((Ws @ vs) - vs)
        vs[:, 2] -= float(vs[:, 2].min())
        sym_mesh.vertices = o3d.utility.Vector3dVector(vs)

    sym_mesh.compute_triangle_normals()
    sym_mesh.compute_vertex_normals()

    ext_after = np.asarray(sym_mesh.vertices, dtype=np.float64)
    ext_a = ext_after.max(axis=0) - ext_after.min(axis=0)
    bbox_dev_pct = float(np.max(np.abs(ext_a - ext) / np.maximum(ext, 1.0e-6)) * 100.0)
    wt_ok = bool(is_mesh_watertight(sym_mesh))
    nm_e = len(sym_mesh.get_non_manifold_edges(allow_boundary_edges=False))
    if not wt_ok or nm_e > 0 or bbox_dev_pct > float(max_bbox_dev_pct):
        return out, {
            "applied": False,
            "reason": f"rollback_clean_half_guard(wt={wt_ok},nm={nm_e},bbox_dev={bbox_dev_pct:.2f}%)",
        }

    return sym_mesh, {
        "applied": True,
        "symmetry_axis": int(symmetry_axis),
        "kept_half": "+axis" if keep_sign > 0 else "-axis",
        "c_mid": round(c_mid, 5),
        "rough_clean_half": round(r_clean, 5),
        "rough_dirty_half": round(r_dirty, 5),
        "roughness_ratio": round(ratio, 3),
        "bbox_dev_pct": round(bbox_dev_pct, 3),
        "verts_after": int(len(sym_mesh.vertices)),
        "tris_after": int(len(sym_mesh.triangles)),
    }


def reconstruct_symmetric_clean_half_auto(
    mesh: o3d.geometry.TriangleMesh,
    candidate_axes: tuple[int, ...] = (0, 1),
    min_symmetry_overlap: float = 0.80,
    min_roughness_ratio: float = 1.12,
    seam_taubin_iters: int = 6,
    max_bbox_dev_pct: float = 4.0,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Automatically verify symmetry across candidate axes (X, Y) and apply clean-half mirror reconstruction.

    Supports automatic multi-axis (Quarter-to-Full) reconstruction when BOTH X and Y pass
    geometric mirror overlap verification, while strictly skipping asymmetric shapes.
    """
    from scipy.spatial import cKDTree

    cur = o3d.geometry.TriangleMesh(mesh)
    applied_axes: list[dict[str, Any]] = []
    skipped_axes: list[dict[str, Any]] = []

    for ax in candidate_axes:
        if ax not in (0, 1):
            continue
        v = np.asarray(cur.vertices, dtype=np.float64)
        if len(v) < 200:
            break
        ext = v.max(axis=0) - v.min(axis=0)
        diag = float(np.linalg.norm(ext))
        if diag <= 1.0e-6:
            break
        p_lo, p_hi = float(np.percentile(v[:, ax], 2.0)), float(np.percentile(v[:, ax], 98.0))
        c_mid = 0.5 * (p_lo + p_hi)
        sub_n = min(len(v), 5000)
        v_sub = v[np.linspace(0, len(v) - 1, sub_n, dtype=np.int64)]
        q = v_sub.copy()
        q[:, ax] = 2.0 * c_mid - q[:, ax]
        d, _ = cKDTree(v).query(q, k=1, workers=-1)
        ov = float(np.mean(d <= 0.045 * diag))
        if ov < float(min_symmetry_overlap):
            skipped_axes.append({"axis": int(ax), "reason": f"asymmetric_overlap({ov:.3f}<{min_symmetry_overlap:.2f})"})
            continue

        cur_next, st = reconstruct_symmetric_clean_half(
            cur,
            symmetry_axis=int(ax),
            min_roughness_ratio=float(min_roughness_ratio),
            seam_taubin_iters=int(seam_taubin_iters),
            max_bbox_dev_pct=float(max_bbox_dev_pct),
        )
        if st.get("applied", False):
            cur = cur_next
            st["verified_overlap"] = round(ov, 4)
            applied_axes.append(st)
        else:
            skipped_axes.append({"axis": int(ax), "verified_overlap": round(ov, 4), "reason": st.get("reason", "skipped")})

    return cur, {
        "applied": len(applied_axes) > 0,
        "axes_applied": [int(a["symmetry_axis"]) for a in applied_axes],
        "applied_details": applied_axes,
        "skipped_details": skipped_axes,
    }


def sharpen_planar_intersection_edges(
    mesh: o3d.geometry.TriangleMesh,
    lock_flat_base_mask: np.ndarray | None = None,
    edge_band_frac: float = 0.045,
    pull_strength: float = 0.55,
    max_disp_frac: float = 0.028,
    along_edge_smooth_iters: int = 8,
    max_bbox_dev_pct: float = 2.5,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Straighten ragged/wrinkled outer box edges along the exact intersection lines of adjacent modal box planes.

    Strictly locks ``Z = 0`` flat base, skips non-box shapes, and rolls back automatically if
    bounding-box deviation exceeds ``max_bbox_dev_pct``.
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 150 or len(tris) < 100:
        return out, {"applied": False, "reason": "mesh_too_small", "edges_sharpened": 0}

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "edges_sharpened": 0}

    out.compute_triangle_normals()
    out.compute_vertex_normals()
    vn = np.asarray(out.vertex_normals, dtype=np.float64)
    vn = np.divide(vn, np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1.0e-12))

    base_m = (
        np.asarray(lock_flat_base_mask, dtype=bool)
        if (lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v)
        else ((verts[:, 2] - float(bmin[2])) <= 0.015 * max(float(ext[2]), 1.0e-6)) & (vn[:, 2] < -0.75)
    )

    axes = {
        "top_+Z": (2, 1.0, np.array([0.0, 0.0, 1.0])),
        "left_-X": (0, -1.0, np.array([-1.0, 0.0, 0.0])),
        "right_+X": (0, 1.0, np.array([1.0, 0.0, 0.0])),
        "front_-Y": (1, -1.0, np.array([0.0, -1.0, 0.0])),
        "back_+Y": (1, 1.0, np.array([0.0, 1.0, 0.0])),
    }
    offsets: dict[str, float] = {}
    for s_name, (ax_i, sign_i, n_ax) in axes.items():
        m_s = ((vn @ n_ax) >= 0.78) & (~base_m)
        if int(np.sum(m_s)) < max(30, int(0.015 * n_v)):
            continue
        offsets[s_name] = _estimate_modal_plane_offset(verts[m_s] @ n_ax)

    if len(offsets) < 3:
        return out, {"applied": False, "reason": "insufficient_box_planes", "edges_sharpened": 0}

    # Build 1-ring normalized adjacency W
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    W = sparse.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)) @ adj

    band = float(edge_band_frac) * diag
    max_disp = float(max_disp_frac) * diag
    v_new = verts.copy()
    edge_pairs = [
        ("top_+Z", "left_-X"),
        ("top_+Z", "right_+X"),
        ("top_+Z", "front_-Y"),
        ("top_+Z", "back_+Y"),
        ("left_-X", "front_-Y"),
        ("left_-X", "back_+Y"),
        ("right_+X", "front_-Y"),
        ("right_+X", "back_+Y"),
    ]
    total_edge_m = np.zeros(n_v, dtype=bool)
    n_edges_done = 0

    for p1, p2 in edge_pairs:
        if p1 not in offsets or p2 not in offsets:
            continue
        ax1, s1, n1 = axes[p1]
        ax2, s2, n2 = axes[p2]
        d1 = offsets[p1] - (v_new @ n1)
        d2 = offsets[p2] - (v_new @ n2)
        # Vertices in the outer intersection rim band where both normals have positive support
        in_band = (
            (np.abs(d1) <= band)
            & (np.abs(d2) <= band)
            & ((vn @ (n1 + n2)) > 0.35)
            & (~base_m)
        )
        if int(np.sum(in_band)) < 15:
            continue
        # Smoothly pull protruding/recessed rim jitter toward the exact intersection line (d1=0, d2=0)
        w1 = np.clip(1.0 - np.abs(d1) / band, 0.0, 1.0)
        w2 = np.clip(1.0 - np.abs(d2) / band, 0.0, 1.0)
        w_e = np.where(in_band, float(pull_strength) * (w1 * w2), 0.0)
        step = (w_e * d1)[:, None] * n1[None, :] + (w_e * d2)[:, None] * n2[None, :]
        step = W @ (W @ step)
        step[base_m] = 0.0
        sn = np.linalg.norm(step, axis=1, keepdims=True)
        step = step * np.minimum(1.0, max_disp / np.maximum(sn, 1.0e-12))
        v_new += step
        total_edge_m |= in_band
        n_edges_done += 1

    if n_edges_done == 0 or not np.any(total_edge_m):
        return out, {"applied": False, "reason": "no_rim_edges_adjusted", "edges_sharpened": 0}

    # Gentle Taubin polish strictly on the sharpened edge band to keep creases smooth along each edge
    if int(along_edge_smooth_iters) > 0:
        w_t = np.where(total_edge_m & (~base_m), 0.55, 0.0)[:, None]
        for _ in range(int(along_edge_smooth_iters)):
            v_new = v_new + (0.35 * w_t) * ((W @ v_new) - v_new)
            v_new = v_new + (-0.37 * w_t) * ((W @ v_new) - v_new)
            delta = v_new - verts
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            v_new = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
            v_new[base_m] = verts[base_m]

    ext_a = v_new.max(axis=0) - v_new.min(axis=0)
    bbox_dev = float(np.max(np.abs(ext_a - ext) / np.maximum(ext, 1.0e-6)) * 100.0)
    if bbox_dev > float(max_bbox_dev_pct):
        return out, {"applied": False, "reason": f"rollback_bbox_dev({bbox_dev:.2f}%>{max_bbox_dev_pct:.1f}%)", "edges_sharpened": 0}

    out.vertices = o3d.utility.Vector3dVector(v_new)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": True,
        "edges_sharpened": n_edges_done,
        "vertices_adjusted": int(np.sum(total_edge_m)),
        "bbox_dev_pct": round(bbox_dev, 3),
    }


def _estimate_modal_plane_offset(
    proj: np.ndarray,
    conf: np.ndarray | None = None,
    hi_conf_thr: float = 0.55,
) -> float:
    """Estimate the dominant clean planar wall offset using a 40-bin histogram on high-confidence vertices.

    More robust than a simple median when 40-60% of a box wall is dented or covered by a
    misaligned MVS double-shell plateau.
    """
    vals = np.asarray(proj, dtype=np.float64)
    if len(vals) == 0:
        return 0.0
    if conf is not None and len(conf) == len(vals):
        hi = np.asarray(conf, dtype=np.float64) >= float(hi_conf_thr)
        if int(np.sum(hi)) >= max(25, int(0.15 * len(vals))):
            vals = vals[hi]
    lo, hi_v = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    if hi_v - lo <= 1.0e-6:
        return float(np.median(vals))
    hist, edges = np.histogram(vals, bins=40, range=(lo, hi_v))
    # Smooth 3-bin window to avoid single-bin quantization jitter
    if len(hist) >= 3:
        hist_s = np.convolve(hist.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")
    else:
        hist_s = hist.astype(np.float64)
    best_bin = int(np.argmax(hist_s))
    b_lo, b_hi = float(edges[best_bin]), float(edges[best_bin + 1])
    in_peak = vals[(vals >= b_lo) & (vals <= b_hi)]
    return float(np.median(in_peak)) if len(in_peak) > 0 else float(0.5 * (b_lo + b_hi))


def restore_planar_faces_confidence_aware(
    mesh: o3d.geometry.TriangleMesh,
    vertex_confidence: np.ndarray | None = None,
    feature_map: Any | None = None,
    base_strength: float = 0.65,
    max_planar_dev_frac: float = 0.032,
    max_disp_frac: float = 0.022,
    min_side_support_ratio: float = 0.18,
    normal_align_cos: float = 0.78,
    flat_pin_frac: float = 0.015,
    post_taubin_iters: int = 8,
    lock_flat_base_mask: np.ndarray | None = None,
    artifact_mask: np.ndarray | None = None,
    structural_mask: np.ndarray | None = None,
    artifact_max_dev_frac: float = 0.16,
    artifact_max_disp_frac: float = 0.12,
    artifact_strength: float = 0.90,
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

    # Identify sharp crease/corner vertices & axis-aligned structural details to preserve crisp box edges/ribs
    sharp_v = np.zeros(n_v, dtype=bool)
    if feature_map is not None and len(getattr(feature_map, "sharp_vertex_mask", [])) == n_v:
        sharp_v |= np.asarray(feature_map.sharp_vertex_mask, dtype=bool)
        sharp_v |= np.asarray(feature_map.corner_vertex_mask, dtype=bool)
    if structural_mask is not None and len(structural_mask) == n_v:
        struct_v = np.asarray(structural_mask, dtype=bool)
    else:
        struct_v = sharp_v.copy()
    if artifact_mask is not None and len(artifact_mask) == n_v:
        art_v = np.asarray(artifact_mask, dtype=bool) & (~struct_v)
    else:
        art_v = np.zeros(n_v, dtype=bool)

    max_dev = float(max_planar_dev_frac) * diag
    max_disp = float(max_disp_frac) * diag
    art_max_dev = max(float(artifact_max_dev_frac) * diag, max_dev)
    art_max_disp = max(float(artifact_max_disp_frac) * diag, max_disp)
    inlier_tol = 0.022 * diag

    # Evaluate the 5 upper/lateral principal box directions (+Z, -X, +X, -Y, +Y; -Z is locked base)
    principal_axes = [
        ("top_+Z", np.array([0.0, 0.0, 1.0])),
        ("left_-X", np.array([-1.0, 0.0, 0.0])),
        ("right_+X", np.array([1.0, 0.0, 0.0])),
        ("front_-Y", np.array([0.0, -1.0, 0.0])),
        ("back_+Y", np.array([0.0, 1.0, 0.0])),
    ]

    # Compute smooth alignment weights across all 6 axes so sloped rim/lip vertices never
    # experience a binary jump that creates vertical sawtooth spikes.
    all_6_axes = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)
    all_aligns = v_norms @ all_6_axes.T
    sorted_aligns = np.sort(all_aligns, axis=1)
    second_best_align = sorted_aligns[:, -2]
    # Smoothly damp rim/lip transition vertices where a second axis also has strong alignment
    rim_guard_w = np.clip((0.42 - second_best_align) / 0.16, 0.0, 1.0)

    rough_before = _compute_local_normal_roughness(W, v_norms)

    # 16-ring smoothed macro-normals distinguish genuine box edges from localized steep MVS cliffs/craters
    # inside a flat box face (where high-frequency v_norms tilts 40-85 deg away from n_axis).
    v_norms_macro = v_norms.copy()
    for _ in range(16):
        v_norms_macro = W @ v_norms_macro
    vnm_len = np.linalg.norm(v_norms_macro, axis=1, keepdims=True)
    v_norms_macro = np.divide(v_norms_macro, np.maximum(vnm_len, 1.0e-12))
    macro_all_aligns = v_norms_macro @ all_6_axes.T
    macro_second_align = np.sort(macro_all_aligns, axis=1)[:, -2]
    macro_rim_guard = np.clip((0.52 - macro_second_align) / 0.20, 0.0, 1.0)

    # Pre-estimate modal plane offsets for all 6 box bounds so we can compute exact 3D rim clearances
    modal_offsets: dict[str, float] = {"bottom_-Z": float(-bmin[2])}
    for s_n0, n_ax0 in principal_axes:
        m0 = (v_norms @ n_ax0) >= float(normal_align_cos)
        if has_flat_base:
            m0 &= ~bottom_flat
        if int(np.sum(m0)) >= max(30, int(0.01 * n_v)):
            modal_offsets[s_n0] = _estimate_modal_plane_offset(verts[m0] @ n_ax0, conf=vc[m0], hi_conf_thr=0.55)
        else:
            ax_i0 = int(np.argmax(np.abs(n_ax0)))
            modal_offsets[s_n0] = float(bmax[ax_i0]) if n_ax0[ax_i0] > 0 else float(-bmin[ax_i0])

    perp_map: dict[str, list[tuple[str, np.ndarray]]] = {
        "top_+Z": [("left_-X", np.array([-1.0, 0.0, 0.0])), ("right_+X", np.array([1.0, 0.0, 0.0])), ("front_-Y", np.array([0.0, -1.0, 0.0])), ("back_+Y", np.array([0.0, 1.0, 0.0]))],
        "left_-X": [("top_+Z", np.array([0.0, 0.0, 1.0])), ("bottom_-Z", np.array([0.0, 0.0, -1.0])), ("front_-Y", np.array([0.0, -1.0, 0.0])), ("back_+Y", np.array([0.0, 1.0, 0.0]))],
        "right_+X": [("top_+Z", np.array([0.0, 0.0, 1.0])), ("bottom_-Z", np.array([0.0, 0.0, -1.0])), ("front_-Y", np.array([0.0, -1.0, 0.0])), ("back_+Y", np.array([0.0, 1.0, 0.0]))],
        "front_-Y": [("top_+Z", np.array([0.0, 0.0, 1.0])), ("bottom_-Z", np.array([0.0, 0.0, -1.0])), ("left_-X", np.array([-1.0, 0.0, 0.0])), ("right_+X", np.array([1.0, 0.0, 0.0]))],
        "back_+Y": [("top_+Z", np.array([0.0, 0.0, 1.0])), ("bottom_-Z", np.array([0.0, 0.0, -1.0])), ("left_-X", np.array([-1.0, 0.0, 0.0])), ("right_+X", np.array([1.0, 0.0, 0.0]))],
    }

    v_new = verts.copy()
    total_adj_mask = np.zeros(n_v, dtype=bool)
    total_art_adj_mask = np.zeros(n_v, dtype=bool)
    total_crater_mask = np.zeros(n_v, dtype=bool)
    planes_restored: list[dict[str, Any]] = []

    for s_name, n_axis in principal_axes:
        align = v_norms @ n_axis
        norm_side_m = align >= float(normal_align_cos)
        if has_flat_base:
            norm_side_m &= ~bottom_flat
        n_norm_side = int(np.sum(norm_side_m))
        if n_norm_side < max(40, int(0.015 * n_v)):
            continue

        # Skip sides that lack genuine observed point-cloud anchors (e.g., 248-deg missing orbit gap where
        # smooth Poisson extrapolation only gets ~0.35-0.42 baseline normal confidence) so unobserved walls
        # are never artificially creased onto an unverified plane.
        if vertex_confidence is not None and len(vertex_confidence) == n_v:
            hi_vc_frac_s = float(np.mean(vc[norm_side_m] >= 0.55))
            if hi_vc_frac_s < 0.15:
                continue

        plane_d = modal_offsets[s_name]
        proj_norm = verts[norm_side_m] @ n_axis
        inlier_ratio = float(np.mean(np.abs(plane_d - proj_norm) <= inlier_tol))
        if inlier_ratio < float(min_side_support_ratio):
            continue

        # Compute exact inward clearance from the 4 perpendicular box planes so vertices inside the
        # 2D face interior (including steep 40-85 deg MVS lump walls) are flattened cleanly,
        # while genuine molded recesses and outer box rims/corners are respected.
        clearances = [modal_offsets[p_n] - (verts @ p_ax) for p_n, p_ax in perp_map[s_name]]
        d_perp_min = np.minimum(np.minimum(clearances[0], clearances[1]), np.minimum(clearances[2], clearances[3]))
        spatial_interior_w = np.clip((d_perp_min - 0.018 * diag) / (0.032 * diag), 0.0, 1.0) ** 2
        macro_align = v_norms_macro @ n_axis
        macro_w = (np.clip((macro_align - 0.35) / 0.35, 0.0, 1.0) ** 2) * macro_rim_guard

        all_signed_err = plane_d - (verts @ n_axis)
        interior_cliff_m = (
            (spatial_interior_w > 0.04)
            & (macro_w > 0.06)
            & (~struct_v)
            & (~bottom_flat if has_flat_base else True)
            & (np.abs(all_signed_err) <= art_max_dev)
            & ((vc < 0.78) | art_v)
        )
        side_m = norm_side_m | interior_cliff_m
        side_idx = np.nonzero(side_m)[0]
        signed_err = all_signed_err[side_idx]
        is_cliff_s = interior_cliff_m[side_idx] & (align[side_idx] < float(normal_align_cos))
        is_art_s = (art_v[side_idx] | is_cliff_s) & (~struct_v[side_idx])
        is_str_s = struct_v[side_idx]

        # Smooth quadratic normal weight ramps from 0 at normal_align_cos to 1 on flat face interiors,
        # augmented strictly inside the 2D face interior by spatial_interior_w * macro_w so steep
        # MVS cliff walls collapse smoothly onto the plane without yanking true outer box rims.
        ramp_den = max(0.96 - float(normal_align_cos), 0.08)
        norm_ramp = np.clip((align[side_idx] - float(normal_align_cos)) / ramp_den, 0.0, 1.0) ** 2
        smooth_geom_w = np.maximum(
            norm_ramp * rim_guard_w[side_idx],
            np.where(is_art_s, spatial_interior_w[side_idx] * macro_w[side_idx], 0.0),
        )

        eff_max_dev = np.where(is_art_s, art_max_dev, max_dev)
        within_dev = (np.abs(signed_err) <= eff_max_dev) & (smooth_geom_w > 0.02)
        taper = np.clip(
            1.0 - np.maximum(np.abs(signed_err) - 0.70 * eff_max_dev, 0.0) / np.maximum(0.30 * eff_max_dev, 1.0e-9),
            0.0,
            1.0,
        )
        conf_w = np.clip(1.25 - 0.65 * vc[side_idx], 0.40, 1.15)
        eff_strength = np.where(is_art_s, float(artifact_strength), float(base_strength) * conf_w)
        edge_w = np.where(is_str_s, 0.08, np.where(sharp_v[side_idx] & (~is_art_s), 0.30, 1.0))
        raw_step = np.where(within_dev, eff_strength * smooth_geom_w * edge_w * taper * signed_err, 0.0)

        full_step = np.zeros(n_v, dtype=np.float64)
        full_step[side_idx] = raw_step
        # 4-ring smooth over displacement field guarantees smooth, fold-free transitions with zero spikes
        for _ in range(4):
            full_step = W @ full_step
        active_s = np.zeros(n_v, dtype=bool)
        active_s[side_idx[within_dev]] = True
        collar_s = active_s | ((W @ active_s.astype(np.float64)) > 0.05)
        if has_flat_base:
            collar_s &= ~bottom_flat
        collar_s &= ~struct_v
        per_v_cap = np.where(art_v | interior_cliff_m | collar_s, art_max_disp, max_disp)
        full_step = np.where(collar_s, np.clip(full_step, -per_v_cap, per_v_cap), 0.0)

        v_new += full_step[:, None] * n_axis[None, :]

        # Tangential-only Laplacian relaxation on flattened interior cliffs unfolds bunched triangles
        # strictly in-plane (zero normal drift) while preserving straight ribs and outer edges.
        tang_mask = collar_s & (spatial_interior_w > 0.15) & (art_v | interior_cliff_m)
        if np.any(tang_mask):
            tw_col = (0.45 * spatial_interior_w * tang_mask.astype(np.float64))[:, None]
            for _ in range(6):
                lap_d = (W @ v_new) - v_new
                lap_tang = lap_d - (lap_d @ n_axis)[:, None] * n_axis[None, :]
                v_new = v_new + tw_col * lap_tang

        total_adj_mask |= collar_s
        total_art_adj_mask |= (collar_s & (art_v | interior_cliff_m | (~active_s)))

        rmse_b = float(np.sqrt(np.mean(signed_err[within_dev] ** 2))) if np.any(within_dev) else 0.0
        err_after = plane_d - (v_new[side_idx[within_dev]] @ n_axis)
        rmse_a = float(np.sqrt(np.mean(err_after ** 2))) if np.any(within_dev) else 0.0
        planes_restored.append({
            "side": s_name,
            "vertices": int(np.sum(within_dev)),
            "artifact_vertices_flattened": int(np.sum(within_dev & is_art_s)),
            "inlier_ratio": round(inlier_ratio, 3),
            "plane_offset": round(plane_d, 4),
            "planar_rmse_before": round(rmse_b, 5),
            "planar_rmse_after": round(rmse_a, 5),
        })

    if has_flat_base:
        v_new[bottom_flat] = verts[bottom_flat]

    if not planes_restored:
        return out, {"applied": False, "reason": "no_supported_planar_sides", "vertices_adjusted": 0}

    # Anti-spike fold guard: damp any vertex whose local normal roughness spiked after projection
    tmp_m = o3d.geometry.TriangleMesh(out)
    tmp_m.vertices = o3d.utility.Vector3dVector(v_new)
    tmp_m.compute_triangle_normals()
    tmp_m.compute_vertex_normals()
    rough_mid = _compute_local_normal_roughness(W, np.asarray(tmp_m.vertex_normals, dtype=np.float64))
    spiked = total_adj_mask & (~total_crater_mask) & ((rough_mid - rough_before) > 0.035)
    n_spiked_damped = int(np.sum(spiked))
    if n_spiked_damped > 0:
        # Spread damping 1 ring outward to relax emerging creases cleanly
        sp_w = np.clip(spiked.astype(np.float64) + 0.6 * (W @ spiked.astype(np.float64)), 0.0, 1.0)
        v_new = v_new - (0.75 * sp_w)[:, None] * (v_new - verts)
        if has_flat_base:
            v_new[bottom_flat] = verts[bottom_flat]

        # Volume-preserving Taubin polish on flattened background walls (strictly locking structural ribs & base),
    # followed by tangential rib-aligned smoothing on structural_mask so real ribs/grooves stay crisp.
    if int(post_taubin_iters) > 0 and np.any(total_adj_mask):
        w_t = np.where(
            total_art_adj_mask,
            0.96,
            np.where(total_adj_mask & (~struct_v) & (~sharp_v), 0.82, 0.0),
        )[:, None]
        per_v_cap_col = np.where(art_v | total_art_adj_mask, max(art_max_disp, 0.14 * diag), max_disp)[:, None]
        for _ in range(int(post_taubin_iters)):
            v_new = v_new + (0.42 * w_t) * ((W @ v_new) - v_new)
            v_new = v_new + (-0.43 * w_t) * ((W @ v_new) - v_new)
            delta = v_new - verts
            dn = np.linalg.norm(delta, axis=1, keepdims=True)
            v_new = verts + delta * np.minimum(1.0, per_v_cap_col / np.maximum(dn, 1.0e-12))
            if has_flat_base:
                v_new[bottom_flat] = verts[bottom_flat]

        # Crisp structural rib/groove smoothing: smooth ONLY along the tangent perpendicular to vertex normal
        # so real box ribs and lid grooves straighten without losing cross-section depth.
        rib_m = struct_v & (~bottom_flat if has_flat_base else True)
        if np.any(rib_m):
            rib_w = (0.35 * rib_m.astype(np.float64))[:, None]
            for _ in range(4):
                lap_r = (W @ v_new) - v_new
                lap_r_tang = lap_r - np.einsum("ij,ij->i", lap_r, v_norms)[:, None] * v_norms
                v_new = v_new + rib_w * lap_r_tang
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
        "artifact_vertices_flattened": int(np.sum(total_art_adj_mask)),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
    }


def classify_seam_artifacts_vs_structural_details(
    mesh: o3d.geometry.TriangleMesh,
    vertex_confidence: np.ndarray | None = None,
    feature_map: Any | None = None,
    low_conf_threshold: float = 0.58,
    structural_conf_threshold: float = 0.62,
    roughness_sigma_low_conf: float = 1.0,
    roughness_sigma_chaotic: float = 2.2,
    envelope_rings: int = 8,
    min_groove_span_frac: float = 0.08,
    lock_flat_base_mask: np.ndarray | None = None,
    use_principal_planes: bool = False,
    axis_align_cos: float = 0.85,
    planar_off_frac: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Classify mesh vertices into ``misaligned_seam_artifacts`` (2), ``structural_details`` (1), and ``stable_surface`` (0).

    Separates layered MVS/depth seam scars, peeling crusts, and off-surface ridges from
    genuine structural details (ribs, lid grooves, crisp edges, concentric nozzle steps)
    by combining regional confidence, sharp-chain continuity, 2-ring normal dispersion,
    and deviation from the smooth multi-ring local surface envelope.

    Returns ``(labels, artifact_weight, preserve_weight, report)``.
    """
    from scipy import sparse

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 50 or len(tris) < 30:
        z_i = np.zeros(n_v, dtype=np.int8)
        z_f = np.zeros(n_v, dtype=np.float64)
        return z_i, z_f, np.ones(n_v, dtype=np.float64), {
            "num_vertices": n_v,
            "misaligned_seam_artifacts_count": 0,
            "misaligned_seam_artifacts_pct": 0.0,
            "structural_details_count": 0,
            "structural_details_pct": 0.0,
            "stable_surface_count": n_v,
            "stable_surface_pct": 100.0 if n_v > 0 else 0.0,
        }

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1.0e-6)
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    v_norms = np.asarray(mesh.vertex_normals, dtype=np.float64)
    vn_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.divide(v_norms, np.maximum(vn_len, 1.0e-12))

    # Build 1-ring normalized adjacency W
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

    # 1. Structural details: continuous low-branching sharp chains OR high-confidence sharp features
    groove_mask, groove_edges = _extract_structural_groove_mask(
        verts,
        tris,
        feature_map=feature_map,
        min_span_frac=min_groove_span_frac,
        diag=diag,
    )
    if use_principal_planes and len(groove_edges) > 0:
        # On planar boxes, true ribs/lid seams run straight along principal X/Y/Z axes;
        # meandering/wavy MVS double-shell cliff borders fail axis alignment and must NOT be locked.
        e_vec = verts[groove_edges[:, 1]] - verts[groove_edges[:, 0]]
        e_len = np.linalg.norm(e_vec, axis=1, keepdims=True)
        e_dir = np.divide(e_vec, np.maximum(e_len, 1.0e-12))
        axis_aligned = np.max(np.abs(e_dir), axis=1) >= float(axis_align_cos)
        aligned_edges = groove_edges[axis_aligned]
        groove_mask = np.zeros(n_v, dtype=bool)
        if len(aligned_edges) > 0:
            groove_mask[aligned_edges.ravel()] = True

    sharp_conf_mask = np.zeros(n_v, dtype=bool)
    if feature_map is not None and len(getattr(feature_map, "sharp_vertex_mask", [])) == n_v:
        sharp_v = np.asarray(feature_map.sharp_vertex_mask, dtype=bool)
        corner_v = np.asarray(feature_map.corner_vertex_mask, dtype=bool)
        if use_principal_planes:
            # On planar boxes, only protect high-confidence axis-aligned grooves or outer corners
            sharp_conf_mask = (groove_mask | corner_v) & (vc >= float(structural_conf_threshold))
        else:
            sharp_conf_mask = (sharp_v | corner_v) & (vc >= float(structural_conf_threshold))

    structural_mask = (groove_mask & (vc >= 0.45)) | sharp_conf_mask
    # 1-ring halo around high-confidence structural details gets protective preserve_weight
    structural_halo = (W @ structural_mask.astype(np.float64)) > 0.15

    # 2. Local roughness & multi-ring envelope deviation (peeling/folded seam signatures)
    # Compute background (median, MAD) on non-structural interior vertices so sharp 90-deg edges
    # do not inflate the baseline thresholds.
    bg_mask = ~(structural_mask | structural_halo)
    if int(np.sum(bg_mask)) < 20:
        bg_mask = np.ones(n_v, dtype=bool)

    rough_1 = _compute_local_normal_roughness(W, v_norms)
    rough_2 = W @ rough_1
    med_r = float(np.median(rough_2[bg_mask]))
    mad_r = max(1.4826 * float(np.median(np.abs(rough_2[bg_mask] - med_r))), 1.0e-5)

    v_env = verts.copy()
    for _ in range(max(2, int(envelope_rings))):
        v_env = W @ v_env
    v_norms_s = W @ (W @ v_norms)
    vns_len = np.linalg.norm(v_norms_s, axis=1, keepdims=True)
    v_norms_s = np.divide(v_norms_s, np.maximum(vns_len, 1.0e-12))

    env_dev = np.abs(np.einsum("ij,ij->i", v_env - verts, v_norms_s))
    med_e = float(np.median(env_dev[bg_mask]))
    mad_e = max(1.4826 * float(np.median(np.abs(env_dev[bg_mask] - med_e))), 1.0e-6)

    low_conf = vc < float(low_conf_threshold)
    r_thr_low = med_r + float(roughness_sigma_low_conf) * mad_r
    r_thr_chaotic = med_r + float(roughness_sigma_chaotic) * mad_r
    e_thr_low = med_e + 1.2 * mad_e
    e_thr_chaotic = med_e + 2.4 * mad_e

    # Misaligned seam artifacts: low-confidence bumpy/peeling patches OR severely chaotic off-envelope scars
    art_low_conf = low_conf & ((rough_2 > r_thr_low) | (env_dev > e_thr_low))
    art_chaotic = (rough_2 > r_thr_chaotic) & (env_dev > e_thr_chaotic) & (vc < 0.80)
    artifact_mask = (art_low_conf | art_chaotic) & (~structural_mask)

    # On planar boxes, also detect entire off-plane MVS double-shell / dented plateaus (not just their 2-tri rim)
    planar_off_score = np.zeros(n_v, dtype=np.float64)
    if use_principal_planes:
        p_axes = [
            np.array([0.0, 0.0, 1.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ]
        off_thr = float(planar_off_frac) * diag
        for n_ax in p_axes:
            sm = (v_norms @ n_ax) >= 0.72
            if int(np.sum(sm)) < max(40, int(0.015 * n_v)):
                continue
            proj = verts[sm] @ n_ax
            p_d = _estimate_modal_plane_offset(proj, conf=vc[sm], hi_conf_thr=0.55)
            dev_p = np.abs(p_d - proj)
            s_idx = np.nonzero(sm)[0]
            # Off-plane double-shell/dent plateau (low confidence OR large >2.5% diag step off modal wall)
            is_plateau = (dev_p > off_thr) & ((vc[s_idx] < 0.72) | (dev_p > 0.025 * diag))
            # Never misclassify straight axis-aligned structural ribs/grooves
            is_plateau &= ~structural_mask[s_idx]
            artifact_mask[s_idx[is_plateau]] = True
            planar_off_score[s_idx[is_plateau]] = np.clip(dev_p[is_plateau] / max(3.0 * off_thr, 1.0e-6), 0.35, 1.0)

    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        base_m = np.asarray(lock_flat_base_mask, dtype=bool)
        artifact_mask &= ~base_m
        structural_mask &= ~base_m
    else:
        base_m = np.zeros(n_v, dtype=bool)

    # Continuous weights in [0, 1]
    score_r = np.clip((rough_2 - r_thr_low) / max(3.0 * mad_r, 1.0e-5), 0.0, 1.0)
    score_e = np.clip((env_dev - e_thr_low) / max(3.0 * mad_e, 1.0e-5), 0.0, 1.0)
    conf_boost = np.clip((0.75 - vc) / 0.55, 0.25, 1.0)
    raw_art_w = np.where(
        artifact_mask,
        np.maximum(np.maximum(score_r, score_e) * conf_boost, planar_off_score),
        0.0,
    )
    # Feather 1 ring outward for smooth blending, then strictly zero structural & locked base
    artifact_weight = np.maximum(raw_art_w, 0.45 * (W @ raw_art_w))
    artifact_weight = np.where(structural_halo, artifact_weight * 0.25, artifact_weight)
    artifact_weight = np.where(structural_mask | base_m, 0.0, np.clip(artifact_weight, 0.0, 1.0))

    preserve_weight = np.where(
        structural_mask | base_m,
        1.0,
        np.where(structural_halo, 0.85, np.clip(1.0 - artifact_weight, 0.0, 1.0)),
    )

    labels = np.zeros(n_v, dtype=np.int8)  # 0 = stable_surface
    labels[structural_mask] = 1            # 1 = structural_details
    labels[artifact_weight > 0.08] = 2     # 2 = misaligned_seam_artifacts

    n_art = int(np.sum(labels == 2))
    n_str = int(np.sum(labels == 1))
    n_stb = int(np.sum(labels == 0))

    # 6-side breakdown of artifact vs structural ratios
    side_axes = [
        ("top_+Z", np.array([0.0, 0.0, 1.0])),
        ("bottom_-Z", np.array([0.0, 0.0, -1.0])),
        ("left_-X", np.array([-1.0, 0.0, 0.0])),
        ("right_+X", np.array([1.0, 0.0, 0.0])),
        ("front_-Y", np.array([0.0, -1.0, 0.0])),
        ("back_+Y", np.array([0.0, 1.0, 0.0])),
    ]
    ax_mat = np.asarray([a for _, a in side_axes], dtype=np.float64)
    side_idx = np.argmax(v_norms @ ax_mat.T, axis=1)
    sides_breakdown: dict[str, dict[str, Any]] = {}
    for si, (sname, _) in enumerate(side_axes):
        sm = side_idx == si
        cnt = int(np.sum(sm))
        if cnt == 0:
            continue
        sides_breakdown[sname] = {
            "vertices": cnt,
            "artifact_pct": round(100.0 * float(np.mean(labels[sm] == 2)), 2),
            "structural_pct": round(100.0 * float(np.mean(labels[sm] == 1)), 2),
            "stable_pct": round(100.0 * float(np.mean(labels[sm] == 0)), 2),
        }

    report = {
        "num_vertices": n_v,
        "misaligned_seam_artifacts_count": n_art,
        "misaligned_seam_artifacts_pct": round(100.0 * n_art / max(n_v, 1), 2),
        "structural_details_count": n_str,
        "structural_details_pct": round(100.0 * n_str / max(n_v, 1), 2),
        "stable_surface_count": n_stb,
        "stable_surface_pct": round(100.0 * n_stb / max(n_v, 1), 2),
        "sides": sides_breakdown,
    }
    return labels, artifact_weight, preserve_weight, report


def suppress_misaligned_seam_artifacts(
    mesh: o3d.geometry.TriangleMesh,
    vertex_confidence: np.ndarray | None = None,
    feature_map: Any | None = None,
    low_conf_threshold: float = 0.58,
    structural_conf_threshold: float = 0.62,
    envelope_rings: int = 10,
    envelope_pull: float = 0.72,
    taubin_iters: int = 14,
    max_disp_frac: float = 0.028,
    min_groove_span_frac: float = 0.08,
    lock_flat_base_mask: np.ndarray | None = None,
    use_principal_planes: bool = False,
    axis_align_cos: float = 0.85,
    planar_off_frac: float = 0.015,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Selectively suppress misaligned MVS/depth seam scars while strictly preserving structural details.

    Only vertices classified as ``misaligned_seam_artifacts`` (label == 2, ``artifact_weight > 0``)
    are pulled toward the smooth local envelope and faired with volume-preserving Taubin steps.
    Vertices classified as ``structural_details`` (label == 1) and locked flat-base vertices
    receive zero displacement (``preserve_weight == 1.0``).
    """
    from scipy import sparse

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    tris = np.asarray(out.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v < 100 or len(tris) < 50:
        return out, {"applied": False, "reason": "mesh_too_small"}

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1.0e-6)
    labels, art_w, pres_w, cls_report = classify_seam_artifacts_vs_structural_details(
        out,
        vertex_confidence=vertex_confidence,
        feature_map=feature_map,
        low_conf_threshold=low_conf_threshold,
        structural_conf_threshold=structural_conf_threshold,
        envelope_rings=envelope_rings,
        min_groove_span_frac=min_groove_span_frac,
        lock_flat_base_mask=lock_flat_base_mask,
        use_principal_planes=use_principal_planes,
        axis_align_cos=axis_align_cos,
        planar_off_frac=planar_off_frac,
    )

    art_mask = art_w > 0.05
    n_art = int(np.sum(art_mask))
    if n_art < 10:
        return out, {
            "applied": False,
            "reason": "no_significant_seam_artifacts",
            "classification": cls_report,
        }

    # Build 1-ring normalized adjacency W
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj

    out.compute_triangle_normals()
    out.compute_vertex_normals()
    v_norms = np.asarray(out.vertex_normals, dtype=np.float64)
    rough_before = _compute_local_normal_roughness(W, v_norms)

    # Multi-ring smooth local surface envelope
    v_env = verts.copy()
    for _ in range(max(2, int(envelope_rings))):
        v_env = W @ v_env
    v_norms_s = W @ (W @ v_norms)
    vns_len = np.linalg.norm(v_norms_s, axis=1, keepdims=True)
    v_norms_s = np.divide(v_norms_s, np.maximum(vns_len, 1.0e-12))

    env_signed = np.einsum("ij,ij->i", v_env - verts, v_norms_s)
    env_dev_before = float(np.mean(np.abs(env_signed[art_mask])))

    max_disp = float(max_disp_frac) * diag
    pinned = (labels == 1) | (pres_w >= 0.99)
    if lock_flat_base_mask is not None and len(lock_flat_base_mask) == n_v:
        pinned |= np.asarray(lock_flat_base_mask, dtype=bool)

    v_cur = verts.copy()
    # Stage 1: Envelope pull strictly on misaligned seam artifacts
    pull = float(np.clip(envelope_pull, 0.0, 0.90))
    if pull > 0.0:
        step = pull * art_w * env_signed
        step = 0.60 * step + 0.40 * (W @ step)
        step = np.where(~pinned, np.clip(step, -max_disp, max_disp), 0.0)
        v_cur = v_cur + step[:, None] * v_norms_s
        v_cur[pinned] = verts[pinned]

    # Stage 2: Selective volume-preserving Taubin fairing strictly on artifact_weight
    lam, mu = 0.45, -0.47
    w_eff = np.where(pinned, 0.0, art_w)[:, None]
    for _ in range(max(1, int(taubin_iters))):
        v_cur = v_cur + (lam * w_eff) * ((W @ v_cur) - v_cur)
        v_cur = v_cur + (mu * w_eff) * ((W @ v_cur) - v_cur)
        delta = v_cur - verts
        dn = np.linalg.norm(delta, axis=1, keepdims=True)
        v_cur = verts + delta * np.minimum(1.0, max_disp / np.maximum(dn, 1.0e-12))
        v_cur[pinned] = verts[pinned]

    out.vertices = o3d.utility.Vector3dVector(v_cur)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    rough_after = _compute_local_normal_roughness(W, np.asarray(out.vertex_normals, dtype=np.float64))

    v_env_a = v_cur.copy()
    for _ in range(max(2, int(envelope_rings))):
        v_env_a = W @ v_env_a
    env_dev_after = float(np.mean(np.abs(np.einsum("ij,ij->i", v_env_a - v_cur, v_norms_s)[art_mask])))

    p95_disp = float(np.percentile(np.linalg.norm(v_cur[art_mask] - verts[art_mask], axis=1), 95))
    str_mask = labels == 1
    str_max_disp = float(np.max(np.linalg.norm(v_cur[str_mask] - verts[str_mask], axis=1))) if np.any(str_mask) else 0.0

    return out, {
        "applied": True,
        "classification": cls_report,
        "artifact_vertices_processed": n_art,
        "artifact_roughness_before": round(float(np.mean(rough_before[art_mask])), 5),
        "artifact_roughness_after": round(float(np.mean(rough_after[art_mask])), 5),
        "artifact_env_dev_before": round(env_dev_before, 6),
        "artifact_env_dev_after": round(env_dev_after, 6),
        "p95_disp": round(p95_disp, 6),
        "p95_disp_frac_diag": round(p95_disp / diag, 6),
        "structural_max_disp_frac_diag": round(str_max_disp / diag, 6),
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
