"""Feature-aware geometry extraction for 3D triangle meshes (Planes, Sharp Edges, Corners).

Provides deterministic, CPU-friendly, scale-normalized geometric feature extraction without
mutating or forcing geometry:
  A. Plane Detection: face-normal region growing + SVD plane fitting + coplanar merging,
     strictly rejecting curved surfaces (spheres, cylinder barrels) via planarity & residual gates.
  B. Sharp Edge Detection: adjacent-face dihedral angle & open-boundary edge classification.
  C. Corner & Intersection Detection: plane-plane intersection lines, multi-plane corners,
     high-valence sharp-edge corners, and non-destructive right-angle pair reporting.
  D. Feature Preservation Evaluation: plane preservation error, sharp-edge preservation error,
     and feature preservation ratio for before/after refinement auditing.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import open3d as o3d
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclasses.dataclass
class DetectedPlane:
    """Single verified planar region on a triangle mesh."""

    plane_id: int
    normal: tuple[float, float, float]       # unit normal (nx, ny, nz)
    d: float                                 # plane equation: n . x + d = 0
    centroid: tuple[float, float, float]
    area: float
    area_ratio: float
    num_triangles: int
    rms_residual: float
    confidence: float                        # [0, 1] quality score from residual, normal coherence & flatness
    is_architectural: bool                   # large-scale vertical/horizontal plane (wall/floor/ceiling)
    triangle_indices: np.ndarray = dataclasses.field(repr=False)
    vertex_indices: np.ndarray = dataclasses.field(repr=False)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "plane_id": int(self.plane_id),
            "normal": [round(float(v), 5) for v in self.normal],
            "d": round(float(self.d), 6),
            "centroid": [round(float(v), 5) for v in self.centroid],
            "area": round(float(self.area), 6),
            "area_ratio": round(float(self.area_ratio), 4),
            "num_triangles": int(self.num_triangles),
            "rms_residual": round(float(self.rms_residual), 6),
            "confidence": round(float(self.confidence), 4),
            "is_architectural": bool(self.is_architectural),
        }


@dataclasses.dataclass
class PlaneIntersectionInfo:
    """Pairwise intersection between two confident detected planes touching on the mesh."""

    plane_a: int
    plane_b: int
    dihedral_deg: float
    right_angle_error_deg: float
    is_near_right_angle: bool
    shared_vertex_count: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class MeshFeatureMap:
    """Unified geometric feature map extracted from a triangle mesh."""

    bbox_diag: float
    planes: list[DetectedPlane]
    sharp_edges: np.ndarray                  # (E_s, 2) int32 manifold feature edges (filtered by continuity/len)
    boundary_edges: np.ndarray               # (E_b, 2) int32 open boundary edges (1 incident face)
    non_manifold_edges: np.ndarray           # (E_nm, 2) int32 non-manifold edges (>= 3 incident faces)
    sharp_edge_angles_deg: np.ndarray        # (E_s,) float64 dihedral angles
    sharp_vertex_mask: np.ndarray            # (V,) bool: vertices on sharp or boundary edges
    corner_vertex_mask: np.ndarray           # (V,) bool: corners & multi-plane intersections
    intersection_vertex_mask: np.ndarray     # (V,) bool: vertices shared by >= 2 distinct planes
    planar_vertex_mask: np.ndarray           # (V,) bool: vertices belonging to large planar regions
    vertex_plane_id: np.ndarray              # (V,) int32: dominant plane_id or -1
    plane_intersections: list[PlaneIntersectionInfo]
    sharp_edge_angle_thr_deg: float

    def to_summary_dict(self) -> dict[str, Any]:
        n_v = len(self.sharp_vertex_mask)
        n_arch = sum(1 for p in self.planes if p.is_architectural)
        n_right = sum(1 for pi in self.plane_intersections if pi.is_near_right_angle)
        mean_conf = float(np.mean([p.confidence for p in self.planes])) if self.planes else 0.0
        return {
            "bbox_diag": round(float(self.bbox_diag), 5),
            "num_planes": len(self.planes),
            "num_architectural_planes": n_arch,
            "mean_plane_confidence": round(mean_conf, 4),
            "planar_area_ratio": round(float(sum(p.area_ratio for p in self.planes)), 4),
            "num_manifold_feature_edges": int(len(self.sharp_edges)),
            "num_sharp_edges": int(len(self.sharp_edges)),
            "num_boundary_edges": int(len(self.boundary_edges)),
            "num_non_manifold_edges": int(len(self.non_manifold_edges)),
            "num_sharp_vertices": int(np.sum(self.sharp_vertex_mask)),
            "num_corner_vertices": int(np.sum(self.corner_vertex_mask)),
            "num_intersection_vertices": int(np.sum(self.intersection_vertex_mask)),
            "num_planar_vertices": int(np.sum(self.planar_vertex_mask)),
            "planar_vertex_ratio": round(float(np.sum(self.planar_vertex_mask)) / max(n_v, 1), 4),
            "num_plane_intersections": len(self.plane_intersections),
            "num_near_right_angle_intersections": n_right,
            "sharp_edge_angle_thr_deg": float(self.sharp_edge_angle_thr_deg),
            "planes": [p.to_summary_dict() for p in self.planes[:16]],
            "intersections": [pi.to_dict() for pi in self.plane_intersections[:24]],
        }


def _compute_tri_geometry(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (centroids (F,3), areas (F,), unit_normals (F,3)) in vectorized NumPy."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    normals = cross / np.maximum(dbl_area[:, None], 1.0e-12)
    return centroids, areas, normals


def _build_edge_face_pairs(
    tris: np.ndarray,
    n_verts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build undirected edge adjacency separating manifold, boundary, and non-manifold edges.

    Returns:
        ``(adj_f1, adj_f2, adj_edges, boundary_edges, non_manifold_edges)``.
    """
    n_t = len(tris)
    if n_t == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_e = np.empty((0, 2), dtype=np.int32)
        return empty_i, empty_i, empty_e, empty_e, empty_e

    e0 = np.sort(tris[:, [0, 1]], axis=1)
    e1 = np.sort(tris[:, [1, 2]], axis=1)
    e2 = np.sort(tris[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2]).astype(np.int32)
    face_ids = np.tile(np.arange(n_t, dtype=np.int32), 3)

    stride = int(n_verts) + 1
    keys = edges[:, 0].astype(np.int64) * stride + edges[:, 1].astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    edges_s = edges[order]
    fids_s = face_ids[order]

    # Run-length encode sorted edge keys
    change = np.empty(len(keys_s) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = keys_s[1:] != keys_s[:-1]
    starts = np.nonzero(change[:-1])[0]
    counts = np.diff(np.nonzero(change)[0])

    # Boundary edges: count == 1
    bnd_starts = starts[counts == 1]
    boundary_edges = edges_s[bnd_starts] if len(bnd_starts) > 0 else np.empty((0, 2), dtype=np.int32)

    # Non-manifold edges: count >= 3
    nm_starts = starts[counts >= 3]
    non_manifold_edges = edges_s[nm_starts] if len(nm_starts) > 0 else np.empty((0, 2), dtype=np.int32)

    # Interior manifold edges: count == 2
    int_starts = starts[counts == 2]
    if len(int_starts) > 0:
        adj_f1 = fids_s[int_starts]
        adj_f2 = fids_s[int_starts + 1]
        adj_edges = edges_s[int_starts]
    else:
        adj_f1 = np.empty(0, dtype=np.int32)
        adj_f2 = np.empty(0, dtype=np.int32)
        adj_edges = np.empty((0, 2), dtype=np.int32)

    return adj_f1, adj_f2, adj_edges, boundary_edges, non_manifold_edges


def detect_sharp_edges(
    mesh: o3d.geometry.TriangleMesh,
    angle_threshold_deg: float = 30.0,
    min_edge_len_frac: float = 0.002,
    min_chain_edges: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect manifold feature edges combining dihedral angle, edge length, and chain continuity.

    Explicitly separates manifold feature edges, open boundary edges, and non-manifold edges.
    Rejects isolated noisy micro-edges whose chain has fewer than ``min_chain_edges`` edges
    (unless the edge itself is macroscopically long >= 3% of bbox_diag).

    Returns:
        ``(manifold_feature_edges, boundary_edges, non_manifold_edges, sharp_angles_deg)``.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    if len(verts) == 0 or len(tris) == 0:
        empty_e = np.empty((0, 2), dtype=np.int32)
        return empty_e, empty_e, empty_e, np.empty(0, dtype=np.float64)

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1.0e-6)
    _, areas, f_norms = _compute_tri_geometry(verts, tris)
    adj_f1, adj_f2, adj_edges, boundary_edges, non_manifold_edges = _build_edge_face_pairs(tris, len(verts))
    if len(adj_f1) == 0:
        return np.empty((0, 2), dtype=np.int32), boundary_edges, non_manifold_edges, np.empty(0, dtype=np.float64)

    valid_f = (areas[adj_f1] > 1.0e-12) & (areas[adj_f2] > 1.0e-12)
    dots = np.clip(np.einsum("ij,ij->i", f_norms[adj_f1], f_norms[adj_f2]), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    edge_lens = np.linalg.norm(verts[adj_edges[:, 1]] - verts[adj_edges[:, 0]], axis=1)
    min_len = float(min_edge_len_frac) * diag
    sharp_mask = valid_f & (angles_deg >= float(angle_threshold_deg)) & (edge_lens >= min_len)

    cand_edges = adj_edges[sharp_mask]
    cand_angles = angles_deg[sharp_mask]
    cand_lens = edge_lens[sharp_mask]
    if len(cand_edges) == 0 or int(min_chain_edges) <= 1:
        return cand_edges, boundary_edges, non_manifold_edges, cand_angles

    # Continuity filter: keep sharp edges belonging to connected chains of >= min_chain_edges
    # OR macroscopically long single edges (>= 0.03 * diag, e.g. coarse cube edges)
    n_v = len(verts)
    rows = np.concatenate([cand_edges[:, 0], cand_edges[:, 1]])
    cols = np.concatenate([cand_edges[:, 1], cand_edges[:, 0]])
    e_graph = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    _, v_comp = connected_components(e_graph, directed=False)
    e_comp = v_comp[cand_edges[:, 0]]
    comp_counts = np.bincount(e_comp)
    keep = (comp_counts[e_comp] >= int(min_chain_edges)) | (cand_lens >= 0.03 * diag)

    return cand_edges[keep], boundary_edges, non_manifold_edges, cand_angles[keep]


def detect_mesh_planes(
    mesh: o3d.geometry.TriangleMesh,
    normal_angle_deg: float = 12.0,
    dist_tol_frac: float = 0.008,
    min_area_ratio: float = 0.02,
    min_triangles: int = 8,
    merge_angle_deg: float = 10.0,
    merge_dist_frac: float = 0.012,
    max_planes: int = 32,
) -> list[DetectedPlane]:
    """Detect genuine planar face regions without flattening curved surfaces.

    Algorithm:
      1. Build face-adjacency graph keeping only edges whose adjacent face normals agree
         within ``normal_angle_deg`` (breaks cleanly across creases and curved-to-flat rims).
      2. Extract connected components of near-parallel faces.
      3. For each candidate component meeting ``min_triangles`` and ``min_area_ratio``,
         fit an area-weighted SVD plane and enforce BOTH:
           - RMS vertex-to-plane residual <= ``dist_tol_frac * diag``
           - 95th-percentile face normal deviation from plane normal <= ``max(normal_angle_deg, 14 deg)``
         (This strictly rejects smooth curved patches like spheres and cylinder barrels,
         where normals drift continuously across the connected component!)
      4. Merge coplanar regions with matching normal & plane offset ``d`` (within
         ``merge_angle_deg`` and ``merge_dist_frac * diag``).
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    n_v, n_t = len(verts), len(tris)
    if n_v < 4 or n_t < max(2, int(min_triangles)):
        return []

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1.0e-6)
    centroids, areas, f_norms = _compute_tri_geometry(verts, tris)
    total_area = max(float(np.sum(areas)), 1.0e-12)
    dist_tol = float(dist_tol_frac) * diag
    merge_dist_tol = float(merge_dist_frac) * diag
    cos_adj_thr = math.cos(math.radians(float(normal_angle_deg)))
    cos_plane_thr = math.cos(math.radians(max(float(normal_angle_deg) * 1.25, 14.0)))
    cos_merge_thr = math.cos(math.radians(float(merge_angle_deg)))

    adj_f1, adj_f2, _, _, _ = _build_edge_face_pairs(tris, n_v)
    if len(adj_f1) == 0:
        return []

    dots = np.einsum("ij,ij->i", f_norms[adj_f1], f_norms[adj_f2])
    smooth_e = (dots >= cos_adj_thr) & (areas[adj_f1] > 1.0e-12) & (areas[adj_f2] > 1.0e-12)
    sf1 = adj_f1[smooth_e]
    sf2 = adj_f2[smooth_e]

    rows = np.concatenate([sf1, sf2])
    cols = np.concatenate([sf2, sf1])
    f_graph = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_t, n_t),
    )
    n_comp, comp_labels = connected_components(f_graph, directed=False)

    # Collect verified planar candidate patches
    raw_planes: list[dict[str, Any]] = []
    for cid in range(n_comp):
        f_idx = np.nonzero(comp_labels == cid)[0]
        if len(f_idx) < int(min_triangles):
            continue
        c_area = float(np.sum(areas[f_idx]))
        if (c_area / total_area) < float(min_area_ratio):
            continue

        v_idx = np.unique(tris[f_idx].ravel())
        p_v = verts[v_idx]
        # Area-weighted plane centroid and normal via SVD on face centroids + vertices
        w_f = areas[f_idx]
        c_mean = np.average(centroids[f_idx], axis=0, weights=w_f)
        # Fit plane normal from vertices centered at c_mean
        p_rel = p_v - c_mean[None, :]
        cov = (p_rel.T @ p_rel) / max(float(len(p_v)), 1.0)
        eigvals, eigvecs = np.linalg.eigh(cov)
        n_fit = eigvecs[:, 0]
        n_fit /= max(float(np.linalg.norm(n_fit)), 1.0e-12)

        # Orient plane normal to match area-weighted face normal mean
        mean_fn = np.average(f_norms[f_idx], axis=0, weights=w_f)
        if float(np.dot(n_fit, mean_fn)) < 0.0:
            n_fit = -n_fit
        d_fit = -float(np.dot(n_fit, c_mean))

        # Gate 1: Vertex-to-plane RMS & P95 distance must stay strictly within dist_tol
        signed_dist = p_v @ n_fit + d_fit
        rms_res = float(np.sqrt(np.mean(signed_dist ** 2)))
        p95_res = float(np.percentile(np.abs(signed_dist), 95.0))
        if rms_res > dist_tol or p95_res > 2.2 * dist_tol:
            continue

        # Gate 2: Face normals across the entire region must stay aligned with plane normal
        # (rejects spheres, cylinder barrels, and gently curved ergonomic domes)
        f_dots = f_norms[f_idx] @ n_fit
        if float(np.percentile(f_dots, 5.0)) < cos_plane_thr:
            continue

        # Gate 3: Flatness eigenvalue ratio (plane thickness << plane span)
        flat_ratio = float(eigvals[0] / eigvals[1]) if eigvals[1] > 1.0e-12 else 0.0
        if flat_ratio > 0.015:
            continue

        # Gate 4: Minimum area relative to bounding-box scale (diag^2)
        if c_area < 0.002 * (diag * diag):
            continue

        # Plane detection confidence score in [0, 1]
        res_score = max(0.0, 1.0 - (rms_res / max(dist_tol, 1.0e-9)))
        norm_score = float(np.clip(np.mean(f_dots), 0.0, 1.0))
        flat_score = max(0.0, 1.0 - (flat_ratio / 0.015))
        conf = float(np.clip(0.45 * res_score + 0.35 * norm_score + 0.20 * flat_score, 0.0, 1.0))

        raw_planes.append({
            "normal": n_fit,
            "d": d_fit,
            "centroid": c_mean,
            "area": c_area,
            "f_idx": f_idx,
            "v_idx": v_idx,
            "rms": rms_res,
            "confidence": conf,
        })

    if not raw_planes:
        return []

    # Sort largest area first and merge coplanar same-direction planes
    raw_planes.sort(key=lambda item: item["area"], reverse=True)
    merged: list[dict[str, Any]] = []
    for rp in raw_planes:
        did_merge = False
        for mp in merged:
            if float(np.dot(rp["normal"], mp["normal"])) >= cos_merge_thr:
                # Check point-to-plane distance between centroids
                dist_ab = abs(float(np.dot(rp["centroid"], mp["normal"]) + mp["d"]))
                dist_ba = abs(float(np.dot(mp["centroid"], rp["normal"]) + rp["d"]))
                if max(dist_ab, dist_ba) <= merge_dist_tol:
                    # Merge face/vertex sets and refit plane equation
                    f_comb = np.unique(np.concatenate([mp["f_idx"], rp["f_idx"]]))
                    v_comb = np.unique(np.concatenate([mp["v_idx"], rp["v_idx"]]))
                    w_f = areas[f_comb]
                    c_mean = np.average(centroids[f_comb], axis=0, weights=w_f)
                    p_v = verts[v_comb]
                    p_rel = p_v - c_mean[None, :]
                    _, eigvecs = np.linalg.eigh((p_rel.T @ p_rel) / max(float(len(p_v)), 1.0))
                    n_new = eigvecs[:, 0]
                    if float(np.dot(n_new, mp["normal"])) < 0.0:
                        n_new = -n_new
                    d_new = -float(np.dot(n_new, c_mean))
                    rms_new = float(np.sqrt(np.mean((p_v @ n_new + d_new) ** 2)))
                    if rms_new <= 1.5 * dist_tol:
                        mp["f_idx"] = f_comb
                        mp["v_idx"] = v_comb
                        mp["area"] = float(np.sum(w_f))
                        mp["normal"] = n_new
                        mp["d"] = d_new
                        mp["centroid"] = c_mean
                        mp["rms"] = rms_new
                        did_merge = True
                        break
        if not did_merge:
            merged.append(rp)

    merged.sort(key=lambda item: item["area"], reverse=True)
    merged = merged[: max(1, int(max_planes))]

    out_planes: list[DetectedPlane] = []
    for pid, mp in enumerate(merged):
        n_v_arr = mp["normal"]
        area_r = float(mp["area"] / total_area)
        # Architectural/structural plane indicator: large planar span (>= 8% area) aligned
        # near horizontal (floor/ceiling, |nz| >= 0.90) or vertical (wall, |nz| <= 0.25)
        nz_abs = abs(float(n_v_arr[2]))
        is_arch = (area_r >= 0.08) and (nz_abs >= 0.90 or nz_abs <= 0.25)
        out_planes.append(
            DetectedPlane(
                plane_id=pid,
                normal=(float(n_v_arr[0]), float(n_v_arr[1]), float(n_v_arr[2])),
                d=float(mp["d"]),
                centroid=(float(mp["centroid"][0]), float(mp["centroid"][1]), float(mp["centroid"][2])),
                area=float(mp["area"]),
                area_ratio=area_r,
                num_triangles=int(len(mp["f_idx"])),
                rms_residual=float(mp["rms"]),
                confidence=float(mp.get("confidence", 0.9)),
                is_architectural=is_arch,
                triangle_indices=mp["f_idx"].astype(np.int32),
                vertex_indices=mp["v_idx"].astype(np.int32),
            )
        )
    return out_planes


def detect_mesh_features(
    mesh: o3d.geometry.TriangleMesh,
    cfg_features: dict[str, Any] | None = None,
) -> MeshFeatureMap:
    """Run full Feature Detection (Planes, Sharp Edges, Corners & Plane Intersections)."""
    fcfg = cfg_features or {}
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    n_v = len(verts)
    if n_v == 0 or len(tris) == 0:
        empty_e = np.empty((0, 2), dtype=np.int32)
        empty_b = np.zeros(n_v, dtype=bool)
        return MeshFeatureMap(
            bbox_diag=0.0,
            planes=[],
            sharp_edges=empty_e,
            boundary_edges=empty_e,
            non_manifold_edges=empty_e,
            sharp_edge_angles_deg=np.empty(0, dtype=np.float64),
            sharp_vertex_mask=empty_b,
            corner_vertex_mask=empty_b.copy(),
            intersection_vertex_mask=empty_b.copy(),
            planar_vertex_mask=empty_b.copy(),
            vertex_plane_id=np.full(n_v, -1, dtype=np.int32),
            plane_intersections=[],
            sharp_edge_angle_thr_deg=float(fcfg.get("sharp_edge_angle_deg", 30.0)),
        )

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1.0e-6)
    sharp_thr = float(fcfg.get("sharp_edge_angle_deg", 30.0))
    right_angle_tol = float(fcfg.get("right_angle_tol_deg", 8.0))

    # A. Plane Detection
    planes: list[DetectedPlane] = []
    if bool(fcfg.get("enable_plane_detection", True)):
        planes = detect_mesh_planes(
            mesh,
            normal_angle_deg=float(fcfg.get("plane_normal_angle_deg", 12.0)),
            dist_tol_frac=float(fcfg.get("plane_dist_tol_frac", 0.008)),
            min_area_ratio=float(fcfg.get("plane_min_area_ratio", 0.02)),
            min_triangles=int(fcfg.get("plane_min_triangles", 8)),
            merge_angle_deg=float(fcfg.get("plane_merge_angle_deg", 10.0)),
            merge_dist_frac=float(fcfg.get("plane_merge_dist_frac", 0.012)),
            max_planes=int(fcfg.get("max_planes", 32)),
        )

    # B. Sharp Edge, Boundary & Non-Manifold Edge Detection
    sharp_edges = np.empty((0, 2), dtype=np.int32)
    boundary_edges = np.empty((0, 2), dtype=np.int32)
    non_manifold_edges = np.empty((0, 2), dtype=np.int32)
    sharp_angles = np.empty(0, dtype=np.float64)
    if bool(fcfg.get("enable_sharp_edge_detection", True)):
        sharp_edges, boundary_edges, non_manifold_edges, sharp_angles = detect_sharp_edges(
            mesh,
            angle_threshold_deg=sharp_thr,
            min_edge_len_frac=float(fcfg.get("sharp_edge_min_len_frac", 0.002)),
            min_chain_edges=int(fcfg.get("sharp_edge_min_chain", 2)),
        )

    sharp_vertex_mask = np.zeros(n_v, dtype=bool)
    sharp_degree = np.zeros(n_v, dtype=np.int32)
    if len(sharp_edges) > 0:
        np.add.at(sharp_degree, sharp_edges[:, 0], 1)
        np.add.at(sharp_degree, sharp_edges[:, 1], 1)
        sharp_vertex_mask[sharp_edges[:, 0]] = True
        sharp_vertex_mask[sharp_edges[:, 1]] = True
    if len(boundary_edges) > 0:
        sharp_vertex_mask[boundary_edges[:, 0]] = True
        sharp_vertex_mask[boundary_edges[:, 1]] = True

    # C. Plane Intersections & Corner Detection
    planar_vertex_mask = np.zeros(n_v, dtype=bool)
    vertex_plane_id = np.full(n_v, -1, dtype=np.int32)
    vertex_plane_count = np.zeros(n_v, dtype=np.int32)
    plane_v_sets: list[set[int]] = []

    # Assign dominant plane (largest area first, since planes are sorted descending)
    for pl in planes:
        v_ids = pl.vertex_indices
        planar_vertex_mask[v_ids] = True
        unassigned = vertex_plane_id[v_ids] < 0
        vertex_plane_id[v_ids[unassigned]] = pl.plane_id
        vertex_plane_count[v_ids] += 1
        plane_v_sets.append(set(int(v) for v in v_ids))

    intersection_vertex_mask = vertex_plane_count >= 2
    # Corners: vertices incident to >= 3 distinct planes OR >= 3 sharp edges
    corner_vertex_mask = (vertex_plane_count >= 3) | (sharp_degree >= 3)

    # Also detect sharp-edge direction bends (e.g. a 90-deg corner on an open mesh with 2 sharp edges)
    if len(sharp_edges) > 0:
        deg2_verts = np.nonzero((sharp_degree == 2) & (~corner_vertex_mask))[0]
        if len(deg2_verts) > 0:
            # Build incident edge lookup only for degree-2 sharp vertices
            deg2_set = set(int(v) for v in deg2_verts)
            inc: dict[int, list[int]] = {v: [] for v in deg2_set}
            for u, w in sharp_edges:
                ui, wi = int(u), int(w)
                if ui in inc:
                    inc[ui].append(wi)
                if wi in inc:
                    inc[wi].append(ui)
            cos_bend_thr = math.cos(math.radians(45.0))
            for v, nbrs in inc.items():
                if len(nbrs) == 2:
                    d1 = verts[nbrs[0]] - verts[v]
                    d2 = verts[nbrs[1]] - verts[v]
                    l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
                    if l1 > 1.0e-12 and l2 > 1.0e-12:
                        # Straight line has dot ~ -1; a sharp corner bend has dot > -cos(45 deg)
                        if float(np.dot(d1, d2) / (l1 * l2)) > -cos_bend_thr:
                            corner_vertex_mask[v] = True

    plane_intersections: list[PlaneIntersectionInfo] = []
    min_plane_conf = float(fcfg.get("min_plane_confidence", 0.45))
    if bool(fcfg.get("enable_corner_detection", True)) and len(planes) >= 2:
        prox_tol = max(2.0 * float(fcfg.get("plane_dist_tol_frac", 0.008)) * diag, 1.0e-5)
        plane_trees = [cKDTree(verts[pl.vertex_indices]) for pl in planes]
        for i in range(len(planes)):
            if planes[i].confidence < min_plane_conf:
                continue
            na = np.asarray(planes[i].normal, dtype=np.float64)
            for j in range(i + 1, len(planes)):
                if planes[j].confidence < min_plane_conf:
                    continue
                shared_cnt = len(plane_v_sets[i].intersection(plane_v_sets[j]))
                if shared_cnt < 2:
                    # Also detect geometric contact between unwelded architectural slabs (e.g. wall resting on floor)
                    d_ij, _ = plane_trees[j].query(verts[planes[i].vertex_indices], k=1)
                    shared_cnt = int(np.sum(d_ij <= prox_tol))
                if shared_cnt < 2:
                    continue
                nb = np.asarray(planes[j].normal, dtype=np.float64)
                ang = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(na, nb))), 0.0, 1.0))))
                # Report actual angle and deviation from 90 deg WITHOUT ever snapping angles to 90 deg
                right_err = abs(ang - 90.0)
                near_right = right_err <= right_angle_tol
                plane_intersections.append(
                    PlaneIntersectionInfo(
                        plane_a=planes[i].plane_id,
                        plane_b=planes[j].plane_id,
                        dihedral_deg=round(ang, 2),
                        right_angle_error_deg=round(right_err, 2),
                        is_near_right_angle=near_right,
                        shared_vertex_count=shared_cnt,
                    )
                )

    return MeshFeatureMap(
        bbox_diag=diag,
        planes=planes,
        sharp_edges=sharp_edges,
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        sharp_edge_angles_deg=sharp_angles,
        sharp_vertex_mask=sharp_vertex_mask,
        corner_vertex_mask=corner_vertex_mask,
        intersection_vertex_mask=intersection_vertex_mask,
        planar_vertex_mask=planar_vertex_mask,
        vertex_plane_id=vertex_plane_id,
        plane_intersections=plane_intersections,
        sharp_edge_angle_thr_deg=sharp_thr,
    )


def evaluate_feature_preservation(
    before_mesh: o3d.geometry.TriangleMesh,
    after_mesh: o3d.geometry.TriangleMesh,
    before_features: MeshFeatureMap,
    after_features: MeshFeatureMap | None = None,
    feature_tol_frac: float = 0.015,
) -> dict[str, Any]:
    """Compute quantitative plane preservation error, sharp-edge preservation error & ratio.

    Works even when topology changes during remeshing (matches original planar/sharp-edge
    samples against the refined mesh surface via KDTree).
    """
    v_bef = np.asarray(before_mesh.vertices, dtype=np.float64)
    v_aft = np.asarray(after_mesh.vertices, dtype=np.float64)
    if len(v_bef) == 0 or len(v_aft) == 0:
        return {
            "plane_preservation_error_mean": None,
            "plane_preservation_error_p95": None,
            "sharp_edge_preservation_error_mean": None,
            "sharp_edge_preservation_error_p95": None,
            "feature_preservation_ratio": 1.0,
        }

    diag = max(before_features.bbox_diag, 1.0e-6)
    tol = float(feature_tol_frac) * diag

    # Sample surface of refined mesh for accurate surface distance (not just vertex-to-vertex)
    n_surf = min(max(len(v_aft) * 2, 10000), 40000)
    aft_surf = np.asarray(
        after_mesh.sample_points_uniformly(number_of_points=n_surf).points,
        dtype=np.float64,
    )
    aft_surf_all = np.vstack([v_aft, aft_surf]) if len(aft_surf) > 0 else v_aft
    aft_tree = cKDTree(aft_surf_all)

    # 1. Plane preservation error: project refined vertices near each original plane onto its equation
    plane_errs: list[np.ndarray] = []
    if before_features.planes:
        for pl in before_features.planes:
            orig_p = v_bef[pl.vertex_indices]
            if len(orig_p) == 0:
                continue
            d_nn, idx_nn = aft_tree.query(orig_p, k=1)
            near = d_nn <= (3.0 * tol)
            if not np.any(near):
                continue
            matched_pts = aft_surf_all[idx_nn[near]]
            n_pl = np.asarray(pl.normal, dtype=np.float64)
            p_err = np.abs(matched_pts @ n_pl + pl.d)
            plane_errs.append(p_err)

    if plane_errs:
        all_pe = np.concatenate(plane_errs)
        plane_err_mean = round(float(np.mean(all_pe)), 6)
        plane_err_p95 = round(float(np.percentile(all_pe, 95.0)), 6)
    else:
        plane_err_mean = None
        plane_err_p95 = None

    # 2. Sharp-edge preservation error & ratio
    sharp_err_mean = None
    sharp_err_p95 = None
    preserved_ratios: list[float] = []

    if len(before_features.sharp_edges) > 0:
        # Sample midpoints + endpoints of original sharp edges
        p0 = v_bef[before_features.sharp_edges[:, 0]]
        p1 = v_bef[before_features.sharp_edges[:, 1]]
        edge_pts_bef = np.vstack([p0, p1, 0.5 * (p0 + p1)])

        # Compare against refined sharp edges if available, else refined surface
        if after_features is not None and len(after_features.sharp_edges) > 0:
            q0 = v_aft[after_features.sharp_edges[:, 0]]
            q1 = v_aft[after_features.sharp_edges[:, 1]]
            edge_pts_aft = np.vstack([q0, q1, 0.5 * (q0 + q1)])
            e_dists, _ = cKDTree(edge_pts_aft).query(edge_pts_bef, k=1)
        else:
            e_dists, _ = aft_tree.query(edge_pts_bef, k=1)

        sharp_err_mean = round(float(np.mean(e_dists)), 6)
        sharp_err_p95 = round(float(np.percentile(e_dists, 95.0)), 6)
        preserved_ratios.append(float(np.mean(e_dists <= tol)))

    if plane_errs:
        all_pe = np.concatenate(plane_errs)
        preserved_ratios.append(float(np.mean(all_pe <= tol)))

    if np.any(before_features.corner_vertex_mask):
        c_pts = v_bef[before_features.corner_vertex_mask]
        c_dists, _ = aft_tree.query(c_pts, k=1)
        preserved_ratios.append(float(np.mean(c_dists <= tol)))

    feat_ratio = round(float(np.mean(preserved_ratios)), 4) if preserved_ratios else 1.0
    return {
        "plane_preservation_error_mean": plane_err_mean,
        "plane_preservation_error_p95": plane_err_p95,
        "sharp_edge_preservation_error_mean": sharp_err_mean,
        "sharp_edge_preservation_error_p95": sharp_err_p95,
        "feature_preservation_ratio": feat_ratio,
    }


def classify_surface_curvature_zones(
    mesh: o3d.geometry.TriangleMesh,
    planar_curv_thr: float = 0.06,
    cylindrical_aniso_ratio: float = 2.8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Classify mesh vertices into surface curvature zones using local normal variation eigenvalues.

    Labels:
      - ``0`` (``planar``): both principal normal-variation curvatures < ``planar_curv_thr``
      - ``1`` (``cylindrical``): strongly anisotropic single-axis curvature (k_max / k_min >= ``cylindrical_aniso_ratio``)
      - ``2`` (``freeform``): isotropic/doubly-curved organic surface
    """
    from scipy import sparse

    n_v = len(mesh.vertices)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    if n_v < 20 or len(tris) < 10:
        return np.zeros(n_v, dtype=np.int32), {"planar_pct": 100.0, "cylindrical_pct": 0.0, "freeform_pct": 0.0}

    m = o3d.geometry.TriangleMesh(mesh)
    m.compute_vertex_normals()
    vn = np.asarray(m.vertex_normals, dtype=np.float64)
    vn = np.divide(vn, np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1.0e-12))

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_v, n_v))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    W = sparse.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)) @ adj

    # 1-ring local normal mean & second-moment matrix per vertex (fast vectorized proxy for k1, k2)
    mean_n = W @ vn
    # Compute 3x3 normal covariance Cov_i = E[n n^T] - E[n]E[n]^T vectorized
    cov = np.zeros((n_v, 3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            c_ab = (W @ (vn[:, a] * vn[:, b])) - mean_n[:, a] * mean_n[:, b]
            cov[:, a, b] = c_ab
            if a != b:
                cov[:, b, a] = c_ab

    eigvals = np.linalg.eigvalsh(cov)  # ascending: [e0 (along normal ~ 0), e1 (k_min^2), e2 (k_max^2)]
    k_min = np.sqrt(np.maximum(eigvals[:, 1], 0.0))
    k_max = np.sqrt(np.maximum(eigvals[:, 2], 0.0))

    labels = np.full(n_v, 2, dtype=np.int32)  # default freeform
    is_planar = k_max < float(planar_curv_thr)
    is_cyl = (~is_planar) & (k_max >= float(cylindrical_aniso_ratio) * np.maximum(k_min, 1.0e-5))
    labels[is_planar] = 0
    labels[is_cyl] = 1

    return labels, {
        "planar_pct": round(float(np.mean(labels == 0) * 100.0), 2),
        "cylindrical_pct": round(float(np.mean(labels == 1) * 100.0), 2),
        "freeform_pct": round(float(np.mean(labels == 2) * 100.0), 2),
    }
