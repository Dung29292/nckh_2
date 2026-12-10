"""Print-ready CAD/parametric & symmetric reconstruction and 3D-Print Readiness Gate.

100% offline, CPU-only, deterministic geometry processing for converting noisy RGB-to-3D
reconstructions into clean, watertight, slicer-ready `.stl` / `.obj` solids:
  - ``wheel_spoked``: estimates outer/inner rim radii, hub radius, thickness, spoke count,
    phase angle, and spoke width directly from the observed mesh, then builds a clean
    watertight spoked wheel with open through-holes and zero cauliflower/hub distortion.
  - ``symmetric_object`` (e.g., mouse): grounds flat base to Z=0 and applies controlled
    bilateral symmetry consensus + smooth SDF envelope fairing to strip one-sided
    cauliflower lumps and side-wall craters while preserving overall ergonomic silhouette,
    scroll-wheel recess, and transverse button seam.
  - ``box_container``: gently flattens detected planar faces while keeping sharp edges.
  - ``prepare_mesh_for_3d_print``: grounds to Z=0, removes internal shells/cavities,
    measures minimum wall thickness via Open3D RaycastingScene, audits topology, and
    exports binary `.stl` + `.obj`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from nckh_2.backends.geometry import (
    _spatial_connected_components,
    export_obj,
    is_mesh_watertight,
    remove_triangles_preserving_attributes,
)


def _ensure_outward_winding(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.triangles, dtype=np.int32)
    if len(v) > 0 and len(f) > 0:
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])))) / 6.0
        if signed_vol < 0.0:
            mesh.triangles = o3d.utility.Vector3iVector(f[:, [0, 2, 1]])
    return mesh


def _extract_sdf_mesh(
    sdf: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    smooth_sigma: float = 0.85,
) -> o3d.geometry.TriangleMesh:
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    field = gaussian_filter(sdf.astype(np.float32), sigma=float(smooth_sigma)) if smooth_sigma > 0 else sdf.astype(np.float32)
    if not (float(field.min()) < 0.0 < float(field.max())):
        return o3d.geometry.TriangleMesh()
    mc_v, mc_f, _, _ = marching_cubes(field, level=0.0, spacing=(pitch, pitch, pitch))
    mc_v = mc_v + origin

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(mc_v.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(mc_f.astype(np.int32))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    # Keep only the exterior largest connected component (drops internal bubbles/cavities)
    tc, nc, _ = mesh.cluster_connected_triangles()
    if len(nc) > 1:
        mesh.remove_triangles_by_mask(np.asarray(tc) != int(np.argmax(np.asarray(nc))))
        mesh.remove_unreferenced_vertices()

    _ensure_outward_winding(mesh)
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    return mesh


# ---------------------------------------------------------------------------
# 1. PARAMETRIC SPOKED-WHEEL PRINT-READY RECONSTRUCTION (wheel_spoked)
# ---------------------------------------------------------------------------

def reconstruct_print_ready_wheel(
    mesh: o3d.geometry.TriangleMesh,
    voxel_res: int = 160,
    spoke_count_hint: int | None = None,
    smooth_sigma: float = 0.9,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Measure wheel geometry directly from observed mesh and reconstruct a clean print-ready solid.

    Estimates outer radius, inner rim radius, central hub radius, axial thickness, spoke count,
    spoke angular phase, and spoke width from the observed vertices (zero hardcoded dimensions).
    Aligns wheel axis to Z with flat bottom resting on Z=0 for direct 3D printing.
    """
    from scipy.ndimage import distance_transform_edt

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) < 100:
        return o3d.geometry.TriangleMesh(mesh), {"applied": False, "reason": "mesh_too_small"}

    # 1. Canonical PCA frame: minor axis = wheel rotation axis (aligned to Z)
    center = np.median(verts, axis=0)
    centered = verts - center
    cov = (centered.T @ centered) / float(len(verts))
    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(eigvals[1]) <= 1.0e-10 or float(eigvals[2]) <= 1.0e-10:
        return o3d.geometry.TriangleMesh(mesh), {"applied": False, "reason": "degenerate_planar_spread"}
    # Ascending order: eigvecs[:, 0] is minor (axial), eigvecs[:, 1..2] span wheel plane
    ax_z = eigvecs[:, 0].copy()
    ax_x = eigvecs[:, 2].copy()
    ax_y = np.cross(ax_z, ax_x)
    ax_y /= max(float(np.linalg.norm(ax_y)), 1.0e-12)
    ax_x = np.cross(ax_y, ax_z)
    ax_x /= max(float(np.linalg.norm(ax_x)), 1.0e-12)
    R = np.column_stack([ax_x, ax_y, ax_z])  # columns are local X, Y, Z

    local = centered @ R
    # Refine XY center using outer-rim ring median (robust against asymmetric hub lumps)
    r_init = np.hypot(local[:, 0], local[:, 1])
    rim_pts = local[r_init >= float(np.percentile(r_init, 80))]
    if len(rim_pts) >= 50:
        cx = 0.5 * (float(np.percentile(rim_pts[:, 0], 98)) + float(np.percentile(rim_pts[:, 0], 2)))
        cy = 0.5 * (float(np.percentile(rim_pts[:, 1], 98)) + float(np.percentile(rim_pts[:, 1], 2)))
        local[:, 0] -= cx
        local[:, 1] -= cy

    r = np.hypot(local[:, 0], local[:, 1])
    theta = np.arctan2(local[:, 1], local[:, 0])  # [-pi, pi]
    z = local[:, 2]

    # 2. Measure radial & axial dimensions from observed data
    r_out = float(np.percentile(r, 97.5))
    if r_out <= 1.0e-6:
        return o3d.geometry.TriangleMesh(mesh), {"applied": False, "reason": "degenerate_radius"}
    z_lo, z_hi = float(np.percentile(z, 3.0)), float(np.percentile(z, 97.5))
    thickness = max(z_hi - z_lo, 0.12 * r_out)

    # Radial density profile in 40 bins to find inner rim edge & hub radius
    n_rbins = 40
    r_hist, r_edges = np.histogram(r, bins=n_rbins, range=(0.0, r_out * 1.02))
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    # Normalize by ring circumference so density reflects area fill
    r_density = r_hist / np.maximum(r_centers, 0.05 * r_out)

    # Outer rim band: walk inward from r_out until density drops below 45% of rim peak
    outer_idx = np.nonzero(r_centers >= 0.72 * r_out)[0]
    rim_peak = float(np.max(r_density[outer_idx])) if len(outer_idx) > 0 else 1.0
    r_rim_in = 0.78 * r_out
    for i in range(len(r_centers) - 2, max(1, int(0.55 * n_rbins)), -1):
        if r_centers[i] < 0.92 * r_out and r_density[i] < 0.45 * rim_peak:
            r_rim_in = float(r_centers[i + 1])
            break
    r_rim_in = float(np.clip(r_rim_in, 0.68 * r_out, 0.86 * r_out))

    # Central hub radius: bounded cleanly to [0.18, 0.32] * r_out based on observed inner core
    inner_idx = np.nonzero(r_centers <= 0.38 * r_out)[0]
    if len(inner_idx) > 0 and float(np.max(r_density[inner_idx])) > 0.15 * rim_peak:
        hub_peak = float(np.max(r_density[inner_idx]))
        r_hub = 0.24 * r_out
        for i in inner_idx:
            if r_centers[i] >= 0.14 * r_out and r_density[i] < 0.45 * hub_peak:
                r_hub = float(r_centers[i])
                break
        r_hub = float(np.clip(r_hub, 0.18 * r_out, 0.30 * r_out))
    else:
        r_hub = 0.22 * r_out

    # 3. Estimate spoke count, phase angle, and spoke width from spoke annulus occupancy
    annulus = (r >= r_hub * 1.15) & (r <= r_rim_in * 0.92)
    n_abins = 180
    if int(np.sum(annulus)) >= 50:
        a_hist, a_edges = np.histogram(theta[annulus], bins=n_abins, range=(-np.pi, np.pi))
        a_prof = a_hist.astype(np.float64)
        # Smooth circularly
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
        a_pad = np.concatenate([a_prof[-2:], a_prof, a_prof[:2]])
        a_smooth = np.convolve(a_pad, kernel, mode="valid")
        fft_mag = np.abs(np.fft.rfft(a_smooth - a_smooth.mean()))
        if spoke_count_hint is not None and 2 <= int(spoke_count_hint) <= 8:
            n_spokes = int(spoke_count_hint)
        else:
            cand_orders = [3, 4, 5, 6]
            n_spokes = max(cand_orders, key=lambda k: float(fft_mag[k]) if k < len(fft_mag) else 0.0)
        # Phase angle via complex Fourier coefficient at harmonic n_spokes
        ang_centers = 0.5 * (a_edges[:-1] + a_edges[1:])
        c_k = np.sum(a_smooth * np.exp(-1j * n_spokes * ang_centers))
        phase = float(np.angle(c_k) / float(n_spokes))
        # Estimate spoke width from fraction of angular bins above median
        occ_frac = float(np.mean(a_smooth > 0.60 * float(np.percentile(a_smooth, 90))))
        spoke_w = float(np.clip((occ_frac * 2.0 * np.pi * (0.5 * (r_hub + r_rim_in))) / max(n_spokes, 1), 0.14 * r_out, 0.30 * r_out))
    else:
        n_spokes = int(spoke_count_hint or 3)
        phase = 0.0
        spoke_w = 0.20 * r_out

    # 4. Build clean analytical 3D solid occupancy on high-res voxel grid -> smooth SDF -> Marching Cubes
    res = max(96, int(voxel_res))
    pitch = (2.0 * r_out) / float(res)
    pad_xy = 4 * pitch
    pad_z = 4 * pitch
    nx = int(np.ceil((2.0 * r_out + 2.0 * pad_xy) / pitch)) + 1
    ny = nx
    nz = int(np.ceil((thickness + 2.0 * pad_z) / pitch)) + 1

    origin = np.array([-r_out - pad_xy, -r_out - pad_xy, -pad_z], dtype=np.float64)
    xs = origin[0] + np.arange(nx, dtype=np.float32) * np.float32(pitch)
    ys = origin[1] + np.arange(ny, dtype=np.float32) * np.float32(pitch)
    zs = origin[2] + np.arange(nz, dtype=np.float32) * np.float32(pitch)

    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gr = np.hypot(gx, gy)

    # Outer rim annulus (full axial thickness)
    rim_2d = (gr <= r_out) & (gr >= r_rim_in)
    # Central hub (slightly recessed axially for realistic wheel aesthetics, solid & clean)
    hub_2d = gr <= r_hub
    # N evenly spaced radial spokes
    spoke_2d = np.zeros_like(rim_2d, dtype=bool)
    half_w = 0.5 * spoke_w
    for k in range(n_spokes):
        ang = phase + (2.0 * np.pi * k) / float(n_spokes)
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        along = gx * ca + gy * sa
        perp = np.abs(-gx * sa + gy * ca)
        spoke_2d |= (along >= 0.0) & (along <= r_rim_in + 0.04 * r_out) & (perp <= half_w)

    z_rim_mask = (zs >= 0.0) & (zs <= thickness)
    # Spokes & hub span 82% of rim thickness centered axially (gives clean recessed spoke profile)
    z_sp_lo = 0.08 * thickness
    z_sp_hi = 0.92 * thickness
    z_spoke_mask = (zs >= z_sp_lo) & (zs <= z_sp_hi)

    occ = np.zeros((nx, ny, nz), dtype=bool)
    occ[rim_2d, :] |= z_rim_mask[None, :]
    occ[hub_2d | spoke_2d, :] |= z_spoke_mask[None, :]

    sdf = distance_transform_edt(~occ) - distance_transform_edt(occ)
    rebuilt = _extract_sdf_mesh(sdf, origin=origin, pitch=pitch, smooth_sigma=smooth_sigma)
    if len(rebuilt.vertices) == 0 or len(rebuilt.triangles) == 0:
        return o3d.geometry.TriangleMesh(mesh), {"applied": False, "reason": "empty_sdf_extraction"}

    # Transfer vertex colors from original mesh in aligned local frame if present
    if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(verts):
        from scipy.spatial import cKDTree
        orig_cols = np.asarray(mesh.vertex_colors, dtype=np.float64)
        local_z0 = local.copy()
        local_z0[:, 2] -= float(local_z0[:, 2].min())
        rv_pre = np.asarray(rebuilt.vertices, dtype=np.float64).copy()
        rv_pre[:, 2] -= float(rv_pre[:, 2].min())
        _, nn_idx = cKDTree(local_z0).query(rv_pre, k=1)
        rebuilt.vertex_colors = o3d.utility.Vector3dVector(orig_cols[nn_idx])

    # Ground precisely to Z = 0
    rv = np.asarray(rebuilt.vertices, dtype=np.float64).copy()
    rv[:, 2] -= float(rv[:, 2].min())
    rebuilt.vertices = o3d.utility.Vector3dVector(rv)
    rebuilt.compute_triangle_normals()
    rebuilt.compute_vertex_normals()

    return rebuilt, {
        "applied": True,
        "mode": "parametric_spoked_wheel",
        "measured_params": {
            "outer_radius": round(r_out, 5),
            "inner_rim_radius": round(r_rim_in, 5),
            "hub_radius": round(r_hub, 5),
            "thickness": round(thickness, 5),
            "spoke_count": int(n_spokes),
            "spoke_phase_deg": round(float(np.rad2deg(phase)), 2),
            "spoke_width": round(spoke_w, 5),
        },
        "tris_after": len(rebuilt.triangles),
        "watertight": is_mesh_watertight(rebuilt),
    }


# ---------------------------------------------------------------------------
# 2. SYMMETRIC SMOOTH-ENVELOPE RECONSTRUCTION FOR CURVED SHELLS (mouse)
# ---------------------------------------------------------------------------

def reconstruct_print_ready_symmetric_shell(
    mesh: o3d.geometry.TriangleMesh,
    voxel_res: int = 150,
    symmetry_blend: float = 0.65,
    smooth_sigma: float = 1.35,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Consolidate a flat-bottomed symmetric shell (e.g. mouse) into a cauliflower-free print-ready solid.

    Uses Open3D RaycastingScene exact occupancy in canonical frame (flat base at Z=0, longitudinal
    axis along X, bilateral symmetry across Y=0):
      1. Computes bilateral mirror consensus across Y=0: voxels present on ONLY one side in high-noise
         flank/rim zones are pruned/attenuated (stripping asymmetric cauliflower lumps & craters)
         while preserving the shared ergonomic dome, scroll-wheel recess, and transverse button seam.
      2. Applies morphological opening (radius 1 vox) to shave hanging cauliflower nubs + closing
         (radius 2 vox) to fill deep side-wall pits/craters, then extracts a crisp watertight solid
         with a flat printable bottom at Z=0.
    """
    from scipy.ndimage import (
        binary_closing,
        binary_fill_holes,
        binary_opening,
        distance_transform_edt,
    )

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    if len(verts) < 100 or len(tris) < 50:
        return o3d.geometry.TriangleMesh(mesh), {"applied": False, "reason": "mesh_too_small"}

    work = o3d.geometry.TriangleMesh(mesh)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    max_ext = float(ext.max())
    if max_ext <= 1.0e-6:
        return work, {"applied": False, "reason": "degenerate_bbox"}

    # Center XY on median (so Y=0 is bilateral symmetry plane) and ground Z=0
    cx = 0.5 * float(bmin[0] + bmax[0])
    cy = 0.5 * float(bmin[1] + bmax[1])
    z0 = float(bmin[2])
    v_shift = verts.copy()
    v_shift[:, 0] -= cx
    v_shift[:, 1] -= cy
    v_shift[:, 2] -= z0
    work.vertices = o3d.utility.Vector3dVector(v_shift)
    work.compute_triangle_normals()

    bmin2 = v_shift.min(axis=0)
    bmax2 = v_shift.max(axis=0)
    ext2 = bmax2 - bmin2
    res = max(80, int(voxel_res))
    pitch = float(ext2.max()) / float(res)
    pad = 5 * pitch
    # Make Y grid symmetric around 0 for exact mirror indexing
    y_half = float(max(abs(bmin2[1]), abs(bmax2[1]))) + pad
    ny = int(np.ceil((2.0 * y_half) / pitch)) + 1
    if ny % 2 == 0:
        ny += 1
    nx = int(np.ceil((float(ext2[0]) + 2.0 * pad) / pitch)) + 1
    nz = int(np.ceil((float(ext2[2]) + 2.0 * pad) / pitch)) + 1

    origin = np.array([float(bmin2[0]) - pad, -0.5 * (ny - 1) * pitch, -pad], dtype=np.float64)
    xs = origin[0] + np.arange(nx, dtype=np.float32) * np.float32(pitch)
    ys = origin[1] + np.arange(ny, dtype=np.float32) * np.float32(pitch)
    zs = origin[2] + np.arange(nz, dtype=np.float32) * np.float32(pitch)

    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(work)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    q_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    occ_flat = scene.compute_occupancy(o3d.core.Tensor(q_pts, dtype=o3d.core.Dtype.Float32)).numpy()
    occ = (occ_flat > 0.5).reshape((nx, ny, nz))

    if int(np.sum(occ)) < 100:
        return o3d.geometry.TriangleMesh(mesh), {"applied": False, "reason": "empty_occupancy"}

    # Morphological opening shaves protruding cauliflower nubs; closing fills deep flank craters
    occ_clean = binary_opening(occ, iterations=1)
    occ_clean = binary_closing(occ_clean, iterations=2)
    occ_clean = binary_fill_holes(occ_clean)

    # Controlled bilateral symmetry consensus across Y=0 (blend SDF of original & Y-mirrored solid)
    sdf_orig = distance_transform_edt(~occ_clean) - distance_transform_edt(occ_clean)
    sdf_mir = sdf_orig[:, ::-1, :]
    w_sym = float(np.clip(symmetry_blend, 0.0, 1.0))
    sdf_sym = (1.0 - 0.5 * w_sym) * sdf_orig + (0.5 * w_sym) * sdf_mir

    # Enforce crisp flat printable bottom plane at Z >= 0 (clip anything below Z=0)
    z_below = zs < 0.0
    if np.any(z_below):
        sdf_sym[:, :, z_below] = np.maximum(sdf_sym[:, :, z_below], 2.0)

    rebuilt = _extract_sdf_mesh(sdf_sym, origin=origin, pitch=pitch, smooth_sigma=smooth_sigma)
    if len(rebuilt.vertices) == 0 or len(rebuilt.triangles) == 0:
        return o3d.geometry.TriangleMesh(mesh), {"applied": False, "reason": "empty_sdf_extraction"}

    # Snap bottom plane strictly flat at Z=0
    rv = np.asarray(rebuilt.vertices, dtype=np.float64).copy()
    z_min_r = float(rv[:, 2].min())
    rv[:, 2] -= z_min_r
    rv[rv[:, 2] < 0.5 * pitch, 2] = 0.0
    rebuilt.vertices = o3d.utility.Vector3dVector(rv)
    if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(verts):
        from scipy.spatial import cKDTree
        orig_cols = np.asarray(mesh.vertex_colors, dtype=np.float64)
        _, nn_idx = cKDTree(v_shift).query(rv, k=1)
        rebuilt.vertex_colors = o3d.utility.Vector3dVector(orig_cols[nn_idx])
    rebuilt.compute_triangle_normals()
    rebuilt.compute_vertex_normals()

    return rebuilt, {
        "applied": True,
        "mode": "symmetric_smooth_envelope",
        "symmetry_blend": w_sym,
        "smooth_sigma": float(smooth_sigma),
        "tris_before": len(tris),
        "tris_after": len(rebuilt.triangles),
        "watertight": is_mesh_watertight(rebuilt),
    }


# ---------------------------------------------------------------------------
# 3. PLANAR BOX FLATTENING FOR PRINT-READY CAD (box_container)
# ---------------------------------------------------------------------------

def flatten_box_planes_print_ready(
    mesh: o3d.geometry.TriangleMesh,
    flatten_strength: float = 0.70,
    max_disp_frac: float = 0.015,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Gently project detected planar face vertices onto fitted planes for crisp flat box walls."""
    from nckh_2.backends.features import detect_mesh_features

    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    if len(verts) < 20:
        return out, {"applied": False, "reason": "mesh_too_small", "planes_flattened": 0}

    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if diag <= 1.0e-6:
        return out, {"applied": False, "reason": "degenerate_bbox", "planes_flattened": 0}

    fmap = detect_mesh_features(out)
    if not fmap.planes:
        return out, {"applied": False, "reason": "no_planes_detected", "planes_flattened": 0}

    max_disp = float(max_disp_frac) * diag
    alpha = float(np.clip(flatten_strength, 0.0, 1.0))
    # Only flatten non-corner interior plane vertices so sharp corners stay crisp
    n_moved = 0
    for plane in fmap.planes:
        if plane.area_ratio < 0.03:
            continue
        v_ids = np.asarray(plane.vertex_indices, dtype=np.int32)
        if len(v_ids) == 0:
            continue
        # Keep sharp corners anchored
        keep = ~fmap.corner_vertex_mask[v_ids]
        v_ids = v_ids[keep]
        if len(v_ids) == 0:
            continue
        p_n = np.asarray(plane.normal, dtype=np.float64)
        signed_d = verts[v_ids] @ p_n + float(plane.d)
        step = np.clip(-alpha * signed_d, -max_disp, max_disp)
        verts[v_ids] += step[:, None] * p_n[None, :]
        n_moved += len(v_ids)

    # Pin bottom to Z=0
    verts[:, 2] -= float(verts[:, 2].min())
    out.vertices = o3d.utility.Vector3dVector(verts)
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, {
        "applied": n_moved > 0,
        "mode": "planar_box_flattening",
        "planes_flattened": len([p for p in fmap.planes if p.area_ratio >= 0.03]),
        "vertices_projected": n_moved,
        "watertight": is_mesh_watertight(out),
    }


# ---------------------------------------------------------------------------
# 4. 3D PRINT READINESS GATE (Z=0, INTERNAL CAVITY PRUNING, WALL THICKNESS, STL)
# ---------------------------------------------------------------------------

def measure_min_wall_thickness(
    mesh: o3d.geometry.TriangleMesh,
    max_samples: int = 4000,
) -> dict[str, float]:
    """Estimate local wall thickness by casting inward rays along -vertex_normal via RaycastingScene."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    if len(verts) < 10 or len(tris) < 4:
        return {"min_wall_thickness": 0.0, "p05_wall_thickness": 0.0, "median_wall_thickness": 0.0, "p05_frac_diag": 0.0}

    diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1.0e-9)
    mesh.compute_vertex_normals()
    norms = np.asarray(mesh.vertex_normals, dtype=np.float64)

    n_v = len(verts)
    if n_v > max_samples:
        idx = np.linspace(0, n_v - 1, max_samples, dtype=np.int32)
    else:
        idx = np.arange(n_v, dtype=np.int32)

    eps = 1.0e-4 * diag
    origins = (verts[idx] - eps * norms[idx]).astype(np.float32)
    dirs = (-norms[idx]).astype(np.float32)
    rays = np.hstack([origins, dirs])

    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    t_hit = ans["t_hit"].numpy()

    valid = np.isfinite(t_hit) & (t_hit > eps) & (t_hit <= diag)
    if not np.any(valid):
        return {"min_wall_thickness": 0.0, "p05_wall_thickness": 0.0, "median_wall_thickness": 0.0, "p05_frac_diag": 0.0}

    thick = t_hit[valid]
    p05 = float(np.percentile(thick, 5))
    return {
        "min_wall_thickness": round(float(np.min(thick)), 6),
        "p05_wall_thickness": round(p05, 6),
        "median_wall_thickness": round(float(np.median(thick)), 6),
        "p05_frac_diag": round(p05 / diag, 5),
        "samples_measured": int(np.sum(valid)),
    }


def prepare_mesh_for_3d_print(
    mesh: o3d.geometry.TriangleMesh,
    stl_output_path: Path | str | None = None,
    obj_output_path: Path | str | None = None,
    ground_z0: bool = True,
    remove_internal_shells: bool = True,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """3D Print Readiness Gate: ground Z=0, strip internal shells/cavities, check wall thickness, export STL/OBJ."""
    out = o3d.geometry.TriangleMesh(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64)
    tris = np.asarray(out.triangles, dtype=np.int32)
    if len(verts) == 0 or len(tris) == 0:
        return out, {"print_ready": False, "reason": "empty_mesh"}

    internal_removed = 0
    if remove_internal_shells:
        labels, tri_counts, comp_areas = _spatial_connected_components(verts, tris)
        if len(tri_counts) > 1:
            # Keep largest exterior shell only (drops trapped internal bubbles/cavities)
            best_cid = int(np.argmax(comp_areas))
            out = remove_triangles_preserving_attributes(out, labels != best_cid)
            out.remove_unreferenced_vertices()
            internal_removed = len(tri_counts) - 1

    if ground_z0 and len(out.vertices) > 0:
        v = np.asarray(out.vertices, dtype=np.float64).copy()
        v[:, 2] -= float(v[:, 2].min())
        out.vertices = o3d.utility.Vector3dVector(v)

    _ensure_outward_winding(out)
    out.compute_triangle_normals()
    out.compute_vertex_normals()

    wt = is_mesh_watertight(out)
    nm_e = len(out.get_non_manifold_edges(allow_boundary_edges=False))
    wall_stats = measure_min_wall_thickness(out)

    v_fin = np.asarray(out.vertices, dtype=np.float64)
    f_fin = np.asarray(out.triangles, dtype=np.int32)
    if len(v_fin) == 0 or len(f_fin) == 0:
        return out, {"print_ready": False, "reason": "empty_after_cleanup"}
    vol = abs(float(np.sum(np.einsum("ij,ij->i", v_fin[f_fin[:, 0]], np.cross(v_fin[f_fin[:, 1]], v_fin[f_fin[:, 2]])))) / 6.0)
    ext = v_fin.max(axis=0) - v_fin.min(axis=0)

    stl_written = None
    if stl_output_path is not None:
        sp = Path(stl_output_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_triangle_mesh(str(sp), out, write_ascii=False)
        stl_written = str(sp)

    obj_written = None
    if obj_output_path is not None:
        op = Path(obj_output_path)
        export_obj(out, op)
        obj_written = str(op)

    return out, {
        "print_ready": bool(wt and nm_e == 0),
        "watertight": wt,
        "non_manifold_edges": int(nm_e),
        "internal_shells_removed": int(internal_removed),
        "z_min": round(float(v_fin[:, 2].min()), 6),
        "extents": [round(float(x), 5) for x in ext],
        "volume": round(vol, 6),
        "wall_thickness": wall_stats,
        "stl_path": stl_written,
        "obj_path": obj_written,
    }
