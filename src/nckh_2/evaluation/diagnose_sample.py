"""Read-only end-to-end sample diagnostics across Steps 1-5 (mask, pose, dense, filter, mesh).

Usage:
    python -m nckh_2.evaluation.diagnose_sample <sample_name> [<sample_name2> ...]
    python -m nckh_2.evaluation.diagnose_sample --all
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import struct
from typing import Any

import cv2
import numpy as np
import open3d as o3d

from nckh_2.backends.adaptive import MAD_TO_SIGMA, chi2_radius
from nckh_2.backends.colmap_io import (
    count_colmap_images,
    orbit_normal,
    read_images_bin,
)
from nckh_2.backends.geometry import load_gaussian_ply, robust_diag
from nckh_2.core import paths
from nckh_2.core.config import load_config
from nckh_2.pipeline.mesh_export import _extract_boundary_loops


def _count_sparse_points3d(sparse_0: Path) -> int:
    """Count 3D points in COLMAP points3D.bin or points3D.txt without modifying files."""
    bin_p = sparse_0 / "points3D.bin"
    if bin_p.exists():
        try:
            with bin_p.open("rb") as f:
                return int(struct.unpack("<Q", f.read(8))[0])
        except Exception:
            pass
    txt_p = sparse_0 / "points3D.txt"
    if txt_p.exists():
        try:
            return sum(
                1 for ln in txt_p.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip() and not ln.startswith("#")
            )
        except Exception:
            pass
    return 0


def _diagnose_masks(sdir: Path, out_dir: Path, alpha: float) -> dict[str, Any]:
    frames = sorted((sdir / "frames_sharp").glob("frame_*.jpg")) if (sdir / "frames_sharp").exists() else []
    masks = sorted((sdir / "masks").glob("frame_*.png")) if (sdir / "masks").exists() else []

    ratios: list[float] = []
    empty_frames: list[str] = []
    hole_frames = 0
    total_interior_holes = 0

    for mp in masks:
        im = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if im is None or im.size == 0:
            empty_frames.append(mp.name)
            ratios.append(0.0)
            continue
        fg = (im > 127).astype(np.uint8)
        ratio = float(np.mean(fg))
        ratios.append(ratio)
        if ratio <= 1.0e-5:
            empty_frames.append(mp.name)
            continue
        # Detect interior holes via 2-level contour hierarchy (RETR_CCOMP)
        contours, hierarchy = cv2.findContours(fg * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None and len(contours) > 0:
            hier = hierarchy[0]
            # Parent index >= 0 means contour is an interior hole
            holes_here = [
                i for i in range(len(contours))
                if hier[i][3] >= 0 and cv2.contourArea(contours[i]) >= 16.0
            ]
            if holes_here:
                hole_frames += 1
                total_interior_holes += len(holes_here)

    arr = np.asarray(ratios, dtype=np.float64)
    tiny_frames: list[str] = []
    if len(arr) >= 3:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        sigma = max(MAD_TO_SIGMA * mad, 0.05 * med, 1.0e-5)
        low_thr = max(0.0, med - chi2_radius(1, alpha) * sigma)
        for mp, r in zip(masks, ratios):
            if r > 1.0e-5 and (r < low_thr or r < 0.01):
                tiny_frames.append(mp.name)

    mask_diag_json = out_dir / "mask_diagnostics.json"
    saved_diag = json.loads(mask_diag_json.read_text(encoding="utf-8")) if mask_diag_json.exists() else None

    return {
        "num_frames_sharp": len(frames),
        "num_masks": len(masks),
        "area_ratio_min": round(float(np.min(arr)), 4) if len(arr) else 0.0,
        "area_ratio_median": round(float(np.median(arr)), 4) if len(arr) else 0.0,
        "area_ratio_max": round(float(np.max(arr)), 4) if len(arr) else 0.0,
        "num_empty_masks": len(empty_frames),
        "num_tiny_masks": len(tiny_frames),
        "frames_with_interior_holes": hole_frames,
        "total_interior_holes": total_interior_holes,
        "has_mask_diagnostics_json": saved_diag is not None,
    }


def _diagnose_poses(sdir: Path, out_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    n_frames = len(list((sdir / "frames_sharp").glob("frame_*.jpg"))) if (sdir / "frames_sharp").exists() else 0
    sparse_0 = sdir / "nerfstudio" / "colmap" / "sparse" / "0"
    if not sparse_0.exists():
        sparse_0 = sdir / "colmap" / "sparse" / "0"

    n_sparse_pts = _count_sparse_points3d(sparse_0) if sparse_0.exists() else 0
    n_reg = count_colmap_images(sparse_0) if sparse_0.exists() else 0

    pose_json = out_dir / "pose_diagnostics.json"
    diag_dict: dict[str, Any] | None = None
    if pose_json.exists():
        try:
            diag_dict = json.loads(pose_json.read_text(encoding="utf-8"))
        except Exception:
            diag_dict = None

    if diag_dict is None and (sparse_0 / "images.bin").exists():
        try:
            recs = read_images_bin(sparse_0 / "images.bin")
            n_reg = len(recs)
            if len(recs) >= 3:
                centers = np.array([-R.T @ t for _name, _cid, R, t in recs], dtype=np.float64)
                c_mean = centers.mean(axis=0)
                up = orbit_normal(centers)
                if up is None:
                    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                up = up / max(float(np.linalg.norm(up)), 1.0e-12)
                rel = centers - c_mean[None, :]
                ref_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                if abs(float(np.dot(ref_v, up))) > 0.9:
                    ref_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                e1 = np.cross(up, ref_v)
                e1 /= max(float(np.linalg.norm(e1)), 1.0e-12)
                e2 = np.cross(up, e1)
                thetas = np.sort(np.mod(np.degrees(np.arctan2(rel @ e2, rel @ e1)), 360.0))
                gaps = np.empty(len(thetas), dtype=np.float64)
                gaps[:-1] = np.diff(thetas)
                gaps[-1] = (thetas[0] + 360.0) - thetas[-1]
                max_gap = float(np.max(gaps))
                theta_cov = max(0.0, 360.0 - max_gap)
                radii = np.linalg.norm(rel, axis=1)
                r_var = float(np.std(radii) / max(float(np.mean(radii)), 1.0e-12))
                diag_dict = {
                    "theta_cov_deg": round(theta_cov, 1),
                    "elevation_span_deg": None,
                    "radius_profile": "high_var" if r_var > 0.25 else "constant",
                    "pose_collapse": theta_cov < 120.0 or r_var > 0.45,
                    "num_pruned_cameras": 0,
                }
        except Exception:
            pass

    return {
        "registered": n_reg,
        "total_frames": n_frames,
        "reg_ratio": round(n_reg / float(max(n_frames, 1)), 3),
        "sparse_points_3d": n_sparse_pts,
        "theta_cov_deg": diag_dict.get("theta_cov_deg") if diag_dict else None,
        "elevation_span_deg": diag_dict.get("elevation_span_deg") if diag_dict else None,
        "radius_profile": diag_dict.get("radius_profile") if diag_dict else None,
        "pose_collapse": diag_dict.get("pose_collapse") if diag_dict else None,
        "num_pruned": diag_dict.get("num_pruned_cameras") if diag_dict else None,
    }


def _diagnose_points(sdir: Path, out_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    e = cfg["mesh_export"]
    fused_ply = sdir / "nerfstudio" / "dense" / "fused.ply"
    out_ply = out_dir / "point_cloud.ply"
    clean_ply = out_dir / "point_cloud_clean.ply"

    def _ply_count(p: Path) -> int:
        if not p.exists():
            return 0
        try:
            pc = o3d.io.read_point_cloud(str(p))
            return int(len(pc.points))
        except Exception:
            return 0

    n_fused = _ply_count(fused_ply)
    n_raw = _ply_count(out_ply)
    n_clean = _ply_count(clean_ply)

    # Read-only simulation of Step 4 filtering stages on point_cloud.ply
    n_sor = n_ror = n_dbscan = n_vox = 0
    if out_ply.exists() and n_raw > 0:
        try:
            pc = load_gaussian_ply(out_ply, opacity_min=float(e["gaussian_opacity_min"]))
            pts = np.asarray(pc.points)
            if len(pts) > 0:
                diag = robust_diag(pts)
                pc_sor, _ = pc.remove_statistical_outlier(nb_neighbors=int(e["stat_nb"]), std_ratio=float(e["stat_ratio"]))
                n_sor = len(pc_sor.points)
                if n_sor > 0:
                    pc_ror, _ = pc_sor.remove_radius_outlier(
                        nb_points=int(e["rad_nb"]),
                        radius=max(float(e["rad_radius_frac"]) * diag, 1.0e-6),
                    )
                    n_ror = len(pc_ror.points)
                if n_ror >= 100:
                    eps = max(float(e["cluster_eps_frac"]) * diag, 1.0e-6)
                    labels = np.array(pc_ror.cluster_dbscan(eps=eps, min_points=int(e["cluster_min_points"]), print_progress=False))
                    if np.any(labels >= 0):
                        counts = np.bincount(labels[labels >= 0])
                        n_dbscan = int(np.max(counts))
                    else:
                        n_dbscan = 0
                else:
                    n_dbscan = n_ror
                if n_ror > 0 and float(e.get("voxel_frac", 0.0)) > 0.0:
                    pc_v = pc_ror.voxel_down_sample(max(float(e["voxel_frac"]) * diag, 1.0e-6))
                    n_vox = len(pc_v.points)
        except Exception:
            pass

    adapt_path = out_dir / "adaptive_params.json"
    adapt = json.loads(adapt_path.read_text(encoding="utf-8")) if adapt_path.exists() else None
    conf_path = out_dir / "point_confidence.npy"
    conf_mean = None
    if conf_path.exists():
        try:
            c = np.load(str(conf_path))
            conf_mean = round(float(np.mean(c)), 3) if len(c) else None
        except Exception:
            pass

    return {
        "fused_ply_pts": n_fused,
        "point_cloud_ply_pts": n_raw,
        "after_sor": n_sor,
        "after_ror": n_ror,
        "largest_dbscan": n_dbscan,
        "after_voxel": n_vox,
        "point_cloud_clean_pts": n_clean,
        "point_conf_mean": conf_mean,
        "bic_regions": [r["model_type"] for r in adapt.get("regions", [])] if adapt else [],
    }


def _diagnose_mesh(sample_name: str, out_dir: Path) -> dict[str, Any]:
    cand_paths = [
        out_dir / f"{sample_name}_refined.obj",
        out_dir / "mesh_refined.obj",
        out_dir / f"{sample_name}.obj",
        out_dir / "mesh_raw.obj",
    ]
    mesh_path = next((p for p in cand_paths if p.exists()), None)
    if mesh_path is None:
        return {"mesh_file": None}

    mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=False)
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.triangles, dtype=np.int32)
    n_v, n_f = len(v), len(f)
    if n_v == 0 or n_f == 0:
        return {"mesh_file": mesh_path.name, "verts": 0, "tris": 0}

    # Unique undirected edges for Euler characteristic chi = V - E + F
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    edges = np.vstack([e01, e12, e20])
    n_e = int(len(np.unique(edges, axis=0)))
    chi = n_v - n_e + n_f

    wt = bool(mesh.is_watertight())
    nm_e = int(len(mesh.get_non_manifold_edges(allow_boundary_edges=True)))
    tri_clusters, _, _ = mesh.cluster_connected_triangles()
    n_comps = int(len(np.unique(np.asarray(tri_clusters)))) if len(tri_clusters) else 0
    genus = (2 - chi) / 2.0 if (wt and n_comps == 1) else None

    ext = np.ptp(v, axis=0)
    flat_ratio = float(ext[2] / max(float(max(ext[0], ext[1])), 1.0e-9))
    loops = _extract_boundary_loops(f)

    return {
        "mesh_file": mesh_path.name,
        "verts": n_v,
        "tris": n_f,
        "comps": n_comps,
        "watertight": wt,
        "non_manifold_e": nm_e,
        "euler_chi": chi,
        "genus": genus,
        "extents": [round(float(x), 3) for x in ext],
        "z_flat_ratio": round(flat_ratio, 3),
        "num_boundary_loops": len(loops),
    }


def _classify_bottleneck(mask_d: dict[str, Any], pose_d: dict[str, Any], pts_d: dict[str, Any], mesh_d: dict[str, Any]) -> str:
    reasons: list[str] = []
    if mask_d["num_masks"] == 0 or mask_d["area_ratio_median"] < 0.01:
        reasons.append("mask_missing_or_empty")
    elif mask_d["num_empty_masks"] > 0.2 * max(mask_d["num_masks"], 1):
        reasons.append("mask_many_empty")
    if pose_d["registered"] < 3 or pose_d["reg_ratio"] < 0.5:
        reasons.append("pose_low_registration")
    elif pose_d.get("pose_collapse"):
        reasons.append("pose_collapse")
    if pts_d["point_cloud_ply_pts"] < 1500:
        reasons.append("dense_very_sparse")
    elif pts_d["after_ror"] < 0.25 * max(pts_d["point_cloud_ply_pts"], 1):
        reasons.append("filter_over_pruning")
    if mesh_d.get("mesh_file") is None or mesh_d.get("verts", 0) == 0:
        reasons.append("mesh_missing")
    else:
        if mesh_d.get("z_flat_ratio", 1.0) < 0.15:
            reasons.append("mesh_flat_sheet")
        if not mesh_d.get("watertight", False):
            reasons.append(f"mesh_open({mesh_d.get('num_boundary_loops', 0)}_loops)")
    return ", ".join(reasons) if reasons else "ok"


def diagnose_sample(sample_name: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg_all = cfg or load_config()
    sdir = paths.sample_dir(sample_name)
    out_dir = paths.output_dir(sample_name)
    alpha = float(cfg_all.get("adaptive", {}).get("alpha", 0.01))

    mask_d = _diagnose_masks(sdir, out_dir, alpha)
    pose_d = _diagnose_poses(sdir, out_dir, cfg_all)
    pts_d = _diagnose_points(sdir, out_dir, cfg_all)
    mesh_d = _diagnose_mesh(sample_name, out_dir)
    bottleneck = _classify_bottleneck(mask_d, pose_d, pts_d, mesh_d)

    return {
        "sample": sample_name,
        "mask": mask_d,
        "pose": pose_d,
        "points": pts_d,
        "mesh": mesh_d,
        "bottleneck": bottleneck,
    }


def _print_table(reports: list[dict[str, Any]]) -> None:
    hdr = (
        f"{'Sample':<10} | {'Masks(holes)':<13} | {'MaskArea(min/med/max)':<21} | "
        f"{'Pose(reg/tot,sp3D,cov)':<24} | {'Pts(raw->SOR->ROR->clean)':<27} | "
        f"{'Mesh(V,wt,chi,g,loops,ext)':<38} | {'Bottleneck'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in reports:
        m, p, pt, ms = r["mask"], r["pose"], r["points"], r["mesh"]
        m_str = f"{m['num_masks']}/{m['num_frames_sharp']}(h={m['frames_with_interior_holes']})"
        ma_str = f"{m['area_ratio_min']:.2f}/{m['area_ratio_median']:.2f}/{m['area_ratio_max']:.2f}"
        cov_s = f"{p['theta_cov_deg']:.0f}d" if p["theta_cov_deg"] is not None else "n/a"
        p_str = f"{p['registered']}/{p['total_frames']},{p['sparse_points_3d']},{cov_s}"
        pt_str = f"{pt['point_cloud_ply_pts']}->{pt['after_sor']}->{pt['after_ror']}->{pt['point_cloud_clean_pts']}"
        if ms.get("mesh_file"):
            g_s = f"{ms['genus']:.1f}" if ms.get("genus") is not None else "-"
            ext_s = "x".join(f"{x:.2f}" for x in ms.get("extents", []))
            ms_str = f"V={ms['verts']},wt={int(ms['watertight'])},X={ms['euler_chi']},g={g_s},L={ms['num_boundary_loops']},{ext_s}"
        else:
            ms_str = "no_mesh"
        print(f"{r['sample']:<10} | {m_str:<13} | {ma_str:<21} | {p_str:<24} | {pt_str:<27} | {ms_str:<38} | {r['bottleneck']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only diagnostic table for nckh_2 samples.")
    ap.add_argument("samples", nargs="*", help="Sample names under data/samples/ and outputs/")
    ap.add_argument("--all", action="store_true", help="Diagnose all samples found in data/samples/ and outputs/")
    ap.add_argument("--json", action="store_true", help="Print full JSON output")
    args = ap.parse_args()

    cfg = load_config()
    names: list[str] = list(args.samples)
    if args.all or not names:
        found: set[str] = set()
        for root in (paths.SAMPLES_DIR, paths.OUTPUTS_DIR):
            if root.exists():
                for d in root.iterdir():
                    if d.is_dir():
                        found.add(d.name)
        names = sorted(found)

    reports = [diagnose_sample(name, cfg) for name in names]
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        _print_table(reports)


if __name__ == "__main__":
    main()
