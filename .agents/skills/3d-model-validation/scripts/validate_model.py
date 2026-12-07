#!/usr/bin/env python3
"""Non-destructive RGB-to-3D mesh and point-cloud validator."""
from __future__ import annotations

import argparse
import html
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

try:
    import open3d as o3d
except Exception:
    o3d = None


def load_thresholds(path: Path | None) -> dict:
    defaults = {
        "max_degenerate_face_ratio": 0.001,
        "warning_component_count": 2,
        "max_pointcloud_outlier_ratio": 0.10,
        "max_sampled_chamfer_mean": None,
        "max_sampled_hausdorff": None,
        "pointcloud_max_points": 200000,
        "mesh_sample_points": 100000,
        "random_seed": 42,
    }
    if path and path.exists():
        defaults.update(json.loads(path.read_text(encoding="utf-8")))
    return defaults


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh", process=True)
    if isinstance(loaded, trimesh.Scene):
        geometries = [g for g in loaded.geometry.values()
                      if isinstance(g, trimesh.Trimesh) and len(g.faces)]
        if not geometries:
            raise ValueError("No triangle mesh found in scene")
        loaded = trimesh.util.concatenate(geometries)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) == 0 or len(loaded.faces) == 0:
        raise ValueError("Input does not contain a usable triangle mesh")
    return loaded


def load_point_cloud(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".ply", ".pcd"} and o3d is not None:
        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points, dtype=np.float64)
    else:
        loaded = trimesh.load(str(path), process=False)
        if hasattr(loaded, "vertices"):
            points = np.asarray(loaded.vertices, dtype=np.float64)
        else:
            points = np.asarray(loaded, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("Could not read point coordinates (expected Nx3)")
    points = points[:, :3]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise ValueError("Point cloud has no finite points")
    return points


def bbox(points: np.ndarray) -> dict:
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    dims = hi - lo
    return {
        "min": lo.tolist(),
        "max": hi.tolist(),
        "dimensions": dims.tolist(),
        "diagonal": float(np.linalg.norm(dims)),
    }


def sample_rows(points: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) <= limit:
        return points
    idx = rng.choice(len(points), size=limit, replace=False)
    return points[idx]


def point_cloud_metrics(points: np.ndarray, cfg: dict, rng) -> dict:
    pts = sample_rows(points, int(cfg["pointcloud_max_points"]), rng)
    result = {"point_count": int(len(points)), "analyzed_point_count": int(len(pts)),
              "bounding_box": bbox(pts)}
    if len(pts) >= 3:
        tree = cKDTree(pts)
        distances, _ = tree.query(pts, k=2, workers=-1)
        nn = distances[:, 1]
        result["nearest_neighbor_distance"] = {
            "mean": float(np.mean(nn)), "median": float(np.median(nn)),
            "p95": float(np.percentile(nn, 95)), "max": float(np.max(nn))
        }
        # Statistical outlier screening: points beyond mean + 2 standard deviations
        # of their local nearest-neighbor distances. This is a heuristic, not a diagnosis.
        cutoff = float(np.mean(nn) + 2.0 * np.std(nn))
        result["statistical_outlier_screen"] = {
            "method": "nearest-neighbor distance > mean + 2*std",
            "threshold": cutoff,
            "outlier_count": int(np.sum(nn > cutoff)),
            "outlier_ratio": float(np.mean(nn > cutoff))
        }
    else:
        result["nearest_neighbor_distance"] = None
        result["statistical_outlier_screen"] = None
    return result


def mesh_metrics(mesh: trimesh.Trimesh, cfg: dict) -> dict:
    areas = np.asarray(mesh.area_faces)
    scale = max(float(mesh.scale), 1.0)
    degenerate = areas <= (1e-12 * scale * scale)
    try:
        components = mesh.split(only_watertight=False)
        component_count = len(components)
    except Exception:
        component_count = None

    result = {
        "vertex_count": int(len(mesh.vertices)),
        "triangle_count": int(len(mesh.faces)),
        "bounding_box": bbox(np.asarray(mesh.vertices)),
        "surface_area": float(mesh.area),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "euler_number": int(mesh.euler_number),
        "connected_component_count": component_count,
        "degenerate_triangle_count": int(np.sum(degenerate)),
        "degenerate_triangle_ratio": float(np.mean(degenerate)) if len(degenerate) else 0.0,
        "volume": float(mesh.volume) if mesh.is_watertight else None,
        "volume_note": "Reported only for watertight mesh; still depends on valid orientation and units."
    }
    return result


def distance_summary(source: np.ndarray, target: np.ndarray) -> dict:
    tree = cKDTree(target)
    distances, _ = tree.query(source, k=1, workers=-1)
    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "p95": float(np.percentile(distances, 95)),
        "max": float(np.max(distances)),
    }


def compare_cloud_mesh(points: np.ndarray, mesh: trimesh.Trimesh, cfg: dict, rng) -> dict:
    cloud = sample_rows(points, int(cfg["pointcloud_max_points"]), rng)
    sampled_mesh, _ = trimesh.sample.sample_surface(
        mesh, int(cfg["mesh_sample_points"]), seed=int(cfg["random_seed"])
    )
    cloud_to_mesh_samples = distance_summary(cloud, sampled_mesh)
    mesh_to_cloud = distance_summary(sampled_mesh, cloud)
    return {
        "method": "nearest-neighbor distances between source points and uniformly sampled mesh surface",
        "pointcloud_to_mesh_sampled": cloud_to_mesh_samples,
        "mesh_to_pointcloud_sampled": mesh_to_cloud,
        "symmetric_chamfer_style_mean": cloud_to_mesh_samples["mean"] + mesh_to_cloud["mean"],
        "sampled_hausdorff_estimate": max(cloud_to_mesh_samples["max"], mesh_to_cloud["max"]),
        "caveat": "Approximation; sensitive to sampling density, noise, missing data, alignment and coordinate scale."
    }


def build_report(mesh_path: Path, cloud_path: Path | None, cfg: dict) -> dict:
    rng = np.random.default_rng(int(cfg["random_seed"]))
    mesh = load_mesh(mesh_path)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"mesh": str(mesh_path.resolve()),
                   "point_cloud": str(cloud_path.resolve()) if cloud_path else None},
        "mesh": mesh_metrics(mesh, cfg),
        "point_cloud": None,
        "comparison": None,
        "checks": [],
        "summary": {"status": "PASS", "issues": []}
    }

    m = report["mesh"]
    if m["triangle_count"] == 0:
        report["summary"]["status"] = "FAIL"
        report["summary"]["issues"].append("Mesh has no triangles.")
    if m["degenerate_triangle_ratio"] > float(cfg["max_degenerate_face_ratio"]):
        report["summary"]["status"] = "WARNING"
        report["summary"]["issues"].append("Degenerate triangle ratio exceeds configured threshold.")
    if m["connected_component_count"] is not None and m["connected_component_count"] >= int(cfg["warning_component_count"]):
        report["summary"]["status"] = "WARNING"
        report["summary"]["issues"].append("Mesh contains multiple connected components; inspect whether these are expected.")
    if not m["winding_consistent"]:
        report["summary"]["status"] = "WARNING"
        report["summary"]["issues"].append("Mesh winding is not consistent.")
    if not m["watertight"]:
        report["summary"]["issues"].append("Mesh is not watertight. This is not automatically a defect for open architectural surfaces.")

    if cloud_path:
        points = load_point_cloud(cloud_path)
        report["point_cloud"] = point_cloud_metrics(points, cfg, rng)
        report["comparison"] = compare_cloud_mesh(points, mesh, cfg, rng)
        outlier = report["point_cloud"]["statistical_outlier_screen"]
        if outlier and outlier["outlier_ratio"] > float(cfg["max_pointcloud_outlier_ratio"]):
            report["summary"]["status"] = "WARNING"
            report["summary"]["issues"].append("Point-cloud nearest-neighbor outlier screen exceeds configured threshold.")
        chamfer_limit = cfg.get("max_sampled_chamfer_mean")
        if chamfer_limit is not None and report["comparison"]["symmetric_chamfer_style_mean"] > float(chamfer_limit):
            report["summary"]["status"] = "WARNING"
            report["summary"]["issues"].append("Sampled Chamfer-style mean exceeds configured threshold.")
        hausdorff_limit = cfg.get("max_sampled_hausdorff")
        if hausdorff_limit is not None and report["comparison"]["sampled_hausdorff_estimate"] > float(hausdorff_limit):
            report["summary"]["status"] = "WARNING"
            report["summary"]["issues"].append("Sampled Hausdorff estimate exceeds configured threshold.")

    if not report["summary"]["issues"]:
        report["summary"]["issues"].append("No configured screening issue detected. This is not a guarantee of geometric accuracy.")
    report["checks"] = [
        {"name": "mesh_load", "status": "PASS"},
        {"name": "mesh_topology", "status": "WARNING" if (not m["watertight"] or not m["winding_consistent"]) else "PASS"},
        {"name": "degenerate_triangles", "status": "WARNING" if m["degenerate_triangle_ratio"] > float(cfg["max_degenerate_face_ratio"]) else "PASS"},
        {"name": "point_cloud_comparison", "status": "PASS" if cloud_path else "SKIPPED"}
    ]
    return report


def write_html(report: dict, path: Path) -> None:
    status = html.escape(report["summary"]["status"])
    rows = []
    def add_rows(prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    add_rows(prefix + k + ".", v)
                else:
                    rows.append(f"<tr><td>{html.escape(prefix + k)}</td><td>{html.escape(str(v))}</td></tr>")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                add_rows(prefix + f"[{i}].", v)
        else:
            rows.append(f"<tr><td>{html.escape(prefix.rstrip('.'))}</td><td>{html.escape(str(obj))}</td></tr>")
    for section in ("mesh", "point_cloud", "comparison"):
        if report.get(section) is not None:
            add_rows(section + ".", report[section])
    issues = "".join(f"<li>{html.escape(x)}</li>" for x in report["summary"]["issues"])
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>3D Model Validation Report</title>
<style>body{{font:15px Segoe UI,Arial;margin:32px;color:#222}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:8px;text-align:left}}th{{background:#f3f3f3}}.status{{font-weight:bold;padding:8px;border:1px solid #aaa;display:inline-block}}</style>
<h1>3D Model Validation Report</h1><p class="status">Status: {status}</p>
<h2>Summary</h2><ul>{issues}</ul><h2>Metrics</h2>
<table><tr><th>Metric</th><th>Value</th></tr>{''.join(rows)}</table>
<p><small>Sampling-based screening only. Not a certification of metric accuracy.</small></p></html>"""
    path.write_text(doc, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate an RGB-to-3D mesh and optional source point cloud.")
    parser.add_argument("--mesh", required=True, help="Input mesh: OBJ/PLY/STL/GLB")
    parser.add_argument("--point-cloud", help="Optional source point cloud: PLY/PCD/XYZ")
    parser.add_argument("--output", default="validation_report", help="Output directory")
    parser.add_argument("--config", help="Optional JSON thresholds file")
    args = parser.parse_args()

    mesh_path = Path(args.mesh)
    cloud_path = Path(args.point_cloud) if args.point_cloud else None
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if not mesh_path.is_file():
        print(f"ERROR: mesh file not found: {mesh_path}", file=sys.stderr)
        return 2
    if cloud_path and not cloud_path.is_file():
        print(f"ERROR: point cloud file not found: {cloud_path}", file=sys.stderr)
        return 2

    try:
        cfg = load_thresholds(Path(args.config) if args.config else None)
        report = build_report(mesh_path, cloud_path, cfg)
        (out / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_html(report, out / "validation_report.html")
        print(f"Validation status: {report['summary']['status']}")
        for issue in report["summary"]["issues"]:
            print(f"- {issue}")
        print(f"Reports: {out.resolve()}")
        return {"PASS": 0, "WARNING": 1, "FAIL": 2}[report["summary"]["status"]]
    except Exception as exc:
        error = {"status": "FAIL", "error": str(exc), "traceback": traceback.format_exc()}
        (out / "validation_error.json").write_text(json.dumps(error, indent=2), encoding="utf-8")
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
