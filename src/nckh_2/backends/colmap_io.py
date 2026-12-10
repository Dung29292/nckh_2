"""Read and analyze COLMAP camera poses (binary/text) and Nerfstudio transforms.json."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from nckh_2.backends.adaptive import MAD_TO_SIGMA, chi2_radius
from nckh_2.core import paths

_COLMAP_MODEL_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = qvec
    return np.array([
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
    ], dtype=np.float64)


def read_cameras_bin(path: Path) -> dict[int, tuple[int, int, np.ndarray]]:
    cams: dict[int, tuple[int, int, np.ndarray]] = {}
    with path.open("rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, n_params = _COLMAP_MODEL_PARAMS.get(model_id, ("PINHOLE", 4))
            params = struct.unpack(f"<{n_params}d", f.read(8 * n_params))
            if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            cams[cam_id] = (int(width), int(height), K)
    return cams


def read_cameras_bin_full(path: Path) -> dict[int, dict[str, Any]]:
    """Read COLMAP cameras.bin including camera model name, intrinsics K, and OpenCV distortion coefficients."""
    cams: dict[int, dict[str, Any]] = {}
    with path.open("rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, n_params = _COLMAP_MODEL_PARAMS.get(model_id, ("PINHOLE", 4))
            params = struct.unpack(f"<{n_params}d", f.read(8 * n_params))
            is_fisheye = "FISHEYE" in model_name

            if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
                fx = fy = float(params[0])
                cx, cy = float(params[1]), float(params[2])
            else:
                fx, fy, cx, cy = float(params[0]), float(params[1]), float(params[2]), float(params[3])

            if model_name == "SIMPLE_RADIAL":
                dist = np.array([params[3], 0.0, 0.0, 0.0], dtype=np.float64)
            elif model_name == "RADIAL":
                dist = np.array([params[3], params[4], 0.0, 0.0], dtype=np.float64)
            elif model_name == "OPENCV":
                dist = np.array([params[4], params[5], params[6], params[7]], dtype=np.float64)
            elif model_name == "FULL_OPENCV":
                dist = np.array(params[4:12], dtype=np.float64)
            elif model_name == "OPENCV_FISHEYE":
                dist = np.array([params[4], params[5], params[6], params[7]], dtype=np.float64)
            elif model_name == "SIMPLE_RADIAL_FISHEYE":
                dist = np.array([params[3], 0.0, 0.0, 0.0], dtype=np.float64)
            elif model_name == "RADIAL_FISHEYE":
                dist = np.array([params[3], params[4], 0.0, 0.0], dtype=np.float64)
            else:
                dist = np.zeros(4, dtype=np.float64)

            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            cams[int(cam_id)] = {
                "model_name": model_name,
                "width": int(width),
                "height": int(height),
                "K": K,
                "dist_coeffs": dist,
                "is_fisheye": is_fisheye,
            }
    return cams


def undistort_mask_to_camera(
    mask: np.ndarray,
    raw_cam: dict[str, Any],
    undist_cam: dict[str, Any] | None = None,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Undistort a binary/grayscale mask from raw distorted camera geometry to COLMAP undistorted pinhole geometry.

    Uses ``cv2.initUndistortRectifyMap`` (or ``cv2.fisheye.initUndistortRectifyMap`` for fisheye models)
    with ``cv2.INTER_NEAREST`` so binary mask edges remain crisp and pixel-aligned with
    ``dense/images/*.jpg`` across lens distortion and resolution changes.
    """
    import cv2

    hm, wm = mask.shape[:2]
    raw_w = max(int(raw_cam["width"]), 1)
    raw_h = max(int(raw_cam["height"]), 1)
    K_raw = np.asarray(raw_cam["K"], dtype=np.float64).copy()
    if (wm, hm) != (raw_w, raw_h):
        sx = float(wm) / float(raw_w)
        sy = float(hm) / float(raw_h)
        K_raw[0, 0] *= sx
        K_raw[0, 2] *= sx
        K_raw[1, 1] *= sy
        K_raw[1, 2] *= sy

    if undist_cam is not None:
        uw = max(int(undist_cam["width"]), 1)
        uh = max(int(undist_cam["height"]), 1)
        K_new = np.asarray(undist_cam["K"], dtype=np.float64).copy()
    else:
        uw, uh = wm, hm
        K_new = K_raw.copy()

    if target_size is not None:
        tw, th = max(int(target_size[0]), 1), max(int(target_size[1]), 1)
        if (tw, th) != (uw, uh):
            sx_u = float(tw) / float(uw)
            sy_u = float(th) / float(uh)
            K_new[0, 0] *= sx_u
            K_new[0, 2] *= sx_u
            K_new[1, 1] *= sy_u
            K_new[1, 2] *= sy_u
            uw, uh = tw, th

    dist = np.asarray(raw_cam["dist_coeffs"], dtype=np.float64)
    is_fisheye = bool(raw_cam.get("is_fisheye", False))
    if is_fisheye:
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K_raw, dist[:4], np.eye(3, dtype=np.float64), K_new, (uw, uh), cv2.CV_32FC1
        )
    else:
        map1, map2 = cv2.initUndistortRectifyMap(
            K_raw, dist, None, K_new, (uw, uh), cv2.CV_32FC1
        )
    return cv2.remap(
        mask,
        map1,
        map2,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def read_images_bin(path: Path) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    records: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    with path.open("rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            data = struct.unpack("<idddddddi", f.read(64))
            qvec = np.array(data[1:5], dtype=np.float64)
            tvec = np.array(data[5:8], dtype=np.float64)
            cam_id = int(data[8])
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch in (b"", b"\x00"):
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8", errors="replace")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(num_pts2d * 24, 1)
            records.append((name, cam_id, qvec_to_rotmat(qvec), tvec))
    return records


def read_images_bin_full(path: Path) -> list[tuple[str, int, np.ndarray, np.ndarray, int]]:
    """Read COLMAP images.bin including 3D inlier track count per registered image."""
    records: list[tuple[str, int, np.ndarray, np.ndarray, int]] = []
    with path.open("rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            data = struct.unpack("<idddddddi", f.read(64))
            qvec = np.array(data[1:5], dtype=np.float64)
            tvec = np.array(data[5:8], dtype=np.float64)
            cam_id = int(data[8])
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch in (b"", b"\x00"):
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8", errors="replace")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            if num_pts2d > 0:
                raw_pts = f.read(num_pts2d * 24)
                # Each 2D observation is (double x, double y, int64 point3D_id); valid if point3D_id != -1
                arr = np.frombuffer(raw_pts, dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")]))
                n_inliers = int(np.sum(arr["pid"] >= 0))
            else:
                n_inliers = 0
            records.append((name, cam_id, qvec_to_rotmat(qvec), tvec, n_inliers))
    return records


@dataclasses.dataclass
class CameraPoseRecord:
    """Registered camera pose in COLMAP world coordinates."""

    name: str
    camera_id: int
    R: np.ndarray
    t: np.ndarray
    center: np.ndarray
    view_dir: np.ndarray
    num_inliers_3d: int = 0


@dataclasses.dataclass
class TrajectoryDiagnostics:
    """Spherical trajectory and orbit quality diagnostics derived from SfM poses."""

    num_poses: int
    theta_cov_deg: float
    max_angular_gap_deg: float
    elevation_span_deg: float
    elev_min_deg: float
    elev_max_deg: float
    is_multi_elevation: bool
    has_significant_gap: bool
    radius_profile: str
    d_var_before: float
    d_var_after: float
    up_axis: np.ndarray
    target_center: np.ndarray
    pruned_cameras: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_poses": int(self.num_poses),
            "theta_cov_deg": round(float(self.theta_cov_deg), 2),
            "max_angular_gap_deg": round(float(self.max_angular_gap_deg), 2),
            "elevation_span_deg": round(float(self.elevation_span_deg), 2),
            "elev_min_deg": round(float(self.elev_min_deg), 2),
            "elev_max_deg": round(float(self.elev_max_deg), 2),
            "is_multi_elevation": bool(self.is_multi_elevation),
            "has_significant_gap": bool(self.has_significant_gap),
            "radius_profile": str(self.radius_profile),
            "d_var_before": round(float(self.d_var_before), 4),
            "d_var_after": round(float(self.d_var_after), 4),
            "up_axis": [round(float(v), 6) for v in self.up_axis],
            "target_center": [round(float(v), 6) for v in self.target_center],
            "pruned_cameras": list(self.pruned_cameras),
            "warnings": list(self.warnings),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _estimate_ray_intersection_target(poses: list[CameraPoseRecord]) -> np.ndarray:
    """Compute least-squares closest point to all camera optical axes."""
    if not poses:
        return np.zeros(3, dtype=np.float64)
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for p in poses:
        v = np.asarray(p.view_dir, dtype=np.float64)
        vn = float(np.linalg.norm(v))
        if vn < 1.0e-12:
            continue
        v = v / vn
        P = eye - np.outer(v, v)
        c = np.asarray(p.center, dtype=np.float64)
        A += P
        b += P @ c
    try:
        cond = float(np.linalg.cond(A))
        if cond < 1.0e6:
            return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        pass
    return np.mean([p.center for p in poses], axis=0)


def estimate_elevation_invariant_up(
    poses: list[CameraPoseRecord],
    target: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate the canonical +Z upright axis from camera poses (invariant to multi-elevation domes).

    Combines three complementary geometric cues without relying on object shape:
      1. Real SfM camera world up-vectors (-R^T [0, 1, 0]) when non-identity rotations are available
         and mutually consistent across views.
      2. Orbit-plane normal (smallest PCA eigenvector) when cameras lie on a single nearly coplanar ring
         (handles partial arcs such as 210 deg without dome bias).
      3. Spherical elevation pole (mean unit ray from target to camera centers) for multi-elevation domes
         spanning 0 -> 45 -> 90 deg where single-plane PCA breaks down.
    """
    if not poses:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    centers = np.asarray([p.center for p in poses], dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64) if target is not None else _estimate_ray_intersection_target(poses)
    rays = centers - tgt[None, :]
    ray_norms = np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1.0e-12)
    unit_rays = rays / ray_norms
    pole = np.mean(unit_rays, axis=0)
    pole_norm = float(np.linalg.norm(pole))

    # Cue 1: Camera world up-vectors (-R^T @ [0, 1, 0]) and right-axes (R^T @ [1, 0, 0])
    # for genuine COLMAP rotations (OpenCV +X right, +Y down, +Z forward).
    non_identity = sum(1 for p in poses if float(np.linalg.norm(p.R - np.eye(3))) > 1.0e-4)
    cam_up: np.ndarray | None = None
    right_up: np.ndarray | None = None
    if non_identity >= max(3, int(0.5 * len(poses))):
        ups = np.asarray([-(p.R.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)) for p in poses], dtype=np.float64)
        u_mean = np.mean(ups, axis=0)
        u_len = float(np.linalg.norm(u_mean))
        if u_len > 0.65:
            cam_up = u_mean / u_len
            # Trust consistent physical OpenCV camera up-vectors (-R^T @ [0,1,0]) directly;
            # never let a near-orthogonal or slightly negative-elevation pole invert cam_up.

        # Pitch- and partial-arc-invariant gravity axis: camera right-axis r_i = R_i^T [1,0,0]
        # remains perpendicular to true vertical regardless of downward camera pitch (0..90 deg)
        # or incomplete azimuth coverage (e.g., 80..150 deg partial arcs), provided camera roll is small.
        rights = np.asarray([p.R.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64) for p in poses], dtype=np.float64)
        M_r = (rights.T @ rights) / float(len(rights))
        ev_r, vec_r = np.linalg.eigh(M_r)
        if float(ev_r[1]) > 0.04 and (float(ev_r[0]) / max(float(ev_r[1]), 1.0e-12)) < 0.08:
            cand_r = vec_r[:, 0].copy()
            cand_r /= max(float(np.linalg.norm(cand_r)), 1.0e-12)
            sign_ref = cam_up if cam_up is not None else (pole if pole_norm > 1.0e-4 else u_mean)
            if float(np.linalg.norm(sign_ref)) > 1.0e-6 and float(np.dot(cand_r, sign_ref)) < 0.0:
                cand_r = -cand_r
            # Verify right-axis normal agrees with the camera hemisphere (never inverted or sideways)
            if cam_up is None or float(np.dot(cand_r, cam_up)) > 0.65:
                right_up = cand_r

    if len(centers) < 3:
        if right_up is not None:
            return right_up
        if cam_up is not None:
            return cam_up
        return (pole / pole_norm) if pole_norm > 1.0e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Check planarity of camera trajectory
    c_cent = centers - centers.mean(axis=0, keepdims=True)
    evals, evecs = np.linalg.eigh(np.cov(c_cent, rowvar=False))
    planarity = float(evals[0]) / max(float(evals[1]), 1.0e-12)

    # Cue 0: Crisp low-roll right-axis orthogonality (exact on pitched partial arcs & turntables)
    if right_up is not None:
        return right_up

    # Cue 1 & 2: For a nearly coplanar orbit ring (planarity < 0.08), the orbit-plane normal
    # is the exact table/turntable upright axis even when handheld cameras pitch downward 25-45 deg;
    # use cam_up to disambiguate sign and as fallback for non-planar / multi-elevation captures.
    if cam_up is not None:
        if planarity < 0.08:
            n_ring = evecs[:, 0].copy()
            if float(np.dot(n_ring, cam_up)) < 0.0:
                n_ring = -n_ring
            if float(np.dot(n_ring, cam_up)) > 0.65:
                return n_ring / max(float(np.linalg.norm(n_ring)), 1.0e-12)
        return cam_up

    # Cue 2: Nearly coplanar single-tier ring (works accurately even on partial 210 deg arcs)
    if planarity < 0.06:
        n_ring = evecs[:, 0].copy()
        if pole_norm > 1.0e-6 and float(np.dot(n_ring, pole)) < 0.0:
            n_ring = -n_ring
        return n_ring / max(float(np.linalg.norm(n_ring)), 1.0e-12)

    # Cue 3: Multi-elevation dome -> spherical elevation pole (mean unit radial vector)
    if pole_norm > 1.0e-6:
        return pole / pole_norm
    return evecs[:, 0] / max(float(np.linalg.norm(evecs[:, 0])), 1.0e-12)


def analyze_spherical_trajectory(
    poses: list[CameraPoseRecord],
    cfg_diag: dict[str, Any] | None = None,
    cfg_adapt: dict[str, Any] | None = None,
) -> TrajectoryDiagnostics:
    """Analyze camera orbit coverage, elevation span, and abrupt radial SfM outliers.

    Uses branch-cut-free Largest Angular Gap for azimuth coverage and local temporal
    median + MAD chi-square statistics to distinguish smooth spiral captures from
    abrupt SfM pose-collapse outliers.
    """
    d_cfg = cfg_diag or {}
    a_cfg = cfg_adapt or {}
    alpha = float(a_cfg.get("alpha", 0.01))
    gap_warn_deg = float(d_cfg.get("max_angular_gap_warn_deg", 60.0))
    multi_elev_thr = float(d_cfg.get("multi_elevation_span_deg", 20.0))
    narrow_elev_thr = float(d_cfg.get("narrow_elevation_warn_deg", 8.0))
    smooth_var_thr = float(d_cfg.get("smooth_radius_var_thr", 0.10))
    local_win = max(2, int(d_cfg.get("radial_local_window", 3)))
    radial_sigma_mult = float(d_cfg.get("radial_outlier_sigma_mult", chi2_radius(1, alpha)))

    n = len(poses)
    if n == 0:
        return TrajectoryDiagnostics(
            num_poses=0,
            theta_cov_deg=0.0,
            max_angular_gap_deg=360.0,
            elevation_span_deg=0.0,
            elev_min_deg=0.0,
            elev_max_deg=0.0,
            is_multi_elevation=False,
            has_significant_gap=True,
            radius_profile="empty",
            d_var_before=0.0,
            d_var_after=0.0,
            up_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            target_center=np.zeros(3, dtype=np.float64),
            pruned_cameras=[],
            warnings=["no_registered_poses"],
        )

    target = _estimate_ray_intersection_target(poses)
    up_axis = estimate_elevation_invariant_up(poses, target=target)
    up_axis = up_axis / max(float(np.linalg.norm(up_axis)), 1.0e-12)

    centers = np.asarray([p.center for p in poses], dtype=np.float64)
    vecs = centers - target[None, :]
    radii = np.linalg.norm(vecs, axis=1)
    unit_vecs = vecs / np.maximum(radii[:, None], 1.0e-12)

    # Build orthonormal horizontal basis (u1, u2) perpendicular to up_axis
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(up_axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u1 = np.cross(up_axis, ref)
    u1 /= max(float(np.linalg.norm(u1)), 1.0e-12)
    u2 = np.cross(up_axis, u1)

    # Elevation angles in [-90, 90] deg
    elev_rad = np.arcsin(np.clip(unit_vecs @ up_axis, -1.0, 1.0))
    elev_deg = np.degrees(elev_rad)
    elev_min = float(np.min(elev_deg))
    elev_max = float(np.max(elev_deg))
    elev_span = elev_max - elev_min
    is_multi_elev = elev_span >= multi_elev_thr

    # Azimuth angles in [0, 360) deg (exclude near-polar views > 80 deg from azimuth gap)
    from nckh_2.backends.geometry import compute_circular_angle_span_deg

    non_polar = np.abs(elev_deg) < 80.0
    az_vecs = vecs[non_polar] if int(np.sum(non_polar)) >= 3 else vecs
    az_deg = np.degrees(np.arctan2(az_vecs @ u2, az_vecs @ u1))
    theta_cov, max_gap = compute_circular_angle_span_deg(az_deg)
    has_sig_gap = max_gap >= gap_warn_deg

    # Distinguish smooth variable-radius trajectories (e.g., spiral-in) from abrupt radial outliers
    r_mean = float(np.mean(radii))
    d_var_before = float(np.std(radii) / max(r_mean, 1.0e-12))

    pruned_indices: set[int] = set()
    if n >= 2 * local_win + 1:
        local_med = np.empty(n, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - local_win)
            hi = min(n, i + local_win + 1)
            nbrs = [radii[j] for j in range(lo, hi) if j != i]
            local_med[i] = float(np.median(nbrs))
        local_res = np.abs(radii - local_med)
        med_res = float(np.median(local_res))
        mad_res = float(np.median(np.abs(local_res - med_res)))
        sigma_res = max(MAD_TO_SIGMA * mad_res, 0.03 * r_mean)
        # Also require relative jump > 25% from local neighbor median so gentle spirals are never pruned
        thr = np.maximum(med_res + radial_sigma_mult * sigma_res, 0.25 * local_med)
        outlier_mask = local_res > thr
        pruned_indices = set(int(i) for i in np.nonzero(outlier_mask)[0])

    pruned_cameras = [poses[i].name for i in sorted(pruned_indices)]
    kept_radii = np.array([radii[i] for i in range(n) if i not in pruned_indices], dtype=np.float64)
    if len(kept_radii) > 0:
        d_var_after = float(np.std(kept_radii) / max(float(np.mean(kept_radii)), 1.0e-12))
    else:
        d_var_after = d_var_before

    if len(pruned_cameras) > 0:
        radius_profile = "unstable_outliers"
    elif d_var_before > smooth_var_thr:
        radius_profile = "smooth_variable"
    else:
        radius_profile = "constant"

    warnings: list[str] = []
    if has_sig_gap:
        warnings.append(f"large_angular_gap({max_gap:.1f}deg)")
    if elev_span < narrow_elev_thr:
        warnings.append(f"narrow_elevation_span({elev_span:.1f}deg)")
    if len(pruned_cameras) > 0:
        warnings.append(f"abrupt_radial_outliers({len(pruned_cameras)}/{n})")

    return TrajectoryDiagnostics(
        num_poses=n,
        theta_cov_deg=theta_cov,
        max_angular_gap_deg=max_gap,
        elevation_span_deg=elev_span,
        elev_min_deg=elev_min,
        elev_max_deg=elev_max,
        is_multi_elevation=is_multi_elev,
        has_significant_gap=has_sig_gap,
        radius_profile=radius_profile,
        d_var_before=d_var_before,
        d_var_after=d_var_after,
        up_axis=up_axis,
        target_center=target,
        pruned_cameras=pruned_cameras,
        warnings=warnings,
    )


def load_camera_pose_records(sample_name: str, pc_center: np.ndarray | None = None) -> list[CameraPoseRecord]:
    """Load full CameraPoseRecord list (with rotation R, center, view_dir) from COLMAP or transforms.json."""
    sample_dir = paths.sample_dir(sample_name)
    for bf in (
        sample_dir / "nerfstudio" / "colmap" / "sparse" / "0" / "images.bin",
        sample_dir / "colmap" / "sparse" / "0" / "images.bin",
    ):
        if bf.exists():
            try:
                recs: list[CameraPoseRecord] = []
                for name, cam_id, R, t, n_inl in read_images_bin_full(bf):
                    center = -R.T @ t
                    # OpenCV camera looks along +Z in camera coordinates -> R^T @ [0, 0, 1] in world
                    view_dir = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    vn = float(np.linalg.norm(view_dir))
                    if vn > 1.0e-12:
                        view_dir = view_dir / vn
                    recs.append(
                        CameraPoseRecord(
                            name=name,
                            camera_id=cam_id,
                            R=R,
                            t=t,
                            center=center,
                            view_dir=view_dir,
                            num_inliers_3d=n_inl,
                        )
                    )
                if recs:
                    recs.sort(key=lambda r: r.name)
                    return recs
            except Exception:
                pass

    # Fallback: transforms.json (OpenGL camera convention: +Y up, -Z forward)
    for tj in (sample_dir / "nerfstudio" / "transforms.json", sample_dir / "transforms.json"):
        if not tj.exists():
            continue
        try:
            data = json.loads(tj.read_text(encoding="utf-8"))
            recs = []
            for idx, fr in enumerate(data.get("frames", [])):
                m = np.asarray(fr.get("transform_matrix", []), dtype=np.float64)
                if m.shape != (4, 4):
                    continue
                c2w_R = m[:3, :3]
                center = m[:3, 3]
                # Convert OpenGL c2w (X right, Y up, -Z forward) to OpenCV w2c (X right, Y down, +Z forward)
                c2w_cv = c2w_R @ np.diag([1.0, -1.0, -1.0])
                R = c2w_cv.T
                t = -R @ center
                view_dir = c2w_cv[:, 2]
                recs.append(
                    CameraPoseRecord(
                        name=Path(str(fr.get("file_path", f"frame_{idx:05d}.jpg"))).name,
                        camera_id=1,
                        R=R,
                        t=t,
                        center=center,
                        view_dir=view_dir,
                        num_inliers_3d=0,
                    )
                )
            if recs:
                recs.sort(key=lambda r: r.name)
                return recs
        except Exception:
            pass
    return []


def read_colmap_sparse_positions(sparse_0: Path) -> list[np.ndarray]:
    """Doc toa do tam camera 3D truc tiep tu colmap/sparse/0/images.bin."""
    bin_file = sparse_0 / "images.bin"
    positions: list[np.ndarray] = []
    if bin_file.exists():
        try:
            for _name, _cid, R, t in read_images_bin(bin_file):
                positions.append(-R.T @ t)
        except Exception:
            pass
    return positions


def count_colmap_images(sparse_0: Path) -> int:
    bin_file = sparse_0 / "images.bin"
    if bin_file.exists():
        try:
            with open(bin_file, "rb") as f:
                return int(struct.unpack("<Q", f.read(8))[0])
        except Exception:
            pass
    txt_file = sparse_0 / "images.txt"
    if txt_file.exists():
        try:
            lines = [l for l in txt_file.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
            return len(lines) // 2
        except Exception:
            pass
    return 0


def orbit_normal(cam_centers: np.ndarray | None) -> np.ndarray | None:
    if cam_centers is None or len(cam_centers) < 3:
        return None
    cov = np.cov(cam_centers - cam_centers.mean(axis=0), rowvar=False)
    _, ev = np.linalg.eigh(cov)
    return ev[:, 0].copy()


def load_camera_centers(sample_name: str, pc_center: np.ndarray) -> np.ndarray:
    """Lay tam camera, tu chon he toa do (goc / da normalize cua nerfstudio) khop point cloud."""
    sample_dir = paths.sample_dir(sample_name)
    out_dir = paths.output_dir(sample_name)
    cands: list[np.ndarray] = []

    # 1. transforms.json
    for tj in (sample_dir / "nerfstudio" / "transforms.json", sample_dir / "transforms.json"):
        if not tj.exists():
            continue
        try:
            data = json.loads(tj.read_text(encoding="utf-8"))
            cs = [np.array(fr["transform_matrix"])[:3, 3]
                  for fr in data.get("frames", [])
                  if np.array(fr.get("transform_matrix", [])).shape == (4, 4)]
            if cs:
                raw = np.array(cs, dtype=np.float64)
                cands.append(raw)
                dps = list(sample_dir.rglob("dataparser_transforms.json")) + \
                      list(out_dir.rglob("dataparser_transforms.json"))
                for dp in dps[:1]:
                    d = json.loads(dp.read_text(encoding="utf-8"))
                    T = np.array(d["transform"], dtype=np.float64)
                    s = float(d["scale"])
                    cands.append((raw @ T[:, :3].T + T[:, 3]) * s)
                break
        except Exception:
            pass

    # 2. COLMAP images.bin
    if not cands:
        for bf in (sample_dir / "nerfstudio" / "colmap" / "sparse" / "0" / "images.bin",
                   sample_dir / "colmap" / "sparse" / "0" / "images.bin"):
            if bf.exists():
                try:
                    c = [pos for pos in read_colmap_sparse_positions(bf.parent)]
                    if len(c):
                        cands.append(np.array(c, dtype=np.float64))
                        break
                except Exception:
                    pass

    if not cands:
        return np.empty((0, 3), dtype=np.float64)

    best_idx = min(range(len(cands)), key=lambda i: float(np.linalg.norm(cands[i].mean(axis=0) - pc_center)))
    best = cands[best_idx]
    if len(cands) > 1:
        print(f"  chon he toa do camera #{best_idx} (khop point cloud hon)")
    return best
