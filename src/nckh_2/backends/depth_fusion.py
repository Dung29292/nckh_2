"""Scale-aligned monocular depth void-filling for COLMAP Dense MVS point clouds.

Uses the offline Depth-Anything-V2-Small-hf estimator to recover 3D surface points
strictly inside textureless / glossy MVS voids (e.g. white plastic, black rubber)
without altering COLMAP SfM camera poses or overwriting verified MVS geometry:

  1. Z-buffered per-view projection of COLMAP MVS points onto sampled calibrated views.
  2. Deterministic RANSAC + IRLS Huber linear disparity alignment:
     ``1 / Z_colmap ~= a * D_rel + b`` with ``a > 0`` and strict inlier gating.
  3. Mask-gated void detection (eroded Step 2 mask, pixel distance from MVS > radius,
     and depth-gradient flying-pixel rejection).
  4. Multi-view silhouette & aligned-depth consistency verification (preserves genuine
     through-holes such as spoked wheels).
  5. Surface-normal estimation from aligned depth gradients, RGB coloring, and merge
     into ``fused.ply`` with immediate GPU VRAM release.
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclasses.dataclass
class DepthFusionStats:
    """Telemetry summary returned by ``fuse_aligned_depth_voids``."""

    mvs_points_before: int = 0
    depth_points_added: int = 0
    total_points_after: int = 0
    views_evaluated: int = 0
    views_aligned: int = 0
    median_inlier_ratio: float = 0.0
    elapsed_sec: float = 0.0


def detect_specular_glare_mask(
    image_bgr: np.ndarray,
    obj_mask: np.ndarray | None = None,
    v_thresh: int = 240,
    s_thresh: int = 22,
    dilate_px: int = 2,
) -> np.ndarray:
    """Detect saturated specular highlight / glare pixels on glossy plastic/metal surfaces.

    Returns a boolean mask ``(H, W)`` where ``True`` marks overexposed low-saturation glare
    highlights that corrupt stereo matching and monocular depth estimation.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
        return np.zeros((0, 0), dtype=bool)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    glare = (hsv[:, :, 2] >= int(v_thresh)) & (hsv[:, :, 1] <= int(s_thresh))
    if int(dilate_px) > 0 and np.any(glare):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(dilate_px) + 1, 2 * int(dilate_px) + 1))
        glare = cv2.dilate(glare.astype(np.uint8), k) > 0
    if obj_mask is not None and obj_mask.shape[:2] == glare.shape[:2]:
        glare &= np.asarray(obj_mask, dtype=bool)
    return glare


def fit_robust_disparity_scale_shift(
    d_rel: np.ndarray,
    d_true: np.ndarray,
    rel_tol: float = 0.08,
    min_anchors: int = 200,
    n_ransac: int = 120,
    seed: int = 42,
) -> tuple[float, float, float, bool]:
    """Fit ``d_true ~= a * d_rel + b`` with ``a > 0`` using deterministic RANSAC + IRLS Huber.

    Args:
        d_rel: 1D array of relative disparity values from monocular depth estimator.
        d_true: 1D array of reference COLMAP inverse depths (``1.0 / Z_cam``).
        rel_tol: Relative depth tolerance used to count RANSAC inliers.
        min_anchors: Minimum valid anchor count required for a trustworthy fit.
        n_ransac: Number of deterministic 2-point RANSAC trials.
        seed: Random seed for reproducible sampling.

    Returns:
        ``(scale_a, shift_b, inlier_ratio, ok)``.
    """
    x = np.asarray(d_rel, dtype=np.float64).ravel()
    y = np.asarray(d_true, dtype=np.float64).ravel()
    valid = np.isfinite(x) & np.isfinite(y) & (y > 1.0e-6)
    x = x[valid]
    y = y[valid]
    n = len(x)
    if n < int(min_anchors):
        return 0.0, 0.0, 0.0, False

    x_span = float(np.percentile(x, 95.0) - np.percentile(x, 5.0))
    if x_span < 1.0e-6:
        return 0.0, 0.0, 0.0, False

    # Subsample for fast RANSAC evaluation when anchor count is very large
    rng = np.random.default_rng(int(seed))
    if n > 4000:
        sub_idx = rng.choice(n, size=4000, replace=False)
        xs, ys = x[sub_idx], y[sub_idx]
    else:
        xs, ys = x, y
    ns = len(xs)

    best_inliers = -1
    best_a = 0.0
    best_b = 0.0

    i1 = rng.integers(0, ns, size=int(n_ransac))
    i2 = rng.integers(0, ns, size=int(n_ransac))
    for k in range(int(n_ransac)):
        p1, p2 = int(i1[k]), int(i2[k])
        dx = xs[p2] - xs[p1]
        if abs(dx) < 0.05 * x_span:
            continue
        a_cand = (ys[p2] - ys[p1]) / dx
        if a_cand <= 1.0e-8:
            continue
        b_cand = ys[p1] - a_cand * xs[p1]
        pred = a_cand * xs + b_cand
        # Relative error in inverse-depth space approximates relative Z error
        rel_err = np.abs(pred - ys) / np.maximum(ys, 1.0e-6)
        inl = int(np.sum((pred > 1.0e-6) & (rel_err <= float(rel_tol))))
        if inl > best_inliers:
            best_inliers = inl
            best_a = float(a_cand)
            best_b = float(b_cand)

    if best_inliers < max(20, int(0.30 * ns)) or best_a <= 1.0e-8:
        return 0.0, 0.0, 0.0, False

    # Refine (a, b) with 5 iterations of IRLS Huber on all anchors
    a, b = best_a, best_b
    for _ in range(5):
        pred = a * x + b
        res = pred - y
        rel_err = np.abs(res) / np.maximum(y, 1.0e-6)
        delta = max(float(rel_tol) * float(np.median(y)), 1.0e-6)
        abs_res = np.abs(res)
        w = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1.0e-12))
        w = np.where(rel_err <= 2.5 * float(rel_tol), w, 0.0)
        if float(np.sum(w > 0.0)) < max(20, int(0.25 * n)):
            break
        sw = float(np.sum(w))
        sx = float(np.sum(w * x))
        sy = float(np.sum(w * y))
        sxx = float(np.sum(w * x * x))
        sxy = float(np.sum(w * x * y))
        det = sw * sxx - sx * sx
        if abs(det) < 1.0e-12:
            break
        a_new = (sw * sxy - sx * sy) / det
        b_new = (sy - a_new * sx) / sw
        if a_new <= 1.0e-8:
            break
        a, b = float(a_new), float(b_new)

    pred_all = a * x + b
    rel_err_all = np.abs(pred_all - y) / np.maximum(y, 1.0e-6)
    inlier_ratio = float(np.mean((pred_all > 1.0e-6) & (rel_err_all <= float(rel_tol))))
    return a, b, inlier_ratio, True


def compute_void_and_smooth_mask(
    fg_mask: np.ndarray,
    mvs_pixel_mask: np.ndarray,
    depth_z: np.ndarray,
    erode_px: int = 4,
    mvs_radius_px: int = 6,
    max_grad_rel: float = 0.04,
) -> np.ndarray:
    """Identify valid MVS-empty foreground pixels free of depth discontinuities.

    Args:
        fg_mask: Boolean ``(H, W)`` foreground object mask from Step 2.
        mvs_pixel_mask: Boolean ``(H, W)`` mask of pixels covered by projected MVS points.
        depth_z: Float32 ``(H, W)`` aligned metric/COLMAP depth map ``Z > 0``.
        erode_px: Foreground mask erosion radius in pixels to avoid boundary bleed.
        mvs_radius_px: Exclusion radius around projected MVS points.
        max_grad_rel: Maximum allowed relative depth gradient ``|grad Z| / Z``.

    Returns:
        Boolean ``(H, W)`` mask of eligible void pixels for back-projection.
    """
    fg_u8 = (fg_mask > 0).astype(np.uint8)
    if int(erode_px) > 0:
        k_er = 2 * int(erode_px) + 1
        kernel_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))
        fg_inner = cv2.erode(fg_u8, kernel_er) > 0
    else:
        fg_inner = fg_u8 > 0

    mvs_u8 = (mvs_pixel_mask > 0).astype(np.uint8)
    if int(mvs_radius_px) > 0:
        k_dil = 2 * int(mvs_radius_px) + 1
        kernel_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
        mvs_covered = cv2.dilate(mvs_u8, kernel_dil) > 0
    else:
        mvs_covered = mvs_u8 > 0

    # Reject flying pixels on sharp depth jumps via relative gradient magnitude
    z_f = np.asarray(depth_z, dtype=np.float32)
    gz_y, gz_x = np.gradient(z_f)
    grad_rel = np.hypot(gz_x, gz_y) / np.maximum(z_f, 1.0e-5)
    smooth_ok = np.isfinite(z_f) & (z_f > 1.0e-4) & (grad_rel <= float(max_grad_rel))

    return fg_inner & (~mvs_covered) & smooth_ok


def _estimate_depth_normals_cam(
    depth_z: np.ndarray,
    K: np.ndarray,
    vv: np.ndarray,
    uu: np.ndarray,
) -> np.ndarray:
    """Compute smooth outward (camera-facing) surface normals in camera coordinates."""
    h, w = depth_z.shape[:2]
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    u_l = np.clip(uu - 1, 0, w - 1)
    u_r = np.clip(uu + 1, 0, w - 1)
    v_u = np.clip(vv - 1, 0, h - 1)
    v_d = np.clip(vv + 1, 0, h - 1)

    z_c = depth_z[vv, uu].astype(np.float64)
    z_l = depth_z[vv, u_l].astype(np.float64)
    z_r = depth_z[vv, u_r].astype(np.float64)
    z_u = depth_z[v_u, uu].astype(np.float64)
    z_d = depth_z[v_d, uu].astype(np.float64)

    du = np.maximum((u_r - u_l).astype(np.float64), 1.0)
    dv = np.maximum((v_d - v_u).astype(np.float64), 1.0)

    # 3D tangent vectors along +u and +v in camera frame
    p_l = np.stack([(u_l - cx) * z_l / fx, (vv - cy) * z_l / fy, z_l], axis=1)
    p_r = np.stack([(u_r - cx) * z_r / fx, (vv - cy) * z_r / fy, z_r], axis=1)
    p_u = np.stack([(uu - cx) * z_u / fx, (v_u - cy) * z_u / fy, z_u], axis=1)
    p_d = np.stack([(uu - cx) * z_d / fx, (v_d - cy) * z_d / fy, z_d], axis=1)

    t_u = (p_r - p_l) / du[:, None]
    t_v = (p_d - p_u) / dv[:, None]
    n_cam = np.cross(t_v, t_u)
    norm = np.linalg.norm(n_cam, axis=1, keepdims=True)
    # Fallback to ray toward camera if cross product is degenerate
    p_c = np.stack([(uu - cx) * z_c / fx, (vv - cy) * z_c / fy, z_c], axis=1)
    ray_to_cam = -p_c / np.maximum(np.linalg.norm(p_c, axis=1, keepdims=True), 1.0e-8)
    n_cam = np.where(norm > 1.0e-8, n_cam / np.maximum(norm, 1.0e-8), ray_to_cam)
    # Orient outward toward camera (dot with -p_c > 0)
    flip = np.sum(n_cam * (-p_c), axis=1) < 0.0
    n_cam[flip] = -n_cam[flip]
    return n_cam


@dataclasses.dataclass
class _AlignedViewData:
    view: Any
    mask_bool: np.ndarray
    rgb_u8: np.ndarray
    depth_z: np.ndarray
    mvs_pixel_mask: np.ndarray
    inlier_ratio: float


def fuse_aligned_depth_voids(
    ply_path: Path,
    sdir: Path,
    cfg: dict[str, Any] | None = None,
    predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> DepthFusionStats:
    """Fill textureless/glossy MVS voids in ``ply_path`` using scale-aligned monocular depth.

    Args:
        ply_path: Path to COLMAP ``fused.ply`` (updated in-place when points are added).
        sdir: Sample directory containing ``frames_sharp/``, ``masks/``, and ``nerfstudio/colmap/``.
        cfg: Full project config dictionary (reads ``cfg["depth"]``).
        predict_fn: Optional injectable depth predictor ``bgr -> depth_raw`` (used by unit tests).

    Returns:
        ``DepthFusionStats`` describing points before/after and alignment quality.
    """
    t0 = time.perf_counter()
    stats = DepthFusionStats()
    if not ply_path.exists():
        return stats

    import open3d as o3d
    from nckh_2.backends.depth_estimator import OfflineDepthEstimator
    from nckh_2.pipeline.completion.visibility import load_calibrated_views

    dcfg = dict((cfg or {}).get("depth", {}) if isinstance(cfg, dict) else {})
    max_views = max(4, int(dcfg.get("void_fill_max_views", 24)))
    pixel_stride = max(1, int(dcfg.get("void_fill_pixel_stride", 3)))
    erode_px = max(0, int(dcfg.get("void_fill_mask_erode_px", 4)))
    mvs_radius_px = max(1, int(dcfg.get("void_fill_mvs_radius_px", 6)))
    min_anchors = max(30, int(dcfg.get("void_fill_min_anchors", 200)))
    min_inlier_ratio = float(dcfg.get("void_fill_min_inlier_ratio", 0.75))
    max_grad_rel = float(dcfg.get("void_fill_max_grad_rel", 0.025))
    min_cons_views = max(2, int(dcfg.get("void_fill_min_consistent_views", 3)))
    rel_depth_tol = float(dcfg.get("void_fill_rel_depth_tol", 0.03))
    max_3d_depth_err_frac = float(dcfg.get("void_fill_max_3d_depth_err_frac", 0.012))
    mask_min_cons = float(dcfg.get("void_fill_mask_min_consistency", 0.85))
    max_added_ratio = float(dcfg.get("void_fill_max_added_ratio", 0.45))

    pc = o3d.io.read_point_cloud(str(ply_path))
    mvs_pts = np.asarray(pc.points, dtype=np.float64)
    n_mvs = len(mvs_pts)
    stats.mvs_points_before = n_mvs
    stats.total_points_after = n_mvs
    if n_mvs < min_anchors:
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        return stats

    diag = max(float(np.linalg.norm(mvs_pts.max(axis=0) - mvs_pts.min(axis=0))), 1.0e-5)
    max_abs_depth_err = max(max_3d_depth_err_frac * diag, 1.0e-5)

    views = load_calibrated_views(sdir)
    if len(views) < 3:
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        return stats

    # Evenly sample views across the full camera trajectory
    if len(views) > max_views:
        idxs = np.linspace(0, len(views) - 1, max_views, dtype=int)
        sampled_views = [views[int(i)] for i in idxs]
    else:
        sampled_views = list(views)

    est: OfflineDepthEstimator | None = None
    if predict_fn is None:
        est = OfflineDepthEstimator(dcfg)

    aligned_views: list[_AlignedViewData] = []
    inlier_ratios: list[float] = []

    try:
        for v in sampled_views:
            if v.image_path is None or not v.image_path.exists():
                continue
            if v.mask_path is None or not v.mask_path.exists():
                continue
            bgr = cv2.imread(str(v.image_path), cv2.IMREAD_COLOR)
            m_raw = cv2.imread(str(v.mask_path), cv2.IMREAD_GRAYSCALE)
            if bgr is None or m_raw is None:
                continue

            h_img, w_img = bgr.shape[:2]
            if m_raw.shape[:2] != (h_img, w_img):
                m_raw = cv2.resize(m_raw, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
            fg_mask = m_raw > 127
            if int(np.sum(fg_mask)) < min_anchors:
                continue

            # Scale intrinsics if image resolution differs from COLMAP camera metadata
            sx = float(w_img) / max(float(v.width), 1.0)
            sy = float(h_img) / max(float(v.height), 1.0)
            K_eff = v.K.copy()
            K_eff[0, 0] *= sx
            K_eff[0, 2] *= sx
            K_eff[1, 1] *= sy
            K_eff[1, 2] *= sy

            # Project MVS points and keep ONLY front-most Z per pixel (Z-buffer)
            pts_cam = (mvs_pts @ v.R.T) + v.t[None, :]
            z_cam = pts_cam[:, 2]
            ok = z_cam > 1.0e-4
            u = K_eff[0, 0] * (pts_cam[:, 0] / np.maximum(z_cam, 1.0e-6)) + K_eff[0, 2]
            vv_f = K_eff[1, 1] * (pts_cam[:, 1] / np.maximum(z_cam, 1.0e-6)) + K_eff[1, 2]
            in_img = ok & (u >= 0.0) & (u < w_img - 1.0) & (vv_f >= 0.0) & (vv_f < h_img - 1.0)
            if int(np.sum(in_img)) < min_anchors:
                continue

            ui = np.rint(u[in_img]).astype(np.int32)
            vi = np.rint(vv_f[in_img]).astype(np.int32)
            zi = z_cam[in_img]
            in_fg = fg_mask[vi, ui]
            ui, vi, zi = ui[in_fg], vi[in_fg], zi[in_fg]
            if len(zi) < min_anchors:
                continue

            # Build front-most Z-buffer at pixel resolution
            z_buf = np.full((h_img, w_img), np.inf, dtype=np.float64)
            np.minimum.at(z_buf, (vi, ui), zi)
            mvs_pix = np.isfinite(z_buf)
            anc_v, anc_u = np.nonzero(mvs_pix)
            if len(anc_v) < min_anchors:
                continue

            stats.views_evaluated += 1
            if predict_fn is not None:
                d_rel_map = np.asarray(predict_fn(bgr), dtype=np.float32)
                if d_rel_map.shape[:2] != (h_img, w_img):
                    d_rel_map = cv2.resize(d_rel_map, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
            else:
                assert est is not None
                d_rel_map = est.predict(bgr, out_size=(h_img, w_img), normalize=False)
                if d_rel_map.shape[:2] != (h_img, w_img):
                    d_rel_map = cv2.resize(d_rel_map, (w_img, h_img), interpolation=cv2.INTER_LINEAR)

            d_rel_anc = d_rel_map[anc_v, anc_u].astype(np.float64)
            z_anc = z_buf[anc_v, anc_u]
            d_true_anc = 1.0 / z_anc
            med_z_anc = max(float(np.median(z_anc)), 1.0e-4)
            # Bound RANSAC relative tolerance by BOTH camera-relative tol AND object-scale 3D error
            fit_rel_tol = min(
                max(rel_depth_tol * 1.5, 0.04),
                max(1.8 * max_abs_depth_err / med_z_anc, 0.015),
            )

            a_fit, b_fit, inl_ratio, fit_ok = fit_robust_disparity_scale_shift(
                d_rel_anc,
                d_true_anc,
                rel_tol=fit_rel_tol,
                min_anchors=min_anchors,
            )
            if not fit_ok or inl_ratio < min_inlier_ratio:
                continue

            # Clamp aligned disparity strictly inside observed object depth envelope
            d_lo = 0.65 * float(np.percentile(d_true_anc, 2.0))
            d_hi = 1.35 * float(np.percentile(d_true_anc, 98.0))
            d_aligned = np.clip(a_fit * d_rel_map.astype(np.float64) + b_fit, max(d_lo, 1.0e-5), max(d_hi, 1.0e-4))
            z_aligned = (1.0 / d_aligned).astype(np.float32)

            v_eff = dataclasses.replace(v, width=w_img, height=h_img, K=K_eff)
            aligned_views.append(
                _AlignedViewData(
                    view=v_eff,
                    mask_bool=fg_mask,
                    rgb_u8=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                    depth_z=z_aligned,
                    mvs_pixel_mask=mvs_pix,
                    inlier_ratio=inl_ratio,
                )
            )
            inlier_ratios.append(inl_ratio)
    finally:
        if est is not None:
            est.unload()

    stats.views_aligned = len(aligned_views)
    stats.median_inlier_ratio = round(float(np.median(inlier_ratios)), 4) if inlier_ratios else 0.0
    if len(aligned_views) < max(2, min_cons_views):
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        return stats

    # Back-project candidate 3D points strictly from MVS-empty foreground voids
    cand_pts_list: list[np.ndarray] = []
    cand_nrm_list: list[np.ndarray] = []
    cand_col_list: list[np.ndarray] = []

    for av in aligned_views:
        void_mask = compute_void_and_smooth_mask(
            fg_mask=av.mask_bool,
            mvs_pixel_mask=av.mvs_pixel_mask,
            depth_z=av.depth_z,
            erode_px=erode_px,
            mvs_radius_px=mvs_radius_px,
            max_grad_rel=max_grad_rel,
        )
        if bool(d_cfg.get("glare_mask_enable", True)):
            glare_m = detect_specular_glare_mask(
                cv2.cvtColor(av.rgb_u8, cv2.COLOR_RGB2BGR),
                obj_mask=av.mask_bool,
                v_thresh=int(d_cfg.get("glare_v_threshold", 240)),
                s_thresh=int(d_cfg.get("glare_s_threshold", 22)),
            )
            if glare_m.shape[:2] == void_mask.shape[:2]:
                void_mask &= ~glare_m
        vv_all, uu_all = np.nonzero(void_mask)
        if len(vv_all) == 0:
            continue
        # Regular spatial stride avoids redundant dense clustering on a single frame
        keep_grid = ((vv_all % pixel_stride) == 0) & ((uu_all % pixel_stride) == 0)
        vv = vv_all[keep_grid]
        uu = uu_all[keep_grid]
        if len(vv) == 0:
            continue

        z_sel = av.depth_z[vv, uu].astype(np.float64)
        K = av.view.K
        x_c = (uu.astype(np.float64) - K[0, 2]) * z_sel / K[0, 0]
        y_c = (vv.astype(np.float64) - K[1, 2]) * z_sel / K[1, 1]
        pts_cam = np.stack([x_c, y_c, z_sel], axis=1)
        pts_w = (pts_cam - av.view.t[None, :]) @ av.view.R

        nrm_cam = _estimate_depth_normals_cam(av.depth_z, K, vv, uu)
        nrm_w = nrm_cam @ av.view.R

        cols = av.rgb_u8[vv, uu].astype(np.float64) / 255.0

        cand_pts_list.append(pts_w)
        cand_nrm_list.append(nrm_w)
        cand_col_list.append(cols)

    if not cand_pts_list:
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        return stats

    cand_pts = np.vstack(cand_pts_list)
    cand_nrm = np.vstack(cand_nrm_list)
    cand_col = np.vstack(cand_col_list)
    n_cand = len(cand_pts)

    # Multi-view silhouette & aligned-depth consistency verification
    vis_cnt = np.zeros(n_cand, dtype=np.int32)
    mask_in_cnt = np.zeros(n_cand, dtype=np.int32)
    depth_ok_cnt = np.zeros(n_cand, dtype=np.int32)

    for av in aligned_views:
        v = av.view
        h_img, w_img = av.mask_bool.shape[:2]
        pts_cam = (cand_pts @ v.R.T) + v.t[None, :]
        z_proj = pts_cam[:, 2]
        ok = z_proj > 1.0e-4
        u_f = v.K[0, 0] * (pts_cam[:, 0] / np.maximum(z_proj, 1.0e-6)) + v.K[0, 2]
        v_f = v.K[1, 1] * (pts_cam[:, 1] / np.maximum(z_proj, 1.0e-6)) + v.K[1, 2]
        in_img = ok & (u_f >= 0.0) & (u_f < w_img - 1.0) & (v_f >= 0.0) & (v_f < h_img - 1.0)
        if not np.any(in_img):
            continue

        idx_in = np.nonzero(in_img)[0]
        ui = np.rint(u_f[idx_in]).astype(np.int32)
        vi = np.rint(v_f[idx_in]).astype(np.int32)
        vis_cnt[idx_in] += 1

        in_m = av.mask_bool[vi, ui]
        mask_in_cnt[idx_in[in_m]] += 1

        z_ref = av.depth_z[vi, ui].astype(np.float64)
        z_p = z_proj[idx_in]
        z_abs_err = np.abs(z_ref - z_p)
        # Enforce BOTH camera-relative tolerance AND strict object-scale 3D error bound
        z_tol_eff = np.minimum(rel_depth_tol * np.maximum(z_p, 1.0e-6), max_abs_depth_err)
        d_ok = in_m & (z_abs_err <= z_tol_eff)
        depth_ok_cnt[idx_in[d_ok]] += 1

    sil_ratio = np.where(vis_cnt > 0, mask_in_cnt / np.maximum(vis_cnt, 1), 0.0)
    keep = (vis_cnt >= min_cons_views) & (sil_ratio >= mask_min_cons) & (depth_ok_cnt >= min_cons_views)
    if not np.any(keep):
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        return stats

    add_pts = cand_pts[keep]
    add_nrm = cand_nrm[keep]
    add_col = cand_col[keep]

    # 3D void guard: drop candidates that already lie tightly on existing MVS points
    # or whose surface normal strongly disagrees with nearby verified MVS geometry.
    mvs_tree = cKDTree(mvs_pts)
    min_3d_gap = max(0.004 * diag, 1.0e-5)
    d_mvs, nn_mvs_idx = mvs_tree.query(add_pts, k=1, workers=-1)
    far_from_mvs = d_mvs >= min_3d_gap
    if pc.has_normals() and len(pc.normals) == n_mvs:
        mvs_nrm_ref = np.asarray(pc.normals, dtype=np.float64)
        near_mvs = d_mvs <= 0.06 * diag
        dot_n = np.einsum("ij,ij->i", add_nrm, mvs_nrm_ref[nn_mvs_idx])
        normal_ok = (~near_mvs) | (dot_n >= 0.25)
        far_from_mvs = far_from_mvs & normal_ok
    add_pts = add_pts[far_from_mvs]
    add_nrm = add_nrm[far_from_mvs]
    add_col = add_col[far_from_mvs]

    if len(add_pts) == 0:
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        return stats

    # Deduplicate added depth points with light voxel downsampling + cap to max_added_ratio
    add_pc = o3d.geometry.PointCloud()
    add_pc.points = o3d.utility.Vector3dVector(add_pts)
    add_pc.normals = o3d.utility.Vector3dVector(add_nrm)
    add_pc.colors = o3d.utility.Vector3dVector(add_col)
    vox = max(0.004 * diag, 1.0e-5)
    add_pc = add_pc.voxel_down_sample(vox)

    add_pts = np.asarray(add_pc.points, dtype=np.float64)
    add_nrm = np.asarray(add_pc.normals, dtype=np.float64)
    add_col = np.asarray(add_pc.colors, dtype=np.float64)

    max_add = int(round(max_added_ratio * float(n_mvs)))
    if max_added_ratio <= 0.0 or max_add <= 0:
        stats.elapsed_sec = time.perf_counter() - t0
        return stats
    if len(add_pts) > max_add:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(add_pts), size=max_add, replace=False)
        add_pts = add_pts[sel]
        add_nrm = add_nrm[sel]
        add_col = add_col[sel]

    # Merge into fused.ply (preserving all original MVS points untouched)
    merged_pts = np.vstack([mvs_pts, add_pts])
    out_pc = o3d.geometry.PointCloud()
    out_pc.points = o3d.utility.Vector3dVector(merged_pts)

    if pc.has_colors() and len(pc.colors) == n_mvs:
        mvs_col = np.asarray(pc.colors, dtype=np.float64)
        out_pc.colors = o3d.utility.Vector3dVector(np.vstack([mvs_col, add_col]))
    if pc.has_normals() and len(pc.normals) == n_mvs:
        mvs_nrm = np.asarray(pc.normals, dtype=np.float64)
        out_pc.normals = o3d.utility.Vector3dVector(np.vstack([mvs_nrm, add_nrm]))

    o3d.io.write_point_cloud(str(ply_path), out_pc)

    stats.depth_points_added = int(len(add_pts))
    stats.total_points_after = int(len(merged_pts))
    stats.elapsed_sec = round(time.perf_counter() - t0, 3)
    print(
        f"  [Depth Void-Fill] Aligned {stats.views_aligned}/{stats.views_evaluated} views "
        f"(med_inlier={stats.median_inlier_ratio:.1%}): "
        f"+{stats.depth_points_added:,} depth pts -> {stats.total_points_after:,} pts ({stats.elapsed_sec:.2f}s)"
    )
    return stats
