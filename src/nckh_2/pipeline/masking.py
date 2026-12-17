"""Buoc 2: tach phong bang Grounded-SAM 2 (Grounding DINO + SAM 2 video predictor).

Vao : data/samples/<mau>/frames_sharp/frame_00001.jpg ...
Ra  : data/samples/<mau>/masks/frame_00001.png ...  (mask nhi phan 0/255, giu on dinh qua thoi gian)
"""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from nckh_2.backends.device import clear_cuda_cache, get_device
from nckh_2.core import paths
from nckh_2.core.types import SceneContext, StageResult


def _box_area(box: list[float] | np.ndarray) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _box_iou(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return float(inter / max(union, 1.0e-12))


def _box_containment(inner: list[float] | np.ndarray, outer: list[float] | np.ndarray) -> float:
    """Fraction of `inner` box area contained inside `outer` box."""
    a_in = _box_area(inner)
    if a_in <= 1.0e-12:
        return 0.0
    ix1 = max(float(inner[0]), float(outer[0]))
    iy1 = max(float(inner[1]), float(outer[1]))
    ix2 = min(float(inner[2]), float(outer[2]))
    iy2 = min(float(inner[3]), float(outer[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / a_in)


def score_detection_candidates(
    boxes: list[list[float]] | np.ndarray,
    scores: list[float] | np.ndarray,
    img_size: tuple[int, int],
    cfg_m: dict[str, Any] | None = None,
    depth_map: np.ndarray | None = None,
    depth_weight: float = 0.0,
) -> list[tuple[float, list[float], float]]:
    """Rank candidate detections using confidence, camera-center prior, and support-surface suppression.

    Combines:
      1. Raw detector confidence.
      2. Gaussian proximity to the optical center (foreground target is centered during capture).
      3. Smooth area/border penalty for oversized support surfaces (notebooks, mats, desks).
      4. Containment disambiguation: if a smaller centered object sits inside a much larger
         enclosing box (object resting on a patterned support surface), penalize the outer box.

    Returns list of ``(adjusted_score, [x1, y1, x2, y2], raw_score)`` sorted descending by adjusted_score.
    """
    m = cfg_m or {}
    w_img, h_img = float(img_size[0]), float(img_size[1])
    img_area = max(w_img * h_img, 1.0)
    half_diag = max(float(np.hypot(w_img, h_img)) * 0.5, 1.0)

    min_area_frac = float(m.get("min_box_area_frac", 0.02))
    max_area_frac = float(m.get("max_box_area_frac", 0.72))
    pref_max_area = float(m.get("preferred_max_area_frac", 0.42))
    sigma_c = max(float(m.get("center_prior_sigma", 0.45)), 0.10)
    enclosing_pen = float(m.get("enclosing_support_penalty", 0.55))

    valid: list[tuple[float, list[float], float, float, float]] = []
    for raw_s, raw_bx in zip(scores, boxes):
        s = float(raw_s)
        bx = [float(v) for v in raw_bx]
        bw = max(0.0, bx[2] - bx[0])
        bh = max(0.0, bx[3] - bx[1])
        area_frac = (bw * bh) / img_area
        if area_frac < min_area_frac or area_frac > max_area_frac:
            continue
        cx = 0.5 * (bx[0] + bx[2])
        cy = 0.5 * (bx[1] + bx[3])
        dist_center = float(np.hypot(cx - 0.5 * w_img, cy - 0.5 * h_img)) / half_diag
        center_w = float(np.exp(-0.5 * (dist_center / sigma_c) ** 2))

        # Smooth penalty for oversized / border-spanning support surfaces
        area_w = 1.0
        if area_frac > pref_max_area:
            excess = (area_frac - pref_max_area) / max(max_area_frac - pref_max_area, 1.0e-6)
            area_w *= max(0.35, 1.0 - 0.65 * excess)
        border_margin_x = 0.03 * w_img
        border_margin_y = 0.03 * h_img
        touches = (
            int(bx[0] <= border_margin_x)
            + int(bx[2] >= w_img - border_margin_x)
            + int(bx[1] <= border_margin_y)
            + int(bx[3] >= h_img - border_margin_y)
        )
        if touches >= 2 and area_frac > 0.30:
            area_w *= 0.75

        base_adj = s * (0.35 + 0.65 * center_w) * area_w
        if depth_map is not None and float(depth_weight) > 0.0:
            from nckh_2.backends.depth_estimator import compute_depth_foreground_contrast

            contrast = compute_depth_foreground_contrast(depth_map, bx)
            depth_mult = float(np.clip(1.0 + float(depth_weight) * contrast, 0.50, 1.50))
            base_adj *= depth_mult
        valid.append((base_adj, bx, s, area_frac, dist_center))

    if not valid:
        return []

    # Penalize large enclosing boxes when a credible smaller centered object sits inside or on top of them
    ranked: list[tuple[float, list[float], float]] = []
    for i, (adj_i, bx_i, s_i, area_i, _dist_i) in enumerate(valid):
        mult = 1.0
        for j, (_adj_j, bx_j, s_j, area_j, dist_j) in enumerate(valid):
            if i == j:
                continue
            if area_i >= 2.0 * area_j and dist_j <= 0.45 and s_j >= 0.50 * s_i:
                contain = _box_containment(bx_j, bx_i)
                # Also detect an object standing on top of a wider support surface underneath
                horiz_overlap = max(0.0, min(bx_i[2], bx_j[2]) - max(bx_i[0], bx_j[0]))
                horiz_cov = horiz_overlap / max(bx_j[2] - bx_j[0], 1.0)
                resting_on_top = (
                    horiz_cov >= 0.75
                    and bx_j[1] < bx_i[1] + 0.15 * (bx_i[3] - bx_i[1])
                    and bx_j[3] >= bx_i[1]
                    and bx_j[3] <= bx_i[3]
                )
                if contain >= 0.70 or resting_on_top:
                    mult = min(mult, enclosing_pen)
        ranked.append((adj_i * mult, bx_i, s_i))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def filter_consistent_keyframe_boxes(
    keyframe_boxes: dict[int, list[float]],
    anchor_idx: int,
    img_size: tuple[int, int],
    cfg_m: dict[str, Any] | None = None,
) -> dict[int, list[float]]:
    """Filter out keyframe prompt boxes that jump wildly in scale or position relative to consensus.

    Prevents SAM 2 from receiving conflicting keyframe prompts (e.g., foreground object on frame 0
    and a much larger support notebook on frame 2).
    """
    if len(keyframe_boxes) <= 1:
        return dict(keyframe_boxes)

    m = cfg_m or {}
    lo_r, hi_r = m.get("keyframe_area_ratio_bounds", [0.45, 2.20])
    max_center_shift = float(m.get("keyframe_min_center_proximity", 0.45))
    half_diag = max(float(np.hypot(img_size[0], img_size[1])) * 0.5, 1.0)

    areas = {k: _box_area(b) for k, b in keyframe_boxes.items()}
    ref_area = float(areas[anchor_idx]) if anchor_idx in areas else float(np.median(list(areas.values())))
    ref_box = keyframe_boxes.get(anchor_idx, next(iter(keyframe_boxes.values())))
    ref_cx = 0.5 * (ref_box[0] + ref_box[2])
    ref_cy = 0.5 * (ref_box[1] + ref_box[3])

    kept: dict[int, list[float]] = {}
    for k, box in sorted(keyframe_boxes.items()):
        if k == anchor_idx:
            kept[k] = box
            continue
        ratio = areas[k] / max(ref_area, 1.0)
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        c_shift = float(np.hypot(cx - ref_cx, cy - ref_cy)) / half_diag
        if float(lo_r) <= ratio <= float(hi_r) and c_shift <= max_center_shift:
            kept[k] = box
    return kept if kept else {anchor_idx: ref_box}


def compute_mask_diagnostics(
    masks: list[np.ndarray | None],
    cfg_m: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-sequence mask coverage, temporal IoU, area/aspect jump diagnostics and warnings."""
    from scipy.ndimage import binary_fill_holes

    m = cfg_m or {}
    excess_med_thr = float(m.get("diag_excessive_area_median", 0.50))
    excess_max_thr = float(m.get("diag_excessive_area_max", 0.65))
    max_area_jump_thr = float(m.get("diag_max_area_jump_ratio", 1.80))
    max_aspect_jump_thr = float(m.get("diag_max_aspect_jump_ratio", 1.80))
    min_iou_thr = float(m.get("diag_min_consecutive_iou", 0.35))

    ratios: list[float] = []
    aspects: list[float] = []
    consec_ious: list[float] = []
    area_jumps: list[float] = []
    aspect_jumps: list[float] = []
    empty_or_tiny = 0
    hole_frames = 0

    prev_fg: np.ndarray | None = None
    prev_area: float | None = None
    prev_asp: float | None = None

    for im in masks:
        if im is None or im.size == 0:
            empty_or_tiny += 1
            ratios.append(0.0)
            prev_fg = None
            prev_area = None
            prev_asp = None
            continue
        fg = im > 127
        r_area = float(fg.mean())
        ratios.append(r_area)
        if r_area < 0.01:
            empty_or_tiny += 1
            prev_fg = fg
            prev_area = r_area
            prev_asp = None
            continue

        ys, xs = np.nonzero(fg)
        bw = float(xs.max() - xs.min() + 1)
        bh = float(ys.max() - ys.min() + 1)
        asp = bw / max(bh, 1.0)
        aspects.append(asp)

        holes = binary_fill_holes(fg) & (~fg)
        if int(holes.sum()) >= 0.01 * int(fg.sum()):
            hole_frames += 1

        if prev_fg is not None and prev_fg.shape == fg.shape:
            inter = float(np.logical_and(fg, prev_fg).sum())
            union = float(np.logical_or(fg, prev_fg).sum())
            if union > 0.0:
                consec_ious.append(inter / union)
        if prev_area is not None and prev_area >= 0.01:
            aj = max(r_area / prev_area, prev_area / max(r_area, 1.0e-6))
            area_jumps.append(float(aj))
        if prev_asp is not None and prev_asp > 1.0e-6:
            asj = max(asp / prev_asp, prev_asp / max(asp, 1.0e-6))
            aspect_jumps.append(float(asj))

        prev_fg = fg
        prev_area = r_area
        prev_asp = asp

    med_r = float(np.median(ratios)) if ratios else 0.0
    max_r = float(max(ratios)) if ratios else 0.0
    min_r = float(min(ratios)) if ratios else 0.0
    max_aj = float(max(area_jumps)) if area_jumps else 1.0
    max_asj = float(max(aspect_jumps)) if aspect_jumps else 1.0
    min_iou = float(min(consec_ious)) if consec_ious else 1.0
    med_iou = float(np.median(consec_ious)) if consec_ious else 1.0

    warnings: list[str] = []
    if med_r < 0.10:
        warnings.append(f"small_object_in_frame(median_area={med_r:.1%})")
    if med_r > excess_med_thr or max_r > excess_max_thr:
        warnings.append(f"excessive_background_coverage(median={med_r:.1%},max={max_r:.1%})")
    if empty_or_tiny > 0:
        warnings.append(f"empty_or_tiny_masks({empty_or_tiny}/{len(masks)})")
    if max_aj > max_area_jump_thr:
        warnings.append(f"sudden_area_jump(max_ratio={max_aj:.2f}x)")
    if max_asj > max_aspect_jump_thr:
        warnings.append(f"sudden_aspect_jump(max_ratio={max_asj:.2f}x)")
    if consec_ious and min_iou < min_iou_thr:
        warnings.append(f"low_temporal_iou(min={min_iou:.2f},median={med_iou:.2f})")

    return {
        "num_frames": len(masks),
        "area_ratio_min": round(min_r, 4),
        "area_ratio_median": round(med_r, 4),
        "area_ratio_max": round(max_r, 4),
        "consecutive_iou_min": round(min_iou, 4),
        "consecutive_iou_median": round(med_iou, 4),
        "max_area_jump_ratio": round(max_aj, 4),
        "max_aspect_jump_ratio": round(max_asj, 4),
        "empty_or_tiny_frames": int(empty_or_tiny),
        "frames_with_interior_holes": int(hole_frames),
        "warnings": warnings,
    }


def _detect_box(
    frames_dir: Path,
    frame_files: list[str],
    cfg_m: dict[str, Any],
    device: str,
    keyframe_depths: dict[int, np.ndarray] | None = None,
    depth_weight: float = 0.0,
):
    dino_dir = paths.resolve_project_path(cfg_m.get("dino_dir", "models/grounding_dino"))
    try:
        processor = AutoProcessor.from_pretrained(cfg_m["dino_model_id"], cache_dir=dino_dir, local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            cfg_m["dino_model_id"], cache_dir=dino_dir, local_files_only=True
        ).to(device)
    except Exception:
        processor = AutoProcessor.from_pretrained(cfg_m["dino_model_id"], cache_dir=dino_dir)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            cfg_m["dino_model_id"], cache_dir=dino_dir
        ).to(device)
    model.eval()

    n = len(frame_files)
    k = min(max(int(cfg_m.get("detect_frames", 6)), 4), n)
    idxs = np.linspace(0, n - 1, k).round().astype(int)

    raw_prompt = str(cfg_m.get("prompt") or "object").strip().lower() or "object"
    prompts_to_try = [raw_prompt]
    for alt in ["object", "item", "product"]:
        if alt not in raw_prompt and alt not in prompts_to_try:
            prompts_to_try.append(alt)

    box_thresh = float(cfg_m.get("box_threshold", 0.30))
    text_thresh = float(cfg_m.get("text_threshold", 0.25))
    pad_frac = float(cfg_m.get("box_pad_frac", 0.02))
    pad_bottom = float(cfg_m.get("base_pad_bottom_frac", 0.0))

    best = None
    keyframe_boxes: dict[int, list[float]] = {}
    keyframe_scores: dict[int, float] = {}
    ref_img_size = (1280, 720)
    min_needed_kf = min(2, n)

    try:
        for p_try in prompts_to_try:
            p_query = p_try if p_try.endswith(".") else f"{p_try}."
            print(f"[Step 2] Detecting focus box with prompt '{p_try}' across {len(idxs)} keyframes...")

            for i in tqdm(idxs, desc=f"Step 2a: detect '{p_try}'"):
                img = Image.open(frames_dir / frame_files[i]).convert("RGB")
                w_img, h_img = img.size
                ref_img_size = (w_img, h_img)
                inputs = processor(images=img, text=p_query, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                try:
                    result = processor.post_process_grounded_object_detection(
                        outputs, inputs.input_ids,
                        box_threshold=box_thresh,
                        text_threshold=text_thresh,
                        target_sizes=[img.size[::-1]],
                    )[0]
                except TypeError:
                    result = processor.post_process_grounded_object_detection(
                        outputs,
                        threshold=box_thresh,
                        text_threshold=text_thresh,
                        target_sizes=[img.size[::-1]],
                    )[0]
                if len(result["scores"]) == 0:
                    continue

                ranked = score_detection_candidates(
                    [b.tolist() for b in result["boxes"]],
                    [float(s) for s in result["scores"]],
                    (w_img, h_img),
                    cfg_m=cfg_m,
                    depth_map=keyframe_depths.get(int(i)) if keyframe_depths else None,
                    depth_weight=depth_weight,
                )
                if not ranked:
                    continue

                adj_s, rbx, _raw_s = ranked[0]
                bw = rbx[2] - rbx[0]
                bh = rbx[3] - rbx[1]
                bot_pad = max(pad_frac, 0.035) + pad_bottom
                pbox = [
                    max(0.0, rbx[0] - (pad_frac + pad_bottom * 0.4) * bw),
                    max(0.0, rbx[1] - max(pad_frac, 0.025) * bh),
                    min(float(w_img), rbx[2] + (pad_frac + pad_bottom * 0.4) * bw),
                    min(float(h_img), rbx[3] + bot_pad * bh),
                ]
                if adj_s >= 0.25 and adj_s > keyframe_scores.get(int(i), -1.0):
                    keyframe_boxes[int(i)] = pbox
                    keyframe_scores[int(i)] = float(adj_s)
                if best is None or adj_s > best[0]:
                    best = (adj_s, int(i), pbox, rbx, p_try)

            if best is not None and len(keyframe_boxes) >= min_needed_kf:
                break
    finally:
        del model, processor
        clear_cuda_cache()

    if best is None:
        raise RuntimeError(
            f"No foreground object detected for prompts {prompts_to_try} across {k} keyframes. "
            "Try passing --prompt '<object>' or lowering masking.box_threshold in configs/default.yaml."
        )

    score, frame_idx, padded_box, raw_box, prompt_used = best
    if frame_idx not in keyframe_boxes:
        keyframe_boxes[frame_idx] = padded_box

    n_raw_kf = len(keyframe_boxes)
    keyframe_boxes = filter_consistent_keyframe_boxes(keyframe_boxes, frame_idx, ref_img_size, cfg_m=cfg_m)
    if len(keyframe_boxes) < n_raw_kf:
        print(
            f"  [Step 2] Temporal box consistency filter kept {len(keyframe_boxes)}/{n_raw_kf} keyframes "
            "(rejected outlier support/background boxes)"
        )

    extra_msg = f", base_pad={pad_bottom:.0%}" if pad_bottom > 0 else ""
    print(
        f"[Step 2] Detected '{prompt_used}' on {len(keyframe_boxes)} consistent keyframes "
        f"(best: {frame_files[frame_idx]}, score={score:.2f}, box={[round(v, 1) for v in padded_box]}{extra_msg})"
    )
    return frame_idx, padded_box, raw_box, keyframe_boxes


def _build_sam2_prompts(
    img_path: Path,
    raw_box: list[float],
    pad_bottom: float,
    is_box: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if pad_bottom > 0 or not is_box:
        return None, None
    img = cv2.imread(str(img_path))
    if img is None:
        return None, None
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = raw_box
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 20:
        return None, None
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_h, r_w = max(1, int(0.15 * bh)), max(1, int(0.15 * bw))
    y_lo, y_hi = max(0, int(cy) - r_h), min(h_img, int(cy) + r_h)
    x_lo, x_hi = max(0, int(cx) - r_w), min(w_img, int(cx) + r_w)
    center_patch = lab[y_lo:y_hi, x_lo:x_hi]
    center_mean = center_patch.mean(axis=(0, 1))
    center_std = center_patch.std(axis=(0, 1)) + 10.0

    pos_pts = [
        [cx, cy],
        [cx, max(y1 + 5, cy - 0.18 * bh)],
        [max(x1 + 5, cx - 0.18 * bw), cy],
        [min(x2 - 5, cx + 0.18 * bw), cy],
        [cx, min(y2 - 10, cy + 0.28 * bh)],
    ]
    cand_neg = [
        [cx, min(h_img - 5, y2 + 0.05 * bh)],
        [x1 + 0.20 * bw, min(h_img - 5, y2 + 0.05 * bh)],
        [x2 - 0.20 * bw, min(h_img - 5, y2 + 0.05 * bh)],
        [cx, min(h_img - 5, y2 + 0.08 * bh)],
    ]
    neg_pts = []
    for px, py in cand_neg:
        ix = int(np.clip(px, 0, w_img - 1))
        iy = int(np.clip(py, 0, h_img - 1))
        dist = float(np.linalg.norm((lab[iy, ix] - center_mean) / center_std))
        if dist > 1.8 or py > y2 + 2:
            neg_pts.append([px, py])

    all_pts = np.array(pos_pts + neg_pts, dtype=np.float32)
    all_labels = np.array([1] * len(pos_pts) + [0] * len(neg_pts), dtype=np.int32)
    return all_pts, all_labels


def fill_small_mask_holes(mask: np.ndarray, max_hole_area_frac: float = 0.015) -> np.ndarray:
    """Fill only tiny specular/label pinholes while preserving genuine through-holes in a binary mask."""
    hm, wm = mask.shape
    fg_area = float(np.sum(mask > 127))
    if fg_area <= 0.0:
        return mask
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    fill_mask = np.zeros((hm + 4, wm + 4), np.uint8)
    inv = cv2.bitwise_not(padded)
    cv2.floodFill(inv, fill_mask, (0, 0), 0)
    holes = inv[1:-1, 1:-1]
    if not np.any(holes > 0):
        return mask
    max_hole_px = float(max_hole_area_frac) * fg_area
    n_lbl, lbl_im, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    out = mask.copy()
    for lbl in range(1, n_lbl):
        if float(stats[lbl, cv2.CC_STAT_AREA]) <= max_hole_px:
            out[lbl_im == lbl] = 255
    return out


def run(sample_name: str, cfg: dict[str, Any]) -> None:
    m = cfg["masking"]
    device = get_device()
    sdir = paths.sample_dir(sample_name)
    frames_dir = sdir / "frames_sharp"
    frame_files = sorted(p.name for p in frames_dir.glob("frame_*.jpg"))
    if not frame_files:
        raise FileNotFoundError(f"Khong co frame trong {frames_dir}, chay Buoc 1 truoc.")

    depth_cfg = dict(cfg.get("depth", {}) or {})
    use_depth_prior = bool(depth_cfg.get("enable_masking_prior", False))
    export_depth_kf = bool(depth_cfg.get("export_keyframes", False))
    depth_weight = float(depth_cfg.get("masking_prior_weight", 0.25)) if use_depth_prior else 0.0
    keyframe_depths: dict[int, np.ndarray] = {}

    if use_depth_prior or export_depth_kf:
        from nckh_2.backends.depth_estimator import OfflineDepthEstimator, has_local_depth_weights

        if has_local_depth_weights(depth_cfg):
            n_f = len(frame_files)
            k_det = min(max(int(m.get("detect_frames", 6)), 4), n_f)
            kf_idxs = np.linspace(0, n_f - 1, k_det).round().astype(int)
            target_idxs = list(range(n_f)) if export_depth_kf else [int(i) for i in kf_idxs]
            depth_dir = sdir / "depth_maps"
            if export_depth_kf:
                depth_dir.mkdir(exist_ok=True)
            est = OfflineDepthEstimator(depth_cfg, device=device)
            try:
                est.load()
                print(
                    f"[Step 2] Running offline FP16 depth prior on {len(target_idxs)} frames "
                    f"(input_size={est.input_size})..."
                )
                kf_set = {int(i) for i in kf_idxs}
                for f_idx in target_idxs:
                    bgr = cv2.imread(str(frames_dir / frame_files[f_idx]))
                    if bgr is None:
                        continue
                    d_norm = est.predict(bgr)
                    if use_depth_prior and f_idx in kf_set:
                        keyframe_depths[f_idx] = d_norm
                    if export_depth_kf:
                        np.save(str(depth_dir / frame_files[f_idx].replace(".jpg", ".npy")), d_norm)
            finally:
                # Always release 100% of depth VRAM before loading Grounding DINO + SAM 2
                est.unload()
        else:
            print("[Step 2] Skipping depth prior: local offline depth weights not found in models/.")

    anchor_idx, box, raw_box, keyframe_boxes = _detect_box(
        frames_dir,
        frame_files,
        m,
        device,
        keyframe_depths=keyframe_depths if use_depth_prior else None,
        depth_weight=depth_weight,
    )
    pad_bottom = float(m.get("base_pad_bottom_frac", 0.0))
    use_point_refinement = bool(m.get("use_point_refinement", False))
    pts_prompt, lbl_prompt = (None, None)
    if use_point_refinement:
        pts_prompt, lbl_prompt = _build_sam2_prompts(
            frames_dir / frame_files[anchor_idx], raw_box, pad_bottom, is_box=True
        )

    from sam2.build_sam import build_sam2_video_predictor

    vframes_dir = sdir / "_sam2_frames"
    if vframes_dir.exists():
        shutil.rmtree(vframes_dir)
    vframes_dir.mkdir()
    for new_i, name in enumerate(frame_files):
        shutil.copy(frames_dir / name, vframes_dir / f"{new_i}.jpg")

    sam2_cfg = m["sam2_config"]
    sam2_ckpt = str(paths.resolve_project_path(m["sam2_checkpoint"]))
    predictor = build_sam2_video_predictor(sam2_cfg, sam2_ckpt, device=device)
    state = predictor.init_state(video_path=str(vframes_dir))

    for k_idx, k_box in sorted(keyframe_boxes.items()):
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=k_idx,
            obj_id=1,
            box=np.array(k_box, dtype=np.float32),
            points=pts_prompt if k_idx == anchor_idx else None,
            labels=lbl_prompt if k_idx == anchor_idx else None,
        )

    masks_dir = sdir / "masks"
    masks_dir.mkdir(exist_ok=True)
    for old in masks_dir.glob("frame_*.png"):
        old.unlink()

    save_cutouts = bool(m.get("save_cutouts", False))
    cutouts_dir = sdir / "cutouts"
    if save_cutouts:
        cutouts_dir.mkdir(exist_ok=True)
        for old in cutouts_dir.glob("frame_*.jpg"):
            old.unlink()

    dilate_px = m.get("dilate_px", 0)
    kernel_dilate = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8) if dilate_px > 0 else None
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    saved_mask_indices: set[int] = set()

    def _save(frame_idx: int, mask_logits: torch.Tensor) -> None:
        raw = (mask_logits[0] > 0.0).cpu().numpy()
        mask = raw[0].astype(np.uint8) * 255
        num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_lbl = 1 + int(np.argmax(areas))
            max_area = float(areas[largest_lbl - 1])
            lx = stats[largest_lbl, cv2.CC_STAT_LEFT]
            ly = stats[largest_lbl, cv2.CC_STAT_TOP]
            lw = stats[largest_lbl, cv2.CC_STAT_WIDTH]
            lh = stats[largest_lbl, cv2.CC_STAT_HEIGHT]
            keep_lbls = [largest_lbl]
            for lbl in range(1, num_labels):
                if lbl == largest_lbl:
                    continue
                area_c = float(stats[lbl, cv2.CC_STAT_AREA])
                cx_c, cy_c = centroids[lbl]
                if area_c >= 0.015 * max_area and (lx - 0.1 * lw <= cx_c <= lx + 1.1 * lw) and (ly - 0.35 * lh <= cy_c <= ly + 1.1 * lh):
                    keep_lbls.append(lbl)
            mask = np.where(np.isin(labels_im, keep_lbls), 255, 0).astype(np.uint8)

        max_hole_frac = float(m.get("fill_small_holes_max_area_frac", 0.015))
        mask = fill_small_mask_holes(mask, max_hole_area_frac=max_hole_frac)

        if bool(m.get("bridge_bottom_notch", False)):
            hm, wm = mask.shape
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                bx, by, bw, bh = cv2.boundingRect(c)
                if bw >= 30 and bh >= 30:
                    c_pts = c.reshape(-1, 2)
                    left_pts = c_pts[(c_pts[:, 0] >= bx) & (c_pts[:, 0] <= bx + 0.25 * bw)]
                    right_pts = c_pts[(c_pts[:, 0] >= bx + 0.75 * bw) & (c_pts[:, 0] <= bx + bw)]
                    if len(left_pts) > 0 and len(right_pts) > 0:
                        p_left = left_pts[np.argmax(left_pts[:, 1])]
                        p_right = right_pts[np.argmax(right_pts[:, 1])]
                        bridge_mask = mask.copy()
                        cv2.line(bridge_mask, tuple(p_left), tuple(p_right), 255, thickness=max(3, int(0.015 * bh)))
                        padded_b = cv2.copyMakeBorder(bridge_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                        fill_mask_b = np.zeros((hm + 4, wm + 4), np.uint8)
                        inv_b = cv2.bitwise_not(padded_b)
                        cv2.floodFill(inv_b, fill_mask_b, (0, 0), 0)
                        trapped_holes = inv_b[1:-1, 1:-1]
                        if int(np.sum(trapped_holes > 0)) >= 0.01 * (bw * bh):
                            mask = cv2.bitwise_or(bridge_mask, trapped_holes)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        if kernel_dilate is not None:
            mask = cv2.dilate(mask, kernel_dilate)
        mask_path = masks_dir / frame_files[frame_idx].replace(".jpg", ".png")
        if not cv2.imwrite(str(mask_path), mask):
            raise OSError(f"Failed to write propagated mask: {mask_path}")
        saved_mask_indices.add(int(frame_idx))

        if save_cutouts:
            orig_img = cv2.imread(str(frames_dir / frame_files[frame_idx]))
            if orig_img is not None:
                m_cut = (
                    cv2.resize(mask, (orig_img.shape[1], orig_img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    if mask.shape[:2] != orig_img.shape[:2]
                    else mask
                )
                cutout = cv2.bitwise_and(orig_img, orig_img, mask=m_cut)
                cv2.imwrite(str(cutouts_dir / frame_files[frame_idx]), cutout, [cv2.IMWRITE_JPEG_QUALITY, 95])

    first_anchor = min(keyframe_boxes.keys())
    from contextlib import nullcontext
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda") and torch.cuda.is_available()
        else nullcontext()
    )
    try:
        with torch.inference_mode(), amp_ctx:
            for frame_idx, _obj_ids, mask_logits in tqdm(
                predictor.propagate_in_video(state, start_frame_idx=first_anchor, reverse=False),
                desc="Buoc 2b: lan truyen xuoi",
            ):
                _save(frame_idx, mask_logits)
            if first_anchor > 0:
                for frame_idx, _obj_ids, mask_logits in tqdm(
                    predictor.propagate_in_video(state, start_frame_idx=first_anchor, reverse=True),
                    desc="Buoc 2c: lan truyen nguoc",
                ):
                    if frame_idx != first_anchor:
                        _save(frame_idx, mask_logits)
    finally:
        del state, predictor
        shutil.rmtree(vframes_dir, ignore_errors=True)
        clear_cuda_cache()

    missing_mask_indices = sorted(set(range(len(frame_files))) - saved_mask_indices)
    if missing_mask_indices:
        preview = ", ".join(str(i) for i in missing_mask_indices[:10])
        raise RuntimeError(
            f"SAM 2 propagation incomplete: missing {len(missing_mask_indices)} frame masks "
            f"(indices: {preview})"
        )

    # Compute and persist mask quality diagnostics (area coverage, temporal IoU, area/aspect jumps, holes)
    try:
        import json
        loaded_masks = [
            cv2.imread(str(masks_dir / fn.replace(".jpg", ".png")), cv2.IMREAD_GRAYSCALE)
            for fn in frame_files
        ]
        diag = compute_mask_diagnostics(loaded_masks, cfg_m=m)
        diag_path = paths.output_dir(sample_name) / "mask_diagnostics.json"
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
        if diag["warnings"]:
            print("  [Step 2 Mask Diagnostics Warnings]: " + ", ".join(diag["warnings"]))
    except Exception as err:
        print(f"  [Step 2] Skipped mask diagnostics: {err}")

    print(f"[Step 2] Created {len(saved_mask_indices)} Focus Masks -> {masks_dir}")


class MaskingStage:
    stage_id = 2
    title = "Tach phong (Grounded-SAM 2)"

    def execute(self, ctx: SceneContext) -> StageResult:
        run(ctx.sample_name, ctx.config)
        ctx.artifacts["masks"] = ctx.sample_dir / "masks"
        ctx.artifacts["cutouts"] = ctx.sample_dir / "cutouts"
        return StageResult(stage_id=self.stage_id, stage_name=self.title, success=True, artifacts=ctx.artifacts)
