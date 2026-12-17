"""Buoc 3: Pose camera (COLMAP SfM) + Dense (COLMAP MVS hoac splatfacto) -> point cloud .ply.

Vao : data/samples/<mau>/frames_sharp/*.jpg, data/samples/<mau>/masks/*.png
Ra  : data/samples/<mau>/nerfstudio/         (colmap/, transforms.json, images/, masks/)
      outputs/<mau>/point_cloud.ply
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np

from nckh_2.backends.colmap_io import (
    TrajectoryDiagnostics,
    analyze_spherical_trajectory,
    count_colmap_images,
    load_camera_pose_records,
    read_colmap_sparse_positions,
)
from nckh_2.core import paths
from nckh_2.core.types import SceneContext, StageResult


def enhance_image_for_mvs(
    bgr: np.ndarray,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
    unsharp_amount: float = 0.35,
) -> np.ndarray:
    """Apply geometry-safe photometric enhancement (Lab L-channel CLAHE + gentle unsharp mask).

    Boosts local micro-contrast on low-texture white/black plastic surfaces so COLMAP SfM and
    PatchMatch MVS find denser multi-view correspondences without hallucinating fake textures.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return bgr
    out = bgr
    if float(clahe_clip) > 0.0:
        grid = max(2, int(clahe_grid))
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(grid, grid))
        l_enh = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    amt = float(unsharp_amount)
    if amt > 0.0:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
        out = cv2.addWeighted(out, 1.0 + amt, blurred, -amt, 0.0)
    return out


def _prepare_colmap_images(sdir: Path, nf_dir: Path, rc: dict[str, Any]) -> Path:
    """Return image directory for COLMAP SfM/MVS, applying non-destructive enhance if enabled."""
    src_dir = sdir / "frames_sharp"
    if not bool(rc.get("enhance_enable", False)):
        return src_dir
    enh_dir = nf_dir / "colmap" / "images_enhanced"
    enh_dir.mkdir(parents=True, exist_ok=True)
    clip = float(rc.get("enhance_clahe_clip", 2.0))
    grid = int(rc.get("enhance_clahe_grid", 8))
    amt = float(rc.get("enhance_unsharp_amount", 0.35))
    src_files = sorted(src_dir.glob("frame_*.jpg"))
    existing = sorted(enh_dir.glob("frame_*.jpg"))
    if len(existing) == len(src_files) and len(existing) > 0:
        return enh_dir
    for p in src_files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        enh = enhance_image_for_mvs(img, clahe_clip=clip, clahe_grid=grid, unsharp_amount=amt)
        cv2.imwrite(str(enh_dir / p.name), enh, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(
        f"[Step 3] Photometric enhance (Lab CLAHE clip={clip:.1f}, grid={grid}, unsharp={amt:.2f}) "
        f"-> {len(src_files)} frames in {enh_dir.name}"
    )
    return enh_dir


def build_sequential_ring_pairs(
    image_names: list[str],
    overlap: int = 8,
    tail_frac: float = 0.15,
    out_path: Path | None = None,
) -> Path:
    """Generate sequential + circular ring-closure image pairs for COLMAP custom matching.

    Connects each frame i to its next `overlap` frames and closes the orbit ring by linking
    the trailing `tail_frac` frames back to the leading `tail_frac` frames.
    """
    n = len(image_names)
    pairs: set[tuple[int, int]] = set()
    ov = max(1, int(overlap))
    for i in range(n):
        for off in range(1, min(ov + 1, n)):
            j = i + off
            if j < n:
                pairs.add((i, j))
    # Circular loop closure between end of sequence and beginning of sequence
    k_tail = max(1, int(round(float(tail_frac) * n)))
    for i in range(max(0, n - k_tail), n):
        for j in range(0, min(k_tail, n)):
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))

    target = out_path if out_path is not None else Path("pairs.txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{image_names[a]} {image_names[b]}" for a, b in sorted(pairs)]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def resolve_matching_method(rc: dict[str, Any]) -> str:
    """Resolve effective COLMAP matching strategy from config and capture_mode.

    In `auto` mode:
      - `turntable`: selects `sequential_ring` (sequential neighbors + circular head-tail loop closure)
        so symmetric opposite object faces are never falsely cross-matched into a folded 180-deg arc.
      - `orbit`: selects `exhaustive` to lock multi-elevation cross-links across the static background.
    """
    raw = str(rc.get("matching_method", "auto")).strip().lower()
    if raw == "auto":
        cap_mode = str(rc.get("capture_mode", "orbit")).strip().lower()
        return "sequential_ring" if cap_mode == "turntable" else "exhaustive"
    return raw


def _run(cmd: list[str]) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _promote_largest_model(sparse_dir: Path) -> None:
    def size(d: Path) -> int:
        f = d / "images.bin"
        if not f.exists():
            f = d / "images.txt"
        return f.stat().st_size if f.exists() else 0

    models = sorted((d for d in sparse_dir.iterdir() if d.is_dir()), key=size, reverse=True)
    if not models:
        raise RuntimeError("COLMAP mapper khong tao ra model nao (khong dung duoc cap anh khoi tao).")
    best = models[0]
    print(f"[Buoc 3] COLMAP tao {len(models)} model; chon '{best.name}'")
    if best.name != "0":
        zero, tmp = sparse_dir / "0", sparse_dir / "_swap"
        if zero.exists():
            zero.rename(tmp)
        best.rename(zero)
        if tmp.exists():
            tmp.rename(sparse_dir / best.name)


def _finish_process_data(sdir: Path, nf_dir: Path, cfg: dict[str, Any] | None = None) -> Path:
    images = sdir / "frames_sharp"
    method = (cfg or {}).get("reconstruction", {}).get("method", "colmap_mvs")
    if method != "colmap_mvs":
        _run([
            "ns-process-data", "images",
            "--data", str(images),
            "--output-dir", str(nf_dir),
            "--skip-colmap",
            "--skip-image-processing",
        ])
    images_out = nf_dir / "images"
    images_out.mkdir(exist_ok=True)
    for p in images.glob("frame_*.jpg"):
        shutil.copy(p, images_out / p.name)
    return nf_dir


def _process_data_colmap_sfm(sdir: Path, nf_dir: Path, cfg: dict[str, Any]) -> Path:
    rc = cfg["reconstruction"]
    mask_files = list((sdir / "masks").glob("frame_*.png"))
    sfm_mask_mode = str(rc.get("sfm_mask_mode", "auto")).strip().lower()
    if sfm_mask_mode == "always":
        use_mask = len(mask_files) > 0
    elif sfm_mask_mode == "never":
        use_mask = False
    else:
        # auto: turntable rotates object against moving background -> MUST mask SfM;
        # orbit moves camera around static desk -> keep static bg for rock-solid SfM poses, then mask Dense MVS!
        use_mask = rc.get("capture_mode", "orbit") == "turntable" and len(mask_files) > 0

    colmap_dir = nf_dir / "colmap"
    (colmap_dir / "sparse").mkdir(parents=True)
    db = colmap_dir / "database.db"
    # Always use original sharp frames for SfM feature extraction; tile-based CLAHE shifts
    # local contrast across viewpoints and destabilizes SIFT descriptors & camera poses.
    images = sdir / "frames_sharp"

    peak_thresh = str(rc.get("sift_peak_threshold", 0.001))
    max_features = str(rc.get("sift_max_features", 16384))
    camera_model = str(rc.get("camera_model", "SIMPLE_RADIAL"))
    single_camera = "1" if bool(rc.get("single_camera", True)) else "0"

    extract = [
        "colmap", "feature_extractor",
        "--database_path", str(db),
        "--image_path", str(images),
        "--ImageReader.single_camera", single_camera,
        "--ImageReader.camera_model", camera_model,
        "--FeatureExtraction.use_gpu", "1",
        "--SiftExtraction.peak_threshold", peak_thresh,
        "--SiftExtraction.max_num_features", max_features,
    ]
    if use_mask:
        mask_dir = colmap_dir / "masks"
        mask_dir.mkdir()
        for m in (sdir / "masks").glob("frame_*.png"):
            shutil.copy(m, mask_dir / f"{m.stem}.jpg.png")
        extract += ["--ImageReader.mask_path", str(mask_dir)]
    _run(extract)

    overlap = str(rc.get("sequential_overlap", 20))
    ring_overlap = int(rc.get("ring_overlap", 8))
    ring_tail_frac = float(rc.get("ring_tail_frac", 0.15))
    min_inliers = str(rc.get("matching_min_inliers", 8))
    max_ratio = str(rc.get("matching_max_ratio", 0.85))
    loop_det = bool(rc.get("loop_detection", True))
    loop_period = str(rc.get("loop_detection_period", 10))
    vocab_tree = str(rc.get("vocab_tree_path", "") or "").strip()
    guided = "1" if bool(rc.get("matching_guided", True)) else "0"
    match_method = resolve_matching_method(rc)
    has_vocab = bool(loop_det and vocab_tree and Path(vocab_tree).exists())

    # Select matching strategy: sequential_ring prevents 180-deg folding on symmetric turntable objects
    # while running ~3-4x faster than exhaustive matching.
    if match_method == "sequential_ring":
        img_names = sorted(p.name for p in images.glob("frame_*.jpg"))
        pairs_file = build_sequential_ring_pairs(
            img_names,
            overlap=ring_overlap,
            tail_frac=ring_tail_frac,
            out_path=colmap_dir / "ring_pairs.txt",
        )
        print(
            f"[Step 3] Using sequential_ring matching (overlap={ring_overlap}, "
            f"tail_frac={ring_tail_frac:.2f}) -> {pairs_file.name}"
        )
        _run([
            "colmap", "matches_importer",
            "--database_path", str(db),
            "--match_list_path", str(pairs_file),
            "--match_type", "pairs",
            "--FeatureMatching.use_gpu", "1",
            "--FeatureMatching.guided_matching", guided,
            "--SiftMatching.max_ratio", max_ratio,
            "--TwoViewGeometry.min_num_inliers", min_inliers,
        ])
    elif match_method == "sequential":
        seq_cmd = [
            "colmap", "sequential_matcher",
            "--database_path", str(db),
            "--FeatureMatching.use_gpu", "1",
            "--FeatureMatching.guided_matching", guided,
            "--SiftMatching.max_ratio", max_ratio,
            "--SequentialMatching.overlap", overlap,
            "--SequentialMatching.quadratic_overlap", "1",
            "--TwoViewGeometry.min_num_inliers", min_inliers,
        ]
        if has_vocab:
            seq_cmd += [
                "--SequentialMatching.loop_detection", "1",
                "--SequentialMatching.loop_detection_period", loop_period,
                "--SequentialMatching.vocab_tree_path", vocab_tree,
            ]
        _run(seq_cmd)
    else:
        exh_cmd = [
            "colmap", "exhaustive_matcher",
            "--database_path", str(db),
            "--FeatureMatching.use_gpu", "1",
            "--FeatureMatching.guided_matching", guided,
            "--SiftMatching.max_ratio", max_ratio,
            "--TwoViewGeometry.min_num_inliers", min_inliers,
        ]
        _run(exh_cmd)

    _run([
        "colmap", "mapper",
        "--database_path", str(db),
        "--image_path", str(images),
        "--output_path", str(colmap_dir / "sparse"),
        "--Mapper.min_num_matches", str(rc.get("mapper_min_num_matches", 8)),
        "--Mapper.init_min_num_inliers", str(rc.get("mapper_init_min_num_inliers", 20)),
        "--Mapper.abs_pose_min_num_inliers", str(rc.get("mapper_abs_pose_min_num_inliers", 8)),
        "--Mapper.filter_max_reproj_error", str(rc.get("mapper_filter_max_reproj_error", 6.0)),
        "--Mapper.tri_ignore_two_view_tracks", "0",
    ])
    _promote_largest_model(colmap_dir / "sparse")
    return _finish_process_data(sdir, nf_dir, cfg)


def _process_data(sdir: Path, cfg: dict[str, Any]) -> Path:
    nf_dir = sdir / "nerfstudio"
    if nf_dir.exists():
        shutil.rmtree(nf_dir)
    return _process_data_colmap_sfm(sdir, nf_dir, cfg)


def _check_poses(
    sample_name: str,
    nf_dir: Path,
    sdir: Path,
    cfg: dict[str, Any],
) -> TrajectoryDiagnostics | None:
    rc = cfg["reconstruction"]
    min_ratio = float(rc.get("min_pose_ratio", 0.5))
    warn_collapse = bool(rc.get("warn_pose_collapse", True))
    tj = nf_dir / "transforms.json"
    n_all = len(list((sdir / "frames_sharp").glob("frame_*.jpg")))

    if tj.exists():
        data = json.loads(tj.read_text(encoding="utf-8"))
        n_pose = len(data.get("frames", []))
    else:
        sparse_0 = nf_dir / "colmap" / "sparse" / "0"
        n_pose = count_colmap_images(sparse_0)

    print(f"[Step 3] Registered {n_pose}/{n_all} images")
    if n_pose / max(n_all, 1) < min_ratio:
        raise RuntimeError(
            f"Only {n_pose}/{n_all} images registered (< {min_ratio:.0%}). "
            "Stopping: insufficient SfM poses for dense reconstruction."
        )

    pose_records = load_camera_pose_records(sample_name)
    if len(pose_records) < 3:
        return None

    diag = analyze_spherical_trajectory(
        pose_records,
        cfg_diag=rc.get("pose_diagnostics", {}),
        cfg_adapt=cfg.get("adaptive", {}),
    )
    diag_path = paths.output_dir(sample_name) / "pose_diagnostics.json"
    diag.save(diag_path)

    print(
        f"  Camera trajectory: coverage={diag.theta_cov_deg:.1f} deg | "
        f"max_gap={diag.max_angular_gap_deg:.1f} deg | "
        f"elev_span={diag.elevation_span_deg:.1f} deg | "
        f"profile={diag.radius_profile}"
    )
    if warn_collapse and diag.warnings:
        print("  [SfM Pose Diagnostics Warnings]: " + ", ".join(diag.warnings))
        if (n_pose / max(n_all, 1)) >= 0.80 and diag.theta_cov_deg < 180.0:
            print(
                "  [SfM Pose Folding Warning]: >=80% frames registered yet azimuth coverage is "
                f"only {diag.theta_cov_deg:.1f} deg. This indicates pose collapse/folding "
                "(e.g., symmetric opposite faces or static mirror reflections in turntable mode); "
                "use matching_method=sequential_ring or capture in --mode orbit."
            )
    return diag


def _attach_masks(nf_dir: Path, masks_dir: Path) -> None:
    tj_path = nf_dir / "transforms.json"
    data = json.loads(tj_path.read_text(encoding="utf-8"))
    masks_out = nf_dir / "masks"
    masks_out.mkdir(exist_ok=True)
    n_matched = 0
    for frame in data["frames"]:
        img_name = Path(frame["file_path"]).name
        mask_src = masks_dir / Path(img_name).with_suffix(".png").name
        if not mask_src.exists():
            continue
        mask_dst = masks_out / mask_src.name
        shutil.copy(mask_src, mask_dst)
        frame["mask_path"] = f"masks/{mask_dst.name}"
        n_matched += 1
    tj_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[Buoc 3] Gan mask cho {n_matched}/{len(data['frames'])} frame")


def _train_splatfacto(nf_dir: Path, sample_name: str) -> Path:
    out_dir = paths.sample_dir(sample_name) / "nerfstudio_output"
    _run([
        "ns-train", "splatfacto",
        "--data", str(nf_dir),
        "--output-dir", str(out_dir),
        "--viewer.quit-on-train-completion", "True",
        "--pipeline.datamanager.cache-images", "cpu",
        "--max-num-iterations", "15000",
    ])
    configs = sorted(out_dir.rglob("config.yml"))
    if not configs:
        raise RuntimeError("Khong tim thay config.yml sau khi train.")
    return configs[-1]


def _export_pointcloud(config_yml: Path, sample_name: str) -> Path:
    export_dir = paths.sample_dir(sample_name) / "nerfstudio_export"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    _run([
        "ns-export", "gaussian-splat",
        "--load-config", str(config_yml),
        "--output-dir", str(export_dir),
    ])
    ply_files = list(export_dir.glob("*.ply"))
    if not ply_files:
        raise RuntimeError(f"ns-export khong tao ra file .ply trong {export_dir}")
    out_ply = paths.output_dir(sample_name) / "point_cloud.ply"
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ply_files[0], out_ply)
    return out_ply


def _count_ply_vertices(ply_path: Path) -> int:
    """Fast header-only vertex count reader for binary/ASCII PLY files."""
    if not ply_path.exists():
        return 0
    try:
        with ply_path.open("rb") as f:
            for _ in range(64):
                line = f.readline()
                if not line:
                    break
                text = line.decode("ascii", errors="ignore").strip()
                if text.startswith("element vertex "):
                    return int(text.split()[2])
                if text == "end_header":
                    break
    except Exception:
        pass
    return 0


def _filter_fused_ply_by_masks(
    ply_path: Path,
    sdir: Path,
    min_consistency: float = 0.50,
    max_views: int = 24,
) -> tuple[int, int]:
    """Enforce multi-view mask consistency on a fused MVS point cloud.

    Projects 3D points into sampled calibrated views and removes points that project outside
    the foreground mask in more than (1 - min_consistency) of visible views.
    Returns (points_before, points_after).
    """
    if not ply_path.exists():
        return 0, 0
    try:
        import open3d as o3d
        from nckh_2.pipeline.completion.visibility import load_calibrated_views

        views = load_calibrated_views(sdir)
        if len(views) < 3:
            n_cur = _count_ply_vertices(ply_path)
            return n_cur, n_cur

        pc = o3d.io.read_point_cloud(str(ply_path))
        pts = np.asarray(pc.points, dtype=np.float64)
        n_before = len(pts)
        if n_before < 100:
            return n_before, n_before

        step = max(1, len(views) // max(int(max_views), 1))
        sampled = views[::step]
        inside_cnt = np.zeros(n_before, dtype=np.int32)
        vis_cnt = np.zeros(n_before, dtype=np.int32)

        for v in sampled:
            if v.mask_path is None or not v.mask_path.exists():
                continue
            m = cv2.imread(str(v.mask_path), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            hm, wm = m.shape[:2]
            sx = float(wm) / max(float(v.width), 1.0)
            sy = float(hm) / max(float(v.height), 1.0)
            x_cam = (pts @ v.R.T) + v.t[None, :]
            z = x_cam[:, 2]
            ok = z > 1.0e-4
            u = ((v.K[0, 0] * x_cam[:, 0] / np.maximum(z, 1.0e-6)) + v.K[0, 2]) * sx
            vv = ((v.K[1, 1] * x_cam[:, 1] / np.maximum(z, 1.0e-6)) + v.K[1, 2]) * sy
            in_img = ok & (u >= 0.0) & (u < wm - 1.0) & (vv >= 0.0) & (vv < hm - 1.0)
            if not np.any(in_img):
                continue
            vis_cnt[in_img] += 1
            ui = u[in_img].astype(np.int32)
            vi = vv[in_img].astype(np.int32)
            in_m = m[vi, ui] > 127
            idx = np.nonzero(in_img)[0][in_m]
            inside_cnt[idx] += 1

        has_vis = vis_cnt > 0
        cons = np.where(has_vis, inside_cnt / np.maximum(vis_cnt, 1), 1.0)
        keep = cons >= float(min_consistency)
        n_after = int(np.sum(keep))
        # Safety guard: if cameras/masks are grossly mismatched (<15% kept), do not wipe out the cloud
        if n_after < max(200, int(0.15 * n_before)) or n_after == n_before:
            return n_before, n_before

        pc_clean = pc.select_by_index(np.nonzero(keep)[0])
        o3d.io.write_point_cloud(str(ply_path), pc_clean)
        print(
            f"  [COLMAP MVS] Post-fusion mask filter (cons >= {min_consistency:.2f}, {len(sampled)} views): "
            f"{n_before:,} -> {n_after:,} pts (-{n_before - n_after:,} background/support pts)"
        )
        return n_before, n_after
    except Exception as err:
        print(f"  [COLMAP MVS] Skipped post-fusion mask filter: {err}")
        n_cur = _count_ply_vertices(ply_path)
        return n_cur, n_cur


def _prepare_undistorted_masks(
    sdir: Path,
    best_sparse: Path,
    dense: Path,
) -> tuple[Path | None, int]:
    """Lens-undistort Step 2 masks from raw camera model to COLMAP dense undistorted images."""
    import struct
    from nckh_2.backends.colmap_io import (
        read_cameras_bin_full,
        read_images_bin,
        undistort_mask_to_camera,
    )

    masks = sdir / "masks"
    if not any(masks.glob("frame_*.png")):
        return None, 0

    mask_dir = dense / "masks"
    mask_dir.mkdir(exist_ok=True)

    raw_cams: dict[int, dict[str, Any]] = {}
    raw_img_cam: dict[str, int] = {}
    undist_cams: dict[int, dict[str, Any]] = {}
    undist_img_cam: dict[str, int] = {}
    try:
        if (best_sparse / "cameras.bin").exists() and (best_sparse / "images.bin").exists():
            raw_cams = read_cameras_bin_full(best_sparse / "cameras.bin")
            raw_img_cam = {Path(n).name: int(cid) for n, cid, _, _ in read_images_bin(best_sparse / "images.bin")}
        if (dense / "sparse" / "cameras.bin").exists() and (dense / "sparse" / "images.bin").exists():
            undist_cams = read_cameras_bin_full(dense / "sparse" / "cameras.bin")
            undist_img_cam = {
                Path(n).name: int(cid) for n, cid, _, _ in read_images_bin(dense / "sparse" / "images.bin")
            }
    except (OSError, struct.error, KeyError, ValueError) as err:
        print(f"  [COLMAP MVS] Warning: failed to load camera distortion for masks ({err}); using resize fallback")

    n_undist_masks = 0
    for img_p in (dense / "images").glob("frame_*.jpg"):
        m_src = masks / f"{img_p.stem}.png"
        if not m_src.exists():
            continue
        img_u = cv2.imread(str(img_p))
        m_im = cv2.imread(str(m_src), cv2.IMREAD_GRAYSCALE)
        if img_u is not None and m_im is not None:
            hu, wu = img_u.shape[:2]
            r_cid = raw_img_cam.get(img_p.name)
            u_cid = undist_img_cam.get(img_p.name)
            if r_cid is not None and r_cid in raw_cams:
                m_im = undistort_mask_to_camera(
                    m_im,
                    raw_cam=raw_cams[r_cid],
                    undist_cam=undist_cams.get(u_cid) if u_cid is not None else None,
                    target_size=(wu, hu),
                )
                n_undist_masks += 1
            elif m_im.shape[:2] != (hu, wu):
                m_im = cv2.resize(m_im, (wu, hu), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(mask_dir / f"{img_p.name}.png"), m_im)
            cv2.imwrite(str(mask_dir / f"{img_p.stem}.png"), m_im)
        else:
            shutil.copy(m_src, mask_dir / f"{img_p.name}.png")
            shutil.copy(m_src, mask_dir / f"{img_p.stem}.png")
    if n_undist_masks > 0:
        models = sorted({c["model_name"] for c in raw_cams.values()})
        print(f"  [COLMAP MVS] Undistorted {n_undist_masks} masks using lens model(s): {', '.join(models)}")
    return mask_dir, n_undist_masks


def _dense_mvs(
    sdir: Path,
    nf_dir: Path,
    sample_name: str,
    cfg: dict[str, Any],
    pose_diag: TrajectoryDiagnostics | None = None,
) -> Path:
    rc = cfg["reconstruction"]
    dense = nf_dir / "dense"
    best_sparse = nf_dir / "colmap" / "sparse" / "0"
    if dense.exists():
        shutil.rmtree(dense)

    mvs_images = _prepare_colmap_images(sdir, nf_dir, rc)
    _run([
        "colmap", "image_undistorter",
        "--image_path", str(mvs_images),
        "--input_path", str(best_sparse),
        "--output_path", str(dense),
        "--output_type", "COLMAP",
        "--max_image_size", str(rc.get("mvs_max_image_size", 1080)),
    ])

    geom = bool(rc.get("mvs_geom_consistency", True))
    win_rad = int(rc.get("mvs_window_radius", 5))
    win_step = int(rc.get("mvs_window_step", 2))
    min_ncc = float(rc.get("mvs_filter_min_ncc", 0.05))
    num_iters = int(rc.get("mvs_num_iterations", 3))
    num_samples = int(rc.get("mvs_num_samples", 11))
    max_img_sz = int(rc.get("mvs_max_image_size", 1080))
    n_expected_imgs = max(1, len(list((dense / "images").glob("frame_*.jpg"))))
    try:
        _run([
            "colmap", "patch_match_stereo",
            "--workspace_path", str(dense),
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.max_image_size", str(max_img_sz),
            "--PatchMatchStereo.geom_consistency", "true" if geom else "false",
            "--PatchMatchStereo.window_radius", str(win_rad),
            "--PatchMatchStereo.window_step", str(win_step),
            "--PatchMatchStereo.num_iterations", str(num_iters),
            "--PatchMatchStereo.num_samples", str(num_samples),
            "--PatchMatchStereo.filter_min_ncc", str(min_ncc),
        ])
    except subprocess.CalledProcessError as err:
        n_photo = len(list((dense / "stereo" / "depth_maps").glob("*.photometric.bin")))
        n_geom = len(list((dense / "stereo" / "depth_maps").glob("*.geometric.bin")))
        min_ok = max(2, int(0.50 * n_expected_imgs))
        if max(n_photo, n_geom) >= min_ok:
            print(
                f"  [COLMAP MVS] Partial depth maps (photo={n_photo}, geom={n_geom}/{n_expected_imgs}); "
                f"continuing past exit {err.returncode}"
            )
        else:
            raise

    min_pixels = int(rc.get("mvs_min_num_pixels", 2))
    adaptive_min_px = bool(rc.get("mvs_adaptive_min_pixels", True))
    sparse_refuse_pts = int(rc.get("mvs_sparse_refuse_points", 15000))
    if adaptive_min_px and pose_diag is not None and min_pixels > 2:
        if pose_diag.has_significant_gap or pose_diag.num_poses < 25:
            print(
                f"  [COLMAP MVS] Large angular gap ({pose_diag.max_angular_gap_deg:.1f} deg) or low pose count "
                f"({pose_diag.num_poses}): adaptively relaxing StereoFusion.min_num_pixels {min_pixels} -> 2"
            )
            min_pixels = 2

    max_reproj = float(rc.get("mvs_max_reproj_error", 2.5))
    n_geom_maps = len(list((dense / "stereo" / "depth_maps").glob("*.geometric.bin")))
    use_geom_input = geom and (n_geom_maps >= max(2, int(0.50 * n_expected_imgs)))

    mask_dir, _ = _prepare_undistorted_masks(sdir, best_sparse, dense)

    def _run_fusion(m_px: int) -> int:
        cmd = [
            "colmap", "stereo_fusion",
            "--workspace_path", str(dense),
            "--workspace_format", "COLMAP",
            "--input_type", "geometric" if use_geom_input else "photometric",
            "--output_type", "PLY",
            "--output_path", str(dense / "fused.ply"),
            "--StereoFusion.min_num_pixels", str(m_px),
            "--StereoFusion.max_reproj_error", str(max_reproj),
        ]
        if mask_dir is not None:
            cmd += ["--StereoFusion.mask_path", str(mask_dir)]
        _run(cmd)
        return _count_ply_vertices(dense / "fused.ply")

    n_fused = _run_fusion(min_pixels)
    if adaptive_min_px and min_pixels > 2 and n_fused < sparse_refuse_pts:
        print(
            f"  [COLMAP MVS] Sparse fusion ({n_fused:,} < {sparse_refuse_pts:,} pts): "
            "re-fusing with StereoFusion.min_num_pixels=2 to recover low-texture faces"
        )
        min_pixels = 2
        n_fused = _run_fusion(min_pixels)

    if bool(rc.get("mvs_post_mask_filter", True)) and mask_dir is not None:
        mask_cons_thr = float(rc.get("mvs_mask_min_consistency", 0.50))
        _, n_fused = _filter_fused_ply_by_masks(dense / "fused.ply", sdir, min_consistency=mask_cons_thr)

    depth_fusion_stats = None
    if bool(cfg.get("depth", {}).get("enable_mvs_void_fill", False)):
        try:
            from nckh_2.backends.depth_fusion import fuse_aligned_depth_voids

            depth_fusion_stats = fuse_aligned_depth_voids(dense / "fused.ply", sdir, cfg=cfg)
            if depth_fusion_stats.total_points_after > 0:
                n_fused = int(depth_fusion_stats.total_points_after)
        except Exception as err:
            print(f"  [Depth Void-Fill] Skipped: {err}")

    # Record fusion metadata into pose_diagnostics.json so Step 4 can adjust 2-view floater filtering
    diag_path = paths.output_dir(sample_name) / "pose_diagnostics.json"
    if diag_path.exists():
        try:
            d_obj = json.loads(diag_path.read_text(encoding="utf-8"))
            d_obj["fusion_min_num_pixels_used"] = int(min_pixels)
            d_obj["fusion_geom_consistency_used"] = bool(use_geom_input)
            d_obj["fused_points"] = int(n_fused)
            if depth_fusion_stats is not None:
                d_obj["depth_void_fill_points_added"] = int(depth_fusion_stats.depth_points_added)
                d_obj["depth_void_fill_views_aligned"] = int(depth_fusion_stats.views_aligned)
                d_obj["depth_void_fill_median_inlier_ratio"] = float(depth_fusion_stats.median_inlier_ratio)
            diag_path.write_text(json.dumps(d_obj, indent=2), encoding="utf-8")
        except Exception:
            pass

    min_output_points = max(3, int(rc.get("mvs_min_output_points", 500)))
    if n_fused < min_output_points:
        raise RuntimeError(
            f"Dense fusion produced only {n_fused} points after optional depth completion; "
            f"at least {min_output_points} are required for meshing"
        )

    out_ply = paths.output_dir(sample_name) / "point_cloud.ply"
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(dense / "fused.ply", out_ply)
    return out_ply


def run(sample_name: str, cfg: dict[str, Any]) -> None:
    os.environ["MAX_JOBS"] = "1"
    os.environ["NINJA_FLAGS"] = "-j1"
    sdir = paths.sample_dir(sample_name)
    masks_dir = sdir / "masks"
    if not masks_dir.exists() or not any(masks_dir.glob("*.png")):
        raise FileNotFoundError(f"Khong co mask trong {masks_dir}, chay Buoc 2 truoc.")

    nf_dir = _process_data(sdir, cfg)
    pose_diag = _check_poses(sample_name, nf_dir, sdir, cfg)

    if cfg["reconstruction"].get("method", "colmap_mvs") == "colmap_mvs":
        print("[Step 3] Dense reconstruction via COLMAP MVS...")
        out_ply = _dense_mvs(sdir, nf_dir, sample_name, cfg, pose_diag=pose_diag)
    else:
        print("[Step 3] Attaching masks to transforms.json...")
        _attach_masks(nf_dir, masks_dir)
        print("[Step 3] Training splatfacto...")
        config_yml = _train_splatfacto(nf_dir, sample_name)
        print("[Step 3] Exporting point cloud...")
        out_ply = _export_pointcloud(config_yml, sample_name)
    print(f"[Step 3] Done -> {out_ply}")


class ReconstructStage:
    stage_id = 3
    title = "COLMAP + 3DGS"

    def execute(self, ctx: SceneContext) -> StageResult:
        run(ctx.sample_name, ctx.config)
        ctx.artifacts["point_cloud"] = ctx.output_dir / "point_cloud.ply"
        return StageResult(stage_id=self.stage_id, stage_name=self.title, success=True, artifacts=ctx.artifacts)
