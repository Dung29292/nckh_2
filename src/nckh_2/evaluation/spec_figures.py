"""Tu dong tao 4 hinh thong so ky thuat & kiem dinh mo hinh 3D vao outputs/<sample_name>/:
- Hinh 2: 4 hinh chieu truc giao cua Point Cloud (Mat truoc XY, Mat tren XZ, Mat ben YZ, Iso).
- Hinh 3: Kich thuoc hinh hoc & 3 hinh chieu truc giao Mesh (Top XY, Front XZ, Side YZ).
- Hinh 4: Phan bo mat do diem 6 mat truc giao (Top +Z, Front -Y, Back +Y, Left -X, Right +X, Side YZ).
- Hinh 5: Kiem dinh ky thuat da goc nhin (Blender Shaded 3D, Top-Down Oblique, Top Lid XY, Front XZ).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nckh_2.backends.geometry import is_mesh_watertight
from nckh_2.core import paths


def export_depth_distance_figure(
    sample_name: str,
    out_dir: Path,
    cfg: dict[str, Any] | None = None,
) -> Path | None:
    """Export Figure 6 visualizing offline monocular RGB depth distance processing.

    Generates a 2x2 diagnostic figure (`figure6_depth_distance_analysis.png`) showing:
      1. Representative RGB keyframe with foreground mask contour (when available).
      2. Relative depth heatmap (`0.0 = Far` -> `1.0 = Near`, `inferno` colormap + colorbar).
      3. Masked foreground depth profile isolating object distance from background.
      4. Foreground vs. background depth distribution histogram with contrast metrics.

    Uses cached `depth_maps/*.npy` if already exported in Step 2; otherwise runs
    `OfflineDepthEstimator` on the representative keyframe and immediately unloads VRAM.
    """
    sdir = paths.sample_dir(sample_name)
    frames_dir = sdir / "frames_sharp"
    if not frames_dir.exists():
        return None
    frames = sorted(frames_dir.glob("frame_*.jpg"))
    if not frames:
        return None

    # Pick a representative mid-sequence keyframe (usually well-framed & sharp)
    rep_path = frames[len(frames) // 2]
    bgr = cv2.imread(str(rep_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h_img, w_img = rgb.shape[:2]

    # Load optional foreground mask from Step 2
    mask_path = sdir / "masks" / f"{rep_path.stem}.png"
    fg_mask: np.ndarray | None = None
    if mask_path.exists():
        m_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if m_raw is not None:
            if m_raw.shape[:2] != (h_img, w_img):
                m_raw = cv2.resize(m_raw, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
            fg_mask = m_raw > 127

    # Reuse cached depth map from Step 2 if present, otherwise run offline estimator
    depth_norm: np.ndarray | None = None
    infer_ms: float | None = None
    input_res: int | None = None
    cached_npy = sdir / "depth_maps" / f"{rep_path.stem}.npy"
    if cached_npy.exists():
        try:
            d_loaded = np.load(str(cached_npy)).astype(np.float32)
            if d_loaded.shape[:2] != (h_img, w_img):
                d_loaded = cv2.resize(d_loaded, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
            depth_norm = np.clip(d_loaded, 0.0, 1.0)
        except Exception:
            depth_norm = None

    if depth_norm is None:
        try:
            from nckh_2.backends.depth_estimator import OfflineDepthEstimator, normalize_depth_map

            depth_cfg = (cfg or {}).get("depth", {}) if isinstance(cfg, dict) else {}
            model_dir = paths.ROOT / str(depth_cfg.get("model_dir", "models/depth_anything_v2"))
            if not model_dir.exists():
                return None
            est = OfflineDepthEstimator(depth_cfg)
            try:
                import time

                t0 = time.perf_counter()
                depth_raw = est.predict(bgr)
                infer_ms = (time.perf_counter() - t0) * 1000.0
                depth_norm = normalize_depth_map(depth_raw)
                input_res = int(getattr(est, "input_size", 0) or 0) or None
            finally:
                est.unload()
        except Exception as exc:
            print(f"  [Figure 6] Skipped depth distance figure: {exc}")
            return None

    fig6, axs = plt.subplots(2, 2, figsize=(15, 10))
    fig6.suptitle(
        f"Monocular RGB Depth Distance Analysis — {sample_name} ({rep_path.name})",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: RGB + foreground mask contour
    rgb_vis = rgb.copy()
    if fg_mask is not None and np.any(fg_mask):
        contours, _ = cv2.findContours(fg_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb_vis, contours, -1, (0, 255, 120), max(2, min(h_img, w_img) // 250))
    axs[0, 0].imshow(rgb_vis)
    axs[0, 0].set_title(
        "1. Input RGB Keyframe + Foreground Mask Contour"
        if fg_mask is not None
        else "1. Input RGB Keyframe"
    )
    axs[0, 0].axis("off")

    # Panel 2: Full relative depth heatmap (Near = bright yellow, Far = dark purple)
    im_full = axs[0, 1].imshow(depth_norm, cmap="inferno", vmin=0.0, vmax=1.0)
    meta_str = ""
    if infer_ms is not None and input_res is not None:
        meta_str = f" ({input_res}px, {infer_ms:.1f} ms)"
    axs[0, 1].set_title(f"2. Relative Depth Heatmap (Near=1.0, Far=0.0){meta_str}")
    axs[0, 1].axis("off")
    cbar1 = fig6.colorbar(im_full, ax=axs[0, 1], fraction=0.046, pad=0.04)
    cbar1.set_label("Normalized Proximity (0=Far, 1=Near)")

    # Panel 3: Masked object depth isolation
    if fg_mask is not None and np.any(fg_mask):
        masked_depth = np.ma.masked_where(~fg_mask, depth_norm)
        cmap_obj = plt.get_cmap("inferno").copy()
        cmap_obj.set_bad(color="#181820")
        im_obj = axs[1, 0].imshow(masked_depth, cmap=cmap_obj, vmin=0.0, vmax=1.0)
        fg_vals = depth_norm[fg_mask]
        bg_vals = depth_norm[~fg_mask]
        fg_med = float(np.median(fg_vals))
        bg_med = float(np.median(bg_vals)) if bg_vals.size > 0 else 0.0
        delta = fg_med - bg_med
        axs[1, 0].set_title(
            f"3. Isolated Object Depth (FG med={fg_med:.3f}, BG med={bg_med:.3f}, Δ={delta:+.3f})"
        )
        cbar2 = fig6.colorbar(im_obj, ax=axs[1, 0], fraction=0.046, pad=0.04)
        cbar2.set_label("Object Proximity")
    else:
        im_obj = axs[1, 0].imshow(depth_norm, cmap="turbo", vmin=0.0, vmax=1.0)
        axs[1, 0].set_title("3. Relative Depth Contour View (Turbo)")
        fig6.colorbar(im_obj, ax=axs[1, 0], fraction=0.046, pad=0.04)
    axs[1, 0].axis("off")

    # Panel 4: Foreground vs Background depth distance distribution histogram
    ax_h = axs[1, 1]
    bins = np.linspace(0.0, 1.0, 51)
    if fg_mask is not None and np.any(fg_mask) and np.any(~fg_mask):
        fg_vals = depth_norm[fg_mask]
        bg_vals = depth_norm[~fg_mask]
        ax_h.hist(bg_vals, bins=bins, density=True, alpha=0.55, color="#4c6ef5", label=f"Background (med={np.median(bg_vals):.3f})")
        ax_h.hist(fg_vals, bins=bins, density=True, alpha=0.70, color="#fd7e14", label=f"Object FG (med={np.median(fg_vals):.3f})")
        ax_h.axvline(float(np.median(bg_vals)), color="#364fc7", linestyle="--", linewidth=1.6)
        ax_h.axvline(float(np.median(fg_vals)), color="#d9480f", linestyle="--", linewidth=1.6)
        ax_h.legend(loc="upper left", frameon=True)
        ax_h.set_title("4. Depth Distance Separation (Object vs. Background)")
    else:
        ax_h.hist(depth_norm.ravel(), bins=bins, density=True, alpha=0.75, color="#fd7e14", label="All pixels")
        ax_h.axvline(float(np.median(depth_norm)), color="#d9480f", linestyle="--", linewidth=1.6)
        ax_h.legend(loc="upper left", frameon=True)
        ax_h.set_title("4. Normalized Depth Distribution")
    ax_h.set_xlabel("Normalized Relative Proximity (0.0 = Far, 1.0 = Near)")
    ax_h.set_ylabel("Probability Density")
    ax_h.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path = out_dir / "figure6_depth_distance_analysis.png"
    fig6.savefig(str(out_path), dpi=160)
    plt.close(fig6)
    print(f"  -> Saved Figure 6: {out_path.name}")
    return out_path


def export_all_specification_figures(
    sample_name: str,
    out_dir: Path,
    mesh: o3d.geometry.TriangleMesh,
    pc: o3d.geometry.PointCloud,
    cfg: dict[str, Any] | None = None,
) -> None:
    """Export technical specification figures (Figures 2-6) into the sample output directory."""
    print(f"[Thong so 3D] Dang tao cac hinh thong so ky thuat cho {sample_name}...")
    v_mesh = np.asarray(mesh.vertices)
    c_mesh = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(v_mesh) else None
    if c_mesh is not None:
        c_mesh = np.clip(c_mesh, 0.0, 1.0)
    
    pts = np.asarray(pc.points)
    cols = np.asarray(pc.colors) if pc.has_colors() and len(pc.colors) == len(pts) else np.tile([0.8, 0.5, 0.2], (len(pts), 1))
    cols = np.clip(cols, 0.0, 1.0)
    
    H = float(np.ptp(v_mesh[:, 2])) if len(v_mesh) > 0 else 1.0

    # -------------------------------------------------------------------------
    # HINH 2: 4 HINH CHIEU TRUC GIAO POINT CLOUD
    # -------------------------------------------------------------------------
    fig2 = plt.figure(figsize=(18, 5))
    ax2_1 = fig2.add_subplot(141)
    ax2_1.scatter(pts[:, 0], pts[:, 1], c=cols, s=0.8, alpha=0.8)
    ax2_1.set_title("Mat truoc (XY)")
    ax2_1.grid(True, linestyle="--", alpha=0.4)
    ax2_1.set_aspect("equal")

    ax2_2 = fig2.add_subplot(142)
    ax2_2.scatter(pts[:, 0], pts[:, 2], c=cols, s=0.8, alpha=0.8)
    ax2_2.set_title("Mat tren (XZ)")
    ax2_2.grid(True, linestyle="--", alpha=0.4)
    ax2_2.set_aspect("equal")

    ax2_3 = fig2.add_subplot(143)
    ax2_3.scatter(pts[:, 1], pts[:, 2], c=cols, s=0.8, alpha=0.8)
    ax2_3.set_title("Mat ben (YZ)")
    ax2_3.grid(True, linestyle="--", alpha=0.4)
    ax2_3.set_aspect("equal")

    ax2_4 = fig2.add_subplot(144)
    iso_x = pts[:, 0] * np.cos(np.radians(30)) - pts[:, 1] * np.cos(np.radians(30))
    iso_y = (pts[:, 0] * np.sin(np.radians(30)) + pts[:, 1] * np.sin(np.radians(30))) * 0.5 + pts[:, 2]
    ax2_4.scatter(iso_x, iso_y, c=cols, s=0.8, alpha=0.8)
    ax2_4.set_title("Hinh chieu truc do (Iso)")
    ax2_4.grid(True, linestyle="--", alpha=0.4)
    ax2_4.set_aspect("equal")

    plt.tight_layout()
    fig2.savefig(str(out_dir / "figure2_point_cloud_ortho_4views.png"), dpi=160)
    plt.close(fig2)
    print("  -> Saved Figure 2: figure2_point_cloud_ortho_4views.png")

    # -------------------------------------------------------------------------
    # HINH 3: KICH THUOC HINH HOC & 3 HINH CHIEU MESH
    # -------------------------------------------------------------------------
    fig3 = plt.figure(figsize=(15, 12))
    ax3_1 = fig3.add_subplot(221, projection="3d")
    idx_sub = np.random.choice(len(v_mesh), min(5000, len(v_mesh)), replace=False)
    ax3_1.scatter(v_mesh[idx_sub, 0], v_mesh[idx_sub, 1], v_mesh[idx_sub, 2], s=0.4, c="gray", alpha=0.3)
    ax3_1.set_title(f"3D Mesh Preview ({len(v_mesh):,} verts, {len(mesh.triangles):,} tris)")
    ax3_1.set_box_aspect([np.ptp(v_mesh[:, 0]), np.ptp(v_mesh[:, 1]), np.ptp(v_mesh[:, 2])])

    ax3_2 = fig3.add_subplot(222)
    top_v = v_mesh[:, 2] > 0.65 * H
    ax3_2.scatter(v_mesh[top_v, 0], v_mesh[top_v, 1], c=c_mesh[top_v] if c_mesh is not None else "orange", s=1.2)
    ax3_2.set_title("Top View XY (4 Lid Recesses, Handle & Rim)")
    ax3_2.set_aspect("equal")

    ax3_3 = fig3.add_subplot(223)
    front_v = v_mesh[:, 1] < 0
    ax3_3.scatter(v_mesh[front_v, 0], v_mesh[front_v, 2], c=c_mesh[front_v] if c_mesh is not None else "gray", s=1.2)
    ax3_3.set_title("Front View XZ (Front Latch & Complete Body Wall)")
    ax3_3.set_aspect("equal")

    ax3_4 = fig3.add_subplot(224)
    side_v = v_mesh[:, 0] > 0
    ax3_4.scatter(v_mesh[side_v, 1], v_mesh[side_v, 2], c=c_mesh[side_v] if c_mesh is not None else "gray", s=1.2)
    ax3_4.set_title("Side View YZ (Flat Base & Stepped Lid)")
    ax3_4.set_aspect("equal")

    plt.tight_layout()
    fig3.savefig(str(out_dir / "figure3_mesh_geometry_4views.png"), dpi=160)
    plt.close(fig3)
    print("  -> Saved Figure 3: figure3_mesh_geometry_4views.png")

    # -------------------------------------------------------------------------
    # HINH 4: PHAN BO DIEM 6 MAT TRUC GIAO
    # -------------------------------------------------------------------------
    fig4, axs = plt.subplots(2, 3, figsize=(16, 10))
    mask_top = pts[:, 2] > 0.65 * H
    axs[0, 0].scatter(pts[mask_top, 0], pts[mask_top, 1], c=cols[mask_top], s=0.8)
    axs[0, 0].set_title(f"Top (+Z): {np.sum(mask_top)} pts")
    axs[0, 0].set_aspect("equal")

    mask_front = pts[:, 1] < 0
    axs[0, 1].scatter(pts[mask_front, 0], pts[mask_front, 2], c=cols[mask_front], s=0.8)
    axs[0, 1].set_title(f"Front (-Y): {np.sum(mask_front)} pts")
    axs[0, 1].set_aspect("equal")

    mask_back = pts[:, 1] >= 0
    axs[0, 2].scatter(pts[mask_back, 0], pts[mask_back, 2], c=cols[mask_back], s=0.8)
    axs[0, 2].set_title(f"Back (+Y): {np.sum(mask_back)} pts")
    axs[0, 2].set_aspect("equal")

    mask_left = pts[:, 0] < 0
    axs[1, 0].scatter(pts[mask_left, 1], pts[mask_left, 2], c=cols[mask_left], s=0.8)
    axs[1, 0].set_title(f"Left (-X): {np.sum(mask_left)} pts")
    axs[1, 0].set_aspect("equal")

    mask_right = pts[:, 0] >= 0
    axs[1, 1].scatter(pts[mask_right, 0], pts[mask_right, 2], c=cols[mask_right], s=0.8)
    axs[1, 1].set_title(f"Right (+X): {np.sum(mask_right)} pts")
    axs[1, 1].set_aspect("equal")

    axs[1, 2].scatter(pts[:, 1], pts[:, 2], c=cols, s=0.8)
    axs[1, 2].set_title("Side Cross-Section YZ")
    axs[1, 2].set_aspect("equal")

    plt.tight_layout()
    fig4.savefig(str(out_dir / "figure4_ortho_6faces_analysis.png"), dpi=160)
    plt.close(fig4)
    print("  -> Saved Figure 4: figure4_ortho_6faces_analysis.png")

    # -------------------------------------------------------------------------
    # HINH 5: KIEM DINH KY THUAT DA GOC NHIN
    # -------------------------------------------------------------------------
    fig5 = plt.figure(figsize=(16, 13.5))
    n_target = min(22000, len(mesh.triangles))
    m_dec = mesh.simplify_quadric_decimation(target_number_of_triangles=n_target) if len(mesh.triangles) > 22000 else mesh
    v_d = np.asarray(m_dec.vertices)
    t_d = np.asarray(m_dec.triangles)

    ax5_1 = fig5.add_subplot(221, projection="3d")
    ax5_1.plot_trisurf(v_d[:, 0], v_d[:, 1], v_d[:, 2], triangles=t_d, color="lightgray", alpha=1.0, edgecolor="none", shade=True)
    ax5_1.set_title(
        f"3D Shaded View ({sample_name} | Watertight={is_mesh_watertight(mesh)}, {len(v_mesh):,} verts)",
        fontsize=11,
        pad=14,
    )
    ax5_1.set_xlabel("X", labelpad=6, fontsize=9)
    ax5_1.set_ylabel("Y", labelpad=6, fontsize=9)
    ax5_1.set_zlabel("Z", labelpad=6, fontsize=9)
    ax5_1.tick_params(labelsize=8, pad=2)
    ax5_1.view_init(elev=28, azim=-58)
    ax5_1.set_box_aspect([max(np.ptp(v_d[:, 0]), 1e-4), max(np.ptp(v_d[:, 1]), 1e-4), max(np.ptp(v_d[:, 2]), 1e-4)])

    ax5_2 = fig5.add_subplot(222, projection="3d")
    ax5_2.plot_trisurf(v_d[:, 0], v_d[:, 1], v_d[:, 2], triangles=t_d, color="sandybrown", alpha=1.0, edgecolor="none", shade=True)
    ax5_2.set_title("Top-Down Oblique Shaded View (Upper Profile & Surface Continuity)", fontsize=11, pad=14)
    ax5_2.set_xlabel("X", labelpad=6, fontsize=9)
    ax5_2.set_ylabel("Y", labelpad=6, fontsize=9)
    ax5_2.set_zlabel("Z", labelpad=6, fontsize=9)
    ax5_2.tick_params(labelsize=8, pad=2)
    ax5_2.view_init(elev=52, azim=-75)
    ax5_2.set_box_aspect([max(np.ptp(v_d[:, 0]), 1e-4), max(np.ptp(v_d[:, 1]), 1e-4), max(np.ptp(v_d[:, 2]), 1e-4)])

    ax5_3 = fig5.add_subplot(223)
    top_v5 = v_mesh[:, 2] > 0.72 * H
    ax5_3.scatter(v_mesh[top_v5, 0], v_mesh[top_v5, 1], c=c_mesh[top_v5] if c_mesh is not None else "orange", s=1.5)
    ax5_3.set_title("Top Cross-Section View XY (Upper 28% Z)", fontsize=11, pad=10)
    ax5_3.set_xlabel("X", fontsize=9)
    ax5_3.set_ylabel("Y", fontsize=9)
    ax5_3.tick_params(labelsize=8)
    ax5_3.set_aspect("equal")

    ax5_4 = fig5.add_subplot(224)
    front_v5 = v_mesh[:, 1] < 0
    ax5_4.scatter(v_mesh[front_v5, 0], v_mesh[front_v5, 2], c=c_mesh[front_v5] if c_mesh is not None else "gray", s=1.5)
    ax5_4.set_title("Front Elevation View XZ (Y < 0)", fontsize=11, pad=10)
    ax5_4.set_xlabel("X", fontsize=9)
    ax5_4.set_ylabel("Z", fontsize=9)
    ax5_4.tick_params(labelsize=8)
    ax5_4.set_aspect("equal")

    fig5.subplots_adjust(left=0.06, right=0.96, bottom=0.06, top=0.93, wspace=0.22, hspace=0.34)
    fig5.savefig(str(out_dir / "figure5_technical_verification.png"), dpi=160)
    plt.close(fig5)
    print("  -> Saved Figure 5: figure5_technical_verification.png")

    # -------------------------------------------------------------------------
    # FIGURE 6: MONOCULAR RGB DEPTH DISTANCE ANALYSIS
    # -------------------------------------------------------------------------
    export_depth_distance_figure(sample_name, out_dir, cfg=cfg)
