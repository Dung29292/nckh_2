"""Loi tinh chinh mesh 3D (.obj/.ply) dung chung cho ca Pipeline Video, Single-File va Batch.

Thuc hien 5 pha con co the bat/tat qua cau hinh (ho tro ca dict phang lan YAML phan nhom):
  5a. Audit & Pose/Axis Skew Check (PCA/OBB + 6 mat)
  5b. Ghost-Shell Pruning & Optional Alignment (mac dinh: preserve he toa do goc)
  5c. Scale-Relative Cleanup & Topology Repair (clean_mesh_global, peel_slivers, spike filter)
  5d. Isotropic Remeshing & Drift-Monitored Volume-Preserving Smoothing
  5e. Attribute-Safe Export + JSON Ledger + 6-Side Visual Audit
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
import time
from typing import Any

import numpy as np
import open3d as o3d

from nckh_2.backends.alignment import (
    align_pca_canonical,
    align_to_reference_multistart,
    detect_and_prune_ghost_shells,
)
from nckh_2.backends.features import (
    MeshFeatureMap,
    classify_surface_curvature_zones,
    detect_mesh_features,
)
from nckh_2.backends.geometry import (
    MeshDiagnostics,
    clean_mesh_global,
    compute_mesh_diagnostics,
    export_obj,
    extract_obj_mtl_headers,
    ground_mesh_z0,
    interpolate_missing_surfaces_with_prior,
    is_mesh_watertight,
    isolate_target_component_by_prompt,
    make_watertight,
    peel_boundary_slivers,
    prune_excess_mesh_extrapolation,
    repair_mesh_watertight_direct,
    seal_micro_pinholes_preserve_through_holes,
)
from nckh_2.backends.remesh import isotropic_remesh
from nckh_2.backends.smoothing import (
    apply_controlled_bilateral_symmetry_fairing,
    apply_planar_box_symmetry_support,
    bilateral_normal_smooth,
    classify_seam_artifacts_vs_structural_details,
    drift_monitored_smooth,
    fair_axisymmetric_cylinder_and_nozzle,
    fair_high_curvature_pitting_and_silhouette,
    pre_smooth_trim_lumps_and_pits,
    reconstruct_symmetric_clean_half,
    reconstruct_symmetric_clean_half_auto,
    interpolate_point_confidence_to_mesh,
    lock_and_ground_flat_base,
    pymeshlab_two_step_smooth,
    restore_planar_faces_confidence_aware,
    sharpen_planar_intersection_edges,
    smooth_base_transition_seam,
    smooth_structural_grooves_anisotropic,
    suppress_mesh_spikes,
    suppress_misaligned_seam_artifacts,
    suppress_surface_blisters,
    transfer_observed_detail_residuals,
)
from nckh_2.evaluation.mesh_audit import (
    MeshAuditReport,
    audit_mesh,
    compute_mesh_comparison_metrics,
    compute_regional_confidence_map,
    evaluate_detail_preservation_guard,
    load_reference_points,
    print_audit_summary,
    render_6view_before_after_sheet,
    save_audit_comparison_figure,
    save_stage_ledger,
)
from nckh_2.evaluation.metrics import evaluate_detail_preservation


@dataclasses.dataclass
class RefineReport:
    """Bao cao kiem dinh chi tiet truoc/sau cua loi tinh chinh mesh."""

    before: MeshDiagnostics
    after: MeshDiagnostics
    components_removed: int
    zero_area_tris_removed: int
    ghost_shells_removed: int
    boundary_slivers_peeled: int
    spikes_suppressed: int
    remesh_applied: bool
    smooth_mode: str
    elapsed_sec: float
    audit_reports: list[MeshAuditReport] = dataclasses.field(default_factory=list)
    stage_notes: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "components_removed": self.components_removed,
            "zero_area_tris_removed": self.zero_area_tris_removed,
            "ghost_shells_removed": self.ghost_shells_removed,
            "boundary_slivers_peeled": self.boundary_slivers_peeled,
            "spikes_suppressed": self.spikes_suppressed,
            "remesh_applied": self.remesh_applied,
            "smooth_mode": self.smooth_mode,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "stage_notes": self.stage_notes,
        }


def _opt(cfg: dict[str, Any], section: str, key: str, default: Any, flat_aliases: tuple[str, ...] = ()) -> Any:
    """Doc tham so linh hoat tu ca YAML phan nhom (nested) lan dict phang (flat)."""
    for k in (key, *flat_aliases):
        if k in cfg:
            return cfg[k]
    sec = cfg.get(section)
    if isinstance(sec, dict):
        for k in (key, *flat_aliases):
            if k in sec:
                return sec[k]
    return default


def _snapshot_attributes(
    mesh: o3d.geometry.TriangleMesh,
) -> tuple[np.ndarray | None, np.ndarray | None, list[int] | None]:
    n_v = len(mesh.vertices)
    n_t = len(mesh.triangles)
    v_colors = (
        np.asarray(mesh.vertex_colors, dtype=np.float64).copy()
        if mesh.has_vertex_colors() and len(mesh.vertex_colors) == n_v
        else None
    )
    tri_uvs = (
        np.asarray(mesh.triangle_uvs, dtype=np.float64).copy()
        if mesh.has_triangle_uvs() and len(mesh.triangle_uvs) == 3 * n_t and n_t > 0
        else None
    )
    mat_ids = (
        list(mesh.triangle_material_ids)
        if mesh.has_triangle_material_ids() and len(mesh.triangle_material_ids) == n_t and n_t > 0
        else None
    )
    return v_colors, tri_uvs, mat_ids


def _restore_attributes(
    mesh: o3d.geometry.TriangleMesh,
    v_colors: np.ndarray | None,
    tri_uvs: np.ndarray | None,
    mat_ids: list[int] | None,
) -> None:
    if v_colors is not None and len(v_colors) == len(mesh.vertices):
        mesh.vertex_colors = o3d.utility.Vector3dVector(v_colors)
    if tri_uvs is not None and len(tri_uvs) == 3 * len(mesh.triangles):
        mesh.triangle_uvs = o3d.utility.Vector2dVector(tri_uvs)
    if mat_ids is not None and len(mat_ids) == len(mesh.triangles):
        mesh.triangle_material_ids = o3d.utility.IntVector(mat_ids)


def refine_mesh_with_report(
    mesh: o3d.geometry.TriangleMesh,
    r_cfg: dict[str, Any] | None = None,
    ref_points: np.ndarray | None = None,
    ref_confidence: np.ndarray | None = None,
    audit_only: bool = False,
    audit_dir: Path | None = None,
    mtl_headers: list[str] | None = None,
    target_prompt: str | None = None,
    sample_name: str = "",
) -> tuple[o3d.geometry.TriangleMesh, RefineReport]:
    """Loi tinh chinh 5 pha dung chung, bao toan he toa do goc & thuoc tinh."""
    t0 = time.perf_counter()
    cfg = dict(r_cfg or {})
    learned_memory_info: dict[str, Any] = {"loaded": False}
    if bool(cfg.get("use_learned_profiles", False)):
        try:
            from nckh_2.core.config import apply_learned_surface_profile
            wrapped = {"mesh_refine": cfg}
            iso_prompt = str(
                target_prompt
                or (cfg.get("target_isolation", {}) if isinstance(cfg.get("target_isolation"), dict) else {}).get("prompt", "")
                or ""
            ).strip()
            wrapped_merged, learned_memory_info = apply_learned_surface_profile(
                wrapped,
                prompt=iso_prompt,
                sample_name=sample_name,
                learned_path=cfg.get("learned_profiles_path"),
            )
            cfg = wrapped_merged.get("mesh_refine", cfg)
        except Exception as err:
            learned_memory_info = {"loaded": False, "error": str(err)}

    out = o3d.geometry.TriangleMesh(mesh)
    diag_before = compute_mesh_diagnostics(out)

    if diag_before.num_vertices == 0 or diag_before.num_triangles == 0:
        return out, RefineReport(
            before=diag_before,
            after=diag_before,
            components_removed=0,
            zero_area_tris_removed=0,
            ghost_shells_removed=0,
            boundary_slivers_peeled=0,
            spikes_suppressed=0,
            remesh_applied=False,
            smooth_mode="none",
            elapsed_sec=time.perf_counter() - t0,
        )

    out.compute_triangle_normals()
    out.compute_vertex_normals()
    orig_snapshot = o3d.geometry.TriangleMesh(out)

    ar_bad_thr = float(_opt(cfg, "diagnostics", "aspect_ratio_bad_thr", 4.0))
    ang_bad_deg = float(_opt(cfg, "diagnostics", "min_angle_bad_deg", 15.0))
    enable_audit = bool(_opt(cfg, "audit", "enable_report", audit_dir is not None))
    save_inter = bool(_opt(cfg, "audit", "save_intermediates", False)) and (audit_dir is not None)

    audit_reports: list[MeshAuditReport] = []
    stage_notes: dict[str, Any] = {}
    if learned_memory_info.get("loaded"):
        stage_notes["learned_remediation_memory"] = learned_memory_info

    # --- PHA 5a: Chan doan ban dau & Kiem tra lech truc (PCA/OBB + 6 mat) ---
    if enable_audit or audit_only:
        rep_in = audit_mesh(
            out,
            stage_label="stage0_input",
            ref_points=ref_points,
            aspect_ratio_bad_thr=ar_bad_thr,
            min_angle_bad_deg=ang_bad_deg,
        )
        audit_reports.append(rep_in)
        print_audit_summary(rep_in)

    if audit_only:
        if audit_dir is not None and audit_reports:
            save_stage_ledger(audit_reports, audit_dir / "stage_metrics.json", extra={"audit_only": True})
        return out, RefineReport(
            before=diag_before,
            after=diag_before,
            components_removed=0,
            zero_area_tris_removed=0,
            ghost_shells_removed=0,
            boundary_slivers_peeled=0,
            spikes_suppressed=0,
            remesh_applied=False,
            smooth_mode="none",
            elapsed_sec=time.perf_counter() - t0,
            audit_reports=audit_reports,
            stage_notes={"audit_only": True},
        )

    # --- PHA 5a-1: Target-Prompt Object Isolation (multi-object scene disambiguation) ---
    comparison_before_snapshot = orig_snapshot
    iso_cfg = cfg.get("target_isolation", {}) if isinstance(cfg.get("target_isolation"), dict) else {}
    eff_prompt = str(target_prompt or iso_cfg.get("prompt", "") or "").strip()
    if bool(iso_cfg.get("enable", True)) and eff_prompt:
        out, iso_stats = isolate_target_component_by_prompt(
            out,
            target_prompt=eff_prompt,
            sample_name=sample_name,
            min_component_triangles=int(iso_cfg.get("min_component_triangles", 30)),
            select_largest_if_generic=bool(iso_cfg.get("select_largest_if_generic", False)),
        )
        stage_notes["target_isolation"] = iso_stats
        if iso_stats.get("applied", False):
            comparison_before_snapshot = o3d.geometry.TriangleMesh(out)
            print(
                f"  Target isolation: prompt='{eff_prompt}' ({iso_stats.get('target_category')}) -> "
                f"kept 1/{iso_stats.get('components_before')} components "
                f"(removed {iso_stats.get('removed_components')})"
            )

    # --- PHA 5a-2: Feature Detection (Planes, Sharp Edges, Corners & Intersections) ---
    feat_cfg = cfg.get("features", {}) if isinstance(cfg.get("features"), dict) else {}
    enable_features = bool(feat_cfg.get("enable", True))
    features_before: MeshFeatureMap | None = None
    if enable_features:
        features_before = detect_mesh_features(out, cfg_features=feat_cfg)
        stage_notes["features_before"] = features_before.to_summary_dict()
        print(
            f"  Feature detection: planes={len(features_before.planes)} "
            f"(arch={sum(1 for p in features_before.planes if p.is_architectural)}) | "
            f"sharp_edges={len(features_before.sharp_edges):,} | "
            f"corners={int(np.sum(features_before.corner_vertex_mask)):,} | "
            f"intersections={len(features_before.plane_intersections)}"
        )

    # --- PHA 5b: Loc vo trung lap (Ghost Shells) & Can truc (tuy chon) ---
    ghost_removed = 0
    if bool(_opt(cfg, "alignment", "prune_ghost_shells", False)):
        out, g_stats = detect_and_prune_ghost_shells(
            out,
            overlap_dist_frac=float(_opt(cfg, "alignment", "overlap_dist_frac", 0.015)),
            ghost_overlap_thr=float(_opt(cfg, "alignment", "ghost_overlap_thr", 0.65)),
            normal_align_cos=float(_opt(cfg, "alignment", "ghost_normal_align_cos", 0.50)),
            prune=True,
        )
        ghost_removed = int(g_stats["ghost_shells_removed"])
        stage_notes["ghost_shells"] = g_stats
        if ghost_removed > 0:
            print(f"  Ghost-shell filter: da loai {ghost_removed} vo trung lap lech pha")

    align_mode = str(_opt(cfg, "alignment", "align_mode", "preserve")).strip().lower()
    if align_mode == "pca_canonical":
        out, _ = align_pca_canonical(
            out,
            normalize_unit_scale=bool(_opt(cfg, "alignment", "normalize_unit_scale", False)),
            eigen_ratio_min=float(_opt(cfg, "diagnostics", "pca_eigen_ratio_min", 1.15)),
        )
        print("  Alignment: da can truc chinh PCA (det=+1)")
    elif align_mode == "reference_icp" and ref_points is not None:
        out, _, _ = align_to_reference_multistart(
            out,
            ref_points,
            match_scale=bool(_opt(cfg, "alignment", "match_reference_scale", False)),
            icp_max_corr_frac=float(_opt(cfg, "alignment", "icp_max_corr_frac", 0.05)),
        )
        print("  Alignment: da can khop vao tham chieu bang multi-start ICP")
    stage_notes["align_mode"] = align_mode

    # --- PHA 5c: Lam sach topo theo ty le, tia ria bien & khu gai nhon ---
    # When the input mesh is already a single closed 2-manifold watertight solid AND isotropic
    # remeshing is enabled, skip destructive triangle deletion (which punches micro-slits into
    # Marching Cubes meshes) and let isotropic remeshing collapse slivers topologically instead.
    remesh_will_run = bool(_opt(cfg, "remesh", "enable", False))
    if diag_before.is_watertight and diag_before.num_components <= 1 and remesh_will_run:
        clean_stats = {"components_before": diag_before.num_components, "components_removed": 0, "zero_area_tris_removed": 0}
    else:
        out, clean_stats = clean_mesh_global(
            out,
            min_component_tri_ratio=float(_opt(cfg, "cleanup", "min_component_tri_ratio", 0.005)),
            min_component_area_ratio=float(_opt(cfg, "cleanup", "min_component_area_ratio", 0.002)),
            min_component_triangles=int(_opt(cfg, "cleanup", "min_component_triangles", 15)),
            remove_non_manifold=bool(_opt(cfg, "cleanup", "repair_non_manifold", False, ("remove_non_manifold",))),
            orient_consistent=bool(_opt(cfg, "cleanup", "orient_consistent", False)),
        )
    peeled = 0
    peel_ar = float(_opt(cfg, "cleanup", "peel_boundary_sliver_ar", 0.0))
    if peel_ar > 0 and not diag_before.is_watertight:
        out, peeled = peel_boundary_slivers(
            out,
            aspect_ratio_thr=peel_ar,
            max_passes=int(_opt(cfg, "cleanup", "peel_boundary_passes", 2)),
        )
    if clean_stats["zero_area_tris_removed"] > 0:
        print(f"  Topo clean: loai {clean_stats['zero_area_tris_removed']:,} tam giac suy bien")
    if clean_stats["components_removed"] > 0:
        kept = clean_stats["components_before"] - clean_stats["components_removed"]
        print(f"  Component filter: loai {clean_stats['components_removed']:,} manh vun, giu {kept:,}/{clean_stats['components_before']:,}")
    if peeled > 0:
        print(f"  Boundary sliver peel: loai {peeled:,} tam giac ria bien qua det")

    if bool(cfg.get("subdivide", False)) and len(out.triangles) > 0:
        s_method = str(cfg.get("subdivide_method", "midpoint")).strip().lower()
        out = out.subdivide_loop(1) if s_method == "loop" else out.subdivide_midpoint(1)

    v_colors, tri_uvs, mat_ids = _snapshot_attributes(out)

    n_spikes = 0
    if bool(_opt(cfg, "cleanup", "suppress_spikes", True)):
        out, n_spikes = suppress_mesh_spikes(
            out,
            sigma_threshold=float(_opt(cfg, "cleanup", "spike_sigma_threshold", 3.5)),
            pull_strength=float(_opt(cfg, "cleanup", "spike_pull_strength", 0.85)),
        )
        if n_spikes > 0:
            print(f"  Spike suppression: xu ly {n_spikes:,} dinh gai nhon")

    stage_notes["cleanup"] = {**clean_stats, "boundary_slivers_peeled": peeled, "spikes_suppressed": n_spikes}

    # --- PHA 5c-2: Controlled Prior-Guided Missing-Face & Underside Interpolation ---
    interp_cfg = (
        cfg.get("missing_surface_interpolation", {})
        if isinstance(cfg.get("missing_surface_interpolation"), dict)
        else {}
    )
    if bool(interp_cfg.get("enable", False)):
        ref_dir_raw = interp_cfg.get("reference_dir")
        out, interp_stats = interpolate_missing_surfaces_with_prior(
            out,
            prompt=eff_prompt,
            sample_name=sample_name,
            enable=True,
            max_hole_edges_override=interp_cfg.get("max_hole_edges"),
            max_hole_area_frac_override=interp_cfg.get("max_hole_area_frac"),
            max_added_area_ratio_override=interp_cfg.get("max_added_area_ratio"),
            min_proportion_match=float(interp_cfg.get("min_proportion_match", 0.25)),
            base_z_tol_frac=float(interp_cfg.get("base_z_tol_frac", 0.04)),
            reference_dir=Path(ref_dir_raw) if ref_dir_raw else None,
        )
        stage_notes["missing_surface_interpolation"] = interp_stats
        if interp_stats.get("applied", False):
            print(
                f"  Missing-face interpolation [{interp_stats.get('reference_category')}]: "
                f"filled {interp_stats.get('holes_filled')}/{interp_stats.get('holes_detected')} loops "
                f"(preserved={interp_stats.get('holes_preserved_as_through_holes')}, "
                f"+{interp_stats.get('triangles_added'):,} tris, "
                f"area+{interp_stats.get('added_area_ratio', 0.0)*100:.1f}%)"
            )
            v_colors, tri_uvs, mat_ids = _snapshot_attributes(out)

    # --- PHA 5c-3: Micro-Pinhole Sealing (preserves large spoke/hub through-holes) ---
    pinhole_cfg = cfg.get("pinhole_sealing", {}) if isinstance(cfg.get("pinhole_sealing"), dict) else {}
    if bool(pinhole_cfg.get("enable", False)):
        out, pin_stats = seal_micro_pinholes_preserve_through_holes(
            out,
            voxel_res=int(pinhole_cfg.get("voxel_res", 160)),
            close_vox=int(pinhole_cfg.get("close_vox", 2)),
            max_pinhole_diam_frac=float(pinhole_cfg.get("max_pinhole_diam_frac", 0.045)),
            max_pinhole_vol_frac=float(pinhole_cfg.get("max_pinhole_vol_frac", 0.004)),
            smooth_sigma=float(pinhole_cfg.get("smooth_sigma", 0.85)),
            fill_internal_cavities=bool(pinhole_cfg.get("fill_internal_cavities", False)),
        )
        stage_notes["pinhole_sealing"] = pin_stats
        if pin_stats.get("applied", False):
            print(
                f"  Micro-pinhole sealing: sealed {pin_stats.get('pinholes_sealed')} tiny pinholes "
                f"(preserved {pin_stats.get('large_voids_preserved')} large voids)"
            )
            v_colors, tri_uvs, mat_ids = _snapshot_attributes(out)

    if save_inter and audit_dir is not None:
        export_obj(out, audit_dir / "stage3_cleaned.obj", mtl_headers=mtl_headers)

    # --- PHA 5d: Feature-Aware Isotropic Remeshing & Feature-Preserving Smoothing ---
    # Re-extract features on cleaned mesh so vertex indices align with cleanup topology
    features_pre_remesh: MeshFeatureMap | None = None
    if enable_features:
        features_pre_remesh = detect_mesh_features(out, cfg_features=feat_cfg)

    remesh_applied = False
    if bool(_opt(cfg, "remesh", "enable", False)):
        out, r_stats = isotropic_remesh(
            out,
            target_edge_frac=float(_opt(cfg, "remesh", "target_edge_frac", 0.005)),
            iterations=int(_opt(cfg, "remesh", "iterations", 3)),
            feature_angle_deg=float(_opt(cfg, "remesh", "feature_angle_deg", 35.0)),
            adaptive=bool(_opt(cfg, "remesh", "adaptive", True)),
            preserve_uvs=bool(_opt(cfg, "remesh", "preserve_uvs", True)),
            feature_map=features_pre_remesh,
            max_drift_frac=float(_opt(cfg, "remesh", "max_drift_frac", 0.0)),
            max_triangles_cap=int(_opt(cfg, "remesh", "max_triangles_cap", 350000)),
            snap_corners=bool(_opt(cfg, "remesh", "snap_corners", True)),
        )
        remesh_applied = r_stats.applied
        stage_notes["remesh"] = dataclasses.asdict(r_stats)
        if r_stats.applied:
            print(
                f"  Isotropic remesh: {r_stats.tris_before:,} -> {r_stats.tris_after:,} tris "
                f"(target_edge={r_stats.target_edge_len:.5f}, P95_drift={r_stats.p95_drift:.5f}, "
                f"corners_snapped={r_stats.corners_snapped})"
            )
            v_colors, tri_uvs, mat_ids = _snapshot_attributes(out)
            if save_inter and audit_dir is not None:
                export_obj(out, audit_dir / "stage4a_remeshed.obj", mtl_headers=mtl_headers)
        else:
            print(f"  Isotropic remesh: bo qua ({r_stats.reason})")

    if bool(_opt(cfg, "cleanup", "suppress_blisters", True)):
        out, n_blister_patches, n_blister_verts = suppress_surface_blisters(
            out,
            sigma_threshold=float(_opt(cfg, "cleanup", "blister_sigma_threshold", 2.8)),
            min_height_frac=float(_opt(cfg, "cleanup", "blister_min_height_frac", 0.0025)),
            max_patch_frac=float(_opt(cfg, "cleanup", "blister_max_patch_frac", 0.015)),
            elongation_max=float(_opt(cfg, "cleanup", "blister_elongation_max", 4.5)),
            smooth_iters=int(_opt(cfg, "cleanup", "blister_smooth_iters", 6)),
            protect_boundary=bool(_opt(cfg, "cleanup", "blister_protect_boundary", True)),
            max_disp_frac=float(_opt(cfg, "cleanup", "blister_max_disp_frac", 0.015)),
        )
        stage_notes["blister_suppression"] = {
            "patches_suppressed": n_blister_patches,
            "vertices_adjusted": n_blister_verts,
        }
        if n_blister_patches > 0:
            print(
                f"  Blister/pit suppression: lam phang {n_blister_patches:,} cum loi nho "
                f"({n_blister_verts:,} dinh, bao toan canh/ranh chi tiet)"
            )

    # Optional strict flat-base lock (Z = 0) & upper-body / base region separation
    base_lock_cfg = cfg.get("base_lock", {}) if isinstance(cfg.get("base_lock"), dict) else {}
    locked_base_mask: np.ndarray | None = None
    locked_base_coords: np.ndarray | None = None
    if bool(base_lock_cfg.get("enable", False)):
        out, locked_base_mask, locked_base_coords, base_lock_stats = lock_and_ground_flat_base(
            out,
            flat_pin_frac=float(base_lock_cfg.get("flat_pin_frac", 0.015)),
            normal_z_max=float(base_lock_cfg.get("normal_z_max", -0.75)),
            align_z0=bool(base_lock_cfg.get("align_z0", True)),
        )
        stage_notes["base_lock"] = base_lock_stats
        if base_lock_stats.get("applied", False):
            print(
                f"  Flat-base lock: locked {base_lock_stats.get('base_vertices'):,} verts "
                f"(align_z0={base_lock_stats.get('aligned_to_z0')}, z_shift={base_lock_stats.get('z_shift'):.5f})"
            )
            if not np.any(locked_base_mask):
                locked_base_mask = None
                locked_base_coords = None
        else:
            locked_base_mask = None
            locked_base_coords = None

    pre_upper_fair_mesh = o3d.geometry.TriangleMesh(out)
    pre_upper_wt = bool(is_mesh_watertight(out))

    # Build regional per-vertex confidence/coverage map before confidence-aware fairing
    reg_v_conf, reg_conf_report = compute_regional_confidence_map(
        out,
        ref_points=ref_points,
        ref_confidence=ref_confidence,
    )
    stage_notes["regional_confidence"] = reg_conf_report
    curvature_labels, curvature_report = classify_surface_curvature_zones(out)
    stage_notes["surface_curvature_zones"] = curvature_report

    # Selective suppression of misaligned MVS/depth seam scars while strictly preserving structural details
    seam_art_cfg = (
        cfg.get("seam_artifact_suppression", {})
        if isinstance(cfg.get("seam_artifact_suppression"), dict)
        else {}
    )
    planar_cfg = cfg.get("planar_restoration", {}) if isinstance(cfg.get("planar_restoration"), dict) else {}
    use_planar_cls = bool(seam_art_cfg.get("use_principal_planes", planar_cfg.get("enable", False)))
    seam_artifact_mask: np.ndarray | None = None
    seam_structural_mask: np.ndarray | None = None
    if bool(seam_art_cfg.get("enable", False)):
        cls_labels, _, _, _ = classify_seam_artifacts_vs_structural_details(
            out,
            vertex_confidence=reg_v_conf if len(reg_v_conf) == len(out.vertices) else None,
            feature_map=features_pre_remesh if not remesh_applied else None,
            low_conf_threshold=float(seam_art_cfg.get("low_conf_threshold", 0.58)),
            structural_conf_threshold=float(seam_art_cfg.get("structural_conf_threshold", 0.62)),
            envelope_rings=int(seam_art_cfg.get("envelope_rings", 10)),
            min_groove_span_frac=float(seam_art_cfg.get("min_groove_span_frac", 0.08)),
            lock_flat_base_mask=locked_base_mask,
            use_principal_planes=use_planar_cls,
            axis_align_cos=float(seam_art_cfg.get("axis_align_cos", 0.85)),
            planar_off_frac=float(seam_art_cfg.get("planar_off_frac", 0.015)),
        )
        seam_artifact_mask = cls_labels == 2
        seam_structural_mask = (cls_labels == 1) | (
            (curvature_labels == 0) & (~seam_artifact_mask)
        )
        out, seam_art_stats = suppress_misaligned_seam_artifacts(
            out,
            vertex_confidence=reg_v_conf if len(reg_v_conf) == len(out.vertices) else None,
            feature_map=features_pre_remesh if not remesh_applied else None,
            low_conf_threshold=float(seam_art_cfg.get("low_conf_threshold", 0.58)),
            structural_conf_threshold=float(seam_art_cfg.get("structural_conf_threshold", 0.62)),
            envelope_rings=int(seam_art_cfg.get("envelope_rings", 10)),
            envelope_pull=float(seam_art_cfg.get("envelope_pull", 0.72)),
            taubin_iters=int(seam_art_cfg.get("taubin_iters", 14)),
            max_disp_frac=float(seam_art_cfg.get("max_disp_frac", 0.028)),
            min_groove_span_frac=float(seam_art_cfg.get("min_groove_span_frac", 0.08)),
            lock_flat_base_mask=locked_base_mask,
            use_principal_planes=use_planar_cls,
            axis_align_cos=float(seam_art_cfg.get("axis_align_cos", 0.85)),
            planar_off_frac=float(seam_art_cfg.get("planar_off_frac", 0.015)),
        )
        stage_notes["seam_artifact_suppression"] = seam_art_stats
        if seam_art_stats.get("applied", False):
            cls_r = seam_art_stats.get("classification", {})
            print(
                f"  Seam artifact suppression: {seam_art_stats.get('artifact_vertices_processed'):,} artifact verts "
                f"({cls_r.get('misaligned_seam_artifacts_pct', 0.0):.1f}% art vs "
                f"{cls_r.get('structural_details_pct', 0.0):.1f}% struct, "
                f"rough {seam_art_stats.get('artifact_roughness_before'):.4f}->{seam_art_stats.get('artifact_roughness_after'):.4f}, "
                f"struct_max_disp={seam_art_stats.get('structural_max_disp_frac_diag')*100:.3f}% diag)"
            )

    pre_trim_cfg = (
        cfg.get("pre_smooth_lump_pit_trim", {})
        if isinstance(cfg.get("pre_smooth_lump_pit_trim"), dict)
        else {}
    )
    if bool(pre_trim_cfg.get("enable", False)):
        out, pt_stats = pre_smooth_trim_lumps_and_pits(
            out,
            structural_mask=seam_structural_mask if seam_structural_mask is not None and len(seam_structural_mask) == len(out.vertices) else None,
            lock_flat_base_mask=locked_base_mask,
            envelope_rings=int(pre_trim_cfg.get("envelope_rings", 12)),
            mad_sigma=float(pre_trim_cfg.get("mad_sigma", 1.8)),
            min_dev_frac=float(pre_trim_cfg.get("min_dev_frac", 0.003)),
            pull_strength=float(pre_trim_cfg.get("pull_strength", 0.85)),
            max_disp_frac=float(pre_trim_cfg.get("max_disp_frac", 0.025)),
            silhouette_trim_enable=bool(pre_trim_cfg.get("silhouette_trim_enable", True)),
        )
        stage_notes["pre_smooth_lump_pit_trim"] = pt_stats
        if pt_stats.get("applied", False):
            print(
                f"  Pre-smooth lump/pit trim: {pt_stats.get('vertices_trimmed'):,} verts "
                f"(lumps={pt_stats.get('lumps_trimmed'):,}, pits={pt_stats.get('pits_filled'):,}, "
                f"sil_nubs={pt_stats.get('silhouette_nubs_shaved'):,})"
            )

    flank_cfg = cfg.get("flank_pitting_cleanup", {}) if isinstance(cfg.get("flank_pitting_cleanup"), dict) else {}
    if bool(flank_cfg.get("enable", False)):
        out, flank_stats = fair_high_curvature_pitting_and_silhouette(
            out,
            roughness_sigma=float(flank_cfg.get("roughness_sigma", 1.6)),
            iterations=int(flank_cfg.get("iterations", 10)),
            max_disp_frac=float(flank_cfg.get("max_disp_frac", 0.018)),
            flat_pin_frac=float(flank_cfg.get("flat_pin_frac", 0.015)),
            protect_boundary=bool(flank_cfg.get("protect_boundary", True)),
            feature_map=features_pre_remesh if not remesh_applied else None,
            envelope_rings=int(flank_cfg.get("envelope_rings", 8)),
            envelope_pull=float(flank_cfg.get("envelope_pull", 0.55)),
            groove_protect_weight=float(flank_cfg.get("groove_protect_weight", 0.10)),
            min_groove_span_frac=float(flank_cfg.get("min_groove_span_frac", 0.08)),
            lock_flat_base_mask=locked_base_mask,
        )
        stage_notes["flank_pitting_cleanup"] = flank_stats
        if flank_stats.get("applied", False):
            print(
                f"  Flank/tail pitting cleanup: {flank_stats.get('vertices_faired'):,} verts "
                f"(grooves_prot={flank_stats.get('structural_groove_vertices_protected', 0):,}, "
                f"rough {flank_stats.get('active_roughness_before'):.4f}->{flank_stats.get('active_roughness_after'):.4f}, "
                f"P95_disp={flank_stats.get('p95_disp_frac_diag')*100:.2f}% diag)"
            )

    sym_cfg = cfg.get("bilateral_symmetry_fairing", {}) if isinstance(cfg.get("bilateral_symmetry_fairing"), dict) else {}
    if bool(sym_cfg.get("enable", False)):
        sym_ax = int(sym_cfg.get("symmetry_axis", 1))
        out, sym_stats = apply_controlled_bilateral_symmetry_fairing(
            out,
            symmetry_axis=sym_ax,
            blend_strength=float(sym_cfg.get("blend_strength", 0.50)),
            max_asym_blend_frac=float(sym_cfg.get("max_asym_blend_frac", 0.04)),
            max_disp_frac=float(sym_cfg.get("max_disp_frac", 0.018)),
            min_symmetry_overlap=float(sym_cfg.get("min_symmetry_overlap", 0.78)),
            flat_pin_frac=float(sym_cfg.get("flat_pin_frac", 0.015)),
            post_taubin_iters=int(sym_cfg.get("post_taubin_iters", 3)),
            lock_flat_base_mask=locked_base_mask,
        )
        stage_notes["bilateral_symmetry_fairing"] = sym_stats
        if sym_stats.get("applied", False):
            print(
                f"  Bilateral symmetry fairing (axis={sym_ax}, overlap={sym_stats.get('symmetry_overlap'):.1%}): "
                f"{sym_stats.get('vertices_adjusted'):,} verts (P95_disp={sym_stats.get('p95_disp_frac_diag')*100:.2f}% diag)"
            )

    groove_cfg = (
        cfg.get("anisotropic_groove_smoothing", {})
        if isinstance(cfg.get("anisotropic_groove_smoothing"), dict)
        else {}
    )
    if bool(groove_cfg.get("enable", False)):
        out, groove_stats = smooth_structural_grooves_anisotropic(
            out,
            feature_map=features_pre_remesh if not remesh_applied else None,
            iterations=int(groove_cfg.get("iterations", 8)),
            tangential_weight=float(groove_cfg.get("tangential_weight", 0.65)),
            normal_damping=float(groove_cfg.get("normal_damping", 0.92)),
            max_disp_frac=float(groove_cfg.get("max_disp_frac", 0.012)),
            min_groove_span_frac=float(groove_cfg.get("min_groove_span_frac", 0.08)),
            lock_flat_base_mask=locked_base_mask,
        )
        stage_notes["anisotropic_groove_smoothing"] = groove_stats
        if groove_stats.get("applied", False):
            print(
                f"  Anisotropic groove smoothing: {groove_stats.get('groove_vertices'):,} groove verts "
                f"({groove_stats.get('groove_edges'):,} edges, P95_disp={groove_stats.get('p95_disp_frac_diag')*100:.2f}% diag)"
            )

    cyl_cfg = (
        cfg.get("cylinder_axisymmetric_fairing", {})
        if isinstance(cfg.get("cylinder_axisymmetric_fairing"), dict)
        else {}
    )
    if bool(cyl_cfg.get("enable", False)):
        out, cyl_stats = fair_axisymmetric_cylinder_and_nozzle(
            out,
            min_circularity_ratio=float(cyl_cfg.get("min_circularity_ratio", 0.70)),
            n_z_bins=int(cyl_cfg.get("n_z_bins", 120)),
            body_radial_strength=float(cyl_cfg.get("body_radial_strength", 0.85)),
            nozzle_radial_strength=float(cyl_cfg.get("nozzle_radial_strength", 0.68)),
            max_radial_disp_frac=float(cyl_cfg.get("max_radial_disp_frac", 0.065)),
            flat_pin_frac=float(cyl_cfg.get("flat_pin_frac", 0.015)),
            post_taubin_iters=int(cyl_cfg.get("post_taubin_iters", 8)),
            lock_flat_base_mask=locked_base_mask,
            vertex_confidence=reg_v_conf if len(reg_v_conf) == len(out.vertices) else None,
            nozzle_collar_radial_clamp=bool(cyl_cfg.get("nozzle_collar_radial_clamp", True)),
        )
        stage_notes["cylinder_axisymmetric_fairing"] = cyl_stats
        if cyl_stats.get("applied", False):
            print(
                f"  Axisymmetric cylinder/nozzle fairing (circ={cyl_stats.get('circularity_ratio'):.1%}, "
                f"R={cyl_stats.get('body_radius'):.4f}): {cyl_stats.get('vertices_adjusted'):,} verts "
                f"(radial RMSE {cyl_stats.get('body_radial_rmse_before'):.5f}->{cyl_stats.get('body_radial_rmse_after'):.5f}, "
                f"anomalous={cyl_stats.get('anomalous_patch_vertices'):,})"
            )

    if bool(planar_cfg.get("enable", False)):
        out, pl_stats = restore_planar_faces_confidence_aware(
            out,
            vertex_confidence=reg_v_conf if len(reg_v_conf) == len(out.vertices) else None,
            feature_map=features_pre_remesh if not remesh_applied else None,
            base_strength=float(planar_cfg.get("base_strength", 0.65)),
            max_planar_dev_frac=float(planar_cfg.get("max_planar_dev_frac", 0.032)),
            max_disp_frac=float(planar_cfg.get("max_disp_frac", 0.022)),
            min_side_support_ratio=float(planar_cfg.get("min_side_support_ratio", 0.18)),
            normal_align_cos=float(planar_cfg.get("normal_align_cos", 0.78)),
            flat_pin_frac=float(planar_cfg.get("flat_pin_frac", 0.015)),
            post_taubin_iters=int(planar_cfg.get("post_taubin_iters", 8)),
            lock_flat_base_mask=locked_base_mask,
            artifact_mask=seam_artifact_mask if seam_artifact_mask is not None and len(seam_artifact_mask) == len(out.vertices) else None,
            structural_mask=seam_structural_mask if seam_structural_mask is not None and len(seam_structural_mask) == len(out.vertices) else None,
            artifact_max_dev_frac=float(planar_cfg.get("artifact_max_dev_frac", 0.16)),
            artifact_max_disp_frac=float(planar_cfg.get("artifact_max_disp_frac", 0.12)),
            artifact_strength=float(planar_cfg.get("artifact_strength", 0.90)),
        )
        stage_notes["planar_restoration"] = pl_stats
        if pl_stats.get("applied", False):
            print(
                f"  Confidence-aware planar restoration: {len(pl_stats.get('planes_restored', []))} planes, "
                f"{pl_stats.get('vertices_adjusted'):,} verts (artifact_flat={pl_stats.get('artifact_vertices_flattened', 0):,}, "
                f"P95_disp={pl_stats.get('p95_disp_frac_diag')*100:.2f}% diag)"
            )
        clean_half_applied = False
        if bool(planar_cfg.get("clean_half_mirror_enable", False)):
            if bool(planar_cfg.get("clean_half_auto_multi_axis", True)):
                cand_ax = tuple(int(a) for a in planar_cfg.get("clean_half_candidate_axes", [0, 1]))
                out, ch_stats = reconstruct_symmetric_clean_half_auto(
                    out,
                    candidate_axes=cand_ax,
                    min_symmetry_overlap=float(planar_cfg.get("clean_half_min_symmetry_overlap", 0.80)),
                    min_roughness_ratio=float(planar_cfg.get("clean_half_min_roughness_ratio", 1.12)),
                    seam_taubin_iters=int(planar_cfg.get("clean_half_seam_taubin_iters", 6)),
                    max_bbox_dev_pct=float(planar_cfg.get("clean_half_max_bbox_dev_pct", 4.0)),
                )
            else:
                out, ch_stats = reconstruct_symmetric_clean_half(
                    out,
                    symmetry_axis=int(planar_cfg.get("clean_half_mirror_axis", 0)),
                    min_roughness_ratio=float(planar_cfg.get("clean_half_min_roughness_ratio", 1.12)),
                    seam_taubin_iters=int(planar_cfg.get("clean_half_seam_taubin_iters", 6)),
                    max_bbox_dev_pct=float(planar_cfg.get("clean_half_max_bbox_dev_pct", 4.0)),
                )
            stage_notes["clean_half_mirror"] = ch_stats
            clean_half_applied = bool(ch_stats.get("applied", False))
            if clean_half_applied:
                print(f"  Clean-half mirror reconstruction: {ch_stats}")
        if bool(planar_cfg.get("symmetry_support_enable", False)) and not clean_half_applied:
            out, pbs_stats = apply_planar_box_symmetry_support(
                out,
                vertex_confidence=reg_v_conf if len(reg_v_conf) == len(out.vertices) else None,
                artifact_mask=seam_artifact_mask if seam_artifact_mask is not None and len(seam_artifact_mask) == len(out.vertices) else None,
                structural_mask=seam_structural_mask if seam_structural_mask is not None and len(seam_structural_mask) == len(out.vertices) else None,
                lock_flat_base_mask=locked_base_mask,
                low_conf_threshold=float(planar_cfg.get("symmetry_low_conf_threshold", 0.56)),
                high_conf_threshold=float(planar_cfg.get("symmetry_high_conf_threshold", 0.62)),
                blend_strength=float(planar_cfg.get("symmetry_blend_strength", 0.40)),
                max_disp_frac=float(planar_cfg.get("symmetry_max_disp_frac", 0.045)),
                post_taubin_iters=int(planar_cfg.get("symmetry_post_taubin_iters", 10)),
                allow_envelope_fallback=bool(planar_cfg.get("box_envelope_fallback_enable", False)),
                transition_smooth_rings=int(planar_cfg.get("symmetry_transition_rings", 12)),
                max_rough_increase_ratio=float(planar_cfg.get("symmetry_max_rough_increase_ratio", 1.05)),
            )
            stage_notes["planar_box_symmetry_support"] = pbs_stats
            if pbs_stats.get("applied", False):
                print(
                    f"  Planar box symmetry/envelope support: {pbs_stats.get('vertices_adjusted'):,} verts "
                    f"(sym={pbs_stats.get('symmetry_repaired_vertices'):,}, env={pbs_stats.get('envelope_regularized_vertices'):,}, "
                    f"bbox_dev={pbs_stats.get('bbox_dev_pct'):.2f}%)"
                )
        if bool(planar_cfg.get("edge_intersection_sharpen_enable", False)):
            _bl_now = locked_base_mask if (locked_base_mask is not None and len(locked_base_mask) == len(out.vertices)) else None
            out, ei_stats = sharpen_planar_intersection_edges(
                out,
                lock_flat_base_mask=_bl_now,
                edge_band_frac=float(planar_cfg.get("edge_intersection_band_frac", 0.045)),
                pull_strength=float(planar_cfg.get("edge_intersection_pull_strength", 0.55)),
                max_disp_frac=float(planar_cfg.get("edge_intersection_max_disp_frac", 0.028)),
                along_edge_smooth_iters=int(planar_cfg.get("edge_intersection_smooth_iters", 8)),
                max_bbox_dev_pct=float(planar_cfg.get("edge_intersection_max_bbox_dev_pct", 2.5)),
            )
            stage_notes["planar_edge_intersection_sharpen"] = ei_stats
            if ei_stats.get("applied", False):
                print(
                    f"  Planar intersection edge sharpening: {ei_stats.get('edges_sharpened')} edges, "
                    f"{ei_stats.get('vertices_adjusted'):,} verts (bbox_dev={ei_stats.get('bbox_dev_pct'):.2f}%)"
                )

    # Detail-preservation guard strictly on clean high-confidence & structural regions (excludes classified artifacts)
    guard_cfg = (
        cfg.get("detail_preservation_guard", {})
        if isinstance(cfg.get("detail_preservation_guard"), dict)
        else {}
    )
    if bool(guard_cfg.get("enable", False)) and len(out.vertices) == len(pre_upper_fair_mesh.vertices):
        _art_excl = seam_artifact_mask if seam_artifact_mask is not None and len(seam_artifact_mask) == len(pre_upper_fair_mesh.vertices) else None
        _str_inc = seam_structural_mask if seam_structural_mask is not None and len(seam_structural_mask) == len(pre_upper_fair_mesh.vertices) else None
        guard_res = evaluate_detail_preservation_guard(
            pre_upper_fair_mesh,
            out,
            vertex_confidence=reg_v_conf if len(reg_v_conf) == len(pre_upper_fair_mesh.vertices) else None,
            high_conf_threshold=float(guard_cfg.get("high_conf_threshold", 0.60)),
            sharp_angle_deg=float(guard_cfg.get("sharp_angle_deg", 25.0)),
            max_detail_loss=float(guard_cfg.get("max_detail_loss", 0.38)),
            min_sharpness_retention=float(guard_cfg.get("min_sharpness_retention", 0.58)),
            max_confident_p95_drift_frac=float(guard_cfg.get("max_confident_p95_drift_frac", 0.025)),
            exclude_artifact_mask=_art_excl,
            structural_mask=_str_inc,
        )
        if guard_res.get("evaluated", False) and not guard_res.get("passed", True):
            v_pre = np.asarray(pre_upper_fair_mesh.vertices, dtype=np.float64)
            v_aft = np.asarray(out.vertices, dtype=np.float64)
            clean_hi = (reg_v_conf >= float(guard_cfg.get("high_conf_threshold", 0.60)))
            if _art_excl is not None:
                clean_hi &= ~_art_excl
            blend_w = np.where(clean_hi, 0.50, 0.95)[:, None]
            v_att = v_pre + blend_w * (v_aft - v_pre)
            if locked_base_mask is not None and locked_base_coords is not None:
                v_att[locked_base_mask] = locked_base_coords
            att_mesh = o3d.geometry.TriangleMesh(out)
            att_mesh.vertices = o3d.utility.Vector3dVector(v_att)
            att_mesh.compute_triangle_normals()
            att_mesh.compute_vertex_normals()
            guard_retry = evaluate_detail_preservation_guard(
                pre_upper_fair_mesh,
                att_mesh,
                vertex_confidence=reg_v_conf,
                high_conf_threshold=float(guard_cfg.get("high_conf_threshold", 0.60)),
                sharp_angle_deg=float(guard_cfg.get("sharp_angle_deg", 25.0)),
                max_detail_loss=float(guard_cfg.get("max_detail_loss", 0.38)),
                min_sharpness_retention=float(guard_cfg.get("min_sharpness_retention", 0.58)),
                max_confident_p95_drift_frac=float(guard_cfg.get("max_confident_p95_drift_frac", 0.025)),
                exclude_artifact_mask=_art_excl,
                structural_mask=_str_inc,
            )
            if guard_retry.get("passed", False):
                out = att_mesh
                guard_retry["action"] = "attenuated_confident_regions_50pct"
                stage_notes["detail_preservation_guard"] = guard_retry
                print(
                    f"  [Detail Guard] Attenuated high-confidence fairing (sharpness_ret="
                    f"{guard_retry['sharpness_retention']:.2f}, detail_loss={guard_retry['detail_loss_score']:.3f})"
                )
            else:
                out = pre_upper_fair_mesh
                guard_res["action"] = "rolled_back_upper_body_fairing"
                stage_notes["detail_preservation_guard"] = guard_res
                print(
                    f"  [Detail Guard] Rolled back upper-body fairing to protect detail ({guard_res.get('reasons')})"
                )
        else:
            guard_res["action"] = "accepted"
            stage_notes["detail_preservation_guard"] = guard_res

    # Safety gate rollback if upper-body fairing broke watertightness or created non-manifold edges
    if pre_upper_wt and (not is_mesh_watertight(out) or len(out.get_non_manifold_edges(allow_boundary_edges=True)) > 0):
        print("  [Safety Rollback] Upper-body fairing violated topology gate; rolling back.")
        out = pre_upper_fair_mesh
        stage_notes["upper_body_fairing_rollback"] = True

    seam_cfg = cfg.get("base_seam_smoothing", {}) if isinstance(cfg.get("base_seam_smoothing"), dict) else {}
    if bool(seam_cfg.get("enable", False)):
        out, seam_stats = smooth_base_transition_seam(
            out,
            band_z_lo_frac=float(seam_cfg.get("band_z_lo_frac", 0.02)),
            band_z_hi_frac=float(seam_cfg.get("band_z_hi_frac", 0.16)),
            flat_pin_frac=float(seam_cfg.get("flat_pin_frac", 0.015)),
            max_normal_z=float(seam_cfg.get("max_normal_z", 0.72)),
            iterations=int(seam_cfg.get("iterations", 8)),
            max_disp_frac=float(seam_cfg.get("max_disp_frac", 0.012)),
        )
        stage_notes["base_seam_smoothing"] = seam_stats
        if seam_stats.get("applied", False):
            print(
                f"  Base-transition seam smoothing: {seam_stats.get('vertices_smoothed'):,} verts "
                f"(P95_disp={seam_stats.get('p95_disp_frac_diag')*100:.2f}% diag)"
            )

    smooth_mode = str(_opt(cfg, "smoothing", "mode", "bilateral_normal", ("smooth_mode",))).strip().lower()
    use_drift_guard = isinstance(cfg.get("smoothing"), dict) or ("max_drift_frac" in cfg)

    v_conf = None
    if ref_points is not None and ref_confidence is not None and len(ref_points) == len(ref_confidence):
        v_conf = interpolate_point_confidence_to_mesh(out, ref_points, ref_confidence)

    pre_smooth_mesh = o3d.geometry.TriangleMesh(out) if enable_audit else None

    # Refresh feature map on post-remesh topology for feature-preserving smoothing
    features_pre_smooth: MeshFeatureMap | None = None
    if enable_features and smooth_mode != "none":
        features_pre_smooth = (
            detect_mesh_features(out, cfg_features=feat_cfg)
            if remesh_applied or features_pre_remesh is None
            else features_pre_remesh
        )

    if smooth_mode == "none":
        print("  Smoothing: bo qua (mode='none')")
    elif use_drift_guard and smooth_mode in ("hybrid", "taubin", "bilateral_normal"):
        out, s_stats = drift_monitored_smooth(
            out,
            mode=smooth_mode,
            batch_iters=int(_opt(cfg, "smoothing", "batch_iters", 2)),
            max_batches=int(_opt(cfg, "smoothing", "max_batches", 5)),
            max_drift_frac=float(_opt(cfg, "smoothing", "max_drift_frac", 0.004)),
            taubin_lambda=float(_opt(cfg, "smoothing", "taubin_lambda", 0.35)),
            taubin_mu=float(_opt(cfg, "smoothing", "taubin_mu", -0.37)),
            bilateral_sigma_s_scale=float(_opt(cfg, "smoothing", "bilateral_sigma_s_scale", 1.5)),
            bilateral_sigma_r=float(_opt(cfg, "smoothing", "bilateral_sigma_r", 0.25)),
            bilateral_anchor_weight=float(_opt(cfg, "smoothing", "bilateral_anchor_weight", 0.08)),
            vertex_confidence=v_conf,
            feature_map=features_pre_smooth,
            sharp_edge_weight=float(feat_cfg.get("smooth_sharp_edge_weight", 0.12)),
            plane_normal_damping=float(feat_cfg.get("smooth_plane_normal_damping", 0.90)),
        )
        stage_notes["smoothing"] = s_stats
        print(
            f"  Drift-monitored {smooth_mode}: {s_stats['total_iters']} iters | "
            f"P95_drift={s_stats['p95_drift']} ({s_stats['stopped_reason']})"
        )
    elif smooth_mode == "bilateral_normal":
        out = bilateral_normal_smooth(
            out,
            normal_iter=int(_opt(cfg, "smoothing", "bilateral_normal_iter", 4)),
            vertex_iter=int(_opt(cfg, "smoothing", "bilateral_vertex_iter", 10)),
            sigma_s_scale=float(_opt(cfg, "smoothing", "bilateral_sigma_s_scale", 1.5)),
            sigma_r=float(_opt(cfg, "smoothing", "bilateral_sigma_r", 0.25)),
            vertex_confidence=v_conf,
            anchor_weight=float(_opt(cfg, "smoothing", "bilateral_anchor_weight", 0.08)),
        )
    elif smooth_mode == "pymeshlab_twostep":
        out = pymeshlab_two_step_smooth(
            out,
            steps=int(_opt(cfg, "smoothing", "twostep_steps", 3)),
            normal_thr_deg=float(_opt(cfg, "smoothing", "twostep_normal_thr_deg", 45.0)),
        )
    else:
        taubin_iter = int(_opt(cfg, "smoothing", "taubin_iter", 8))
        if taubin_iter > 0:
            out = out.filter_smooth_taubin(
                number_of_iterations=taubin_iter,
                lambda_filter=float(_opt(cfg, "smoothing", "taubin_lambda", 0.35)),
                mu=float(_opt(cfg, "smoothing", "taubin_mu", -0.37)),
            )

    # Restore strictly locked flat-base vertices (Z = 0) after global smoothing so the base has zero drift
    if (
        locked_base_mask is not None
        and locked_base_coords is not None
        and len(out.vertices) == len(locked_base_mask)
        and int(np.sum(locked_base_mask)) == len(locked_base_coords)
    ):
        v_restore = np.asarray(out.vertices, dtype=np.float64).copy()
        v_restore[locked_base_mask] = locked_base_coords
        if bool(base_lock_cfg.get("align_z0", True)):
            v_restore[:, 2] = np.maximum(v_restore[:, 2], 0.0)
        out.vertices = o3d.utility.Vector3dVector(v_restore)
        out.compute_triangle_normals()
        out.compute_vertex_normals()

    if cfg.get("detail_residual_transfer", False) and ref_points is not None and ref_confidence is not None:
        obs_pts = ref_points[ref_confidence >= 0.85]
        if len(obs_pts) >= 50:
            out = transfer_observed_detail_residuals(
                out,
                observed_points=obs_pts,
                vertex_confidence=v_conf,
                strength=float(cfg.get("detail_residual_strength", 0.25)),
            )

    if bool(cfg.get("align_upright", False)) and len(out.vertices) > 0:
        out = ground_mesh_z0(out)

    # --- PHA 5d-2: Optional Print-Ready Parametric / Symmetric CAD Reconstruction & 3D-Print Gate ---
    pr_cfg = cfg.get("print_ready", {}) if isinstance(cfg.get("print_ready"), dict) else {}
    if bool(pr_cfg.get("enable", False)) and len(out.triangles) > 0:
        from nckh_2.backends.print_ready import (
            flatten_box_planes_print_ready,
            prepare_mesh_for_3d_print,
            reconstruct_print_ready_symmetric_shell,
            reconstruct_print_ready_wheel,
        )
        from nckh_2.pipeline.completion.prior_parser import lookup_offline_reference_prior

        pr_spec = lookup_offline_reference_prior(prompt=eff_prompt, sample_name=sample_name)
        pr_cat = str(pr_cfg.get("category_override") or pr_spec.category)
        if pr_cat == "wheel_spoked":
            out, pr_recon_stats = reconstruct_print_ready_wheel(
                out,
                voxel_res=int(pr_cfg.get("wheel_voxel_res", 160)),
                spoke_count_hint=pr_cfg.get("wheel_spoke_count_hint"),
                smooth_sigma=float(pr_cfg.get("wheel_smooth_sigma", 0.9)),
            )
        elif pr_cat == "symmetric_object":
            out, pr_recon_stats = reconstruct_print_ready_symmetric_shell(
                out,
                voxel_res=int(pr_cfg.get("shell_voxel_res", 150)),
                symmetry_blend=float(pr_cfg.get("shell_symmetry_blend", 0.65)),
                smooth_sigma=float(pr_cfg.get("shell_smooth_sigma", 1.35)),
            )
        elif pr_cat == "box_container":
            out, pr_recon_stats = flatten_box_planes_print_ready(
                out,
                flatten_strength=float(pr_cfg.get("box_flatten_strength", 0.70)),
                max_disp_frac=float(pr_cfg.get("box_max_disp_frac", 0.015)),
            )
        else:
            pr_recon_stats = {"applied": False, "mode": "passthrough", "category": pr_cat}

        stl_path = (audit_dir.parent / f"{sample_name or 'mesh'}.stl") if (audit_dir is not None and bool(pr_cfg.get("export_stl", True))) else None
        out, pr_gate_stats = prepare_mesh_for_3d_print(
            out,
            stl_output_path=stl_path,
            ground_z0=bool(pr_cfg.get("ground_z0", True)),
            remove_internal_shells=bool(pr_cfg.get("remove_internal_shells", True)),
        )
        stage_notes["print_ready"] = {"reconstruction": pr_recon_stats, "readiness_gate": pr_gate_stats}
        print(
            f"  Print-Ready [{pr_recon_stats.get('mode', pr_cat)}]: "
            f"watertight={pr_gate_stats.get('watertight')} | NM={pr_gate_stats.get('non_manifold_edges')} | "
            f"z_min={pr_gate_stats.get('z_min')} | p05_wall={pr_gate_stats.get('wall_thickness', {}).get('p05_wall_thickness')}"
        )

    is_through_hole_target = (
        str(learned_memory_info.get("surface_type", "")) == "matte_spoked_rim"
        or "wheel" in eff_prompt.lower()
        or "nan" in eff_prompt.lower()
        or "wheel" in sample_name.lower()
        or bool(cfg.get("preserve_holes", False))
    )
    has_nm_after = len(out.get_non_manifold_edges(allow_boundary_edges=True)) > 0
    if (not is_mesh_watertight(out) or has_nm_after) and len(out.triangles) > 0:
        if diag_before.is_watertight:
            out = repair_mesh_watertight_direct(out)
        elif not out.has_triangle_uvs():
            src_v = np.asarray(out.vertices, dtype=np.float64)
            src_c = (
                np.asarray(out.vertex_colors, dtype=np.float64)
                if out.has_vertex_colors() and len(out.vertex_colors) == len(src_v)
                else None
            )
            if (not is_through_hole_target) and (
                bool(base_lock_cfg.get("enable", False)) or bool(interp_cfg.get("enable", False))
            ):
                # Closed solid target (box/book/mouse/jar): repair residual non-manifold edges & cracks to watertight
                repaired_solid = repair_mesh_watertight_direct(out, pts_ref=src_v, colors_ref=src_c)
                if is_mesh_watertight(repaired_solid) and len(repaired_solid.triangles) >= int(0.80 * len(out.triangles)):
                    out = repaired_solid
            else:
                # Close residual micro-cracks / pinch vertices left after remeshing (<= 60 boundary edges)
                # without ever bridging large genuine open borders or spoke through-holes.
                t_chk = np.asarray(out.triangles, dtype=np.int32)
                e_chk = np.vstack([
                    np.sort(t_chk[:, [0, 1]], 1),
                    np.sort(t_chk[:, [1, 2]], 1),
                    np.sort(t_chk[:, [2, 0]], 1),
                ])
                _, c_chk = np.unique(
                    e_chk[:, 0].astype(np.int64) * (len(out.vertices) + 1) + e_chk[:, 1], return_counts=True
                )
                n_bnd_chk = int(np.sum(c_chk == 1))
                if n_bnd_chk <= 60 and len(out.get_non_manifold_vertices()) <= 60:
                    out = repair_mesh_watertight_direct(out, pts_ref=src_v, colors_ref=src_c)

    _restore_attributes(out, v_colors, tri_uvs, mat_ids)

    # Final Z = 0 floor clamp & scale-relative collinear degenerate-triangle relaxation
    if len(out.vertices) > 0 and len(out.triangles) > 0:
        vw = np.asarray(out.vertices, dtype=np.float64).copy()
        tw = np.asarray(out.triangles, dtype=np.int32)
        enforce_z0 = bool(base_lock_cfg.get("enable", False)) and bool(base_lock_cfg.get("align_z0", True))
        if enforce_z0:
            z_low = float(vw[:, 2].min())
            if z_low < 0.0:
                # Clamp tiny negative skirt dips to Z = 0.0 while keeping the flat base grounded
                diag_z = max(float(np.linalg.norm(vw.max(axis=0) - vw.min(axis=0))), 1.0e-6)
                if abs(z_low) <= 0.015 * diag_z:
                    vw[:, 2] = np.maximum(vw[:, 2], 0.0)
                else:
                    vw[:, 2] -= z_low
            elif z_low > 1.0e-7:
                vw[:, 2] -= z_low

        diag_w = max(float(np.linalg.norm(vw.max(axis=0) - vw.min(axis=0))), 1.0e-6)
        eps_a = max(1.0e-11, 5.0e-10 * diag_w * diag_w)
        for _ in range(3):
            a_tri = 0.5 * np.linalg.norm(
                np.cross(vw[tw[:, 1]] - vw[tw[:, 0]], vw[tw[:, 2]] - vw[tw[:, 0]]), axis=1
            )
            bad_t = np.nonzero(a_tri <= eps_a)[0]
            if len(bad_t) == 0:
                break
            z_floor = float(vw[:, 2].min())
            for bv in np.unique(tw[bad_t].ravel()):
                inc = tw[np.any(tw == bv, axis=1)].ravel()
                nbrs = inc[inc != bv]
                if len(nbrs) > 0:
                    m_nb = np.mean(vw[nbrs], axis=0)
                    if enforce_z0 and abs(vw[bv, 2] - z_floor) <= 1.0e-4:
                        vw[bv, :2] = 0.70 * vw[bv, :2] + 0.30 * m_nb[:2]
                    else:
                        vw[bv] = 0.75 * vw[bv] + 0.25 * m_nb
        if enforce_z0:
            vw[:, 2] = np.maximum(vw[:, 2], 0.0)
        out.vertices = o3d.utility.Vector3dVector(vw)

    out.compute_triangle_normals()
    out.compute_vertex_normals()

    # --- PHA 5e: Integrity, Feature & Geometry Metrics Comparison, JSON & 6-Side Audit ---
    if enable_audit:
        rep_out = audit_mesh(
            out,
            stage_label="stage4_refined",
            ref_points=ref_points,
            aspect_ratio_bad_thr=ar_bad_thr,
            min_angle_bad_deg=ang_bad_deg,
        )
        audit_reports.append(rep_out)
        print_audit_summary(rep_out)

        features_after: MeshFeatureMap | None = None
        if enable_features:
            features_after = detect_mesh_features(out, cfg_features=feat_cfg)
            stage_notes["features_after"] = features_after.to_summary_dict()

        if bool(_opt(cfg, "audit", "compute_geometry_comparison", True)):
            comp = compute_mesh_comparison_metrics(
                before_mesh=comparison_before_snapshot,
                after_mesh=out,
                ref_points=ref_points,
                before_features=features_before,
                after_features=features_after,
                n_samples=int(_opt(cfg, "audit", "comparison_samples", 15000)),
                feature_tol_frac=float(feat_cfg.get("preservation_tol_frac", 0.015)),
            )
            stage_notes["geometry_comparison"] = comp.to_dict()
            ba = comp.before_vs_after
            print(
                f"  Geometry Comparison (before vs after): Chamfer={ba['chamfer_l1']:.5f} | "
                f"Hausdorff={ba['hausdorff']:.5f} | HD95={ba['hd95']:.5f} | "
                f"dim_dev_pct={comp.dimension_deviation_pct} | "
                f"feat_ratio={comp.feature_preservation_ratio:.3f}"
            )

        if pre_smooth_mesh is not None and len(pre_smooth_mesh.triangles) == len(out.triangles):
            det = evaluate_detail_preservation(pre_smooth_mesh, out)
            stage_notes["detail_retention"] = det.to_dict()

        if audit_dir is not None:
            audit_dir.mkdir(parents=True, exist_ok=True)
            ledger_path = audit_dir / "stage_metrics.json"
            if bool(_opt(cfg, "audit", "render_visuals", True)):
                fig_path = audit_dir / "before_after_6side_audit.png"
                dpi = int(_opt(cfg, "audit", "render_dpi", 150))
                save_audit_comparison_figure(orig_snapshot, out, audit_reports[0], audit_reports[-1], fig_path, dpi=dpi)
                try:
                    stage_notes["actual_mesh_displacement"] = render_6view_before_after_sheet(
                        orig_snapshot,
                        out,
                        audit_dir / "mesh_before_after_6view.png",
                        title="Mesh refinement before and after",
                    )
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    stage_notes["actual_mesh_displacement"] = {
                        "rendered": False,
                        "error": str(exc),
                    }
                print(f"  [Audit] Da luu PNG  -> {fig_path}")
            save_stage_ledger(audit_reports, ledger_path, extra={"stage_notes": stage_notes})
            print(f"  [Audit] Da luu JSON -> {ledger_path}")

    diag_after = compute_mesh_diagnostics(out)
    report = RefineReport(
        before=diag_before,
        after=diag_after,
        components_removed=clean_stats["components_removed"],
        zero_area_tris_removed=clean_stats["zero_area_tris_removed"],
        ghost_shells_removed=ghost_removed,
        boundary_slivers_peeled=peeled,
        spikes_suppressed=n_spikes,
        remesh_applied=remesh_applied,
        smooth_mode=smooth_mode,
        elapsed_sec=time.perf_counter() - t0,
        audit_reports=audit_reports,
        stage_notes=stage_notes,
    )
    return out, report


def refine_mesh(
    mesh: o3d.geometry.TriangleMesh,
    r_cfg: dict[str, Any] | None = None,
    ref_points: np.ndarray | None = None,
    ref_confidence: np.ndarray | None = None,
    target_prompt: str | None = None,
    sample_name: str = "",
) -> o3d.geometry.TriangleMesh:
    """Wrapper gon tra ve truc tiep TriangleMesh da tinh chinh."""
    refined, _ = refine_mesh_with_report(
        mesh,
        r_cfg=r_cfg,
        ref_points=ref_points,
        ref_confidence=ref_confidence,
        target_prompt=target_prompt,
        sample_name=sample_name,
    )
    return refined


def refine_obj_file(
    input_path: Path | str,
    output_path: Path | str,
    r_cfg: dict[str, Any] | None = None,
    reference_path: Path | str | None = None,
    ref_points: np.ndarray | None = None,
    ref_confidence: np.ndarray | None = None,
    audit_only: bool = False,
    audit_dir: Path | str | None = None,
    target_prompt: str | None = None,
    sample_name: str = "",
) -> RefineReport:
    """Doc, tinh chinh va xuat 1 file .obj / .ply bat ky kem bao cao kiem dinh 6 mat."""
    in_p = Path(input_path)
    out_p = Path(output_path)
    if not in_p.exists():
        raise FileNotFoundError(f"Khong tim thay file 3D dau vao: {in_p}")

    # Cho phep truyen output_path la thu muc -> tu dat ten <stem>_refined.obj
    if out_p.suffix.lower() not in (".obj", ".ply"):
        out_p.mkdir(parents=True, exist_ok=True)
        resolved_audit_dir = Path(audit_dir) if audit_dir is not None else out_p
        out_p = out_p / f"{in_p.stem}_refined.obj"
    else:
        resolved_audit_dir = Path(audit_dir) if audit_dir is not None else None

    mtl_headers = extract_obj_mtl_headers(in_p) if in_p.suffix.lower() == ".obj" else []
    mesh = o3d.io.read_triangle_mesh(str(in_p), enable_post_processing=False)
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError(f"File 3D rong hoac khong chua luoi tam giac hop le: {in_p}")

    if ref_points is None and reference_path is not None and Path(reference_path).exists():
        ref_points = load_reference_points(Path(reference_path))

    mesh_refined, report = refine_mesh_with_report(
        mesh,
        r_cfg=r_cfg,
        ref_points=ref_points,
        ref_confidence=ref_confidence,
        audit_only=audit_only,
        audit_dir=resolved_audit_dir,
        mtl_headers=mtl_headers,
        target_prompt=target_prompt,
        sample_name=sample_name,
    )
    if not audit_only:
        export_obj(mesh_refined, out_p, mtl_headers=mtl_headers)
    return report
