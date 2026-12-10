"""Unified YAML configuration loader for configs/default.yaml and configs/floorplan.yml.

Strictly enforces the Zero Hardcoded Constants rule (Section 1.2 & Section 6.1 of nckh.pdf):
all geometric thresholds, RANSAC tolerances, slice/grid resolutions, morphological kernel sizes,
and smoothing / elastic-energy hyperparameters are loaded from centralized YAML files.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
import yaml

from nckh_2.core.paths import CONFIG_FILE, FLOORPLAN_CONFIG_FILE, ROOT

LEARNED_PROFILES_FILE = ROOT / "configs" / "learned_profiles.yaml"


def load_learned_profiles(learned_path: str | Path | None = None) -> dict[str, Any]:
    """Load persisted remediation memory from configs/learned_profiles.yaml (100% offline)."""
    target = Path(learned_path) if learned_path is not None else LEARNED_PROFILES_FILE
    if not target.exists():
        return {}
    try:
        with target.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def apply_learned_surface_profile(
    cfg: dict[str, Any],
    prompt: str = "",
    sample_name: str = "",
    learned_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reload and merge persisted global + surface-type learned remediation profiles into ``cfg``."""
    learned = load_learned_profiles(learned_path=learned_path)
    if not learned:
        return copy.deepcopy(cfg), {"loaded": False, "reason": "learned_profiles_not_found"}

    merged = copy.deepcopy(cfg)
    applied_sections: list[str] = []

    # 1. Global learned depth & mesh_export overrides
    for sec in ("depth", "mesh_export", "mesh_refine"):
        if isinstance(learned.get(sec), dict) and learned[sec]:
            base_sec = merged.get(sec) if isinstance(merged.get(sec), dict) else {}
            merged[sec] = deep_merge(base_sec, learned[sec])
            applied_sections.append(f"global.{sec}")

    # 2. Point depth.model_dir to adapted weights if persisted on disk
    meta = learned.get("metadata") if isinstance(learned.get("metadata"), dict) else {}
    adapted_rel = str(meta.get("adapted_depth_model_dir", "") or "").strip()
    adapted_used = False
    if adapted_rel:
        cand_dir = Path(adapted_rel) if Path(adapted_rel).is_absolute() else (ROOT / adapted_rel)
        if (cand_dir / "config.json").exists():
            merged.setdefault("depth", {})["model_dir"] = adapted_rel
            adapted_used = True

    # 3. Surface-type specific learned remediation profile (glossy_curved, matte_spoked_rim, planar_box, ...)
    surface_type = "general"
    surface_profiles = learned.get("surface_profiles")
    if isinstance(surface_profiles, dict) and surface_profiles:
        try:
            from nckh_2.pipeline.completion.prior_parser import lookup_offline_reference_prior
            spec = lookup_offline_reference_prior(prompt=prompt, sample_name=sample_name)
            surface_type = str(spec.surface_type)
        except Exception:
            surface_type = "general"
        sp = surface_profiles.get(surface_type)
        if isinstance(sp, dict):
            for sec in ("depth", "mesh_export", "mesh_refine"):
                if isinstance(sp.get(sec), dict) and sp[sec]:
                    base_sec = merged.get(sec) if isinstance(merged.get(sec), dict) else {}
                    merged[sec] = deep_merge(base_sec, sp[sec])
                    applied_sections.append(f"surface_profiles.{surface_type}.{sec}")

    # 4. Surface negative/caution lessons (low_coverage, high_noise, detail_loss_guard) and auto-arm detail guard
    raw_cautions = learned.get("caution_lessons")
    matched_cautions: list[dict[str, Any]] = []
    if isinstance(raw_cautions, list):
        for item in raw_cautions:
            if not isinstance(item, dict):
                continue
            st_item = str(item.get("surface_type", "all") or "all")
            if st_item in ("all", surface_type):
                matched_cautions.append(item)
    if matched_cautions:
        mr = merged.setdefault("mesh_refine", {})
        guard = mr.setdefault("detail_preservation_guard", {})
        if isinstance(guard, dict) and "enable" not in guard:
            guard["enable"] = True

    info = {
        "loaded": True,
        "learned_path": str(Path(learned_path) if learned_path is not None else LEARNED_PROFILES_FILE),
        "best_round": meta.get("best_round"),
        "best_composite_score": meta.get("best_composite_score"),
        "adapted_model_used": adapted_used,
        "adapted_depth_model_dir": adapted_rel if adapted_used else None,
        "surface_type": surface_type,
        "applied_sections": applied_sections,
        "caution_lessons": matched_cautions,
    }
    return merged, info


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two configuration dictionaries without clobbering sibling keys."""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def list_profiles(config_path: str | Path | None = None) -> list[str]:
    """List available profile names under `profiles:` in configs/default.yaml."""
    target_path = Path(config_path) if config_path is not None else CONFIG_FILE
    if not target_path.exists():
        return []
    with target_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    profiles = cfg.get("profiles")
    if isinstance(profiles, dict):
        return sorted(str(k) for k in profiles.keys())
    return []


def load_floorplan_config(floorplan_path: str | Path | None = None) -> dict[str, Any]:
    """Load architectural Scan-to-CAD / Scan-to-BIM parameters from configs/floorplan.yml."""
    target = Path(floorplan_path) if floorplan_path is not None else FLOORPLAN_CONFIG_FILE
    if not target.exists():
        raise FileNotFoundError(f"Khong tim thay file cau hinh floorplan: {target}")
    with target.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    return cfg


def load_config(
    config_path: str | Path | None = None,
    profile: str | None = None,
    floorplan_path: str | Path | None = None,
    include_floorplan: bool = False,
    apply_learned: bool = False,
    prompt: str = "",
    sample_name: str = "",
    learned_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load configs/default.yaml, apply optional profile, and optionally merge learned remediation memory."""
    target_path = Path(config_path) if config_path is not None else CONFIG_FILE
    if not target_path.exists():
        raise FileNotFoundError(f"Khong tim thay file cau hinh: {target_path}")

    with target_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    if profile:
        profiles = cfg.get("profiles") if isinstance(cfg.get("profiles"), dict) else {}
        if profile in profiles and isinstance(profiles[profile], dict):
            cfg = deep_merge(cfg, profiles[profile])
        else:
            prof_path = Path(profile)
            if prof_path.exists():
                with prof_path.open("r", encoding="utf-8") as f:
                    prof_cfg: dict[str, Any] = yaml.safe_load(f) or {}
                cfg = deep_merge(cfg, prof_cfg)
            else:
                avail = ", ".join(sorted(profiles.keys())) or "(khong co)"
                raise FileNotFoundError(f"Khong tim thay profile '{profile}' trong default.yaml (co san: {avail})")

    if include_floorplan or floorplan_path is not None:
        cfg["floorplan"] = load_floorplan_config(floorplan_path)

    if apply_learned:
        cfg, learned_info = apply_learned_surface_profile(
            cfg,
            prompt=prompt,
            sample_name=sample_name,
            learned_path=learned_path,
        )
        cfg["_learned_profile_info"] = learned_info

    return cfg
