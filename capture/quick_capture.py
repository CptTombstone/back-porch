"""Pure, NiceGUI-free helpers for Back Porch Stage 1 Quick-Capture workflow.

Covers:
- Unified mutually-exclusive Arming Target model (`None`, `case`, `project_root`)
- Empty-project auto-arming policy (`resolve_default_arm_target`)
- Observable-only quick-capture case specification builder (`build_quick_capture_case_spec`)
- Rich telemetry extraction adapter (Star Citizen location/scene + pluggable overrides)
- Overlay Quick-Arm payload formatting helpers
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any

from analysis.sc_telemetry import leaf_location
from ui.colors import OVERLAY_TAG_TONES_DARK, css_color_to_hex


ARM_KIND_CASE = "case"
ARM_KIND_PROJECT_ROOT = "project_root"
CREATED_VIA_QUICK_CAPTURE = "quick_capture"

_RES_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")


# ---------------------------------------------------------------------------
# Unified Arming Target Model (Strict Mutual Exclusion)
# ---------------------------------------------------------------------------


def make_case_arm_target(case_id: int) -> dict[str, Any]:
    """Build a canonical case-armed target payload."""
    return {"kind": ARM_KIND_CASE, "case_id": int(case_id)}


def make_project_root_arm_target(project_id: int, project_name: str) -> dict[str, Any]:
    """Build a canonical project-root-armed target payload."""
    return {
        "kind": ARM_KIND_PROJECT_ROOT,
        "project_id": int(project_id),
        "project_name": str(project_name or "").strip() or f"Project #{int(project_id)}",
    }


def normalize_arm_target(target: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate and normalize an arm target dict into strict mutual exclusion (or None)."""
    if not isinstance(target, Mapping):
        return None
    kind = str(target.get("kind") or "").strip().lower()
    if kind == ARM_KIND_CASE:
        cid = target.get("case_id")
        if cid in (None, ""):
            return None
        return make_case_arm_target(int(cid))
    if kind == ARM_KIND_PROJECT_ROOT:
        pid = target.get("project_id")
        if pid in (None, ""):
            return None
        return make_project_root_arm_target(int(pid), str(target.get("project_name") or ""))
    return None


def is_project_root_armed(target: Mapping[str, Any] | None, *, project_id: int | None = None) -> bool:
    """Return True iff `target` is a `project_root` arm target (optionally matching `project_id`)."""
    norm = normalize_arm_target(target)
    if norm is None or norm["kind"] != ARM_KIND_PROJECT_ROOT:
        return False
    if project_id is not None:
        return int(norm["project_id"]) == int(project_id)
    return True


def resolve_default_arm_target(
    project_id: int,
    project_name: str,
    case_count: int,
    *,
    user_explicitly_disarmed: bool = False,
) -> dict[str, Any] | None:
    """Auto-arm policy: auto-arm Project Root ONLY for empty projects (`case_count == 0`).

    Non-empty projects (`case_count > 0`) always return `None` so users must explicitly click
    the Project Root's `Arm` button and never accidentally mint rogue cases when intending to
    append runs to an existing test case.
    """
    if user_explicitly_disarmed:
        return None
    if int(case_count or 0) == 0:
        return make_project_root_arm_target(int(project_id), str(project_name or ""))
    return None


# ---------------------------------------------------------------------------
# Observable Quick-Capture Case Builder & Rich Telemetry Adapter
# ---------------------------------------------------------------------------


def parse_resolution(
    resolution: str | tuple[int, int] | list[int] | None,
) -> tuple[int | None, int | None]:
    """Parse `'2560x1440'` or `(2560, 1440)` into `(w, h)` positive ints, else `(None, None)`."""
    if resolution is None:
        return None, None
    if isinstance(resolution, (tuple, list)) and len(resolution) >= 2:
        try:
            w = int(resolution[0])
            h = int(resolution[1])
            return (w, h) if (w > 0 and h > 0) else (None, None)
        except (TypeError, ValueError):
            return None, None
    m = _RES_RE.match(str(resolution))
    if not m:
        return None, None
    w = int(m.group(1))
    h = int(m.group(2))
    return (w, h) if (w > 0 and h > 0) else (None, None)


def extract_rich_telemetry_for_quick_capture(
    *,
    exe_name: str = "",
    sc_telemetry: Any = None,
    rich_telemetry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize optional rich game telemetry (e.g. Star Citizen location/scene) for quick-capture.

    Merges Star Citizen `SCTelemetryCaptureResult` (or raw meta dict) with any explicit
    `rich_telemetry` dict supplied by per-app extractors or callers.
    """
    out: dict[str, Any] = {}

    # 1. Extract from Star Citizen telemetry result / meta dict when present
    sc_meta: Mapping[str, Any] | None = None
    if sc_telemetry is not None:
        maybe_meta = getattr(sc_telemetry, "meta", None)
        if isinstance(maybe_meta, Mapping):
            sc_meta = maybe_meta
        elif isinstance(sc_telemetry, Mapping):
            inner = sc_telemetry.get("meta")
            sc_meta = inner if isinstance(inner, Mapping) else sc_telemetry

    if sc_meta:
        loc_hier = str(sc_meta.get("location_hierarchy") or "").strip()
        loc_leaf = leaf_location(loc_hier) if loc_hier else ""
        if loc_leaf:
            out["scene"] = loc_leaf
            out["location_hierarchy"] = loc_hier
        for k in ("game_mode", "shard_id", "shard_name", "vehicle_name"):
            v = str(sc_meta.get(k) or "").strip()
            if v:
                out[k] = v

    # 2. Apply explicit rich_telemetry overrides/additions
    if isinstance(rich_telemetry, Mapping):
        for k, v in rich_telemetry.items():
            if v is None:
                continue
            if isinstance(v, str):
                clean = v.strip()
                if clean:
                    out[k] = clean
            else:
                out[k] = v

    # Normalize alias `location` -> `scene` if `scene` not already populated
    if "scene" not in out and out.get("location"):
        loc_clean = leaf_location(str(out["location"])) or str(out["location"]).strip()
        if loc_clean:
            out["scene"] = loc_clean

    return out


def build_quick_capture_case_spec(
    *,
    project_id: int,
    app_id: int,
    hw_config_id: int | None = None,
    operating_system_id: int | None = None,
    display_id: int | None = None,
    resolution: str | tuple[int, int] | list[int] | None = None,
    refresh_hz: float | None = None,
    vrr_enabled: bool | None = None,
    app_version: str | None = None,
    gpu_driver_version: str | None = None,
    rich_telemetry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an observable-only quick-capture case specification with honest `NULL`s on unobservable fields.

    Populates ONLY provably observed attributes:
    - `project_id`, `application_id`, active/default `system_profile_id` (`hw_config_id`),
      `operating_system_id`, `display_id`
    - Observed display resolution (`tested_resolution_w`, `tested_resolution_h`),
      `tested_refresh_rate_hz`, `tested_vrr_condition` (only when explicitly observed)
    - Observed `gpu_driver_version`, `app_version` (from exe version or rich telemetry),
      and `scene` (from rich game telemetry such as Star Citizen location)
    - Marks `created_via = "quick_capture"`

    Leaves unobservable fields strictly `NULL` / empty (never guessed or synthesized):
    - `application_preset_id = None`
    - `tested_v_sync_condition = None`, `tested_v_sync_provider = None`
    - `tested_framerate_cap = None`, `tested_framerate_cap_provider = None`
    - `input_stimulus = None`, `input_action = None`, `peripheral_id = None`
    - `tech_config_ids = []`, `tech_stack_key = ""`, `setting_overrides_json = "{}"`
    """
    res_w, res_h = parse_resolution(resolution)

    hz_val: float | None = None
    if refresh_hz is not None and not isinstance(refresh_hz, bool):
        try:
            cand_hz = float(refresh_hz)
            if math.isfinite(cand_hz) and cand_hz > 0.0:
                hz_val = cand_hz
        except (TypeError, ValueError):
            hz_val = None

    vrr_val: int | None = None
    if vrr_enabled is not None:
        vrr_val = 1 if bool(vrr_enabled) else 0

    rt = dict(rich_telemetry) if isinstance(rich_telemetry, Mapping) else {}
    raw_scene = str(rt.get("scene") or "").strip()
    scene_name = raw_scene or None

    raw_ver = str(rt.get("app_version") or app_version or "").strip()
    eff_app_version = raw_ver or None

    raw_drv = str(gpu_driver_version or "").strip()
    eff_drv = raw_drv or None

    return {
        "project_id": int(project_id),
        "application_id": int(app_id),
        "application_version_id": None,
        "app_version": eff_app_version,
        "application_preset_id": None,
        "scene_id": None,
        "scene": scene_name,
        "setting_overrides_json": "{}",
        "operating_system_id": int(operating_system_id) if operating_system_id not in (None, "") else None,
        "system_profile_id": int(hw_config_id) if hw_config_id not in (None, "") else None,
        "gpu_driver_version": eff_drv,
        "display_id": int(display_id) if display_id not in (None, "") else None,
        "peripheral_id": None,
        "tested_resolution_w": res_w,
        "tested_resolution_h": res_h,
        "tested_refresh_rate_hz": hz_val,
        "tested_v_sync_condition": None,
        "tested_v_sync_provider": None,
        "tested_vrr_condition": vrr_val,
        "tested_framerate_cap": None,
        "tested_framerate_cap_provider": None,
        "input_stimulus": None,
        "input_action": None,
        "tech_config_ids": [],
        "tech_stack_key": "",
        "status": "IN-PROGRESS",
        "created_via": CREATED_VIA_QUICK_CAPTURE,
    }


# ---------------------------------------------------------------------------
# Overlay Quick-Arm Header & Pill Formatting
# ---------------------------------------------------------------------------


def build_quick_arm_overlay_header_and_pills(
    *,
    project_name: str,
    focused_exe: str = "",
    focused_display_name: str = "",
    is_3d_app_focused: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Build dynamic title and crisp context pills for the native overlay in `QUICK ARM` mode."""
    proj_clean = str(project_name or "").strip() or "Project"
    exe_clean = str(focused_exe or "").strip()
    disp_clean = str(focused_display_name or "").strip()
    focused_label = disp_clean or exe_clean

    if is_3d_app_focused and focused_label:
        title = f"{focused_label} — Quick Capture"
    else:
        title = f"{proj_clean} — Quick Capture"

    info_pal = OVERLAY_TAG_TONES_DARK["ll-badge-info"]
    ok_pal = OVERLAY_TAG_TONES_DARK["ll-badge-ok"]
    neutral_pal = OVERLAY_TAG_TONES_DARK["ll-tag-neutral"]

    pills: list[dict[str, Any]] = [
        {
            "text": f"Project: {proj_clean}",
            "bg": css_color_to_hex(info_pal["bg"]),
            "border": css_color_to_hex(info_pal["border"]),
            "fg": css_color_to_hex(info_pal["fg"]),
            "category": "project",
            "tone": "ll-badge-info",
            "is_varying": False,
        }
    ]

    if is_3d_app_focused and exe_clean:
        pills.append(
            {
                "text": f"Target: {exe_clean}",
                "bg": css_color_to_hex(ok_pal["bg"]),
                "border": css_color_to_hex(ok_pal["border"]),
                "fg": css_color_to_hex(ok_pal["fg"]),
                "category": "target",
                "tone": "ll-badge-ok",
                "is_varying": True,
            }
        )
    else:
        pills.append(
            {
                "text": "Focus a 3D app to capture",
                "bg": css_color_to_hex(neutral_pal["bg"]),
                "border": css_color_to_hex(neutral_pal["border"]),
                "fg": css_color_to_hex(neutral_pal["fg"]),
                "category": "target",
                "tone": "ll-tag-neutral",
                "is_varying": False,
            }
        )

    pills.append(
        {
            "text": "New case per capture",
            "bg": css_color_to_hex(neutral_pal["bg"]),
            "border": css_color_to_hex(neutral_pal["border"]),
            "fg": css_color_to_hex(neutral_pal["fg"]),
            "category": "hint",
            "tone": "ll-tag-neutral",
            "is_varying": False,
        }
    )

    return title, pills
