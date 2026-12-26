"""Source-agnostic Pipeline Overlay Registry & Provider Layer.

Adding a new telemetry source (e.g., ReShade add-on, Unreal profiler, RED4ext/REFramework hook,
HWiNFO) requires only implementing an `OverlayProvider` and registering it via
`register_overlay_provider(...)` — zero Workbench UI changes needed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import sqlite3
from typing import Any, Literal, Protocol

import numpy as np

from analysis.frametime_series import cumulative_seconds, decode_float32_series
from analysis.sc_telemetry import SC_SERIES_ENCODING, decode_sc_series
from db import (
    get_connection,
    read_hwinfo_series_bulk,
    read_hwinfo_summaries,
    read_pm_frame_series_bulk,
    read_pm_frame_series_columns_meta,
)
from pipeline_analysis import (
    align_telemetry_to_frames,
    align_telemetry_to_time,
    estimate_series_lag,
    smooth_frametime_series,
)
from ui.colors import PIPELINE_OVERLAY_COLORS, hwinfo_strip_color


SyncMode = Literal["auto", "default", "manual", "raw"]


@dataclass(frozen=True)
class CaptureSyncInfo:
    capture_id: int
    offset_s: float
    corr: float | None
    source: str  # "auto" | "fallback_default" | "default" | "manual" | "raw"
    ref_metric: str | None = None  # "gpu_busy" | "frametime" | None


@dataclass(frozen=True)
class OverlaySyncReport:
    mode: SyncMode = "auto"
    per_capture: dict[int, CaptureSyncInfo] = field(default_factory=dict)

    def offset_map(self) -> dict[int, float]:
        return {cid: info.offset_s for cid, info in self.per_capture.items()}

    def format_status(self, *, multi_run: bool = False) -> str:
        if not self.per_capture:
            if self.mode == "raw":
                return "Raw timestamps (0.0 s)"
            if self.mode == "default":
                return "Provider default offset"
            if self.mode == "manual":
                return "Manual offset (enable an engine overlay to preview)"
            return "Auto-align ready (enable an engine overlay)"

        infos = list(self.per_capture.values())
        if not multi_run or len(infos) == 1:
            info = infos[0]
            if info.source == "raw":
                return "Raw timestamps: 0.0 s"
            if info.source == "manual":
                return f"Manual offset: {info.offset_s:+.1f} s"
            if info.source == "default":
                return f"Provider default: {info.offset_s:+.1f} s"
            if info.source == "auto" and info.corr is not None:
                return f"Auto-aligned: {info.offset_s:+.1f} s (r = {info.corr:.2f})"
            if info.source == "fallback_default":
                if info.corr is not None:
                    return f"Fallback default: {info.offset_s:+.1f} s (r = {info.corr:.2f})"
                return f"Fallback default: {info.offset_s:+.1f} s (low variance)"
            return f"Offset: {info.offset_s:+.1f} s"

        # Multi-run (Level 2) summary
        offsets = [i.offset_s for i in infos]
        min_off = min(offsets)
        max_off = max(offsets)
        if self.mode == "raw":
            return "Raw timestamps: 0.0 s"
        if self.mode == "manual":
            return f"Manual offset: {offsets[0]:+.1f} s"
        if self.mode == "default":
            return f"Provider default: {offsets[0]:+.1f} s"

        auto_infos = [i for i in infos if i.source == "auto"]
        fb_count = sum(1 for i in infos if i.source == "fallback_default")
        if not auto_infos:
            return f"Fallback default: {min_off:+.1f} s (low variance)"

        corrs = [i.corr for i in auto_infos if i.corr is not None]
        avg_r_txt = f" (avg r = {sum(corrs) / len(corrs):.2f})" if corrs else ""
        if abs(max_off - min_off) < 0.05:
            span_txt = f"{min_off:+.1f} s"
        else:
            span_txt = f"{min_off:+.1f} s to {max_off:+.1f} s"
        fb_suffix = f" · {fb_count} fallback" if fb_count > 0 else ""
        return f"Auto-aligned per run: {span_txt}{avg_r_txt}{fb_suffix}"


@dataclass(frozen=True)
class OverlayChannel:
    id: str
    label: str
    group: str  # e.g. "PresentMon Pipeline" | "Engine Telemetry" | "Hardware Telemetry (HWiNFO)"
    unit: str = "ms"
    color: str = "#F59E0B"
    line_style: str = "solid"  # "solid" | "dashed"
    is_high_frequency: bool = True
    default_enabled: bool = False
    supports_time_sync: bool = False
    default_time_offset_s: float = 0.0
    render_target: Literal["primary", "strip"] = "primary"
    invert_for_fps: bool = True
    is_flag: bool = False
    sensor_group: str = ""


class OverlayProvider(Protocol):
    """Contract for any pluggable pipeline overlay source."""

    supports_time_sync: bool
    default_time_offset_s: float

    def discover(self, conn: sqlite3.Connection, capture_ids: Sequence[int]) -> list[OverlayChannel]:
        ...

    def load_traces(
        self,
        conn: sqlite3.Connection,
        capture_ids: Sequence[int],
        channel_ids: Sequence[str],
    ) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
        """Return `(capture_id, channel_id) -> (elapsed_s_arr, values_ms_arr)`."""
        ...


# --- Built-In Provider 1: PresentMon Per-Frame Pipeline (`sat_pm_frame_series`) ---

_PM_CHANNELS: tuple[tuple[str, OverlayChannel], ...] = (
    (
        "ms_gpu_busy",
        OverlayChannel(
            id="pm.gpu_busy",
            label="GPU Busy",
            group="PresentMon Pipeline",
            unit="ms",
            color=PIPELINE_OVERLAY_COLORS["pm.gpu_busy"],
            line_style="solid",
            is_high_frequency=True,
            default_enabled=False,
        ),
    ),
    (
        "ms_cpu_busy",
        OverlayChannel(
            id="pm.cpu_busy",
            label="CPU Busy",
            group="PresentMon Pipeline",
            unit="ms",
            color=PIPELINE_OVERLAY_COLORS["pm.cpu_busy"],
            line_style="solid",
            is_high_frequency=True,
            default_enabled=False,
        ),
    ),
    (
        "ms_cpu_wait",
        OverlayChannel(
            id="pm.cpu_wait",
            label="CPU Wait",
            group="PresentMon Pipeline",
            unit="ms",
            color=PIPELINE_OVERLAY_COLORS["pm.cpu_wait"],
            line_style="dashed",
            is_high_frequency=True,
            default_enabled=False,
            invert_for_fps=False,
        ),
    ),
    (
        "ms_gpu_wait",
        OverlayChannel(
            id="pm.gpu_wait",
            label="GPU Wait",
            group="PresentMon Pipeline",
            unit="ms",
            color=PIPELINE_OVERLAY_COLORS["pm.gpu_wait"],
            line_style="dashed",
            is_high_frequency=True,
            default_enabled=False,
            invert_for_fps=False,
        ),
    ),
)

_PM_CHANNEL_BY_ID: dict[str, tuple[str, OverlayChannel]] = {ch.id: (col, ch) for col, ch in _PM_CHANNELS}


class PresentMonOverlayProvider:
    """Exposes PresentMon per-frame pipeline timings stored in `sat_pm_frame_series`."""

    supports_time_sync: bool = False
    default_time_offset_s: float = 0.0

    def discover(self, conn: sqlite3.Connection, capture_ids: Sequence[int]) -> list[OverlayChannel]:
        uniq = sorted({int(c) for c in capture_ids if c is not None})
        if not uniq:
            return []

        # Fast metadata pre-filter via series_store so legacy captures without pipeline columns never decode BLOBs
        candidate_cols: set[str] = set()
        pm_col_names = {col for col, _ in _PM_CHANNELS}
        caps_with_candidates: list[int] = []
        meta_by_cap = read_pm_frame_series_columns_meta(conn, uniq)
        for cap_id, col_names in meta_by_cap.items():
            present_here = set(col_names) & pm_col_names
            if present_here:
                candidate_cols.update(present_here)
                caps_with_candidates.append(int(cap_id))

        if not candidate_cols or not caps_with_candidates:
            return []

        # Confirm each candidate column actually contains at least one finite non-NaN sample
        decoded = read_pm_frame_series_bulk(conn, caps_with_candidates, columns=sorted(candidate_cols))
        verified: set[str] = set()
        for series in decoded.values():
            for col_name in list(candidate_cols - verified):
                arr = series.get(col_name)
                if arr is not None and np.any(np.isfinite(arr)):
                    verified.add(col_name)
            if verified == candidate_cols:
                break

        return [ch for col, ch in _PM_CHANNELS if col in verified]

    def load_traces(
        self,
        conn: sqlite3.Connection,
        capture_ids: Sequence[int],
        channel_ids: Sequence[str],
    ) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
        wanted = [(_PM_CHANNEL_BY_ID[cid][0], cid) for cid in channel_ids if cid in _PM_CHANNEL_BY_ID]
        if not wanted:
            return {}
        uniq = sorted({int(c) for c in capture_ids if c is not None})
        if not uniq:
            return {}

        req_cols = sorted(
            {"time_in_seconds", "ms_between_presents", "ms_between_display_change"}
            | {col for col, _ in wanted}
        )
        decoded = read_pm_frame_series_bulk(conn, uniq, columns=req_cols)
        out: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

        for cap_id, series in decoded.items():
            # Build relative elapsed seconds axis for this capture
            ts_raw = series.get("time_in_seconds")
            n_frames = 0
            for arr in series.values():
                n_frames = int(arr.shape[0])
                break
            if n_frames == 0:
                continue

            if ts_raw is not None and np.any(np.isfinite(ts_raw)):
                ts_f64 = ts_raw.astype(np.float64, copy=False)
                t0 = float(np.nanmin(ts_f64))
                elapsed_s = ts_f64 - t0
            else:
                ft_ref = series.get("ms_between_display_change")
                if ft_ref is None or not np.any(np.isfinite(ft_ref)):
                    ft_ref = series.get("ms_between_presents")
                if ft_ref is not None and np.any(np.isfinite(ft_ref)):
                    step = np.where(np.isfinite(ft_ref) & (ft_ref > 0.0), ft_ref, 0.0)
                    elapsed_s = np.cumsum(step, dtype=np.float64) / 1000.0
                else:
                    elapsed_s = np.arange(n_frames, dtype=np.float64) * 0.01

            for col_name, ch_id in wanted:
                vals = series.get(col_name)
                if vals is None:
                    continue
                vals_f64 = vals.astype(np.float64, copy=False)
                valid = np.isfinite(elapsed_s) & np.isfinite(vals_f64)
                if np.any(valid):
                    out[(cap_id, ch_id)] = (elapsed_s[valid], vals_f64[valid])

        return out


# --- Built-In Provider 2: Star Citizen Engine Telemetry (`sat_sc_telemetry_series`) ---

# Empirical fallback shift for Star Citizen's ~1 Hz trailing-window/EMA telemetry once t=0 is anchored
SC_DEFAULT_TIME_OFFSET_S: float = -1.0

_SC_CHANNELS: tuple[tuple[str, str, OverlayChannel], ...] = (
    (
        "sc_main_thread_ms",
        "sc_main_thread_ms_avg",
        OverlayChannel(
            id="sc.main_thread",
            label="SC Main Thread",
            group="Engine Telemetry",
            unit="ms",
            color=PIPELINE_OVERLAY_COLORS["sc.main_thread"],
            line_style="solid",
            is_high_frequency=False,
            default_enabled=False,
            supports_time_sync=True,
            default_time_offset_s=SC_DEFAULT_TIME_OFFSET_S,
        ),
    ),
    (
        "sc_render_thread_ms",
        "sc_render_thread_ms_avg",
        OverlayChannel(
            id="sc.render_thread",
            label="SC Render Thread",
            group="Engine Telemetry",
            unit="ms",
            color=PIPELINE_OVERLAY_COLORS["sc.render_thread"],
            line_style="solid",
            is_high_frequency=False,
            default_enabled=False,
            supports_time_sync=True,
            default_time_offset_s=SC_DEFAULT_TIME_OFFSET_S,
        ),
    ),
    (
        "sc_gpu_ms",
        "sc_gpu_ms_avg",
        OverlayChannel(
            id="sc.gpu",
            label="SC GPU",
            group="Engine Telemetry",
            unit="ms",
            color=PIPELINE_OVERLAY_COLORS["sc.gpu"],
            line_style="dashed",
            is_high_frequency=False,
            default_enabled=False,
            supports_time_sync=True,
            default_time_offset_s=SC_DEFAULT_TIME_OFFSET_S,
        ),
    ),
)

_SC_CHANNEL_BY_ID: dict[str, tuple[str, OverlayChannel]] = {ch.id: (tick_key, ch) for tick_key, _, ch in _SC_CHANNELS}


class StarCitizenOverlayProvider:
    """Exposes ~1 Hz Star Citizen thread & GPU timings stored in `sat_sc_telemetry_series`."""

    supports_time_sync: bool = True
    default_time_offset_s: float = SC_DEFAULT_TIME_OFFSET_S

    def discover(self, conn: sqlite3.Connection, capture_ids: Sequence[int]) -> list[OverlayChannel]:
        uniq = sorted({int(c) for c in capture_ids if c is not None})
        if not uniq:
            return []

        # Query lightweight sat_sc_telemetry_meta joined with sat_sc_telemetry_series existence first
        present_flags = {tick_key: False for tick_key, _, _ in _SC_CHANNELS}
        fallback_caps: list[int] = []
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT s.capture_id,
                       m.sc_main_thread_ms_avg,
                       m.sc_render_thread_ms_avg,
                       m.sc_gpu_ms_avg
                FROM sat_sc_telemetry_series s
                LEFT JOIN sat_sc_telemetry_meta m ON m.capture_id = s.capture_id
                WHERE s.capture_id IN ({ph}) AND s.tick_count > 0;
                """,
                chunk,
            ).fetchall()
            for row in rows:
                cid = int(row[0])
                has_meta_any = False
                if row[1] is not None:
                    present_flags["sc_main_thread_ms"] = True
                    has_meta_any = True
                if row[2] is not None:
                    present_flags["sc_render_thread_ms"] = True
                    has_meta_any = True
                if row[3] is not None:
                    present_flags["sc_gpu_ms"] = True
                    has_meta_any = True
                if not has_meta_any:
                    fallback_caps.append(cid)

        # Fallback: if series rows exist without meta averages populated, inspect decoded ticks
        if fallback_caps and not all(present_flags.values()):
            for i in range(0, len(fallback_caps), 200):
                chunk = fallback_caps[i : i + 200]
                ph = ", ".join("?" for _ in chunk)
                for row in conn.execute(
                    f"SELECT encoding, series_blob FROM sat_sc_telemetry_series WHERE capture_id IN ({ph});",
                    chunk,
                ).fetchall():
                    ticks = decode_sc_series(row[1], str(row[0] or SC_SERIES_ENCODING))
                    for tick in ticks:
                        for tick_key, _, _ in _SC_CHANNELS:
                            if not present_flags[tick_key] and tick.get(tick_key) is not None:
                                try:
                                    v = float(tick[tick_key])
                                    if np.isfinite(v):
                                        present_flags[tick_key] = True
                                except (TypeError, ValueError):
                                    pass
                        if all(present_flags.values()):
                            break

        return [ch for tick_key, _, ch in _SC_CHANNELS if present_flags[tick_key]]

    def load_traces(
        self,
        conn: sqlite3.Connection,
        capture_ids: Sequence[int],
        channel_ids: Sequence[str],
    ) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
        wanted = [(_SC_CHANNEL_BY_ID[cid][0], cid) for cid in channel_ids if cid in _SC_CHANNEL_BY_ID]
        if not wanted:
            return {}
        uniq = sorted({int(c) for c in capture_ids if c is not None})
        if not uniq:
            return {}

        out: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            for row in conn.execute(
                f"""
                SELECT capture_id, encoding, series_blob
                FROM sat_sc_telemetry_series
                WHERE capture_id IN ({ph}) AND tick_count > 0;
                """,
                chunk,
            ).fetchall():
                cap_id = int(row[0])
                ticks = decode_sc_series(row[2], str(row[1] or SC_SERIES_ENCODING))
                if not ticks:
                    continue
                for tick_key, ch_id in wanted:
                    t_list: list[float] = []
                    v_list: list[float] = []
                    for tick in ticks:
                        t_raw = tick.get("t_rel_s")
                        v_raw = tick.get(tick_key)
                        if t_raw is None or v_raw is None:
                            continue
                        try:
                            tf = float(t_raw)
                            vf = float(v_raw)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(tf) and np.isfinite(vf):
                            t_list.append(tf)
                            v_list.append(vf)
                    if t_list:
                        out[(cap_id, ch_id)] = (
                            np.asarray(t_list, dtype=np.float64),
                            np.asarray(v_list, dtype=np.float64),
                        )
        return out

    def load_sync_candidates(
        self,
        conn: sqlite3.Connection,
        capture_ids: Sequence[int],
    ) -> dict[int, list[tuple[str, np.ndarray, np.ndarray]]]:
        """Return per-capture ms-domain candidate traces for lag estimation (`gpu`, `main_thread`, `frame_time`)."""
        uniq = sorted({int(c) for c in capture_ids if c is not None})
        if not uniq:
            return {}
        out: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        keys = ("sc_gpu_ms", "sc_main_thread_ms", "sc_frame_time_ms")
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            for row in conn.execute(
                f"""
                SELECT capture_id, encoding, series_blob
                FROM sat_sc_telemetry_series
                WHERE capture_id IN ({ph}) AND tick_count > 0;
                """,
                chunk,
            ).fetchall():
                cap_id = int(row[0])
                ticks = decode_sc_series(row[2], str(row[1] or SC_SERIES_ENCODING))
                if not ticks:
                    continue
                cands: list[tuple[str, np.ndarray, np.ndarray]] = []
                for key in keys:
                    ts_l: list[float] = []
                    vs_l: list[float] = []
                    for tick in ticks:
                        t_raw = tick.get("t_rel_s")
                        v_raw = tick.get(key)
                        if t_raw is None or v_raw is None:
                            continue
                        try:
                            tf = float(t_raw)
                            vf = float(v_raw)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(tf) and np.isfinite(vf):
                            ts_l.append(tf)
                            vs_l.append(vf)
                    if len(ts_l) >= 2:
                        cands.append((key, np.asarray(ts_l, dtype=np.float64), np.asarray(vs_l, dtype=np.float64)))
                if cands:
                    out[cap_id] = cands
        return out


# --- Reference PresentMon Series Loader for Auto Time-Sync ---


def _load_pm_sync_references(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
    *,
    smooth_window_ms: float = 1000.0,
) -> dict[int, tuple[np.ndarray, np.ndarray, str]]:
    """Load centered-smoothed PresentMon ms-domain reference series per capture for lag estimation.

    Prefers `ms_gpu_busy` from `sat_pm_frame_series` when dense (`>= 20` finite frames),
    falling back to `sat_frametime_series` (`MsBetweenDisplayChange`, then `MsBetweenPresents`),
    then `sat_pm_frame_series` `ms_between_display_change` / `ms_between_presents`.
    """
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq:
        return {}

    refs: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}

    # 1. Check sat_pm_frame_series for ms_gpu_busy (preferred when present)
    decoded = read_pm_frame_series_bulk(
        conn,
        uniq,
        columns=["time_in_seconds", "ms_gpu_busy", "ms_between_display_change", "ms_between_presents"],
    )
    pm_ft_fallback: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for cap_id, series in decoded.items():
        ts_raw = series.get("time_in_seconds")
        ft_disp = series.get("ms_between_display_change")
        ft_pres = series.get("ms_between_presents")
        ft_ref = ft_disp if (ft_disp is not None and np.any(np.isfinite(ft_disp))) else ft_pres

        def _build_elapsed(n_len: int) -> np.ndarray:
            if ts_raw is not None and ts_raw.shape[0] == n_len and np.any(np.isfinite(ts_raw)):
                t64 = ts_raw.astype(np.float64, copy=False)
                return t64 - float(np.nanmin(t64))
            if ft_ref is not None and ft_ref.shape[0] == n_len and np.any(np.isfinite(ft_ref)):
                step = np.where(np.isfinite(ft_ref) & (ft_ref > 0.0), ft_ref, 0.0)
                return np.cumsum(step, dtype=np.float64) / 1000.0
            return np.arange(n_len, dtype=np.float64) * 0.01

        gb = series.get("ms_gpu_busy")
        if gb is not None:
            gb64 = gb.astype(np.float64, copy=False)
            el = _build_elapsed(int(gb64.shape[0]))
            ok = np.isfinite(el) & np.isfinite(gb64) & (gb64 > 0.0)
            if int(np.count_nonzero(ok)) >= 20:
                t_ok = el[ok]
                v_ok = smooth_frametime_series(t_ok * 1000.0, gb64[ok], window_ms=smooth_window_ms)
                v_fin = np.isfinite(v_ok)
                if int(np.count_nonzero(v_fin)) >= 20:
                    refs[cap_id] = (t_ok[v_fin], v_ok[v_fin], "gpu_busy")
                    continue

        if ft_ref is not None:
            ft64 = ft_ref.astype(np.float64, copy=False)
            el = _build_elapsed(int(ft64.shape[0]))
            ok = np.isfinite(el) & np.isfinite(ft64) & (ft64 > 0.0)
            if int(np.count_nonzero(ok)) >= 20:
                pm_ft_fallback[cap_id] = (el[ok], ft64[ok])

    # 2. For captures without dense ms_gpu_busy, use sat_frametime_series (full frame rate)
    missing = [cid for cid in uniq if cid not in refs]
    if missing:
        for i in range(0, len(missing), 500):
            chunk = missing[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT capture_id, encoding, display_blob, presents_blob
                FROM sat_frametime_series
                WHERE capture_id IN ({ph});
                """,
                chunk,
            ).fetchall()
            for row in rows:
                cid = int(row[0])
                enc = str(row[1] or "f32_zlib_v1")
                blob = row[2] or row[3]
                if not blob:
                    continue
                ft_arr = decode_float32_series(blob, enc)
                if ft_arr.size < 20:
                    continue
                el = cumulative_seconds(ft_arr)
                sm = smooth_frametime_series(el * 1000.0, ft_arr, window_ms=smooth_window_ms)
                ok = np.isfinite(el) & np.isfinite(sm)
                if int(np.count_nonzero(ok)) >= 20:
                    refs[cid] = (el[ok], sm[ok], "frametime")

    # 3. Last-resort fallback to sat_pm_frame_series frametime columns
    for cid, (t_ok, ft_ok) in pm_ft_fallback.items():
        if cid in refs:
            continue
        sm = smooth_frametime_series(t_ok * 1000.0, ft_ok, window_ms=smooth_window_ms)
        ok = np.isfinite(t_ok) & np.isfinite(sm)
        if int(np.count_nonzero(ok)) >= 20:
            refs[cid] = (t_ok[ok], sm[ok], "frametime")

    return refs


# --- Built-In Provider 3: HWiNFO64 REST Hardware Telemetry (`sat_hwinfo_series`) ---

HWINFO_OVERLAY_GROUP = "Hardware Telemetry (HWiNFO)"
HWINFO_CHANNEL_PREFIX = "hwinfo."
MAX_STRIP_UNITS = 2


def strip_channel_unit(ch: OverlayChannel | Mapping[str, Any]) -> str:
    """Return canonical axis-bucketing unit token for a strip telemetry channel."""
    is_flag = bool(ch.is_flag if isinstance(ch, OverlayChannel) else ch.get("is_flag", False))
    raw_u = str(ch.unit if isinstance(ch, OverlayChannel) else ch.get("unit", "") or "").strip()
    if is_flag or raw_u.lower() in ("yes/no", "flag"):
        return "Flag"
    return raw_u or "Value"


def enforce_strip_unit_cap(
    channels: Sequence[OverlayChannel],
    selected_ids: Sequence[str],
    *,
    max_units: int = MAX_STRIP_UNITS,
) -> tuple[list[str], list[str]]:
    """Filter ``selected_ids`` so at most ``max_units`` distinct units are active on the strip.

    Primary (`render_target == "primary"`) selections pass through unchanged.
    Returns ``(filtered_selected_ids, active_strip_units_in_order)``.
    """
    ch_by_id = {ch.id: ch for ch in channels}
    accepted: list[str] = []
    active_units: list[str] = []
    cap = max(1, int(max_units))

    for cid in selected_ids:
        ch = ch_by_id.get(cid)
        if ch is None or ch.render_target != "strip":
            if cid not in accepted:
                accepted.append(cid)
            continue
        unit_tok = strip_channel_unit(ch)
        if unit_tok in active_units:
            if cid not in accepted:
                accepted.append(cid)
        elif len(active_units) < cap:
            active_units.append(unit_tok)
            if cid not in accepted:
                accepted.append(cid)
    return accepted, active_units


def partition_overlay_specs(
    specs: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split overlay trace specs into ``(primary_specs, strip_specs)``."""
    primary: list[dict[str, Any]] = []
    strip: list[dict[str, Any]] = []
    for sp in specs:
        if str(sp.get("render_target") or "primary") == "strip":
            strip.append(sp)
        else:
            primary.append(sp)
    return primary, strip


class HWiNFOProvider:
    """Exposes opt-in HWiNFO64 REST telemetry channels stored in `sat_hwinfo_series`."""

    supports_time_sync: bool = False
    default_time_offset_s: float = 0.0

    def discover(self, conn: sqlite3.Connection, capture_ids: Sequence[int]) -> list[OverlayChannel]:
        uniq = sorted({int(c) for c in capture_ids if c is not None})
        if not uniq:
            return []

        summaries = read_hwinfo_summaries(conn, uniq)
        if not summaries:
            return []

        seen_ids: set[str] = set()
        channels: list[OverlayChannel] = []
        non_flag_idx = 0
        for cid in sorted(summaries.keys()):
            sm = summaries[cid]
            for item in sm.get("sensors") or ():
                if not isinstance(item, Mapping):
                    continue
                sensor_id = str(item.get("id") or item.get("col") or "").strip()
                if not sensor_id:
                    continue
                ch_id = f"{HWINFO_CHANNEL_PREFIX}{sensor_id}"
                if ch_id in seen_ids:
                    continue
                seen_ids.add(ch_id)
                is_flag = bool(item.get("is_flag", False))
                unit = str(item.get("unit") or "").strip()
                if unit.lower() == "yes/no":
                    is_flag = True
                label = str(item.get("label") or sensor_id).strip()
                sensor_grp = str(item.get("group") or "").strip()
                clr = hwinfo_strip_color(ch_id, is_flag=is_flag, index=None if is_flag else non_flag_idx)
                if not is_flag:
                    non_flag_idx += 1
                channels.append(
                    OverlayChannel(
                        id=ch_id,
                        label=label,
                        group=HWINFO_OVERLAY_GROUP,
                        unit=unit,
                        color=clr,
                        line_style="solid",
                        is_high_frequency=False,
                        default_enabled=False,
                        supports_time_sync=False,
                        default_time_offset_s=0.0,
                        render_target="strip",
                        is_flag=is_flag,
                        sensor_group=sensor_grp,
                    )
                )
        return channels

    def load_traces(
        self,
        conn: sqlite3.Connection,
        capture_ids: Sequence[int],
        channel_ids: Sequence[str],
    ) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
        wanted_pairs: list[tuple[str, str]] = []
        for cid in channel_ids:
            if str(cid).startswith(HWINFO_CHANNEL_PREFIX):
                sid = str(cid)[len(HWINFO_CHANNEL_PREFIX) :]
                if sid:
                    wanted_pairs.append((sid, str(cid)))
        if not wanted_pairs:
            return {}
        uniq = sorted({int(c) for c in capture_ids if c is not None})
        if not uniq:
            return {}

        req_cols = ["elapsed_s", *[sid for sid, _ in wanted_pairs]]
        decoded = read_hwinfo_series_bulk(conn, uniq, columns=req_cols)
        out: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

        for cap_id, rec in decoded.items():
            cols = rec.get("columns") or {}
            el_raw = cols.get("elapsed_s")
            if el_raw is None or el_raw.size == 0:
                continue
            el_f64 = el_raw.astype(np.float64, copy=False)
            id_to_col = {
                str(m.get("id") or m.get("col") or ""): str(m.get("col") or "")
                for m in (rec.get("sensor_meta") or ())
            }
            for sid, ch_id in wanted_pairs:
                col_key = id_to_col.get(sid, sid)
                vals_raw = cols.get(col_key)
                if vals_raw is None or vals_raw.size != el_f64.size:
                    continue
                vals_f64 = vals_raw.astype(np.float64, copy=False)
                valid = np.isfinite(el_f64) & np.isfinite(vals_f64)
                if np.any(valid):
                    out[(cap_id, ch_id)] = (el_f64[valid], vals_f64[valid])
        return out


# --- Provider Registry ---

_PROVIDERS: list[OverlayProvider] = [
    PresentMonOverlayProvider(),
    StarCitizenOverlayProvider(),
    HWiNFOProvider(),
]


def register_overlay_provider(provider: OverlayProvider) -> None:
    """Register an additional pipeline overlay provider dynamically."""
    if provider not in _PROVIDERS:
        _PROVIDERS.append(provider)


def discover_available_overlays(
    capture_ids: Sequence[int],
    *,
    conn: sqlite3.Connection | None = None,
) -> list[OverlayChannel]:
    """Return ordered list of overlay channels that have real data for `capture_ids`."""
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq:
        return []

    def _run(c: sqlite3.Connection) -> list[OverlayChannel]:
        seen: set[str] = set()
        channels: list[OverlayChannel] = []
        for prov in _PROVIDERS:
            for ch in prov.discover(c, uniq):
                if ch.id not in seen:
                    seen.add(ch.id)
                    channels.append(ch)
        return channels

    if conn is not None:
        return _run(conn)
    with get_connection() as c:
        return _run(c)


def load_overlay_traces(
    capture_ids: Sequence[int],
    selected_ids: Sequence[str],
    *,
    conn: sqlite3.Connection | None = None,
    overlay_smooth_window_ms: float = 500.0,
    sync_mode: SyncMode = "auto",
    manual_offset_s: float = 0.0,
) -> tuple[list[OverlayChannel], dict[str, dict[int, tuple[np.ndarray, np.ndarray]]], OverlaySyncReport]:
    """Load `(channels, traces_by_channel, sync_report)` for selected overlays.

    - Applies `overlay_smooth_window_ms` centered smoothing ONLY to `is_high_frequency=True` channels;
      low-frequency engine telemetry (e.g. 1 Hz Star Citizen ticks) remains unsmoothed.
    - Resolves per-capture time offsets for `supports_time_sync=True` channels according to `sync_mode`:
      - `"auto"`: per-capture cross-correlation against PresentMon `ms_gpu_busy` (fallback: display frametime),
        falling back to the provider's `default_time_offset_s` on flat/low-correlation captures.
      - `"default"`: provider's `default_time_offset_s`.
      - `"manual"`: `manual_offset_s`.
      - `"raw"`: `0.0`.
    """
    eff_mode: SyncMode = sync_mode if sync_mode in ("auto", "default", "manual", "raw") else "auto"
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    sel_set = {str(x) for x in selected_ids if x}
    if not uniq or not sel_set:
        return [], {}, OverlaySyncReport(mode=eff_mode)

    def _run(
        c: sqlite3.Connection,
    ) -> tuple[list[OverlayChannel], dict[str, dict[int, tuple[np.ndarray, np.ndarray]]], OverlaySyncReport]:
        # Discover channels per provider so we only invoke load_traces() on providers with active selections
        available: list[OverlayChannel] = []
        seen_avail: set[str] = set()
        prov_by_channel_id: dict[str, OverlayProvider] = {}
        for prov in _PROVIDERS:
            for ch in prov.discover(c, uniq):
                if ch.id not in seen_avail:
                    seen_avail.add(ch.id)
                    available.append(ch)
                    prov_by_channel_id[ch.id] = prov

        capped_ids, _active_units = enforce_strip_unit_cap(available, [str(x) for x in selected_ids if x])
        capped_set = set(capped_ids)
        active_channels = [ch for ch in available if ch.id in capped_set]
        if not active_channels:
            return [], {}, OverlaySyncReport(mode=eff_mode)
        active_ids = [ch.id for ch in active_channels]
        ch_by_id = {ch.id: ch for ch in active_channels}

        traces: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {cid: {} for cid in active_ids}
        sync_providers_by_cap: dict[int, list[OverlayProvider]] = {}
        sync_default_by_cap: dict[int, float] = {}

        # Group active channel IDs by owning provider to skip uninvolved providers completely
        ids_by_prov: dict[int, tuple[OverlayProvider, list[str]]] = {}
        for ch_id in active_ids:
            owner = prov_by_channel_id.get(ch_id)
            if owner is None:
                continue
            pkey = id(owner)
            if pkey not in ids_by_prov:
                ids_by_prov[pkey] = (owner, [])
            ids_by_prov[pkey][1].append(ch_id)

        for prov, prov_ch_ids in ids_by_prov.values():
            loaded = prov.load_traces(c, uniq, prov_ch_ids)
            for (cap_id, ch_id), (t_s, vals_ms) in loaded.items():
                if ch_id not in ch_by_id or t_s.size == 0:
                    continue
                ch = ch_by_id[ch_id]
                if ch.supports_time_sync:
                    provs_here = sync_providers_by_cap.setdefault(cap_id, [])
                    if prov not in provs_here:
                        provs_here.append(prov)
                    if cap_id not in sync_default_by_cap:
                        sync_default_by_cap[cap_id] = float(
                            getattr(prov, "default_time_offset_s", ch.default_time_offset_s)
                        )
                if ch.is_high_frequency and float(overlay_smooth_window_ms or 0.0) > 0.0:
                    smoothed = smooth_frametime_series(t_s * 1000.0, vals_ms, window_ms=float(overlay_smooth_window_ms))
                    valid = np.isfinite(t_s) & np.isfinite(smoothed)
                    if np.any(valid):
                        traces[ch_id][cap_id] = (t_s[valid], smoothed[valid])
                else:
                    traces[ch_id][cap_id] = (t_s, vals_ms)

        present_channels = [ch for ch in active_channels if traces.get(ch.id)]
        present_traces = {ch.id: traces[ch.id] for ch in present_channels}

        # Resolve time-sync offsets for captures that have at least one syncable overlay loaded
        per_cap_sync: dict[int, CaptureSyncInfo] = {}
        sync_caps = sorted(sync_providers_by_cap.keys())
        if sync_caps:
            if eff_mode == "raw":
                for cid in sync_caps:
                    per_cap_sync[cid] = CaptureSyncInfo(capture_id=cid, offset_s=0.0, corr=None, source="raw")
            elif eff_mode == "manual":
                man = round(float(manual_offset_s or 0.0), 3)
                if man == 0.0:
                    man = 0.0
                for cid in sync_caps:
                    per_cap_sync[cid] = CaptureSyncInfo(capture_id=cid, offset_s=man, corr=None, source="manual")
            elif eff_mode == "default":
                for cid in sync_caps:
                    per_cap_sync[cid] = CaptureSyncInfo(
                        capture_id=cid,
                        offset_s=sync_default_by_cap.get(cid, 0.0),
                        corr=None,
                        source="default",
                    )
            else:
                # Auto cross-correlation per capture
                pm_refs = _load_pm_sync_references(c, sync_caps)
                # Load provider-specific sync candidates (supporting multiple syncable providers per capture)
                provider_cands: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
                caps_by_prov: dict[int, tuple[OverlayProvider, list[int]]] = {}
                for cid, provs_here in sync_providers_by_cap.items():
                    for prov in provs_here:
                        pid_key = id(prov)
                        if pid_key not in caps_by_prov:
                            caps_by_prov[pid_key] = (prov, [])
                        caps_by_prov[pid_key][1].append(cid)
                for prov, p_caps in caps_by_prov.values():
                    cand_fn = getattr(prov, "load_sync_candidates", None)
                    if callable(cand_fn):
                        for cid_k, c_list in cand_fn(c, p_caps).items():
                            provider_cands.setdefault(cid_k, []).extend(c_list)

                for cid in sync_caps:
                    def_off = sync_default_by_cap.get(cid, 0.0)
                    ref_entry = pm_refs.get(cid)
                    if ref_entry is None:
                        per_cap_sync[cid] = CaptureSyncInfo(
                            capture_id=cid,
                            offset_s=def_off,
                            corr=None,
                            source="fallback_default",
                            ref_metric=None,
                        )
                        continue

                    ref_t, ref_v, ref_kind = ref_entry
                    cands = list(provider_cands.get(cid) or [])
                    if not cands:
                        # Generic fallback for any third-party syncable provider without load_sync_candidates
                        for ch in present_channels:
                            if ch.supports_time_sync and cid in present_traces.get(ch.id, {}):
                                ct, cv = present_traces[ch.id][cid]
                                cands.append((ch.id, ct, cv))

                    best_off: float | None = None
                    best_corr: float | None = None
                    best_fail_corr: float | None = None
                    for _cand_name, ct, cv in cands:
                        off, corr = estimate_series_lag(ref_t, ref_v, ct, cv)
                        if off is not None and corr is not None:
                            if best_corr is None or corr > best_corr:
                                best_off = off
                                best_corr = corr
                        elif corr is not None:
                            if best_fail_corr is None or corr > best_fail_corr:
                                best_fail_corr = corr

                    if best_off is not None:
                        per_cap_sync[cid] = CaptureSyncInfo(
                            capture_id=cid,
                            offset_s=best_off,
                            corr=best_corr,
                            source="auto",
                            ref_metric=ref_kind,
                        )
                    else:
                        per_cap_sync[cid] = CaptureSyncInfo(
                            capture_id=cid,
                            offset_s=def_off,
                            corr=best_fail_corr,
                            source="fallback_default",
                            ref_metric=ref_kind,
                        )

        return present_channels, present_traces, OverlaySyncReport(mode=eff_mode, per_capture=per_cap_sync)

    if conn is not None:
        return _run(conn)
    with get_connection() as c:
        return _run(c)


def _decimate_trace_xy(
    xs: np.ndarray,
    ys: np.ndarray,
    max_points: int = 1200,
    *,
    is_flag: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(xs.shape[0])
    if n <= max_points:
        return xs, ys
    if is_flag:
        # Preserve transient 1-sample throttle/limit spikes via max-pooling per bucket
        edges = np.linspace(0, n, max_points + 1, dtype=np.int64)
        out_x = np.empty(max_points, dtype=np.float64)
        out_y = np.empty(max_points, dtype=np.float64)
        written = 0
        for b in range(max_points):
            a = int(edges[b])
            c = int(edges[b + 1])
            if c <= a:
                continue
            seg_y = ys[a:c]
            pos = a + int(np.argmax(seg_y))
            out_x[written] = float(xs[pos])
            out_y[written] = float(ys[pos])
            written += 1
        return out_x[:written], out_y[:written]
    idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
    return xs[idx], ys[idx]


def _resolve_offset_map(sync_report: OverlaySyncReport | Mapping[int, float] | None) -> dict[int, float]:
    if sync_report is None:
        return {}
    if isinstance(sync_report, OverlaySyncReport):
        return sync_report.offset_map()
    return {int(k): float(v) for k, v in sync_report.items()}


def build_l2_overlay_series(
    runs_layout: Sequence[dict[str, Any]],
    channels: Sequence[OverlayChannel],
    traces_by_channel: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
    *,
    mode: str = "frametime",
    max_points_per_run: int = 600,
    sync_report: OverlaySyncReport | Mapping[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Build ECharts-ready overlay trace specs aligned onto Level 2 concatenated frame indices.

    `runs_layout` entries contain: `offset`, `run_elapsed_s`, `capture_ids`.
    When `mode == 'framerate'`, converts `ms` -> theoretical stage ceiling `1000.0 / ms`.
    Applies per-capture time offsets from `sync_report` only to `supports_time_sync=True` channels.
    """
    is_fps = str(mode or "frametime").lower() == "framerate"
    offsets = _resolve_offset_map(sync_report)
    specs: list[dict[str, Any]] = []

    for ch in channels:
        per_cap = traces_by_channel.get(ch.id) or {}
        if not per_cap:
            continue
        is_strip = ch.render_target == "strip"
        if is_fps and not is_strip and not ch.invert_for_fps:
            continue
        segments: list[dict[str, Any]] = []
        for r_lay in runs_layout:
            cap_ids = [int(c) for c in (r_lay.get("capture_ids") or ())]
            matched_cid: int | None = None
            t_arr: np.ndarray | None = None
            v_arr: np.ndarray | None = None
            for cid in cap_ids:
                if cid in per_cap:
                    matched_cid = cid
                    t_arr, v_arr = per_cap[cid]
                    break
            if t_arr is None or v_arr is None or t_arr.size == 0:
                continue
            t_d, v_d = _decimate_trace_xy(t_arr, v_arr, max_points=max_points_per_run, is_flag=ch.is_flag)
            if is_fps and not is_strip:
                pos = np.isfinite(v_d) & (v_d > 0.05)
                if not np.any(pos):
                    continue
                t_d = t_d[pos]
                v_d = 1000.0 / v_d[pos]
            seg_off = offsets.get(matched_cid, 0.0) if (ch.supports_time_sync and matched_cid is not None) else 0.0
            segments.append(
                {
                    "offset": int(r_lay["offset"]),
                    "capture_id": matched_cid,
                    "run_elapsed_s": r_lay["run_elapsed_s"],
                    "tick_elapsed_s": t_d,
                    "tick_values": v_d,
                    "time_offset_s": seg_off,
                }
            )
        pts = align_telemetry_to_frames(segments)
        if not pts:
            continue
        specs.append(
            {
                "id": ch.id,
                "label": ch.label if is_strip else (f"{ch.label} Ceiling" if is_fps else ch.label),
                "raw_label": ch.label,
                "unit": ch.unit if is_strip else ("FPS" if is_fps else ch.unit),
                "color": ch.color,
                "line_style": ch.line_style,
                "is_high_frequency": ch.is_high_frequency,
                "render_target": ch.render_target,
                "is_flag": ch.is_flag,
                "sensor_group": ch.sensor_group,
                "points": pts,
            }
        )
    return specs


def build_l3_overlay_series(
    capture_ids: Sequence[int],
    channels: Sequence[OverlayChannel],
    traces_by_channel: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
    *,
    mode: str = "frametime",
    max_points: int = 1200,
    sync_report: OverlaySyncReport | Mapping[int, float] | None = None,
    run_duration_s: float | None = None,
) -> list[dict[str, Any]]:
    """Build ECharts-ready overlay trace specs on Level 3 elapsed-seconds time axis."""
    is_fps = str(mode or "frametime").lower() == "framerate"
    cap_list = [int(c) for c in capture_ids if c is not None]
    offsets = _resolve_offset_map(sync_report)
    specs: list[dict[str, Any]] = []

    for ch in channels:
        per_cap = traces_by_channel.get(ch.id) or {}
        is_strip = ch.render_target == "strip"
        if is_fps and not is_strip and not ch.invert_for_fps:
            continue
        matched_cid: int | None = None
        t_arr: np.ndarray | None = None
        v_arr: np.ndarray | None = None
        for cid in cap_list:
            if cid in per_cap:
                matched_cid = cid
                t_arr, v_arr = per_cap[cid]
                break
        if t_arr is None or v_arr is None or t_arr.size == 0:
            continue
        t_d, v_d = _decimate_trace_xy(t_arr, v_arr, max_points=max_points, is_flag=ch.is_flag)
        if is_fps and not is_strip:
            pos = np.isfinite(v_d) & (v_d > 0.05)
            if not np.any(pos):
                continue
            t_d = t_d[pos]
            v_d = 1000.0 / v_d[pos]
        off_s = offsets.get(matched_cid, 0.0) if (ch.supports_time_sync and matched_cid is not None) else 0.0
        pts = align_telemetry_to_time(t_d, v_d, time_offset_s=off_s, run_duration_s=run_duration_s)
        if not pts:
            continue
        specs.append(
            {
                "id": ch.id,
                "label": ch.label if is_strip else (f"{ch.label} Ceiling" if is_fps else ch.label),
                "raw_label": ch.label,
                "unit": ch.unit if is_strip else ("FPS" if is_fps else ch.unit),
                "color": ch.color,
                "line_style": ch.line_style,
                "is_high_frequency": ch.is_high_frequency,
                "render_target": ch.render_target,
                "is_flag": ch.is_flag,
                "sensor_group": ch.sensor_group,
                "points": pts,
            }
        )
    return specs
