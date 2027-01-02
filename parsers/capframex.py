from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any

from parsers._common import (
    aggregate_animation_error_ms,
    compute_generated_frame_pct,
    filter_finite_floats,
    mean_and_p99,
    mean_p99_and_p999,
    normalize_present_mode,
    parse_finite_float,
    safe_mean,
)

_VRAM_EXCLUDED_TOKENS = ("allocated", "dedicated game", "shared", "free", "total")


def _find_sensor(
    sensor_sources: list[dict[str, Any]],
    *,
    sensor_type: str,
    exact_name: str | None = None,
    name_contains: str | None = None,
    exclude_tokens: tuple[str, ...] = (),
    positive_only: bool = False,
    non_negative: bool = False,
) -> list[Any] | None:
    """Collect sensor Values matching BOTH Type and Name across runs, skipping empty/all-zero shadows."""
    needle = name_contains.lower() if name_contains else None
    collected: list[Any] = []
    for sensor_data in sensor_sources:
        if not isinstance(sensor_data, dict):
            continue
        fallback_vals: list[Any] | None = None
        matched_usable = False
        for entry in sensor_data.values():
            if not isinstance(entry, dict) or str(entry.get("Type") or "").strip() != sensor_type:
                continue
            name = str(entry.get("Name") or "").strip()
            name_low = name.lower()
            if exclude_tokens and any(tok in name_low for tok in exclude_tokens):
                continue
            if (exact_name is not None and name == exact_name) or (needle is not None and needle in name_low):
                vals = entry.get("Values")
                if not isinstance(vals, list) or not vals:
                    continue
                usable = filter_finite_floats(vals, positive_only=positive_only, non_negative=non_negative)
                if usable:
                    collected.extend(vals)
                    matched_usable = True
                    break
                if fallback_vals is None:
                    fallback_vals = vals
        if not matched_usable and fallback_vals:
            collected.extend(fallback_vals)
    return collected or None


def _sensor_mean(
    sensor_sources: list[dict[str, Any]],
    sensor_type: str,
    *matchers: tuple[str, str],
    positive_only: bool = False,
    non_negative: bool = False,
) -> float | None:
    for kind, pattern in matchers:
        vals = (
            _find_sensor(
                sensor_sources,
                sensor_type=sensor_type,
                exact_name=pattern,
                positive_only=positive_only,
                non_negative=non_negative,
            )
            if kind == "exact"
            else _find_sensor(
                sensor_sources,
                sensor_type=sensor_type,
                name_contains=pattern,
                positive_only=positive_only,
                non_negative=non_negative,
            )
        )
        if vals:
            mean_val = safe_mean(vals, positive_only=positive_only, non_negative=non_negative)
            if mean_val is not None:
                return mean_val
    return None


def _extract_vram_gb(sensor_sources: list[dict[str, Any]]) -> float | None:
    """Extract GPU VRAM Used in GB from SensorData2 (Type == 'Data').

    Prefers exact 'GPU Memory Used', falling back to exact 'GPU Memory Dedicated'.
    Explicitly excludes Allocated, Dedicated Game, Shared, Free, and Total.
    CapFrameX 1.9.2 reports GB directly (e.g. 20.35); converts MB -> GB only if > 256.
    """
    for exact_name in ("GPU Memory Used", "GPU Memory Dedicated"):
        raw_vals = _find_sensor(
            sensor_sources,
            sensor_type="Data",
            exact_name=exact_name,
            exclude_tokens=_VRAM_EXCLUDED_TOKENS,
            positive_only=True,
        )
        if not raw_vals:
            continue
        cleaned = filter_finite_floats(raw_vals, positive_only=True)
        if not cleaned:
            continue
        mean_val = sum(cleaned) / len(cleaned)
        return (mean_val / 1024.0) if mean_val > 256.0 else mean_val
    return None


def parse_capframex_json(content: bytes, filename: str) -> dict[str, Any]:
    """Parse a CapFrameX JSON capture (including 1.9.2 / CX-PresentMon 2.6.1) into normalized telemetry & latency."""
    try:
        data = json.loads(content.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"CapFrameX file '{filename}' is not valid UTF-8 text.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"CapFrameX file '{filename}' is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("CapFrameX JSON root must be an object.")

    raw_runs = data.get("Runs")
    runs = [r for r in raw_runs if isinstance(r, dict)] if isinstance(raw_runs, list) else []
    if not runs:
        raise ValueError("CapFrameX JSON contains no valid 'Runs' data.")

    raw_hash = str(data.get("Hash") or "").strip()
    capture_hash = raw_hash or hashlib.sha256(content).hexdigest()
    info = data.get("Info") if isinstance(data.get("Info"), dict) else {}

    all_presents: list[Any] = []
    all_valid_disp_change: list[float] = []
    all_gpu_active: list[Any] = []
    all_cpu_active: list[Any] = []
    all_until_displayed: list[Any] = []
    all_in_present_api: list[Any] = []
    all_until_render_complete: list[Any] = []
    all_anim_error: list[Any] = []
    all_frame_types: list[Any] = []
    all_pc_latency: list[float] = []
    pc_latency_samples: list[tuple[int, float]] = []
    latency_samples: list[dict[str, Any]] = []
    mode_counts: Counter[str] = Counter()
    sensor_sources: list[dict[str, Any]] = []

    frame_offset = 0
    for run in runs:
        capture = run.get("CaptureData") if isinstance(run.get("CaptureData"), dict) else {}
        sensors = run.get("SensorData2") or run.get("SensorData") or {}
        if isinstance(sensors, dict):
            sensor_sources.append(sensors)

        presents = capture.get("MsBetweenPresents")
        run_len = len(presents) if isinstance(presents, list) else 0
        if isinstance(presents, list):
            all_presents.extend(presents)

        if isinstance(gpu_active := capture.get("GpuActive"), list):
            all_gpu_active.extend(gpu_active)
        if isinstance(cpu_active := capture.get("CpuActive"), list):
            all_cpu_active.extend(cpu_active)

        until_disp = capture.get("MsUntilDisplayed")
        if isinstance(until_disp, list):
            all_until_displayed.extend(until_disp)
        if isinstance(in_present_api := capture.get("MsInPresentAPI"), list):
            all_in_present_api.extend(in_present_api)

        until_rc = capture.get("MsUntilRenderComplete")
        if isinstance(until_rc, list):
            all_until_render_complete.extend(until_rc)

        if isinstance(anim_err := capture.get("AnimationError"), list):
            all_anim_error.extend(anim_err)

        if isinstance(frame_types := capture.get("FrameType"), list):
            all_frame_types.extend(frame_types)

        if isinstance(present_modes := capture.get("PresentMode"), list):
            for pm_raw in present_modes:
                if (pm_lbl := normalize_present_mode(pm_raw)) is not None:
                    mode_counts[pm_lbl] += 1

        if isinstance(pc_lat := capture.get("PcLatency"), list):
            for idx, v in enumerate(pc_lat):
                pc_val = parse_finite_float(v, positive_only=True)
                if pc_val is None:
                    continue
                all_pc_latency.append(pc_val)
                global_idx = frame_offset + idx
                pc_latency_samples.append((global_idx, pc_val))
                ud_val = (
                    parse_finite_float(until_disp[idx], positive_only=True)
                    if isinstance(until_disp, list) and idx < len(until_disp)
                    else None
                )
                urc_val = (
                    parse_finite_float(until_rc[idx], positive_only=True)
                    if isinstance(until_rc, list) and idx < len(until_rc)
                    else None
                )
                latency_samples.append(
                    {
                        "frame_idx": global_idx,
                        "pc_latency_ms": pc_val,
                        "until_displayed_ms": ud_val,
                        "until_render_complete_ms": urc_val,
                    }
                )
            run_len = max(run_len, len(pc_lat))

        disp_change = capture.get("MsBetweenDisplayChange")
        dropped = capture.get("Dropped")
        if isinstance(disp_change, list):
            pairs = (
                (v for v, d in zip(disp_change, dropped) if not d)
                if isinstance(dropped, list) and len(dropped) == len(disp_change)
                else iter(disp_change)
            )
            all_valid_disp_change.extend(
                f for v in pairs if (f := parse_finite_float(v, positive_only=True)) is not None
            )
            run_len = max(run_len, len(disp_change))

        frame_offset += run_len

    avg_presents, p99_presents, p999_presents = mean_p99_and_p999(all_presents, positive_only=True)
    avg_disp_change, p99_disp_change, p999_disp_change = mean_p99_and_p999(
        all_valid_disp_change, positive_only=True
    )
    if avg_presents is None and avg_disp_change is None:
        raise ValueError("CapFrameX JSON contains no valid frame timing data.")

    dominant_present_mode = (
        mode_counts.most_common(1)[0][0]
        if mode_counts
        else normalize_present_mode(info.get("PresentationMode"))
    )

    gpu_clock = _sensor_mean(sensor_sources, "Clock", ("exact", "GPU Core"), positive_only=True)
    cpu_clock = _sensor_mean(sensor_sources, "Clock", ("exact", "CPU Max"), positive_only=True)
    gpu_power_limit = _sensor_mean(sensor_sources, "Factor", ("exact", "GPU Power Limit"), non_negative=True)
    vram_used_gb = _extract_vram_gb(sensor_sources)

    hw_telemetry = {
        "avg_gpu_core_load_pct": _sensor_mean(sensor_sources, "Load", ("exact", "GPU Core"), non_negative=True),
        "avg_gpu_core_clock_mhz": round(gpu_clock) if gpu_clock is not None else None,
        "avg_gpu_power_limit_pct": gpu_power_limit * 100.0 if gpu_power_limit is not None else None,
        "avg_gpu_power_w": _sensor_mean(
            sensor_sources,
            "Power",
            ("exact", "GPU Power"),
            ("contains", "GPU Power"),
            ("contains", "GPU Total"),
            positive_only=True,
        ),
        "avg_gpu_temp_c": _sensor_mean(sensor_sources, "Temperature", ("exact", "GPU Core"), positive_only=True),
        "avg_vram_used_gb": vram_used_gb,
        "avg_vram_used_mb": (vram_used_gb * 1024.0) if vram_used_gb is not None else None,
        "avg_cpu_core_clock_mhz": round(cpu_clock) if cpu_clock is not None else None,
        "avg_cpu_core_max_load_pct": _sensor_mean(sensor_sources, "Load", ("exact", "CPU Max"), non_negative=True),
        "avg_cpu_total_load_pct": _sensor_mean(sensor_sources, "Load", ("exact", "CPU Total"), non_negative=True),
        "avg_cpu_power_w": _sensor_mean(
            sensor_sources,
            "Power",
            ("exact", "CPU Package"),
            ("contains", "CPU Package"),
            positive_only=True,
        ),
        "avg_cpu_temp_c": _sensor_mean(
            sensor_sources,
            "Temperature",
            ("contains", "CPU Package"),
            ("contains", "Tctl"),
            positive_only=True,
        ),
    }

    frametime = {
        "present_mode": dominant_present_mode,
        "generated_frame_pct": compute_generated_frame_pct(all_frame_types),
        "avg_gpu_active_ms": safe_mean(all_gpu_active, positive_only=True),
        "avg_ms_cpu_busy": safe_mean(all_cpu_active, positive_only=True),
        "avg_ms_until_displayed": safe_mean(all_until_displayed, positive_only=True),
        "avg_ms_in_present_api": safe_mean(all_in_present_api, non_negative=True),
        # CapFrameX 1.9.2 writes all-0.0 MsUntilRenderComplete when unavailable -> strictly guard > 0
        "avg_ms_until_render_complete": safe_mean(all_until_render_complete, positive_only=True),
        "avg_abs_animation_error_ms": aggregate_animation_error_ms(all_anim_error),
        "avg_ms_between_presents": avg_presents,
        "p99_ms_between_presents": p99_presents,
        "p999_ms_between_presents": p999_presents,
        "avg_ms_between_display_change": avg_disp_change,
        "p99_ms_between_display_change": p99_disp_change,
        "p999_ms_between_display_change": p999_disp_change,
        "avg_pc_latency_ms": safe_mean(all_pc_latency, positive_only=True),
    }

    valid_presents = filter_finite_floats(all_presents, positive_only=True)

    return {
        "file_name": filename,
        "capture_hash": capture_hash,
        "hw_telemetry": hw_telemetry,
        "frametime": frametime,
        "frametime_series": {
            "frame_count": max(len(valid_presents), len(all_valid_disp_change)),
            "presents_ms": valid_presents,
            "display_ms": all_valid_disp_change,
        },
        "pc_latency_samples": pc_latency_samples,
        "latency_samples": latency_samples,
    }
