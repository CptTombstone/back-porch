from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import math
from typing import Any

import numpy as np


_NA_TOKENS = {"", "na", "nan", "n/a", "null", "none", "-nan(ind)"}


def _decode_bytes(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


def _parse_float(raw: str | None, *, positive_only: bool = False) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v) or (positive_only and v <= 0.0):
        return None
    return v


def _parse_int(raw: str | None) -> int | None:
    v = _parse_float(raw)
    return int(round(v)) if v is not None else None


def _mean_and_p99(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=float)
    return float(np.mean(arr)), float(np.percentile(arr, 99))


def _mean(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def _mode_str(counter: Counter[str]) -> str | None:
    return counter.most_common(1)[0][0] if counter else None


def parse_presentmon_csv(content: bytes, filename: str) -> dict[str, Any]:
    """Parse a PresentMon 2.x CSV into grain-adjusted hw_telemetry, frametime, and sparse latency_samples."""
    file_hash = hashlib.sha256(content).hexdigest()
    text = _decode_bytes(content)
    lines = text.splitlines()
    if not any(ln.strip() for ln in lines):
        raise ValueError("PresentMon CSV is empty.")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("PresentMon CSV is missing headers.")

    # Map normalized lowercase column names -> exact header name
    col = {h.strip().lower(): h for h in reader.fieldnames if h and h.strip()}
    if "msbetweenpresents" not in col and "msbetweendisplaychange" not in col:
        raise ValueError(
            "File does not appear to be a PresentMon CSV (missing MsBetweenPresents / MsBetweenDisplayChange)."
        )

    def _get(row: dict[str, Any], key: str) -> str | None:
        hdr = col.get(key)
        return row.get(hdr) if hdr else None

    # Context counters
    app_counts: Counter[str] = Counter()
    runtime_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    sync_counts: Counter[int] = Counter()
    tear_counts: Counter[int] = Counter()

    total_frames = 0
    gen_frames = 0
    frame_type_seen = 0
    t_min: float | None = None
    t_max: float | None = None

    # Frame time buckets
    presents: list[float] = []
    disp_change: list[float] = []
    until_disp: list[float] = []
    render_pres: list[float] = []
    gpu_lat: list[float] = []
    gpu_busy: list[float] = []
    gpu_wait: list[float] = []
    cpu_busy: list[float] = []
    cpu_wait: list[float] = []
    abs_anim_err: list[float] = []
    flip_delay: list[float] = []
    pso_count_total = 0
    pso_ms_total = 0.0

    # HW telemetry buckets (strictly positive to filter out PresentMon's initial 0.0 sensor warmup rows)
    gpu_power: list[float] = []
    gpu_load: list[float] = []
    gpu_temp: list[float] = []
    gpu_clock: list[float] = []
    vram_bytes: list[float] = []
    cpu_load: list[float] = []
    cpu_clock: list[float] = []
    cpu_power: list[float] = []
    cpu_temp: list[float] = []

    # Sparse latency samples (only frames with at least one input/PC/instrumented latency reading)
    latency_samples: list[dict[str, Any]] = []

    for frame_idx, row in enumerate(reader):
        total_frames += 1

        if app_val := (_get(row, "application") or "").strip():
            app_counts[app_val] += 1
        if rt_val := (_get(row, "presentruntime") or "").strip():
            runtime_counts[rt_val] += 1
        if pm_val := (_get(row, "presentmode") or "").strip():
            mode_counts[pm_val] += 1
        if (si := _parse_int(_get(row, "syncinterval"))) is not None:
            sync_counts[si] += 1
        if (at := _parse_int(_get(row, "allowstearing"))) is not None:
            tear_counts[at] += 1

        if ft_val := (_get(row, "frametype") or "").strip():
            frame_type_seen += 1
            if ft_val.lower() not in ("application", "notset", "na"):
                gen_frames += 1

        ts = _parse_float(_get(row, "timeinseconds"))
        if ts is not None:
            t_min = ts if t_min is None else min(t_min, ts)
            t_max = ts if t_max is None else max(t_max, ts)

        # Frame timing
        if (v := _parse_float(_get(row, "msbetweenpresents"), positive_only=True)) is not None:
            presents.append(v)
        if (v := _parse_float(_get(row, "msbetweendisplaychange"), positive_only=True)) is not None:
            disp_change.append(v)

        ud = _parse_float(_get(row, "msuntildisplayed"), positive_only=True)
        if ud is not None:
            until_disp.append(ud)
        rp = _parse_float(_get(row, "msrenderpresentlatency"), positive_only=True)
        if rp is not None:
            render_pres.append(rp)
        gl = _parse_float(_get(row, "msgpulatency"), positive_only=True)
        if gl is not None:
            gpu_lat.append(gl)

        if (v := _parse_float(_get(row, "msgpubusy"), positive_only=True)) is not None:
            gpu_busy.append(v)
        if (v := _parse_float(_get(row, "msgpuwait"))) is not None and v >= 0.0:
            gpu_wait.append(v)
        if (v := _parse_float(_get(row, "mscpubusy"), positive_only=True)) is not None:
            cpu_busy.append(v)
        if (v := _parse_float(_get(row, "mscpuwait"))) is not None and v >= 0.0:
            cpu_wait.append(v)
        if (v := _parse_float(_get(row, "msanimationerror"))) is not None:
            abs_anim_err.append(abs(v))
        if (v := _parse_float(_get(row, "msflipdelay"))) is not None and v >= 0.0:
            flip_delay.append(v)
        if (v := _parse_int(_get(row, "psocompilecount"))) is not None and v > 0:
            pso_count_total += v
        if (v := _parse_float(_get(row, "mspsocompiletime"), positive_only=True)) is not None:
            pso_ms_total += v

        # Hardware telemetry (filter out 0.0 polling warmup rows)
        if (v := _parse_float(_get(row, "gpupower"), positive_only=True)) is not None:
            gpu_power.append(v)
        if (v := _parse_float(_get(row, "gpuutilization"), positive_only=True)) is not None:
            gpu_load.append(v)
        if (v := _parse_float(_get(row, "gputemperature"), positive_only=True)) is not None:
            gpu_temp.append(v)
        if (v := _parse_float(_get(row, "gpufrequency"), positive_only=True)) is not None:
            gpu_clock.append(v)
        if (v := _parse_float(_get(row, "gpumemorysizeused"), positive_only=True)) is not None:
            vram_bytes.append(v)
        if (v := _parse_float(_get(row, "cpuutilization"), positive_only=True)) is not None:
            cpu_load.append(v)
        if (v := _parse_float(_get(row, "cpufrequency"), positive_only=True)) is not None:
            cpu_clock.append(v)
        if (v := _parse_float(_get(row, "cpupower"), positive_only=True)) is not None:
            cpu_power.append(v)
        if (v := _parse_float(_get(row, "cputemperature"), positive_only=True)) is not None:
            cpu_temp.append(v)

        # Sparse latency estimates
        click_lat = _parse_float(_get(row, "msclicktophotonlatency"), positive_only=True)
        all_input_lat = _parse_float(_get(row, "msallinputtophotonlatency"), positive_only=True)
        pc_lat = _parse_float(_get(row, "mspclatency"), positive_only=True)
        inst_lat = _parse_float(_get(row, "instrumentedlatency"), positive_only=True)

        if any(x is not None for x in (click_lat, all_input_lat, pc_lat, inst_lat)):
            latency_samples.append(
                {
                    "frame_idx": frame_idx,
                    "time_in_seconds": ts,
                    "click_to_photon_ms": click_lat,
                    "all_input_to_photon_ms": all_input_lat,
                    "pc_latency_ms": pc_lat,
                    "instrumented_latency_ms": inst_lat,
                    "render_present_latency_ms": rp,
                    "until_displayed_ms": ud,
                    "gpu_latency_ms": gl,
                    "is_excluded": 0,
                }
            )

    if total_frames == 0 or (not presents and not disp_change):
        raise ValueError("PresentMon CSV contains no valid frame timing rows.")

    avg_pres, p99_pres = _mean_and_p99(presents)
    avg_disp, p99_disp = _mean_and_p99(disp_change)
    avg_gpu_clk = _mean(gpu_clock)
    avg_cpu_clk = _mean(cpu_clock)
    avg_vram = _mean(vram_bytes)

    hw_telemetry = {
        "avg_gpu_power_w": _mean(gpu_power),
        "avg_gpu_load_pct": _mean(gpu_load),
        "avg_gpu_temp_c": _mean(gpu_temp),
        "avg_gpu_clock_mhz": round(avg_gpu_clk) if avg_gpu_clk is not None else None,
        "avg_vram_used_mb": (avg_vram / (1024.0 * 1024.0)) if avg_vram is not None else None,
        "avg_cpu_load_pct": _mean(cpu_load),
        "avg_cpu_clock_mhz": round(avg_cpu_clk) if avg_cpu_clk is not None else None,
        "avg_cpu_power_w": _mean(cpu_power),
        "avg_cpu_temp_c": _mean(cpu_temp),
    }

    frametime = {
        "app_exe": _mode_str(app_counts),
        "present_runtime": _mode_str(runtime_counts),
        "present_mode": _mode_str(mode_counts),
        "sync_interval": sync_counts.most_common(1)[0][0] if sync_counts else None,
        "allows_tearing": tear_counts.most_common(1)[0][0] if tear_counts else None,
        "duration_s": (t_max - t_min) if (t_min is not None and t_max is not None) else None,
        "total_frames": total_frames,
        "generated_frame_pct": (gen_frames / frame_type_seen * 100.0) if frame_type_seen > 0 else None,
        "avg_ms_between_presents": avg_pres,
        "p99_ms_between_presents": p99_pres,
        "avg_ms_between_display_change": avg_disp,
        "p99_ms_between_display_change": p99_disp,
        "avg_ms_until_displayed": _mean(until_disp),
        "avg_ms_render_present_latency": _mean(render_pres),
        "avg_ms_gpu_latency": _mean(gpu_lat),
        "avg_ms_gpu_busy": _mean(gpu_busy),
        "avg_ms_gpu_wait": _mean(gpu_wait),
        "avg_ms_cpu_busy": _mean(cpu_busy),
        "avg_ms_cpu_wait": _mean(cpu_wait),
        "avg_abs_animation_error_ms": _mean(abs_anim_err),
        "avg_flip_delay_ms": _mean(flip_delay),
        "pso_compile_count": pso_count_total,
        "total_pso_compile_ms": pso_ms_total,
    }

    return {
        "file_name": filename,
        "file_hash": file_hash,
        "hw_telemetry": hw_telemetry,
        "frametime": frametime,
        "latency_samples": latency_samples,
    }
