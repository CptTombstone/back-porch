from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import math
from typing import Any

from analysis.pso import classify_capture_pso_series, compact_pso_summary
from parsers._common import (
    aggregate_animation_error_ms,
    decode_text_bytes,
    is_generated_frame_type,
    mean_and_p99,
    mean_p99_and_p999,
    normalize_present_mode,
    parse_finite_float,
    parse_int,
    safe_mean,
)


# (bucket_name, normalized_csv_col, mode) where mode in {'pos', 'nonneg', 'raw'}
_FLOAT_BUCKET_SPECS: tuple[tuple[str, str, str], ...] = (
    ("presents", "msbetweenpresents", "pos"),
    ("disp_change", "msbetweendisplaychange", "pos"),
    ("gpu_busy", "msgpubusy", "pos"),
    ("gpu_wait", "msgpuwait", "nonneg"),
    ("cpu_busy", "mscpubusy", "pos"),
    ("cpu_wait", "mscpuwait", "nonneg"),
    ("anim_err", "msanimationerror", "raw"),
    ("flip_delay", "msflipdelay", "nonneg"),
    # Hardware telemetry (strictly positive to filter PresentMon's initial 0.0 sensor warmup rows)
    ("gpu_power", "gpupower", "pos"),
    ("gpu_load", "gpuutilization", "pos"),
    ("gpu_temp", "gputemperature", "pos"),
    ("gpu_clock", "gpufrequency", "pos"),
    ("vram_bytes", "gpumemorysizeused", "pos"),
    ("cpu_load", "cpuutilization", "pos"),
    ("cpu_clock", "cpufrequency", "pos"),
    ("cpu_power", "cpupower", "pos"),
    ("cpu_temp", "cputemperature", "pos"),
)


def _mode(counter: Counter[Any]) -> Any:
    return counter.most_common(1)[0][0] if counter else None


def parse_presentmon_csv(content: bytes, filename: str) -> dict[str, Any]:
    """Parse a PresentMon 2.x CSV into grain-adjusted hw_telemetry, frametime, and sparse latency_samples."""
    file_hash = hashlib.sha256(content).hexdigest()
    text = decode_text_bytes(content)
    if "\x00" in text:
        raise ValueError("PresentMon CSV contains NUL bytes and cannot be parsed.")
    if not any(ln.strip() for ln in text.splitlines()):
        raise ValueError("PresentMon CSV is empty.")

    try:
        reader = csv.DictReader(io.StringIO(text))
        fieldnames = reader.fieldnames
    except csv.Error as exc:
        raise ValueError(f"Malformed PresentMon CSV '{filename}': {exc}") from exc
    if not fieldnames:
        raise ValueError("PresentMon CSV is missing headers.")

    col = {h.strip().lower(): h for h in fieldnames if h and h.strip()}
    if "msbetweenpresents" not in col and "msbetweendisplaychange" not in col:
        raise ValueError(
            "File does not appear to be a PresentMon CSV (missing MsBetweenPresents / MsBetweenDisplayChange)."
        )

    def _get(row: dict[str, Any], key: str) -> str | None:
        hdr = col.get(key)
        return row.get(hdr) if hdr else None

    # Pre-resolve active column headers for fast inner-loop extraction
    active_specs = [
        (bucket, hdr, mode)
        for bucket, csv_key, mode in _FLOAT_BUCKET_SPECS
        if (hdr := col.get(csv_key)) is not None
    ]
    buckets: dict[str, list[float]] = {b: [] for b, _, _ in _FLOAT_BUCKET_SPECS}
    until_disp: list[float] = []
    render_pres: list[float] = []
    gpu_lat: list[float] = []

    app_counts: Counter[str] = Counter()
    runtime_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    sync_counts: Counter[int] = Counter()
    tear_counts: Counter[int] = Counter()
    tear_seen = tear_yes = 0
    dropped_seen = dropped_yes = 0

    total_frames = gen_frames = frame_type_seen = 0
    has_pso_count_col = "psocompilecount" in col
    has_pso_time_col = "mspsocompiletime" in col
    pso_count_total: int | None = 0 if has_pso_count_col else None
    pso_ms_total: float | None = 0.0 if (has_pso_count_col and has_pso_time_col) else None
    pso_events: list[dict[str, Any]] | None = [] if has_pso_count_col else None
    row_disp_by_fidx: list[float] = []
    row_pres_by_fidx: list[float] = []
    t_min: float | None = None
    t_max: float | None = None
    latency_samples: list[dict[str, Any]] = []

    try:
        for row in reader:
            if not row or not any((v or "").strip() for v in row.values() if isinstance(v, str)):
                continue
            frame_idx = total_frames
            total_frames += 1

            if app_val := (_get(row, "application") or "").strip():
                app_counts[app_val] += 1
            if rt_val := (_get(row, "presentruntime") or "").strip():
                runtime_counts[rt_val] += 1
            if pm_val := normalize_present_mode(_get(row, "presentmode")):
                mode_counts[pm_val] += 1
            if (si := parse_int(_get(row, "syncinterval"))) is not None:
                sync_counts[si] += 1
            if (at := parse_int(_get(row, "allowstearing"))) is not None:
                tear_counts[at] += 1
                tear_seen += 1
                if at != 0:
                    tear_yes += 1
            raw_drop = _get(row, "dropped")
            if raw_drop is not None and raw_drop.strip() != "":
                drop_low = raw_drop.strip().lower()
                if drop_low in ("1", "true", "yes"):
                    dropped_seen += 1
                    dropped_yes += 1
                elif drop_low in ("0", "false", "no"):
                    dropped_seen += 1
                else:
                    di = parse_int(raw_drop)
                    if di is not None:
                        dropped_seen += 1
                        if di != 0:
                            dropped_yes += 1

            ft_cls = is_generated_frame_type(_get(row, "frametype"))
            if ft_cls is not None:
                frame_type_seen += 1
                if ft_cls:
                    gen_frames += 1

            ts = parse_finite_float(_get(row, "timeinseconds"))
            if ts is not None:
                t_min = ts if t_min is None else min(t_min, ts)
                t_max = ts if t_max is None else max(t_max, ts)

            row_vals: dict[str, float] = {}
            for bucket, hdr, mode in active_specs:
                val = parse_finite_float(
                    row.get(hdr),
                    positive_only=(mode == "pos"),
                    non_negative=(mode == "nonneg"),
                )
                if val is not None:
                    buckets[bucket].append(val)
                    row_vals[bucket] = val

            ud = parse_finite_float(_get(row, "msuntildisplayed"), positive_only=True)
            if ud is not None:
                until_disp.append(ud)
            rp = parse_finite_float(_get(row, "msrenderpresentlatency"), positive_only=True)
            if rp is not None:
                render_pres.append(rp)
            gl = parse_finite_float(_get(row, "msgpulatency"), positive_only=True)
            if gl is not None:
                gpu_lat.append(gl)

            if has_pso_count_col:
                row_disp_by_fidx.append(float(row_vals["disp_change"]) if "disp_change" in row_vals else math.nan)
                row_pres_by_fidx.append(float(row_vals["presents"]) if "presents" in row_vals else math.nan)
                pso_cnt_row = parse_int(_get(row, "psocompilecount"))
                pso_ms_row = (
                    parse_finite_float(_get(row, "mspsocompiletime"), non_negative=True)
                    if has_pso_time_col
                    else None
                )
                if pso_cnt_row is not None and pso_cnt_row > 0:
                    assert pso_count_total is not None
                    assert pso_events is not None
                    pso_count_total += pso_cnt_row
                    ev_ms = float(pso_ms_row) if (pso_ms_row is not None and pso_ms_row > 0.0) else 0.0
                    if pso_ms_total is not None and ev_ms > 0.0:
                        pso_ms_total += ev_ms
                    pso_events.append(
                        {
                            "frame_idx": frame_idx,
                            "time_s": float(ts) if ts is not None else 0.0,
                            "pso_count": int(pso_cnt_row),
                            "pso_ms": ev_ms,
                        }
                    )
                elif pso_ms_total is not None and pso_ms_row is not None and pso_ms_row > 0.0:
                    pso_ms_total += float(pso_ms_row)

            click_lat = parse_finite_float(_get(row, "msclicktophotonlatency"), positive_only=True)
            all_input_lat = parse_finite_float(_get(row, "msallinputtophotonlatency"), positive_only=True)
            pc_lat = parse_finite_float(_get(row, "mspclatency"), positive_only=True)
            inst_lat = parse_finite_float(_get(row, "instrumentedlatency"), positive_only=True)

            gpu_busy_v = row_vals.get("gpu_busy")
            gpu_wait_v = row_vals.get("gpu_wait")
            cpu_busy_v = row_vals.get("cpu_busy")
            cpu_wait_v = row_vals.get("cpu_wait")
            has_pipeline_row = any(x is not None for x in (gpu_busy_v, gpu_wait_v, cpu_busy_v, cpu_wait_v))

            if any(x is not None for x in (click_lat, all_input_lat, pc_lat, inst_lat)) or has_pipeline_row:
                entry: dict[str, Any] = {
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
                if has_pipeline_row:
                    entry["ms_between_presents"] = row_vals.get("presents")
                    entry["ms_between_display_change"] = row_vals.get("disp_change")
                    entry["ms_gpu_busy"] = gpu_busy_v
                    entry["ms_gpu_wait"] = gpu_wait_v
                    entry["ms_cpu_busy"] = cpu_busy_v
                    entry["ms_cpu_wait"] = cpu_wait_v
                latency_samples.append(entry)
    except csv.Error as exc:
        raise ValueError(f"Malformed PresentMon CSV '{filename}': {exc}") from exc

    if total_frames == 0 or (not buckets["presents"] and not buckets["disp_change"]):
        raise ValueError("PresentMon CSV contains no valid frame timing rows.")

    avg_pres, p99_pres, p999_pres = mean_p99_and_p999(buckets["presents"])
    avg_disp, p99_disp, p999_disp = mean_p99_and_p999(buckets["disp_change"])
    avg_gpu_clk = safe_mean(buckets["gpu_clock"])
    avg_cpu_clk = safe_mean(buckets["cpu_clock"])
    avg_vram = safe_mean(buckets["vram_bytes"])

    hw_telemetry = {
        "avg_gpu_power_w": safe_mean(buckets["gpu_power"]),
        "avg_gpu_load_pct": safe_mean(buckets["gpu_load"]),
        "avg_gpu_temp_c": safe_mean(buckets["gpu_temp"]),
        "avg_gpu_clock_mhz": round(avg_gpu_clk) if avg_gpu_clk is not None else None,
        "avg_vram_used_mb": (avg_vram / (1024.0 * 1024.0)) if avg_vram is not None else None,
        "avg_cpu_load_pct": safe_mean(buckets["cpu_load"]),
        "avg_cpu_clock_mhz": round(avg_cpu_clk) if avg_cpu_clk is not None else None,
        "avg_cpu_power_w": safe_mean(buckets["cpu_power"]),
        "avg_cpu_temp_c": safe_mean(buckets["cpu_temp"]),
    }

    duration_s = (t_max - t_min) if (t_min is not None and t_max is not None) else None
    pso_summary: dict[str, Any] | None = None
    if pso_events:
        pso_cls = classify_capture_pso_series(
            row_disp_by_fidx,
            row_pres_by_fidx,
            pso_events,
            capture_duration_s=duration_s,
            raw_total_count=pso_count_total,
            raw_total_ms=pso_ms_total,
            time_origin_s=t_min,
        )
        pso_summary = compact_pso_summary(pso_cls)

    frametime = {
        "app_exe": _mode(app_counts),
        "present_runtime": _mode(runtime_counts),
        "present_mode": _mode(mode_counts),
        "sync_interval": _mode(sync_counts),
        "allows_tearing": _mode(tear_counts),
        "allows_tearing_pct": (tear_yes / tear_seen * 100.0) if tear_seen > 0 else None,
        "dropped_pct": (dropped_yes / dropped_seen * 100.0) if dropped_seen > 0 else None,
        "duration_s": duration_s,
        "total_frames": total_frames,
        "generated_frame_pct": (gen_frames / frame_type_seen * 100.0) if frame_type_seen > 0 else None,
        "avg_ms_between_presents": avg_pres,
        "p99_ms_between_presents": p99_pres,
        "p999_ms_between_presents": p999_pres,
        "avg_ms_between_display_change": avg_disp,
        "p99_ms_between_display_change": p99_disp,
        "p999_ms_between_display_change": p999_disp,
        "avg_ms_until_displayed": safe_mean(until_disp),
        "avg_ms_render_present_latency": safe_mean(render_pres),
        "avg_ms_gpu_latency": safe_mean(gpu_lat),
        "avg_ms_gpu_busy": safe_mean(buckets["gpu_busy"]),
        "avg_ms_gpu_wait": safe_mean(buckets["gpu_wait"]),
        "avg_ms_cpu_busy": safe_mean(buckets["cpu_busy"]),
        "avg_ms_cpu_wait": safe_mean(buckets["cpu_wait"]),
        "avg_abs_animation_error_ms": aggregate_animation_error_ms(buckets["anim_err"]),
        "avg_flip_delay_ms": safe_mean(buckets["flip_delay"]),
        "pso_compile_count": pso_count_total,
        "total_pso_compile_ms": pso_ms_total,
    }

    return {
        "file_name": filename,
        "file_hash": file_hash,
        "hw_telemetry": hw_telemetry,
        "frametime": frametime,
        "present_mode_counts": dict(mode_counts),
        "frametime_series": {
            "frame_count": max(total_frames, len(buckets["presents"]), len(buckets["disp_change"])),
            "presents_ms": buckets["presents"],
            "display_ms": buckets["disp_change"],
        },
        "latency_samples": latency_samples,
        "pso_events": pso_events,
        "pso_summary": pso_summary,
    }


def extract_present_mode_counts_from_csv(content: bytes) -> dict[str, int]:
    """Fast scan of only the PresentMode column from PresentMon CSV bytes for MPO fallback ratios."""
    text = decode_text_bytes(content)
    reader = csv.reader(io.StringIO(text))
    try:
        headers = next(reader)
    except StopIteration:
        return {}
    pm_idx: int | None = None
    for idx, h in enumerate(headers):
        if str(h or "").strip().lower() == "presentmode":
            pm_idx = idx
            break
    if pm_idx is None:
        return {}
    counts: Counter[str] = Counter()
    for row in reader:
        if pm_idx < len(row):
            if pm_val := normalize_present_mode(row[pm_idx]):
                counts[pm_val] += 1
    return dict(counts)


def gate_presentmon_csv_by_start_timestamp(
    content: bytes,
    capture_start_qpc_s: float | None,
    *,
    rezero_time: bool = True,
    max_clock_delta_s: float = 3600.0,
) -> tuple[bytes, dict[str, Any]]:
    """Drop pre-trigger buffered PresentMon ETW frames predating `capture_start_qpc_s` and re-zero `TimeInSeconds`.

    Pure & unit-testable:
    - Keeps every row whose `TimeInSeconds >= capture_start_qpc_s` when the CSV timestamps
      are in the same QPC clock domain (`abs(t_max_csv - capture_start_qpc_s) <= max_clock_delta_s`).
    - Leaves synthetic/legacy CSVs whose timestamps are outside the QPC clock domain untouched
      for gating, while still optionally re-zeroing `TimeInSeconds` to start cleanly at `0.000000`.
    - Returns `(gated_csv_bytes, info_dict)`.
    """
    info: dict[str, Any] = {
        "gated": False,
        "dropped_pre_start": 0,
        "kept": 0,
        "rezeroed": False,
        "t0_qpc_s": None,
    }
    if not content:
        return content, info

    text = decode_text_bytes(content)
    if "\x00" in text:
        return content, info

    try:
        rows_all = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return content, info
    if not rows_all:
        return content, info

    headers = rows_all[0]
    ts_idx: int | None = None
    for idx, h in enumerate(headers):
        if str(h or "").strip().lower() == "timeinseconds":
            ts_idx = idx
            break
    if ts_idx is None:
        info["kept"] = max(0, len(rows_all) - 1)
        return content, info

    data_rows: list[tuple[list[str], float | None]] = []
    t_max_csv: float | None = None
    for row in rows_all[1:]:
        if not row or not any((c or "").strip() for c in row):
            continue
        ts_val = parse_finite_float(row[ts_idx]) if ts_idx < len(row) else None
        if ts_val is not None:
            t_max_csv = ts_val if t_max_csv is None else max(t_max_csv, ts_val)
        data_rows.append((row, ts_val))

    if not data_rows:
        return content, info

    gate_s: float | None = None
    if capture_start_qpc_s is not None:
        try:
            g_f = float(capture_start_qpc_s)
            if math.isfinite(g_f) and t_max_csv is not None and abs(t_max_csv - g_f) <= float(max_clock_delta_s):
                gate_s = g_f
        except (TypeError, ValueError):
            gate_s = None

    kept_rows: list[tuple[list[str], float | None]] = []
    dropped = 0
    if gate_s is not None:
        info["gated"] = True
        for row, ts_val in data_rows:
            if ts_val is not None and ts_val < gate_s:
                dropped += 1
                continue
            kept_rows.append((row, ts_val))
    else:
        kept_rows = data_rows

    info["dropped_pre_start"] = dropped
    info["kept"] = len(kept_rows)

    t0: float | None = None
    for _r, ts_val in kept_rows:
        if ts_val is not None:
            t0 = ts_val
            break
    info["t0_qpc_s"] = t0

    need_rezero = bool(rezero_time and t0 is not None and abs(t0) > 1e-9)
    if dropped == 0 and not need_rezero:
        return content, info

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for row, ts_val in kept_rows:
        out_row = list(row)
        if need_rezero and ts_val is not None and t0 is not None and ts_idx < len(out_row):
            out_row[ts_idx] = f"{max(0.0, ts_val - t0):.6f}"
        writer.writerow(out_row)

    info["rezeroed"] = bool(need_rezero and len(kept_rows) > 0)
    return buf.getvalue().encode("utf-8"), info
