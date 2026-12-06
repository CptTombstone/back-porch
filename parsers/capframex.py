from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _to_finite_array(values: Any, positive_only: bool = False) -> np.ndarray:
    if not values or not isinstance(values, (list, tuple)):
        return np.array([], dtype=float)
    cleaned: list[float] = []
    for v in values:
        if v is None or isinstance(v, bool):
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(f):
            continue
        if positive_only and f <= 0.0:
            continue
        cleaned.append(f)
    return np.asarray(cleaned, dtype=float)


def _safe_mean(values: Any, positive_only: bool = False) -> float | None:
    arr = _to_finite_array(values, positive_only=positive_only)
    return float(np.mean(arr)) if arr.size > 0 else None


def _safe_p99(values: Any, positive_only: bool = False) -> float | None:
    arr = _to_finite_array(values, positive_only=positive_only)
    return float(np.percentile(arr, 99)) if arr.size > 0 else None


def _find_sensor(
    sensor_sources: list[dict[str, Any]],
    *,
    sensor_type: str,
    exact_name: str | None = None,
    name_contains: str | None = None,
) -> list[Any] | None:
    collected: list[Any] = []
    for sensor_data in sensor_sources:
        if not isinstance(sensor_data, dict):
            continue
        for entry in sensor_data.values():
            if not isinstance(entry, dict):
                continue
            if entry.get("Type") != sensor_type:
                continue
            name = str(entry.get("Name") or "")
            matched = False
            if exact_name and name == exact_name:
                matched = True
            elif name_contains and name_contains.lower() in name.lower():
                matched = True
            if matched:
                vals = entry.get("Values")
                if isinstance(vals, list):
                    collected.extend(vals)
                break
    return collected if collected else None


def _is_valid_positive(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0.0


def parse_capframex_json(content: bytes, filename: str) -> dict[str, Any]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"CapFrameX file '{filename}' is not valid UTF-8 text.") from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"CapFrameX file '{filename}' is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("CapFrameX JSON root must be an object.")

    raw_runs = data.get("Runs")
    if not isinstance(raw_runs, list):
        raise ValueError("CapFrameX JSON contains no 'Runs' data.")
    runs = [r for r in raw_runs if isinstance(r, dict)]
    if not runs:
        raise ValueError("CapFrameX JSON contains no valid run entries.")

    info = data.get("Info") if isinstance(data.get("Info"), dict) else {}
    capture_hash = data.get("Hash") or hashlib.sha256(content).hexdigest()

    all_presents: list[Any] = []
    all_valid_disp_change: list[float] = []
    all_gpu_active: list[Any] = []
    all_pc_latency: list[Any] = []
    sensor_sources: list[dict[str, Any]] = []

    for run in runs:
        capture = run.get("CaptureData") if isinstance(run.get("CaptureData"), dict) else {}
        sensors = run.get("SensorData2") or run.get("SensorData") or {}
        if isinstance(sensors, dict):
            sensor_sources.append(sensors)

        presents = capture.get("MsBetweenPresents")
        if isinstance(presents, list):
            all_presents.extend(presents)

        gpu_active = capture.get("GpuActive")
        if isinstance(gpu_active, list):
            all_gpu_active.extend(gpu_active)

        pc_lat = capture.get("PcLatency")
        if isinstance(pc_lat, list):
            all_pc_latency.extend(pc_lat)

        # Filter out dropped frames for display change metrics
        disp_change = capture.get("MsBetweenDisplayChange")
        dropped = capture.get("Dropped")
        if isinstance(disp_change, list):
            if isinstance(dropped, list) and len(dropped) == len(disp_change):
                all_valid_disp_change.extend(
                    float(v) for v, d in zip(disp_change, dropped) if not d and _is_valid_positive(v)
                )
            else:
                all_valid_disp_change.extend(
                    float(v) for v in disp_change if _is_valid_positive(v)
                )

    avg_presents = _safe_mean(all_presents, positive_only=True)
    avg_disp_change = _safe_mean(all_valid_disp_change, positive_only=True)
    if avg_presents is None and avg_disp_change is None:
        raise ValueError("CapFrameX JSON contains no valid frame timing data.")

    gpu_clock = _safe_mean(_find_sensor(sensor_sources, sensor_type="Clock", exact_name="GPU Core"))
    cpu_clock = _safe_mean(_find_sensor(sensor_sources, sensor_type="Clock", exact_name="CPU Max"))
    gpu_power_limit = _safe_mean(
        _find_sensor(sensor_sources, sensor_type="Factor", exact_name="GPU Power Limit")
    )

    gpu_power = _safe_mean(
        _find_sensor(sensor_sources, sensor_type="Power", exact_name="GPU Power")
        or _find_sensor(sensor_sources, sensor_type="Power", name_contains="GPU Power")
        or _find_sensor(sensor_sources, sensor_type="Power", name_contains="GPU Total")
    )
    cpu_temp = _safe_mean(
        _find_sensor(sensor_sources, sensor_type="Temperature", name_contains="CPU Package")
        or _find_sensor(sensor_sources, sensor_type="Temperature", name_contains="Tctl")
    )

    metrics = {
        "file_name": filename,
        "capture_hash": capture_hash,
        "avg_gpu_active_ms": _safe_mean(all_gpu_active, positive_only=True),
        "avg_gpu_core_load_pct": _safe_mean(
            _find_sensor(sensor_sources, sensor_type="Load", exact_name="GPU Core")
        ),
        "avg_gpu_core_clock_mhz": round(gpu_clock) if gpu_clock is not None else None,
        "avg_gpu_power_limit_pct": (
            gpu_power_limit * 100.0 if gpu_power_limit is not None else None
        ),
        "avg_gpu_power_w": gpu_power,
        "avg_gpu_temp_c": _safe_mean(
            _find_sensor(sensor_sources, sensor_type="Temperature", exact_name="GPU Core")
        ),
        "avg_cpu_core_clock_mhz": round(cpu_clock) if cpu_clock is not None else None,
        "avg_cpu_core_max_load_pct": _safe_mean(
            _find_sensor(sensor_sources, sensor_type="Load", exact_name="CPU Max")
        ),
        "avg_cpu_total_load_pct": _safe_mean(
            _find_sensor(sensor_sources, sensor_type="Load", exact_name="CPU Total")
        ),
        "avg_cpu_power_w": _safe_mean(
            _find_sensor(sensor_sources, sensor_type="Power", exact_name="CPU Package")
        ),
        "avg_cpu_temp_c": cpu_temp,
        "avg_ms_between_presents": avg_presents,
        "p99_ms_between_presents": _safe_p99(all_presents, positive_only=True),
        "avg_ms_between_display_change": avg_disp_change,
        "p99_ms_between_display_change": _safe_p99(all_valid_disp_change, positive_only=True),
        "avg_pc_latency_ms": _safe_mean(all_pc_latency, positive_only=True),
    }

    preview_info = {
        "game_name": info.get("GameName"),
        "gpu": info.get("GPU"),
        "cpu": info.get("Processor"),
        "gpu_driver": info.get("GPUDriverVersion"),
        "resolution": info.get("ResolutionInfo"),
        "comment": info.get("Comment"),
        "creation_date": info.get("CreationDate"),
    }

    return {"metrics": metrics, "info": preview_info}


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python parsers/capframex.py <path_to_capframex.json>")
        sys.exit(1)

    path = Path(sys.argv[1])
    parsed = parse_capframex_json(path.read_bytes(), path.name)
    print("=== Capture Info ===")
    for k, v in parsed["info"].items():
        print(f"  {k}: {v}")
    print("\n=== Extracted Metrics ===")
    for k, v in parsed["metrics"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")
