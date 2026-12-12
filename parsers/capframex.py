from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _to_finite_float(val: Any, positive_only: bool = False) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or (positive_only and f <= 0.0):
        return None
    return f


def _to_finite_array(values: Any, positive_only: bool = False) -> np.ndarray:
    if not values or not isinstance(values, (list, tuple)):
        return np.array([], dtype=float)
    cleaned = [f for v in values if (f := _to_finite_float(v, positive_only=positive_only)) is not None]
    return np.asarray(cleaned, dtype=float)


def _mean_and_p99(values: Any, positive_only: bool = False) -> tuple[float | None, float | None]:
    arr = _to_finite_array(values, positive_only=positive_only)
    if arr.size == 0:
        return None, None
    return float(np.mean(arr)), float(np.percentile(arr, 99))


def _safe_mean(values: Any, positive_only: bool = False) -> float | None:
    arr = _to_finite_array(values, positive_only=positive_only)
    return float(np.mean(arr)) if arr.size > 0 else None


def _find_sensor(
    sensor_sources: list[dict[str, Any]],
    *,
    sensor_type: str,
    exact_name: str | None = None,
    name_contains: str | None = None,
) -> list[Any] | None:
    needle = name_contains.lower() if name_contains else None
    collected: list[Any] = []
    for sensor_data in sensor_sources:
        if not isinstance(sensor_data, dict):
            continue
        for entry in sensor_data.values():
            if not isinstance(entry, dict) or entry.get("Type") != sensor_type:
                continue
            name = str(entry.get("Name") or "")
            if (exact_name and name == exact_name) or (needle and needle in name.lower()):
                vals = entry.get("Values")
                if isinstance(vals, list):
                    collected.extend(vals)
                break
    return collected or None


def _sensor_mean(
    sensor_sources: list[dict[str, Any]],
    sensor_type: str,
    *matchers: tuple[str, str],
) -> float | None:
    """Return mean of the first matching sensor across (match_kind, pattern) fallbacks."""
    for kind, pattern in matchers:
        vals = (
            _find_sensor(sensor_sources, sensor_type=sensor_type, exact_name=pattern)
            if kind == "exact"
            else _find_sensor(sensor_sources, sensor_type=sensor_type, name_contains=pattern)
        )
        if vals:
            return _safe_mean(vals)
    return None


def parse_capframex_json(content: bytes, filename: str) -> dict[str, Any]:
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

        for key, bucket in (
            ("MsBetweenPresents", all_presents),
            ("GpuActive", all_gpu_active),
            ("PcLatency", all_pc_latency),
        ):
            vals = capture.get(key)
            if isinstance(vals, list):
                bucket.extend(vals)

        disp_change = capture.get("MsBetweenDisplayChange")
        dropped = capture.get("Dropped")
        if isinstance(disp_change, list):
            if isinstance(dropped, list) and len(dropped) == len(disp_change):
                pairs = (v for v, d in zip(disp_change, dropped) if not d)
            else:
                pairs = iter(disp_change)
            all_valid_disp_change.extend(
                f for v in pairs if (f := _to_finite_float(v, positive_only=True)) is not None
            )

    avg_presents, p99_presents = _mean_and_p99(all_presents, positive_only=True)
    avg_disp_change, p99_disp_change = _mean_and_p99(all_valid_disp_change, positive_only=True)
    if avg_presents is None and avg_disp_change is None:
        raise ValueError("CapFrameX JSON contains no valid frame timing data.")

    gpu_clock = _sensor_mean(sensor_sources, "Clock", ("exact", "GPU Core"))
    cpu_clock = _sensor_mean(sensor_sources, "Clock", ("exact", "CPU Max"))
    gpu_power_limit = _sensor_mean(sensor_sources, "Factor", ("exact", "GPU Power Limit"))

    metrics = {
        "file_name": filename,
        "capture_hash": capture_hash,
        "avg_gpu_active_ms": _safe_mean(all_gpu_active, positive_only=True),
        "avg_gpu_core_load_pct": _sensor_mean(sensor_sources, "Load", ("exact", "GPU Core")),
        "avg_gpu_core_clock_mhz": round(gpu_clock) if gpu_clock is not None else None,
        "avg_gpu_power_limit_pct": gpu_power_limit * 100.0 if gpu_power_limit is not None else None,
        "avg_gpu_power_w": _sensor_mean(
            sensor_sources, "Power", ("exact", "GPU Power"), ("contains", "GPU Power"), ("contains", "GPU Total")
        ),
        "avg_gpu_temp_c": _sensor_mean(sensor_sources, "Temperature", ("exact", "GPU Core")),
        "avg_cpu_core_clock_mhz": round(cpu_clock) if cpu_clock is not None else None,
        "avg_cpu_core_max_load_pct": _sensor_mean(sensor_sources, "Load", ("exact", "CPU Max")),
        "avg_cpu_total_load_pct": _sensor_mean(sensor_sources, "Load", ("exact", "CPU Total")),
        "avg_cpu_power_w": _sensor_mean(sensor_sources, "Power", ("exact", "CPU Package")),
        "avg_cpu_temp_c": _sensor_mean(
            sensor_sources, "Temperature", ("contains", "CPU Package"), ("contains", "Tctl")
        ),
        "avg_ms_between_presents": avg_presents,
        "p99_ms_between_presents": p99_presents,
        "avg_ms_between_display_change": avg_disp_change,
        "p99_ms_between_display_change": p99_disp_change,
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
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
