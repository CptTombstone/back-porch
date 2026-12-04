import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _safe_mean(values: list[float] | None, positive_only: bool = False) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    if positive_only:
        arr = arr[arr > 0]
    return float(np.mean(arr)) if arr.size > 0 else None


def _safe_p99(values: list[float] | None, positive_only: bool = False) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    if positive_only:
        arr = arr[arr > 0]
    return float(np.percentile(arr, 99)) if arr.size > 0 else None


def _find_sensor(
    sensor_data: dict[str, Any],
    *,
    sensor_type: str,
    exact_name: str | None = None,
    name_contains: str | None = None,
) -> list[float] | None:
    for entry in sensor_data.values():
        if not isinstance(entry, dict):
            continue
        if entry.get("Type") != sensor_type:
            continue
        name = entry.get("Name", "")
        if exact_name and name == exact_name:
            return entry.get("Values")
        if name_contains and name_contains.lower() in name.lower():
            return entry.get("Values")
    return None


def parse_capframex_json(content: bytes, filename: str) -> dict[str, Any]:
    data = json.loads(content.decode("utf-8-sig"))
    runs = data.get("Runs") or []
    if not runs:
        raise ValueError("CapFrameX JSON contains no 'Runs' data.")

    run = runs[0]
    capture = run.get("CaptureData") or {}
    sensors = run.get("SensorData2") or {}
    info = data.get("Info") or {}

    capture_hash = data.get("Hash") or hashlib.sha256(content).hexdigest()

    # Filter out dropped frames for display change metrics
    disp_change = capture.get("MsBetweenDisplayChange") or []
    dropped = capture.get("Dropped") or []
    if dropped and len(dropped) == len(disp_change):
        valid_disp_change = [v for v, d in zip(disp_change, dropped) if not d and v > 0]
    else:
        valid_disp_change = [v for v in disp_change if v > 0]

    gpu_clock = _safe_mean(_find_sensor(sensors, sensor_type="Clock", exact_name="GPU Core"))
    cpu_clock = _safe_mean(_find_sensor(sensors, sensor_type="Clock", exact_name="CPU Max"))
    gpu_power_limit = _safe_mean(
        _find_sensor(sensors, sensor_type="Factor", exact_name="GPU Power Limit")
    )

    metrics = {
        "file_name": filename,
        "capture_hash": capture_hash,
        "avg_gpu_active_ms": _safe_mean(capture.get("GpuActive"), positive_only=True),
        "avg_gpu_core_load_pct": _safe_mean(
            _find_sensor(sensors, sensor_type="Load", exact_name="GPU Core")
        ),
        "avg_gpu_core_clock_mhz": round(gpu_clock) if gpu_clock is not None else None,
        "avg_gpu_power_limit_pct": (
            gpu_power_limit * 100.0 if gpu_power_limit is not None else None
        ),
        "avg_gpu_power_w": _safe_mean(
            _find_sensor(sensors, sensor_type="Power", exact_name="GPU Power")
        ),
        "avg_gpu_temp_c": _safe_mean(
            _find_sensor(sensors, sensor_type="Temperature", exact_name="GPU Core")
        ),
        "avg_cpu_core_clock_mhz": round(cpu_clock) if cpu_clock is not None else None,
        "avg_cpu_core_max_load_pct": _safe_mean(
            _find_sensor(sensors, sensor_type="Load", exact_name="CPU Max")
        ),
        "avg_cpu_total_load_pct": _safe_mean(
            _find_sensor(sensors, sensor_type="Load", exact_name="CPU Total")
        ),
        "avg_cpu_power_w": _safe_mean(
            _find_sensor(sensors, sensor_type="Power", exact_name="CPU Package")
        ),
        "avg_cpu_temp_c": _safe_mean(
            _find_sensor(sensors, sensor_type="Temperature", name_contains="CPU Package")
        ),
        "avg_ms_between_presents": _safe_mean(
            capture.get("MsBetweenPresents"), positive_only=True
        ),
        "p99_ms_between_presents": _safe_p99(
            capture.get("MsBetweenPresents"), positive_only=True
        ),
        "avg_ms_between_display_change": _safe_mean(valid_disp_change, positive_only=True),
        "p99_ms_between_display_change": _safe_p99(valid_disp_change, positive_only=True),
        "avg_pc_latency_ms": _safe_mean(capture.get("PcLatency"), positive_only=True),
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