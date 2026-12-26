from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import numpy as np


_MA_PERIOD = 10
_BASELINE_WINDOW = 50


@dataclass
class RawOslttShot:
    click_time_us: int
    time_taken_us: int
    sample_count: int
    samples: list[int]
    result_type: str = "LIGHT"  # 'LIGHT' | 'AUDIO'
    frame_time_ms: float = 0.0


@dataclass
class ProcessedOslttShot:
    shot_number: int
    click_time_ms: float
    processing_latency_ms: float
    display_latency_ms: float
    total_system_input_lag_ms: float
    transition_type: str  # 'PULSE' | 'RISING' | 'FALLING' | 'NONE'
    trans_start_idx: int
    valid: bool
    raw_samples: list[int] | None = None
    sample_interval_us: float | None = None


def parse_res_line(line: str, frame_time_ms: float = 0.0) -> RawOslttShot | None:
    """Parse a raw serial line emitted by OSLTT firmware: 'RES:<click_us>,<time_us>,<count>,<s0>,<s1>,...'."""
    if "RES:" not in line:
        return None
    result_type = "AUDIO" if "AUDIO" in line.upper() else "LIGHT"
    payload = line.split("RES:", 1)[1].strip()
    tokens = [tok.strip() for tok in payload.split(",") if tok.strip()]
    if len(tokens) < 64:
        return None

    try:
        click_us = int(tokens[0])
        time_taken_us = int(tokens[1])
        sample_count = int(tokens[2])
        int(tokens[3])
    except ValueError:
        return None
    if click_us < 0 or sample_count <= 0 or time_taken_us <= 0:
        return None

    # Matches OSLTT 2.0 Main.cs line 751: intValues.Skip(4)
    samples: list[int] = []
    for tok in tokens[4:]:
        try:
            samples.append(int(tok))
        except ValueError:
            continue
    if len(samples) < 60:
        return None

    return RawOslttShot(
        click_time_us=click_us,
        time_taken_us=time_taken_us,
        sample_count=sample_count,
        samples=samples,
        result_type=result_type,
        frame_time_ms=frame_time_ms,
    )


def _moving_average_osltt(samples: np.ndarray, period: int = _MA_PERIOD) -> np.ndarray:
    """Exact port of OSLTT 2.0 ProcessData.cs circular moving average (integer floor division per sample)."""
    divided = (samples // period).astype(np.int64)
    csum = np.cumsum(divided, dtype=np.int64)
    # At index a >= period, circular buffer holds divided[a-period+1 .. a]
    window_sums = csum[period:] - csum[:-period]
    return window_sums


def process_raw_shot(raw: RawOslttShot, shot_number: int) -> ProcessedOslttShot:
    """Process one raw OSLTT ADC capture into latency metrics (exact port of ProcessData.cs)."""
    arr = np.asarray(raw.samples, dtype=np.int64)
    if arr.size < _MA_PERIOD + _BASELINE_WINDOW + 160:
        return ProcessedOslttShot(shot_number, 0.0, 0.0, 0.0, 0.0, "NONE", 0, False)

    sample_time_us = float(raw.time_taken_us) / float(raw.sample_count)
    samples = _moving_average_osltt(arr, _MA_PERIOD)
    n = int(samples.size)
    if n < _BASELINE_WINDOW + 160:
        return ProcessedOslttShot(shot_number, 0.0, 0.0, 0.0, 0.0, "NONE", 0, False)

    start_slice = samples[:_BASELINE_WINDOW]
    start_min = int(start_slice.min())
    start_max = int(start_slice.max())
    # C# checks l = n-1 down to n-49 (and initializes with samples[n-10])
    end_slice = samples[max(0, n - _BASELINE_WINDOW + 1) :]
    end_max = int(end_slice.max())
    overall_max = int(samples.max())

    trans_start = 0
    transition_type = "NONE"

    # Branch 1: Pulse transition (>20% above both start and end baselines)
    if overall_max > (start_max * 1.2) and overall_max > (end_max * 1.2):
        transition_type = "PULSE"
        limit_fast = n - 157
        limit_slow = n - 357
        for j in range(max(0, limit_fast)):
            sj = int(samples[j])
            if sj > (start_max * 1.2):
                fast_ok = (
                    (samples[j + 50] > sj * 1.5 or samples[j + 56] > sj * 1.5)
                    and (samples[j + 100] > sj * 1.5 or samples[j + 106] > sj * 1.5)
                    and (samples[j + 125] > sj * 2.0 or samples[j + 131] > sj * 2.0)
                    and (samples[j + 150] > sj * 2.0 or samples[j + 156] > sj * 2.0)
                )
                if fast_ok:
                    trans_start = j
                    break
                if j < limit_slow:
                    slow_ok = (
                        (samples[j + 250] > sj * 1.5 or samples[j + 256] > sj * 1.5)
                        and (samples[j + 300] > sj * 1.5 or samples[j + 306] > sj * 1.5)
                        and (samples[j + 325] > sj * 1.75 or samples[j + 331] > sj * 1.75)
                        and (samples[j + 350] > sj * 2.0 or samples[j + 356] > sj * 2.0)
                    )
                    if slow_ok:
                        trans_start = j
                        break
                if sj > start_max:
                    start_max = sj

    # Branch 2: Rising transition
    elif start_max < end_max or raw.result_type == "AUDIO":
        transition_type = "RISING"
        limit = n - 157
        for j in range(max(0, limit)):
            sj = int(samples[j])
            if sj > start_max:
                if (
                    (samples[j + 50] > sj + 50 or samples[j + 56] > sj + 50)
                    and (samples[j + 100] > sj + 100 or samples[j + 106] > sj + 100)
                    and (samples[j + 125] > sj + 100 or samples[j + 131] > sj + 100)
                    and (samples[j + 150] > sj + 100 or samples[j + 156] > sj + 100)
                ):
                    trans_start = j
                    break
                if sj > start_max:
                    start_max = sj

    # Branch 3: Falling transition
    else:
        transition_type = "FALLING"
        limit = n - 157
        for j in range(max(0, limit)):
            sj = int(samples[j])
            if sj < (start_min * 0.98):
                if (
                    (samples[j + 50] < sj - 50 or samples[j + 56] < sj - 50)
                    and (samples[j + 100] < sj - 100 or samples[j + 106] < sj - 100)
                    and (samples[j + 125] < sj - 100 or samples[j + 131] < sj - 100)
                    and (samples[j + 150] < sj - 100 or samples[j + 156] < sj - 100)
                ):
                    trans_start = j
                    break
                if sj < start_min:
                    start_min = sj

    if trans_start <= 0:
        return ProcessedOslttShot(shot_number, 0.0, 0.0, 0.0, 0.0, "NONE", 0, False)

    trans_idx = trans_start + _MA_PERIOD
    click_ms = round(float(raw.click_time_us) / 1000.0, 3)
    trans_ms = round((trans_idx * sample_time_us) / 1000.0, 3)
    total_ms = round((float(raw.click_time_us) + trans_idx * sample_time_us) / 1000.0, 3)
    proc_raw = float(raw.frame_time_ms)
    if not (
        np.isfinite(click_ms)
        and np.isfinite(trans_ms)
        and np.isfinite(total_ms)
        and np.isfinite(proc_raw)
    ):
        return ProcessedOslttShot(shot_number, 0.0, 0.0, 0.0, 0.0, "NONE", 0, False)
    proc_ms = round(proc_raw, 3)
    disp_ms = round(trans_ms - proc_ms, 3)

    if not (total_ms > 0.0 and disp_ms > 0.0 and click_ms != total_ms):
        return ProcessedOslttShot(shot_number, 0.0, 0.0, 0.0, 0.0, "NONE", 0, False)

    return ProcessedOslttShot(
        shot_number=shot_number,
        click_time_ms=click_ms,
        processing_latency_ms=proc_ms,
        display_latency_ms=disp_ms,
        total_system_input_lag_ms=total_ms,
        transition_type=transition_type,
        trans_start_idx=trans_idx,
        valid=True,
        raw_samples=list(raw.samples),
        sample_interval_us=sample_time_us,
    )


def compute_capture_hash(shots: list[ProcessedOslttShot], run_stamp: str) -> str:
    payload = {
        "run_stamp": run_stamp,
        "shots": [
            (
                s.shot_number,
                s.click_time_ms,
                s.processing_latency_ms,
                s.display_latency_ms,
                s.total_system_input_lag_ms,
            )
            for s in shots
        ],
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def format_processed_csv(shots: list[ProcessedOslttShot]) -> str:
    """Format processed shots in exact OSLTT 2.0 *-PROCESSED-OSLTT.csv layout for optional backup."""
    lines = ["Shot Number,Click Time (ms),Processing Latency (ms),Display Latency(ms),Total System Input Lag (ms)"]
    valid_shots = [s for s in shots if s.valid]
    for s in valid_shots:
        lines.append(
            f"{s.shot_number},{s.click_time_ms},{s.processing_latency_ms},"
            f"{s.display_latency_ms},{s.total_system_input_lag_ms}"
        )
    if valid_shots:
        for name, fn in (("AVERAGE", np.mean), ("MINIMUM", np.min), ("MAXIMUM", np.max)):
            c = round(float(fn([s.click_time_ms for s in valid_shots])), 3)
            p = round(float(fn([s.processing_latency_ms for s in valid_shots])), 3)
            d = round(float(fn([s.display_latency_ms for s in valid_shots])), 3)
            t = round(float(fn([s.total_system_input_lag_ms for s in valid_shots])), 3)
            lines.append(f"{name},{c},{p},{d},{t}")
    return "\n".join(lines) + "\n"
