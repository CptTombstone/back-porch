from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import zlib

import numpy as np


WAVEFORM_ENCODING = "delta_i16_zlib"

# Signal analysis thresholds (tuned for 12-bit OSLTT photodiode ADC & synthetic traces)
LOW_CONTRAST_MIN_ADC = 80.0
LOW_CONTRAST_MIN_SNR = 6.0
NO_SIGNAL_MIN_ADC = 15.0
NO_SIGNAL_MIN_SNR = 4.0
HOLD_WINDOW_MS = 0.6
COLLAPSE_WINDOW_MS = 1.5
SPIKE_MIN_DURATION_MS = 0.25
SHELF_MIN_DURATION_MS = 2.0
SHELF_LOW_NORM = 0.12
SHELF_HIGH_NORM = 0.65
SHELF_MAX_SPREAD = 0.14
STOCK_EARLY_MIN_MS = 3.0
STOCK_EARLY_RISE_FACTOR = 1.5


@dataclass(frozen=True)
class WaveformAnalysis:
    polarity: str  # "rising" | "falling" | "flat"
    baseline_adc: float
    plateau_adc: float
    baseline_mad: float
    contrast_adc: float
    adc_min: int
    adc_max: int
    t10_ms: float | None
    t50_ms: float | None
    t90_ms: float | None
    rise_time_ms: float | None
    flags: tuple[str, ...]
    stock_delta_ms: float | None = None
    shelf_duration_ms: float | None = None

    @property
    def flags_csv(self) -> str | None:
        return ",".join(self.flags) if self.flags else None


def encode_waveform(samples: Sequence[int] | np.ndarray) -> bytes:
    """Losslessly delta-encode int16 ADC samples (little-endian) and compress with zlib."""
    arr = np.asarray(samples, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("Waveform samples must be a 1-D sequence.")
    if arr.size == 0:
        return zlib.compress(b"", level=6)
    lo = int(arr.min())
    hi = int(arr.max())
    if lo < -32768 or hi > 32767:
        raise ValueError(f"Waveform ADC samples [{lo}, {hi}] exceed signed int16 range.")

    # Modular uint16 delta matches exact int16 differences for non-overflowing spans (e.g. 12-bit ADC)
    # while still round-tripping full [-32768, 32767] int16 swings bit-exactly without overflow.
    u16 = arr.astype(np.int16).view(np.uint16)
    diffs_u16 = np.empty_like(u16)
    diffs_u16[0] = u16[0]
    if u16.size > 1:
        diffs_u16[1:] = u16[1:] - u16[:-1]
    raw_le = diffs_u16.view(np.int16).astype("<i2", copy=False).tobytes()
    return zlib.compress(raw_le, level=6)


def decode_waveform(
    blob: bytes,
    sample_count: int,
    encoding: str = WAVEFORM_ENCODING,
) -> np.ndarray:
    """Decode a compressed waveform BLOB back into a writable 1-D int16 NumPy array."""
    if encoding != WAVEFORM_ENCODING:
        raise ValueError(f"Unsupported waveform encoding: {encoding!r}")
    if sample_count < 0:
        raise ValueError(f"Invalid negative sample_count: {sample_count}")

    raw = zlib.decompress(blob)
    if sample_count == 0:
        if raw:
            raise ValueError(f"Expected empty waveform payload for sample_count=0, got {len(raw)} bytes.")
        return np.empty(0, dtype=np.int16)

    expected_bytes = int(sample_count) * 2
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Decoded waveform byte length {len(raw)} does not match sample_count={sample_count} ({expected_bytes} bytes)."
        )

    diffs_u16 = np.frombuffer(raw, dtype="<i2").view(np.uint16)
    reconstructed = np.cumsum(diffs_u16, dtype=np.uint16).view(np.int16)
    return np.array(reconstructed, dtype=np.int16, copy=True)


def parse_waveform_flags(raw_flags: str | None) -> tuple[str, ...]:
    if not raw_flags:
        return ()
    return tuple(tok.strip() for tok in str(raw_flags).split(",") if tok.strip())


def _interpolated_crossing_idx(norm: np.ndarray, idx: int, threshold: float) -> float:
    if idx <= 0:
        return float(idx)
    y0 = float(norm[idx - 1])
    y1 = float(norm[idx])
    if y0 < threshold <= y1 and y1 > y0:
        frac = (threshold - y0) / (y1 - y0)
        return float(idx - 1) + max(0.0, min(1.0, frac))
    return float(idx)


def _find_sustained_crossing(
    norm: np.ndarray,
    threshold: float,
    start_idx: int,
    end_idx: int,
    hold_samples: int,
    *,
    dip_tol: float = 0.03,
    min_fraction: float = 0.85,
) -> int | None:
    """Return first index in [start_idx, end_idx) where `norm` crosses and sustains >= threshold."""
    n = int(norm.size)
    hi = min(end_idx, n - hold_samples + 1)
    if hi <= start_idx or hold_samples <= 0:
        return None

    low_bound = threshold - dip_tol
    above = norm >= threshold
    above_tol = norm >= low_bound

    # Prefix sum over above_tol gives O(1) fraction checks for every candidate crossing
    csum_tol = np.empty(n + 1, dtype=np.int64)
    csum_tol[0] = 0
    np.cumsum(above_tol, dtype=np.int64, out=csum_tol[1:])

    csum_exact = np.empty(n + 1, dtype=np.int64)
    csum_exact[0] = 0
    np.cumsum(above, dtype=np.int64, out=csum_exact[1:])

    min_tol_cnt = int(math.ceil(hold_samples * min_fraction))
    min_exact_cnt = max(1, int(math.ceil(hold_samples * 0.70)))

    cand = np.flatnonzero(above[start_idx:hi]) + start_idx
    for idx_np in cand:
        idx = int(idx_np)
        win_end = idx + hold_samples
        if int(csum_tol[win_end] - csum_tol[idx]) < min_tol_cnt:
            continue
        if int(csum_exact[win_end] - csum_exact[idx]) < min_exact_cnt:
            continue
        if float(norm[win_end - 1]) < low_bound:
            continue
        return idx
    return None


def _has_sustained_collapse_after(
    norm: np.ndarray,
    from_idx: int,
    collapse_samples: int,
    low_thresh: float = 0.20,
) -> int | None:
    """Return the index after a sustained collapse (< low_thresh) following from_idx, or None."""
    n = int(norm.size)
    if from_idx + collapse_samples >= n or collapse_samples <= 0:
        return None
    below = norm[from_idx:] < low_thresh
    if not np.any(below):
        return None
    csum = np.empty(below.size + 1, dtype=np.int64)
    csum[0] = 0
    np.cumsum(below, dtype=np.int64, out=csum[1:])
    needed = int(math.ceil(collapse_samples * 0.90))
    counts = csum[collapse_samples:] - csum[:-collapse_samples]
    hits = np.flatnonzero(counts >= needed)
    if hits.size == 0:
        return None
    return from_idx + int(hits[0]) + collapse_samples


def _find_transition_floor(
    norm: np.ndarray,
    idx90: int,
    hold_samples: int,
    floor_thresh: float,
) -> int:
    """Walk backwards from idx90 to find where the signal last exited a sustained baseline window."""
    if idx90 <= hold_samples:
        return 0
    below = norm[:idx90] <= floor_thresh
    csum = np.empty(below.size + 1, dtype=np.int64)
    csum[0] = 0
    np.cumsum(below, dtype=np.int64, out=csum[1:])
    needed = int(math.ceil(hold_samples * 0.85))
    counts = csum[hold_samples:] - csum[:-hold_samples]
    hits = np.flatnonzero(counts >= needed)
    if hits.size == 0:
        return 0
    # Return the last sample actually <= floor_thresh inside the final baseline window
    # so we never overshoot past a fast (<1 sample) OLED step edge.
    win_start = int(hits[-1])
    win_end = min(idx90, win_start + hold_samples)
    in_win = np.flatnonzero(below[win_start:win_end])
    return (win_start + int(in_win[-1])) if in_win.size else win_start


def _has_sustained_spike(
    pre: np.ndarray,
    spike_thresh: float,
    floor_thresh: float,
    min_spike_samples: int,
    rebound_hold_samples: int,
) -> bool:
    """Return True if `pre` has an excursion >= spike_thresh lasting >= min_spike_samples that rebounds to baseline."""
    n = int(pre.size)
    if n < min_spike_samples + rebound_hold_samples:
        return False
    above = pre >= spike_thresh
    if not np.any(above):
        return False
    csum = np.empty(n + 1, dtype=np.int64)
    csum[0] = 0
    np.cumsum(above, dtype=np.int64, out=csum[1:])
    hits = np.flatnonzero((csum[min_spike_samples:] - csum[:-min_spike_samples]) >= min_spike_samples)
    if hits.size == 0:
        return False
    first_end = int(hits[0]) + min_spike_samples
    rebound_seg = pre[first_end:]
    if rebound_seg.size < rebound_hold_samples:
        return False
    below = rebound_seg <= floor_thresh
    rcsum = np.empty(below.size + 1, dtype=np.int64)
    rcsum[0] = 0
    np.cumsum(below, dtype=np.int64, out=rcsum[1:])
    needed = int(math.ceil(rebound_hold_samples * 0.85))
    return bool(np.any((rcsum[rebound_hold_samples:] - rcsum[:-rebound_hold_samples]) >= needed))


def _detect_prestep_shelf(
    norm: np.ndarray,
    start_idx: int,
    idx85: int,
    sample_interval_us: float,
    *,
    min_duration_ms: float = SHELF_MIN_DURATION_MS,
) -> float | None:
    """Detect a Frame-Gen style intermediate partial-rise shelf (>= 2 ms stalled in ~12-65% before >=85%).

    Returns the shelf duration in ms if detected, else None.
    """
    if idx85 <= start_idx:
        return None
    min_samples = max(4, int(round((min_duration_ms * 1000.0) / sample_interval_us)))
    if (idx85 - start_idx) < min_samples:
        return None

    seg = norm[start_idx:idx85]
    in_band = (seg >= SHELF_LOW_NORM) & (seg <= SHELF_HIGH_NORM)
    if int(np.count_nonzero(in_band)) < min_samples:
        return None

    # Allow tiny 1-2 sample noise blips inside a shelf run by checking rolling density
    best_stall_samples = 0
    seg_n = int(seg.size)
    # Find contiguous (allowing <= 2 sample gaps) runs in band
    i = 0
    while i < seg_n:
        if not in_band[i]:
            i += 1
            continue
        j = i
        gap = 0
        last_in = i
        while j < seg_n:
            if in_band[j]:
                last_in = j
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
            j += 1
        run_len = last_in - i + 1
        if run_len >= min_samples:
            # Verify the signal actually stalls inside this band rather than smoothly ramping linearly
            sub = seg[i : last_in + 1]
            # Slide a window of size `min_samples` across `sub` to check flatness (p90 - p10)
            step = max(1, min_samples // 6)
            stalled_start: int | None = None
            stalled_end: int | None = None
            for w0 in range(0, sub.size - min_samples + 1, step):
                w = sub[w0 : w0 + min_samples]
                p10, p90 = np.percentile(w, [10, 90])
                net_delta = abs(float(np.median(w[-max(2, w.size // 5) :])) - float(np.median(w[: max(2, w.size // 5)])))
                if (float(p90 - p10) <= SHELF_MAX_SPREAD) and (net_delta <= 0.12):
                    if stalled_start is None:
                        stalled_start = w0
                    stalled_end = w0 + min_samples
            if stalled_start is not None and stalled_end is not None:
                best_stall_samples = max(best_stall_samples, stalled_end - stalled_start)
        i = last_in + 1

    if best_stall_samples >= min_samples:
        return (best_stall_samples * sample_interval_us) / 1000.0
    return None


def analyze_waveform(
    samples: Sequence[int] | np.ndarray,
    sample_interval_us: float,
    stock_latency_ms: float | None = None,
    *,
    click_time_ms: float = 0.0,
) -> WaveformAnalysis:
    """Analyze a raw OSLTT photodiode ADC waveform to extract t10/t50/t90 thresholds & diagnostic flags.

    Parameters
    ----------
    samples:
        1-D sequence of raw integer ADC counts.
    sample_interval_us:
        Microsecond interval between consecutive ADC samples.
    stock_latency_ms:
        Optional OSLTT stock total latency (ms) used to flag early stock triggers.
    click_time_ms:
        Optional pre-capture click latency offset (ms) added to t10/t50/t90 so they share
        the exact same E2E time origin as `stock_latency_ms`. Defaults to 0.0.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16 or not math.isfinite(sample_interval_us) or sample_interval_us <= 0.0:
        adc_min = int(arr.min()) if arr.size else 0
        adc_max = int(arr.max()) if arr.size else 0
        return WaveformAnalysis(
            polarity="flat",
            baseline_adc=float(np.median(arr)) if arr.size else 0.0,
            plateau_adc=float(np.median(arr)) if arr.size else 0.0,
            baseline_mad=0.0,
            contrast_adc=0.0,
            adc_min=adc_min,
            adc_max=adc_max,
            t10_ms=None,
            t50_ms=None,
            t90_ms=None,
            rise_time_ms=None,
            flags=("low_contrast", "no_transition"),
        )

    n = int(arr.size)
    adc_min = int(np.min(arr))
    adc_max = int(np.max(arr))

    # 1. Robust pre-transition baseline & MAD noise floor (~first 2.0 ms, bounded to [10, n//10])
    base_target = int(round(2000.0 / sample_interval_us))
    base_n = max(10, min(base_target, max(10, n // 10)))
    base_slice = arr[:base_n]
    baseline_adc = float(np.median(base_slice))
    baseline_mad = float(np.median(np.abs(base_slice - baseline_adc)))
    sigma_noise = max(1.0, 1.4826 * baseline_mad)

    # 2. Steady-state plateau from post-transition tail (~last 15 ms, bounded to [12, n//5])
    tail_target = int(round(15000.0 / sample_interval_us))
    tail_n = max(12, min(tail_target, max(12, n // 5)))
    tail_med = float(np.median(arr[n - tail_n :]))
    tail_diff = tail_med - baseline_adc

    is_pulse = False
    plateau_adc = tail_med
    pulse_win = max(6, int(round(5000.0 / sample_interval_us)))
    if n > base_n + pulse_win + 4:
        csum_a = np.empty(n + 1, dtype=np.float64)
        csum_a[0] = 0.0
        np.cumsum(arr, out=csum_a[1:])
        rmean = (csum_a[pulse_win:] - csum_a[:-pulse_win]) / float(pulse_win)
        dev = rmean - baseline_adc
        if abs(tail_diff) < max(30.0, 5.0 * sigma_noise):
            # Tail returned near baseline: check for a genuine sustained pulse (>= 5 ms)
            best_i = int(np.argmax(np.abs(dev)))
            if abs(float(dev[best_i])) >= max(LOW_CONTRAST_MIN_ADC, 8.0 * sigma_noise):
                plateau_adc = float(np.median(arr[best_i : best_i + pulse_win]))
                is_pulse = True
        else:
            # Handle OLED Auto Brightness Limiter (ABL) droop: if the sustained (>= 5 ms)
            # same-polarity post-transition level is >25% stronger than the late tail, anchor
            # plateau to that sustained peak rather than the ABL-dimmed tail.
            same_pol = dev if tail_diff > 0.0 else -dev
            best_i = int(np.argmax(same_pol))
            if float(same_pol[best_i]) > abs(tail_diff) * 1.25:
                plateau_adc = float(np.median(arr[best_i : best_i + pulse_win]))

    span = plateau_adc - baseline_adc
    contrast_adc = abs(span)
    snr = contrast_adc / sigma_noise

    flags: list[str] = []
    if contrast_adc < LOW_CONTRAST_MIN_ADC or snr < LOW_CONTRAST_MIN_SNR:
        flags.append("low_contrast")

    if contrast_adc < NO_SIGNAL_MIN_ADC or snr < NO_SIGNAL_MIN_SNR:
        flags.append("no_transition")
        return WaveformAnalysis(
            polarity="flat",
            baseline_adc=round(baseline_adc, 3),
            plateau_adc=round(plateau_adc, 3),
            baseline_mad=round(baseline_mad, 3),
            contrast_adc=round(contrast_adc, 3),
            adc_min=adc_min,
            adc_max=adc_max,
            t10_ms=None,
            t50_ms=None,
            t90_ms=None,
            rise_time_ms=None,
            flags=tuple(flags),
        )

    polarity = "rising" if span > 0.0 else "falling"
    norm = (arr - baseline_adc) / span
    sigma_norm = sigma_noise / contrast_adc

    hold_samples = max(2, int(round((HOLD_WINDOW_MS * 1000.0) / sample_interval_us)))
    collapse_samples = max(hold_samples, int(round((COLLAPSE_WINDOW_MS * 1000.0) / sample_interval_us)))

    # 3. Locate the sustained 90% crossing belonging to the true plateau (skipping earlier spike+collapse)
    search_start = 1
    idx90: int | None = None
    while search_start < n - hold_samples:
        cand90 = _find_sustained_crossing(norm, 0.90, search_start, n, hold_samples)
        if cand90 is None:
            break
        if not is_pulse:
            after_collapse = _has_sustained_collapse_after(norm, cand90 + hold_samples, collapse_samples)
            if after_collapse is not None:
                search_start = after_collapse
                continue
        idx90 = cand90
        break

    if idx90 is None:
        flags.append("no_transition")
        return WaveformAnalysis(
            polarity=polarity,
            baseline_adc=round(baseline_adc, 3),
            plateau_adc=round(plateau_adc, 3),
            baseline_mad=round(baseline_mad, 3),
            contrast_adc=round(contrast_adc, 3),
            adc_min=adc_min,
            adc_max=adc_max,
            t10_ms=None,
            t50_ms=None,
            t90_ms=None,
            rise_time_ms=None,
            flags=tuple(flags),
        )

    # 4. Anchor transition floor by scanning backwards from idx90 to last sustained baseline segment
    floor_thresh = min(0.09, max(0.05, 3.0 * sigma_norm))
    trans_floor_idx = _find_transition_floor(norm, idx90, hold_samples, floor_thresh)

    # 5. Detect earlier spike_rebound before the true transition floor
    # Require >= SPIKE_MIN_DURATION_MS so periodic ~0.08 ms OLED refresh dips do not false-trigger.
    min_spike_samples = max(2, int(round((SPIKE_MIN_DURATION_MS * 1000.0) / sample_interval_us)))
    if trans_floor_idx > hold_samples:
        pre = norm[:trans_floor_idx]
        spike_thresh = max(0.15, 5.0 * sigma_norm)
        if _has_sustained_spike(pre, spike_thresh, floor_thresh, min_spike_samples, hold_samples):
            flags.append("spike_rebound")

    # 6. Compute linear-interpolated t10, t50, t90 within [trans_floor_idx, idx90]
    idx10 = _find_sustained_crossing(norm, 0.10, trans_floor_idx, idx90 + hold_samples, hold_samples)
    if idx10 is None:
        # Fallback: first crossing >= 0.10 inside transition window
        sub10 = np.flatnonzero(norm[trans_floor_idx : idx90 + 1] >= 0.10)
        idx10 = (trans_floor_idx + int(sub10[0])) if sub10.size else trans_floor_idx

    idx50 = _find_sustained_crossing(norm, 0.50, idx10, idx90 + hold_samples, hold_samples)
    if idx50 is None:
        sub50 = np.flatnonzero(norm[idx10 : idx90 + 1] >= 0.50)
        idx50 = (idx10 + int(sub50[0])) if sub50.size else idx90

    t10_ms = click_time_ms + (_interpolated_crossing_idx(norm, idx10, 0.10) * sample_interval_us) / 1000.0
    t50_ms = max(t10_ms, click_time_ms + (_interpolated_crossing_idx(norm, idx50, 0.50) * sample_interval_us) / 1000.0)
    t90_ms = max(t50_ms, click_time_ms + (_interpolated_crossing_idx(norm, idx90, 0.90) * sample_interval_us) / 1000.0)
    rise_time_ms = max(0.0, t90_ms - t10_ms)

    # 7. Detect prestep_shelf (Frame Gen blended-frame staircase) before arrival at >= 85%
    idx85 = _find_sustained_crossing(norm, 0.85, idx10, idx90 + hold_samples, hold_samples)
    if idx85 is None:
        idx85 = idx90
    shelf_dur_ms = _detect_prestep_shelf(norm, trans_floor_idx, idx85, sample_interval_us)
    if shelf_dur_ms is not None:
        flags.append("prestep_shelf")

    # 8. Optional stock_early_trigger diagnostic when stock_latency_ms is provided
    stock_delta_ms: float | None = None
    if stock_latency_ms is not None and math.isfinite(float(stock_latency_ms)):
        stock_delta_ms = t50_ms - float(stock_latency_ms)
        if shelf_dur_ms is not None:
            # When a prestep shelf exists, rise_time_ms includes the shelf itself, so compare
            # against the main final step's estimated rise time (2 * (t90 - t50))
            eff_rise_ms = max(0.0, 2.0 * (t90_ms - t50_ms))
        else:
            eff_rise_ms = rise_time_ms
        early_margin = max(STOCK_EARLY_MIN_MS, STOCK_EARLY_RISE_FACTOR * eff_rise_ms)
        if stock_delta_ms > early_margin:
            flags.append("stock_early_trigger")

    return WaveformAnalysis(
        polarity=polarity,
        baseline_adc=round(baseline_adc, 3),
        plateau_adc=round(plateau_adc, 3),
        baseline_mad=round(baseline_mad, 3),
        contrast_adc=round(contrast_adc, 3),
        adc_min=adc_min,
        adc_max=adc_max,
        t10_ms=round(t10_ms, 3),
        t50_ms=round(t50_ms, 3),
        t90_ms=round(t90_ms, 3),
        rise_time_ms=round(rise_time_ms, 3),
        flags=tuple(flags),
        stock_delta_ms=round(stock_delta_ms, 3) if stock_delta_ms is not None else None,
        shelf_duration_ms=round(shelf_dur_ms, 3) if shelf_dur_ms is not None else None,
    )


def normalize_waveform(
    samples: np.ndarray,
    baseline_adc: float | None,
    plateau_adc: float | None,
) -> np.ndarray:
    """Normalize raw ADC samples to percentage scale [0..100] (unclipped) using baseline & plateau."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return arr
    if baseline_adc is None or plateau_adc is None:
        return np.zeros_like(arr)
    span = float(plateau_adc) - float(baseline_adc)
    if abs(span) < 1e-6:
        return np.zeros_like(arr)
    return ((arr - float(baseline_adc)) / span) * 100.0


def downsample_trace_minmax(
    samples: np.ndarray,
    sample_interval_us: float,
    *,
    click_time_ms: float = 0.0,
    max_points: int = 450,
    time_window_ms: tuple[float, float] | None = None,
) -> list[list[float]]:
    """Downsample a 1-D trace to <= max_points [t_ms, value] pairs via min-max bucketing.

    Preserves narrow spikes and sharp transition edges that uniform striding would drop.
    """
    arr = np.asarray(samples, dtype=np.float64)
    n = int(arr.size)
    if n == 0 or sample_interval_us <= 0.0:
        return []

    dt_ms = float(sample_interval_us) / 1000.0
    if time_window_ms is not None:
        t_lo, t_hi = float(time_window_ms[0]), float(time_window_ms[1])
        i0 = max(0, int(math.floor((t_lo - click_time_ms) / dt_ms)))
        i1 = min(n, int(math.ceil((t_hi - click_time_ms) / dt_ms)) + 1)
        if i1 <= i0:
            i0, i1 = 0, n
    else:
        i0, i1 = 0, n

    seg = arr[i0:i1]
    m = int(seg.size)
    if m <= max_points:
        return [
            [round(click_time_ms + (i0 + idx) * dt_ms, 3), round(float(val), 2)]
            for idx, val in enumerate(seg)
        ]

    n_buckets = max(1, max_points // 2)
    edges = np.linspace(0, m, n_buckets + 1, dtype=np.int64)
    pts: list[list[float]] = []
    for b in range(n_buckets):
        a = int(edges[b])
        c = int(edges[b + 1])
        if c <= a:
            continue
        chunk = seg[a:c]
        i_min = a + int(np.argmin(chunk))
        i_max = a + int(np.argmax(chunk))
        if i_min == i_max:
            pts.append([round(click_time_ms + (i0 + i_min) * dt_ms, 3), round(float(seg[i_min]), 2)])
        elif i_min < i_max:
            pts.append([round(click_time_ms + (i0 + i_min) * dt_ms, 3), round(float(seg[i_min]), 2)])
            pts.append([round(click_time_ms + (i0 + i_max) * dt_ms, 3), round(float(seg[i_max]), 2)])
        else:
            pts.append([round(click_time_ms + (i0 + i_max) * dt_ms, 3), round(float(seg[i_max]), 2)])
            pts.append([round(click_time_ms + (i0 + i_min) * dt_ms, 3), round(float(seg[i_min]), 2)])
    return pts
