from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import zlib

import numpy as np
from scipy.ndimage import median_filter


WAVEFORM_ENCODING = "delta_i16_zlib"

# Signal analysis thresholds (tuned for 12/14-bit OSLTT photodiode ADC & synthetic traces)
LOW_CONTRAST_MIN_ADC = 80.0
LOW_CONTRAST_MIN_SNR = 6.0
NO_SIGNAL_MIN_ADC = 15.0
NO_SIGNAL_MIN_SNR = 4.0
HOLD_WINDOW_MS = 0.6
END_HOLD_WINDOW_MS = 0.5
COLLAPSE_WINDOW_MS = 1.5
SPIKE_MIN_DURATION_MS = 0.25
STEP_MIN_DURATION_MS = 1.5
STEP_LOW_NORM = 0.12
STEP_HIGH_NORM = 0.88
STEP_LEVEL_TOL = 0.055
STEP_MIN_SEPARATION = 0.06
STEP_MAX_DRIFT = 0.045
STEP_MAX_SPREAD = 0.085

_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")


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
    t_centroid_ms: float | None
    rise_time_ms: float | None
    interp_step_count: int
    flags: tuple[str, ...]
    stock_delta_ms: float | None = None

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


def _count_interp_steps(
    norm: np.ndarray,
    start_idx: int,
    end_idx: int,
    sample_interval_us: float,
    *,
    min_duration_ms: float = STEP_MIN_DURATION_MS,
) -> int:
    """Count distinct monotonic intermediate plateaus/shelves in [12%, 88%] sustained for >= 1.5 ms.

    Returns 0 for clean native single-step transitions and smooth linear ramps;
    1 for typical X2, 3 for X4, 5 for X6 Frame Gen staircases.
    """
    if end_idx <= start_idx:
        return 0
    min_samples = max(4, int(round((min_duration_ms * 1000.0) / sample_interval_us)))
    if (end_idx - start_idx) < min_samples:
        return 0

    seg = norm[start_idx:end_idx]
    # Brief median filter (~0.25 ms) suppresses 0.08 ms OLED scanline dips without blurring >= 1.5 ms shelves
    med_k = int(round(250.0 / sample_interval_us)) | 1
    med_k = max(3, min(med_k, max(3, (min_samples // 3) | 1)))
    seg_s = median_filter(seg, size=med_k, mode="nearest") if seg.size >= med_k else seg

    n = int(seg_s.size)
    counted_levels: list[float] = []
    i = 0
    while i <= n - min_samples:
        v0 = float(seg_s[i])
        if v0 < STEP_LOW_NORM or v0 > STEP_HIGH_NORM:
            i += 1
            continue

        # Check if the initial window [i, i + min_samples) forms a flat shelf
        w_init = seg_s[i : i + min_samples]
        if float(np.min(w_init)) < STEP_LOW_NORM - 0.02 or float(np.max(w_init)) > STEP_HIGH_NORM + 0.02:
            i += 1
            continue
        p10, p50, p90 = np.percentile(w_init, [10, 50, 90])
        if float(p90 - p10) > STEP_MAX_SPREAD:
            i += 1
            continue
        q = max(2, min_samples // 4)
        drift = abs(float(np.median(w_init[-q:])) - float(np.median(w_init[:q])))
        if drift > STEP_MAX_DRIFT:
            i += 1
            continue

        # Expand shelf forward as long as samples stay near the plateau level p50
        lvl = float(p50)
        j = i + min_samples
        while j < n:
            vj = float(seg_s[j])
            if abs(vj - lvl) <= STEP_LEVEL_TOL and (STEP_LOW_NORM - 0.02) <= vj <= (STEP_HIGH_NORM + 0.02):
                j += 1
            else:
                break

        shelf_slice = seg_s[i:j]
        shelf_lvl = float(np.median(shelf_slice))
        # Verify overall flatness over the full expanded plateau (rejects slow linear ramps)
        sq = max(2, shelf_slice.size // 5)
        full_drift = abs(float(np.median(shelf_slice[-sq:])) - float(np.median(shelf_slice[:sq])))
        sp10, sp90 = np.percentile(shelf_slice, [10, 90])
        if (
            STEP_LOW_NORM <= shelf_lvl <= STEP_HIGH_NORM
            and full_drift <= STEP_MAX_DRIFT * 1.4
            and float(sp90 - sp10) <= STEP_MAX_SPREAD * 1.3
        ):
            if not counted_levels or (shelf_lvl - counted_levels[-1]) >= STEP_MIN_SEPARATION:
                counted_levels.append(shelf_lvl)
        i = j

    return len(counted_levels)


def _estimate_plateau_quantile(slice_arr: np.ndarray, *, rising: bool) -> float:
    """OLED-dip-resilient steady-state plateau estimator (90th pct rising / 10th pct falling)."""
    return float(np.percentile(slice_arr, 90 if rising else 10))


def analyze_waveform(
    samples: Sequence[int] | np.ndarray,
    sample_interval_us: float,
    stock_latency_ms: float | None = None,
    *,
    click_time_ms: float = 0.0,
) -> WaveformAnalysis:
    """Analyze a raw OSLTT photodiode ADC waveform to extract thresholds, centroid response time,
    monotonic staircase step count, and genuine fault flags.

    Fault flags (`flags`) are reserved exclusively for genuine measurement faults:
    `low_contrast`, `no_transition`, and `spike_rebound`. Valid monotonic Frame Gen staircases
    are reported via `interp_step_count` with zero fault flags.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16 or not math.isfinite(sample_interval_us) or sample_interval_us <= 0.0:
        adc_min = int(arr.min()) if arr.size else 0
        adc_max = int(arr.max()) if arr.size else 0
        med_val = float(np.median(arr)) if arr.size else 0.0
        return WaveformAnalysis(
            polarity="flat",
            baseline_adc=med_val,
            plateau_adc=med_val,
            baseline_mad=0.0,
            contrast_adc=0.0,
            adc_min=adc_min,
            adc_max=adc_max,
            t10_ms=None,
            t50_ms=None,
            t90_ms=None,
            t_centroid_ms=None,
            rise_time_ms=None,
            interp_step_count=0,
            flags=("low_contrast", "no_transition"),
        )

    n = int(arr.size)
    adc_min = int(np.min(arr))
    adc_max = int(np.max(arr))
    dt_ms = float(sample_interval_us) / 1000.0

    # 1. Robust pre-transition baseline & MAD noise floor (~first 2.0 ms, bounded to [10, n//10])
    base_target = int(round(2000.0 / sample_interval_us))
    base_n = max(10, min(base_target, max(10, n // 10)))
    base_slice = arr[:base_n]
    baseline_adc = float(np.median(base_slice))
    baseline_mad = float(np.median(np.abs(base_slice - baseline_adc)))
    sigma_noise = max(1.0, 1.4826 * baseline_mad)

    # 2. OLED-dip-resilient steady-state plateau from post-transition tail (~last 15 ms, bounded to [12, n//5])
    tail_target = int(round(15000.0 / sample_interval_us))
    tail_n = max(12, min(tail_target, max(12, n // 5)))
    tail_slice = arr[n - tail_n :]
    tail_med = float(np.median(tail_slice))
    tail_med_diff = tail_med - baseline_adc

    is_pulse = False
    if abs(tail_med_diff) >= max(30.0, 5.0 * sigma_noise):
        rising_hint = tail_med_diff > 0.0
        plateau_adc = _estimate_plateau_quantile(tail_slice, rising=rising_hint)
    else:
        plateau_adc = tail_med

    tail_diff = plateau_adc - baseline_adc
    pulse_win = max(6, int(round(5000.0 / sample_interval_us)))
    if n > base_n + pulse_win + 4:
        csum_a = np.empty(n + 1, dtype=np.float64)
        csum_a[0] = 0.0
        np.cumsum(arr, out=csum_a[1:])
        rmean = (csum_a[pulse_win:] - csum_a[:-pulse_win]) / float(pulse_win)
        dev = rmean - baseline_adc
        if abs(tail_med_diff) < max(30.0, 5.0 * sigma_noise):
            # Tail returned near baseline: check for a genuine sustained pulse (>= 5 ms)
            best_i = int(np.argmax(np.abs(dev)))
            if abs(float(dev[best_i])) >= max(LOW_CONTRAST_MIN_ADC, 8.0 * sigma_noise):
                win_slice = arr[best_i : best_i + pulse_win]
                plateau_adc = _estimate_plateau_quantile(win_slice, rising=(float(dev[best_i]) > 0.0))
                is_pulse = True
        else:
            # Handle OLED Auto Brightness Limiter (ABL) droop: if the sustained (>= 5 ms)
            # same-polarity post-transition level is >25% stronger than the late tail, anchor
            # plateau to that sustained peak rather than the ABL-dimmed tail.
            rising_hint = tail_diff > 0.0
            same_pol = dev if rising_hint else -dev
            best_i = int(np.argmax(same_pol))
            if float(same_pol[best_i]) > abs(tail_diff) * 1.25:
                win_slice = arr[best_i : best_i + pulse_win]
                plateau_adc = _estimate_plateau_quantile(win_slice, rising=rising_hint)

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
            t_centroid_ms=None,
            rise_time_ms=None,
            interp_step_count=0,
            flags=tuple(flags),
        )

    polarity = "rising" if span > 0.0 else "falling"
    norm = (arr - baseline_adc) / span
    sigma_norm = sigma_noise / contrast_adc

    hold_samples = max(2, int(round((HOLD_WINDOW_MS * 1000.0) / sample_interval_us)))
    end_hold_samples = max(2, int(round((END_HOLD_WINDOW_MS * 1000.0) / sample_interval_us)))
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
            t_centroid_ms=None,
            rise_time_ms=None,
            interp_step_count=0,
            flags=tuple(flags),
        )

    # 4. Anchor transition floor by scanning backwards from idx90 to last sustained baseline segment
    floor_thresh = min(0.09, max(0.05, 3.0 * sigma_norm))
    trans_floor_idx = _find_transition_floor(norm, idx90, hold_samples, floor_thresh)

    # 5. Detect genuine non-monotonic spike_rebound before the true transition floor
    # Require >= SPIKE_MIN_DURATION_MS so 1-2 sample glitches and ~0.08 ms OLED refresh dips do not false-trigger.
    min_spike_samples = max(2, int(math.ceil((SPIKE_MIN_DURATION_MS * 1000.0) / sample_interval_us)))
    if trans_floor_idx > hold_samples:
        pre = norm[:trans_floor_idx]
        spike_thresh = max(0.15, 5.0 * sigma_norm)
        if _has_sustained_spike(pre, spike_thresh, floor_thresh, min_spike_samples, hold_samples):
            flags.append("spike_rebound")

    # 6. Compute linear-interpolated t10, t50, t90 within [trans_floor_idx, idx90]
    idx10 = _find_sustained_crossing(norm, 0.10, trans_floor_idx, idx90 + hold_samples, hold_samples)
    if idx10 is None:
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

    # 7. Integrated / Centroid Response Time: integral_0^{t_end} (1 - y_norm(t)) dt
    # Integrate [0, trans_floor_idx] as pure dead time (immune to pre-transition OLED scanline dips
    # and rejected glitches) and stop at the first sustained >= 0.95 crossing so post-plateau dips add 0 error.
    y_norm = np.clip(norm, 0.0, 1.0)
    idx_end = _find_sustained_crossing(
        norm, 0.95, idx90, n, end_hold_samples, dip_tol=0.05, min_fraction=0.80
    )
    if idx_end is None:
        idx_end = min(n - 1, idx90 + end_hold_samples)
    dead_time_ms = float(trans_floor_idx) * dt_ms
    trans_area_ms = float(_TRAPEZOID(1.0 - y_norm[trans_floor_idx : idx_end + 1], dx=dt_ms))
    t_centroid_ms = click_time_ms + dead_time_ms + trans_area_ms

    # 8. Informational monotonic interpolation step count (0 for native, 1 for X2, 3 for X4, 5 for X6)
    interp_step_count = _count_interp_steps(norm, trans_floor_idx, idx90 + 1, sample_interval_us)

    stock_delta_ms: float | None = None
    if stock_latency_ms is not None and math.isfinite(float(stock_latency_ms)):
        stock_delta_ms = t_centroid_ms - float(stock_latency_ms)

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
        t_centroid_ms=round(t_centroid_ms, 3),
        rise_time_ms=round(rise_time_ms, 3),
        interp_step_count=int(interp_step_count),
        flags=tuple(flags),
        stock_delta_ms=round(stock_delta_ms, 3) if stock_delta_ms is not None else None,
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
