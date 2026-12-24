"""HWiNFO64 sensor watchlist, auto-selection heuristics, and pooled summary aggregation.

Provides:
- Case-insensitive auto-matching of ~10–15 high-signal CPU/GPU/System sensors from SDB.
- Searchable sensor grouping helpers for the Sensor Picker UI.
- Shared multi-run summary pooling for Workbench Level 2 & Level 3 (DRY single source of truth).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any, Literal

from hwinfo_client import DEFAULT_HWINFO_BASE_URL, DEFAULT_HWINFO_POLL_MS, SDBReading


POLL_INTERVAL_OPTIONS_MS: tuple[int, ...] = (500, 1000, 2000)

# 12V-2x6 / 12VHPWR per-pin current specification thresholds
PIN_WARN_THRESHOLD_A: float = 8.0
PIN_LIMIT_THRESHOLD_A: float = 9.2
PIN_IMBALANCE_WARN_A: float = 1.5
DEFAULT_PIN_CHART_MAX_A: float = 10.0

_PIN_NUM_RX = re.compile(r"\bpin\s*#?\s*([1-6])\b", re.IGNORECASE)
_PIN_CONTEXT_TOKENS: tuple[str, ...] = (
    "12vhpwr",
    "12v-2x6",
    "12v2x6",
    "wireview",
    "it8915",
    "connector",
    "gpu",
)


@dataclass
class HWiNFOSettingsView:
    enabled: bool = False
    base_url: str = DEFAULT_HWINFO_BASE_URL
    poll_interval_ms: int = DEFAULT_HWINFO_POLL_MS
    verify_tls: bool = False
    selected_sensor_ids: list[str] = field(default_factory=list)


def _is_cpu_sensor(sensor_label: str) -> bool:
    up = sensor_label.upper()
    return up.startswith("CPU") or "RYZEN" in up or "INTEL CORE" in up or "THREADRIPPER" in up


def _is_gpu_sensor(sensor_label: str) -> bool:
    up = sensor_label.upper()
    return (
        up.startswith("GPU")
        or up.startswith("DGPU")
        or up.startswith("IGPU")
        or "GEFORCE" in up
        or "RADEON" in up
        or "INTEL ARC" in up
    )


def _is_system_sensor(sensor_label: str) -> bool:
    up = sensor_label.upper()
    return up.startswith("SYSTEM") or up.startswith("OS")


def _find_first_match(
    readings: Sequence[SDBReading],
    *,
    sensor_pred: Any,
    label_patterns: Sequence[str],
    exclude_patterns: Sequence[str] = (),
    allowed_types: Sequence[str] | None = None,
    already_picked: set[str],
) -> SDBReading | None:
    """Return the first active reading matching the earliest regex in ``label_patterns``."""
    compiled_excl = [re.compile(p, re.IGNORECASE) for p in exclude_patterns]
    type_set = set(allowed_types) if allowed_types is not None else None
    for pat in label_patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for r in readings:
            if not r.active or r.reading_id in already_picked:
                continue
            if not sensor_pred(r.sensor_label):
                continue
            if type_set is not None and r.type_key not in type_set:
                continue
            lbl = r.reading_label
            if any(ex.search(lbl) for ex in compiled_excl):
                continue
            if rx.search(lbl):
                return r
    return None


def _find_up_to_n_matches(
    readings: Sequence[SDBReading],
    *,
    sensor_pred: Any,
    label_patterns: Sequence[str],
    exclude_patterns: Sequence[str] = (),
    allowed_types: Sequence[str] | None = None,
    already_picked: set[str],
    limit: int = 2,
) -> list[SDBReading]:
    compiled_excl = [re.compile(p, re.IGNORECASE) for p in exclude_patterns]
    type_set = set(allowed_types) if allowed_types is not None else None
    found: list[SDBReading] = []
    for pat in label_patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for r in readings:
            if len(found) >= limit:
                return found
            if not r.active or r.reading_id in already_picked:
                continue
            if not sensor_pred(r.sensor_label):
                continue
            if type_set is not None and r.type_key not in type_set:
                continue
            lbl = r.reading_label
            if any(ex.search(lbl) for ex in compiled_excl):
                continue
            if rx.search(lbl):
                found.append(r)
                already_picked.add(r.reading_id)
    return found


def _is_coolant_sensor(sensor_label: str) -> bool:
    up = sensor_label.upper()
    return any(
        tok in up
        for tok in ("ASUS EC", "AQUACOMPUTER", "QUADRO", "OCTO", "HIGH FLOW", "CORSAIR", "KRAKEN", "NUVOTON", "ITE", "SUPERIO", "EC:")
    ) or True  # Any active non-GPU/CPU sensor carrying explicit Water/Coolant/Flow labels


def _match_pin_number(label: str, group: str = "", sub_group: str = "") -> int | None:
    """Return 1..6 if a reading label/context identifies a 12VHPWR / 12V-2x6 per-pin sensor."""
    m = _PIN_NUM_RX.search(label or "")
    if not m:
        return None
    ctx = f"{group} {sub_group} {label}".lower()
    if not any(tok in ctx for tok in _PIN_CONTEXT_TOKENS):
        return None
    return int(m.group(1))


def find_12vhpwr_pin_sensor_ids(sdb_readings: Sequence[SDBReading]) -> list[str]:
    """Return ordered Pin 1..6 current sensor IDs if an active 6-pin 12VHPWR/12V-2x6 device exists in SDB."""
    by_bucket: dict[tuple[str, str], dict[int, SDBReading]] = {}
    for r in sdb_readings:
        if not r.active:
            continue
        if r.unit.strip().upper() != "A" and r.type_key != "4":
            continue
        pnum = _match_pin_number(r.reading_label, r.sensor_label, r.group_label)
        if pnum is None:
            continue
        bucket = (r.sensor_label, r.group_label)
        by_bucket.setdefault(bucket, {})
        by_bucket[bucket].setdefault(pnum, r)

    for bucket_key, pins in by_bucket.items():
        if all(p in pins for p in range(1, 7)):
            return [pins[p].reading_id for p in range(1, 7)]
    return []


def auto_select_recommended_sensors(
    sdb_readings: Sequence[SDBReading],
    *,
    include_12vhpwr: bool = True,
    include_coolant: bool = True,
) -> list[str]:
    """Scan SDB readings and pick a clean, high-signal active sensor default watchlist.

    Automatically includes detected 6-pin 12VHPWR / 12V-2x6 per-pin current sensors (plus
    connector total power) and active liquid-cooling sensors (Water Out / Coolant temp,
    Flow Rate) when present in SDB.
    """
    active = [r for r in sdb_readings if r.active]
    if not active:
        return []

    picked: list[str] = []
    seen: set[str] = set()

    def _add(rec: SDBReading | None) -> None:
        if rec is not None and rec.reading_id not in seen:
            seen.add(rec.reading_id)
            picked.append(rec.reading_id)

    # --- CPU ---
    # 1. CPU Temperature
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_cpu_sensor,
            label_patterns=(
                r"^CPU\s*\(Tctl/Tdie\)$",
                r"^CPU\s*Package$",
                r"^CPU\s*Die\s*\(average\)$",
                r"^CPU\s*Tdie$",
                r"^Core\s*Temperatures?$",
                r"\bTctl/Tdie\b",
                r"\bCPU\s*Package\b",
            ),
            allowed_types=("1",),
            already_picked=seen,
        )
    )
    # 2. CPU Package Power
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_cpu_sensor,
            label_patterns=(
                r"^CPU\s*Package\s*Power$",
                r"^Package\s*Power$",
                r"^CPU\s*PPT$",
                r"\bCPU\s*Package\s*Power\b",
            ),
            allowed_types=("5",),
            already_picked=seen,
        )
    )
    # 3. CPU Effective / Average Clock
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_cpu_sensor,
            label_patterns=(
                r"^Average\s*Effective\s*Clock$",
                r"^Core\s*Effective\s*Clocks?$",
                r"^Core\s*Clocks?$",
                r"Effective\s*Clock.*\(avg\)",
                r"\bAverage\s*Effective\s*Clock\b",
                r"^Core\s*0\s*T0\s*Effective\s*Clock$",
                r"^Core\s*0\s*Clock$",
            ),
            allowed_types=("6",),
            already_picked=seen,
        )
    )
    # 4. Total CPU Usage
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_cpu_sensor,
            label_patterns=(
                r"^Total\s*CPU\s*Usage$",
                r"^CPU\s*Total\s*Usage$",
                r"^Max\s*CPU/Thread\s*Usage$",
            ),
            allowed_types=("7",),
            already_picked=seen,
        )
    )
    # 5. CPU Thermal Throttling flags (up to 2)
    for rec in _find_up_to_n_matches(
        active,
        sensor_pred=_is_cpu_sensor,
        label_patterns=(
            r"^Thermal\s*Throttling\s*\(HTC\)$",
            r"^Thermal\s*Throttling\s*\(PROCHOT\s*CPU\)$",
            r"^Core\s*Thermal\s*Throttling$",
            r"^Package/Ring\s*Thermal\s*Throttling$",
            r"Thermal\s*Throttling",
        ),
        allowed_types=("8", "0"),
        already_picked=seen,
        limit=2,
    ):
        picked.append(rec.reading_id)

    # --- GPU ---
    # Prefer primary dGPU/GPU sensor (exclude secondary I2C/ITE daughterboards for core GPU metrics)
    def _is_primary_gpu(s_lbl: str) -> bool:
        if not _is_gpu_sensor(s_lbl):
            return False
        return "ITE IT" not in s_lbl.upper()

    # 6. GPU Temperature
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_primary_gpu,
            label_patterns=(
                r"^GPU\s*Temperature$",
                r"^GPU\s*Core\s*Temperature$",
                r"^GPU\s*Edge\s*Temperature$",
            ),
            allowed_types=("1",),
            already_picked=seen,
        )
    )
    # 7. GPU Hot Spot Temperature
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_primary_gpu,
            label_patterns=(
                r"^GPU\s*Hot\s*Spot\s*Temperature$",
                r"^GPU\s*Hotspot\s*Temperature$",
                r"Hot\s*Spot\s*Temp",
            ),
            allowed_types=("1",),
            already_picked=seen,
        )
    )
    # 8. GPU Memory Junction Temperature
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_primary_gpu,
            label_patterns=(
                r"^GPU\s*Memory\s*Junction\s*Temperature$",
                r"^GPU\s*Memory\s*Temperature$",
                r"Memory\s*Junction",
            ),
            allowed_types=("1",),
            already_picked=seen,
        )
    )
    # 9. GPU Power / Total Board Power
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_primary_gpu,
            label_patterns=(
                r"^GPU\s*Power$",
                r"^Total\s*Board\s*Power$",
                r"^GPU\s*Total\s*Board\s*Power$",
                r"^GPU\s*Chip\s*Power$",
                r"^GPU\s*PPT$",
            ),
            exclude_patterns=(r"Limit", r"Pin", r"12V", r"Rail", r"PCIe", r"Connector"),
            allowed_types=("5",),
            already_picked=seen,
        )
    )
    # 10. GPU Clock / Effective Clock
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_primary_gpu,
            label_patterns=(
                r"^GPU\s*Clock$",
                r"^GPU\s*Effective\s*Clock$",
                r"^GPU\s*Core\s*Clock$",
                r"^GPU\s*SCLK$",
            ),
            exclude_patterns=(r"Memory", r"Video", r"Shader"),
            allowed_types=("6",),
            already_picked=seen,
        )
    )
    # 11. GPU Performance Limit / Thermal / Power throttle flags (up to 3)
    for rec in _find_up_to_n_matches(
        active,
        sensor_pred=_is_primary_gpu,
        label_patterns=(
            r"^Performance\s*Limit\s*-\s*Thermal$",
            r"^Performance\s*Limit\s*-\s*Power$",
            r"^Performance\s*Limit\s*-\s*Reliability\s*Voltage$",
            r"^GPU\s*Thermal\s*Throttling$",
            r"Performance\s*Limit\s*-",
            r"Thermal\s*Throttling",
        ),
        allowed_types=("8", "0"),
        already_picked=seen,
        limit=3,
    ):
        picked.append(rec.reading_id)

    # --- System / Memory (Physical RAM only; never auto-select Virtual Memory or Page File) ---
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_system_sensor,
            label_patterns=(r"^Physical\s*Memory\s*Used$",),
            exclude_patterns=(r"Virtual\s*Memory", r"Page\s*File"),
            already_picked=seen,
        )
    )
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_system_sensor,
            label_patterns=(r"^Physical\s*Memory\s*Load$",),
            exclude_patterns=(r"Virtual\s*Memory", r"Page\s*File"),
            already_picked=seen,
        )
    )

    # --- Optional 12VHPWR / 12V-2x6 Per-Pin Currents & Total Connector Power ---
    if include_12vhpwr:
        pin_ids = find_12vhpwr_pin_sensor_ids(active)
        if len(pin_ids) == 6:
            for pid in pin_ids:
                if pid not in seen:
                    seen.add(pid)
                    picked.append(pid)
            _add(
                _find_first_match(
                    active,
                    sensor_pred=lambda s_lbl: any(
                        tok in s_lbl.lower() for tok in ("it8915", "wireview", "12vhpwr", "12v-2x6", "gpu")
                    ),
                    label_patterns=(
                        r"12VHPWR\s*Connector\s*Total\s*Power$",
                        r"12V-?2x6.*Total\s*Power$",
                        r"^GPU\s*12VHPWR\s*Power$",
                        r"12VHPWR.*Total\s*Power",
                        r"Connector\s*Total\s*Power",
                    ),
                    allowed_types=("5",),
                    already_picked=seen,
                )
            )

    # --- Optional Liquid-Cooling Sensors (Coolant Temp & Flow Rate) ---
    if include_coolant:
        _add(
            _find_first_match(
                active,
                sensor_pred=_is_coolant_sensor,
                label_patterns=(
                    r"^Water\s*Out\s*T\s*Sensor$",
                    r"^Water\s*Out\s*Temp",
                    r"^Coolant\s*Temp",
                    r"^Water\s*Temp",
                    r"^Liquid\s*Temp",
                    r"^Water\s*In\s*T\s*Sensor$",
                ),
                allowed_types=("1",),
                already_picked=seen,
            )
        )
        _add(
            _find_first_match(
                active,
                sensor_pred=_is_coolant_sensor,
                label_patterns=(
                    r"^Flow\s*Rate$",
                    r"^Water\s*Flow",
                    r"^Coolant\s*Flow",
                ),
                already_picked=seen,
            )
        )

    return picked


def classify_pin_current_level(amps: float) -> Literal["cool", "warn", "danger"]:
    """Classify a 12V-2x6 / 12VHPWR pin current load: <8.0A cool, 8.0-9.1A warn, >=9.2A danger."""
    v = float(amps)
    if v >= PIN_LIMIT_THRESHOLD_A:
        return "danger"
    if v >= PIN_WARN_THRESHOLD_A:
        return "warn"
    return "cool"


def compute_pin_chart_ceiling(peak_pin_a: float) -> float:
    """Return Y-axis ceiling: 10.0 A normally, expanding to ceil(peak + 1) when > 10.0 A."""
    pk = float(peak_pin_a)
    if math.isfinite(pk) and pk > DEFAULT_PIN_CHART_MAX_A:
        return float(math.ceil(pk + 1.0))
    return DEFAULT_PIN_CHART_MAX_A


def extract_12vhpwr_pin_summary(
    hwinfo_summaries: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any] | None:
    """Detect and summarize 6-pin 12VHPWR / 12V-2x6 per-pin current sensors from HWiNFO summaries.

    Accepts either a single pooled/capture ``summary_json`` dict or a sequence of capture
    ``summary_json`` dicts (pooled automatically via ``aggregate_hwinfo_summaries``).
    Returns ``None`` cleanly when fewer than 6 per-pin current sensors (Pin 1..6) exist.
    """
    if hwinfo_summaries is None:
        return None
    if isinstance(hwinfo_summaries, Mapping):
        pooled = dict(hwinfo_summaries)
    else:
        pooled = aggregate_hwinfo_summaries(hwinfo_summaries)
        if pooled is None:
            return None

    sensors = [s for s in (pooled.get("sensors") or ()) if isinstance(s, Mapping)]
    if not sensors:
        return None

    # 1. Group candidate per-pin current sensors (unit == "A" or type_key == "4") by (group, sub_group)
    current_buckets: dict[tuple[str, str], dict[int, Mapping[str, Any]]] = {}
    voltage_by_pin: dict[int, Mapping[str, Any]] = {}
    power_by_pin: dict[int, Mapping[str, Any]] = {}
    total_power_candidates: list[Mapping[str, Any]] = []
    conn_temp_candidates: list[Mapping[str, Any]] = []

    for item in sensors:
        lbl = str(item.get("label") or "").strip()
        grp = str(item.get("group") or "").strip()
        sub = str(item.get("sub_group") or "").strip()
        unit = str(item.get("unit") or "").strip()
        u_up = unit.upper()
        t_key = str(item.get("type_key") or "")
        ctx_low = f"{grp} {sub} {lbl}".lower()

        pnum = _match_pin_number(lbl, grp, sub)
        if pnum is not None:
            if u_up == "A" or (not unit and t_key == "4"):
                bkey = (grp, sub)
                current_buckets.setdefault(bkey, {})
                current_buckets[bkey].setdefault(pnum, item)
                continue
            if u_up == "V" or (not unit and t_key == "2"):
                voltage_by_pin.setdefault(pnum, item)
                continue
            if u_up == "W" or (not unit and t_key == "5"):
                power_by_pin.setdefault(pnum, item)
                continue

        # Optional total connector power sensor (W)
        if (u_up == "W" or t_key == "5") and pnum is None:
            if any(tok in ctx_low for tok in ("12vhpwr", "12v-2x6", "12v2x6", "wireview")):
                if any(tok in lbl.lower() for tok in ("total power", "12vhpwr power", "12v-2x6 power", "connector power")):
                    total_power_candidates.append(item)

        # Optional connector temperature sensor (°C)
        if (unit == "°C" or u_up == "C" or t_key == "1") and pnum is None:
            if any(tok in ctx_low for tok in ("12vhpwr", "12v-2x6", "12v2x6", "wireview", "connector")):
                if any(tok in lbl.lower() for tok in ("connector", "12vhpwr", "12v-2x6", "plug", "ts1")):
                    conn_temp_candidates.append(item)

    # Pick the first bucket that has all 6 pins (1..6)
    chosen_bucket: tuple[str, str] | None = None
    chosen_pins: dict[int, Mapping[str, Any]] | None = None
    for bkey, pin_map in current_buckets.items():
        if all(p in pin_map for p in range(1, 7)):
            chosen_bucket = bkey
            chosen_pins = pin_map
            break

    if chosen_pins is None or chosen_bucket is None:
        return None

    pins_out: list[dict[str, Any]] = []
    pin_avgs: list[float] = []
    pin_maxs: list[float] = []
    pin_sensor_ids: list[str] = []
    pin_voltages_avg: list[float] = []
    pin_powers_avg: list[float] = []

    for pnum in range(1, 7):
        rec = chosen_pins[pnum]
        raw_avg = rec.get("avg")
        raw_max = rec.get("max")
        raw_min = rec.get("min")
        avg_a = float(raw_avg) if (raw_avg is not None and math.isfinite(float(raw_avg))) else 0.0
        max_a = float(raw_max) if (raw_max is not None and math.isfinite(float(raw_max))) else avg_a
        min_a = float(raw_min) if (raw_min is not None and math.isfinite(float(raw_min))) else avg_a

        v_rec = voltage_by_pin.get(pnum)
        v_avg = (
            round(float(v_rec["avg"]), 3)
            if (v_rec is not None and v_rec.get("avg") is not None and math.isfinite(float(v_rec["avg"])))
            else None
        )
        if v_avg is not None:
            pin_voltages_avg.append(v_avg)

        w_rec = power_by_pin.get(pnum)
        w_avg = (
            round(float(w_rec["avg"]), 2)
            if (w_rec is not None and w_rec.get("avg") is not None and math.isfinite(float(w_rec["avg"])))
            else (round(avg_a * v_avg, 2) if v_avg is not None else None)
        )
        if w_avg is not None:
            pin_powers_avg.append(w_avg)

        avg_lvl = classify_pin_current_level(avg_a)
        max_lvl = classify_pin_current_level(max_a)
        eff_lvl = classify_pin_current_level(max(avg_a, max_a))

        pin_avgs.append(avg_a)
        pin_maxs.append(max_a)
        sid = str(rec.get("id") or "")
        if sid:
            pin_sensor_ids.append(sid)

        pins_out.append(
            {
                "pin": pnum,
                "short_label": f"P{pnum}",
                "sensor_label": str(rec.get("label") or f"Pin {pnum}"),
                "sensor_id": sid,
                "avg_a": round(avg_a, 2),
                "min_a": round(min_a, 2),
                "max_a": round(max_a, 2),
                "voltage_v": v_avg,
                "power_w": w_avg,
                "avg_level": avg_lvl,
                "max_level": max_lvl,
                "level": eff_lvl,
            }
        )

    peak_pin_a = round(max(pin_maxs), 2)
    peak_pin_idx = 1 + max(range(6), key=lambda i: pin_maxs[i])
    imbalance_delta_a = round(max(pin_avgs) - min(pin_avgs), 2)
    imbalance_warn = bool(imbalance_delta_a >= PIN_IMBALANCE_WARN_A)

    # Total connector power: prefer explicit Connector Total Power sensor, else sum of pin powers, else sum(pin_avgs)*avg_v
    total_power_w: float | None = None
    total_power_max_w: float | None = None
    if total_power_candidates:
        # Prefer one from the same sensor group if available
        preferred = next(
            (c for c in total_power_candidates if str(c.get("group") or "").strip() == chosen_bucket[0]),
            total_power_candidates[0],
        )
        if preferred.get("avg") is not None and math.isfinite(float(preferred["avg"])):
            total_power_w = round(float(preferred["avg"]), 1)
        if preferred.get("max") is not None and math.isfinite(float(preferred["max"])):
            total_power_max_w = round(float(preferred["max"]), 1)
    elif len(pin_powers_avg) == 6:
        total_power_w = round(sum(pin_powers_avg), 1)
    elif pin_voltages_avg:
        avg_v = sum(pin_voltages_avg) / len(pin_voltages_avg)
        total_power_w = round(sum(pin_avgs) * avg_v, 1)

    connector_temp_c: float | None = None
    connector_temp_max_c: float | None = None
    if conn_temp_candidates:
        tc = conn_temp_candidates[0]
        if tc.get("avg") is not None and math.isfinite(float(tc["avg"])):
            connector_temp_c = round(float(tc["avg"]), 1)
        if tc.get("max") is not None and math.isfinite(float(tc["max"])):
            connector_temp_max_c = round(float(tc["max"]), 1)

    src_raw = chosen_bucket[0]
    if "IT8915" in src_raw.upper():
        src_short = "ITE IT8915FN"
    elif "WIREVIEW" in src_raw.upper():
        src_short = "WireView Pro"
    else:
        src_short = src_raw.split(":")[-1].strip() if ":" in src_raw else (src_raw or "12V-2x6")

    return {
        "pins": pins_out,
        "peak_pin_a": peak_pin_a,
        "peak_pin_index": peak_pin_idx,
        "peak_level": classify_pin_current_level(peak_pin_a),
        "imbalance_delta_a": imbalance_delta_a,
        "imbalance_warn": imbalance_warn,
        "total_power_w": total_power_w,
        "total_power_max_w": total_power_max_w,
        "connector_temp_c": connector_temp_c,
        "connector_temp_max_c": connector_temp_max_c,
        "y_max_a": compute_pin_chart_ceiling(peak_pin_a),
        "limit_a": PIN_LIMIT_THRESHOLD_A,
        "source_device": src_short,
        "pin_sensor_ids": pin_sensor_ids,
    }


def _opt_finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _match_summary_sensor(
    sensors: Sequence[Mapping[str, Any]],
    *,
    label_patterns: Sequence[str],
    exclude_patterns: Sequence[str] = (),
    group_pred: Any = None,
    allowed_units: Sequence[str] | None = None,
    allowed_types: Sequence[str] | None = None,
) -> Mapping[str, Any] | None:
    excl = [re.compile(p, re.IGNORECASE) for p in exclude_patterns]
    unit_set = {u.lower() for u in allowed_units} if allowed_units is not None else None
    type_set = set(allowed_types) if allowed_types is not None else None

    for pat in label_patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for item in sensors:
            lbl = str(item.get("label") or "").strip()
            grp = str(item.get("group") or "").strip()
            unit = str(item.get("unit") or "").strip()
            t_key = str(item.get("type_key") or "")
            if item.get("is_flag") or unit.lower() == "yes/no":
                continue
            if group_pred is not None and not group_pred(grp):
                continue
            if unit_set is not None and unit.lower() not in unit_set:
                if type_set is None or t_key not in type_set:
                    continue
            elif type_set is not None and unit_set is None and t_key not in type_set:
                continue
            if any(ex.search(lbl) for ex in excl):
                continue
            if rx.search(lbl):
                return item
    return None


def extract_promoted_hwinfo_kpis(
    hwinfo_summaries: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, float | None]:
    """Extract canonical promoted HWiNFO KPIs from ``summary_json`` (zero BLOB decompression).

    Returns a dict with ``None`` for any metric not present in the capture:
    ``cpu_temp_c``, ``cpu_temp_max_c``, ``cpu_power_w``, ``cpu_power_max_w``,
    ``cpu_eff_clock_mhz``, ``cpu_eff_clock_max_mhz``, ``cpu_load_pct``,
    ``gpu_temp_c``, ``gpu_hotspot_c``, ``gpu_hotspot_max_c``, ``gpu_power_w``,
    ``gpu_clock_mhz``, ``ram_used_gb``, ``ram_used_max_gb``, ``ram_load_pct``,
    ``water_temp_c``, ``water_temp_max_c``, ``flow_rate_lpm``.
    """
    out: dict[str, float | None] = {
        "cpu_temp_c": None,
        "cpu_temp_max_c": None,
        "cpu_power_w": None,
        "cpu_power_max_w": None,
        "cpu_eff_clock_mhz": None,
        "cpu_eff_clock_max_mhz": None,
        "cpu_load_pct": None,
        "gpu_temp_c": None,
        "gpu_hotspot_c": None,
        "gpu_hotspot_max_c": None,
        "gpu_power_w": None,
        "gpu_power_max_w": None,
        "gpu_clock_mhz": None,
        "ram_used_gb": None,
        "ram_used_max_gb": None,
        "ram_load_pct": None,
        "water_temp_c": None,
        "water_temp_max_c": None,
        "flow_rate_lpm": None,
    }
    if hwinfo_summaries is None:
        return out
    if isinstance(hwinfo_summaries, Mapping):
        pooled = dict(hwinfo_summaries)
    else:
        pooled = aggregate_hwinfo_summaries(hwinfo_summaries)
        if pooled is None:
            return out

    sensors = [s for s in (pooled.get("sensors") or ()) if isinstance(s, Mapping)]
    if not sensors:
        return out

    def _is_primary_gpu(grp: str) -> bool:
        return _is_gpu_sensor(grp) and "ITE IT" not in grp.upper()

    # CPU Temperature
    cpu_t = _match_summary_sensor(
        sensors,
        group_pred=_is_cpu_sensor,
        label_patterns=(
            r"^CPU\s*\(Tctl/Tdie\)$",
            r"^CPU\s*Package$",
            r"^CPU\s*Die\s*\(average\)$",
            r"^CPU\s*Tdie$",
            r"^Core\s*Temperatures?$",
            r"\bTctl/Tdie\b",
            r"\bCPU\s*Package\b",
        ),
        allowed_units=("°c", "c"),
        allowed_types=("1",),
    )
    if cpu_t:
        out["cpu_temp_c"] = _opt_finite(cpu_t.get("avg"))
        out["cpu_temp_max_c"] = _opt_finite(cpu_t.get("max"))

    # CPU Package Power
    cpu_p = _match_summary_sensor(
        sensors,
        group_pred=_is_cpu_sensor,
        label_patterns=(
            r"^CPU\s*Package\s*Power$",
            r"^Package\s*Power$",
            r"^CPU\s*PPT$",
            r"\bCPU\s*Package\s*Power\b",
        ),
        allowed_units=("w",),
        allowed_types=("5",),
    )
    if cpu_p:
        out["cpu_power_w"] = _opt_finite(cpu_p.get("avg"))
        out["cpu_power_max_w"] = _opt_finite(cpu_p.get("max"))

    # CPU Effective Clock
    cpu_clk = _match_summary_sensor(
        sensors,
        group_pred=_is_cpu_sensor,
        label_patterns=(
            r"^Average\s*Effective\s*Clock$",
            r"^Core\s*Effective\s*Clocks?$",
            r"^Core\s*Clocks?$",
            r"Effective\s*Clock.*\(avg\)",
            r"\bAverage\s*Effective\s*Clock\b",
        ),
        allowed_units=("mhz",),
        allowed_types=("6",),
    )
    if cpu_clk:
        out["cpu_eff_clock_mhz"] = _opt_finite(cpu_clk.get("avg"))
        out["cpu_eff_clock_max_mhz"] = _opt_finite(cpu_clk.get("max"))

    # CPU Total Usage
    cpu_load = _match_summary_sensor(
        sensors,
        group_pred=_is_cpu_sensor,
        label_patterns=(r"^Total\s*CPU\s*Usage$", r"^CPU\s*Total\s*Usage$", r"^Max\s*CPU/Thread\s*Usage$"),
        allowed_units=("%",),
        allowed_types=("7",),
    )
    if cpu_load:
        out["cpu_load_pct"] = _opt_finite(cpu_load.get("avg"))

    # GPU Core Temp & Hot Spot Temp
    gpu_t = _match_summary_sensor(
        sensors,
        group_pred=_is_primary_gpu,
        label_patterns=(r"^GPU\s*Temperature$", r"^GPU\s*Core\s*Temperature$", r"^GPU\s*Edge\s*Temperature$"),
        allowed_units=("°c", "c"),
        allowed_types=("1",),
    )
    if gpu_t:
        out["gpu_temp_c"] = _opt_finite(gpu_t.get("avg"))

    gpu_hs = _match_summary_sensor(
        sensors,
        group_pred=_is_primary_gpu,
        label_patterns=(
            r"^GPU\s*Hot\s*Spot\s*Temperature$",
            r"^GPU\s*Hotspot\s*Temperature$",
            r"Hot\s*Spot\s*Temp",
        ),
        allowed_units=("°c", "c"),
        allowed_types=("1",),
    )
    if gpu_hs:
        out["gpu_hotspot_c"] = _opt_finite(gpu_hs.get("avg"))
        out["gpu_hotspot_max_c"] = _opt_finite(gpu_hs.get("max"))

    gpu_p = _match_summary_sensor(
        sensors,
        group_pred=_is_primary_gpu,
        label_patterns=(r"^GPU\s*Power$", r"^Total\s*Board\s*Power$", r"^GPU\s*Total\s*Board\s*Power$"),
        exclude_patterns=(r"Limit", r"Pin", r"12V", r"Rail", r"PCIe", r"Connector"),
        allowed_units=("w",),
        allowed_types=("5",),
    )
    if gpu_p:
        out["gpu_power_w"] = _opt_finite(gpu_p.get("avg"))
        out["gpu_power_max_w"] = _opt_finite(gpu_p.get("max"))

    gpu_clk = _match_summary_sensor(
        sensors,
        group_pred=_is_primary_gpu,
        label_patterns=(r"^GPU\s*Clock$", r"^GPU\s*Effective\s*Clock$", r"^GPU\s*Core\s*Clock$"),
        exclude_patterns=(r"Memory", r"Video", r"Shader"),
        allowed_units=("mhz",),
        allowed_types=("6",),
    )
    if gpu_clk:
        out["gpu_clock_mhz"] = _opt_finite(gpu_clk.get("avg"))

    # Physical Memory Used (normalize MB -> GB) & Load
    ram_used = _match_summary_sensor(
        sensors,
        label_patterns=(r"^Physical\s*Memory\s*Used$",),
        exclude_patterns=(r"Virtual", r"Page\s*File"),
        allowed_units=("mb", "gb"),
    )
    if ram_used:
        u_low = str(ram_used.get("unit") or "").strip().lower()
        div = 1024.0 if u_low == "mb" else 1.0
        avg_v = _opt_finite(ram_used.get("avg"))
        max_v = _opt_finite(ram_used.get("max"))
        out["ram_used_gb"] = round(avg_v / div, 2) if avg_v is not None else None
        out["ram_used_max_gb"] = round(max_v / div, 2) if max_v is not None else None

    ram_load = _match_summary_sensor(
        sensors,
        label_patterns=(r"^Physical\s*Memory\s*Load$",),
        exclude_patterns=(r"Virtual", r"Page\s*File"),
        allowed_units=("%",),
    )
    if ram_load:
        out["ram_load_pct"] = _opt_finite(ram_load.get("avg"))

    # Liquid Cooling: Water / Coolant Temperature & Flow Rate (normalize L/h -> L/m)
    water_t = _match_summary_sensor(
        sensors,
        label_patterns=(
            r"^Water\s*Out\s*T\s*Sensor$",
            r"^Water\s*Out\s*Temp",
            r"^Coolant\s*Temp",
            r"^Water\s*Temp",
            r"^Liquid\s*Temp",
            r"^Water\s*In\s*T\s*Sensor$",
        ),
        allowed_units=("°c", "c"),
        allowed_types=("1",),
    )
    if water_t:
        out["water_temp_c"] = _opt_finite(water_t.get("avg"))
        out["water_temp_max_c"] = _opt_finite(water_t.get("max"))

    flow_s = _match_summary_sensor(
        sensors,
        label_patterns=(r"^Flow\s*Rate$", r"^Water\s*Flow", r"^Coolant\s*Flow"),
    )
    if flow_s:
        fv = _opt_finite(flow_s.get("avg"))
        if fv is not None:
            fu = str(flow_s.get("unit") or "").strip().lower()
            out["flow_rate_lpm"] = round(fv / 60.0, 2) if fu in ("l/h", "lph", "l/hr") else round(fv, 2)

    return out


HWINFO_CATEGORY_ORDER: tuple[str, ...] = (
    "CPU",
    "GPU",
    "12V-2x6 Power",
    "Cooling",
    "Memory",
    "Throttle & Flags",
    "Other",
)


def _classify_sensor_domain(item: Mapping[str, Any]) -> tuple[str, tuple[int, str]]:
    """Assign `(category_name, sort_key)` for logical HWiNFO sidebar grouping."""
    lbl = str(item.get("label") or "").strip()
    grp = str(item.get("group") or "").strip()
    sub = str(item.get("sub_group") or "").strip()
    unit = str(item.get("unit") or "").strip()
    t_key = str(item.get("type_key") or "")
    lbl_low = lbl.lower()
    ctx_low = f"{grp} {sub} {lbl}".lower()

    # 1. Throttle & Boolean Flags
    if bool(item.get("is_flag")) or unit.lower() == "yes/no":
        tripped_prio = 0 if item.get("tripped") else 1
        dom_prio = 0 if _is_cpu_sensor(grp) else (1 if _is_gpu_sensor(grp) else 2)
        return "Throttle & Flags", (tripped_prio * 10 + dom_prio, lbl_low)

    # 2. 12V-2x6 / 12VHPWR Power
    pnum = _match_pin_number(lbl, grp, sub)
    if pnum is not None or any(tok in ctx_low for tok in ("12vhpwr", "12v-2x6", "12v2x6", "wireview")):
        if pnum is not None and (unit.upper() == "A" or t_key == "4"):
            return "12V-2x6 Power", (10 + pnum, lbl_low)
        if "total power" in lbl_low or "connector power" in lbl_low:
            return "12V-2x6 Power", (20, lbl_low)
        if pnum is not None and (unit.upper() == "W" or t_key == "5"):
            return "12V-2x6 Power", (30 + pnum, lbl_low)
        if pnum is not None and (unit.upper() == "V" or t_key == "2"):
            return "12V-2x6 Power", (40 + pnum, lbl_low)
        if unit == "°C" or t_key == "1":
            return "12V-2x6 Power", (50, lbl_low)
        return "12V-2x6 Power", (60, lbl_low)

    # 3. Cooling (water temp, flow rate, pumps, fans)
    if (
        any(tok in lbl_low for tok in ("water", "coolant", "liquid", "flow rate", "water flow", "pump"))
        or (unit.lower() in ("l/m", "l/h", "l/min", "rpm") and not _is_gpu_sensor(grp))
    ):
        if "water" in lbl_low or "coolant" in lbl_low or "liquid" in lbl_low:
            return "Cooling", (10 if (unit == "°C" or t_key == "1") else 20, lbl_low)
        if "flow" in lbl_low:
            return "Cooling", (15, lbl_low)
        if "pump" in lbl_low:
            return "Cooling", (25, lbl_low)
        return "Cooling", (30, lbl_low)

    # 4. CPU
    if _is_cpu_sensor(grp):
        if unit == "°C" or t_key == "1":
            prio = 10 if ("tctl" in lbl_low or "package" in lbl_low) else 15
        elif unit.upper() == "W" or t_key == "5":
            prio = 20 if "package" in lbl_low else 25
        elif unit.lower() == "mhz" or t_key == "6":
            prio = 30 if "effective" in lbl_low else 35
        elif unit == "%" or t_key == "7":
            prio = 40 if "total" in lbl_low else 45
        else:
            prio = 60
        return "CPU", (prio, lbl_low)

    # 5. GPU
    if _is_gpu_sensor(grp):
        if unit == "°C" or t_key == "1":
            if lbl_low == "gpu temperature":
                prio = 10
            elif "hot spot" in lbl_low or "hotspot" in lbl_low:
                prio = 12
            elif "memory" in lbl_low:
                prio = 14
            else:
                prio = 18
        elif unit.upper() == "W" or t_key == "5":
            prio = 20 if lbl_low in ("gpu power", "total board power") else 25
        elif unit.lower() == "mhz" or t_key == "6":
            prio = 30 if lbl_low in ("gpu clock", "gpu effective clock") else 35
        elif unit == "%" or t_key == "7":
            prio = 40
        else:
            prio = 60
        return "GPU", (prio, lbl_low)

    # 6. Memory (Physical RAM first, DIMM temps middle, Virtual Memory / Page File strictly last)
    if (
        _is_system_sensor(grp)
        or "dimm" in grp.lower()
        or "memory" in grp.lower()
        or any(tok in lbl_low for tok in ("physical memory", "virtual memory", "page file"))
    ):
        if "physical memory used" in lbl_low:
            prio = 10
        elif "physical memory load" in lbl_low:
            prio = 12
        elif "physical memory" in lbl_low:
            prio = 15
        elif "dimm" in grp.lower():
            prio = 25
        elif "virtual memory" in lbl_low:
            prio = 80
        elif "page file" in lbl_low:
            prio = 90
        else:
            prio = 50
        return "Memory", (prio, lbl_low)

    return "Other", (50, lbl_low)


def group_and_sort_hwinfo_summaries(
    hwinfo_summaries: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group and sort captured HWiNFO summary sensors logically by domain category.

    Order: ``CPU`` -> ``GPU`` -> ``12V-2x6 Power`` -> ``Cooling`` -> ``Memory`` -> ``Throttle & Flags`` -> ``Other``.
    """
    if hwinfo_summaries is None:
        return []
    if isinstance(hwinfo_summaries, Mapping):
        pooled = dict(hwinfo_summaries)
    else:
        pooled = aggregate_hwinfo_summaries(hwinfo_summaries)
        if pooled is None:
            return []

    sensors = [dict(s) for s in (pooled.get("sensors") or ()) if isinstance(s, Mapping)]
    if not sensors:
        return []

    buckets: dict[str, list[tuple[tuple[int, str], dict[str, Any]]]] = {c: [] for c in HWINFO_CATEGORY_ORDER}
    for item in sensors:
        cat, skey = _classify_sensor_domain(item)
        buckets[cat].append((skey, item))

    result: list[tuple[str, list[dict[str, Any]]]] = []
    for cat in HWINFO_CATEGORY_ORDER:
        entries = buckets[cat]
        if not entries:
            continue
        entries.sort(key=lambda pair: pair[0])
        result.append((cat, [item for _, item in entries]))
    return result


def extract_hwinfo_device_names(
    hwinfo_summaries: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, str]:
    """Extract clean hardware device names (CPU, GPU, Motherboard) from HWiNFO sensor headers."""
    if hwinfo_summaries is None:
        return {}
    if isinstance(hwinfo_summaries, Mapping):
        pooled = dict(hwinfo_summaries)
    else:
        pooled = aggregate_hwinfo_summaries(hwinfo_summaries)
        if pooled is None:
            return {}

    out: dict[str, str] = {}
    for item in pooled.get("sensors") or ():
        if not isinstance(item, Mapping):
            continue
        grp = str(item.get("group") or "").strip()
        if not grp:
            continue
        up = grp.upper()
        if "cpu" not in out and up.startswith("CPU") and ":" in grp:
            # e.g. "CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced" -> "AMD Ryzen 7 9800X3D"
            parts = [p.strip() for p in grp.split(":") if p.strip()]
            if len(parts) >= 2:
                out["cpu"] = parts[1]
        elif "gpu" not in out and (up.startswith("DGPU") or up.startswith("GPU")) and "ITE IT" not in up and ":" in grp:
            parts = [p.strip() for p in grp.split(":") if p.strip()]
            if len(parts) >= 2:
                out["gpu"] = parts[-1] if len(parts) >= 3 else parts[1]
        elif "motherboard" not in out and any(tok in up for tok in ("NUVOTON", "ITE IT8", "CHIPSET", "ROG ", "MSI ", "GIGABYTE", "ASROCK")) and "GPU" not in up:
            # Strip trailing sensor chip in parens e.g. "ASUS ROG CROSSHAIR X670E HERO (Nuvoton NCT6799D)"
            mobo = re.sub(r"\s*\([^)]*\)\s*$", "", grp).strip()
            if mobo:
                out["motherboard"] = mobo
    return out


def group_sdb_readings_by_sensor(
    sdb_readings: Sequence[SDBReading],
    *,
    active_only: bool = True,
    query: str = "",
) -> list[tuple[str, list[SDBReading]]]:
    """Group SDB readings by trimmed sensor device label, preserving HWiNFO display order."""
    q = str(query or "").strip().lower()
    grouped: dict[str, list[SDBReading]] = {}
    order: list[str] = []

    for r in sdb_readings:
        if active_only and not r.active:
            continue
        if q:
            hay = f"{r.sensor_label} {r.group_label} {r.reading_label} {r.unit} {r.tooltip}".lower()
            if q not in hay:
                continue
        if r.sensor_label not in grouped:
            grouped[r.sensor_label] = []
            order.append(r.sensor_label)
        grouped[r.sensor_label].append(r)

    return [(sname, grouped[sname]) for sname in order]


def aggregate_hwinfo_summaries(
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Pool one or more capture ``summary_json`` dicts into a unified Workbench summary block.

    Used by both Level 2 (pooled across runs) and Level 3 (single run) so summary math
    and throttle detection live in one shared place.
    """
    valid_sums = [s for s in summaries if isinstance(s, Mapping) and isinstance(s.get("sensors"), list)]
    if not valid_sums:
        return None

    acc: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    total_samples = 0
    any_tripped = False
    tripped_labels: list[str] = []
    tripped_seen: set[str] = set()

    for sm in valid_sums:
        try:
            total_samples += int(sm.get("sample_count") or 0)
        except (TypeError, ValueError):
            pass
        if sm.get("any_tripped"):
            any_tripped = True
        for tl in sm.get("tripped_labels") or ():
            s_tl = str(tl).strip()
            if s_tl and s_tl not in tripped_seen:
                tripped_seen.add(s_tl)
                tripped_labels.append(s_tl)

        for item in sm.get("sensors") or ():
            if not isinstance(item, Mapping):
                continue
            sid = str(item.get("id") or item.get("label") or "").strip()
            if not sid:
                continue
            if sid not in acc:
                acc[sid] = {
                    "id": sid,
                    "label": str(item.get("label") or sid),
                    "group": str(item.get("group") or ""),
                    "sub_group": str(item.get("sub_group") or ""),
                    "unit": str(item.get("unit") or ""),
                    "type_key": str(item.get("type_key") or "8"),
                    "is_flag": bool(item.get("is_flag")),
                    "avgs": [],
                    "mins": [],
                    "maxs": [],
                    "tripped": False,
                }
                order.append(sid)
            b = acc[sid]
            if item.get("is_flag"):
                b["is_flag"] = True
            if item.get("tripped"):
                b["tripped"] = True
                any_tripped = True
                lbl = b["label"]
                if lbl not in tripped_seen:
                    tripped_seen.add(lbl)
                    tripped_labels.append(lbl)
            for k_src, k_dst in (("avg", "avgs"), ("min", "mins"), ("max", "maxs")):
                v = item.get(k_src)
                if v is not None:
                    try:
                        fv = float(v)
                        if math.isfinite(fv):
                            b[k_dst].append(fv)
                    except (TypeError, ValueError):
                        pass

    sensors_out: list[dict[str, Any]] = []
    for sid in order:
        b = acc[sid]
        avg_v = round(sum(b["avgs"]) / len(b["avgs"]), 2) if b["avgs"] else None
        min_v = round(min(b["mins"]), 2) if b["mins"] else None
        max_v = round(max(b["maxs"]), 2) if b["maxs"] else None
        sensors_out.append(
            {
                "id": b["id"],
                "label": b["label"],
                "group": b["group"],
                "sub_group": b["sub_group"],
                "unit": b["unit"],
                "type_key": b["type_key"],
                "is_flag": b["is_flag"],
                "avg": avg_v,
                "min": min_v,
                "max": max_v,
                "tripped": b["tripped"],
            }
        )

    if not sensors_out:
        return None

    return {
        "capture_count": len(valid_sums),
        "sample_count": total_samples,
        "any_tripped": any_tripped,
        "tripped_labels": tripped_labels,
        "sensors": sensors_out,
    }


_THERMAL_FLAG_TOKENS: tuple[str, ...] = (
    "thermal",
    "prochot",
    "htc",
    "overheat",
    "tjmax",
    "high temp",
)


def is_thermal_limit_flag(label: str) -> bool:
    """Return True if an HWiNFO throttle/limit flag represents a thermal limit (warrants warning highlight)."""
    low = str(label or "").strip().lower()
    return any(tok in low for tok in _THERMAL_FLAG_TOKENS)


def shorten_limit_flag_label(label: str) -> str:
    """Convert verbose HWiNFO limit/throttle names into crisp display tokens (e.g. 'Power', 'Voltage', 'PROCHOT CPU')."""
    raw = str(label or "").strip()
    low = raw.lower()
    if "prochot cpu" in low:
        return "PROCHOT CPU"
    if "prochot ext" in low:
        return "PROCHOT EXT"
    if "thermal throttling (htc)" in low or "(htc)" in low:
        return "HTC Thermal"
    if "performance limit - thermal" in low or "gpu thermal throttling" in low:
        return "Thermal"
    if "core thermal throttling" in low or "package/ring thermal throttling" in low:
        return "CPU Thermal"
    if "performance limit - power" in low:
        return "Power"
    if "performance limit -" in low and "voltage" in low:
        return "Voltage"
    if "performance limit - utilization" in low:
        return "Utilization"
    if "performance limit -" in low:
        return raw.split("-", 1)[1].strip() or raw
    if "thermal throttling" in low:
        m = re.search(r"\(([^)]+)\)", raw)
        if m:
            return m.group(1).strip()
        return "Thermal"
    return raw


def summarize_hwinfo_limits(
    hwinfo_summaries: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Summarize active HWiNFO throttle/limit flags into compact ``Limits : ...`` metadata.

    Only thermal limits set ``has_thermal = True`` (amber/red highlight); routine GPU Power /
    Voltage boost limits remain neutral white.
    """
    empty: dict[str, Any] = {
        "has_flags": False,
        "flag_count": 0,
        "tripped_short": [],
        "tripped_raw": [],
        "has_thermal": False,
        "text": "",
    }
    if hwinfo_summaries is None:
        return empty
    if isinstance(hwinfo_summaries, Mapping):
        pooled = dict(hwinfo_summaries)
    else:
        pooled = aggregate_hwinfo_summaries(hwinfo_summaries)
        if pooled is None:
            return empty

    sensors = [s for s in (pooled.get("sensors") or ()) if isinstance(s, Mapping)]
    flag_sensors = [
        s for s in sensors if s.get("is_flag") or str(s.get("unit") or "").strip().lower() == "yes/no"
    ]

    tripped_raw: list[str] = []
    seen_raw: set[str] = set()
    for s in flag_sensors:
        if s.get("tripped"):
            lbl = str(s.get("label") or "").strip()
            if lbl and lbl not in seen_raw:
                seen_raw.add(lbl)
                tripped_raw.append(lbl)
    for tl in pooled.get("tripped_labels") or ():
        lbl = str(tl).strip()
        if lbl and lbl not in seen_raw:
            seen_raw.add(lbl)
            tripped_raw.append(lbl)

    has_flags = bool(flag_sensors) or bool(tripped_raw)
    if not has_flags:
        return empty

    # Sort thermal limits first, deduplicate short labels preserving order
    tripped_sorted = sorted(tripped_raw, key=lambda x: (0 if is_thermal_limit_flag(x) else 1))
    tripped_short: list[str] = []
    seen_short: set[str] = set()
    has_thermal = False
    for raw_lbl in tripped_sorted:
        if is_thermal_limit_flag(raw_lbl):
            has_thermal = True
        short = shorten_limit_flag_label(raw_lbl)
        if short and short.lower() not in seen_short:
            seen_short.add(short.lower())
            tripped_short.append(short)

    text = f"Limits : {', '.join(tripped_short)}" if tripped_short else "Limits : None"
    return {
        "has_flags": True,
        "flag_count": max(len(flag_sensors), len(tripped_raw)),
        "tripped_short": tripped_short,
        "tripped_raw": tripped_raw,
        "has_thermal": has_thermal,
        "text": text,
    }
