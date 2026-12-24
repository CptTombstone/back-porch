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

    # --- System / Memory ---
    # 12. Physical Memory Load (fallback: Physical Memory Used)
    _add(
        _find_first_match(
            active,
            sensor_pred=_is_system_sensor,
            label_patterns=(
                r"^Physical\s*Memory\s*Load$",
                r"^Physical\s*Memory\s*Used$",
                r"^Virtual\s*Memory\s*Load$",
            ),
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
