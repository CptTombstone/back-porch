from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest
from unittest.mock import patch

from capture.hw_snapshot import (
    build_hardware_snapshot,
    clear_smbios_cache,
    collect_hardware_snapshot,
    collect_smbios_snapshot,
    extract_hwinfo_tuning_snapshot,
    parse_smbios_table,
)
from capture.watcher import CaptureManager
from db import (
    get_connection,
    get_hardware_snapshot,
    init_db,
    upsert_hardware_snapshot,
)
from db_merge import export_project_bundle, merge_database
from hwinfo_client import ReadSnapshot, ReadValue, SDBReading, make_reading_id
from identity import save_local_author
import services


def _pack_smbios_struct(struct_type: int, handle: int, body_after_header: bytes, strings: list[str] | None = None) -> bytes:
    """Build a valid DMTF SMBIOS binary structure (4-byte header + body + string table)."""
    length = 4 + len(body_after_header)
    header = struct.pack("<BBH", struct_type, length, handle)
    if not strings:
        tail = b"\x00\x00"
    else:
        tail = b"".join(s.encode("latin-1") + b"\x00" for s in strings) + b"\x00"
    return header + body_after_header + tail


def _make_type0_bios(vendor: str, version: str, release_date: str, handle: int = 0x0000) -> bytes:
    body = bytearray(20)  # total length = 24
    body[0x04 - 4] = 1  # Vendor
    body[0x05 - 4] = 2  # BIOS Version
    body[0x08 - 4] = 3  # BIOS Release Date
    return _pack_smbios_struct(0, handle, bytes(body), [vendor, version, release_date])


def _make_type2_board(manufacturer: str, product: str, version: str, handle: int = 0x0002) -> bytes:
    body = bytearray(11)  # total length = 15
    body[0x04 - 4] = 1
    body[0x05 - 4] = 2
    body[0x06 - 4] = 3
    return _pack_smbios_struct(2, handle, bytes(body), [manufacturer, product, version])


def _make_type4_cpu(
    *,
    socket: str,
    manufacturer: str,
    version: str,
    max_speed_mhz: int,
    core_count: int,
    thread_count: int,
    handle: int = 0x0004,
) -> bytes:
    body = bytearray(44)  # total length = 48 (0x30)
    body[0x04 - 4] = 1  # Socket
    body[0x05 - 4] = 3  # Central Processor
    body[0x07 - 4] = 2  # Manufacturer
    body[0x10 - 4] = 3  # Version
    struct.pack_into("<H", body, 0x14 - 4, max_speed_mhz)
    body[0x18 - 4] = 0x41  # Populated + Enabled
    if core_count < 0xFF:
        body[0x23 - 4] = core_count
    else:
        body[0x23 - 4] = 0xFF
        struct.pack_into("<H", body, 0x2A - 4, core_count)
    if thread_count < 0xFF:
        body[0x25 - 4] = thread_count
    else:
        body[0x25 - 4] = 0xFF
        struct.pack_into("<H", body, 0x2E - 4, thread_count)
    return _pack_smbios_struct(4, handle, bytes(body), [socket, manufacturer, version])


def _make_type17_dimm(
    *,
    size_mb: int,
    device_locator: str = "",
    bank_locator: str = "",
    memory_type_code: int = 0x22,  # DDR5
    rated_mts: int = 0,
    configured_mts: int = 0,
    manufacturer: str = "",
    part_number: str = "",
    use_extended_size: bool = False,
    use_extended_speeds: bool = False,
    handle: int = 0x0011,
) -> bytes:
    total_len = 0x5C if use_extended_speeds else 0x28
    body = bytearray(total_len - 4)
    strings: list[str] = []

    def _add_str(val: str) -> int:
        if not val:
            return 0
        strings.append(val)
        return len(strings)

    if use_extended_size:
        struct.pack_into("<H", body, 0x0C - 4, 0x7FFF)
        struct.pack_into("<I", body, 0x1C - 4, size_mb)
    else:
        struct.pack_into("<H", body, 0x0C - 4, size_mb)

    body[0x10 - 4] = _add_str(device_locator)
    body[0x11 - 4] = _add_str(bank_locator)
    body[0x12 - 4] = memory_type_code

    if use_extended_speeds:
        struct.pack_into("<H", body, 0x15 - 4, 0xFFFF)
        struct.pack_into("<I", body, 0x54 - 4, rated_mts)
    else:
        struct.pack_into("<H", body, 0x15 - 4, rated_mts)

    body[0x17 - 4] = _add_str(manufacturer)
    body[0x1A - 4] = _add_str(part_number)

    if use_extended_speeds:
        struct.pack_into("<H", body, 0x20 - 4, 0xFFFF)
        struct.pack_into("<I", body, 0x58 - 4, configured_mts)
    else:
        struct.pack_into("<H", body, 0x20 - 4, configured_mts)

    return _pack_smbios_struct(17, handle, bytes(body), strings)


def _make_type127_end(handle: int = 0xFEFF) -> bytes:
    return _pack_smbios_struct(127, handle, b"", None)


class TestSmbiosBinaryParser(unittest.TestCase):
    def test_parses_full_synthetic_smbios_table_and_ignores_empty_dimm(self) -> None:
        raw = b"".join(
            [
                _make_type0_bios("American Megatrends Inc.", "2403", "10/14/2025"),
                _make_type2_board("ASUSTeK COMPUTER INC.", "ROG CROSSHAIR X870E HERO", "Rev 1.xx"),
                _make_type4_cpu(
                    socket="AM5",
                    manufacturer="Advanced Micro Devices, Inc.",
                    version="AMD Ryzen 7 9800X3D 8-Core Processor",
                    max_speed_mhz=5225,
                    core_count=8,
                    thread_count=16,
                ),
                # Empty slot (size_mb = 0) MUST be ignored
                _make_type17_dimm(
                    size_mb=0,
                    device_locator="DIMM_A1",
                    bank_locator="BANK 0",
                    memory_type_code=0x02,
                    handle=0x0010,
                ),
                _make_type17_dimm(
                    size_mb=16384,
                    device_locator="DIMM_A2",
                    bank_locator="BANK 0",
                    memory_type_code=0x22,
                    rated_mts=4800,
                    configured_mts=6000,
                    manufacturer="G.Skill",
                    part_number="F5-6000J3038F16G",
                    handle=0x0011,
                ),
                _make_type17_dimm(
                    size_mb=16384,
                    device_locator="DIMM_B2",
                    bank_locator="BANK 1",
                    memory_type_code=0x22,
                    rated_mts=4800,
                    configured_mts=6000,
                    manufacturer="G.Skill",
                    part_number="F5-6000J3038F16G",
                    handle=0x0012,
                ),
                _make_type127_end(),
            ]
        )

        parsed = parse_smbios_table(raw)
        self.assertEqual(parsed["bios_vendor"], "American Megatrends Inc.")
        self.assertEqual(parsed["bios_version"], "2403")
        self.assertEqual(parsed["bios_release_date"], "10/14/2025")
        self.assertEqual(parsed["board_manufacturer"], "ASUSTeK COMPUTER INC.")
        self.assertEqual(parsed["board_product"], "ROG CROSSHAIR X870E HERO")
        self.assertEqual(parsed["board_version"], "Rev 1.xx")
        self.assertEqual(parsed["cpu_socket"], "AM5")
        self.assertEqual(parsed["cpu_manufacturer"], "Advanced Micro Devices, Inc.")
        self.assertEqual(parsed["cpu_version"], "AMD Ryzen 7 9800X3D 8-Core Processor")
        self.assertEqual(parsed["cpu_max_speed_mhz"], 5225)
        self.assertEqual(parsed["cpu_core_count"], 8)
        self.assertEqual(parsed["cpu_thread_count"], 16)

        self.assertEqual(parsed["memory_type"], "DDR5")
        self.assertEqual(parsed["dimm_count"], 2)
        self.assertEqual(parsed["total_ram_gb"], 32)
        self.assertEqual(parsed["configured_ram_mts"], 6000)
        self.assertEqual(len(parsed["dimms"]), 2)
        self.assertEqual(parsed["dimms"][0]["device_locator"], "DIMM_A2")
        self.assertEqual(parsed["dimms"][0]["capacity_gb"], 16)
        self.assertEqual(parsed["dimms"][0]["rated_mts"], 4800)
        self.assertEqual(parsed["dimms"][0]["configured_mts"], 6000)
        self.assertEqual(parsed["dimms"][0]["part_number"], "F5-6000J3038F16G")

    def test_parses_extended_size_and_extended_speed_dimm(self) -> None:
        raw = b"".join(
            [
                _make_type17_dimm(
                    size_mb=65536,  # 64 GB via Extended Size (0x7FFF)
                    device_locator="DIMM_A2",
                    memory_type_code=0x22,
                    rated_mts=5600,
                    configured_mts=7600,
                    manufacturer="SK Hynix",
                    part_number="HMCG94AGBRA",
                    use_extended_size=True,
                    use_extended_speeds=True,
                    handle=0x0020,
                ),
                _make_type127_end(),
            ]
        )
        parsed = parse_smbios_table(raw)
        self.assertEqual(parsed["dimm_count"], 1)
        self.assertEqual(parsed["total_ram_gb"], 64)
        self.assertEqual(parsed["configured_ram_mts"], 7600)
        self.assertEqual(parsed["dimms"][0]["capacity_gb"], 64)
        self.assertEqual(parsed["dimms"][0]["rated_mts"], 5600)
        self.assertEqual(parsed["dimms"][0]["configured_mts"], 7600)

    def test_mixed_speeds_and_empty_buffer_never_fabricate_defaults(self) -> None:
        mixed_raw = b"".join(
            [
                _make_type17_dimm(size_mb=16384, device_locator="A2", configured_mts=4800, handle=1),
                _make_type17_dimm(size_mb=16384, device_locator="B2", configured_mts=6000, handle=2),
                _make_type127_end(),
            ]
        )
        mixed = parse_smbios_table(mixed_raw)
        self.assertEqual(mixed["configured_ram_mts"], {"min": 4800, "max": 6000, "values": [4800, 6000]})

        empty = parse_smbios_table(b"")
        for key in (
            "bios_vendor",
            "bios_version",
            "bios_release_date",
            "board_manufacturer",
            "board_product",
            "cpu_version",
            "dimm_count",
            "total_ram_gb",
            "configured_ram_mts",
        ):
            self.assertIsNone(empty[key], f"Expected None for absent field {key}")
        self.assertEqual(empty["dimms"], [])

    def test_collect_smbios_caches_once_per_process(self) -> None:
        clear_smbios_cache()
        fake = {**parse_smbios_table(b""), "available": True, "bios_version": "1001", "source": "mock"}
        with patch("capture.hw_snapshot.sys.platform", "win32"), patch(
            "capture.hw_snapshot._collect_windows_smbios", return_value=fake
        ) as mock_win:
            first = collect_smbios_snapshot()
            second = collect_smbios_snapshot()
            self.assertEqual(mock_win.call_count, 1)
            self.assertEqual(first["bios_version"], "1001")
            self.assertEqual(second["bios_version"], "1001")

            collect_smbios_snapshot(force_refresh=True)
            self.assertEqual(mock_win.call_count, 2)
        clear_smbios_cache()


class TestHwinfoTuningExtraction(unittest.TestCase):
    def test_amd_read_snapshot_extraction_and_gpu_exclusion(self) -> None:
        def _mk(sensor: str, group: str, reading: str, type_key: str, unit: str, raw_val: str, num_val: float):
            rid = make_reading_id(sensor, group, reading, type_key)
            sdb = SDBReading(
                reading_id=rid,
                raw_sensor=sensor,
                sensor_label=sensor,
                group_path=group,
                group_label=group,
                raw_reading=reading,
                reading_label=reading,
                type_key=type_key,
                unit=unit,
                tooltip="",
                hide=0,
                monitoring=1,
                logging_flag=0,
                active=True,
            )
            rv = ReadValue(
                reading_id=rid,
                raw_sensor=sensor,
                group_path=group,
                raw_reading=reading,
                type_key=type_key,
                raw_value=raw_val,
                value=num_val,
                is_flag=False,
            )
            return rid, sdb, rv

        items = [
            # Decoy GPU memory clock MUST NOT match system mclk_mhz
            _mk("GPU [#0]: NVIDIA GeForce RTX 5090", "Clocks", "GPU Memory Clock", "6", "MHz", "14000.0", 14000.0),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Clocks", "Memory Clock", "6", "MHz", "2999.4", 2999.4),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Clocks", "Memory Controller Clock", "6", "MHz", "2999.4", 2999.4),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Clocks", "Infinity Fabric Clock", "6", "MHz", "1999.7", 1999.7),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Clocks", "Bus Clock", "6", "MHz", "99.98", 99.98),
            _mk("Memory Timings", "Timings", "Tcas", "8", "T", "30", 30.0),
            _mk("Memory Timings", "Timings", "Trcd", "8", "T", "36", 36.0),
            _mk("Memory Timings", "Timings", "Trp", "8", "T", "36", 36.0),
            _mk("Memory Timings", "Timings", "Tras", "8", "T", "76", 76.0),
            _mk("Memory Timings", "Timings", "Trc", "8", "T", "112", 112.0),
            _mk("Memory Timings", "Timings", "Trfc", "8", "T", "500", 500.0),
            _mk("Memory Timings", "Timings", "Command Rate", "8", "", "1T", float("nan")),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Voltages", "CPU NB/SoC Voltage", "2", "V", "1.245", 1.245),
            _mk("Motherboard", "Voltages", "DRAM VDD", "2", "V", "1.400", 1.400),
            _mk("Motherboard", "Voltages", "DRAM VDDQ", "2", "V", "1.400", 1.400),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Limits", "PPT Limit", "5", "W", "162.0", 162.0),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Limits", "TDC Limit", "4", "A", "120.0", 120.0),
            _mk("AMD Ryzen 7 9800X3D: Enhanced", "Limits", "EDC Limit", "4", "A", "180.0", 180.0),
        ]
        sdb_by_id = {rid: sdb for rid, sdb, _ in items}
        snap = ReadSnapshot(
            version=1,
            timestamp_rs_ms=1000.0,
            timestamp_ms=1001.0,
            timestamp_re_ms=1002.0,
            readings={rid: rv for rid, _, rv in items},
        )

        extracted = extract_hwinfo_tuning_snapshot(snap, sdb_by_id=sdb_by_id)
        self.assertTrue(extracted["available"])
        self.assertAlmostEqual(extracted["mclk_mhz"], 2999.4, places=3)
        self.assertAlmostEqual(extracted["uclk_mhz"], 2999.4, places=3)
        self.assertAlmostEqual(extracted["fclk_mhz"], 1999.7, places=3)
        self.assertAlmostEqual(extracted["bclk_mhz"], 99.98, places=3)
        self.assertAlmostEqual(extracted["effective_ram_mts"], 5998.8, places=2)
        self.assertEqual(extracted["uclk_mclk_ratio"], "1:1")
        self.assertEqual(extracted["tcl"], 30)
        self.assertEqual(extracted["trcd"], 36)
        self.assertEqual(extracted["trp"], 36)
        self.assertEqual(extracted["tras"], 76)
        self.assertEqual(extracted["trc"], 112)
        self.assertEqual(extracted["trfc"], 500)
        self.assertEqual(extracted["command_rate"], 1)
        self.assertAlmostEqual(extracted["vsoc_v"], 1.245, places=3)
        self.assertAlmostEqual(extracted["dram_vdd_v"], 1.400, places=3)
        self.assertAlmostEqual(extracted["cpu_ppt_limit_w"], 162.0, places=1)
        self.assertIsNone(extracted["cpu_boost_override_mhz"])
        self.assertEqual(extracted["matched_raw_sensors"]["mclk_mhz"]["value"], 2999.4)
        self.assertEqual(extracted["matched_raw_sensors"]["mclk_mhz"]["unit"], "MHz")

    def test_intel_1_to_2_ratio_and_missing_sensors_are_none(self) -> None:
        sensors = [
            {"sensor": "Intel Core Ultra 9 285K", "label": "Memory Clock", "value": 3600.2, "unit": "MHz"},
            {"sensor": "Intel Core Ultra 9 285K", "label": "Memory Controller Clock", "value": 1800.1, "unit": "MHz"},
            {"sensor": "Intel Core Ultra 9 285K", "label": "VCCSA", "value": 1.185, "unit": "V"},
        ]
        extracted = extract_hwinfo_tuning_snapshot(sensors)
        self.assertEqual(extracted["uclk_mclk_ratio"], "1:2")
        self.assertAlmostEqual(extracted["effective_ram_mts"], 7200.4, places=1)
        self.assertAlmostEqual(extracted["vsoc_v"], 1.185, places=3)
        # Missing sensors must remain explicit None
        for missing_key in ("fclk_mhz", "bclk_mhz", "tcl", "trcd", "trp", "tras", "trc", "trfc", "command_rate"):
            self.assertIsNone(extracted[missing_key], f"Expected None for missing sensor {missing_key}")


class TestHardwareSnapshotHashing(unittest.TestCase):
    def _base_smbios(self, *, configured_mts: int = 6000, bios_version: str = "2403") -> dict:
        raw = b"".join(
            [
                _make_type0_bios("AMI", bios_version, "10/14/2025"),
                _make_type2_board("ASUS", "ROG CROSSHAIR X870E HERO", "Rev 1.xx"),
                _make_type4_cpu(
                    socket="AM5",
                    manufacturer="AMD",
                    version="AMD Ryzen 7 9800X3D",
                    max_speed_mhz=5225,
                    core_count=8,
                    thread_count=16,
                ),
                _make_type17_dimm(
                    size_mb=16384,
                    device_locator="DIMM_A2",
                    memory_type_code=0x22,
                    rated_mts=4800,
                    configured_mts=configured_mts,
                    manufacturer="G.Skill",
                    part_number="F5-6000J3038F16G",
                    handle=1,
                ),
                _make_type17_dimm(
                    size_mb=16384,
                    device_locator="DIMM_B2",
                    memory_type_code=0x22,
                    rated_mts=4800,
                    configured_mts=configured_mts,
                    manufacturer="G.Skill",
                    part_number="F5-6000J3038F16G",
                    handle=2,
                ),
                _make_type127_end(),
            ]
        )
        out = parse_smbios_table(raw)
        out["available"] = True
        return out

    def test_jitter_and_voltage_fluctuations_produce_identical_hash(self) -> None:
        sm = self._base_smbios(configured_mts=6000, bios_version="2403")
        t1 = extract_hwinfo_tuning_snapshot(
            [
                {"sensor": "CPU", "label": "Memory Clock", "value": 2999.4, "unit": "MHz"},
                {"sensor": "CPU", "label": "Memory Controller Clock", "value": 2999.5, "unit": "MHz"},
                {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": 1999.7, "unit": "MHz"},
                {"sensor": "CPU", "label": "CPU NB/SoC Voltage", "value": 1.245, "unit": "V"},
            ]
        )
        t2 = extract_hwinfo_tuning_snapshot(
            [
                {"sensor": "CPU", "label": "Memory Clock", "value": 3000.3, "unit": "MHz"},
                {"sensor": "CPU", "label": "Memory Controller Clock", "value": 3000.2, "unit": "MHz"},
                {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": 2000.2, "unit": "MHz"},
                {"sensor": "CPU", "label": "CPU NB/SoC Voltage", "value": 1.252, "unit": "V"},
            ]
        )

        s1 = build_hardware_snapshot(sm, t1, created_at="2026-12-29T18:00:00+00:00")
        s2 = build_hardware_snapshot(sm, t2, created_at="2026-12-29T19:30:00+00:00")

        self.assertEqual(s1["snapshot_hash"], s2["snapshot_hash"])
        self.assertEqual(s1["config_json"], s2["config_json"])
        self.assertEqual(
            s1["summary_label"],
            "DDR5-6000 (2x16GB) · 3000/3000 (1:1) · FCLK 2000 · BIOS 2403",
        )
        # Raw unrounded readings and voltages remain preserved in raw_sources_json
        self.assertAlmostEqual(s1["raw_sources"]["hwinfo_tuning"]["vsoc_v"], 1.245, places=3)
        self.assertAlmostEqual(s2["raw_sources"]["hwinfo_tuning"]["vsoc_v"], 1.252, places=3)
        self.assertAlmostEqual(s1["raw_sources"]["hwinfo_tuning"]["mclk_mhz"], 2999.4, places=1)
        self.assertAlmostEqual(s2["raw_sources"]["hwinfo_tuning"]["mclk_mhz"], 3000.3, places=1)

    def test_real_config_changes_produce_distinct_hashes(self) -> None:
        base_tn = extract_hwinfo_tuning_snapshot(
            [
                {"sensor": "CPU", "label": "Memory Clock", "value": 3000.0, "unit": "MHz"},
                {"sensor": "CPU", "label": "Memory Controller Clock", "value": 3000.0, "unit": "MHz"},
                {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": 2000.0, "unit": "MHz"},
            ]
        )
        s_6000 = build_hardware_snapshot(self._base_smbios(configured_mts=6000), base_tn)

        # RAM 4800 vs 5600 vs 6000
        s_4800 = build_hardware_snapshot(
            self._base_smbios(configured_mts=4800),
            extract_hwinfo_tuning_snapshot(
                [
                    {"sensor": "CPU", "label": "Memory Clock", "value": 2400.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Memory Controller Clock", "value": 2400.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": 2000.0, "unit": "MHz"},
                ]
            ),
        )
        s_5600 = build_hardware_snapshot(
            self._base_smbios(configured_mts=5600),
            extract_hwinfo_tuning_snapshot(
                [
                    {"sensor": "CPU", "label": "Memory Clock", "value": 2800.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Memory Controller Clock", "value": 2800.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": 2000.0, "unit": "MHz"},
                ]
            ),
        )
        # Flip 1:1 -> 1:2 (UCLK 3000 -> 1500)
        s_1to2 = build_hardware_snapshot(
            self._base_smbios(configured_mts=6000),
            extract_hwinfo_tuning_snapshot(
                [
                    {"sensor": "CPU", "label": "Memory Clock", "value": 3000.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Memory Controller Clock", "value": 1500.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": 2000.0, "unit": "MHz"},
                ]
            ),
        )
        # FCLK 2000 -> 2033 MHz (quantizes to 2035)
        s_fclk2033 = build_hardware_snapshot(
            self._base_smbios(configured_mts=6000),
            extract_hwinfo_tuning_snapshot(
                [
                    {"sensor": "CPU", "label": "Memory Clock", "value": 3000.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Memory Controller Clock", "value": 3000.0, "unit": "MHz"},
                    {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": 2033.0, "unit": "MHz"},
                ]
            ),
        )

        hashes = {
            s_6000["snapshot_hash"],
            s_4800["snapshot_hash"],
            s_5600["snapshot_hash"],
            s_1to2["snapshot_hash"],
            s_fclk2033["snapshot_hash"],
        }
        self.assertEqual(len(hashes), 5)


class TestHardwareSnapshotPersistenceAndMerge(unittest.TestCase):
    def _sample_snapshot(self, configured_mts: int = 6000, fclk_mhz: float = 2000.0) -> dict:
        sm = {
            **parse_smbios_table(
                b"".join(
                    [
                        _make_type0_bios("AMI", "2403", "10/14/2025"),
                        _make_type2_board("ASUS", "X870E HERO", "1.0"),
                        _make_type4_cpu(
                            socket="AM5",
                            manufacturer="AMD",
                            version="AMD Ryzen 7 9800X3D",
                            max_speed_mhz=5225,
                            core_count=8,
                            thread_count=16,
                        ),
                        _make_type17_dimm(
                            size_mb=16384,
                            device_locator="DIMM_A2",
                            memory_type_code=0x22,
                            rated_mts=4800,
                            configured_mts=configured_mts,
                            manufacturer="G.Skill",
                            part_number="F5-6000J3038F16G",
                            handle=1,
                        ),
                        _make_type127_end(),
                    ]
                )
            ),
            "available": True,
        }
        tn = extract_hwinfo_tuning_snapshot(
            [
                {"sensor": "CPU", "label": "Memory Clock", "value": configured_mts / 2.0, "unit": "MHz"},
                {"sensor": "CPU", "label": "Memory Controller Clock", "value": configured_mts / 2.0, "unit": "MHz"},
                {"sensor": "CPU", "label": "Infinity Fabric Clock", "value": fclk_mhz, "unit": "MHz"},
                {"sensor": "CPU", "label": "CPU NB/SoC Voltage", "value": 1.25, "unit": "V"},
            ]
        )
        return build_hardware_snapshot(sm, tn)

    def _seed_project_and_case(self, db_path: Path, settings_path: Path, author_id: str, project_name: str) -> tuple[str, int]:
        save_local_author("Tester", author_id=author_id, settings_path=settings_path)
        init_db(db_path, settings_path=settings_path)
        with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
            app_id = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe"})
            os_id = services.save_operating_system({"type": "Windows", "version": "11 24H2"})
            sys_id = services.save_system_profile({"cpu": "9800X3D", "gpu": "RTX 5090"})
            disp_id = services.save_display(
                {
                    "model": "OLED 240",
                    "display_panel_type": "OLED",
                    "max_refresh_rate": 240,
                    "max_resolution_w": 2560,
                    "max_resolution_h": 1440,
                    "vrr_type": "G-sync-compatible/Freesync",
                }
            )
            pid = services.create_project(project_name)
            cid = services.save_test_case(
                {
                    "project_id": pid,
                    "application_id": app_id,
                    "operating_system_id": os_id,
                    "system_profile_id": sys_id,
                    "display_id": disp_id,
                    "tested_refresh_rate_hz": 240,
                    "tested_v_sync_condition": "OFF",
                    "tested_vrr_condition": 1,
                }
            )
        with get_connection(db_path) as conn:
            p_uid = str(conn.execute("SELECT uid FROM project WHERE id = ?;", (pid,)).fetchone()["uid"])
        return p_uid, cid

    def test_upsert_deduplication_and_run_linking(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_hwsnap_") as tmp:
            root = Path(tmp)
            db_path = root / "lab.db"
            settings_path = root / "settings.json"
            _p_uid, cid = self._seed_project_and_case(db_path, settings_path, "11111111-1111-4111-8111-111111111111", "RAM Tuning")

            snap_a = self._sample_snapshot(configured_mts=6000, fclk_mhz=2000.0)
            snap_a_dup = self._sample_snapshot(configured_mts=6000, fclk_mhz=2000.2)  # Same quantized hash!
            self.assertEqual(snap_a["snapshot_hash"], snap_a_dup["snapshot_hash"])

            with get_connection(db_path) as conn:
                h1 = upsert_hardware_snapshot(conn, snap_a)
                h2 = upsert_hardware_snapshot(conn, snap_a_dup)
                self.assertEqual(h1, h2)
                cnt = int(conn.execute("SELECT COUNT(*) FROM hardware_snapshots;").fetchone()[0])
                self.assertEqual(cnt, 1)
                loaded = get_hardware_snapshot(conn, h1)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded["summary_label"], snap_a["summary_label"])
                self.assertEqual(loaded["config"]["smbios"]["configured_ram_mts"], 6000)

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                run_id = services.import_osltt_direct(
                    cid,
                    file_name="osltt_run1.csv",
                    file_hash="hash-run1",
                    measurements=[
                        {"shot_number": 1, "total_system_input_lag_ms": 28.4},
                        {"shot_number": 2, "total_system_input_lag_ms": 28.7},
                    ],
                    title="Run 1",
                    hardware_snapshot=snap_a,
                )
                run_bundle = services.list_test_runs(cid)

            self.assertEqual(len(run_bundle["runs"]), 1)
            r0 = run_bundle["runs"][0]
            self.assertEqual(r0["id"], run_id)
            self.assertEqual(r0["hw_snapshot_hash"], snap_a["snapshot_hash"])
            self.assertIsNotNone(r0["hardware_snapshot"])
            self.assertEqual(r0["hardware_snapshot"]["summary_label"], snap_a["summary_label"])

    def test_db_merge_and_export_roundtrip_and_legacy_source_compat(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_hwsnap_merge_") as tmp:
            root = Path(tmp)
            src_db = root / "src.db"
            bundle_db = root / "bundle.db"
            dst_db = root / "dst.db"
            legacy_src_db = root / "legacy_src.db"

            p_uid, cid = self._seed_project_and_case(
                src_db, root / "s_src.json", "22222222-2222-4222-8222-222222222222", "DDR5 Sweep"
            )
            snap_6000 = self._sample_snapshot(configured_mts=6000, fclk_mhz=2000.0)
            snap_6400 = self._sample_snapshot(configured_mts=6400, fclk_mhz=2133.0)
            self.assertNotEqual(snap_6000["snapshot_hash"], snap_6400["snapshot_hash"])

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(src_db)):
                services.import_osltt_direct(
                    cid,
                    file_name="r6000.csv",
                    file_hash="fh-6000",
                    measurements=[{"shot_number": 1, "total_system_input_lag_ms": 25.0}],
                    title="DDR5-6000 Run",
                    hardware_snapshot=snap_6000,
                )
                services.import_osltt_direct(
                    cid,
                    file_name="r6400.csv",
                    file_hash="fh-6400",
                    measurements=[{"shot_number": 1, "total_system_input_lag_ms": 24.1}],
                    title="DDR5-6400 Run",
                    hardware_snapshot=snap_6400,
                )

            # 1. Export slim project bundle -> verify both snapshots exported
            exp = export_project_bundle(src_db, bundle_db, [p_uid])
            self.assertEqual(exp.hw_snapshots_exported, 2)
            with get_connection(bundle_db) as conn:
                b_snaps = {
                    str(r["snapshot_hash"])
                    for r in conn.execute("SELECT snapshot_hash FROM hardware_snapshots;").fetchall()
                }
                b_runs = {
                    str(r["title"]): str(r["hw_snapshot_hash"])
                    for r in conn.execute("SELECT title, hw_snapshot_hash FROM test_run;").fetchall()
                }
            self.assertEqual(b_snaps, {snap_6000["snapshot_hash"], snap_6400["snapshot_hash"]})
            self.assertEqual(b_runs["DDR5-6000 Run"], snap_6000["snapshot_hash"])
            self.assertEqual(b_runs["DDR5-6400 Run"], snap_6400["snapshot_hash"])

            # 2. Merge bundle into fresh destination DB (and re-merge idempotently)
            save_local_author("Receiver", author_id="33333333-3333-4333-8333-333333333333", settings_path=root / "s_dst.json")
            init_db(dst_db, settings_path=root / "s_dst.json")
            rep1 = merge_database(dst_db, bundle_db)
            self.assertEqual(rep1.hw_snapshots_added, 2)
            self.assertEqual(rep1.runs_added, 2)

            rep2 = merge_database(dst_db, bundle_db)
            self.assertEqual(rep2.hw_snapshots_added, 0)
            self.assertEqual(rep2.runs_added, 0)

            with get_connection(dst_db) as conn:
                self.assertEqual(int(conn.execute("SELECT COUNT(*) FROM hardware_snapshots;").fetchone()[0]), 2)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

            # 3. Backward compatibility: merge an older source DB lacking hardware_snapshots & hw_snapshot_hash
            _leg_uid, leg_cid = self._seed_project_and_case(
                legacy_src_db, root / "s_leg.json", "44444444-4444-4444-8444-444444444444", "Legacy Project"
            )
            with patch.object(services, "get_connection", side_effect=lambda: get_connection(legacy_src_db)):
                services.import_osltt_direct(
                    leg_cid,
                    file_name="legacy_run.csv",
                    file_hash="fh-legacy",
                    measurements=[{"shot_number": 1, "total_system_input_lag_ms": 30.0}],
                    title="Legacy Run",
                )
            # Strip hardware_snapshots table and test_run.hw_snapshot_hash column to simulate pre-feature DB
            with closing(sqlite3.connect(legacy_src_db)) as raw_conn:
                raw_conn.execute("PRAGMA foreign_keys = OFF;")
                raw_conn.execute("DROP INDEX IF EXISTS idx_test_run_hw_snapshot;")
                raw_conn.execute("ALTER TABLE test_run DROP COLUMN hw_snapshot_hash;")
                raw_conn.execute("DROP TABLE IF EXISTS hardware_snapshots;")
                raw_conn.commit()

            rep_leg = merge_database(dst_db, legacy_src_db)
            self.assertEqual(rep_leg.projects_added, 1)
            self.assertEqual(rep_leg.runs_added, 1)
            self.assertEqual(rep_leg.hw_snapshots_added, 0)
            with get_connection(dst_db) as conn:
                leg_row = conn.execute(
                    "SELECT hw_snapshot_hash FROM test_run WHERE title = 'Legacy Run';"
                ).fetchone()
                self.assertIsNotNone(leg_row)
                self.assertIsNone(leg_row["hw_snapshot_hash"])
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

    def test_capture_manager_fails_soft_if_snapshot_collection_raises(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_hwsnap_cm_") as tmp:
            cm = CaptureManager(
                settings_path=Path(tmp) / "settings.json",
                start_health_monitor=False,
            )
            try:
                with patch("capture.watcher.collect_hardware_snapshot", side_effect=RuntimeError("boom")):
                    self.assertIsNone(cm._collect_hardware_snapshot_safe())
            finally:
                cm.shutdown()


if __name__ == "__main__":
    unittest.main()
