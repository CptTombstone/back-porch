from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest

from analysis.invariants import classify_present_mode, evaluate_run_present_mode
from capture.overlay_client import (
    NativeOverlayClient,
    OverlayConfig,
    build_mpo_warning_banner,
    build_overlay_case_pills,
    build_overlay_case_title,
    build_overlay_sources,
    build_overlay_state_payload,
    build_overlay_stats_and_warning_from_run,
    build_overlay_stats_from_run,
    check_overlay_availability,
    compare_overlay_version,
    expected_overlay_version,
    list_overlay_monitors,
    load_overlay_release_manifest,
    query_overlay_version,
    resolve_overlay_exe_path,
    resolve_overlay_visibility,
)
from capture.watcher import CaptureSettings
from parsers.presentmon import extract_present_mode_counts_from_csv
from ui.colors import (
    OVERLAY_STAT_COLORS,
    OVERLAY_STATUS_STYLES,
    OVERLAY_WARNING_BANNER_STYLE,
    build_case_pill_specs,
    css_color_to_hex,
)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


class _FakeStdin:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closed = False

    def write(self, text: str) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        for ln in text.splitlines():
            if ln:
                self.lines.append(ln)
        return len(text)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(self, cmd: list[str]) -> None:
        self.cmd = list(cmd)
        self.stdin = _FakeStdin()
        self.returncode: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.terminated = True
        self.returncode = -9


def _sample_case() -> dict[str, Any]:
    return {
        "id": 145,
        "app_title": "Star Citizen",
        "scene_name": "Orison Rooftop",
        "run_count": 2,
        "target_runs_per_case": 4,
        "input_stimulus": "CLICK",
        "tech_stack": [
            {
                "technology_name": "DLSS Super Resolution",
                "vendor": "NVIDIA",
                "stage_category": "RECONSTRUCTION",
                "upscales_frames": 1,
                "scaling_mode": "Quality",
                "model_preset": "K",
            },
            {
                "technology_name": "Smooth Motion",
                "vendor": "NVIDIA",
                "generates_frames": 1,
                "mode": "ON",
            },
        ],
    }


def _make_fake_repo(tmp_path: Path) -> Path:
    exe = tmp_path / "native" / "overlay" / "build" / "backporch-overlay.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")
    return tmp_path


class TestOverlayPayloadAndPills:
    def test_workbench_pill_extraction_matches_shared_builder(self) -> None:
        tc = _sample_case()
        shared = build_case_pill_specs(tc, invariants=None, dark_mode=True, include_run_counter=True)
        overlay_pills = build_overlay_case_pills(tc)

        assert [p["text"] for p in overlay_pills] == [p["text"] for p in shared]
        texts = [p["text"] for p in overlay_pills]
        assert "Orison Rooftop" in texts
        assert any("DLSS-SR" in t and "Quality" in t for t in texts)
        assert any("Smooth Motion" in t for t in texts)
        assert "Run 2/4" in texts

        for p in overlay_pills:
            assert p["bg"].startswith("#") and len(p["bg"]) in (7, 9)
            assert p["border"].startswith("#") and len(p["border"]) in (7, 9)
            assert p["fg"].startswith("#") and len(p["fg"]) in (7, 9)

    def test_css_color_to_hex_handles_rgba_and_hex(self) -> None:
        assert css_color_to_hex("rgba(118, 185, 0, 0.5)") == "#76B90080"
        assert css_color_to_hex("rgb(33, 150, 243)") == "#2196F3"
        assert css_color_to_hex("#abc") == "#AABBCC"
        assert css_color_to_hex("#20c997") == "#20C997"

    def test_state_payloads_idle_armed_capturing_and_saved(self) -> None:
        tc = _sample_case()
        assert build_overlay_case_title(None) == "Back Porch — Standby"
        assert build_overlay_case_title(tc) == "#145 Star Citizen — Smooth Motion"

        # IDLE
        idle = build_overlay_state_payload(status="IDLE", visible=True, armed_tc=None)
        assert idle["type"] == "state"
        assert idle["header"]["status"] == "IDLE"
        assert idle["pills"] == []
        assert idle["progress"]["mode"] == "none"

        # ARMED
        sources = build_overlay_sources(
            capture_source="OSLTT_COMPANION",
            bridge_available=True,
            bridge_state="IDLE",
            osltt_connected=True,
            osltt_state="IDLE",
            hwinfo_enabled=True,
            hwinfo_sensor_count=6,
        )
        armed = build_overlay_state_payload(
            status="ARMED",
            visible=True,
            armed_tc=tc,
            sources=sources,
        )
        assert armed["header"]["status"] == "ARMED"
        assert armed["header"]["status_fg"] == OVERLAY_STATUS_STYLES["ARMED"]["fg"]
        assert len(armed["sources"]) == 3
        assert len(armed["pills"]) >= 4

        # CAPTURING (OSLTT 18/50)
        cap_osltt = build_overlay_state_payload(
            status="CAPTURING",
            visible=True,
            armed_tc=tc,
            progress={
                "mode": "osltt",
                "current": 18,
                "total": 50,
                "fraction": 0.36,
                "label": "18 / 50 shots",
                "sublabel": "Last E2E: 24.1 ms · 0 rejected",
            },
        )
        assert cap_osltt["progress"]["mode"] == "osltt"
        assert cap_osltt["progress"]["current"] == 18
        assert cap_osltt["progress"]["total"] == 50

        # CAPTURING (PresentMon elapsed)
        cap_pm = build_overlay_state_payload(
            status="CAPTURING",
            visible=True,
            armed_tc=tc,
            progress={
                "mode": "presentmon",
                "current": 14,
                "total": 20,
                "fraction": 0.7,
                "label": "Capturing · 14 / 20 s · 1,840 frames",
                "sublabel": "131 FPS · 310 W",
            },
        )
        assert cap_pm["progress"]["mode"] == "presentmon"
        assert "1,840 frames" in cap_pm["progress"]["label"]

        # SAVED (PresentMon + OSLTT combined stats)
        run_summary = {
            "framerate_stats": {"geomean_ft_ms": 13.69, "p99_ft_ms": 21.40},
            "frame_time": {"present_mode": "Hardware Composed: Independent Flip", "avg_ms_until_displayed": 18.2},
            "pc_latency_stats": {"geomean": 19.5},
        }
        osltt_sum = {
            "e2e_avg_ms": 24.1,
            "e2e_min_ms": 20.5,
            "e2e_max_ms": 29.8,
            "valid_shots": 50,
            "total_shots": 50,
        }
        combined_stats = build_overlay_stats_from_run(run_summary, osltt_summary=osltt_sum)
        assert [(s["label"], s["value"]) for s in combined_stats] == [
            ("GEOMEAN", "13.69 ms"),
            ("P99", "21.40 ms"),
            ("E2E", "24.1 ms"),
            ("PRESENT", "HW Indep. Flip"),
        ]

        pm_only = build_overlay_stats_from_run(run_summary)
        assert [s["label"] for s in pm_only] == ["GEOMEAN", "P99", "PC LAT", "PRESENT"]

        osltt_only = build_overlay_stats_from_run(None, osltt_summary=osltt_sum)
        assert [(s["label"], s["value"]) for s in osltt_only] == [
            ("E2E AVG", "24.1 ms"),
            ("MIN / MAX", "20.5 / 29.8"),
            ("VALID", "50 / 50"),
        ]

        saved = build_overlay_state_payload(status="SAVED", visible=True, armed_tc=tc, stats=combined_stats)
        assert saved["header"]["status"] == "SAVED"
        assert saved["warning"] is None
        assert len(saved["stats"]) == 4

    def test_classify_present_mode_ok_warn_and_neutral(self) -> None:
        # Hardware flip / MPO intact -> ok
        for raw, exp_lbl in (
            ("Hardware Composed: Independent Flip", "HW Indep. Flip"),
            ("Hardware: Independent Flip", "HW Indep. Flip"),
            ("Hardware: Legacy Flip", "HW Legacy Flip"),
        ):
            res = classify_present_mode(raw)
            assert res["status"] == "ok", raw
            assert res["short_label"] == exp_lbl

        # Software composition / copy fallback -> warn
        for raw, exp_lbl in (
            ("Composed: Flip", "Composed: Flip"),
            ("Composed: Copy with GPU GDI", "Composed: Copy"),
            ("Composed: Copy with CPU GDI", "Composed: Copy"),
            ("Hardware: Legacy Copy to Front Buffer", "Legacy Copy"),
            ("Hardware: Legacy Copy to front buffer", "Legacy Copy"),
            ("Composed: Composition Atlas", "Composed: Atlas"),
        ):
            res = classify_present_mode(raw)
            assert res["status"] == "warn", raw
            assert res["short_label"] == exp_lbl

        # Neutral
        for raw in (None, "", "   ", "Unknown"):
            res = classify_present_mode(raw)
            assert res["status"] == "neutral", raw

    def test_mixed_run_present_mode_threshold_and_csv_extraction(self) -> None:
        # 2% fallback -> still healthy (ok)
        ok_eval = evaluate_run_present_mode(
            "Hardware Composed: Independent Flip",
            {"Hardware Composed: Independent Flip": 980, "Composed: Flip": 20},
        )
        assert ok_eval["status"] == "ok"
        assert ok_eval["warning_text"] is None

        # 12% fallback -> flagged warn with Mixed MPO label
        warn_eval = evaluate_run_present_mode(
            "Hardware Composed: Independent Flip",
            {"Hardware Composed: Independent Flip": 880, "Composed: Flip": 120},
        )
        assert warn_eval["status"] == "warn"
        assert "Mixed MPO (12% Composed)" in (warn_eval["warning_text"] or "")

        # Fast PresentMode CSV column extraction
        csv_bytes = (
            "Application,PresentMode,MsBetweenPresents\n"
            "Game.exe,Hardware Composed: Independent Flip,8.3\n"
            "Game.exe,Hardware Composed: Independent Flip,8.4\n"
            "Game.exe,Composed: Flip,16.6\n"
        ).encode("utf-8")
        counts = extract_present_mode_counts_from_csv(csv_bytes)
        assert counts == {"Hardware Composed: Independent Flip": 2, "Composed: Flip": 1}

    def test_state_payload_warning_and_stat_value_colors(self) -> None:
        tc = _sample_case()

        # Healthy Hardware Composed: Independent Flip -> warning is None, PRESENT value_color is green
        ok_run = {
            "framerate_stats": {"geomean_ft_ms": 12.50, "p99_ft_ms": 18.20},
            "frame_time": {"present_mode": "Hardware Composed: Independent Flip"},
        }
        ok_stats, ok_warn = build_overlay_stats_and_warning_from_run(ok_run)
        assert ok_warn is None
        ok_present = next(s for s in ok_stats if s["label"] == "PRESENT")
        assert ok_present["value"] == "HW Indep. Flip"
        assert ok_present["value_color"] == OVERLAY_STAT_COLORS["positive"]
        ok_payload = build_overlay_state_payload(status="SAVED", visible=True, armed_tc=tc, stats=ok_stats, warning=ok_warn)
        assert ok_payload["warning"] is None

        # Composed: Flip -> populated amber warning + amber PRESENT value_color
        bad_run = {
            "framerate_stats": {"geomean_ft_ms": 14.10, "p99_ft_ms": 24.80},
            "frame_time": {"present_mode": "Composed: Flip"},
        }
        bad_stats, bad_warn = build_overlay_stats_and_warning_from_run(bad_run)
        assert bad_warn is not None
        assert "MPO FALLBACK" in bad_warn["text"]
        assert "Composed: Flip" in bad_warn["text"]
        assert bad_warn["bg"] == OVERLAY_WARNING_BANNER_STYLE["bg"]
        assert bad_warn["border"] == OVERLAY_WARNING_BANNER_STYLE["border"]
        assert bad_warn["fg"] == OVERLAY_WARNING_BANNER_STYLE["fg"]
        bad_present = next(s for s in bad_stats if s["label"] == "PRESENT")
        assert bad_present["value"] == "Composed: Flip"
        assert bad_present["value_color"] == OVERLAY_STAT_COLORS["warn"]
        bad_payload = build_overlay_state_payload(status="SAVED", visible=True, armed_tc=tc, stats=bad_stats, warning=bad_warn)
        assert bad_payload["warning"] == bad_warn

        assert build_mpo_warning_banner("Hardware: Independent Flip") is None
        assert build_mpo_warning_banner("Composed: Copy with GPU GDI") is not None


class TestOverlayClientLifecycleAndVisibility:
    def test_visibility_state_machine_and_manual_override(self) -> None:
        # always_on + keep_live (and legacy "always")
        assert resolve_overlay_visibility(enabled=True, visibility_mode="always", is_capturing=False, manual_hidden=False) is True
        assert resolve_overlay_visibility(enabled=True, visibility_mode="always", is_capturing=True, manual_hidden=False) is True
        assert resolve_overlay_visibility(enabled=True, visibility_mode="always", is_capturing=False, manual_hidden=True) is False
        assert resolve_overlay_visibility(enabled=False, visibility_mode="always", is_capturing=False, manual_hidden=False) is False

        # legacy auto_cloak_capture -> always_on + auto_cloak
        assert resolve_overlay_visibility(enabled=True, visibility_mode="auto_cloak_capture", is_capturing=False, manual_hidden=False) is True
        assert resolve_overlay_visibility(enabled=True, visibility_mode="auto_cloak_capture", is_capturing=True, manual_hidden=False) is False
        assert resolve_overlay_visibility(enabled=True, visibility_mode="auto_cloak_capture", is_capturing=False, manual_hidden=True) is False

    def test_deduplication_throttling_and_auto_cloak_transitions(self, tmp_path: Path) -> None:
        repo = _make_fake_repo(tmp_path)
        clock = _FakeClock()
        spawned: list[_FakeProc] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
            p = _FakeProc(cmd)
            spawned.append(p)
            return p

        client = NativeOverlayClient(repo_root=repo, popen_factory=fake_popen, clock=clock)
        client.configure(OverlayConfig(enabled=True, monitor_index=0, corner="tr", scale=1.25, visibility_mode="auto_cloak_capture"))
        assert len(spawned) == 1
        proc = spawned[0]
        assert len(proc.stdin.lines) == 1
        cfg_msg = json.loads(proc.stdin.lines[0])
        assert cfg_msg == {"corner": "tr", "monitor": 0, "scale": 1.25, "type": "config", "visible": True}

        # Armed state -> written once
        armed = build_overlay_state_payload(status="ARMED", visible=True, armed_tc=_sample_case())
        assert client.send_state(armed, is_capturing=False) is True
        # Identical payload -> deduplicated (no write)
        assert client.send_state(armed, is_capturing=False) is False
        assert len(proc.stdin.lines) == 2

        # Capture starts under auto_cloak_capture -> immediately sends visible=False (cloaks!)
        cap_1 = build_overlay_state_payload(
            status="CAPTURING",
            visible=True,
            armed_tc=_sample_case(),
            progress={"mode": "presentmon", "current": 1, "total": 20, "fraction": 0.05, "label": "Capturing · 1 s"},
        )
        assert client.send_state(cap_1, is_capturing=True, throttle_key="pm_tick", min_interval_s=1.0) is True
        sent_cap_1 = json.loads(proc.stdin.lines[-1])
        assert sent_cap_1["visible"] is False

        # Continuous PresentMon tick 0.3s later -> throttled
        clock.advance(0.3)
        cap_2 = build_overlay_state_payload(
            status="CAPTURING",
            visible=True,
            armed_tc=_sample_case(),
            progress={"mode": "presentmon", "current": 2, "total": 20, "fraction": 0.10, "label": "Capturing · 2 s"},
        )
        assert client.send_state(cap_2, is_capturing=True, throttle_key="pm_tick", min_interval_s=1.0) is False

        # After 1.0s elapsed -> allowed through
        clock.advance(0.8)
        assert client.send_state(cap_2, is_capturing=True, throttle_key="pm_tick", min_interval_s=1.0) is True

        # Run completes -> SAVED uncloaks immediately (visible=True)
        saved = build_overlay_state_payload(
            status="SAVED",
            visible=True,
            armed_tc=_sample_case(),
            stats=[{"label": "GEOMEAN", "value": "13.69 ms"}],
        )
        assert client.send_state(saved, is_capturing=False) is True
        assert json.loads(proc.stdin.lines[-1])["visible"] is True

        # Manual hotkey hide override -> sends config visible=False, and subsequent state stays hidden
        assert client.toggle_manual_hidden() is False
        assert json.loads(proc.stdin.lines[-1])["visible"] is False
        assert client.send_state(armed, is_capturing=False) is True
        assert json.loads(proc.stdin.lines[-1])["visible"] is False

        # Toggle back visible
        assert client.toggle_manual_hidden() is True
        assert json.loads(proc.stdin.lines[-1])["visible"] is True

        # Clean shutdown sends quit
        client.shutdown()
        assert json.loads(proc.stdin.lines[-1]) == {"type": "quit"}
        assert proc.stdin.closed is True

    def test_settings_roundtrip_and_clamping(self, tmp_path: Path) -> None:
        sp = tmp_path / "lab_settings.json"
        s = CaptureSettings(
            overlay_enabled=True,
            overlay_monitor_index=1,
            overlay_corner="BR",
            overlay_scale=2.5,
            overlay_visibility_mode="auto_cloak_capture",
            overlay_toggle_hotkey="Ctrl+Shift+O",
            overlay_hidden=True,
        )
        assert s.overlay_corner == "br"
        assert s.overlay_scale == 1.75
        assert s.overlay_hidden is True
        s.save(sp)

        loaded = CaptureSettings.load(sp)
        assert loaded.overlay_enabled is True
        assert loaded.overlay_monitor_index == 1
        assert loaded.overlay_corner == "br"
        assert loaded.overlay_scale == 1.75
        assert loaded.overlay_visibility_mode == "always_on"
        assert loaded.overlay_capture_behavior == "auto_cloak"
        assert loaded.overlay_toggle_hotkey == "Ctrl+Shift+O"
        assert loaded.overlay_hidden is True

    def test_overlay_master_toggle_persists_across_restart(self, tmp_path: Path) -> None:
        from capture.watcher import CaptureManager
        from identity import read_settings_file

        repo = _make_fake_repo(tmp_path)
        sp = tmp_path / "lab_settings.json"
        CaptureSettings(
            overlay_enabled=True,
            overlay_monitor_index=0,
            overlay_corner="tl",
            overlay_scale=1.15,
            overlay_visibility_mode="always_on",
            overlay_capture_behavior="auto_cloak",
            overlay_toggle_hotkey="Ctrl+Shift+O",
        ).save(sp)

        spawned_1: list[_FakeProc] = []
        client_1 = NativeOverlayClient(
            repo_root=repo,
            popen_factory=lambda cmd, **_kw: (spawned_1.append(_FakeProc(cmd)) or spawned_1[-1]),
        )
        mgr_1 = CaptureManager(
            settings_path=sp,
            overlay_client=client_1,
            start_overlay_live_stream=False,
            start_health_monitor=False,
        )
        try:
            assert len(spawned_1) == 1
            first_cfg_1 = json.loads(spawned_1[0].stdin.lines[0])
            assert first_cfg_1["visible"] is True

            # Toggle off via master module toggle -> stops process & persists overlay_enabled=False
            assert mgr_1.toggle_overlay_module() is False
            assert mgr_1.settings.overlay_enabled is False
            assert read_settings_file(sp)["overlay_enabled"] is False
            assert json.loads(spawned_1[0].stdin.lines[-1]) == {"type": "quit"}
        finally:
            mgr_1.shutdown()

        # Restart with a fresh CaptureManager + NativeOverlayClient: stays OFF (0 processes spawned)
        spawned_2: list[_FakeProc] = []
        client_2 = NativeOverlayClient(
            repo_root=repo,
            popen_factory=lambda cmd, **_kw: (spawned_2.append(_FakeProc(cmd)) or spawned_2[-1]),
        )
        mgr_2 = CaptureManager(
            settings_path=sp,
            overlay_client=client_2,
            start_overlay_live_stream=False,
            start_health_monitor=False,
        )
        try:
            assert mgr_2.settings.overlay_enabled is False
            assert len(spawned_2) == 0

            # Toggle back ON via host hotkey handler -> launches process with preserved settings
            assert mgr_2.handle_overlay_toggle_hotkey() is True
            assert mgr_2.settings.overlay_enabled is True
            assert read_settings_file(sp)["overlay_enabled"] is True
            assert len(spawned_2) == 1
            assert json.loads(spawned_2[0].stdin.lines[0])["visible"] is True
        finally:
            mgr_2.shutdown()

    def test_release_manifest_schema_and_version_comparison(self, tmp_path: Path) -> None:
        manifest = load_overlay_release_manifest()
        assert manifest is not None
        assert manifest["repo"] == "CptTombstone/back-porch"
        assert manifest["tag"].startswith("overlay-v")
        assert manifest["asset"] == "backporch-overlay.exe"
        assert manifest["checksum_asset"] == "backporch-overlay.exe.sha256"
        assert expected_overlay_version() == manifest["tag"]

        # Missing binary
        missing = compare_overlay_version(None, "overlay-v1.0.0", exists=False)
        assert missing["status"] == "missing"
        assert "install.ps1" in missing["summary"]

        # Matching binary
        matching = compare_overlay_version("overlay-v1.0.0", "overlay-v1.0.0", exists=True)
        assert matching["status"] == "matching"
        assert matching["summary"] == "Ready (overlay-v1.0.0)"

        # Outdated binary
        outdated = compare_overlay_version("overlay-v1.0.0", "overlay-v1.1.0", exists=True)
        assert outdated["status"] == "outdated"
        assert "overlay-v1.0.0 -> overlay-v1.1.0" in outdated["summary"]
        assert "install.ps1" in outdated["summary"]

        # Dev binary
        dev = compare_overlay_version("dev", "overlay-v1.0.0", exists=True)
        assert dev["status"] == "dev"

        # Availability against empty repo root reports missing cleanly
        empty_avail = check_overlay_availability(tmp_path)
        assert empty_avail["available"] is False
        assert empty_avail["version_status"] == "missing"
        assert "install.ps1" in empty_avail["reason"]


@pytest.mark.skipif(sys.platform != "win32" or resolve_overlay_exe_path() is None, reason="Native overlay binary not built")
class TestOverlayBinaryIntegration:
    def test_version_flag_matches_release_manifest(self) -> None:
        exe = resolve_overlay_exe_path()
        assert exe is not None
        expected = expected_overlay_version()
        assert expected is not None

        proc = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == expected
        assert query_overlay_version(exe) == expected

    def test_list_monitors_returns_valid_json(self) -> None:
        monitors = list_overlay_monitors()
        assert isinstance(monitors, list) and len(monitors) >= 1
        first = monitors[0]
        assert first["index"] == 0
        assert first["width"] > 0 and first["height"] > 0
        assert first["dpi"] >= 96
        assert first["primary"] is True

    def test_json_ipc_config_state_and_quit(self) -> None:
        exe = resolve_overlay_exe_path()
        assert exe is not None
        proc = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            assert proc.stdin is not None
            cfg_line = json.dumps(
                {"type": "config", "monitor": 0, "corner": "tl", "scale": 1.15, "visible": True}
            )
            state_payload = build_overlay_state_payload(
                status="CAPTURING",
                visible=True,
                armed_tc=_sample_case(),
                sources=[
                    {"label": "PM Bridge", "state": "Ready", "color": "#69F0AE"},
                    {"label": "OSLTT", "state": "Capturing", "color": "#2196F3"},
                ],
                progress={
                    "mode": "osltt",
                    "current": 18,
                    "total": 50,
                    "fraction": 0.36,
                    "label": "18 / 50 shots",
                    "sublabel": "Last E2E: 24.1 ms · 0 rejected",
                },
                stats=[
                    {"label": "GEOMEAN", "value": "13.69 ms"},
                    {"label": "P99", "value": "21.40 ms"},
                    {"label": "E2E", "value": "24.1 ms"},
                    {"label": "PRESENT", "value": "HW Indep. Flip"},
                ],
            )
            proc.stdin.write(cfg_line + "\n")
            proc.stdin.write(json.dumps(state_payload) + "\n")
            proc.stdin.flush()
            time.sleep(0.25)
            assert proc.poll() is None

            # Send a SAVED state WITH an amber MPO fallback warning + styled PRESENT value_color
            warn_stats, warn_banner = build_overlay_stats_and_warning_from_run(
                {
                    "framerate_stats": {"geomean_ft_ms": 14.10, "p99_ft_ms": 24.80},
                    "frame_time": {"present_mode": "Composed: Flip"},
                }
            )
            warn_payload = build_overlay_state_payload(
                status="SAVED",
                visible=True,
                armed_tc=_sample_case(),
                stats=warn_stats,
                warning=warn_banner,
            )
            proc.stdin.write(json.dumps(warn_payload) + "\n")
            proc.stdin.flush()
            time.sleep(0.25)
            assert proc.poll() is None

            # Send a LIVE state with dual-line min/max frametime graph + frozen graph transition
            live_payload = build_overlay_state_payload(
                status="LIVE",
                visible=True,
                title_override="hl2.exe",
                stats=[
                    {"label": "DISPLAY", "value": "388 · 2.6ms"},
                    {"label": "PRESENT", "value": "392 · 2.5ms"},
                    {"label": "PC LAT", "value": "8.4 ms"},
                    {"label": "MODE", "value": "HW Indep. Flip"},
                ],
                graph={
                    "enabled": True,
                    "frozen": False,
                    "window_s": 6.0,
                    "buckets": 240,
                    "ref_ms": 6.1,
                    "ref_label": "med 6.1 ms",
                    "y_max_ms": 12.2,
                    "y_mid_ms": 6.1,
                    "clipped_peak_ms": 48.2,
                    "clipped_peak_source": "display",
                    "p_min": [6.0] * 240,
                    "p_max": [6.2 if i != 120 else 22.4 for i in range(240)],
                    "d_min": [6.0] * 240,
                    "d_max": [6.2 if i != 120 else 48.2 for i in range(240)],
                },
            )
            for sc in (1.0, 1.15, 1.5):
                proc.stdin.write(
                    json.dumps({"type": "config", "monitor": 0, "corner": "tl", "scale": sc, "visible": True}) + "\n"
                )
                proc.stdin.write(json.dumps(live_payload) + "\n")
                proc.stdin.flush()
                time.sleep(0.12)
                assert proc.poll() is None

            # Verify present-only clip (amber) and clean unclipped states render without error
            pres_clip_payload = dict(live_payload)
            pres_clip_payload["graph"] = {
                **live_payload["graph"],
                "clipped_peak_ms": 20.4,
                "clipped_peak_source": "present",
                "d_max": [6.2] * 240,
            }
            proc.stdin.write(json.dumps(pres_clip_payload) + "\n")
            proc.stdin.flush()
            time.sleep(0.12)
            assert proc.poll() is None

            frozen_payload = dict(live_payload)
            frozen_payload["graph"] = {"enabled": True, "frozen": True}
            proc.stdin.write(json.dumps(frozen_payload) + "\n")
            proc.stdin.flush()
            time.sleep(0.2)
            assert proc.poll() is None

            proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
            proc.stdin.flush()
            _out, err = proc.communicate(timeout=5.0)
            assert proc.returncode == 0, f"Unexpected exit {proc.returncode}: {err}"
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_auto_exit_on_stdin_eof(self) -> None:
        exe = resolve_overlay_exe_path()
        assert exe is not None
        proc = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"type": "config", "monitor": 0, "corner": "tr", "scale": 1.0, "visible": False}) + "\n")
            proc.stdin.flush()
            time.sleep(0.2)
            # Closing stdin simulates parent Python crash/exit -> overlay must exit cleanly
            proc.stdin.close()
            proc.wait(timeout=5.0)
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()
