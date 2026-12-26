from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nicegui import app

import main as app_main


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestNativeModeConfig(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_settings = dict(app.native.settings)
        self._orig_window_args = dict(app.native.window_args)
        self._orig_start_args = dict(app.native.start_args)

    def tearDown(self) -> None:
        app.native.settings.clear()
        app.native.settings.update(self._orig_settings)
        app.native.window_args.clear()
        app.native.window_args.update(self._orig_window_args)
        app.native.start_args.clear()
        app.native.start_args.update(self._orig_start_args)

    def test_bare_import_is_spawn_safe_and_configures_native(self) -> None:
        """Importing main.py must configure app.native at module level without side effects."""
        probe = (
            "import os, sys\n"
            "import db, catalog_sync, capture.watcher, nicegui.ui as ng_ui\n"
            "calls = []\n"
            "db.init_db = lambda *a, **kw: calls.append(('init_db', a, kw))\n"
            "catalog_sync.sync_catalog_db = lambda *a, **kw: calls.append(('sync_catalog_db', a, kw))\n"
            "capture.watcher.get_capture_manager = lambda *a, **kw: calls.append(('get_capture_manager', a, kw))\n"
            "ng_ui.run = lambda *a, **kw: calls.append(('ui.run', a, kw))\n"
            "import main\n"
            "from nicegui import app\n"
            "assert calls == [], f'Unexpected top-level side effects on import: {calls}'\n"
            "assert app.native.settings.get('ALLOW_DOWNLOADS') is True\n"
            "assert app.native.window_args.get('resizable') is True\n"
            "assert app.native.window_args.get('min_size') == (1100, 720)\n"
            "if sys.platform.startswith('linux'):\n"
            "    assert app.native.start_args.get('gui') == 'qt'\n"
            "print('SPAWN_SAFE_OK')\n"
        )
        env = dict(os.environ)
        env.pop("BACK_PORCH_DEVTOOLS", None)
        env.pop("LATENCY_LAB_DEVTOOLS", None)
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("SPAWN_SAFE_OK", proc.stdout)

    def test_configure_native_app_linux_sets_qt_gui(self) -> None:
        app_main.configure_native_app(platform_name="linux", devtools=False)
        self.assertIs(app.native.settings["ALLOW_DOWNLOADS"], True)
        self.assertIs(app.native.window_args["resizable"], True)
        self.assertEqual(app.native.window_args["min_size"], (1100, 720))
        self.assertEqual(app.native.start_args.get("gui"), "qt")
        self.assertNotIn("debug", app.native.start_args)

    def test_configure_native_app_windows_and_devtools(self) -> None:
        app_main.configure_native_app(platform_name="win32", devtools=True)
        self.assertNotIn("gui", app.native.start_args)
        self.assertIs(app.native.start_args.get("debug"), True)

        with patch.dict(os.environ, {"BACK_PORCH_DEVTOOLS": "1"}, clear=False):
            app_main.configure_native_app(platform_name="win32")
            self.assertIs(app.native.start_args.get("debug"), True)

        with patch.dict(os.environ, {"BACK_PORCH_DEVTOOLS": "0", "LATENCY_LAB_DEVTOOLS": "0"}, clear=False):
            app_main.configure_native_app(platform_name="win32")
            self.assertNotIn("debug", app.native.start_args)


class TestCanUseNativeMode(unittest.TestCase):
    def test_windows_available_and_missing(self) -> None:
        ok, reason = app_main.can_use_native_mode(platform_name="win32", import_fn=lambda name: object())
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        def _missing_webview(name: str) -> object:
            raise ModuleNotFoundError(f"No module named '{name}'")

        ok, reason = app_main.can_use_native_mode(platform_name="win32", import_fn=_missing_webview)
        self.assertFalse(ok)
        self.assertIn("pywebview", reason)

    def test_linux_requires_pyside6_qtwebengine(self) -> None:
        def _only_webview(name: str) -> object:
            if name == "webview":
                return object()
            raise ModuleNotFoundError(f"No module named '{name}'")

        ok, reason = app_main.can_use_native_mode(platform_name="linux", import_fn=_only_webview)
        self.assertFalse(ok)
        self.assertIn("PySide6", reason)

        ok_all, reason_all = app_main.can_use_native_mode(platform_name="linux", import_fn=lambda name: object())
        self.assertTrue(ok_all)
        self.assertEqual(reason_all, "ok")


class TestCliAndModeResolution(unittest.TestCase):
    def _clean_env(self) -> dict[str, str]:
        return {
            "BACK_PORCH_BROWSER": "",
            "LATENCY_LAB_BROWSER": "",
            "BACK_PORCH_DEVTOOLS": "",
            "LATENCY_LAB_DEVTOOLS": "",
            "BACK_PORCH_RELOAD": "",
            "LATENCY_LAB_RELOAD": "",
        }

    def test_default_prefers_native_when_available(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            args = app_main.parse_cli_args([])
            cfg = app_main.resolve_launch_config(
                args,
                platform_name="win32",
                native_check=lambda: (True, "ok"),
                port_available_fn=lambda _h, _p: True,
            )
        self.assertTrue(cfg.native)
        self.assertEqual(cfg.port, 8080)
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.window_size, (1480, 920))
        self.assertFalse(cfg.reload)
        self.assertFalse(cfg.devtools)
        self.assertIsNone(cfg.fallback_reason)
        self.assertEqual(cfg.favicon.name if cfg.favicon else "", "favicon.ico")

    def test_default_falls_back_to_browser_when_unavailable(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            args = app_main.parse_cli_args([])
            cfg = app_main.resolve_launch_config(
                args,
                platform_name="win32",
                native_check=lambda: (False, "pywebview missing"),
            )
        self.assertFalse(cfg.native)
        self.assertEqual(cfg.fallback_reason, "pywebview missing")
        self.assertIsNone(cfg.window_size)
        self.assertEqual(cfg.port, 8080)
        self.assertEqual(cfg.favicon.name if cfg.favicon else "", "favicon.svg")

    def test_explicit_native_raises_when_unavailable(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            args = app_main.parse_cli_args(["--native"])
            with self.assertRaises(RuntimeError):
                app_main.resolve_launch_config(
                    args,
                    platform_name="win32",
                    native_check=lambda: (False, "pywebview missing"),
                )

    def test_browser_flag_and_env_var(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            args = app_main.parse_cli_args(["--browser", "--port", "9090"])
            cfg = app_main.resolve_launch_config(args, native_check=lambda: (True, "ok"))
        self.assertFalse(cfg.native)
        self.assertEqual(cfg.port, 9090)
        self.assertIsNone(cfg.window_size)

        env = {**self._clean_env(), "BACK_PORCH_BROWSER": "1"}
        with patch.dict(os.environ, env, clear=False):
            cfg_env = app_main.resolve_launch_config(
                app_main.parse_cli_args([]),
                native_check=lambda: (True, "ok"),
            )
            self.assertFalse(cfg_env.native)

            # Explicit --native overrides BACK_PORCH_BROWSER=1
            cfg_override = app_main.resolve_launch_config(
                app_main.parse_cli_args(["--native"]),
                native_check=lambda: (True, "ok"),
                port_available_fn=lambda _h, _p: True,
            )
            self.assertTrue(cfg_override.native)

    def test_reload_forced_false_in_native_mode(self) -> None:
        env = {**self._clean_env(), "BACK_PORCH_RELOAD": "1"}
        with patch.dict(os.environ, env, clear=False):
            cfg_native = app_main.resolve_launch_config(
                app_main.parse_cli_args(["--native", "--reload"]),
                native_check=lambda: (True, "ok"),
                port_available_fn=lambda _h, _p: True,
            )
            self.assertTrue(cfg_native.native)
            self.assertFalse(cfg_native.reload)

            cfg_browser = app_main.resolve_launch_config(
                app_main.parse_cli_args(["--browser"]),
                native_check=lambda: (True, "ok"),
            )
            self.assertFalse(cfg_browser.native)
            self.assertTrue(cfg_browser.reload)

        with patch.dict(os.environ, self._clean_env(), clear=False):
            cfg_browser_flag = app_main.resolve_launch_config(
                app_main.parse_cli_args(["--browser", "--reload"]),
                native_check=lambda: (True, "ok"),
            )
            self.assertTrue(cfg_browser_flag.reload)

    def test_native_port_busy_falls_back_to_open_port(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            args = app_main.parse_cli_args(["--port", "8080"])
            cfg = app_main.resolve_launch_config(
                args,
                native_check=lambda: (True, "ok"),
                port_available_fn=lambda _h, _p: False,
                find_open_port_fn=lambda: 8123,
            )
        self.assertTrue(cfg.native)
        self.assertEqual(cfg.port, 8123)
        self.assertIsNotNone(cfg.port_fallback_note)
        self.assertIn("8123", cfg.port_fallback_note or "")

    def test_devtools_flag_sets_env_before_ui_run(self) -> None:
        captured: dict[str, object] = {}

        def _fake_run(**kwargs: object) -> None:
            captured["kwargs"] = kwargs
            captured["env_devtools"] = os.environ.get("BACK_PORCH_DEVTOOLS")
            captured["start_debug"] = app.native.start_args.get("debug")

        orig_settings = dict(app.native.settings)
        orig_window = dict(app.native.window_args)
        orig_start = dict(app.native.start_args)
        try:
            with patch.dict(os.environ, self._clean_env(), clear=False):
                with patch.object(app_main, "can_use_native_mode", return_value=(True, "ok")), \
                     patch.object(app_main, "_is_port_available", return_value=True), \
                     patch.object(app_main.ui, "run", side_effect=_fake_run):
                    rc = app_main.main(["--native", "--devtools"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["env_devtools"], "1")
            self.assertIs(captured["start_debug"], True)
            kwargs = captured["kwargs"]
            assert isinstance(kwargs, dict)
            self.assertIs(kwargs["native"], True)
            self.assertIs(kwargs["reload"], False)
            self.assertEqual(kwargs["window_size"], (1480, 920))
            self.assertEqual(kwargs["host"], "127.0.0.1")
        finally:
            app.native.settings.clear()
            app.native.settings.update(orig_settings)
            app.native.window_args.clear()
            app.native.window_args.update(orig_window)
            app.native.start_args.clear()
            app.native.start_args.update(orig_start)

    def test_mutually_exclusive_flags_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            app_main.parse_cli_args(["--native", "--browser"])

    def test_webview_gpu_cli_flag_and_env(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            args_default = app_main.parse_cli_args([])
            self.assertFalse(args_default.webview_gpu)

            args_gpu = app_main.parse_cli_args(["--webview-gpu"])
            self.assertTrue(args_gpu.webview_gpu)
            cfg_gpu = app_main.resolve_launch_config(
                args_gpu,
                platform_name="win32",
                native_check=lambda: (True, "ok"),
                port_available_fn=lambda _h, _p: True,
            )
            self.assertTrue(cfg_gpu.webview_gpu)

        captured: dict[str, object] = {}

        def _fake_run(**kwargs: object) -> None:
            captured["env_gpu"] = os.environ.get("BACK_PORCH_WEBVIEW_GPU")
            captured["wv2_args"] = os.environ.get("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")

        orig_settings = dict(app.native.settings)
        orig_window = dict(app.native.window_args)
        orig_start = dict(app.native.start_args)
        orig_added = app_main._WE_ADDED_WEBVIEW2_DISABLE_GPU
        try:
            env = {
                **self._clean_env(),
                "BACK_PORCH_WEBVIEW_GPU": "",
                "LATENCY_LAB_WEBVIEW_GPU": "",
                "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS": "--proxy-server=http://127.0.0.1:9999 --disable-gpu",
            }
            with patch.dict(os.environ, env, clear=False):
                app_main._WE_ADDED_WEBVIEW2_DISABLE_GPU = True
                with patch.object(app_main, "can_use_native_mode", return_value=(True, "ok")), \
                     patch.object(app_main, "_is_port_available", return_value=True), \
                     patch.object(app_main.ui, "run", side_effect=_fake_run):
                    rc = app_main.main(["--native", "--webview-gpu"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["env_gpu"], "1")
            self.assertEqual(captured["wv2_args"], "--proxy-server=http://127.0.0.1:9999")
        finally:
            app_main._WE_ADDED_WEBVIEW2_DISABLE_GPU = orig_added
            app.native.settings.clear()
            app.native.settings.update(orig_settings)
            app.native.window_args.clear()
            app.native.window_args.update(orig_window)
            app.native.start_args.clear()
            app.native.start_args.update(orig_start)


class TestWebView2AndPythonwGuards(unittest.TestCase):
    def test_configure_webview2_env_windows_defaults_and_preserves_custom_args(self) -> None:
        env: dict[str, str] = {}
        res = app_main.configure_webview2_env(enable_gpu=False, platform_name="win32", env=env)
        self.assertEqual(res, "--disable-gpu")
        self.assertEqual(env["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"], "--disable-gpu")

        # Idempotent: does not duplicate --disable-gpu
        res2 = app_main.configure_webview2_env(enable_gpu=False, platform_name="win32", env=env)
        self.assertEqual(res2, "--disable-gpu")
        self.assertEqual(env["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"].split().count("--disable-gpu"), 1)

        # Preserves existing custom arguments without clobbering
        env_custom = {"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS": "--lang=en-US --autoplay-policy=no-user-gesture-required"}
        res3 = app_main.configure_webview2_env(enable_gpu=False, platform_name="win32", env=env_custom)
        self.assertEqual(
            res3,
            "--lang=en-US --autoplay-policy=no-user-gesture-required --disable-gpu",
        )
        self.assertEqual(env_custom["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"], res3)

    def test_configure_webview2_env_opt_out_and_non_windows_noop(self) -> None:
        # Opt-out via enable_gpu=True
        env_flag: dict[str, str] = {"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS": "--lang=en-US"}
        res_flag = app_main.configure_webview2_env(enable_gpu=True, platform_name="win32", env=env_flag)
        self.assertEqual(res_flag, "--lang=en-US")
        self.assertNotIn("--disable-gpu", env_flag["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"])

        # Opt-out via BACK_PORCH_WEBVIEW_GPU=1
        env_var: dict[str, str] = {"BACK_PORCH_WEBVIEW_GPU": "1"}
        res_env = app_main.configure_webview2_env(enable_gpu=False, platform_name="win32", env=env_var)
        self.assertIsNone(res_env)
        self.assertNotIn("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", env_var)

        # Non-Windows platforms are no-ops
        for plat in ("linux", "darwin"):
            env_other: dict[str, str] = {}
            res_other = app_main.configure_webview2_env(enable_gpu=False, platform_name=plat, env=env_other)
            self.assertIsNone(res_other)
            self.assertNotIn("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", env_other)

    def test_pythonw_none_stdio_fallback_attaches_non_tty_append_stream(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_stdio_test_") as tmp:
            log_path = Path(tmp) / "back_porch.log"
            log_path.write_text("existing-line\n", encoding="utf-8")

            orig_stdout = sys.stdout
            orig_stderr = sys.stderr
            orig_stream = app_main._STDIO_LOG_STREAM
            opened = None
            try:
                sys.stdout = None  # type: ignore[assignment]
                sys.stderr = None  # type: ignore[assignment]
                opened = app_main.ensure_stdio_streams(log_path=log_path)
                self.assertIsNotNone(opened)
                self.assertIs(sys.stdout, opened)
                self.assertIs(sys.stderr, opened)
                self.assertFalse(sys.stdout.isatty())
                self.assertFalse(sys.stderr.isatty())
                print("hello-from-pythonw")
                print("err-from-pythonw", file=sys.stderr)
                sys.stdout.flush()
            finally:
                sys.stdout = orig_stdout
                sys.stderr = orig_stderr
                app_main._STDIO_LOG_STREAM = orig_stream
                if opened is not None:
                    opened.close()

            text = log_path.read_text(encoding="utf-8")
            self.assertIn("existing-line", text)
            self.assertIn("hello-from-pythonw", text)
            self.assertIn("err-from-pythonw", text)


class TestPackagingAndShutdown(unittest.TestCase):
    def test_shutdown_capture_manager_noop_when_uninitialized(self) -> None:
        import capture.watcher as cw

        with patch.object(cw, "_MANAGER", None), patch.object(cw, "CaptureManager") as mock_cls:
            cw.shutdown_capture_manager()
            mock_cls.assert_not_called()

    def test_launchers_and_requirements(self) -> None:
        run_bat = (REPO_ROOT / "run.bat").read_text(encoding="utf-8")
        self.assertIn("pythonw.exe", run_bat)
        self.assertIn("python.exe", run_bat)
        self.assertIn("--console", run_bat)
        self.assertIn('start ""', run_bat)

        run_sh_bytes = (REPO_ROOT / "run.sh").read_bytes()
        self.assertNotIn(b"\r", run_sh_bytes, "run.sh must use LF line endings for Linux/macOS")
        self.assertIn(b'main.py "$@"', run_sh_bytes)

        req = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn('pywebview>=5.3; sys_platform != "linux"', req)
        self.assertIn('pywebview[pyside6]>=5.3; sys_platform == "linux"', req)

        install_ps1 = (REPO_ROOT / "install.ps1").read_bytes()
        self.assertTrue(all(b < 128 for b in install_ps1), "install.ps1 must remain pure ASCII")
        self.assertIn(b"pywebview", install_ps1)
        self.assertIn(b"SkipShortcut", install_ps1)
        self.assertIn(b"Invoke-CreateDesktopShortcut", install_ps1)
        self.assertIn(b"Back Porch.lnk", install_ps1)

        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("back_porch.log", gitignore)

        self.assertTrue((REPO_ROOT / "static" / "favicon.ico").is_file())


if __name__ == "__main__":
    unittest.main()
