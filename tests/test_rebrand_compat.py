from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import db
import services


class TestResolveDbPath(unittest.TestCase):
    def _clean_env(self) -> dict[str, str]:
        return {
            k: v
            for k, v in os.environ.items()
            if k not in ("BACK_PORCH_DB", "LATENCY_LAB_DB")
        }

    def test_fresh_directory_defaults_to_back_porch_db(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_compat_fresh_") as td:
            root = Path(td)
            with patch.dict(os.environ, self._clean_env(), clear=True):
                resolved = db.resolve_db_path(root)
            self.assertEqual(resolved, root / "back_porch.db")
            self.assertFalse((root / "back_porch.db").exists())
            self.assertFalse((root / "latency_lab.db").exists())

    def test_legacy_latency_lab_db_fallback_is_non_destructive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_compat_legacy_") as td:
            root = Path(td)
            legacy_db = root / "latency_lab.db"
            legacy_db.write_bytes(b"")

            with patch.dict(os.environ, self._clean_env(), clear=True):
                with self.assertLogs("back_porch.db", level=logging.INFO) as cm:
                    resolved = db.resolve_db_path(root)

            self.assertEqual(resolved, legacy_db)
            self.assertTrue(legacy_db.exists())
            self.assertFalse((root / "back_porch.db").exists())
            self.assertTrue(any("legacy" in msg.lower() and "latency_lab.db" in msg for msg in cm.output))

    def test_prefers_back_porch_db_when_both_exist(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_compat_both_") as td:
            root = Path(td)
            primary_db = root / "back_porch.db"
            legacy_db = root / "latency_lab.db"
            primary_db.write_bytes(b"")
            legacy_db.write_bytes(b"")

            with patch.dict(os.environ, self._clean_env(), clear=True):
                resolved = db.resolve_db_path(root)

            self.assertEqual(resolved, primary_db)
            self.assertTrue(legacy_db.exists())

    def test_env_var_precedence_back_porch_over_legacy_and_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_compat_env_") as td:
            root = Path(td)
            (root / "back_porch.db").write_bytes(b"")
            (root / "latency_lab.db").write_bytes(b"")
            custom_bp = root / "custom_bp.db"
            custom_ll = root / "custom_ll.db"

            # Explicit BACK_PORCH_DB overrides LATENCY_LAB_DB and local files
            env_both = {
                **self._clean_env(),
                "BACK_PORCH_DB": str(custom_bp),
                "LATENCY_LAB_DB": str(custom_ll),
            }
            with patch.dict(os.environ, env_both, clear=True):
                self.assertEqual(db.resolve_db_path(root), custom_bp)

            # Legacy LATENCY_LAB_DB works when BACK_PORCH_DB is unset
            env_legacy = {
                **self._clean_env(),
                "LATENCY_LAB_DB": str(custom_ll),
            }
            with patch.dict(os.environ, env_legacy, clear=True):
                self.assertEqual(db.resolve_db_path(root), custom_ll)

            # Whitespace-only BACK_PORCH_DB falls back to LATENCY_LAB_DB
            env_blank = {
                **self._clean_env(),
                "BACK_PORCH_DB": "   ",
                "LATENCY_LAB_DB": str(custom_ll),
            }
            with patch.dict(os.environ, env_blank, clear=True):
                self.assertEqual(db.resolve_db_path(root), custom_ll)

    def test_init_db_and_get_connection_honor_back_porch_db_env(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_compat_conn_") as td:
            target_db = Path(td) / "env_target.db"
            env = {**self._clean_env(), "BACK_PORCH_DB": str(target_db)}
            with patch.dict(os.environ, env, clear=True):
                db.init_db()
                with db.get_connection() as conn:
                    ver = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            self.assertEqual(ver, db.EXPECTED_SCHEMA_VERSION)
            self.assertTrue(target_db.exists())


class TestEnvVarFallback(unittest.TestCase):
    def _clean_env(self) -> dict[str, str]:
        return {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("BACK_PORCH_") and not k.startswith("LATENCY_LAB_")
        }

    def test_get_env_var_prefers_back_porch_and_falls_back_to_legacy(self) -> None:
        base = self._clean_env()

        with patch.dict(os.environ, base, clear=True):
            self.assertEqual(db.get_env_var("RELOAD"), "")
            self.assertEqual(db.get_env_var("RELOAD", "fallback"), "fallback")
            self.assertFalse(db.get_env_bool("RELOAD", default=False))

        with patch.dict(os.environ, {**base, "LATENCY_LAB_RELOAD": "1"}, clear=True):
            self.assertEqual(db.get_env_var("RELOAD"), "1")
            self.assertTrue(db.get_env_bool("RELOAD", default=False))

        with patch.dict(
            os.environ,
            {**base, "BACK_PORCH_RELOAD": "0", "LATENCY_LAB_RELOAD": "1"},
            clear=True,
        ):
            self.assertEqual(db.get_env_var("RELOAD"), "0")
            self.assertFalse(db.get_env_bool("RELOAD", default=True))

        with patch.dict(
            os.environ,
            {**base, "BACK_PORCH_RELOAD": "true", "LATENCY_LAB_RELOAD": "0"},
            clear=True,
        ):
            self.assertTrue(db.get_env_bool("RELOAD", default=False))

    def test_profile_env_flag_supports_back_porch_and_legacy_alias(self) -> None:
        base = self._clean_env()

        with patch.dict(os.environ, {**base, "BACK_PORCH_PROFILE": "1"}, clear=True):
            with self.assertLogs("latency_lab.profile", level=logging.WARNING) as cm:
                services.log_slow_operation("compat_op", 150.0, threshold_ms=50.0)
            self.assertTrue(any("compat_op" in msg for msg in cm.output))

        with patch.dict(
            os.environ,
            {**base, "BACK_PORCH_PROFILE": "0", "LATENCY_LAB_PROFILE": "1"},
            clear=True,
        ):
            with self.assertNoLogs("latency_lab.profile", level="WARNING"):
                services.log_slow_operation("compat_op", 150.0, threshold_ms=50.0)


class TestBrandAssets(unittest.TestCase):
    def test_custom_favicon_and_header_icon_assets_exist_and_are_wired(self) -> None:
        from nicegui import helpers as ng_helpers

        repo_root = Path(__file__).resolve().parent.parent
        favicon_path = repo_root / "static" / "favicon.svg"
        header_icon_path = repo_root / "static" / "back_porch_icon.svg"

        self.assertTrue(favicon_path.is_file(), f"Missing {favicon_path}")
        self.assertTrue(header_icon_path.is_file(), f"Missing {header_icon_path}")
        self.assertTrue(ng_helpers.is_file(favicon_path))

        favicon_svg = favicon_path.read_text(encoding="utf-8")
        header_svg = header_icon_path.read_text(encoding="utf-8")
        self.assertIn("<svg", favicon_svg)
        self.assertIn("#1976D2", favicon_svg)
        self.assertIn("<svg", header_svg)
        self.assertIn("currentColor", header_svg)

        main_src = (repo_root / "main.py").read_text(encoding="utf-8")
        self.assertIn("favicon.svg", main_src)
        self.assertIn("back_porch_icon.svg", main_src)
        self.assertIn("favicon=", main_src)
        self.assertIn("ll-brand-icon", main_src)
        self.assertNotIn('ui.icon("show_chart"', main_src)


if __name__ == "__main__":
    unittest.main()
