from __future__ import annotations

import asyncio
import gc
import queue
import threading
import unittest
from unittest.mock import patch

from nicegui import Client, background_tasks, core, ui
from nicegui.page import page as Page

from drivers.osltt_serial import LiveSessionSnapshot, OslttController
from ui.capture_deck import _render_hw_connection_section
from ui.helpers import current_client, safe_notify


class _FakeSerial:
    """In-memory serial port double for testing OslttController handshake behavior."""

    def __init__(self, lines: list[bytes]) -> None:
        self._lines: queue.Queue[bytes] = queue.Queue()
        for ln in lines:
            self._lines.put(ln)
        self.written: list[bytes] = []
        self.is_open = True

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        try:
            return self._lines.get(timeout=0.05)
        except queue.Empty:
            return b""

    def close(self) -> None:
        self.is_open = False


class TestSafeNotifyAndOslttConnect(unittest.TestCase):
    def test_safe_notify_survives_deleted_refreshable_slot(self) -> None:
        async def _run() -> None:
            prev_loop = core.loop
            core.loop = asyncio.get_running_loop()
            try:
                client = Client(Page("/test-safe-notify"))
                delivered: list[dict] = []

                orig_enqueue = client.outbox.enqueue_message

                def _capture(msg_type: str, data: dict, target_id: str) -> None:
                    if msg_type == "notify":
                        delivered.append(dict(data))
                    orig_enqueue(msg_type, data, target_id)

                client.outbox.enqueue_message = _capture  # type: ignore[method-assign]

                handler_holder: dict[str, object] = {}

                with client:
                    @ui.refreshable
                    def panel() -> None:
                        btn = ui.button("Connect")

                        async def _on_click() -> None:
                            captured = current_client()
                            # Simulate timer rebuilding @ui.refreshable while awaiting io_bound
                            await panel.refresh()
                            client.outbox.updates.clear()
                            gc.collect()
                            # The button element was garbage-collected; its slot's parent weakref is now dead.
                            with self.assertRaises(RuntimeError):
                                ui.notify("should fail on deleted slot")
                            ok = safe_notify("Connected to Seeed on COM9 (FW 2.1)", client=captured, type="positive")
                            self.assertTrue(ok)

                        if "slot" not in handler_holder:
                            handler_holder["fn"] = _on_click
                            handler_holder["slot"] = btn.default_slot

                    panel()
                    client.outbox.updates.clear()

                    # Execute the click coroutine inside the button's slot (no strong ref to btn)
                    with handler_holder["slot"]:  # type: ignore[union-attr]
                        await handler_holder["fn"]()  # type: ignore[misc]

                self.assertEqual(len(delivered), 1)
                self.assertEqual(delivered[0]["message"], "Connected to Seeed on COM9 (FW 2.1)")
                self.assertEqual(delivered[0]["type"], "positive")

                # Deleted client returns False quietly without raising
                client._deleted = True
                self.assertFalse(safe_notify("ignored", client=client, type="info"))
            finally:
                client.outbox.stop()
                core.loop = prev_loop

        asyncio.run(_run())

    def test_connect_button_handler_survives_mid_connect_drawer_refresh(self) -> None:
        """Reproduces the exact capture_deck._connect_with race where drawer_body refreshes during connect()."""

        async def _run() -> None:
            prev_loop = core.loop
            core.loop = asyncio.get_running_loop()
            try:
                client = Client(Page("/test-capture-deck-connect"))
                notifications: list[dict] = []
                orig_enqueue = client.outbox.enqueue_message

                def _capture(msg_type: str, data: dict, target_id: str) -> None:
                    if msg_type == "notify":
                        notifications.append(dict(data))
                    orig_enqueue(msg_type, data, target_id)

                client.outbox.enqueue_message = _capture  # type: ignore[method-assign]

                deck_state = {"selected_port": "COM9"}
                connected_flag = {"val": False}

                class _FakeOsltt:
                    def connect(self, port: str) -> dict[str, str]:
                        connected_flag["val"] = True
                        return {"port": port, "board_name": "Seeed", "firmware_version": "2.1"}

                    def auto_connect(self) -> dict[str, str]:
                        return self.connect("COM9")

                    def disconnect(self) -> None:
                        connected_flag["val"] = False

                class _FakeMgr:
                    osltt = _FakeOsltt()

                mgr = _FakeMgr()

                with client:
                    @ui.refreshable
                    def drawer_body() -> None:
                        snap = LiveSessionSnapshot(
                            connected=connected_flag["val"],
                            port="COM9" if connected_flag["val"] else None,
                            board_name="Seeed" if connected_flag["val"] else None,
                            firmware_version="2.1" if connected_flag["val"] else None,
                            state="IDLE" if connected_flag["val"] else "DISCONNECTED",
                        )
                        _render_hw_connection_section(mgr, deck_state, snap, drawer_body.refresh)  # type: ignore[arg-type]

                    with patch(
                        "ui.capture_deck.list_serial_ports",
                        return_value=[{"device": "COM9", "label": "COM9 — USB Serial Device (COM9)"}],
                    ):
                        drawer_body()
                        client.outbox.updates.clear()
                        btn_slot_ref: list[object] = []

                        def _fire_auto_connect_click() -> set[asyncio.Task]:
                            before = set(background_tasks.running_tasks)
                            for el in list(client.elements.values()):
                                if isinstance(el, ui.button) and el._props.get("label") == "Auto-Connect":
                                    btn_slot_ref.append(el.default_slot)
                                    listener = next(
                                        l for l in el._event_listeners.values() if l.type == "click"
                                    )
                                    with el.default_slot:
                                        listener.handler(None)
                                    break
                            return set(background_tasks.running_tasks) - before

                        # Patch run.io_bound so drawer_body.refresh() fires BEFORE io_bound returns
                        async def _io_bound_with_mid_refresh(fn, *args, **kwargs):
                            res = fn(*args, **kwargs)
                            await drawer_body.refresh()
                            client.outbox.updates.clear()
                            gc.collect()
                            # Verify the button slot is genuinely deleted at this point
                            with self.assertRaises(RuntimeError):
                                _ = btn_slot_ref[0].parent  # type: ignore[union-attr]
                            return res

                        with patch("ui.capture_deck.run.io_bound", side_effect=_io_bound_with_mid_refresh):
                            new_tasks = _fire_auto_connect_click()
                            self.assertTrue(btn_slot_ref)
                            self.assertTrue(new_tasks)
                            await asyncio.gather(*new_tasks)

                self.assertTrue(connected_flag["val"])
                self.assertEqual(len(notifications), 1)
                self.assertIn("Connected to Seeed on COM9 (FW 2.1)", notifications[0]["message"])
                self.assertEqual(notifications[0]["type"], "positive")
            finally:
                client.outbox.stop()
                core.loop = prev_loop

        asyncio.run(_run())

    def test_osltt_controller_stays_disconnected_during_handshake_and_no_spurious_disconnect(self) -> None:
        events: list[dict] = []

        class _EventSink:
            def put(self, ev: dict) -> None:
                events.append(ev)

        handshake_gate = threading.Event()

        class _GatedSerial(_FakeSerial):
            def readline(self) -> bytes:
                if not handshake_gate.is_set():
                    handshake_gate.wait(timeout=1.0)
                    return b""
                return super().readline()

        fake_port = _GatedSerial([b"Seeed\r\n", b"FW:2.1\r\n", b"Settings Synced\r\n"])
        ctrl = OslttController(_EventSink(), serial_factory=lambda _port: fake_port)

        result: dict[str, object] = {}

        def _worker() -> None:
            result["info"] = ctrl.connect("COM9", probe_timeout_s=2.0)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        # Wait briefly while connect() is probing (before handshake completes)
        deadline = threading.Event()
        deadline.wait(timeout=0.25)
        mid_snap = ctrl.snapshot()
        self.assertFalse(mid_snap.connected)
        self.assertEqual(mid_snap.state, "DISCONNECTED")
        # No spurious "disconnected" event emitted when connecting from disconnected state
        self.assertEqual([e["kind"] for e in events], [])

        # Release handshake lines
        handshake_gate.set()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())

        snap = ctrl.snapshot()
        self.assertTrue(snap.connected)
        self.assertEqual(snap.state, "IDLE")
        self.assertEqual(snap.board_name, "Seeed")
        self.assertEqual(snap.firmware_version, "2.1")
        self.assertEqual([e["kind"] for e in events], ["connected"])

        # Post-connect FW update emits device_info
        ctrl._handle_line("FW:2.2")
        self.assertEqual(ctrl.snapshot().firmware_version, "2.2")
        self.assertEqual([e["kind"] for e in events], ["connected", "device_info"])

        ctrl.disconnect()
        self.assertEqual([e["kind"] for e in events], ["connected", "device_info", "disconnected"])
        # Second disconnect is a quiet no-op (no duplicate disconnected event)
        ctrl.disconnect()
        self.assertEqual([e["kind"] for e in events], ["connected", "device_info", "disconnected"])


if __name__ == "__main__":
    unittest.main()
