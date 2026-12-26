"""Identity, Project Bundle Export, and Dry-Run Database Merge panel for `5. Library & DB`."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable

from nicegui import background_tasks, run, ui

from analysis.compare import invalidate_compare_caches
from db import resolve_db_path
from db_merge import (
    MergeReport,
    build_bundle_filename,
    create_pre_merge_backup,
    export_project_bundle,
    format_merge_report_lines,
    inspect_source_database,
    merge_database,
)
import services
from ui.helpers import copy_to_clipboard, current_client, format_bytes, read_upload_bytes, safe_notify
from ui.refresh_coalescer import guard_refreshable


def _cleanup_temp_dir(path_str: str | None) -> None:
    if not path_str:
        return
    try:
        shutil.rmtree(path_str, ignore_errors=True)
    except OSError:
        pass


def _format_size_human(num_bytes: int) -> str:
    return format_bytes(num_bytes)


async def _export_bundle_and_download(
    project_uids: list[str],
    project_names: list[str],
    *,
    client: Any,
) -> None:
    """Export selected project UIDs into a compact SQLite bundle and trigger browser download."""
    if not project_uids:
        safe_notify("Select at least one project to export.", client=client, type="warning")
        return

    filename = build_bundle_filename(project_names)
    src_db = resolve_db_path()
    tmp_dir = tempfile.mkdtemp(prefix="bp_bundle_dl_")
    out_path = Path(tmp_dir) / filename
    try:
        rep = await run.io_bound(export_project_bundle, src_db, out_path, project_uids)
        bundle_bytes = await run.io_bound(out_path.read_bytes)
        if client is not None and not getattr(client, "is_deleted", False):
            with client:
                ui.download(bundle_bytes, filename=filename)
        safe_notify(
            f"Exported {filename} ({_format_size_human(rep.output_bytes)} · "
            f"{rep.projects_exported} project(s), {rep.cases_exported} case(s), {rep.captures_exported} capture(s))",
            client=client,
            type="positive",
        )
    except Exception as exc:
        safe_notify(f"Bundle export failed: {exc}", client=client, type="negative")
    finally:
        _cleanup_temp_dir(tmp_dir)


def trigger_single_project_bundle_export(project: dict[str, Any]) -> None:
    """Trigger a one-click slim `.db` bundle download for a single project row (used in `1. Projects`)."""
    uid = str(project.get("uid") or "").strip()
    name = str(project.get("name") or "project").strip()
    if not uid:
        ui.notify("Project UID missing — run DB migration first.", type="warning")
        return
    client = current_client()
    ui.notify(f'Building slim bundle for "{name}"…', type="info")
    background_tasks.create(_export_bundle_and_download([uid], [name], client=client))


def render_identity_sync_tab(
    *,
    on_changed: Callable[[], None],
    refresh_modal: Callable[[], None],
    state: dict[str, Any],
) -> None:
    """Render the `Identity & Merge` sub-tab inside `5. Library & DB`."""
    client = current_client()

    merge_state: dict[str, Any] = state.setdefault(
        "identity_merge",
        {
            "source_path": "",
            "is_uploaded": False,
            "upload_tmp_dir": None,
            "inspect_info": None,
            "selected_uids": [],
            "dry_report": None,
            "error": "",
            "busy": False,
            "preview_seq": 0,
            "export_busy": False,
            "create_backup": True,
            "export_selected_uids": [],
        },
    )
    merge_state.setdefault("preview_seq", 0)
    merge_state.setdefault("export_busy", False)

    def _clear_uploaded_source() -> None:
        old_dir = merge_state.get("upload_tmp_dir")
        if old_dir:
            _cleanup_temp_dir(str(old_dir))
            merge_state["upload_tmp_dir"] = None
        merge_state["is_uploaded"] = False

    def _reset_merge_preview(*, clear_path: bool = False) -> None:
        if clear_path:
            _clear_uploaded_source()
            merge_state["source_path"] = ""
        merge_state["inspect_info"] = None
        merge_state["selected_uids"] = []
        merge_state["dry_report"] = None
        merge_state["error"] = ""

    if client is not None and not merge_state.get("_disconnect_hooked"):
        merge_state["_disconnect_hooked"] = True
        client.on_disconnect(lambda: _clear_uploaded_source())

    safe_refs: dict[str, Callable[[], None]] = {}

    def _safe_persona_refresh() -> None:
        fn = safe_refs.get("persona")
        if fn is not None:
            fn()

    def _safe_export_refresh() -> None:
        fn = safe_refs.get("export")
        if fn is not None:
            fn()

    def _safe_merge_refresh() -> None:
        fn = safe_refs.get("merge")
        if fn is not None:
            fn()

    with ui.column().classes("w-full flex-1 min-h-0 gap-3 flex-nowrap overflow-y-auto pr-1"):
        # =====================================================================
        # 1. LOCAL PERSONA & KNOWN AUTHORS CARD
        # =====================================================================
        @ui.refreshable
        def persona_card() -> None:
            ident = services.get_identity_summary()
            authors = ident["authors"]
            auth_id = str(ident["author_id"] or "")
            inst_id = str(ident["instance_id"] or "")
            cur_name = str(ident["author_name"] or "")

            def _copy_val(val: str, _label: str) -> None:
                if not val:
                    return
                copy_to_clipboard(val)

            with ui.column().classes("w-full ll-panel p-3 gap-2.5 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("badge", size="16px").classes("ll-text-accent shrink-0")
                        ui.label("Local Persona & Database Identity").classes("ll-section-label")
                    if ident["is_multi_author"]:
                        ui.label(f"{len(authors)} authors in DB").classes("ll-badge ll-badge-info ll-num")

                with ui.row().classes("w-full items-end gap-2.5 flex-wrap"):
                    name_in = ui.input(
                        "Display Name *",
                        value=cur_name,
                        placeholder="e.g. CptTombstone",
                    ).props("dense outlined").classes("w-64")

                    def _save_name() -> None:
                        val = str(name_in.value or "").strip()
                        if not val:
                            ui.notify("Display Name cannot be empty.", type="warning")
                            return
                        try:
                            res = services.update_local_persona(val)
                            ui.notify(f'Updated display name to "{res["author_name"]}"', type="positive")
                            _safe_persona_refresh()
                            _safe_export_refresh()
                            on_changed()
                        except Exception as exc:
                            ui.notify(f"Failed updating persona: {exc}", type="negative")

                    name_in.on("keydown.enter", lambda _e: _save_name())
                    ui.button("Save Name", icon="check", on_click=_save_name).props("dense no-caps").classes(
                        "ll-btn-primary text-xs px-3"
                    )

                    # Read-only copyable Author ID & Instance ID
                    with ui.row().classes("items-center gap-1.5 ll-surface-inset ll-border px-2 py-1").style(
                        "border-radius: 2px;"
                    ):
                        ui.label("Author ID:").classes("text-[0.6875rem] ll-text-muted")
                        ui.label(auth_id or "—").classes("text-[0.6875rem] ll-num ll-text select-all")
                        ui.button(
                            icon="content_copy",
                            color=None,
                            on_click=lambda v=auth_id: _copy_val(v, "Author ID"),
                        ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Copy Author ID")

                    with ui.row().classes("items-center gap-1.5 ll-surface-inset ll-border px-2 py-1").style(
                        "border-radius: 2px;"
                    ):
                        ui.label("DB Instance ID:").classes("text-[0.6875rem] ll-text-muted")
                        ui.label(inst_id or "—").classes("text-[0.6875rem] ll-num ll-text select-all")
                        ui.button(
                            icon="content_copy",
                            color=None,
                            on_click=lambda v=inst_id: _copy_val(v, "DB Instance ID"),
                        ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Copy DB Instance ID")

                # Known Authors table
                if authors:
                    with ui.element("div").classes("w-full ll-border").style("border-radius: 2px;"):
                        with ui.row().classes("w-full ll-table-head px-2.5 py-1 flex-nowrap gap-2"):
                            ui.label("Author").classes("w-48 shrink-0")
                            ui.label("Role").classes("w-24 shrink-0")
                            ui.label("Author ID").classes("flex-1 min-w-[12rem]")
                            ui.label("Projects").classes("w-20 text-right shrink-0")
                            ui.label("Cases").classes("w-20 text-right shrink-0")
                            ui.label("Captures").classes("w-20 text-right shrink-0")

                        for a in authors:
                            with ui.row().classes(
                                "w-full items-center text-xs px-2.5 py-1.5 ll-divider-t flex-nowrap gap-2"
                            ):
                                ui.label(a["display_name"]).classes("w-48 shrink-0 font-medium ll-text truncate")
                                with ui.row().classes("w-24 shrink-0 items-center"):
                                    if a["is_local"]:
                                        ui.label("Local").classes("ll-badge ll-badge-ok text-[0.625rem]")
                                    else:
                                        ui.label("Imported").classes("ll-badge ll-badge-neutral text-[0.625rem]")
                                ui.label(a["author_id"]).classes("flex-1 min-w-[12rem] ll-num text-[0.6875rem] ll-text-muted truncate")
                                ui.label(str(a["project_count"])).classes("w-20 text-right shrink-0 ll-num ll-text")
                                ui.label(str(a["case_count"])).classes("w-20 text-right shrink-0 ll-num ll-text")
                                ui.label(str(a["capture_count"])).classes("w-20 text-right shrink-0 ll-num ll-text")

        persona_card()
        safe_refs["persona"] = guard_refreshable(persona_card)

        # =====================================================================
        # 2. EXPORT PROJECT BUNDLE CARD
        # =====================================================================
        @ui.refreshable
        def export_card() -> None:
            ident = services.get_identity_summary()
            local_aid = str(ident.get("author_id") or "")
            is_multi = bool(ident.get("is_multi_author"))
            projects = services.list_projects()
            valid_uids = {str(p.get("uid") or "") for p in projects if p.get("uid")}
            sel_set = {u for u in (merge_state.get("export_selected_uids") or []) if u in valid_uids}
            merge_state["export_selected_uids"] = sorted(sel_set)

            exp_btn_ref: dict[str, Any] = {"btn": None}

            async def _do_export() -> None:
                if merge_state.get("export_busy"):
                    return
                chosen_uids = list(merge_state.get("export_selected_uids") or [])
                if not chosen_uids:
                    safe_notify("Select at least one project to export.", client=client, type="warning")
                    return
                chosen_names = [
                    str(p["name"]) for p in projects if str(p.get("uid") or "") in set(chosen_uids)
                ]
                merge_state["export_busy"] = True
                btn = exp_btn_ref.get("btn")
                if btn is not None and not getattr(btn, "is_deleted", False):
                    btn.props("loading")
                    btn.disable()
                try:
                    await _export_bundle_and_download(chosen_uids, chosen_names, client=client)
                finally:
                    merge_state["export_busy"] = False
                    if btn is not None and not getattr(btn, "is_deleted", False):
                        btn.props(remove="loading")
                        btn.enable()

            with ui.column().classes("w-full ll-panel p-3 gap-2.5 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("file_download", size="16px").classes("ll-text-accent shrink-0")
                        with ui.column().classes("gap-0"):
                            ui.label("Export Slim Project Bundle (.db)").classes("ll-section-label")
                            ui.label(
                                "Packages only the selected projects, their cases, captures, referenced hardware, catalog rows, and author records."
                            ).classes("text-[0.6875rem] ll-text-subtle")

                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        ui.button(
                            "Select All",
                            color=None,
                            on_click=lambda: (
                                merge_state.__setitem__(
                                    "export_selected_uids",
                                    [str(p["uid"]) for p in projects if p.get("uid")],
                                ),
                                _safe_export_refresh(),
                            ),
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")
                        ui.button(
                            "Clear",
                            color=None,
                            on_click=lambda: (
                                merge_state.__setitem__("export_selected_uids", []),
                                _safe_export_refresh(),
                            ),
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")
                        exp_btn = ui.button(
                            f"Export Bundle ({len(sel_set)})" if sel_set else "Export Bundle",
                            icon="download",
                            on_click=lambda: background_tasks.create(_do_export()),
                        ).props("dense no-caps").classes("ll-btn-primary text-xs px-3")
                        if not sel_set:
                            exp_btn.disable()
                        exp_btn_ref["btn"] = exp_btn

                if not projects:
                    ui.label("No projects in this database yet.").classes("text-xs ll-text-subtle")
                else:
                    with ui.element("div").classes("w-full ll-border max-h-52 overflow-y-auto").style(
                        "border-radius: 2px;"
                    ):
                        for p in projects:
                            p_uid = str(p.get("uid") or "").strip()
                            if not p_uid:
                                continue
                            is_chk = p_uid in sel_set
                            p_auth_id = str(p.get("author_id") or "")
                            p_auth_name = str(p.get("author_name") or "").strip()
                            show_author = is_multi or (bool(local_aid) and bool(p_auth_id) and p_auth_id != local_aid)

                            def _toggle_exp(e: Any, uid: str = p_uid) -> None:
                                cur = set(merge_state.get("export_selected_uids") or [])
                                if e.value:
                                    cur.add(uid)
                                else:
                                    cur.discard(uid)
                                merge_state["export_selected_uids"] = sorted(cur)
                                _safe_export_refresh()

                            with ui.row().classes(
                                "w-full items-center justify-between gap-2 px-2.5 py-1.5 ll-divider-t ll-row-hover text-xs flex-nowrap"
                            ):
                                with ui.row().classes("items-center gap-2 min-w-0 flex-1 flex-nowrap"):
                                    ui.checkbox(value=is_chk, on_change=_toggle_exp).props("dense")
                                    ui.label(str(p["name"])).classes("font-medium ll-text truncate")
                                    if show_author and p_auth_name:
                                        ui.label(p_auth_name).classes("ll-tag ll-tag-neutral text-[0.625rem] shrink-0")
                                with ui.row().classes("items-center gap-3 shrink-0 ll-num text-[0.6875rem] ll-text-muted"):
                                    ui.label(f"{int(p.get('test_case_count') or 0)} cases")
                                    ui.label(f"{int(p.get('capture_count') or 0)} captures")

        export_card()
        safe_refs["export"] = guard_refreshable(export_card)

        # =====================================================================
        # 3. IMPORT / MERGE DATABASE CARD (DRY-RUN FIRST)
        # =====================================================================
        @ui.refreshable
        def merge_card() -> None:
            info: dict[str, Any] | None = merge_state.get("inspect_info")
            dry_rep: MergeReport | None = merge_state.get("dry_report")
            err_msg = str(merge_state.get("error") or "")
            is_busy = bool(merge_state.get("busy"))
            sel_uids: list[str] = list(merge_state.get("selected_uids") or [])

            async def _run_dry_preview(src_path_str: str, project_uids: list[str] | None) -> None:
                merge_state["preview_seq"] = int(merge_state.get("preview_seq") or 0) + 1
                my_seq = merge_state["preview_seq"]
                merge_state["busy"] = True
                merge_state["error"] = ""
                _safe_merge_refresh()
                try:
                    target_db = resolve_db_path()
                    rep = await run.io_bound(
                        merge_database,
                        target_db,
                        Path(src_path_str),
                        project_uids,
                        True,
                    )
                    if my_seq != merge_state["preview_seq"]:
                        return
                    merge_state["dry_report"] = rep
                except Exception as exc:
                    if my_seq != merge_state["preview_seq"]:
                        return
                    merge_state["dry_report"] = None
                    merge_state["error"] = f"Dry-run preview failed: {exc}"
                finally:
                    if my_seq == merge_state["preview_seq"]:
                        merge_state["busy"] = False
                        _safe_merge_refresh()

            async def _inspect_and_preview(src_path_str: str) -> None:
                clean_p = str(src_path_str or "").strip().strip('"').strip("'")
                if not clean_p:
                    safe_notify("Choose a .db file or enter a local file path first.", client=client, type="warning")
                    return
                merge_state["preview_seq"] = int(merge_state.get("preview_seq") or 0) + 1
                my_seq = merge_state["preview_seq"]
                merge_state["source_path"] = clean_p
                merge_state["busy"] = True
                merge_state["error"] = ""
                merge_state["inspect_info"] = None
                merge_state["dry_report"] = None
                _safe_merge_refresh()
                try:
                    inspected = await run.io_bound(inspect_source_database, Path(clean_p))
                    if my_seq != merge_state["preview_seq"]:
                        return
                    all_uids = [str(p["uid"]) for p in inspected["projects"]]
                    merge_state["inspect_info"] = inspected
                    merge_state["selected_uids"] = list(all_uids)
                    target_db = resolve_db_path()
                    rep = await run.io_bound(
                        merge_database,
                        target_db,
                        Path(clean_p),
                        all_uids if all_uids else None,
                        True,
                    )
                    if my_seq != merge_state["preview_seq"]:
                        return
                    merge_state["dry_report"] = rep
                except Exception as exc:
                    if my_seq != merge_state["preview_seq"]:
                        return
                    merge_state["inspect_info"] = None
                    merge_state["dry_report"] = None
                    merge_state["error"] = str(exc)
                finally:
                    if my_seq == merge_state["preview_seq"]:
                        merge_state["busy"] = False
                        _safe_merge_refresh()

            async def _handle_upload(e: Any) -> None:
                _clear_uploaded_source()
                tmp_dir: str | None = None
                try:
                    data, raw_name = await read_upload_bytes(e)
                    if isinstance(data, str):
                        data = data.encode("utf-8")
                    if not data:
                        safe_notify("Upload contained no file data.", client=client, type="negative")
                        return
                    tmp_dir = tempfile.mkdtemp(prefix="bp_merge_upload_")
                    safe_name = Path(str(raw_name or "incoming.db")).name or "incoming.db"
                    dst_file = Path(tmp_dir) / safe_name
                    await run.io_bound(dst_file.write_bytes, data)
                    merge_state["upload_tmp_dir"] = tmp_dir
                    merge_state["is_uploaded"] = True
                    await _inspect_and_preview(str(dst_file))
                except Exception as exc:
                    _cleanup_temp_dir(tmp_dir)
                    merge_state["error"] = f"Failed reading uploaded file: {exc}"
                    _safe_merge_refresh()

            async def _confirm_merge() -> None:
                src_p = str(merge_state.get("source_path") or "").strip()
                if not src_p or merge_state.get("dry_report") is None:
                    return
                merge_state["busy"] = True
                merge_state["error"] = ""
                _safe_merge_refresh()
                parent_refreshed = False
                try:
                    target_db = resolve_db_path()
                    bak_note = ""
                    if bool(merge_state.get("create_backup", True)):
                        bak_path = await run.io_bound(create_pre_merge_backup, target_db)
                        bak_note = f" (backup: {bak_path.name})"

                    chosen_uids = list(merge_state.get("selected_uids") or [])
                    filter_uids = chosen_uids if (info and info.get("projects")) else None
                    final_rep = await run.io_bound(
                        merge_database,
                        target_db,
                        Path(src_p),
                        filter_uids,
                        False,
                    )
                    services.invalidate_summary_cache()
                    invalidate_compare_caches()
                    _reset_merge_preview(clear_path=True)
                    merge_state["busy"] = False
                    safe_notify(
                        f"Merged +{final_rep.projects_added} project(s) ({final_rep.projects_matched} matched), "
                        f"+{final_rep.cases_added} case(s), +{final_rep.captures_added} capture(s){bak_note}",
                        client=client,
                        type="positive",
                    )
                    parent_refreshed = True
                    refresh_modal()
                    on_changed()
                except Exception as exc:
                    merge_state["error"] = f"Merge failed (rolled back cleanly): {exc}"
                    safe_notify(f"Merge failed: {exc}", client=client, type="negative")
                finally:
                    merge_state["busy"] = False
                    if not parent_refreshed and not getattr(client, "is_deleted", False):
                        _safe_merge_refresh()

            with ui.column().classes("w-full ll-panel p-3 gap-2.5 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("merge_type", size="16px").classes("ll-text-accent shrink-0")
                        with ui.column().classes("gap-0"):
                            ui.label("Import / Merge Database (Dry-Run First)").classes("ll-section-label")
                            ui.label(
                                "Inspect an incoming .db file read-only, choose projects, preview exact counts, then merge atomically."
                            ).classes("text-[0.6875rem] ll-text-subtle")
                    if info is not None or err_msg:
                        ui.button(
                            "Clear / Cancel",
                            icon="close",
                            color=None,
                            on_click=lambda: (_reset_merge_preview(clear_path=True), _safe_merge_refresh()),
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")

                # Input Row: Local path input (for huge DBs) + File upload
                with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                    path_in = ui.input(
                        "Local .db file path (recommended for large databases)",
                        value="" if merge_state.get("is_uploaded") else str(merge_state.get("source_path") or ""),
                        placeholder=r"e.g. D:\Downloads\back_porch_bundle.db",
                    ).props("dense outlined").classes("flex-1 min-w-[18rem] ll-num")
                    path_in.on(
                        "keydown.enter",
                        lambda _e: background_tasks.create(_inspect_and_preview(str(path_in.value or ""))),
                    )

                    insp_btn = ui.button(
                        "Inspect & Preview",
                        icon="search",
                        color=None,
                        on_click=lambda: (
                            _clear_uploaded_source(),
                            background_tasks.create(_inspect_and_preview(str(path_in.value or ""))),
                        ),
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-3 shrink-0")
                    if is_busy:
                        insp_btn.disable()

                with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                    ui.upload(
                        label="Or upload .db / .sqlite bundle",
                        auto_upload=True,
                        max_files=1,
                        on_upload=_handle_upload,
                    ).props('flat bordered dense accept=".db,.sqlite,.sqlite3"').classes("w-full max-w-md text-xs")

                if is_busy:
                    with ui.row().classes("w-full items-center gap-2 py-2 text-xs ll-text-muted"):
                        ui.spinner("dots", size="18px").classes("ll-text-accent")
                        ui.label("Inspecting database & computing dry-run preview…")

                if err_msg:
                    with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-err text-xs"):
                        ui.icon("error_outline", size="16px").classes("ll-text-danger shrink-0")
                        ui.label(err_msg).classes("ll-text")

                # Step A Preview: Incoming Projects & Dry-Run Report
                if info is not None and not is_busy:
                    with ui.column().classes("w-full ll-surface-inset ll-border p-2.5 gap-2").style(
                        "border-radius: 2px;"
                    ):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                ui.label(f"Source: {info['file_name']}").classes("text-xs font-semibold ll-text ll-num")
                                ui.label(_format_size_human(int(info.get("file_bytes") or 0))).classes(
                                    "ll-tag ll-tag-neutral ll-num text-[0.6875rem]"
                                )
                                auth_names = ", ".join(a["display_name"] for a in (info.get("authors") or []))
                                if auth_names:
                                    ui.label(f"Authors: {auth_names}").classes("text-xs ll-text-muted")

                            src_projs = info.get("projects") or []
                            if src_projs:
                                with ui.row().classes("items-center gap-1"):
                                    def _set_all_src(select_all: bool) -> None:
                                        new_uids = [str(p["uid"]) for p in src_projs] if select_all else []
                                        merge_state["selected_uids"] = new_uids
                                        background_tasks.create(
                                            _run_dry_preview(str(merge_state["source_path"]), new_uids)
                                        )

                                    ui.button("All", color=None, on_click=lambda: _set_all_src(True)).props(
                                        "flat dense no-caps"
                                    ).classes("ll-btn-ghost text-[0.6875rem] px-1.5")
                                    ui.button("None", color=None, on_click=lambda: _set_all_src(False)).props(
                                        "flat dense no-caps"
                                    ).classes("ll-btn-ghost text-[0.6875rem] px-1.5")

                        # Incoming projects checkboxes
                        src_projs = info.get("projects") or []
                        if src_projs:
                            sel_set_src = set(sel_uids)
                            with ui.element("div").classes("w-full ll-border max-h-44 overflow-y-auto").style(
                                "border-radius: 2px;"
                            ):
                                for sp in src_projs:
                                    sp_uid = str(sp["uid"])
                                    is_on = sp_uid in sel_set_src

                                    def _toggle_src_proj(e: Any, uid: str = sp_uid) -> None:
                                        cur = set(merge_state.get("selected_uids") or [])
                                        if e.value:
                                            cur.add(uid)
                                        else:
                                            cur.discard(uid)
                                        ordered = [str(x["uid"]) for x in src_projs if str(x["uid"]) in cur]
                                        merge_state["selected_uids"] = ordered
                                        background_tasks.create(
                                            _run_dry_preview(str(merge_state["source_path"]), ordered)
                                        )

                                    with ui.row().classes(
                                        "w-full items-center justify-between gap-2 px-2 py-1 ll-divider-t text-xs flex-nowrap"
                                    ):
                                        with ui.row().classes("items-center gap-2 min-w-0 flex-1 flex-nowrap"):
                                            ui.checkbox(value=is_on, on_change=_toggle_src_proj).props("dense")
                                            ui.label(str(sp["name"])).classes("font-medium ll-text truncate")
                                            ui.label(str(sp["author_name"])).classes(
                                                "ll-tag ll-tag-neutral text-[0.625rem] shrink-0"
                                            )
                                        with ui.row().classes("items-center gap-2.5 shrink-0 ll-num text-[0.6875rem] ll-text-muted"):
                                            ui.label(f"{sp['case_count']} cases")
                                            ui.label(f"{sp['capture_count']} captures")
                        else:
                            ui.label("Incoming database contains 0 projects.").classes("text-xs ll-text-subtle")

                        # Dry-run report counts
                        if dry_rep is not None:
                            with ui.row().classes("w-full items-center gap-1.5 flex-wrap pt-1 ll-divider-t"):
                                for line in format_merge_report_lines(dry_rep):
                                    ui.label(line).classes("ll-tag ll-tag-neutral ll-num text-[0.6875rem]")

                            all_warnings = list(dict.fromkeys([*(info.get("warnings") or []), *(dry_rep.warnings or [])]))
                            if all_warnings:
                                with ui.column().classes("w-full ll-callout ll-callout-warn gap-0.5 text-xs"):
                                    for w in all_warnings:
                                        ui.label(f"• {w}").classes("ll-text")

                        # Step B: Confirm Merge controls
                        with ui.row().classes("w-full items-center justify-between gap-2 pt-2 ll-divider-t flex-wrap"):
                            ui.checkbox(
                                "Create pre-merge backup (*.pre_merge_<timestamp>.bak)",
                                value=bool(merge_state.get("create_backup", True)),
                                on_change=lambda e: merge_state.__setitem__("create_backup", bool(e.value)),
                            ).props("dense").classes("text-xs ll-text")

                            can_merge = (
                                dry_rep is not None
                                and not is_busy
                                and (not src_projs or len(sel_uids) > 0)
                            )
                            merge_btn = ui.button(
                                "Confirm Merge",
                                icon="merge_type",
                                on_click=lambda: background_tasks.create(_confirm_merge()),
                            ).props("dense no-caps").classes("ll-btn-primary text-xs px-3.5")
                            if not can_merge:
                                merge_btn.disable()

        merge_card()
        safe_refs["merge"] = guard_refreshable(merge_card)
