"""Version-controlled JSON reference catalog export & idempotent sync (`catalog/`).

Manages shared reference metadata only:
- `catalog/technologies.json`       -> `pipeline_technology`
- `catalog/pipeline_configs.json`   -> `pipeline_tech_config`
- `catalog/apps/<app_slug>.json`    -> `application`, `application_version`, `application_scene`,
                                       `lnk_app_supported_tech`, `application_setting_def`,
                                       `application_presets`

Personal hardware inventory (`display`, `system_profile`, `operating_system`, `peripheral`)
and observational benchmark data (`project`, `test_case`, `test_run`, `hub_capture`, `sat_*`)
remain strictly local to `back_porch.db`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from analysis.settings import (
    canonical_json_str as _canonical_json_str,
    default_render_scale_for_mode,
    format_model_preset,
    normalize_legacy_model_variant,
    normalize_setting_key,
    parse_allowed_values,
    parse_json_dict,
)
from db import (
    BASE_DIR,
    build_pipeline_config_slug,
    ensure_catalog_schema,
    get_connection,
    get_kv_meta,
    init_db,
    resolve_db_path,
    set_kv_meta,
    slugify_catalog_key as slugify_key,
)
from identity import utc_now_iso as _utc_now_iso

CATALOG_SCHEMA_VERSION = 1
DEFAULT_CATALOG_DIR = BASE_DIR / "catalog"


def _clean_json_number(value: float | int | None) -> float | int | None:
    if value is None:
        return None
    f = float(value)
    return int(f) if f.is_integer() else f


def _write_json_deterministic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def compute_catalog_hash(catalog_dir: Path = DEFAULT_CATALOG_DIR) -> str:
    """Compute a deterministic SHA-256 hex digest over all JSON files in `catalog_dir`."""
    root = Path(catalog_dir)
    if not root.is_dir():
        return ""
    json_files = sorted(
        (p for p in root.rglob("*.json") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    if not json_files:
        return ""
    h = hashlib.sha256()
    for path in json_files:
        rel = path.relative_to(root).as_posix().encode("utf-8")
        # Normalize CRLF -> LF so Git line-ending settings never cause spurious hash churn
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(rel)
        h.update(b"\x00")
        h.update(raw)
        h.update(b"\x00")
    return h.hexdigest()


def get_catalog_meta(conn: sqlite3.Connection) -> dict[str, str]:
    """Read key/value metadata from `catalog_meta` (empty dict if table is absent)."""
    return get_kv_meta(conn, "catalog_meta")


def _set_catalog_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    set_kv_meta(conn, "catalog_meta", key, value)


def get_catalog_status(
    db_path: Path | None = None,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
) -> dict[str, Any]:
    """Return lightweight status of `catalog/` files vs DB `catalog_meta` sync state."""
    root = Path(catalog_dir)
    cur_hash = compute_catalog_hash(root)
    app_files = sorted((root / "apps").glob("*.json")) if (root / "apps").is_dir() else []
    has_techs = (root / "technologies.json").is_file()
    has_cfgs = (root / "pipeline_configs.json").is_file()
    with get_connection(db_path) as conn:
        meta = get_catalog_meta(conn)
    stored_hash = meta.get("catalog_sync_hash", "")
    return {
        "catalog_dir": str(root),
        "has_catalog": bool(cur_hash),
        "has_technologies_file": has_techs,
        "has_pipeline_configs_file": has_cfgs,
        "app_file_count": len(app_files),
        "current_hash": cur_hash,
        "synced_hash": stored_hash,
        "in_sync": bool(cur_hash) and stored_hash == cur_hash,
        "last_synced_at": meta.get("catalog_last_synced_at", ""),
    }


# =============================================================================
# EXPORT HELPERS (SQLite -> `catalog/` deterministic JSON)
# =============================================================================


def _serialize_technology_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "slug": str(row["slug"]).strip(),
        "name": str(row["name"]).strip(),
        "vendor": str(row["vendor"]).strip(),
        "integration_layer": str(row["integration_layer"]).strip(),
        "mechanism": str(row["mechanism"]).strip(),
        "stage_category": str(row.get("stage_category") or "other").strip(),
        "reduces_latency": bool(row.get("reduces_latency")),
        "generates_frames": bool(row.get("generates_frames")),
        "upscales_frames": bool(row.get("upscales_frames")),
        "denoises_frames": bool(row.get("denoises_frames")),
    }


def _serialize_pipeline_config_row(row: dict[str, Any], tech_slug: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "slug": str(row["slug"]).strip(),
        "tech_slug": str(tech_slug).strip(),
        "mode": str(row.get("mode") or "ON").strip().upper(),
    }
    for key in (
        "app_version",
        "model_version",
        "quality_preset",
        "scaling_mode",
        "model_preset",
        "model_variant",
        "instruction",
    ):
        val = str(row.get(key) or "").strip()
        if val:
            entry[key] = val
    if row.get("render_scale_pct") is not None:
        entry["render_scale_pct"] = _clean_json_number(row["render_scale_pct"])
    if row.get("multiplier") is not None:
        entry["multiplier"] = _clean_json_number(row["multiplier"])
    if row.get("target_fps") is not None:
        entry["target_fps"] = int(row["target_fps"])
    extra = parse_json_dict(row.get("extra_params"))
    if extra:
        entry["extra_params"] = {k: extra[k] for k in sorted(extra.keys())}
    return entry


def _export_technologies_file(
    conn: sqlite3.Connection,
    catalog_dir: Path,
    *,
    only_tech_ids: set[int] | None = None,
    merge_existing: bool = False,
) -> tuple[Path, int]:
    rows = [
        dict(r)
        for r in conn.execute("SELECT * FROM pipeline_technology ORDER BY slug ASC, id ASC;").fetchall()
    ]
    by_slug: dict[str, dict[str, Any]] = {}
    tech_file = Path(catalog_dir) / "technologies.json"

    if merge_existing and tech_file.is_file():
        try:
            existing = json.loads(tech_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Cannot merge into existing catalog file '{tech_file}': {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise ValueError(f"Expected JSON object in '{tech_file}'.")
        for item in existing.get("technologies") or []:
            if isinstance(item, dict) and item.get("slug"):
                by_slug[str(item["slug"]).strip()] = item

    for row in rows:
        if only_tech_ids is not None and int(row["id"]) not in only_tech_ids:
            continue
        ser = _serialize_technology_row(row)
        by_slug[ser["slug"]] = ser

    ordered = [by_slug[s] for s in sorted(by_slug.keys())]
    payload = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "technologies": ordered,
    }
    _write_json_deterministic(tech_file, payload)
    return tech_file, len(ordered)


def _export_pipeline_configs_file(
    conn: sqlite3.Connection,
    catalog_dir: Path,
) -> tuple[Path, int]:
    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT cfg.*, t.slug AS tech_slug
            FROM pipeline_tech_config cfg
            JOIN pipeline_technology t ON t.id = cfg.technology_id
            ORDER BY t.slug ASC, cfg.slug ASC, cfg.id ASC;
            """
        ).fetchall()
    ]
    entries = [_serialize_pipeline_config_row(r, str(r["tech_slug"])) for r in rows]
    entries.sort(key=lambda e: (e["tech_slug"], e["slug"]))
    cfg_file = Path(catalog_dir) / "pipeline_configs.json"
    payload = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "pipeline_configs": entries,
    }
    _write_json_deterministic(cfg_file, payload)
    return cfg_file, len(entries)


def export_app_to_catalog(
    conn: sqlite3.Connection,
    application_id: int,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    *,
    ensure_technologies: bool = True,
) -> dict[str, Any]:
    """Export a single application and its versions, scenes, supported techs, settings, and presets."""
    ensure_catalog_schema(conn)
    app_row = conn.execute(
        "SELECT * FROM application WHERE id = ?;",
        (int(application_id),),
    ).fetchone()
    if app_row is None:
        raise ValueError(f"Application #{application_id} not found.")
    app = dict(app_row)
    app_slug = str(app["slug"]).strip()

    # Versions
    ver_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT version_label, release_notes
            FROM application_version
            WHERE application_id = ?
            ORDER BY LOWER(version_label) ASC, version_label ASC;
            """,
            (int(application_id),),
        ).fetchall()
    ]
    versions_out: list[dict[str, Any]] = []
    for vr in ver_rows:
        item: dict[str, Any] = {"version_string": str(vr["version_label"]).strip()}
        notes = str(vr.get("release_notes") or "").strip()
        if notes:
            item["release_notes"] = notes
        versions_out.append(item)

    # Supported technologies
    compat_rows = conn.execute(
        """
        SELECT t.id, t.slug
        FROM lnk_app_supported_tech l
        JOIN pipeline_technology t ON t.id = l.technology_id
        WHERE l.application_id = ?
        ORDER BY t.slug ASC;
        """,
        (int(application_id),),
    ).fetchall()
    supported_tech_slugs = sorted({str(r["slug"]).strip() for r in compat_rows if str(r["slug"]).strip()})
    referenced_tech_ids = {int(r["id"]) for r in compat_rows}

    # Scenes
    scene_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT slug, name, load_profile, route_notes
            FROM application_scene
            WHERE application_id = ?
            ORDER BY slug ASC, LOWER(name) ASC;
            """,
            (int(application_id),),
        ).fetchall()
    ]
    scenes_out: list[dict[str, Any]] = []
    for sc in scene_rows:
        sc_item: dict[str, Any] = {
            "slug": str(sc["slug"]).strip(),
            "name": str(sc["name"]).strip(),
        }
        lp = str(sc.get("load_profile") or "").strip()
        if lp:
            sc_item["load_profile"] = lp
        rn = str(sc.get("route_notes") or "").strip()
        if rn:
            sc_item["route_notes"] = rn
        scenes_out.append(sc_item)

    # Tracked settings (preserving sort_order and ordered allowed_values)
    def_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT setting_key, display_label, value_type, allowed_values_json, sort_order
            FROM application_setting_def
            WHERE application_id = ?
            ORDER BY sort_order ASC, id ASC;
            """,
            (int(application_id),),
        ).fetchall()
    ]
    ordered_setting_keys: list[str] = []
    settings_out: list[dict[str, Any]] = []
    for sd in def_rows:
        skey = str(sd["setting_key"]).strip()
        stype = str(sd.get("value_type") or "choice").strip()
        ordered_setting_keys.append(skey)
        sd_item: dict[str, Any] = {
            "key": skey,
            "label": str(sd["display_label"]).strip(),
            "type": stype,
        }
        allowed = parse_allowed_values(sd.get("allowed_values_json"))
        if stype == "choice" or allowed:
            sd_item["allowed_values"] = allowed
        settings_out.append(sd_item)

    # Presets
    preset_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT slug, name, settings_json
            FROM application_presets
            WHERE application_id = ?
            ORDER BY slug ASC, LOWER(name) ASC;
            """,
            (int(application_id),),
        ).fetchall()
    ]
    tracked_key_set = set(ordered_setting_keys)
    presets_out: list[dict[str, Any]] = []
    for pr in preset_rows:
        raw_settings = parse_json_dict(pr.get("settings_json"))
        # Order preset keys by tracked setting sort_order first, then any extra keys alphabetically
        ordered_preset_settings: dict[str, Any] = {}
        for k in ordered_setting_keys:
            if k in raw_settings:
                ordered_preset_settings[k] = raw_settings[k]
        for k in sorted(k for k in raw_settings if k not in tracked_key_set):
            ordered_preset_settings[k] = raw_settings[k]
        presets_out.append(
            {
                "slug": str(pr["slug"]).strip(),
                "name": str(pr["name"]).strip(),
                "settings": ordered_preset_settings,
            }
        )

    app_doc: dict[str, Any] = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "slug": app_slug,
        "title": str(app["title"]).strip(),
        "executable": str(app.get("executable_name") or "").strip() or None,
        "tech_compat_configured": bool(app.get("tech_compat_configured")),
        "supported_technologies": supported_tech_slugs,
        "versions": versions_out,
        "scenes": scenes_out,
        "settings": settings_out,
        "presets": presets_out,
    }

    root = Path(catalog_dir)
    app_file = root / "apps" / f"{app_slug}.json"
    _write_json_deterministic(app_file, app_doc)

    tech_file_str: str | None = None
    if ensure_technologies and referenced_tech_ids:
        tech_path, _ = _export_technologies_file(
            conn,
            root,
            only_tech_ids=referenced_tech_ids,
            merge_existing=True,
        )
        tech_file_str = str(tech_path)

    return {
        "app_slug": app_slug,
        "title": app_doc["title"],
        "file_path": str(app_file),
        "technologies_file": tech_file_str,
        "versions": len(versions_out),
        "scenes": len(scenes_out),
        "supported_technologies": len(supported_tech_slugs),
        "settings": len(settings_out),
        "presets": len(presets_out),
    }


def export_all_to_catalog(
    conn: sqlite3.Connection,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
) -> dict[str, Any]:
    """Export all technologies, pipeline configs, and applications to `catalog/`."""
    ensure_catalog_schema(conn)
    root = Path(catalog_dir)
    tech_file, tech_count = _export_technologies_file(conn, root, merge_existing=False)
    cfg_file, cfg_count = _export_pipeline_configs_file(conn, root)

    app_rows = conn.execute("SELECT id, slug FROM application ORDER BY slug ASC, id ASC;").fetchall()
    exported_apps: list[dict[str, Any]] = []
    for ar in app_rows:
        exported_apps.append(
            export_app_to_catalog(
                conn,
                int(ar["id"]),
                catalog_dir=root,
                ensure_technologies=False,
            )
        )

    return {
        "catalog_dir": str(root),
        "technologies_file": str(tech_file),
        "technologies_count": tech_count,
        "pipeline_configs_file": str(cfg_file),
        "pipeline_configs_count": cfg_count,
        "apps_count": len(exported_apps),
        "apps": exported_apps,
    }


# =============================================================================
# IDEMPOTENT, ADDITIVE SYNC (`catalog/` -> SQLite)
# =============================================================================


def _tally(counts: dict[str, int], kind: str) -> None:
    counts[kind] = counts.get(kind, 0) + 1


def _sync_technologies(
    conn: sqlite3.Connection,
    tech_file: Path,
    totals: dict[str, int],
) -> dict[str, int]:
    """Upsert `pipeline_technology` rows by `slug` (fallback `LOWER(name)`). Never deletes local rows."""
    if not tech_file.is_file():
        return {
            str(r["slug"]): int(r["id"])
            for r in conn.execute("SELECT id, slug FROM pipeline_technology WHERE slug IS NOT NULL;").fetchall()
        }

    doc = json.loads(tech_file.read_text(encoding="utf-8"))
    items = doc.get("technologies") or []

    existing_rows = [dict(r) for r in conn.execute("SELECT * FROM pipeline_technology;").fetchall()]
    by_slug = {str(r["slug"]).strip(): r for r in existing_rows if str(r.get("slug") or "").strip()}
    by_name = {str(r["name"]).strip().lower(): r for r in existing_rows}

    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        slug = slugify_key(item.get("slug") or name)
        vendor = str(item.get("vendor") or "").strip()
        if not name or not vendor:
            continue
        layer = str(item.get("integration_layer") or "IN_GAME").strip().upper()
        mechanism = str(item.get("mechanism") or "OTHER").strip().upper()
        stage_cat = str(item.get("stage_category") or "other").strip().lower()
        red_lat = 1 if item.get("reduces_latency") else 0
        gen_fr = 1 if item.get("generates_frames") else 0
        ups_fr = 1 if item.get("upscales_frames") else 0
        den_fr = 1 if item.get("denoises_frames") else 0

        existing = by_slug.get(slug) or by_name.get(name.lower())
        if existing is None:
            cur = conn.execute(
                """
                INSERT INTO pipeline_technology (
                    slug, name, vendor, integration_layer, mechanism, stage_category,
                    reduces_latency, generates_frames, upscales_frames, denoises_frames, origin
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'catalog');
                """,
                (slug, name, vendor, layer, mechanism, stage_cat, red_lat, gen_fr, ups_fr, den_fr),
            )
            new_row = {
                "id": int(cur.lastrowid),
                "slug": slug,
                "name": name,
                "vendor": vendor,
                "integration_layer": layer,
                "mechanism": mechanism,
                "stage_category": stage_cat,
                "reduces_latency": red_lat,
                "generates_frames": gen_fr,
                "upscales_frames": ups_fr,
                "denoises_frames": den_fr,
                "origin": "catalog",
            }
            by_slug[slug] = new_row
            by_name[name.lower()] = new_row
            _tally(totals, "added")
        else:
            old_slug = str(existing.get("slug") or "").strip()
            old_name_key = str(existing.get("name") or "").strip().lower()
            changed = (
                old_slug != slug
                or str(existing.get("name") or "") != name
                or str(existing.get("vendor") or "") != vendor
                or str(existing.get("integration_layer") or "") != layer
                or str(existing.get("mechanism") or "") != mechanism
                or str(existing.get("stage_category") or "") != stage_cat
                or int(existing.get("reduces_latency") or 0) != red_lat
                or int(existing.get("generates_frames") or 0) != gen_fr
                or int(existing.get("upscales_frames") or 0) != ups_fr
                or int(existing.get("denoises_frames") or 0) != den_fr
                or str(existing.get("origin") or "") != "catalog"
            )
            if changed:
                conn.execute(
                    """
                    UPDATE pipeline_technology
                    SET slug = ?, name = ?, vendor = ?, integration_layer = ?, mechanism = ?,
                        stage_category = ?, reduces_latency = ?, generates_frames = ?,
                        upscales_frames = ?, denoises_frames = ?, origin = 'catalog'
                    WHERE id = ?;
                    """,
                    (
                        slug,
                        name,
                        vendor,
                        layer,
                        mechanism,
                        stage_cat,
                        red_lat,
                        gen_fr,
                        ups_fr,
                        den_fr,
                        int(existing["id"]),
                    ),
                )
                if old_slug and old_slug != slug and by_slug.get(old_slug) is existing:
                    del by_slug[old_slug]
                if old_name_key and old_name_key != name.lower() and by_name.get(old_name_key) is existing:
                    del by_name[old_name_key]
                existing.update(
                    {
                        "slug": slug,
                        "name": name,
                        "vendor": vendor,
                        "integration_layer": layer,
                        "mechanism": mechanism,
                        "stage_category": stage_cat,
                        "reduces_latency": red_lat,
                        "generates_frames": gen_fr,
                        "upscales_frames": ups_fr,
                        "denoises_frames": den_fr,
                        "origin": "catalog",
                    }
                )
                by_slug[slug] = existing
                by_name[name.lower()] = existing
                _tally(totals, "updated")
            else:
                _tally(totals, "unchanged")

    return {
        str(r["slug"]).strip(): int(r["id"])
        for r in conn.execute("SELECT id, slug FROM pipeline_technology WHERE slug IS NOT NULL;").fetchall()
    }


def _cfg_identity_tuple(row: dict[str, Any]) -> tuple[Any, ...]:
    rs = float(row["render_scale_pct"]) if row.get("render_scale_pct") is not None else None
    mult = float(row["multiplier"]) if row.get("multiplier") is not None else None
    tfps = int(row["target_fps"]) if row.get("target_fps") is not None else None
    return (
        int(row["technology_id"]),
        str(row.get("app_version") or "").strip() or None,
        str(row.get("model_version") or "").strip() or None,
        str(row.get("quality_preset") or "").strip() or None,
        str(row.get("scaling_mode") or "").strip() or None,
        rs,
        str(row.get("model_preset") or "").strip() or None,
        str(row.get("model_variant") or "").strip() or None,
        str(row.get("instruction") or "").strip() or None,
        str(row.get("mode") or "ON").strip().upper(),
        mult,
        tfps,
        _canonical_json_str(row.get("extra_params")),
    )


def _sync_pipeline_configs(
    conn: sqlite3.Connection,
    cfg_file: Path,
    tech_id_by_slug: dict[str, int],
    totals: dict[str, int],
) -> None:
    """Upsert `pipeline_tech_config` rows by `slug` (fallback canonical tuple). Never deletes local rows."""
    if not cfg_file.is_file():
        return
    doc = json.loads(cfg_file.read_text(encoding="utf-8"))
    items = doc.get("pipeline_configs") or []

    existing_rows = [dict(r) for r in conn.execute("SELECT * FROM pipeline_tech_config;").fetchall()]
    by_slug = {str(r["slug"]).strip(): r for r in existing_rows if str(r.get("slug") or "").strip()}
    by_tuple = {_cfg_identity_tuple(r): r for r in existing_rows}

    for item in items:
        if not isinstance(item, dict):
            continue
        t_slug = slugify_key(item.get("tech_slug"))
        tech_id = tech_id_by_slug.get(t_slug)
        if tech_id is None:
            continue

        scaling_mode = str(item.get("scaling_mode") or "").strip() or None
        render_scale = float(item["render_scale_pct"]) if item.get("render_scale_pct") is not None else None
        if render_scale is None and scaling_mode:
            render_scale = default_render_scale_for_mode(scaling_mode)
        model_preset = format_model_preset(item.get("model_preset"))
        model_variant = normalize_legacy_model_variant(item.get("model_variant"))
        instruction = str(item.get("instruction") or "").strip() or None
        mode = str(item.get("mode") or "ON").strip().upper()
        multiplier = float(item["multiplier"]) if item.get("multiplier") is not None else None
        target_fps = int(item["target_fps"]) if item.get("target_fps") is not None else None
        extra_str = _canonical_json_str(item.get("extra_params"))

        cand = {
            "technology_id": tech_id,
            "app_version": str(item.get("app_version") or "").strip() or None,
            "model_version": str(item.get("model_version") or "").strip() or None,
            "quality_preset": str(item.get("quality_preset") or "").strip() or None,
            "scaling_mode": scaling_mode,
            "render_scale_pct": render_scale,
            "model_preset": model_preset,
            "model_variant": model_variant,
            "instruction": instruction,
            "mode": mode,
            "multiplier": multiplier,
            "target_fps": target_fps,
            "extra_params": extra_str,
        }
        slug = slugify_key(item.get("slug")) if item.get("slug") else build_pipeline_config_slug(t_slug, cand)
        cand_tup = _cfg_identity_tuple(cand)

        existing = by_slug.get(slug) or by_tuple.get(cand_tup)
        if existing is None:
            cur = conn.execute(
                """
                INSERT INTO pipeline_tech_config (
                    slug, technology_id, app_version, model_version, quality_preset,
                    scaling_mode, render_scale_pct, model_preset, model_variant, instruction,
                    mode, multiplier, target_fps, extra_params, origin
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'catalog');
                """,
                (
                    slug,
                    tech_id,
                    cand["app_version"],
                    cand["model_version"],
                    cand["quality_preset"],
                    cand["scaling_mode"],
                    cand["render_scale_pct"],
                    cand["model_preset"],
                    cand["model_variant"],
                    cand["instruction"],
                    cand["mode"],
                    cand["multiplier"],
                    cand["target_fps"],
                    cand["extra_params"],
                ),
            )
            new_row = {"id": int(cur.lastrowid), "slug": slug, "origin": "catalog", **cand}
            by_slug[slug] = new_row
            by_tuple[cand_tup] = new_row
            _tally(totals, "added")
        else:
            old_slug = str(existing.get("slug") or "").strip()
            old_tup = _cfg_identity_tuple(existing)
            changed = (
                old_slug != slug
                or old_tup != cand_tup
                or str(existing.get("origin") or "") != "catalog"
            )
            if changed:
                conn.execute(
                    """
                    UPDATE pipeline_tech_config
                    SET slug = ?, technology_id = ?, app_version = ?, model_version = ?, quality_preset = ?,
                        scaling_mode = ?, render_scale_pct = ?, model_preset = ?, model_variant = ?,
                        instruction = ?, mode = ?, multiplier = ?, target_fps = ?, extra_params = ?,
                        origin = 'catalog'
                    WHERE id = ?;
                    """,
                    (
                        slug,
                        tech_id,
                        cand["app_version"],
                        cand["model_version"],
                        cand["quality_preset"],
                        cand["scaling_mode"],
                        cand["render_scale_pct"],
                        cand["model_preset"],
                        cand["model_variant"],
                        cand["instruction"],
                        cand["mode"],
                        cand["multiplier"],
                        cand["target_fps"],
                        cand["extra_params"],
                        int(existing["id"]),
                    ),
                )
                if old_slug and old_slug != slug and by_slug.get(old_slug) is existing:
                    del by_slug[old_slug]
                if old_tup != cand_tup and by_tuple.get(old_tup) is existing:
                    del by_tuple[old_tup]
                existing.update({"slug": slug, "origin": "catalog", **cand})
                by_slug[slug] = existing
                by_tuple[cand_tup] = existing
                _tally(totals, "updated")
            else:
                _tally(totals, "unchanged")


def _sync_app_file(
    conn: sqlite3.Connection,
    app_file: Path,
    tech_id_by_slug: dict[str, int],
    totals: dict[str, int],
) -> None:
    doc = json.loads(app_file.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return

    title = str(doc.get("title") or "").strip()
    if not title:
        return
    app_slug = slugify_key(doc.get("slug") or app_file.stem or title)
    exe_name = str(doc.get("executable") or doc.get("executable_name") or "").strip() or None
    raw_supported = [slugify_key(s) for s in (doc.get("supported_technologies") or []) if str(s or "").strip()]
    if "tech_compat_configured" in doc:
        compat_cfg = 1 if doc.get("tech_compat_configured") else 0
    else:
        compat_cfg = 1 if raw_supported else 0

    # 1. Application
    app_row = conn.execute("SELECT * FROM application WHERE slug = ? LIMIT 1;", (app_slug,)).fetchone()
    if app_row is None:
        app_row = conn.execute(
            "SELECT * FROM application WHERE LOWER(TRIM(title)) = LOWER(TRIM(?)) LIMIT 1;",
            (title,),
        ).fetchone()

    if app_row is None:
        cur = conn.execute(
            """
            INSERT INTO application (slug, title, executable_name, version, tech_compat_configured, origin)
            VALUES (?, ?, ?, NULL, ?, 'catalog');
            """,
            (app_slug, title, exe_name, compat_cfg),
        )
        app_id = int(cur.lastrowid)
        _tally(totals, "added")
    else:
        ex_app = dict(app_row)
        app_id = int(ex_app["id"])
        # Preserve an already-configured local compat profile or executable if catalog omits them
        eff_compat = 1 if (compat_cfg == 1 or int(ex_app.get("tech_compat_configured") or 0) == 1) else 0
        ex_exe = str(ex_app.get("executable_name") or "").strip() or None
        eff_exe = exe_name if exe_name is not None else ex_exe
        changed = (
            str(ex_app.get("slug") or "") != app_slug
            or str(ex_app.get("title") or "") != title
            or ex_exe != eff_exe
            or int(ex_app.get("tech_compat_configured") or 0) != eff_compat
            or str(ex_app.get("origin") or "") != "catalog"
        )
        if changed:
            conn.execute(
                """
                UPDATE application
                SET slug = ?, title = ?, executable_name = ?, tech_compat_configured = ?, origin = 'catalog'
                WHERE id = ?;
                """,
                (app_slug, title, eff_exe, eff_compat, app_id),
            )
            _tally(totals, "updated")
        else:
            _tally(totals, "unchanged")

    # 2. Versions (matched by case-insensitive version_label)
    ex_vers = {
        str(r["version_label"]).strip().lower(): dict(r)
        for r in conn.execute(
            "SELECT * FROM application_version WHERE application_id = ?;",
            (app_id,),
        ).fetchall()
    }
    for v_item in doc.get("versions") or []:
        if isinstance(v_item, str):
            v_label, r_notes = v_item.strip(), None
        elif isinstance(v_item, dict):
            v_label = str(v_item.get("version_string") or v_item.get("version_label") or "").strip()
            r_notes = str(v_item.get("release_notes") or "").strip() or None
        else:
            continue
        if not v_label:
            continue
        ex_v = ex_vers.get(v_label.lower())
        if ex_v is None:
            cur = conn.execute(
                """
                INSERT INTO application_version (application_id, version_label, release_notes, origin)
                VALUES (?, ?, ?, 'catalog');
                """,
                (app_id, v_label, r_notes),
            )
            ex_vers[v_label.lower()] = {
                "id": int(cur.lastrowid),
                "version_label": v_label,
                "release_notes": r_notes,
                "origin": "catalog",
            }
            _tally(totals, "added")
        else:
            changed = (
                str(ex_v.get("version_label") or "") != v_label
                or (str(ex_v.get("release_notes") or "").strip() or None) != r_notes
                or str(ex_v.get("origin") or "") != "catalog"
            )
            if changed:
                conn.execute(
                    """
                    UPDATE application_version
                    SET version_label = ?, release_notes = ?, origin = 'catalog'
                    WHERE id = ?;
                    """,
                    (v_label, r_notes, int(ex_v["id"])),
                )
                ex_v.update({"version_label": v_label, "release_notes": r_notes, "origin": "catalog"})
                _tally(totals, "updated")
            else:
                _tally(totals, "unchanged")

    # 3. Scenes (matched by slug, fallback case-insensitive name)
    ex_scene_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM application_scene WHERE application_id = ?;",
            (app_id,),
        ).fetchall()
    ]
    sc_by_slug = {str(r["slug"]).strip(): r for r in ex_scene_rows if str(r.get("slug") or "").strip()}
    sc_by_name = {str(r["name"]).strip().lower(): r for r in ex_scene_rows}
    for sc_item in doc.get("scenes") or []:
        if not isinstance(sc_item, dict):
            continue
        sc_name = str(sc_item.get("name") or "").strip()
        if not sc_name:
            continue
        sc_slug = slugify_key(sc_item.get("slug") or sc_name)
        lp = str(sc_item.get("load_profile") or "").strip() or None
        rn = str(sc_item.get("route_notes") or "").strip() or None
        ex_sc = sc_by_slug.get(sc_slug) or sc_by_name.get(sc_name.lower())
        if ex_sc is None:
            cur = conn.execute(
                """
                INSERT INTO application_scene (application_id, slug, name, load_profile, route_notes, origin)
                VALUES (?, ?, ?, ?, ?, 'catalog');
                """,
                (app_id, sc_slug, sc_name, lp, rn),
            )
            new_sc = {
                "id": int(cur.lastrowid),
                "slug": sc_slug,
                "name": sc_name,
                "load_profile": lp,
                "route_notes": rn,
                "origin": "catalog",
            }
            sc_by_slug[sc_slug] = new_sc
            sc_by_name[sc_name.lower()] = new_sc
            _tally(totals, "added")
        else:
            old_sc_slug = str(ex_sc.get("slug") or "").strip()
            old_sc_name_key = str(ex_sc.get("name") or "").strip().lower()
            changed = (
                old_sc_slug != sc_slug
                or str(ex_sc.get("name") or "") != sc_name
                or (str(ex_sc.get("load_profile") or "").strip() or None) != lp
                or (str(ex_sc.get("route_notes") or "").strip() or None) != rn
                or str(ex_sc.get("origin") or "") != "catalog"
            )
            if changed:
                conn.execute(
                    """
                    UPDATE application_scene
                    SET slug = ?, name = ?, load_profile = ?, route_notes = ?, origin = 'catalog'
                    WHERE id = ?;
                    """,
                    (sc_slug, sc_name, lp, rn, int(ex_sc["id"])),
                )
                if old_sc_slug and old_sc_slug != sc_slug and sc_by_slug.get(old_sc_slug) is ex_sc:
                    del sc_by_slug[old_sc_slug]
                if old_sc_name_key and old_sc_name_key != sc_name.lower() and sc_by_name.get(old_sc_name_key) is ex_sc:
                    del sc_by_name[old_sc_name_key]
                ex_sc.update({"slug": sc_slug, "name": sc_name, "load_profile": lp, "route_notes": rn, "origin": "catalog"})
                sc_by_slug[sc_slug] = ex_sc
                sc_by_name[sc_name.lower()] = ex_sc
                _tally(totals, "updated")
            else:
                _tally(totals, "unchanged")

    # 4. Supported Technologies (additive link rows)
    ex_links = {
        int(r["technology_id"])
        for r in conn.execute(
            "SELECT technology_id FROM lnk_app_supported_tech WHERE application_id = ?;",
            (app_id,),
        ).fetchall()
    }
    for t_slug in raw_supported:
        tid = tech_id_by_slug.get(t_slug)
        if tid is None:
            continue
        if tid not in ex_links:
            conn.execute(
                "INSERT OR IGNORE INTO lnk_app_supported_tech (application_id, technology_id) VALUES (?, ?);",
                (app_id, tid),
            )
            ex_links.add(tid)
            _tally(totals, "added")
        else:
            _tally(totals, "unchanged")

    # 5. Tracked Settings (matched by setting_key; preserves ordered allowed_values & sort_order)
    ex_defs = {
        str(r["setting_key"]).strip(): dict(r)
        for r in conn.execute(
            "SELECT * FROM application_setting_def WHERE application_id = ?;",
            (app_id,),
        ).fetchall()
    }
    for sort_idx, sd_item in enumerate(doc.get("settings") or []):
        if not isinstance(sd_item, dict):
            continue
        s_label = str(sd_item.get("label") or sd_item.get("display_label") or "").strip()
        s_key = normalize_setting_key(sd_item.get("key") or sd_item.get("setting_key") or s_label)
        if not s_key or not s_label:
            continue
        s_type = str(sd_item.get("type") or sd_item.get("value_type") or "choice").strip().lower()
        if s_type not in ("choice", "boolean", "number", "text"):
            s_type = "choice"
        allowed_vals = (
            [str(v).strip() for v in (sd_item.get("allowed_values") or []) if v is not None and str(v).strip()]
            if s_type == "choice"
            else []
        )
        allowed_json = json.dumps(allowed_vals, ensure_ascii=False)
        ex_sd = ex_defs.get(s_key)
        if ex_sd is None:
            cur = conn.execute(
                """
                INSERT INTO application_setting_def (
                    application_id, setting_key, display_label, value_type,
                    allowed_values_json, sort_order, origin
                ) VALUES (?, ?, ?, ?, ?, ?, 'catalog');
                """,
                (app_id, s_key, s_label, s_type, allowed_json, sort_idx),
            )
            ex_defs[s_key] = {
                "id": int(cur.lastrowid),
                "setting_key": s_key,
                "display_label": s_label,
                "value_type": s_type,
                "allowed_values_json": allowed_json,
                "sort_order": sort_idx,
                "origin": "catalog",
            }
            _tally(totals, "added")
        else:
            changed = (
                str(ex_sd.get("display_label") or "") != s_label
                or str(ex_sd.get("value_type") or "") != s_type
                or parse_allowed_values(ex_sd.get("allowed_values_json")) != allowed_vals
                or int(ex_sd.get("sort_order") or 0) != sort_idx
                or str(ex_sd.get("origin") or "") != "catalog"
            )
            if changed:
                conn.execute(
                    """
                    UPDATE application_setting_def
                    SET display_label = ?, value_type = ?, allowed_values_json = ?,
                        sort_order = ?, origin = 'catalog'
                    WHERE id = ?;
                    """,
                    (s_label, s_type, allowed_json, sort_idx, int(ex_sd["id"])),
                )
                ex_sd.update(
                    {
                        "display_label": s_label,
                        "value_type": s_type,
                        "allowed_values_json": allowed_json,
                        "sort_order": sort_idx,
                        "origin": "catalog",
                    }
                )
                _tally(totals, "updated")
            else:
                _tally(totals, "unchanged")

    # 6. Presets (matched by slug, fallback case-insensitive name)
    ex_preset_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM application_presets WHERE application_id = ?;",
            (app_id,),
        ).fetchall()
    ]
    pr_by_slug = {str(r["slug"]).strip(): r for r in ex_preset_rows if str(r.get("slug") or "").strip()}
    pr_by_name = {str(r["name"]).strip().lower(): r for r in ex_preset_rows}
    for pr_item in doc.get("presets") or []:
        if not isinstance(pr_item, dict):
            continue
        p_name = str(pr_item.get("name") or "").strip()
        if not p_name:
            continue
        p_slug = slugify_key(pr_item.get("slug") or p_name)
        p_settings_str = _canonical_json_str(pr_item.get("settings"))
        ex_pr = pr_by_slug.get(p_slug) or pr_by_name.get(p_name.lower())
        if ex_pr is None:
            cur = conn.execute(
                """
                INSERT INTO application_presets (application_id, slug, name, settings_json, origin)
                VALUES (?, ?, ?, ?, 'catalog');
                """,
                (app_id, p_slug, p_name, p_settings_str),
            )
            new_pr = {
                "id": int(cur.lastrowid),
                "slug": p_slug,
                "name": p_name,
                "settings_json": p_settings_str,
                "origin": "catalog",
            }
            pr_by_slug[p_slug] = new_pr
            pr_by_name[p_name.lower()] = new_pr
            _tally(totals, "added")
        else:
            old_p_slug = str(ex_pr.get("slug") or "").strip()
            old_p_name_key = str(ex_pr.get("name") or "").strip().lower()
            changed = (
                old_p_slug != p_slug
                or str(ex_pr.get("name") or "") != p_name
                or _canonical_json_str(ex_pr.get("settings_json")) != p_settings_str
                or str(ex_pr.get("origin") or "") != "catalog"
            )
            if changed:
                conn.execute(
                    """
                    UPDATE application_presets
                    SET slug = ?, name = ?, settings_json = ?, origin = 'catalog'
                    WHERE id = ?;
                    """,
                    (p_slug, p_name, p_settings_str, int(ex_pr["id"])),
                )
                if old_p_slug and old_p_slug != p_slug and pr_by_slug.get(old_p_slug) is ex_pr:
                    del pr_by_slug[old_p_slug]
                if old_p_name_key and old_p_name_key != p_name.lower() and pr_by_name.get(old_p_name_key) is ex_pr:
                    del pr_by_name[old_p_name_key]
                ex_pr.update({"slug": p_slug, "name": p_name, "settings_json": p_settings_str, "origin": "catalog"})
                pr_by_slug[p_slug] = ex_pr
                pr_by_name[p_name.lower()] = ex_pr
                _tally(totals, "updated")
            else:
                _tally(totals, "unchanged")


def sync_catalog(
    conn: sqlite3.Connection,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Idempotently sync `catalog/` JSON files into `conn` inside a single transaction.

    Additive & non-destructive:
    - Matches rows by natural keys/slugs (preserving all local integer PKs and foreign keys).
    - Never deletes local-only apps, versions, scenes, settings, presets, technologies, or configs.
    - Skips immediately when `catalog_sync_hash` matches and `force=False`.
    """
    ensure_catalog_schema(conn)
    root = Path(catalog_dir)
    catalog_hash = compute_catalog_hash(root)
    if not catalog_hash:
        return {
            "skipped": True,
            "reason": "empty_catalog",
            "hash": "",
            "added": 0,
            "updated": 0,
            "unchanged": 0,
            "details": {},
        }

    meta = get_catalog_meta(conn)
    if not force and meta.get("catalog_sync_hash") == catalog_hash:
        return {
            "skipped": True,
            "reason": "hash_unchanged",
            "hash": catalog_hash,
            "added": 0,
            "updated": 0,
            "unchanged": 0,
            "details": {},
        }

    details: dict[str, dict[str, int]] = {
        "technologies": {"added": 0, "updated": 0, "unchanged": 0},
        "pipeline_configs": {"added": 0, "updated": 0, "unchanged": 0},
        "apps": {"added": 0, "updated": 0, "unchanged": 0},
    }

    conn.execute("SAVEPOINT catalog_sync_sp;")
    try:
        tech_id_by_slug = _sync_technologies(conn, root / "technologies.json", details["technologies"])
        _sync_pipeline_configs(conn, root / "pipeline_configs.json", tech_id_by_slug, details["pipeline_configs"])

        apps_dir = root / "apps"
        app_files = sorted(apps_dir.glob("*.json")) if apps_dir.is_dir() else []
        for af in app_files:
            _sync_app_file(conn, af, tech_id_by_slug, details["apps"])

        _set_catalog_meta(conn, "catalog_sync_hash", catalog_hash)
        _set_catalog_meta(conn, "catalog_last_synced_at", _utc_now_iso())
        _set_catalog_meta(conn, "catalog_schema_version", str(CATALOG_SCHEMA_VERSION))
        conn.execute("RELEASE SAVEPOINT catalog_sync_sp;")
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT catalog_sync_sp;")
        conn.execute("RELEASE SAVEPOINT catalog_sync_sp;")
        raise

    total_added = sum(bucket["added"] for bucket in details.values())
    total_updated = sum(bucket["updated"] for bucket in details.values())
    total_unchanged = sum(bucket["unchanged"] for bucket in details.values())
    return {
        "skipped": False,
        "reason": "synced",
        "hash": catalog_hash,
        "added": total_added,
        "updated": total_updated,
        "unchanged": total_unchanged,
        "details": details,
    }


def sync_catalog_db(
    db_path: Path | None = None,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper that opens a managed connection, runs `sync_catalog`, and commits."""
    resolved = db_path if db_path is not None else resolve_db_path()
    with get_connection(resolved) as conn:
        return sync_catalog(conn, catalog_dir=catalog_dir, force=force)


def _cli() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m catalog_sync",
        description="Export or idempotently sync Back Porch JSON reference catalog (`catalog/`).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Idempotently sync catalog/ JSON files into SQLite.")
    p_sync.add_argument("--db", type=str, default="", help="Optional path to SQLite DB.")
    p_sync.add_argument("--catalog", type=str, default=str(DEFAULT_CATALOG_DIR), help="Path to catalog/ directory.")
    p_sync.add_argument("--force", action="store_true", help="Force sync even if catalog hash is unchanged.")

    p_exp = sub.add_parser("export", help="Export reference library from SQLite into catalog/ JSON files.")
    p_exp.add_argument("--db", type=str, default="", help="Optional path to SQLite DB.")
    p_exp.add_argument("--catalog", type=str, default=str(DEFAULT_CATALOG_DIR), help="Path to catalog/ directory.")
    p_exp.add_argument(
        "--app",
        type=str,
        default="",
        help="Optional application ID or slug to export a single app instead of the full catalog.",
    )

    args = parser.parse_args()
    db_path = Path(args.db) if args.db else resolve_db_path()
    cat_dir = Path(args.catalog)

    if args.command == "sync":
        init_db(db_path)
        res = sync_catalog_db(db_path, catalog_dir=cat_dir, force=bool(args.force))
        if res["skipped"]:
            print(f"[OK] Reference catalog up to date ({res['reason']}).")
        else:
            print(
                f"[OK] Reference catalog synced: {res['added']} added, "
                f"{res['updated']} updated, {res['unchanged']} unchanged."
            )
        return

    if args.command == "export":
        init_db(db_path)
        with get_connection(db_path) as conn:
            if args.app:
                raw_app = str(args.app).strip()
                if raw_app.isdigit():
                    app_id = int(raw_app)
                else:
                    row = conn.execute(
                        "SELECT id FROM application WHERE slug = ? OR LOWER(TRIM(title)) = LOWER(TRIM(?)) LIMIT 1;",
                        (slugify_key(raw_app), raw_app),
                    ).fetchone()
                    if row is None:
                        raise SystemExit(f"Application '{raw_app}' not found.")
                    app_id = int(row["id"])
                res = export_app_to_catalog(conn, app_id, catalog_dir=cat_dir)
                print(
                    f"[OK] Exported '{res['title']}' -> {res['file_path']} "
                    f"({res['versions']} ver, {res['scenes']} scenes, "
                    f"{res['settings']} settings, {res['presets']} presets)."
                )
            else:
                res = export_all_to_catalog(conn, catalog_dir=cat_dir)
                print(
                    f"[OK] Exported catalog to {res['catalog_dir']}: "
                    f"{res['technologies_count']} technologies, "
                    f"{res['pipeline_configs_count']} pipeline configs, "
                    f"{res['apps_count']} apps."
                )


if __name__ == "__main__":
    _cli()
