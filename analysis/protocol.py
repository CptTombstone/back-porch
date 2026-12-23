from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
import sqlite3
from typing import Any, Callable

from analysis.case_matrix import EXCLUDED_FROM_PUBLISH_STATUSES
from analysis.invariants import fg_factor_label
from capture.process_identity import (
    CaptureProcessSnapshot,
    ProcessIdentity,
    format_start_time_local,
    is_scaler_wrapper_exe,
    resolve_capture_processes,
)


@dataclass(frozen=True)
class SessionConflict:
    kind: str  # 'same_case' | 'cross_case'
    project_id: int
    test_case_id: int
    process: ProcessIdentity
    scaler: ProcessIdentity | None
    colliding_runs: tuple[dict[str, Any], ...]
    colliding_case_names: tuple[str, ...]
    summary: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "project_id": self.project_id,
            "test_case_id": self.test_case_id,
            "process": self.process.to_dict(),
            "scaler": self.scaler.to_dict() if self.scaler else None,
            "colliding_runs": [dict(r) for r in self.colliding_runs],
            "colliding_case_names": list(self.colliding_case_names),
            "summary": self.summary,
            "detail": self.detail,
        }


def _load_case_labels_conn(conn: sqlite3.Connection, project_id: int) -> dict[int, dict[str, Any]]:
    """Batch-load compact display labels and metadata for all test cases in a project (no N+1)."""
    tc_rows = conn.execute(
        """
        SELECT tc.id,
               tc.status,
               tc.scene_id,
               tc.tested_framerate_cap,
               tc.tested_refresh_rate_hz,
               a.title AS app_title,
               a.executable_name AS app_executable,
               sc.name AS scene_name,
               sc.load_profile AS scene_load_profile,
               (SELECT COUNT(*) FROM test_run tr WHERE tr.test_case_id = tc.id) AS run_count
        FROM test_case tc
        JOIN application a ON a.id = tc.application_id
        LEFT JOIN application_scene sc ON sc.id = tc.scene_id
        WHERE tc.project_id = ?
        ORDER BY tc.id ASC;
        """,
        (int(project_id),),
    ).fetchall()
    if not tc_rows:
        return {}

    case_ids = [int(r["id"]) for r in tc_rows]
    stacks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i in range(0, len(case_ids), 500):
        chunk = case_ids[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for sr in conn.execute(
            f"""
            SELECT l.test_case_id,
                   cfg.mode,
                   cfg.multiplier,
                   cfg.target_fps,
                   t.name AS technology_name,
                   t.reduces_latency,
                   t.generates_frames
            FROM lnk_case_tech_config l
            JOIN pipeline_tech_config cfg ON cfg.id = l.tech_config_id
            JOIN pipeline_technology t ON t.id = cfg.technology_id
            WHERE l.test_case_id IN ({ph})
            ORDER BY l.test_case_id ASC, l.pipeline_order ASC;
            """,
            chunk,
        ):
            stacks[int(sr["test_case_id"])].append(dict(sr))

    distinct_apps = {str(r["app_title"] or "").strip() for r in tc_rows if str(r["app_title"] or "").strip()}
    multi_app = len(distinct_apps) > 1
    distinct_scenes = {int(r["scene_id"]) for r in tc_rows if r["scene_id"] is not None}
    multi_scene = len(distinct_scenes) >= 2

    labels: dict[int, dict[str, Any]] = {}
    for r in tc_rows:
        cid = int(r["id"])
        st = stacks.get(cid, [])
        fg_items = [s for s in st if s.get("generates_frames")]
        lat_items = [s for s in st if s.get("reduces_latency") and not s.get("generates_frames")]
        if fg_items:
            fg_parts: list[str] = []
            for s in fg_items:
                t_name = str(s.get("technology_name") or "").strip()
                fac = fg_factor_label(s.get("mode"), s.get("multiplier"), s.get("target_fps"))
                fg_parts.append(f"{t_name} {fac}".strip() if fac else t_name)
            fg_txt = " + ".join(p for p in fg_parts if p) or "Baseline"
        else:
            fg_txt = "Baseline"
        if lat_items:
            lat_txt = " + ".join(str(s["technology_name"]) for s in lat_items)
            tech_txt = f"{fg_txt} + {lat_txt}" if fg_items else f"Baseline ({lat_txt})"
        else:
            tech_txt = fg_txt

        app_title = str(r["app_title"] or "Unknown")
        sc_id = int(r["scene_id"]) if r["scene_id"] is not None else None
        sc_name = str(r["scene_name"] or "").strip() or None
        sc_profile = str(r["scene_load_profile"] or "").strip() or None
        cap = r["tested_framerate_cap"]
        cap_bit = f" · {int(cap)}cap" if cap else ""
        sc_short = f" · {sc_name}" if (sc_name and multi_scene) else ""
        sc_full = f" · {sc_name}" if sc_name else ""
        short_label = f"#{cid}{sc_short} · {tech_txt}{cap_bit}" if sc_short else f"#{cid} {tech_txt}{cap_bit}"
        if multi_app:
            full_label = f"#{cid} {app_title}{sc_full} · {tech_txt}{cap_bit}"
        elif sc_name:
            full_label = f"#{cid} {sc_name} · {tech_txt}{cap_bit}"
        else:
            full_label = short_label
        labels[cid] = {
            "test_case_id": cid,
            "case_label": full_label,
            "short_label": short_label,
            "tech_label": tech_txt,
            "app_title": app_title,
            "app_executable": r["app_executable"],
            "scene_id": sc_id,
            "scene_name": sc_name,
            "scene_load_profile": sc_profile,
            "status": str(r["status"] or "PLANNED"),
            "run_count": int(r["run_count"] or 0),
        }
    return labels


def _active_case_scene_map_conn(conn: sqlite3.Connection, project_id: int) -> dict[int, int | None]:
    """Return ordered `{test_case_id: scene_id}` for active (non-excluded) test cases in a project."""
    excl = tuple(sorted(EXCLUDED_FROM_PUBLISH_STATUSES))
    ph = ", ".join("?" for _ in excl)
    rows = conn.execute(
        f"""
        SELECT id, scene_id
        FROM test_case
        WHERE project_id = ? AND UPPER(COALESCE(status, 'PLANNED')) NOT IN ({ph})
        ORDER BY id ASC;
        """,
        [int(project_id), *excl],
    ).fetchall()
    return {
        int(r["id"]): (int(r["scene_id"]) if r["scene_id"] is not None else None)
        for r in rows
    }


def _active_case_ids_conn(conn: sqlite3.Connection, project_id: int) -> list[int]:
    """Return IDs of active (non-excluded/non-archived) test cases in a project."""
    return list(_active_case_scene_map_conn(conn, project_id).keys())


def _resolve_block_by_scene_conn(
    conn: sqlite3.Connection,
    project_id: int,
    override: bool | None = None,
) -> bool:
    if override is not None:
        return bool(override)
    try:
        row = conn.execute(
            "SELECT block_queue_by_scene FROM project WHERE id = ?;",
            (int(project_id),),
        ).fetchone()
        if row is not None and row["block_queue_by_scene"] is not None:
            return bool(int(row["block_queue_by_scene"]))
    except sqlite3.OperationalError:
        pass
    return True


def _shuffle_cases_for_block(
    case_ids: list[int],
    scene_by_case: dict[int, int | None],
    *,
    block_by_scene: bool,
    prev_last_case_id: int | None,
    rand: random.Random,
) -> list[int]:
    """Shuffle case_ids for one RCBD block, optionally grouping contiguously by scene_id."""
    groups: dict[int | None, list[int]] = defaultdict(list)
    for cid in case_ids:
        groups[scene_by_case.get(int(cid))].append(int(cid))

    if not block_by_scene or len(groups) <= 1:
        shuffled = list(case_ids)
        rand.shuffle(shuffled)
        if len(shuffled) >= 2 and prev_last_case_id is not None and shuffled[0] == int(prev_last_case_id):
            swap_idx = rand.randint(1, len(shuffled) - 1)
            shuffled[0], shuffled[swap_idx] = shuffled[swap_idx], shuffled[0]
        return shuffled

    scene_keys = list(groups.keys())
    rand.shuffle(scene_keys)
    if prev_last_case_id is not None and int(prev_last_case_id) in scene_by_case:
        prev_scene = scene_by_case.get(int(prev_last_case_id))
        if scene_keys[0] == prev_scene and len(scene_keys) >= 2:
            swap_idx = rand.randint(1, len(scene_keys) - 1)
            scene_keys[0], scene_keys[swap_idx] = scene_keys[swap_idx], scene_keys[0]

    ordered: list[int] = []
    for sk in scene_keys:
        grp = list(groups[sk])
        rand.shuffle(grp)
        ordered.extend(grp)
    return ordered


def _last_case_of_block_conn(conn: sqlite3.Connection, project_id: int, block_index: int) -> int | None:
    """Return the last completed test_case_id of `block_index` (falling back to final slot if none completed)."""
    if block_index <= 0:
        return None
    row = conn.execute(
        """
        SELECT test_case_id
        FROM project_run_queue
        WHERE project_id = ? AND block_index = ? AND status = 'completed'
        ORDER BY COALESCE(completed_run_id, 0) DESC, position DESC, id DESC
        LIMIT 1;
        """,
        (int(project_id), int(block_index)),
    ).fetchone()
    if row is not None:
        return int(row["test_case_id"])
    fallback = conn.execute(
        """
        SELECT test_case_id
        FROM project_run_queue
        WHERE project_id = ? AND block_index = ?
        ORDER BY position DESC, id DESC
        LIMIT 1;
        """,
        (int(project_id), int(block_index)),
    ).fetchone()
    return int(fallback["test_case_id"]) if fallback is not None else None


def _generate_next_block_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    last_completed_case_id: int | None = None,
    block_by_scene: bool | None = None,
    rng: random.Random | None = None,
) -> int | None:
    """Create `block_index + 1` with a randomly shuffled permutation of active cases obeying boundary anti-repeat."""
    pid = int(project_id)
    scene_by_case = _active_case_scene_map_conn(conn, pid)
    active_ids = list(scene_by_case.keys())
    if not active_ids:
        return None

    rand = rng if rng is not None else random.Random()
    eff_block_by_scene = _resolve_block_by_scene_conn(conn, pid, block_by_scene)
    row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(row["max_b"]) if row else 0

    prev_last = last_completed_case_id
    if prev_last is None and max_block > 0:
        prev_last = _last_case_of_block_conn(conn, pid, max_block)

    shuffled = _shuffle_cases_for_block(
        active_ids,
        scene_by_case,
        block_by_scene=eff_block_by_scene,
        prev_last_case_id=prev_last,
        rand=rand,
    )

    next_block = max_block + 1
    conn.executemany(
        """
        INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status)
        VALUES (?, ?, ?, ?, 'pending');
        """,
        [(pid, next_block, pos, cid) for pos, cid in enumerate(shuffled)],
    )
    return next_block


def sync_queue_with_project_cases_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    rng: random.Random | None = None,
) -> bool:
    """
    Reconcile the active RCBD block with the project's current active test cases:
      - Removes pending rows for archived/excluded/deleted cases (never altering completed/skipped history).
      - Inserts newly added active cases into random remaining positions of the active block.
      - Generates Block 1 (or Block N+1) if no pending slots remain and active cases exist.
    Returns True if any rows were modified.
    """
    pid = int(project_id)
    rand = rng if rng is not None else random.Random()
    scene_by_case = _active_case_scene_map_conn(conn, pid)
    active_ids = list(scene_by_case.keys())
    active_set = set(active_ids)
    eff_block_by_scene = _resolve_block_by_scene_conn(conn, pid, block_by_scene)
    mutated = False

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(max_row["max_b"]) if max_row else 0

    if max_block == 0:
        if active_ids:
            _generate_next_block_conn(conn, pid, block_by_scene=eff_block_by_scene, rng=rand)
            return True
        return False

    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, position, test_case_id, status
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ?
            ORDER BY position ASC, id ASC;
            """,
            (pid, max_block),
        ).fetchall()
    ]

    # 1. Remove pending rows for cases no longer active (never alter completed or skipped history)
    stale_pending_ids = [
        int(r["id"]) for r in rows if r["status"] == "pending" and int(r["test_case_id"]) not in active_set
    ]
    if stale_pending_ids:
        ph = ", ".join("?" for _ in stale_pending_ids)
        conn.execute(f"DELETE FROM project_run_queue WHERE id IN ({ph});", stale_pending_ids)
        rows = [r for r in rows if int(r["id"]) not in set(stale_pending_ids)]
        mutated = True

    if not active_ids:
        return mutated

    pending_rows = [r for r in rows if r["status"] == "pending"]
    existing_case_ids = {int(r["test_case_id"]) for r in rows}
    missing_ids = [cid for cid in active_ids if cid not in existing_case_ids]

    # 2. If active block still has pending slots, insert newly created cases into remaining slots
    if pending_rows and missing_ids:
        max_pos = max((int(r["position"]) for r in rows), default=-1)
        avail_positions = sorted(int(r["position"]) for r in pending_rows) + [
            max_pos + 1 + i for i in range(len(missing_ids))
        ]
        combined: list[tuple[str, int, int | None]] = [
            ("existing", int(r["id"]), scene_by_case.get(int(r["test_case_id"]))) for r in pending_rows
        ]
        use_scene_insert = eff_block_by_scene and len(set(scene_by_case.values())) >= 2
        for cid in missing_ids:
            sc_id = scene_by_case.get(cid)
            if use_scene_insert:
                same_indices = [i for i, item in enumerate(combined) if item[2] == sc_id]
                if same_indices:
                    ins_at = rand.randint(same_indices[0], same_indices[-1] + 1)
                else:
                    ins_at = len(combined)
            else:
                ins_at = rand.randint(0, len(combined))
            combined.insert(ins_at, ("new", cid, sc_id))

        for pos, (kind, val, _sc) in zip(avail_positions, combined):
            if kind == "existing":
                conn.execute("UPDATE project_run_queue SET position = ? WHERE id = ?;", (pos, val))
            else:
                conn.execute(
                    """
                    INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status)
                    VALUES (?, ?, ?, ?, 'pending');
                    """,
                    (pid, max_block, pos, val),
                )
        mutated = True
        return mutated

    # 3. If no pending slots remain in the latest block, automatically roll over to Block N+1
    if not pending_rows:
        _generate_next_block_conn(conn, pid, block_by_scene=eff_block_by_scene, rng=rand)
        mutated = True

    return mutated


def _read_queue_snapshot_conn(conn: sqlite3.Connection, project_id: int) -> dict[str, Any]:
    pid = int(project_id)
    proj_row = conn.execute(
        "SELECT id, require_restart_between_cases, block_queue_by_scene, target_game_exe FROM project WHERE id = ?;",
        (pid,),
    ).fetchone()
    req_restart = bool(int(proj_row["require_restart_between_cases"])) if proj_row else True
    block_by_scene = (
        bool(int(proj_row["block_queue_by_scene"]))
        if (proj_row and proj_row["block_queue_by_scene"] is not None)
        else True
    )
    target_exe = str(proj_row["target_game_exe"] or "").strip() if proj_row else ""

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    block_index = int(max_row["max_b"]) if max_row else 0

    case_labels = _load_case_labels_conn(conn, pid)
    active_scene_map = _active_case_scene_map_conn(conn, pid)
    distinct_named_scenes = {sid for sid in active_scene_map.values() if sid is not None}
    distinct_scene_groups = set(active_scene_map.values())
    items: list[dict[str, Any]] = []
    if block_index > 0:
        q_rows = conn.execute(
            """
            SELECT id, project_id, block_index, position, test_case_id, status, completed_run_id, created_at
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ?
            ORDER BY position ASC, id ASC;
            """,
            (pid, block_index),
        ).fetchall()
        for qr in q_rows:
            cid = int(qr["test_case_id"])
            meta = case_labels.get(cid) or {}
            items.append(
                {
                    "id": int(qr["id"]),
                    "project_id": int(qr["project_id"]),
                    "block_index": int(qr["block_index"]),
                    "position": int(qr["position"]),
                    "test_case_id": cid,
                    "status": str(qr["status"]),
                    "completed_run_id": int(qr["completed_run_id"]) if qr["completed_run_id"] is not None else None,
                    "created_at": str(qr["created_at"] or ""),
                    "case_label": meta.get("case_label") or f"Case #{cid}",
                    "short_label": meta.get("short_label") or f"Case #{cid}",
                    "tech_label": meta.get("tech_label") or "",
                    "app_title": meta.get("app_title") or "",
                    "scene_id": meta.get("scene_id"),
                    "scene_name": meta.get("scene_name"),
                    "scene_load_profile": meta.get("scene_load_profile"),
                    "run_count": int(meta.get("run_count") or 0),
                }
            )

    completed_count = sum(1 for it in items if it["status"] == "completed")
    skipped_count = sum(1 for it in items if it["status"] == "skipped")
    pending_items = [it for it in items if it["status"] == "pending"]
    done_count = completed_count + skipped_count
    next_item = dict(pending_items[0]) if pending_items else None

    return {
        "project_id": pid,
        "block_index": block_index,
        "items": items,
        "next_item": next_item,
        "completed_count": completed_count,
        "skipped_count": skipped_count,
        "done_count": done_count,
        "pending_count": len(pending_items),
        "total_count": len(items),
        "require_restart_between_cases": req_restart,
        "block_queue_by_scene": block_by_scene,
        "distinct_scene_count": len(distinct_named_scenes),
        "has_multiple_scenes": len(distinct_scene_groups) >= 2,
        "target_game_exe": target_exe or None,
    }


def get_or_init_project_queue_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    rng: random.Random | None = None,
) -> tuple[dict[str, Any], bool]:
    """Ensure the active RCBD block exists and is synced, returning (queue_dict, mutated)."""
    mutated = sync_queue_with_project_cases_conn(
        conn, int(project_id), block_by_scene=block_by_scene, rng=rng
    )
    return _read_queue_snapshot_conn(conn, int(project_id)), mutated


def complete_queue_step_for_run_conn(
    conn: sqlite3.Connection,
    project_id: int,
    test_case_id: int,
    run_id: int,
    *,
    block_by_scene: bool | None = None,
    rng: random.Random | None = None,
) -> bool:
    """
    Mark the earliest pending queue slot for `test_case_id` in the active block as 'completed',
    auto-generating Block N+1 when the current block finishes.
    """
    pid = int(project_id)
    cid = int(test_case_id)
    rid = int(run_id)
    rand = rng if rng is not None else random.Random()

    sync_queue_with_project_cases_conn(conn, pid, block_by_scene=block_by_scene, rng=rand)

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(max_row["max_b"]) if max_row else 0
    if max_block <= 0:
        return False

    slot = conn.execute(
        """
        SELECT id
        FROM project_run_queue
        WHERE project_id = ? AND block_index = ? AND test_case_id = ? AND status = 'pending'
        ORDER BY position ASC, id ASC
        LIMIT 1;
        """,
        (pid, max_block, cid),
    ).fetchone()
    if slot is None:
        return False

    conn.execute(
        "UPDATE project_run_queue SET status = 'completed', completed_run_id = ? WHERE id = ?;",
        (rid, int(slot["id"])),
    )

    rem = conn.execute(
        "SELECT COUNT(*) FROM project_run_queue WHERE project_id = ? AND block_index = ? AND status = 'pending';",
        (pid, max_block),
    ).fetchone()
    if rem and int(rem[0]) == 0:
        _generate_next_block_conn(
            conn, pid, last_completed_case_id=cid, block_by_scene=block_by_scene, rng=rand
        )
    return True


def skip_queue_step_conn(
    conn: sqlite3.Connection,
    queue_item_id: int,
    *,
    block_by_scene: bool | None = None,
    rng: random.Random | None = None,
) -> tuple[int, dict[str, Any]]:
    """Mark a pending queue step as 'skipped' and roll over to Block N+1 if none remain."""
    row = conn.execute(
        "SELECT id, project_id, block_index, status FROM project_run_queue WHERE id = ?;",
        (int(queue_item_id),),
    ).fetchone()
    if row is None:
        raise ValueError(f"Queue item #{queue_item_id} not found.")
    pid = int(row["project_id"])
    b_idx = int(row["block_index"])
    if str(row["status"]) == "pending":
        conn.execute("UPDATE project_run_queue SET status = 'skipped' WHERE id = ?;", (int(queue_item_id),))
        rem = conn.execute(
            "SELECT COUNT(*) FROM project_run_queue WHERE project_id = ? AND block_index = ? AND status = 'pending';",
            (pid, b_idx),
        ).fetchone()
        if rem and int(rem[0]) == 0:
            _generate_next_block_conn(conn, pid, block_by_scene=block_by_scene, rng=rng)
    return pid, _read_queue_snapshot_conn(conn, pid)


def reshuffle_pending_block_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    rng: random.Random | None = None,
) -> tuple[dict[str, Any], bool]:
    """Randomly reorder ONLY 'pending' rows in the active block, never touching 'completed' or 'skipped' rows."""
    pid = int(project_id)
    rand = rng if rng is not None else random.Random()
    eff_block_by_scene = _resolve_block_by_scene_conn(conn, pid, block_by_scene)
    mutated = sync_queue_with_project_cases_conn(conn, pid, block_by_scene=eff_block_by_scene, rng=rand)

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(max_row["max_b"]) if max_row else 0
    if max_block <= 0:
        return _read_queue_snapshot_conn(conn, pid), mutated

    pending = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, position, test_case_id
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ? AND status = 'pending'
            ORDER BY position ASC, id ASC;
            """,
            (pid, max_block),
        ).fetchall()
    ]
    if len(pending) < 2:
        return _read_queue_snapshot_conn(conn, pid), mutated

    done_in_block = int(
        conn.execute(
            """
            SELECT COUNT(*)
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ? AND status != 'pending';
            """,
            (pid, max_block),
        ).fetchone()[0]
    )
    prev_last_case = (
        _last_case_of_block_conn(conn, pid, max_block - 1)
        if (done_in_block == 0 and max_block > 1)
        else None
    )

    positions = [int(r["position"]) for r in pending]
    orig_ids = [int(r["id"]) for r in pending]
    case_by_row = {int(r["id"]): int(r["test_case_id"]) for r in pending}
    scene_by_case = _active_case_scene_map_conn(conn, pid)
    pending_scene_groups: dict[int | None, list[int]] = defaultdict(list)
    for rid in orig_ids:
        pending_scene_groups[scene_by_case.get(case_by_row[rid])].append(rid)

    new_ids = list(orig_ids)
    if eff_block_by_scene and len(pending_scene_groups) >= 2:
        in_progress_scene: int | None = None
        has_in_progress_scene = False
        if done_in_block > 0:
            last_done = _last_case_of_block_conn(conn, pid, max_block)
            if last_done is not None and last_done in scene_by_case:
                cand_sc = scene_by_case[last_done]
                if cand_sc in pending_scene_groups:
                    in_progress_scene = cand_sc
                    has_in_progress_scene = True
        prev_block_scene = (
            scene_by_case.get(prev_last_case)
            if (prev_last_case is not None and prev_last_case in scene_by_case)
            else None
        )
        has_prev_block_scene = (
            done_in_block == 0
            and prev_last_case is not None
            and prev_last_case in scene_by_case
            and prev_block_scene in pending_scene_groups
        )

        for _ in range(8):
            skeys = list(pending_scene_groups.keys())
            if has_in_progress_scene:
                rest_keys = [k for k in skeys if k != in_progress_scene]
                rand.shuffle(rest_keys)
                skeys = [in_progress_scene, *rest_keys]
            else:
                rand.shuffle(skeys)
                if has_prev_block_scene and skeys[0] == prev_block_scene and len(skeys) >= 2:
                    swap_i = rand.randint(1, len(skeys) - 1)
                    skeys[0], skeys[swap_i] = skeys[swap_i], skeys[0]
            cand_ids: list[int] = []
            for sk in skeys:
                grp_rids = list(pending_scene_groups[sk])
                rand.shuffle(grp_rids)
                cand_ids.extend(grp_rids)
            new_ids = cand_ids
            if new_ids != orig_ids:
                break
    else:
        for _ in range(8):
            rand.shuffle(new_ids)
            if prev_last_case is not None and case_by_row[new_ids[0]] == prev_last_case:
                alt = [i for i in range(1, len(new_ids)) if case_by_row[new_ids[i]] != prev_last_case]
                if alt:
                    swap_i = rand.choice(alt)
                    new_ids[0], new_ids[swap_i] = new_ids[swap_i], new_ids[0]
            if new_ids != orig_ids:
                break

    for pos, row_id in zip(positions, new_ids):
        conn.execute("UPDATE project_run_queue SET position = ? WHERE id = ?;", (pos, row_id))
    mutated = True
    return _read_queue_snapshot_conn(conn, pid), mutated


# ---------------------------------------------------------------------------
# Process Session Integrity & Pre-Arm Restart Guard
# ---------------------------------------------------------------------------


def get_project_session_warnings_conn(conn: sqlite3.Connection, project_id: int) -> dict[str, Any]:
    """
    Detect same-case and (optionally) cross-case game session collisions across all active runs
    in a project using a single indexed batch query.

    Invariants enforced:
      - NULL / empty game_session_key rows (legacy imports) are NEVER grouped or flagged.
      - Collisions key strictly on composite `game_session_key` (`exe:pid:start_time_ms`),
        so recycled Windows PIDs with different start_time_ms never collide.
      - Scaler/wrapper keys (`scaler_session_key`) are stored separately and never trigger
        game-session duplicate warnings.
    """
    pid = int(project_id)
    proj_row = conn.execute(
        "SELECT require_restart_between_cases FROM project WHERE id = ?;",
        (pid,),
    ).fetchone()
    req_restart = bool(int(proj_row["require_restart_between_cases"])) if proj_row else True

    run_rows = conn.execute(
        """
        SELECT tr.id AS run_id,
               tr.test_case_id,
               tr.title AS run_title,
               tr.run_timestamp,
               tr.game_exe,
               tr.game_pid,
               tr.game_start_time_ms,
               tr.game_session_key,
               tr.scaler_exe,
               tr.scaler_pid,
               tr.scaler_start_time_ms,
               tr.scaler_session_key
        FROM test_run tr
        JOIN test_case tc ON tc.id = tr.test_case_id
        WHERE tc.project_id = ?
        ORDER BY tr.test_case_id ASC, tr.id ASC;
        """,
        (pid,),
    ).fetchall()

    run_num_by_id: dict[int, int] = {}
    per_case_counter: dict[int, int] = defaultdict(int)
    by_case_session: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    by_project_session: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rr in run_rows:
        rid = int(rr["run_id"])
        cid = int(rr["test_case_id"])
        per_case_counter[cid] += 1
        r_num = per_case_counter[cid]
        run_num_by_id[rid] = r_num

        g_key = str(rr["game_session_key"] or "").strip()
        if not g_key:
            continue
        item = {
            "run_id": rid,
            "run_number": r_num,
            "test_case_id": cid,
            "run_title": str(rr["run_title"] or f"Run {r_num}"),
            "game_exe": rr["game_exe"],
            "game_pid": int(rr["game_pid"]) if rr["game_pid"] is not None else None,
            "game_start_time_ms": int(rr["game_start_time_ms"]) if rr["game_start_time_ms"] is not None else None,
            "start_time_str": format_start_time_local(rr["game_start_time_ms"]),
            "game_session_key": g_key,
        }
        by_case_session[(cid, g_key)].append(item)
        by_project_session[g_key].append(item)

    by_run: dict[int, dict[str, Any]] = {}
    same_case_runs_by_case: dict[int, set[int]] = defaultdict(set)
    same_case_groups_by_case: dict[int, int] = defaultdict(int)
    same_case_details_by_case: dict[int, list[str]] = defaultdict(list)
    cross_case_runs_by_case: dict[int, set[int]] = defaultdict(set)

    # 1. Same-case duplicate game sessions
    for (cid, g_key), grp in by_case_session.items():
        if len(grp) < 2:
            continue
        same_case_groups_by_case[cid] += 1
        r_nums_all = [x["run_number"] for x in grp]
        first = grp[0]
        exe_lbl = first["game_exe"] or "Game"
        pid_txt = f"PID {first['game_pid']}" if first["game_pid"] is not None else "same launch"
        same_case_details_by_case[cid].append(
            f"Runs {', '.join(f'#{n}' for n in r_nums_all)} share {exe_lbl} ({pid_txt}, started {first['start_time_str']})"
        )
        for cur in grp:
            rid = int(cur["run_id"])
            same_case_runs_by_case[cid].add(rid)
            others = [x for x in grp if x["run_id"] != rid]
            entry = by_run.setdefault(rid, {"same_case_duplicate": None, "cross_case_duplicate": None})
            other_nums_str = ", ".join(f"#{o['run_number']}" for o in others)
            entry["same_case_duplicate"] = {
                "game_exe": cur["game_exe"],
                "game_pid": cur["game_pid"],
                "game_start_time_ms": cur["game_start_time_ms"],
                "start_time_str": cur["start_time_str"],
                "game_session_key": g_key,
                "group_size": len(grp),
                "colliding_run_ids": [int(o["run_id"]) for o in others],
                "colliding_run_numbers": [int(o["run_number"]) for o in others],
                "tooltip": (
                    f"Same game launch as Run {other_nums_str} "
                    f"({exe_lbl} · {pid_txt} · started {cur['start_time_str']})"
                ),
            }

    # 2. Cross-case shared game sessions (only when enabled on the project)
    if req_restart:
        has_cross = any(
            len({x["test_case_id"] for x in grp}) >= 2 for grp in by_project_session.values()
        )
        case_labels = _load_case_labels_conn(conn, pid) if has_cross else {}
        for g_key, grp in by_project_session.items():
            distinct_cases = {x["test_case_id"] for x in grp}
            if len(distinct_cases) < 2:
                continue
            by_cid_in_grp: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for item in grp:
                by_cid_in_grp[int(item["test_case_id"])].append(item)

            for cur in grp:
                rid = int(cur["run_id"])
                cid = int(cur["test_case_id"])
                cross_case_runs_by_case[cid].add(rid)
                colliding_cases: list[dict[str, Any]] = []
                tip_parts: list[str] = []
                for other_cid, other_runs in sorted(by_cid_in_grp.items()):
                    if other_cid == cid:
                        continue
                    c_lbl = (case_labels.get(other_cid) or {}).get("case_label") or f"Case #{other_cid}"
                    r_nums = [int(o["run_number"]) for o in other_runs]
                    colliding_cases.append(
                        {
                            "test_case_id": other_cid,
                            "case_label": c_lbl,
                            "run_ids": [int(o["run_id"]) for o in other_runs],
                            "run_numbers": r_nums,
                        }
                    )
                    runs_str = ", ".join(f"Run #{n}" for n in r_nums)
                    tip_parts.append(f"{c_lbl} ({runs_str})")

                exe_lbl = cur["game_exe"] or "Game"
                pid_txt = f"PID {cur['game_pid']}" if cur["game_pid"] is not None else "same launch"
                entry = by_run.setdefault(rid, {"same_case_duplicate": None, "cross_case_duplicate": None})
                entry["cross_case_duplicate"] = {
                    "game_exe": cur["game_exe"],
                    "game_pid": cur["game_pid"],
                    "game_start_time_ms": cur["game_start_time_ms"],
                    "start_time_str": cur["start_time_str"],
                    "game_session_key": g_key,
                    "colliding_cases": colliding_cases,
                    "colliding_case_names": [c["case_label"] for c in colliding_cases],
                    "tooltip": (
                        f"Shared game launch ({exe_lbl} · {pid_txt} · started {cur['start_time_str']}) "
                        f"with {'; '.join(tip_parts)}"
                    ),
                }

    by_case: dict[int, dict[str, Any]] = {}
    all_flagged_cases = set(same_case_runs_by_case.keys()) | set(cross_case_runs_by_case.keys())
    for cid in all_flagged_cases:
        sc_n = len(same_case_runs_by_case.get(cid, set()))
        cc_n = len(cross_case_runs_by_case.get(cid, set()))
        by_case[cid] = {
            "same_case_duplicate_run_count": sc_n,
            "same_case_group_count": int(same_case_groups_by_case.get(cid, 0)),
            "cross_case_duplicate_run_count": cc_n,
            "summary_label": f"{sc_n} runs same launch" if sc_n > 0 else "",
            "tooltip": "\n".join(same_case_details_by_case.get(cid, [])),
        }

    same_case_count = sum(1 for v in by_run.values() if v.get("same_case_duplicate"))
    cross_case_count = sum(1 for v in by_run.values() if v.get("cross_case_duplicate"))
    return {
        "project_id": pid,
        "require_restart_between_cases": req_restart,
        "by_run": by_run,
        "by_case": by_case,
        "same_case_count": same_case_count,
        "cross_case_count": cross_case_count,
    }


def check_live_session_conflict_conn(
    conn: sqlite3.Connection,
    project_id: int,
    test_case_id: int,
    *,
    resolver: Callable[..., CaptureProcessSnapshot] | None = None,
) -> SessionConflict | None:
    """
    Inspect the live OS game process and check whether its exact session fingerprint already exists
    on an active run in `test_case_id` ('same_case') or another case in `project_id` ('cross_case', if enabled).
    """
    pid = int(project_id)
    cid = int(test_case_id)

    row = conn.execute(
        """
        SELECT p.require_restart_between_cases,
               p.target_game_exe,
               a.title AS app_title,
               a.executable_name AS app_executable
        FROM test_case tc
        JOIN project p ON p.id = tc.project_id
        JOIN application a ON a.id = tc.application_id
        WHERE tc.id = ? AND tc.project_id = ?;
        """,
        (cid, pid),
    ).fetchone()
    if row is None:
        return None

    req_restart = bool(int(row["require_restart_between_cases"]))
    proj_target_exe = str(row["target_game_exe"] or "").strip()
    app_exe = str(row["app_executable"] or "").strip()
    eff_target_exe = proj_target_exe or (app_exe if (app_exe and not is_scaler_wrapper_exe(app_exe)) else "")
    app_hint = str(row["app_title"] or "").strip()

    resolve_fn = resolver if resolver is not None else resolve_capture_processes
    snap = resolve_fn(
        presentmon_pid=None,
        target_game_exe=eff_target_exe or None,
        app_hint=app_hint or None,
    )
    if snap is None or snap.game is None:
        return None

    game = snap.game
    matching_rows = conn.execute(
        """
        SELECT tr.id AS run_id,
               tr.test_case_id,
               tr.title AS run_title,
               tr.run_timestamp,
               (
                   SELECT COUNT(*)
                   FROM test_run tr2
                   WHERE tr2.test_case_id = tr.test_case_id AND tr2.id <= tr.id
               ) AS run_number
        FROM test_run tr
        JOIN test_case tc ON tc.id = tr.test_case_id
        WHERE tc.project_id = ? AND tr.game_session_key = ?
        ORDER BY tr.test_case_id ASC, tr.id ASC;
        """,
        (pid, game.session_key),
    ).fetchall()
    if not matching_rows:
        return None

    same_case_hits = [dict(r) for r in matching_rows if int(r["test_case_id"]) == cid]
    cross_case_hits = [dict(r) for r in matching_rows if int(r["test_case_id"]) != cid]

    case_labels = _load_case_labels_conn(conn, pid)
    proc_desc = f"{game.exe} · PID {game.pid} · started {game.start_time_str}"

    if same_case_hits:
        r_nums = ", ".join(f"Run #{int(h['run_number'])}" for h in same_case_hits)
        c_lbl = (case_labels.get(cid) or {}).get("case_label") or f"Case #{cid}"
        return SessionConflict(
            kind="same_case",
            project_id=pid,
            test_case_id=cid,
            process=game,
            scaler=snap.scaler,
            colliding_runs=tuple(same_case_hits),
            colliding_case_names=(c_lbl,),
            summary=f"Game launch already captured in {c_lbl} ({r_nums})",
            detail=(
                f"Detected running process {proc_desc}, which already recorded {r_nums} in {c_lbl}. "
                "Restart the game before capturing to ensure independent runs."
            ),
        )

    if req_restart and cross_case_hits:
        by_other: dict[int, list[int]] = defaultdict(list)
        for h in cross_case_hits:
            by_other[int(h["test_case_id"])].append(int(h["run_number"]))
        other_names = tuple(
            (case_labels.get(ocid) or {}).get("case_label") or f"Case #{ocid}"
            for ocid in sorted(by_other)
        )
        parts = [
            f"{(case_labels.get(ocid) or {}).get('case_label') or f'Case #{ocid}'} "
            f"({', '.join(f'Run #{n}' for n in nums)})"
            for ocid, nums in sorted(by_other.items())
        ]
        return SessionConflict(
            kind="cross_case",
            project_id=pid,
            test_case_id=cid,
            process=game,
            scaler=snap.scaler,
            colliding_runs=tuple(cross_case_hits),
            colliding_case_names=other_names,
            summary=f"Game launch already used by {', '.join(other_names)}",
            detail=(
                f"Detected running process {proc_desc}, which was already used for {'; '.join(parts)}. "
                "Restart the game before switching test cases to avoid sticky in-menu or frame-gen state."
            ),
        )

    return None
