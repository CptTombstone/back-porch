PRAGMA foreign_keys = ON;

-- 1. Core Lookup & Dimension Tables
CREATE TABLE IF NOT EXISTS project (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    name                    TEXT NOT NULL,
    description             TEXT,
    target_runs_per_case    INTEGER NOT NULL DEFAULT 3,
    min_valid_shots_per_run INTEGER NOT NULL DEFAULT 30,
    ts_created              TEXT NOT NULL DEFAULT (datetime('now')),
    ts_last_modified        TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS operating_system (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    type    TEXT NOT NULL CHECK (type IN ('Linux', 'Windows', 'Mac')),
    distro  TEXT,
    version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_profile (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    cpu        TEXT NOT NULL,
    gpu        TEXT NOT NULL,
    gpu_driver TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS display (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    model              TEXT NOT NULL,
    display_panel_type TEXT NOT NULL CHECK (display_panel_type IN ('OLED', 'LCD', 'LCD-with-FALD', 'CRT')),
    max_refresh_rate   REAL NOT NULL,
    max_resolution_w   INTEGER NOT NULL,
    max_resolution_h   INTEGER NOT NULL,
    vrr_type           TEXT NOT NULL CHECK (vrr_type IN ('No-VRR', 'G-sync-Module', 'G-sync-compatible/Freesync')),
    vrr_min_hz         REAL
);

CREATE TABLE IF NOT EXISTS peripheral (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    model             TEXT NOT NULL,
    type              TEXT NOT NULL CHECK (type IN ('MOUSE', 'KEYBOARD', 'CONTROLLER')),
    polling_rate_hz   INTEGER,
    connection_method TEXT NOT NULL CHECK (connection_method IN ('WIRED', 'RADIO', 'BLUETOOTH'))
);

CREATE TABLE IF NOT EXISTS frame_gen_technology (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT NOT NULL UNIQUE,
    vendor           TEXT NOT NULL,
    integration_type TEXT NOT NULL CHECK (integration_type IN ('external-app', 'in-game', 'driver', 'in-game-3rd-party'))
);

CREATE TABLE IF NOT EXISTS frame_gen_config (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    technology_id  INTEGER NOT NULL REFERENCES frame_gen_technology(id),
    app_version    TEXT,
    model_version  TEXT,
    quality_preset TEXT,
    mode           TEXT NOT NULL CHECK (mode IN ('FIXED', 'ADAPTIVE', 'DYNAMIC')),
    multiplier     REAL,
    target_fps     INTEGER,
    extra_params   TEXT -- JSON string for vendor-specific knobs (e.g. capture_api, queue_target)
);

-- 2. Test Case Matrix
CREATE TABLE IF NOT EXISTS test_case (
    id                            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id                    INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    operating_system_id           INTEGER REFERENCES operating_system(id),
    system_profile_id             INTEGER REFERENCES system_profile(id),
    display_id                    INTEGER NOT NULL REFERENCES display(id),
    peripheral_id                 INTEGER REFERENCES peripheral(id),
    frame_gen_config_id           INTEGER REFERENCES frame_gen_config(id),
    tested_app                    TEXT NOT NULL,
    tested_resolution_w           INTEGER,
    tested_resolution_h           INTEGER,
    tested_refresh_rate_hz        REAL NOT NULL,
    tested_v_sync_condition       TEXT NOT NULL CHECK (tested_v_sync_condition IN ('OFF', 'DOUBLE_BUFFER', 'TRIPLE_BUFFER', 'MAILBOX')),
    tested_v_sync_provider        TEXT CHECK (tested_v_sync_provider IN ('APP', 'DRIVER')),
    tested_vrr_condition          INTEGER NOT NULL CHECK (tested_vrr_condition IN (0, 1)),
    tested_latency_reduction_tech TEXT CHECK (tested_latency_reduction_tech IN ('Reflex', 'ULLM', 'LLM', 'ANTI-LAG1', 'ANTI-LAG2', 'XELL')),
    tested_framerate_cap          INTEGER,
    tested_framerate_cap_provider TEXT CHECK (tested_framerate_cap_provider IN ('DRIVER', 'RTSS', 'SPECIALK', 'APP')),
    status                        TEXT NOT NULL DEFAULT 'PLANNED' CHECK (status IN ('PLANNED', 'IN-PROGRESS', 'COMPLETED'))
);

-- 3. CSV Import (OSLTT)
CREATE TABLE IF NOT EXISTS test_run (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    test_case_id  INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
    title         TEXT NOT NULL,
    file_name     TEXT NOT NULL,
    file_hash     TEXT,
    run_timestamp TEXT NOT NULL,
    trigger_mode  TEXT,
    osltt_version TEXT,
    note          TEXT,
    UNIQUE (test_case_id, file_hash)
);

CREATE TABLE IF NOT EXISTS latency_measurement (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    test_run_id               INTEGER NOT NULL REFERENCES test_run(id) ON DELETE CASCADE,
    shot_number               INTEGER NOT NULL,
    click_time_ms             REAL NOT NULL,
    processing_latency_ms     REAL NOT NULL,
    display_latency_ms        REAL NOT NULL,
    total_system_input_lag_ms REAL NOT NULL,
    is_excluded               INTEGER NOT NULL DEFAULT 0 CHECK (is_excluded IN (0, 1)),
    UNIQUE (test_run_id, shot_number)
);

-- 4. CapFrameX Import
CREATE TABLE IF NOT EXISTS performance_capture (
    id                            INTEGER PRIMARY KEY AUTOINCREMENT,
    test_run_id                   INTEGER NOT NULL UNIQUE REFERENCES test_run(id) ON DELETE CASCADE,
    file_name                     TEXT NOT NULL,
    capture_hash                  TEXT NOT NULL,
    avg_gpu_active_ms             REAL,
    avg_gpu_core_load_pct         REAL,
    avg_gpu_core_clock_mhz        INTEGER,
    avg_gpu_power_limit_pct       REAL,
    avg_gpu_power_w               REAL,
    avg_gpu_temp_c                REAL,
    avg_cpu_core_clock_mhz        INTEGER,
    avg_cpu_core_max_load_pct     REAL,
    avg_cpu_total_load_pct        REAL,
    avg_cpu_power_w               REAL,
    avg_cpu_temp_c                REAL,
    avg_ms_between_presents       REAL,
    p99_ms_between_presents       REAL,
    avg_ms_between_display_change REAL,
    p99_ms_between_display_change REAL,
    avg_pc_latency_ms             REAL
);

-- Seed common Frame Generation technologies
INSERT OR IGNORE INTO frame_gen_technology (name, vendor, integration_type) VALUES
    ('LSFG',          'Lossless Scaling', 'external-app'),
    ('DLSS-FG',       'Nvidia',           'in-game'),
    ('Smooth Motion', 'Nvidia',           'driver'),
    ('FSR-FG',        'AMD',              'in-game'),
    ('AFMF',          'AMD',              'driver'),
    ('XeFG',          'Intel',            'in-game');