-- Back Porch v3.0 Schema (SQLite user_version = 2)
-- Data Vault-inspired Capture Hub + Domain Satellites + Composable Pipeline Tech Stack
-- Target: SQLite 3.35+

PRAGMA foreign_keys = ON;
PRAGMA user_version = 2;

-- ============================================================================
-- 0. DATABASE METADATA & MULTI-AUTHOR PROVENANCE
-- ============================================================================

CREATE TABLE IF NOT EXISTS db_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hub_author (
    author_id    TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- ============================================================================
-- 1. EXPERIMENTAL DESIGN (Declared & Controlled Variables)
-- ============================================================================

CREATE TABLE IF NOT EXISTS project (
    id                            INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                           TEXT,
    author_id                     TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id            TEXT,
    name                          TEXT NOT NULL,
    description                   TEXT,
    primary_domain                TEXT NOT NULL DEFAULT 'latency' CHECK (
        primary_domain IN ('framerate', 'frametime', 'latency', 'efficiency')
    ),
    target_runs_per_case          INTEGER NOT NULL DEFAULT 3 CHECK (target_runs_per_case >= 1),
    min_valid_shots_per_run       INTEGER NOT NULL DEFAULT 30 CHECK (min_valid_shots_per_run >= 1),
    target_ci_moe_ms              REAL NOT NULL DEFAULT 2.0 CHECK (target_ci_moe_ms > 0),
    ci_target_mode                TEXT NOT NULL DEFAULT 'relative' CHECK (ci_target_mode IN ('relative', 'absolute')),
    ci_target_pct                 REAL NOT NULL DEFAULT 2.5 CHECK (ci_target_pct > 0),
    ts_created                    TEXT NOT NULL,
    ts_last_modified              TEXT NOT NULL,
    is_published                  INTEGER NOT NULL DEFAULT 0 CHECK (is_published IN (0, 1)),
    require_restart_between_cases INTEGER NOT NULL DEFAULT 1 CHECK (require_restart_between_cases IN (0, 1)),
    block_queue_by_scene          INTEGER NOT NULL DEFAULT 1 CHECK (block_queue_by_scene IN (0, 1)),
    queue_group_by_json           TEXT NOT NULL DEFAULT '["scene"]',
    queue_group_scope             TEXT NOT NULL DEFAULT 'within_block' CHECK (
        queue_group_scope IN ('within_block', 'across_blocks')
    ),
    restart_warn_mode             TEXT NOT NULL DEFAULT 'every_case' CHECK (
        restart_warn_mode IN ('off', 'group_change', 'every_case')
    ),
    target_game_exe               TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_project_uid ON project(uid);
CREATE INDEX IF NOT EXISTS idx_project_author ON project(author_id);

CREATE TABLE IF NOT EXISTS operating_system (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                TEXT,
    author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id TEXT,
    type               TEXT NOT NULL CHECK (type IN ('Windows', 'Linux', 'Mac')),
    distro             TEXT,
    version            TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_operating_system_uid ON operating_system(uid);
CREATE INDEX IF NOT EXISTS idx_operating_system_author ON operating_system(author_id);

CREATE TABLE IF NOT EXISTS system_profile (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                TEXT,
    author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id TEXT,
    cpu                TEXT NOT NULL,
    gpu                TEXT NOT NULL,
    ram                TEXT,
    tuning_notes       TEXT,
    gpu_driver         TEXT,  -- Deprecated legacy column (nullable for backward safety; driver belongs on test_case / sat_run_environment)
    gpu_ref_clock_mhz  REAL CHECK (gpu_ref_clock_mhz IS NULL OR gpu_ref_clock_mhz > 0),
    gpu_idle_power_w   REAL CHECK (gpu_idle_power_w IS NULL OR gpu_idle_power_w >= 0),
    gpu_tdp_w          REAL CHECK (gpu_tdp_w IS NULL OR gpu_tdp_w > 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_system_profile_uid ON system_profile(uid);
CREATE INDEX IF NOT EXISTS idx_system_profile_author ON system_profile(author_id);

CREATE TABLE IF NOT EXISTS component_profiles (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                TEXT,
    author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id TEXT,
    domain             TEXT NOT NULL CHECK (domain IN ('motherboard', 'ram', 'cpu', 'gpu')),
    name               TEXT NOT NULL,
    hardware_id        INTEGER REFERENCES system_profile(id) ON DELETE SET NULL,
    config_hash        TEXT NOT NULL,
    extra_json         TEXT,
    notes              TEXT,
    created_at         TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at         TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_component_profiles_uid ON component_profiles(uid);
CREATE INDEX IF NOT EXISTS idx_component_profiles_author ON component_profiles(author_id);
CREATE INDEX IF NOT EXISTS idx_component_profiles_hw ON component_profiles(hardware_id);
CREATE INDEX IF NOT EXISTS idx_component_profiles_domain_hash ON component_profiles(domain, config_hash);

CREATE TABLE IF NOT EXISTS sat_motherboard_profile (
    component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
    bios_version         TEXT,
    agesa_version        TEXT,
    bclk_mhz             REAL CHECK (bclk_mhz IS NULL OR bclk_mhz > 0),
    bclk_mode            TEXT CHECK (bclk_mode IS NULL OR bclk_mode IN ('sync', 'async_eclk')),
    rebar_enabled        INTEGER CHECK (rebar_enabled IS NULL OR rebar_enabled IN (0, 1)),
    spread_spectrum      INTEGER CHECK (spread_spectrum IS NULL OR spread_spectrum IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sat_ram_profile (
    component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
    ram_mts              INTEGER CHECK (ram_mts IS NULL OR ram_mts > 0),
    mclk_mhz             REAL CHECK (mclk_mhz IS NULL OR mclk_mhz > 0),
    uclk_mclk_ratio      TEXT,
    fclk_mhz             REAL CHECK (fclk_mhz IS NULL OR fclk_mhz > 0),
    primary_timings      TEXT,
    secondary_timings    TEXT
);

CREATE TABLE IF NOT EXISTS sat_cpu_profile (
    component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
    pbo_mode             TEXT,
    boost_override_mhz   INTEGER,
    co_summary           TEXT,
    ppt_w                REAL CHECK (ppt_w IS NULL OR ppt_w > 0),
    tdc_a                REAL CHECK (tdc_a IS NULL OR tdc_a > 0),
    edc_a                REAL CHECK (edc_a IS NULL OR edc_a > 0),
    smt_enabled          INTEGER CHECK (smt_enabled IS NULL OR smt_enabled IN (0, 1))
);

CREATE TABLE IF NOT EXISTS sat_gpu_profile (
    component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
    core_offset_mhz      INTEGER,
    core_vf_cap_mhz      INTEGER CHECK (core_vf_cap_mhz IS NULL OR core_vf_cap_mhz > 0),
    mem_offset_mhz       INTEGER,
    power_limit_pct      REAL CHECK (power_limit_pct IS NULL OR power_limit_pct > 0),
    voltage_mv           REAL CHECK (voltage_mv IS NULL OR voltage_mv > 0)
);

CREATE TABLE IF NOT EXISTS display (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                TEXT,
    author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id TEXT,
    model              TEXT NOT NULL,
    display_panel_type TEXT NOT NULL CHECK (display_panel_type IN ('OLED', 'LCD', 'LCD-with-FALD', 'CRT')),
    max_refresh_rate   REAL NOT NULL CHECK (max_refresh_rate > 0),
    max_resolution_w   INTEGER NOT NULL CHECK (max_resolution_w > 0),
    max_resolution_h   INTEGER NOT NULL CHECK (max_resolution_h > 0),
    vrr_type           TEXT NOT NULL CHECK (vrr_type IN ('G-sync-compatible/Freesync', 'G-sync-Module', 'No-VRR')),
    vrr_min_hz         REAL CHECK (vrr_min_hz IS NULL OR vrr_min_hz > 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_display_uid ON display(uid);
CREATE INDEX IF NOT EXISTS idx_display_author ON display(author_id);

CREATE TABLE IF NOT EXISTS peripheral (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                TEXT,
    author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id TEXT,
    model              TEXT NOT NULL,
    type               TEXT NOT NULL CHECK (type IN ('MOUSE', 'KEYBOARD', 'CONTROLLER')),
    polling_rate_hz    INTEGER CHECK (polling_rate_hz IS NULL OR polling_rate_hz > 0),
    connection_method  TEXT NOT NULL CHECK (connection_method IN ('WIRED', 'RADIO', 'BLUETOOTH'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_peripheral_uid ON peripheral(uid);
CREATE INDEX IF NOT EXISTS idx_peripheral_author ON peripheral(author_id);

CREATE TABLE IF NOT EXISTS application (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    slug                   TEXT,
    title                  TEXT NOT NULL,
    executable_name        TEXT,
    version                TEXT,
    tech_compat_configured INTEGER NOT NULL DEFAULT 0 CHECK (tech_compat_configured IN (0, 1)),
    origin                 TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local'))
);

CREATE INDEX IF NOT EXISTS idx_application_title ON application(LOWER(TRIM(title)));
CREATE UNIQUE INDEX IF NOT EXISTS idx_application_slug ON application(slug);

CREATE TABLE IF NOT EXISTS application_version (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id  INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
    version_label   TEXT NOT NULL,
    release_notes   TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    origin          TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local')),
    UNIQUE(application_id, version_label)
);

CREATE INDEX IF NOT EXISTS idx_application_version_app ON application_version(application_id);

CREATE TABLE IF NOT EXISTS application_setting_def (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id      INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
    setting_key         TEXT NOT NULL,
    display_label       TEXT NOT NULL,
    value_type          TEXT NOT NULL DEFAULT 'choice' CHECK (value_type IN ('choice', 'boolean', 'number', 'text')),
    allowed_values_json TEXT NOT NULL DEFAULT '[]',
    sort_order          INTEGER NOT NULL DEFAULT 0,
    origin              TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local')),
    UNIQUE(application_id, setting_key)
);

CREATE INDEX IF NOT EXISTS idx_application_setting_def_app ON application_setting_def(application_id, sort_order);

CREATE TABLE IF NOT EXISTS application_presets (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
    slug           TEXT,
    name           TEXT NOT NULL,
    settings_json  TEXT, -- Canonical JSON (sort_keys=True), e.g. {"path_tracing": true, "upscaler": "DLSS Quality"}
    origin         TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local'))
);

CREATE INDEX IF NOT EXISTS idx_application_presets_app ON application_presets(application_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_application_presets_app_slug ON application_presets(application_id, slug);

CREATE TABLE IF NOT EXISTS application_scene (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
    slug           TEXT,
    name           TEXT NOT NULL,
    load_profile   TEXT,
    route_notes    TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now')),
    origin         TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local')),
    UNIQUE(application_id, name)
);

CREATE INDEX IF NOT EXISTS idx_application_scene_app ON application_scene(application_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_application_scene_app_slug ON application_scene(application_id, slug);

-- Composable Pipeline Technologies (unifies Reconstruction, Frame Gen, and Latency Reduction)
CREATE TABLE IF NOT EXISTS pipeline_technology (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    slug              TEXT,
    name              TEXT NOT NULL UNIQUE,
    vendor            TEXT NOT NULL,
    integration_layer TEXT NOT NULL CHECK (
        integration_layer IN ('IN_GAME', 'INJECTOR_MOD', 'DRIVER', 'EXTERNAL_APP')
    ),
    mechanism         TEXT NOT NULL CHECK (
        mechanism IN ('CPU_GPU_SYNC', 'QUEUE_LIMIT', 'AI_INTERP', 'OPTICAL_FLOW', 'REPROJECTION_WARP', 'OTHER')
    ),
    stage_category    TEXT NOT NULL DEFAULT 'other' CHECK (
        stage_category IN ('reconstruction', 'frame_gen', 'latency', 'other')
    ),
    reduces_latency   INTEGER NOT NULL DEFAULT 0 CHECK (reduces_latency IN (0, 1)),
    generates_frames  INTEGER NOT NULL DEFAULT 0 CHECK (generates_frames IN (0, 1)),
    upscales_frames   INTEGER NOT NULL DEFAULT 0 CHECK (upscales_frames IN (0, 1)),
    denoises_frames   INTEGER NOT NULL DEFAULT 0 CHECK (denoises_frames IN (0, 1)),
    origin            TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_pipeline_technology_slug ON pipeline_technology(slug);

CREATE TABLE IF NOT EXISTS pipeline_tech_config (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    slug             TEXT,
    technology_id    INTEGER NOT NULL REFERENCES pipeline_technology(id) ON DELETE RESTRICT,
    app_version      TEXT,
    model_version    TEXT,
    quality_preset   TEXT,
    scaling_mode     TEXT,
    render_scale_pct REAL CHECK (render_scale_pct IS NULL OR (render_scale_pct > 0 AND render_scale_pct <= 200)),
    model_preset     TEXT,
    model_variant    TEXT,
    instruction      TEXT,
    mode             TEXT NOT NULL DEFAULT 'ON' CHECK (
        mode IN ('ON', 'OFF', 'BOOST', 'FIXED', 'ADAPTIVE', 'DYNAMIC', 'WARP_ONLY', 'WARP_EXTRA_FRAMES', 'CUSTOM')
    ),
    multiplier       REAL CHECK (multiplier IS NULL OR multiplier > 0),
    target_fps       INTEGER CHECK (target_fps IS NULL OR target_fps > 0),
    extra_params     TEXT, -- Canonical JSON (e.g. LSFG capture_api/queue_target/flow_scale; Reflex 2 draw_ahead/input_delay)
    origin           TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local'))
);

CREATE INDEX IF NOT EXISTS idx_pipeline_tech_config_tech ON pipeline_tech_config(technology_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pipeline_tech_config_slug ON pipeline_tech_config(slug);

CREATE TABLE IF NOT EXISTS catalog_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lnk_app_supported_tech (
    application_id INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
    technology_id  INTEGER NOT NULL REFERENCES pipeline_technology(id) ON DELETE CASCADE,
    PRIMARY KEY (application_id, technology_id)
);

CREATE INDEX IF NOT EXISTS idx_lnk_app_supported_tech_app ON lnk_app_supported_tech(application_id);
CREATE INDEX IF NOT EXISTS idx_lnk_app_supported_tech_tech ON lnk_app_supported_tech(technology_id);

CREATE TABLE IF NOT EXISTS test_case (
    id                            INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                           TEXT,
    author_id                     TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id            TEXT,
    project_id                    INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    application_id                INTEGER NOT NULL REFERENCES application(id) ON DELETE RESTRICT,
    application_version_id        INTEGER REFERENCES application_version(id) ON DELETE SET NULL,
    application_preset_id         INTEGER REFERENCES application_presets(id) ON DELETE SET NULL,
    scene_id                      INTEGER REFERENCES application_scene(id) ON DELETE SET NULL,
    setting_overrides_json        TEXT NOT NULL DEFAULT '{}',
    operating_system_id           INTEGER REFERENCES operating_system(id) ON DELETE RESTRICT,
    system_profile_id             INTEGER REFERENCES system_profile(id) ON DELETE RESTRICT,
    gpu_driver_version            TEXT,  -- Optional pinned GPU driver version for intentional driver A/B sweeps
    display_id                    INTEGER REFERENCES display(id) ON DELETE RESTRICT,
    peripheral_id                 INTEGER REFERENCES peripheral(id) ON DELETE RESTRICT,
    tested_resolution_w           INTEGER CHECK (tested_resolution_w IS NULL OR tested_resolution_w > 0),
    tested_resolution_h           INTEGER CHECK (tested_resolution_h IS NULL OR tested_resolution_h > 0),
    tested_refresh_rate_hz        REAL CHECK (tested_refresh_rate_hz IS NULL OR tested_refresh_rate_hz > 0),
    tested_v_sync_condition       TEXT CHECK (
        tested_v_sync_condition IS NULL
        OR tested_v_sync_condition IN ('OFF', 'DOUBLE_BUFFER', 'TRIPLE_BUFFER', 'MAILBOX')
    ),
    tested_v_sync_provider        TEXT CHECK (
        tested_v_sync_provider IS NULL OR tested_v_sync_provider IN ('APP', 'DRIVER')
    ),
    tested_vrr_condition          INTEGER CHECK (tested_vrr_condition IS NULL OR tested_vrr_condition IN (0, 1)),
    tested_framerate_cap          INTEGER CHECK (tested_framerate_cap IS NULL OR tested_framerate_cap >= 0),
    tested_framerate_cap_provider TEXT CHECK (
        tested_framerate_cap_provider IS NULL OR tested_framerate_cap_provider IN ('APP', 'DRIVER', 'RTSS', 'SPECIALK')
    ),
    input_stimulus                TEXT CHECK (
        input_stimulus IS NULL OR input_stimulus IN ('CLICK', 'MOUSE_MOVE', 'HOLD_CLICK', 'KEY_PRESS', 'GAMEPAD', 'AUDIO')
    ),
    input_action                  TEXT,  -- Optional exact trigger label, e.g. 'Left Click', '(L) Small Move'
    tech_stack_key                TEXT NOT NULL DEFAULT '',  -- Canonical ordered config IDs e.g. '12>45' for fast identity match
    status                        TEXT NOT NULL DEFAULT 'PLANNED' CHECK (
        status IN ('PLANNED', 'IN-PROGRESS', 'COMPLETED', 'COMPLETED-PRIVATE')
    ),
    is_baseline                   INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0, 1)),
    created_via                   TEXT DEFAULT NULL,
    updated_at                    TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_test_case_uid ON test_case(uid);
CREATE INDEX IF NOT EXISTS idx_test_case_author ON test_case(author_id);
CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);
CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);
CREATE INDEX IF NOT EXISTS idx_test_case_app_version ON test_case(application_version_id);
CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);
CREATE INDEX IF NOT EXISTS idx_test_case_scene ON test_case(scene_id);
CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);
CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);
CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);
CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);
CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);

CREATE TABLE IF NOT EXISTS lnk_case_tech_config (
    test_case_id   INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
    tech_config_id INTEGER NOT NULL REFERENCES pipeline_tech_config(id) ON DELETE RESTRICT,
    pipeline_order INTEGER NOT NULL CHECK (pipeline_order >= 1),
    PRIMARY KEY (test_case_id, tech_config_id),
    UNIQUE (test_case_id, pipeline_order)
);

CREATE INDEX IF NOT EXISTS idx_lnk_case_tech_cfg ON lnk_case_tech_config(tech_config_id);

CREATE TABLE IF NOT EXISTS lnk_test_case_profile (
    test_case_id         INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
    domain               TEXT NOT NULL CHECK (domain IN ('motherboard', 'ram', 'cpu', 'gpu')),
    component_profile_id INTEGER NOT NULL REFERENCES component_profiles(id) ON DELETE CASCADE,
    PRIMARY KEY (test_case_id, domain)
);

CREATE INDEX IF NOT EXISTS idx_lnk_test_case_profile_prof ON lnk_test_case_profile(component_profile_id);


-- ============================================================================
-- 2. EXECUTION & LINKING (Logical Run Grouping + Cross-Project Capture Sharing)
-- ============================================================================

-- Content-addressed immutable hardware & tuning configuration snapshots (SMBIOS + HWiNFO64)
CREATE TABLE IF NOT EXISTS hardware_snapshots (
    snapshot_hash    TEXT PRIMARY KEY,
    schema_version   INTEGER NOT NULL DEFAULT 1,
    created_at       TEXT NOT NULL,
    summary_label    TEXT,
    config_json      TEXT NOT NULL,
    raw_sources_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS test_run (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                  TEXT,
    author_id            TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id   TEXT,
    test_case_id         INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
    title                TEXT NOT NULL,
    run_timestamp        TEXT NOT NULL,
    note                 TEXT,
    game_exe             TEXT,
    game_pid             INTEGER,
    game_start_time_ms   INTEGER,
    game_session_key     TEXT,
    scaler_exe           TEXT,
    scaler_pid           INTEGER,
    scaler_start_time_ms INTEGER,
    scaler_session_key   TEXT,
    hw_snapshot_hash     TEXT REFERENCES hardware_snapshots(snapshot_hash),
    updated_at           TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_test_run_uid ON test_run(uid);
CREATE INDEX IF NOT EXISTS idx_test_run_author ON test_run(author_id);
CREATE INDEX IF NOT EXISTS idx_test_run_case ON test_run(test_case_id);
CREATE INDEX IF NOT EXISTS idx_test_run_game_session ON test_run(game_session_key);
CREATE INDEX IF NOT EXISTS idx_test_run_hw_snapshot ON test_run(hw_snapshot_hash);

CREATE TABLE IF NOT EXISTS project_run_queue (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id       INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    block_index      INTEGER NOT NULL CHECK (block_index >= 1),
    position         INTEGER NOT NULL CHECK (position >= 0),
    test_case_id     INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
    status           TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'skipped')),
    completed_run_id INTEGER REFERENCES test_run(id) ON DELETE SET NULL,
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_project_run_queue_proj_block_pos ON project_run_queue(project_id, block_index, position);
CREATE INDEX IF NOT EXISTS idx_project_run_queue_case ON project_run_queue(test_case_id);
CREATE INDEX IF NOT EXISTS idx_project_run_queue_completed_run ON project_run_queue(completed_run_id);

CREATE TABLE IF NOT EXISTS project_author_warning_prefs (
    project_id   INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    author_id    TEXT NOT NULL,
    warning_code TEXT NOT NULL,
    suppressed   INTEGER NOT NULL DEFAULT 0 CHECK (suppressed IN (0, 1)),
    updated_at   TEXT NOT NULL,
    PRIMARY KEY (project_id, author_id, warning_code)
);

CREATE INDEX IF NOT EXISTS idx_proj_author_warn_prefs_lookup ON project_author_warning_prefs(project_id, author_id);


-- ============================================================================
-- 3. RAW TRUTH HUB (Immutable Capture Artifacts)
-- ============================================================================

CREATE TABLE IF NOT EXISTS hub_capture (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                TEXT,
    author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id TEXT,
    source_system      TEXT NOT NULL CHECK (source_system IN ('OSLTT', 'PRESENTMON', 'CAPFRAMEX')),
    file_hash          TEXT NOT NULL,
    file_name          TEXT NOT NULL,
    ingest_method      TEXT NOT NULL DEFAULT 'FILE_IMPORT' CHECK (
        ingest_method IN ('FILE_IMPORT', 'FOLDER_WATCH', 'DIRECT_SERIAL', 'LEGACY_MIGRATION')
    ),
    captured_at        TEXT NOT NULL,
    UNIQUE (source_system, file_hash)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_hub_capture_uid ON hub_capture(uid);
CREATE INDEX IF NOT EXISTS idx_hub_capture_author ON hub_capture(author_id);

CREATE TABLE IF NOT EXISTS lnk_run_capture (
    test_run_id INTEGER NOT NULL REFERENCES test_run(id) ON DELETE CASCADE,
    capture_id  INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE RESTRICT,
    linked_at   TEXT NOT NULL,
    PRIMARY KEY (test_run_id, capture_id)
);

CREATE INDEX IF NOT EXISTS idx_lnk_run_capture_cap ON lnk_run_capture(capture_id);


-- ============================================================================
-- 4. GRAIN-ADJUSTED SOURCE SATELLITES
-- ============================================================================

-- 4A. OSLTT Satellites (Hardware End-to-End Measurement)
CREATE TABLE IF NOT EXISTS sat_osltt_meta (
    capture_id       INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    trigger_mode     TEXT,
    sensor_type      TEXT,
    mouse_action     TEXT,  -- Populated directly in Tier 2 serial mode, nullable for CSV imports
    osltt_version    TEXT,
    firmware_version TEXT,
    board_name       TEXT
);

CREATE TABLE IF NOT EXISTS sat_osltt_latency (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    capture_id                INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE CASCADE,
    shot_number               INTEGER NOT NULL,
    click_time_ms             REAL,
    processing_latency_ms     REAL,
    display_latency_ms        REAL,
    total_system_input_lag_ms REAL NOT NULL,
    is_excluded               INTEGER NOT NULL DEFAULT 0 CHECK (is_excluded IN (0, 1)),
    t10_ms                    REAL,
    t50_ms                    REAL,
    t90_ms                    REAL,
    t_centroid_ms             REAL,
    rise_time_ms              REAL,
    interp_step_count         INTEGER,
    contrast_adc              REAL,
    waveform_flags            TEXT,
    UNIQUE (capture_id, shot_number)
);

CREATE INDEX IF NOT EXISTS idx_sat_osltt_lat_cap ON sat_osltt_latency(capture_id, is_excluded);

-- Compressed per-shot raw OSLTT photodiode ADC traces (strictly isolated from hot-path queries)
CREATE TABLE IF NOT EXISTS sat_osltt_waveform (
    capture_id         INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE CASCADE,
    shot_index         INTEGER NOT NULL,
    sample_count       INTEGER NOT NULL,
    sample_interval_us REAL NOT NULL,
    baseline_adc       REAL,
    plateau_adc        REAL,
    adc_min            INTEGER,
    adc_max            INTEGER,
    encoding           TEXT NOT NULL DEFAULT 'delta_i16_zlib',
    adc_blob           BLOB NOT NULL,
    PRIMARY KEY (capture_id, shot_index)
);

-- 4B. PresentMon 2.6 Satellites (Hardware Telemetry + Frame Time + Sparse Latency Estimates)
CREATE TABLE IF NOT EXISTS sat_pm_hw_telemetry (
    capture_id        INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    avg_gpu_power_w   REAL,
    avg_gpu_load_pct  REAL,
    avg_gpu_temp_c    REAL,
    avg_gpu_clock_mhz INTEGER,
    avg_vram_used_mb  REAL,
    avg_cpu_load_pct  REAL,
    avg_cpu_clock_mhz INTEGER,
    avg_cpu_power_w   REAL,
    avg_cpu_temp_c    REAL
);

CREATE TABLE IF NOT EXISTS sat_pm_frametime (
    capture_id                    INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    app_exe                       TEXT,
    present_runtime               TEXT,
    present_mode                  TEXT,
    sync_interval                 INTEGER,
    allows_tearing                INTEGER,
    allows_tearing_pct            REAL,
    dropped_pct                   REAL,
    duration_s                    REAL,
    total_frames                  INTEGER,
    generated_frame_pct           REAL,
    avg_ms_between_presents       REAL,
    p99_ms_between_presents       REAL,
    p999_ms_between_presents      REAL,
    avg_ms_between_display_change REAL,
    p99_ms_between_display_change REAL,
    p999_ms_between_display_change REAL,
    avg_ms_until_displayed        REAL,
    avg_ms_render_present_latency REAL,
    avg_ms_gpu_latency            REAL,
    avg_ms_gpu_busy               REAL,
    avg_ms_gpu_wait               REAL,
    avg_ms_cpu_busy               REAL,
    avg_ms_cpu_wait               REAL,
    avg_abs_animation_error_ms    REAL,
    avg_flip_delay_ms             REAL,
    pso_compile_count             INTEGER,
    total_pso_compile_ms          REAL
);

-- Compressed per-frame PresentMon latency & timestamp series (1 row per capture, isolated from hot paths)
CREATE TABLE IF NOT EXISTS sat_pm_frame_series (
    capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    frame_count    INTEGER NOT NULL,
    valid_count    INTEGER NOT NULL DEFAULT 0,
    format_version INTEGER NOT NULL DEFAULT 1,
    columns_json   TEXT NOT NULL,
    payload        BLOB NOT NULL
);

-- Sparse compressed per-frame PresentMon PSO compilation events (1 row per capture with PSO > 0)
CREATE TABLE IF NOT EXISTS sat_pm_pso_series (
    capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    event_count    INTEGER NOT NULL,
    format_version INTEGER NOT NULL DEFAULT 1,
    columns_json   TEXT NOT NULL,
    summary_json   TEXT,
    payload        BLOB NOT NULL
);

-- 4C. CapFrameX Satellites (Hardware Telemetry + Frame Time + Per-Frame PC Latency)
CREATE TABLE IF NOT EXISTS sat_cfx_hw_telemetry (
    capture_id                INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    avg_gpu_core_load_pct     REAL,
    avg_gpu_core_clock_mhz    INTEGER,
    avg_gpu_power_limit_pct   REAL,
    avg_gpu_power_w           REAL,
    avg_gpu_temp_c            REAL,
    avg_vram_used_mb          REAL,
    avg_cpu_core_clock_mhz    INTEGER,
    avg_cpu_core_max_load_pct REAL,
    avg_cpu_total_load_pct    REAL,
    avg_cpu_power_w           REAL,
    avg_cpu_temp_c            REAL
);

CREATE TABLE IF NOT EXISTS sat_cfx_frametime (
    capture_id                    INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    present_mode                  TEXT,
    generated_frame_pct           REAL,
    avg_gpu_active_ms             REAL,
    avg_ms_cpu_busy               REAL,
    avg_ms_until_displayed        REAL,
    avg_ms_in_present_api         REAL,
    avg_ms_until_render_complete  REAL,
    avg_abs_animation_error_ms    REAL,
    avg_ms_between_presents       REAL,
    p99_ms_between_presents       REAL,
    p999_ms_between_presents      REAL,
    avg_ms_between_display_change REAL,
    p99_ms_between_display_change REAL,
    p999_ms_between_display_change REAL,
    avg_pc_latency_ms             REAL  -- Retained for legacy v1 captures lacking per-frame PcLatency
);

-- Compressed per-frame CapFrameX latency series (1 row per capture, isolated from hot paths)
CREATE TABLE IF NOT EXISTS sat_cfx_frame_series (
    capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    frame_count    INTEGER NOT NULL,
    valid_count    INTEGER NOT NULL DEFAULT 0,
    format_version INTEGER NOT NULL DEFAULT 1,
    columns_json   TEXT NOT NULL,
    payload        BLOB NOT NULL
);

-- Compressed per-frame PresentMon / CapFrameX frametime & display-time traces (isolated from hot paths)
CREATE TABLE IF NOT EXISTS sat_frametime_series (
    capture_id    INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    frame_count   INTEGER NOT NULL,
    encoding      TEXT NOT NULL DEFAULT 'f32_zlib_v1',
    presents_blob BLOB,
    display_blob  BLOB
);

-- 4D. Star Citizen Local Telemetry Satellites (Optional Fail-Soft Enrichment)
-- Hot-path summary satellite (1 row per capture_id)
CREATE TABLE IF NOT EXISTS sat_sc_telemetry_meta (
    capture_id               INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    sdk_version              TEXT NOT NULL DEFAULT 'sc-5.0.4',
    debug_info_enabled       INTEGER NOT NULL DEFAULT 0 CHECK (debug_info_enabled IN (0, 1)),
    sample_count             INTEGER NOT NULL DEFAULT 0,
    shard_id                 TEXT,
    shard_name               TEXT,
    game_mode                TEXT,
    location_hierarchy       TEXT,
    jurisdiction             TEXT,
    armistice_zone           INTEGER,
    locomotion_state         TEXT,
    vehicle_name             TEXT,
    vehicle_class            TEXT,
    master_mode              TEXT,
    menu_open_pct            REAL,
    server_fps_avg           REAL,
    server_fps_min           REAL,
    server_fps_p05           REAL,
    server_min_frame_ms_avg  REAL,
    server_max_frame_ms_max  REAL,
    server_hitch_count_total INTEGER,
    ping_ms_avg              REAL,
    ping_ms_max              REAL,
    packet_loss_pct_avg      REAL,
    packet_loss_pct_max      REAL,
    bps_in_avg               REAL,
    bps_out_avg              REAL,
    sc_client_fps_avg        REAL,
    sc_frame_time_ms_avg     REAL,
    sc_main_thread_ms_avg    REAL,
    sc_render_thread_ms_avg  REAL,
    sc_gpu_ms_avg            REAL,
    vram_used_mb_avg         REAL,
    vram_budget_mb           REAL,
    raw_extra_json           TEXT
);

-- Compressed 1 Hz timeline satellite (strictly isolated from hot read paths; decode on demand)
CREATE TABLE IF NOT EXISTS sat_sc_telemetry_series (
    capture_id  INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    encoding    TEXT NOT NULL DEFAULT 'json_zlib',
    tick_count  INTEGER NOT NULL,
    series_blob BLOB NOT NULL
);

-- 4D-bis. HWiNFO64 REST API Hardware Telemetry Satellite (Cold Compressed Series + Hot Summary JSON)
CREATE TABLE IF NOT EXISTS sat_hwinfo_series (
    capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    sample_count   INTEGER NOT NULL,
    format_version INTEGER NOT NULL DEFAULT 1,
    columns_json   TEXT NOT NULL,
    summary_json   TEXT NOT NULL,
    payload        BLOB NOT NULL
);

-- 4E. Observed Runtime Host Environment Satellite (Fail-Soft Auto-Snapshot on Live Captures)
CREATE TABLE IF NOT EXISTS sat_run_environment (
    capture_id         INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    gpu_name           TEXT,
    gpu_driver_version TEXT,
    cpu_name           TEXT,
    os_version         TEXT,
    display_name       TEXT,
    display_friendly_name TEXT,
    display_resolution TEXT,
    display_refresh_hz REAL,
    graphics_api       TEXT,
    capture_source     TEXT,
    captured_at        TEXT NOT NULL DEFAULT (datetime('now'))
);


-- ============================================================================
-- 5. CURATED CONCEPT VIEWS (Exposure / Analytical Layer)
-- ============================================================================

-- 5A. Hardware Telemetry (per source capture linked to a test run)
CREATE VIEW IF NOT EXISTS vw_run_hw_telemetry AS
SELECT
    lrc.test_run_id,
    hc.id AS capture_id,
    hc.source_system,
    1 AS source_priority,  -- Prefer CapFrameX (LibreHardwareMonitor) when both exist
    s.avg_gpu_core_load_pct AS avg_gpu_load_pct,
    s.avg_gpu_power_w,
    s.avg_gpu_temp_c,
    s.avg_gpu_core_clock_mhz AS avg_gpu_clock_mhz,
    s.avg_gpu_power_limit_pct,
    s.avg_vram_used_mb,
    s.avg_cpu_total_load_pct,
    s.avg_cpu_core_max_load_pct,
    s.avg_cpu_core_clock_mhz AS avg_cpu_clock_mhz,
    s.avg_cpu_power_w,
    s.avg_cpu_temp_c
FROM lnk_run_capture lrc
JOIN hub_capture hc ON hc.id = lrc.capture_id
JOIN sat_cfx_hw_telemetry s ON s.capture_id = hc.id

UNION ALL

SELECT
    lrc.test_run_id,
    hc.id AS capture_id,
    hc.source_system,
    2 AS source_priority,
    s.avg_gpu_load_pct,
    s.avg_gpu_power_w,
    s.avg_gpu_temp_c,
    s.avg_gpu_clock_mhz,
    NULL AS avg_gpu_power_limit_pct,
    s.avg_vram_used_mb,
    s.avg_cpu_load_pct AS avg_cpu_total_load_pct,
    NULL AS avg_cpu_core_max_load_pct,
    s.avg_cpu_clock_mhz,
    s.avg_cpu_power_w,
    s.avg_cpu_temp_c
FROM lnk_run_capture lrc
JOIN hub_capture hc ON hc.id = lrc.capture_id
JOIN sat_pm_hw_telemetry s ON s.capture_id = hc.id;

-- Coalesced single-row-per-run hardware telemetry (prefers CFX sensors, fills gaps like VRAM from PM)
CREATE VIEW IF NOT EXISTS vw_run_hw_telemetry_coalesced AS
SELECT
    test_run_id,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_gpu_load_pct END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_gpu_load_pct END)
    ) AS avg_gpu_load_pct,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_gpu_power_w END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_gpu_power_w END)
    ) AS avg_gpu_power_w,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_gpu_temp_c END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_gpu_temp_c END)
    ) AS avg_gpu_temp_c,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_gpu_clock_mhz END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_gpu_clock_mhz END)
    ) AS avg_gpu_clock_mhz,
    MAX(avg_gpu_power_limit_pct) AS avg_gpu_power_limit_pct,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_vram_used_mb END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_vram_used_mb END)
    ) AS avg_vram_used_mb,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_cpu_total_load_pct END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_cpu_total_load_pct END)
    ) AS avg_cpu_total_load_pct,
    MAX(avg_cpu_core_max_load_pct) AS avg_cpu_core_max_load_pct,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_cpu_clock_mhz END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_cpu_clock_mhz END)
    ) AS avg_cpu_clock_mhz,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_cpu_power_w END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_cpu_power_w END)
    ) AS avg_cpu_power_w,
    COALESCE(
        MAX(CASE WHEN source_system = 'CAPFRAMEX' THEN avg_cpu_temp_c END),
        MAX(CASE WHEN source_system = 'PRESENTMON' THEN avg_cpu_temp_c END)
    ) AS avg_cpu_temp_c
FROM vw_run_hw_telemetry
GROUP BY test_run_id;

-- 5B. Frame Time & Pacing (standardized across CapFrameX and PresentMon)
CREATE VIEW IF NOT EXISTS vw_run_frame_time AS
SELECT
    lrc.test_run_id,
    hc.id AS capture_id,
    hc.source_system,
    2 AS source_priority,
    s.avg_ms_between_presents,
    s.p99_ms_between_presents,
    s.p999_ms_between_presents,
    s.avg_ms_between_display_change,
    s.p99_ms_between_display_change,
    s.p999_ms_between_display_change,
    s.avg_gpu_active_ms AS avg_gpu_busy_ms,
    CASE
        WHEN s.avg_gpu_active_ms > 0 AND s.avg_ms_between_presents > 0
        THEN (s.avg_gpu_active_ms / s.avg_ms_between_presents) * 100.0
    END AS avg_gpu_busy_pct,
    s.avg_ms_cpu_busy,
    s.avg_ms_until_displayed,
    s.avg_ms_in_present_api,
    s.avg_ms_until_render_complete,
    s.present_mode,
    s.generated_frame_pct,
    s.avg_abs_animation_error_ms,
    NULL AS pso_compile_count,
    s.avg_pc_latency_ms AS legacy_avg_pc_latency_ms
FROM lnk_run_capture lrc
JOIN hub_capture hc ON hc.id = lrc.capture_id
JOIN sat_cfx_frametime s ON s.capture_id = hc.id

UNION ALL

SELECT
    lrc.test_run_id,
    hc.id AS capture_id,
    hc.source_system,
    1 AS source_priority,  -- Prefer PresentMon 2.6 for native ETW frame pacing & PresentMode
    s.avg_ms_between_presents,
    s.p99_ms_between_presents,
    s.p999_ms_between_presents,
    s.avg_ms_between_display_change,
    s.p99_ms_between_display_change,
    s.p999_ms_between_display_change,
    s.avg_ms_gpu_busy AS avg_gpu_busy_ms,
    CASE
        WHEN s.avg_ms_gpu_busy > 0 AND s.avg_ms_between_presents > 0
        THEN (s.avg_ms_gpu_busy / s.avg_ms_between_presents) * 100.0
    END AS avg_gpu_busy_pct,
    s.avg_ms_cpu_busy,
    s.avg_ms_until_displayed,
    NULL AS avg_ms_in_present_api,
    NULL AS avg_ms_until_render_complete,
    s.present_mode,
    s.generated_frame_pct,
    s.avg_abs_animation_error_ms,
    s.pso_compile_count,
    NULL AS legacy_avg_pc_latency_ms
FROM lnk_run_capture lrc
JOIN hub_capture hc ON hc.id = lrc.capture_id
JOIN sat_pm_frametime s ON s.capture_id = hc.id;

-- 5C. Normalized Latency Samples mapped to the canonical pipeline taxonomy:
--     END_TO_END           = Peripheral + PC Latency + Display (Hardware Truth)
--     PC_LATENCY           = USB SW + Sampling + Game + Render Queue + GPU + Composite
--     GAME_RENDER_LATENCY  = Instrumented Simulation Start -> Flip
--     RENDER_LATENCY       = Render Submit/Queue -> GPU Render Complete
--     RENDER_TO_DISPLAY    = Present -> Display Flip (MsUntilDisplayed)
--     PERIPHERAL           = Mouse/Input hardware trigger -> OS
--     DISPLAY_RESPONSE     = Display pixel transition rise time
CREATE VIEW IF NOT EXISTS vw_run_latency_samples AS
-- OSLTT End-to-End Hardware Measurement (Gold Standard)
SELECT
    lrc.test_run_id,
    s.capture_id,
    s.id AS sample_row_id,
    'END_TO_END' AS latency_stage,
    'HARDWARE_MEASUREMENT' AS measurement_class,
    'OSLTT' AS source_system,
    'OSLTT_TOTAL' AS source_metric,
    1 AS stage_priority,
    s.shot_number AS sample_index,
    NULL AS timestamp_s,
    s.total_system_input_lag_ms AS latency_ms,
    s.is_excluded
FROM lnk_run_capture lrc
JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id

UNION ALL

-- OSLTT Peripheral Component
SELECT
    lrc.test_run_id,
    s.capture_id,
    s.id AS sample_row_id,
    'PERIPHERAL' AS latency_stage,
    'HARDWARE_MEASUREMENT' AS measurement_class,
    'OSLTT' AS source_system,
    'OSLTT_CLICK' AS source_metric,
    1 AS stage_priority,
    s.shot_number AS sample_index,
    NULL AS timestamp_s,
    s.click_time_ms AS latency_ms,
    s.is_excluded
FROM lnk_run_capture lrc
JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
WHERE s.click_time_ms IS NOT NULL

UNION ALL

-- OSLTT Display Pixel Response Component
SELECT
    lrc.test_run_id,
    s.capture_id,
    s.id AS sample_row_id,
    'DISPLAY_RESPONSE' AS latency_stage,
    'HARDWARE_MEASUREMENT' AS measurement_class,
    'OSLTT' AS source_system,
    'OSLTT_DISPLAY_RESPONSE' AS source_metric,
    1 AS stage_priority,
    s.shot_number AS sample_index,
    NULL AS timestamp_s,
    s.display_latency_ms AS latency_ms,
    s.is_excluded
FROM lnk_run_capture lrc
JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
WHERE s.display_latency_ms IS NOT NULL;


-- ============================================================================
-- 6. SEED DATA (Canonical Pipeline Technologies)
-- ============================================================================

INSERT OR IGNORE INTO pipeline_technology (name, vendor, integration_layer, mechanism, stage_category, reduces_latency, generates_frames, upscales_frames, denoises_frames) VALUES
    ('Reflex',                       'NVIDIA',           'IN_GAME',      'CPU_GPU_SYNC',      'latency',        1, 0, 0, 0),
    ('Reflex 2 Frame Warp',          'NVIDIA',           'IN_GAME',      'REPROJECTION_WARP', 'latency',        1, 1, 0, 0),
    ('Reflex 2 Frame Warp (Mod)',    'NVIDIA/Community', 'INJECTOR_MOD', 'REPROJECTION_WARP', 'latency',        1, 1, 0, 0),
    ('ULLM',                         'NVIDIA',           'DRIVER',       'QUEUE_LIMIT',       'latency',        1, 0, 0, 0),
    ('LLM',                          'NVIDIA',           'DRIVER',       'QUEUE_LIMIT',       'latency',        1, 0, 0, 0),
    ('ANTI-LAG1',                    'AMD',              'DRIVER',       'QUEUE_LIMIT',       'latency',        1, 0, 0, 0),
    ('ANTI-LAG2',                    'AMD',              'IN_GAME',      'CPU_GPU_SYNC',      'latency',        1, 0, 0, 0),
    ('XELL',                         'Intel',            'IN_GAME',      'CPU_GPU_SYNC',      'latency',        1, 0, 0, 0),
    ('DLSS-FG',                      'NVIDIA',           'IN_GAME',      'AI_INTERP',         'frame_gen',      0, 1, 0, 0),
    ('DLSS-MFG',                     'NVIDIA',           'IN_GAME',      'AI_INTERP',         'frame_gen',      0, 1, 0, 0),
    ('Smooth Motion',                'NVIDIA',           'DRIVER',       'AI_INTERP',         'frame_gen',      0, 1, 0, 0),
    ('FSR-FG',                       'AMD',              'IN_GAME',      'OPTICAL_FLOW',      'frame_gen',      0, 1, 0, 0),
    ('AFMF',                         'AMD',              'DRIVER',       'OPTICAL_FLOW',      'frame_gen',      0, 1, 0, 0),
    ('XeFG',                         'Intel',            'IN_GAME',      'AI_INTERP',         'frame_gen',      0, 1, 0, 0),
    ('LSFG',                         'Lossless Scaling', 'EXTERNAL_APP', 'OPTICAL_FLOW',      'frame_gen',      0, 1, 0, 0),
    ('DLSS-SR',                      'NVIDIA',           'IN_GAME',      'AI_INTERP',         'reconstruction', 0, 0, 1, 0),
    ('DLSS-RR',                      'NVIDIA',           'IN_GAME',      'AI_INTERP',         'reconstruction', 0, 0, 1, 1),
    ('AMD FSR',                      'AMD',              'IN_GAME',      'AI_INTERP',         'reconstruction', 0, 0, 1, 0),
    ('Intel XeSS',                   'Intel',            'IN_GAME',      'AI_INTERP',         'reconstruction', 0, 0, 1, 0),
    ('Unreal TSR',                   'Epic Games',       'IN_GAME',      'OTHER',             'reconstruction', 0, 0, 1, 0),
    ('Native',                       'Generic',          'IN_GAME',      'OTHER',             'reconstruction', 0, 0, 1, 0);
