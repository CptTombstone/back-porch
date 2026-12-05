let projects = [];
let refData = {};
let currentProject = null;
let currentCases = [];
let selectedCase = null;
let editingCaseId = null;
let lastUsedCaseTemplate = null;

let sortField = "id";
let sortAsc = true;

async function api(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

function fmt(val, digits = 2) {
  return val === null || val === undefined ? "—" : Number(val).toFixed(digits);
}

function fmtP(p) {
  if (p === null || p === undefined) return "—";
  if (p < 0.0001) return "< 0.0001";
  return p.toFixed(4);
}

function openModal(id) { document.getElementById(id).classList.remove("hidden"); }
function closeModal(id) { document.getElementById(id).classList.add("hidden"); }

function parseExtraJson(raw) {
  if (!raw) return {};
  if (typeof raw === "object") return raw;
  try { return JSON.parse(raw); } catch { return {}; }
}

function formatExtraSummary(raw) {
  const obj = parseExtraJson(raw);
  const parts = Object.entries(obj).map(([k, v]) => `${k}=${v}`);
  return parts.length ? parts.join(", ") : null;
}

function formatLsVersionTag(appVersion, modelVersion) {
  const parts = [];
  if (appVersion) parts.push(`LS-${String(appVersion).trim()}`);
  if (modelVersion) parts.push(`LSFG-${String(modelVersion).trim()}`);
  return parts.length ? parts.join("-") : null;
}

function neutralPill(text) {
  return `<span class="inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] bg-slate-800/80 border-slate-700 text-slate-300">${text}</span>`;
}

// Interpolates a normalized warmth value t in [0, 1] from cold blue (0) -> amber (0.5) -> warm red (1)
function heatPillStyle(t) {
  const clamped = Math.max(0, Math.min(1, t));
  let r, g, b;
  if (clamped < 0.5) {
    const k = clamped / 0.5;
    r = Math.round(37 + k * (245 - 37));
    g = Math.round(130 + k * (158 - 130));
    b = Math.round(246 + k * (11 - 246));
  } else {
    const k = (clamped - 0.5) / 0.5;
    r = Math.round(245 + k * (239 - 245));
    g = Math.round(158 + k * (68 - 158));
    b = Math.round(11 + k * (68 - 11));
  }
  return `background-color: rgba(${r}, ${g}, ${b}, 0.18); border-color: rgba(${r}, ${g}, ${b}, 0.55); color: rgb(${Math.min(255, r + 55)}, ${Math.min(255, g + 55)}, ${Math.min(255, b + 55)});`;
}

function renderCaptureApiBadge(apiVal) {
  const upper = String(apiVal).toUpperCase();
  if (upper === "DXGI") {
    return `<span class="inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold bg-emerald-500/15 border-emerald-400/50 text-emerald-300">DXGI</span>`;
  }
  if (upper === "WGC") {
    return `<span class="inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold bg-fuchsia-500/15 border-fuchsia-400/50 text-fuchsia-300">WGC</span>`;
  }
  return neutralPill(apiVal);
}

function renderQueueTargetBadge(qtVal) {
  const num = Number(qtVal);
  const t = Number.isFinite(num) ? num / 2 : 0;
  return `<span class="inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold" style="${heatPillStyle(t)}">QT=${qtVal}</span>`;
}

function renderFlowScaleBadge(fsVal) {
  const num = Number(fsVal);
  const t = Number.isFinite(num) ? 1 - num / 100 : 0;
  return `<span class="inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold" style="${heatPillStyle(t)}">FS=${fsVal}%</span>`;
}

function stringToHue(str) {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    hash = (hash * 31 + str.charCodeAt(i)) | 0;
  }
  return Math.abs(hash) % 360;
}

function versionPillStyle(preferredHue) {
  const hue = preferredHue % 360;
  return `background-color: hsla(${hue}, 78%, 52%, 0.16); border-color: hsla(${hue}, 82%, 62%, 0.52); color: hsl(${hue}, 90%, 74%);`;
}

function renderVersionBadges(appVersion, modelVersion) {
  const pills = [];
  if (appVersion) {
    const appStr = String(appVersion).trim();
    const hue = (stringToHue(`LS:${appStr}`) * 73) % 360;
    pills.push(
      `<span class="inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold" style="${versionPillStyle(hue)}">LS ${appStr}</span>`
    );
  }
  if (modelVersion) {
    const modelStr = String(modelVersion).trim();
    const hue = (stringToHue(`LSFG:${modelStr}`) * 97 + 140) % 360;
    pills.push(
      `<span class="inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold" style="${versionPillStyle(hue)}">LSFG ${modelStr}</span>`
    );
  }
  return pills.join("");
}

function renderExtraBadges(raw) {
  const obj = parseExtraJson(raw);
  const badges = [];
  if (obj.capture_api !== undefined && obj.capture_api !== null && obj.capture_api !== "") {
    badges.push(renderCaptureApiBadge(obj.capture_api));
  }
  if (obj.queue_target !== undefined && obj.queue_target !== null && obj.queue_target !== "") {
    badges.push(renderQueueTargetBadge(obj.queue_target));
  }
  if (obj.flow_scale !== undefined && obj.flow_scale !== null && obj.flow_scale !== "") {
    badges.push(renderFlowScaleBadge(obj.flow_scale));
  }
  for (const [k, v] of Object.entries(obj)) {
    if (!["capture_api", "queue_target", "flow_scale"].includes(k) && v !== null && v !== undefined && v !== "") {
      badges.push(neutralPill(`${k}=${v}`));
    }
  }
  return badges.length ? `<div class="flex flex-wrap items-center gap-1 mt-1">${badges.join("")}</div>` : "";
}

function slugToken(val) {
  return String(val ?? "")
    .trim()
    .toUpperCase()
    .replace(/[^A-Z0-9.]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function buildOslttLabel(tc) {
  const prefix = `TC${String(tc.id).padStart(3, "0")}`;
  const appPart = slugToken(tc.tested_app) || "APP";

  if (!tc.fg_technology) {
    return `${prefix}_${appPart}_BASELINE`;
  }

  const factor =
    tc.fg_mode === "FIXED" && tc.fg_multiplier ? `X${tc.fg_multiplier}` :
    tc.fg_mode === "ADAPTIVE" && tc.fg_target_fps ? `FPS${tc.fg_target_fps}` :
    tc.fg_mode;

  const verTag = slugToken(formatLsVersionTag(tc.fg_app_version, tc.fg_model_version));
  const preset = slugToken(tc.fg_quality_preset);
  const ex = parseExtraJson(tc.fg_extra_params);

  const extraTokens = [];
  if (ex.capture_api) extraTokens.push(slugToken(ex.capture_api));
  if (ex.queue_target !== undefined && ex.queue_target !== null && ex.queue_target !== "") {
    extraTokens.push(`QT${slugToken(ex.queue_target)}`);
  }
  if (ex.flow_scale !== undefined && ex.flow_scale !== null && ex.flow_scale !== "") {
    extraTokens.push(`FS${slugToken(ex.flow_scale)}`);
  }

  const fgParts = [
    slugToken(tc.fg_technology),
    slugToken(factor),
    verTag || null,
    preset || null,
    ...extraTokens,
  ].filter(Boolean);

  return `${prefix}_${appPart}_${fgParts.join("-")}`;
}

async function copyOslttLabel(label, btnEl) {
  try {
    await navigator.clipboard.writeText(label);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = label;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  if (btnEl) {
    const orig = btnEl.textContent;
    btnEl.textContent = "Copied!";
    btnEl.classList.add("text-emerald-300");
    setTimeout(() => {
      btnEl.textContent = orig;
      btnEl.classList.remove("text-emerald-300");
    }, 1200);
  }
}

async function init() {
  await Promise.all([loadReferenceData(), loadProjects()]);
}

async function loadReferenceData() {
  refData = await api("/api/reference");
  if (typeof renderRefManager === "function") renderRefManager();
}

async function loadProjects() {
  projects = await api("/api/projects");
  const list = document.getElementById("projectList");
  list.innerHTML = projects.length
    ? projects.map(p => `
        <button onclick="selectProject(${p.id})"
          class="w-full text-left px-3 py-2 rounded text-sm transition ${
            currentProject && currentProject.id === p.id
              ? "bg-emerald-900/50 text-emerald-300 border border-emerald-700/60"
              : "hover:bg-slate-800 text-slate-300"
          }">
          <div class="font-medium truncate">${p.name}</div>
          <div class="text-xs text-slate-500">${p.test_case_count} cases</div>
        </button>`).join("")
    : `<p class="text-xs text-slate-500">No projects yet.</p>`;

  if (currentProject) {
    const updated = projects.find(p => p.id === currentProject.id);
    if (updated) currentProject = updated;
  }
}

function parkRunsPanel() {
  const panel = document.getElementById("runsPanel");
  const projectView = document.getElementById("projectView");
  if (panel && projectView && panel.parentElement !== projectView) {
    panel.classList.add("hidden");
    projectView.appendChild(panel);
  }
  const existingRow = document.getElementById("runsPanelRow");
  if (existingRow) existingRow.remove();
}

async function selectProject(projectId) {
  currentProject = projects.find(p => p.id === projectId);
  selectedCase = null;
  lastUsedCaseTemplate = null;
  parkRunsPanel();
  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("projectView").classList.remove("hidden");

  document.getElementById("projectTitle").textContent = currentProject.name;
  document.getElementById("projectDesc").textContent = currentProject.description || "";
  document.getElementById("projectTargets").textContent =
    `Target: ${currentProject.target_runs_per_case} runs/case · Min ${currentProject.min_valid_shots_per_run} valid shots/run`;

  await loadProjects();
  await loadTestCases();
}

function statusBadge(status) {
  const styles = {
    "PLANNED": "bg-slate-800 text-slate-300",
    "IN-PROGRESS": "bg-amber-950 text-amber-300 border border-amber-800",
    "COMPLETED": "bg-emerald-950 text-emerald-300 border border-emerald-800",
  };
  return `<span class="text-xs px-2 py-0.5 rounded ${styles[status] || ""}">${status}</span>`;
}

function formatFgConfigOption(c) {
  const factor = c.mode === "FIXED" && c.multiplier ? `X${c.multiplier}` :
                 c.mode === "ADAPTIVE" && c.target_fps ? `Adaptive ${c.target_fps}` : c.mode;
  const verTag = formatLsVersionTag(c.app_version, c.model_version);
  const extra = formatExtraSummary(c.extra_params);
  return [
    `#${c.id}`,
    c.technology_name,
    factor,
    verTag,
    c.quality_preset || null,
    extra ? `[${extra}]` : null,
  ].filter(Boolean).join(" · ");
}

function formatFgLabel(tc) {
  if (!tc.fg_technology) return `<span class="text-slate-500">None</span>`;
  const factor = tc.fg_mode === "FIXED" && tc.fg_multiplier ? `X${tc.fg_multiplier}` :
                 tc.fg_mode === "ADAPTIVE" && tc.fg_target_fps ? `Adaptive ${tc.fg_target_fps}` : tc.fg_mode;

  const extraBadges = renderExtraBadges(tc.fg_extra_params);
  const verBadges = renderVersionBadges(tc.fg_app_version, tc.fg_model_version);
  const presetBadge = tc.fg_quality_preset ? neutralPill(tc.fg_quality_preset) : "";

  const combinedBadges = [verBadges, presetBadge].filter(Boolean).join("");

  return `
    <div class="font-medium text-slate-200">${tc.fg_technology} ${factor}</div>
    ${combinedBadges ? `<div class="flex flex-wrap items-center gap-1 mt-1">${combinedBadges}</div>` : ""}
    ${extraBadges}`;
}

function formatFgPlain(tc) {
  if (!tc.fg_technology) return "None";
  const factor = tc.fg_mode === "FIXED" && tc.fg_multiplier ? `X${tc.fg_multiplier}` :
                 tc.fg_mode === "ADAPTIVE" && tc.fg_target_fps ? `Adaptive ${tc.fg_target_fps}` : tc.fg_mode;
  const verTag = formatLsVersionTag(tc.fg_app_version, tc.fg_model_version);
  const extra = formatExtraSummary(tc.fg_extra_params);
  return [tc.fg_technology, factor, verTag, tc.fg_quality_preset || null, extra ? `[${extra}]` : null]
    .filter(Boolean).join(" · ");
}

function getSortedTestCases() {
  const statusRank = { "IN-PROGRESS": 0, "PLANNED": 1, "COMPLETED": 2 };
  const dir = sortAsc ? 1 : -1;

  const valFor = (tc) => {
    switch (sortField) {
      case "id": return tc.id;
      case "app": return `${tc.tested_app} ${tc.tested_latency_reduction_tech || ""} ${tc.tested_framerate_cap ?? -1}`.toLowerCase();
      case "display": return `${tc.display_model} ${tc.tested_refresh_rate_hz} ${tc.tested_v_sync_condition}`.toLowerCase();
      case "fg": return formatFgPlain(tc).toLowerCase();
      case "runs": return tc.run_count;
      case "geomean": return tc.stats.geomean ?? Infinity;
      case "stddev": return tc.stats.stddev ?? Infinity;
      case "status": return statusRank[tc.status] ?? 99;
      default: return tc.id;
    }
  };

  return [...currentCases].sort((a, b) => {
    const va = valFor(a);
    const vb = valFor(b);
    if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
    return String(va).localeCompare(String(vb)) * dir;
  });
}

function sortTestCases(field) {
  if (sortField === field) {
    sortAsc = !sortAsc;
  } else {
    sortField = field;
    sortAsc = true;
  }
  updateSortIndicators();
  renderTestCasesTable();
}

function updateSortIndicators() {
  const fields = ["id", "app", "display", "fg", "runs", "geomean", "stddev", "status"];
  for (const f of fields) {
    const el = document.getElementById(`sort-${f}`);
    if (!el) continue;
    el.textContent = sortField === f ? (sortAsc ? "▲" : "▼") : "";
  }
}

function attachRunsPanelBelowRow(testCaseId) {
  const panel = document.getElementById("runsPanel");
  const tbody = document.getElementById("testCaseTable");
  if (!panel || !tbody) return;

  const anchorRow = tbody.querySelector(`tr[data-case-id="${testCaseId}"]`);
  if (!anchorRow) return;

  let drawerRow = document.getElementById("runsPanelRow");
  if (!drawerRow) {
    drawerRow = document.createElement("tr");
    drawerRow.id = "runsPanelRow";
    drawerRow.className = "bg-slate-950/60";
    const cell = document.createElement("td");
    cell.colSpan = 10;
    cell.className = "p-4";
    drawerRow.appendChild(cell);
  }

  const cell = drawerRow.firstElementChild;
  cell.appendChild(panel);
  anchorRow.insertAdjacentElement("afterend", drawerRow);
  panel.classList.remove("hidden");
}

function renderTestCasesTable() {
  const panel = document.getElementById("runsPanel");
  const projectView = document.getElementById("projectView");
  if (panel && projectView && panel.parentElement !== projectView) {
    projectView.appendChild(panel);
  }

  const tbody = document.getElementById("testCaseTable");
  const sorted = getSortedTestCases();

  tbody.innerHTML = sorted.length
    ? sorted.map(tc => {
        const oslttLabel = buildOslttLabel(tc);
        const isOpen = selectedCase && selectedCase.id === tc.id;
        return `
        <tr data-case-id="${tc.id}"
            class="hover:bg-slate-800/40 cursor-pointer ${isOpen ? "bg-slate-800/60" : ""}"
            onclick="toggleRunsPanel(${tc.id})">
          <td class="px-3 py-2.5 font-mono text-xs text-slate-400">#${tc.id}</td>
          <td class="px-4 py-2.5">
            <div class="font-medium text-slate-100">${tc.tested_app}</div>
            <div class="text-xs text-slate-400">
              ${tc.tested_latency_reduction_tech || "No Lat-Tech"} · Cap: ${tc.tested_framerate_cap || "Uncapped"}${tc.tested_framerate_cap_provider ? ` (${tc.tested_framerate_cap_provider})` : ""}
            </div>
          </td>
          <td class="px-4 py-2.5 text-xs" onclick="event.stopPropagation()">
            <div class="inline-flex items-center gap-1.5 bg-slate-950 border border-slate-800 rounded px-2 py-1 max-w-xs">
              <span class="font-mono text-[11px] text-slate-200 truncate select-all" title="${oslttLabel}">${oslttLabel}</span>
              <button type="button" onclick="copyOslttLabel('${oslttLabel}', this)"
                      class="text-[11px] text-emerald-400 hover:text-emerald-300 shrink-0 font-medium">
                Copy
              </button>
            </div>
          </td>
          <td class="px-4 py-2.5 text-xs text-slate-300">
            <div>${tc.display_model} (${tc.tested_refresh_rate_hz} Hz)</div>
            <div class="text-slate-500">V-Sync: ${tc.tested_v_sync_condition} · VRR: ${tc.tested_vrr_condition ? "ON" : "OFF"}</div>
          </td>
          <td class="px-4 py-2.5 text-xs">${formatFgLabel(tc)}</td>
          <td class="px-4 py-2.5 text-xs font-mono">
            <span class="${tc.run_count >= currentProject.target_runs_per_case ? "text-emerald-400" : "text-amber-400"}">
              ${tc.run_count} / ${currentProject.target_runs_per_case}
            </span>
          </td>
          <td class="px-4 py-2.5 font-mono text-emerald-300">${fmt(tc.stats.geomean)}</td>
          <td class="px-4 py-2.5 font-mono text-slate-400">${fmt(tc.stats.stddev)}</td>
          <td class="px-4 py-2.5">${statusBadge(tc.status)}</td>
          <td class="px-4 py-2.5 text-right space-x-2 whitespace-nowrap" onclick="event.stopPropagation()">
            <button onclick="openEditTestCaseModal(${tc.id})" class="text-xs text-sky-400 hover:text-sky-300">Edit</button>
            <button onclick="deleteTestCase(${tc.id})" class="text-xs text-rose-400 hover:text-rose-300">Delete</button>
          </td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="10" class="px-4 py-8 text-center text-slate-500">No test cases yet. Click "+ Add Test Case".</td></tr>`;

  if (selectedCase && currentCases.some(c => c.id === selectedCase.id)) {
    attachRunsPanelBelowRow(selectedCase.id);
    const boxEl = document.getElementById("runsBoxChart");
    if (boxEl && boxEl.data) Plotly.Plots.resize(boxEl);
  }
}

function renderProjectStats(stats) {
  const el = document.getElementById("projectStatsBar");
  if (!el) return;
  if (!stats || stats.cases_with_data < 2) {
    el.innerHTML = "";
    return;
  }

  const shotP = stats.shot_level?.p_value;
  const runP = stats.run_level?.p_value;

  const pillClass = (p) => {
    if (p === null || p === undefined) return "bg-slate-800 text-slate-400 border-slate-700";
    if (p < 0.05) return "bg-emerald-950/80 text-emerald-300 border-emerald-700/70";
    return "bg-amber-950/80 text-amber-300 border-amber-700/70";
  };

  const parts = [
    `<span class="inline-block px-2 py-0.5 rounded border font-mono text-[11px] ${pillClass(shotP)}" title="Kruskal-Wallis across all valid shots per test case">
      Project KW (shots): p = ${fmtP(shotP)}
    </span>`,
  ];

  if (runP !== null && runP !== undefined) {
    parts.push(
      `<span class="inline-block px-2 py-0.5 rounded border font-mono text-[11px] ${pillClass(runP)}" title="Stricter Kruskal-Wallis across per-run medians (accounts for run-to-run variance)">
        Run-Median KW: p = ${fmtP(runP)}
      </span>`
    );
  }

  if (stats.advisory) {
    parts.push(`<span class="text-[11px] text-amber-300/90">${stats.advisory}</span>`);
  }

  el.innerHTML = parts.join("");
}

async function loadTestCases() {
  if (!currentProject) return;
  const [cases, projStats] = await Promise.all([
    api(`/api/projects/${currentProject.id}/test-cases`),
    api(`/api/projects/${currentProject.id}/stats`),
  ]);
  currentCases = cases;
  if (!lastUsedCaseTemplate && currentCases.length) {
    lastUsedCaseTemplate = { ...currentCases[currentCases.length - 1] };
  }

  updateSortIndicators();
  renderTestCasesTable();
  renderProjectChart();
  renderProjectStats(projStats);
}

function getBarColorForCase(tc) {
  if (!tc.fg_technology) {
    return tc.tested_latency_reduction_tech ? "#e2e8f0" : "#cbd5e1";
  }
  const tech = String(tc.fg_technology).toUpperCase();
  if (tech.includes("DLSS")) return "#a3e635";
  if (tech.includes("FSR")) return "#ef4444";
  if (tech.includes("LSFG")) return "#facc15";
  if (tech.includes("AFMF")) return "#fb923c";
  if (tech.includes("XEFG")) return "#38bdf8";
  return "#34d399";
}

function getCommonProjectProps(cases) {
  const keys = [
    { key: "tested_app", label: "App", get: tc => tc.tested_app },
    {
      key: "display_hz",
      label: "Display",
      get: tc => `${tc.display_model} · ${tc.tested_resolution_w && tc.tested_resolution_h ? `${tc.tested_resolution_w}x${tc.tested_resolution_h} ` : ""}${tc.tested_refresh_rate_hz}Hz`,
    },
    {
      key: "vsync",
      label: "V-Sync",
      get: tc => tc.tested_v_sync_provider ? `${tc.tested_v_sync_condition} (${tc.tested_v_sync_provider})` : tc.tested_v_sync_condition,
    },
    {
      key: "vrr",
      label: "VRR",
      get: tc => tc.tested_vrr_condition ? "ON" : "OFF",
    },
    {
      key: "cap",
      label: "Cap",
      get: tc => tc.tested_framerate_cap ? `${tc.tested_framerate_cap} FPS${tc.tested_framerate_cap_provider ? ` (${tc.tested_framerate_cap_provider})` : ""}` : "Uncapped",
    },
    {
      key: "lat_tech",
      label: "Lat-Tech",
      get: tc => tc.tested_latency_reduction_tech || "None",
    },
    {
      key: "sys_profile",
      label: "System",
      get: tc => {
        const s = (refData.system_profiles || []).find(p => p.id === tc.system_profile_id);
        return s ? `${s.gpu} / ${s.cpu}` : null;
      },
    },
    {
      key: "os",
      label: "OS",
      get: tc => {
        const o = (refData.operating_systems || []).find(x => x.id === tc.operating_system_id);
        return o ? [o.type, o.distro, o.version].filter(Boolean).join(" ") : null;
      },
    },
  ];

  const commonSet = new Set();
  const headerPills = [];

  for (const spec of keys) {
    const vals = cases.map(spec.get).filter(v => v !== null && v !== undefined);
    if (vals.length === cases.length && vals.length > 0) {
      const unique = [...new Set(vals)];
      if (unique.length === 1) {
        commonSet.add(spec.key);
        headerPills.push(neutralPill(`${spec.label}: ${unique[0]}`));
      }
    }
  }

  return { commonSet, headerPills };
}

function renderBarHeaderPills(tc, commonSet) {
  const pills = [];

  if (tc.fg_technology) {
    pills.push(...renderVersionBadges(tc.fg_app_version, tc.fg_model_version).split(/(?=<span)/).filter(Boolean));
    if (tc.fg_quality_preset) pills.push(neutralPill(tc.fg_quality_preset));

    const ex = parseExtraJson(tc.fg_extra_params);
    if (ex.capture_api) pills.push(renderCaptureApiBadge(ex.capture_api));
    if (ex.queue_target !== undefined && ex.queue_target !== null && ex.queue_target !== "") {
      pills.push(renderQueueTargetBadge(ex.queue_target));
    }
    if (ex.flow_scale !== undefined && ex.flow_scale !== null && ex.flow_scale !== "") {
      pills.push(renderFlowScaleBadge(ex.flow_scale));
    }
  }

  const ms = tc.avg_disp_ms || tc.avg_present_ms;
  if (ms && ms > 0) {
    pills.push(neutralPill(`${Math.round(1000 / ms)} FPS`));
  }

  if (!commonSet.has("lat_tech") && tc.tested_latency_reduction_tech) {
    pills.push(neutralPill(tc.tested_latency_reduction_tech));
  }
  if (!commonSet.has("cap") && tc.tested_framerate_cap) {
    pills.push(neutralPill(`Cap ${tc.tested_framerate_cap}${tc.tested_framerate_cap_provider ? ` ${tc.tested_framerate_cap_provider}` : ""}`));
  }
  if (!commonSet.has("vsync") && tc.tested_v_sync_condition !== "OFF") {
    pills.push(neutralPill(`VSync ${tc.tested_v_sync_condition}`));
  }
  if (!commonSet.has("vrr")) {
    pills.push(neutralPill(`VRR ${tc.tested_vrr_condition ? "ON" : "OFF"}`));
  }
  if (!commonSet.has("display_hz")) {
    pills.push(neutralPill(`${tc.display_model} ${tc.tested_refresh_rate_hz}Hz`));
  }
  if (!commonSet.has("app")) {
    pills.push(neutralPill(tc.tested_app));
  }

  return pills.join("");
}

function renderProjectChart() {
  const withData = currentCases.filter(tc => tc.stats.geomean !== null);
  const el = document.getElementById("projectChart");
  const commonEl = document.getElementById("projectChartCommonPills");

  if (!withData.length) {
    commonEl.innerHTML = "";
    el.innerHTML = `<div class="py-12 text-center text-xs text-slate-500">Import OSLTT CSVs to see latency comparison chart.</div>`;
    return;
  }

  const ordered = [...withData].sort((a, b) => a.stats.geomean - b.stats.geomean);
  const { commonSet, headerPills } = getCommonProjectProps(ordered);
  const totalShots = ordered.reduce((acc, tc) => acc + (tc.stats.count || 0), 0);

  document.getElementById("projectChartTitle").textContent =
    `End-to-End Latency · ${ordered.length} cases · ${totalShots} valid shots`;
  commonEl.innerHTML = headerPills.join("");

  const maxUpper = Math.max(
    ...ordered.map(tc => tc.stats.geomean + (tc.stats.stddev || 0)),
    1
  );
  const scaleMax = maxUpper * 1.08;

  el.innerHTML = ordered.map(tc => {
    const geom = tc.stats.geomean;
    const sd = tc.stats.stddev || 0;
    const barPct = Math.min(100, Math.max(2, (geom / scaleMax) * 100));
    const errStartPct = Math.min(100, Math.max(0, ((geom - sd) / scaleMax) * 100));
    const errEndPct = Math.min(100, Math.max(0, ((geom + sd) / scaleMax) * 100));
    const errWidthPct = Math.max(0, errEndPct - errStartPct);

    const fgTitle = tc.fg_technology
      ? `${tc.fg_technology} ${tc.fg_mode === "FIXED" && tc.fg_multiplier ? `X${tc.fg_multiplier}` : tc.fg_mode === "ADAPTIVE" && tc.fg_target_fps ? `Adaptive ${tc.fg_target_fps}` : tc.fg_mode}`
      : "Baseline";

    const barColor = getBarColorForCase(tc);
    const pillsHtml = renderBarHeaderPills(tc, commonSet);

    return `
      <div onclick="openRunsPanel(${tc.id})"
           class="grid grid-cols-1 lg:grid-cols-12 gap-3 items-center py-2.5 px-2 rounded hover:bg-slate-800/40 cursor-pointer border-b border-slate-800/60 last:border-b-0">
        <div class="lg:col-span-5 space-y-1 pr-2">
          <div class="flex items-center gap-2">
            <span class="font-mono text-xs text-slate-400">#${tc.id}</span>
            <span class="font-semibold text-sm text-slate-100">${fgTitle}</span>
            <span class="text-[11px] text-slate-500">(${tc.stats.count} shots)</span>
          </div>
          <div class="flex flex-wrap items-center gap-1">${pillsHtml}</div>
        </div>
        <div class="lg:col-span-7 flex items-center gap-3">
          <div class="relative flex-1 h-7 bg-slate-950/80 border border-slate-800/80 rounded overflow-visible">
            <div class="h-full rounded-l transition-all"
                 style="width: ${barPct.toFixed(2)}%; background-color: ${barColor};"></div>
            ${sd > 0 ? `
              <div class="absolute top-1/2 -translate-y-1/2 h-0.5 bg-rose-500 pointer-events-none"
                   style="left: ${errStartPct.toFixed(2)}%; width: ${errWidthPct.toFixed(2)}%;">
                <span class="absolute left-0 -top-1.5 w-0.5 h-3.5 bg-rose-500"></span>
                <span class="absolute right-0 -top-1.5 w-0.5 h-3.5 bg-rose-500"></span>
              </div>` : ""}
          </div>
          <div class="w-24 text-right font-mono text-sm font-bold text-slate-100 shrink-0" title="±StdDev: ${fmt(sd)} ms">
            ${fmt(geom)} <span class="text-[11px] font-normal text-slate-400">±${fmt(sd, 1)}</span>
          </div>
        </div>
      </div>`;
  }).join("") + `
    <div class="flex justify-between text-[11px] font-mono text-slate-500 pt-2 lg:pl-[41.6667%] pr-28">
      <span>0 ms</span>
      <span>${fmt(scaleMax * 0.25, 0)} ms</span>
      <span>${fmt(scaleMax * 0.5, 0)} ms</span>
      <span>${fmt(scaleMax * 0.75, 0)} ms</span>
      <span>${fmt(scaleMax, 0)} ms</span>
    </div>`;
}

// --- Runs Inspector ---

function toggleRunsPanel(testCaseId) {
  if (selectedCase && selectedCase.id === testCaseId) {
    closeRunsPanel();
    return;
  }
  openRunsPanel(testCaseId);
}

async function openRunsPanel(testCaseId) {
  selectedCase = currentCases.find(c => c.id === testCaseId);
  if (!selectedCase) return;

  renderTestCasesTable();
  attachRunsPanelBelowRow(testCaseId);

  const oslttLabel = buildOslttLabel(selectedCase);
  document.getElementById("runsPanelTitle").innerHTML =
    `#${selectedCase.id} ${selectedCase.tested_app} — ${formatFgPlain(selectedCase)} ` +
    `<span class="ml-2 text-xs font-mono text-slate-300 bg-slate-950 border border-slate-700 rounded px-2 py-0.5">${oslttLabel}</span>`;
  document.getElementById("runsStatusSelect").value = selectedCase.status;

  const data = await api(`/api/test-cases/${testCaseId}/runs`);
  const agg = data.aggregate_stats;
  document.getElementById("runsAggregateStats").textContent =
    `Combined (${agg.count} valid shots): Geomean ${fmt(agg.geomean)} ms · Median ${fmt(agg.median)} ms · StdDev ${fmt(agg.stddev)} ms · P95 ${fmt(agg.p95)} ms`;

  renderRunsBoxChart(data.runs);
  renderRunConsistency(data.run_consistency, data.runs);
  renderRunsList(data.runs);
}

function closeRunsPanel() {
  selectedCase = null;
  parkRunsPanel();
  renderTestCasesTable();
}

function formatShortRunLabel(run, index) {
  const title = (run.title || "").trim();
  const suffixMatch = title.match(/(?:LIGHT|AUDIO|ELECTRICAL|GPIO)[-_]?\d+/i);
  if (suffixMatch) return suffixMatch[0].toUpperCase();
  if (title.length <= 20) return title || `Run ${index + 1}`;
  return `Run ${index + 1}`;
}

function renderRunsBoxChart(runs) {
  const el = document.getElementById("runsBoxChart");
  if (!runs.length) {
    el.innerHTML = `<div class="h-full flex items-center justify-center text-xs text-slate-500">No runs imported yet.</div>`;
    return;
  }
  el.innerHTML = "";
  const traces = runs.map((r, idx) => ({
    type: "box",
    name: formatShortRunLabel(r, idx),
    customdata: r.measurements.filter(m => !m.is_excluded).map(() => r.file_name || r.title),
    y: r.measurements.filter(m => !m.is_excluded).map(m => m.total_system_input_lag_ms),
    boxpoints: "all",
    jitter: 0.3,
    marker: { color: r.is_anomaly ? "#f59e0b" : "#34d399" },
    hovertemplate: "<b>%{x}</b> (%{customdata[0]})<br>Lag: %{y:.2f} ms<extra></extra>",
  }));
  Plotly.newPlot(el, traces, {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { color: "#cbd5e1", size: 11 },
    margin: { t: 10, r: 20, b: 40, l: 50 },
    yaxis: { title: "Input Lag (ms)", gridcolor: "#1e293b" },
    showlegend: false,
  }, { responsive: true });
}

function renderRunConsistency(consistency, runs) {
  const el = document.getElementById("runsConsistencyPanel");
  if (!el) return;

  if (!consistency || consistency.run_count < 2) {
    el.classList.add("hidden");
    el.innerHTML = "";
    return;
  }

  const labelById = {};
  runs.forEach((r, idx) => { labelById[r.id] = formatShortRunLabel(r, idx); });

  const badge = consistency.is_consistent
    ? `<span class="text-xs font-mono px-2 py-0.5 rounded border bg-emerald-950/80 text-emerald-300 border-emerald-700/70">✓ Runs consistent · KW p = ${fmtP(consistency.omnibus_p)}</span>`
    : `<span class="text-xs font-mono px-2 py-0.5 rounded border bg-amber-950/80 text-amber-300 border-amber-700/70">⚠ Run-to-run variance detected · KW p = ${fmtP(consistency.omnibus_p)}</span>`;

  const pairCards = (consistency.pairwise || []).map(p => {
    const a = labelById[p.run_a_id] || p.run_a_title;
    const b = labelById[p.run_b_id] || p.run_b_title;
    const diffStr = `${p.median_diff_ms >= 0 ? "+" : ""}${p.median_diff_ms.toFixed(2)} ms`;
    const cls = p.significant
      ? "bg-amber-950/50 border-amber-700/70 text-amber-200"
      : "bg-slate-900/80 border-slate-800 text-slate-300";

    return `
      <div class="flex items-center justify-between gap-3 px-2.5 py-1.5 rounded border text-xs font-mono ${cls}"
           title="Raw Mann-Whitney U p = ${fmtP(p.p_raw)} | Holm-adjusted p = ${fmtP(p.p_adj)}">
        <span class="truncate">${a} vs ${b}</span>
        <span class="shrink-0 space-x-2">
          <span class="text-slate-400">Δ ${diffStr}</span>
          <span class="${p.significant ? "text-amber-300 font-semibold" : "text-emerald-400"}">p = ${fmtP(p.p_adj)}</span>
        </span>
      </div>`;
  }).join("");

  el.classList.remove("hidden");
  el.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div class="flex items-center gap-2 flex-wrap">
        <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">Run-to-Run Consistency</span>
        ${badge}
      </div>
      <span class="text-[11px] text-slate-500">Pairwise Mann-Whitney U (Holm-adjusted)</span>
    </div>
    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
      ${pairCards}
    </div>`;
}

function renderRunsList(runs) {
  const container = document.getElementById("runsList");
  if (!runs.length) {
    container.innerHTML = `<p class="text-xs text-slate-500">Upload your first OSLTT CSV above.</p>`;
    return;
  }
  container.innerHTML = runs.map(r => {
    const lowShots = r.stats.count < currentProject.min_valid_shots_per_run;
    const perf = r.performance_capture;
    const diag = r.diagnostics || { flags: [], outlier_shot_ids: [] };
    const outlierSet = new Set(diag.outlier_shot_ids || []);
    const diagBadges = (diag.flags || [])
      .map(msg => `<span class="text-xs bg-amber-950/90 text-amber-300 border border-amber-700/80 px-2 py-0.5 rounded">⚑ ${msg}</span>`)
      .join("");

    return `
      <div class="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-2 flex-wrap">
            <span class="font-semibold text-sm text-slate-100">${r.title}</span>
            <span class="text-xs text-slate-500">(${r.file_name})</span>
            ${r.is_anomaly ? `<span class="text-xs bg-amber-950 text-amber-300 border border-amber-700 px-2 py-0.5 rounded">⚠ Anomaly vs other runs</span>` : ""}
            ${lowShots ? `<span class="text-xs bg-rose-950 text-rose-300 border border-rose-800 px-2 py-0.5 rounded">Low shots: ${r.stats.count}/${currentProject.min_valid_shots_per_run}</span>` : ""}
            ${diagBadges}
          </div>
          <div class="flex items-center gap-3 text-xs">
            <span class="font-mono text-emerald-400">Geomean: ${fmt(r.stats.geomean)} ms</span>
            <span class="font-mono text-slate-400">StdDev: ${fmt(r.stats.stddev)} ms</span>
            <label class="cursor-pointer bg-sky-950 hover:bg-sky-900 text-sky-300 border border-sky-800 px-2.5 py-1 rounded">
              ${perf ? "Replace CapFrameX" : "+ CapFrameX JSON"}
              <input type="file" accept=".json" class="hidden" onchange="uploadCapFrameX(${r.id}, this)" />
            </label>
            <button onclick="deleteRun(${r.id})" class="text-rose-400 hover:text-rose-300">Delete</button>
          </div>
        </div>

        ${perf ? `
          <div class="grid grid-cols-2 md:grid-cols-6 gap-2 bg-slate-900/80 border border-slate-800 rounded p-2.5 text-xs">
            <div><span class="text-slate-500 block">GPU Load / Active</span><span class="font-mono">${fmt(perf.avg_gpu_core_load_pct, 1)}% / ${fmt(perf.avg_gpu_active_ms)} ms</span></div>
            <div><span class="text-slate-500 block">PC Latency</span><span class="font-mono text-sky-300">${fmt(perf.avg_pc_latency_ms)} ms</span></div>
            <div><span class="text-slate-500 block">Presents Avg / P99</span><span class="font-mono">${fmt(perf.avg_ms_between_presents)} / ${fmt(perf.p99_ms_between_presents)} ms</span></div>
            <div><span class="text-slate-500 block">Disp Chg Avg / P99</span><span class="font-mono">${fmt(perf.avg_ms_between_display_change)} / ${fmt(perf.p99_ms_between_display_change)} ms</span></div>
            <div><span class="text-slate-500 block">GPU W / Temp</span><span class="font-mono">${fmt(perf.avg_gpu_power_w, 0)}W / ${fmt(perf.avg_gpu_temp_c, 1)}°C</span></div>
            <div><span class="text-slate-500 block">CPU Max / Total</span><span class="font-mono">${fmt(perf.avg_cpu_core_max_load_pct, 1)}% / ${fmt(perf.avg_cpu_total_load_pct, 1)}%</span></div>
          </div>` : ""}

        <details class="text-xs">
          <summary class="cursor-pointer text-slate-400 hover:text-slate-200">
            Inspect ${r.measurements.length} shots (${r.stats.count} included)
          </summary>
          <div class="mt-2 max-h-48 overflow-y-auto border border-slate-800 rounded">
            <table class="w-full text-left font-mono">
              <thead class="bg-slate-900 text-slate-400 sticky top-0">
                <tr>
                  <th class="px-2 py-1">Shot</th>
                  <th class="px-2 py-1">Click</th>
                  <th class="px-2 py-1">Proc</th>
                  <th class="px-2 py-1">Display</th>
                  <th class="px-2 py-1">Total (ms)</th>
                  <th class="px-2 py-1">Exclude</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-slate-800/60">
                ${r.measurements.map(m => {
                  const isOutlier = outlierSet.has(m.id);
                  const rowClass = m.is_excluded
                    ? "opacity-40 line-through"
                    : isOutlier
                      ? "bg-amber-950/30 text-amber-200"
                      : "";
                  return `
                  <tr class="${rowClass}">
                    <td class="px-2 py-1">${m.shot_number}</td>
                    <td class="px-2 py-1">${fmt(m.click_time_ms, 3)}</td>
                    <td class="px-2 py-1">${fmt(m.processing_latency_ms, 3)}</td>
                    <td class="px-2 py-1">${fmt(m.display_latency_ms, 3)}</td>
                    <td class="px-2 py-1 ${isOutlier ? "text-amber-300 font-semibold" : "text-emerald-300"}">${fmt(m.total_system_input_lag_ms, 3)}</td>
                    <td class="px-2 py-1">
                      <input type="checkbox" ${m.is_excluded ? "checked" : ""}
                             onchange="toggleExcluded(${m.id}, this.checked)" />
                    </td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
        </details>
      </div>`;
  }).join("");
}

// --- Actions & Form Handlers ---

async function createProject(e) {
  e.preventDefault();
  const created = await api("/api/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: document.getElementById("projName").value,
      description: document.getElementById("projDesc").value || null,
      target_runs_per_case: Number(document.getElementById("projTargetRuns").value),
      min_valid_shots_per_run: Number(document.getElementById("projMinShots").value),
    }),
  });
  e.target.reset();
  closeModal("projectModal");
  await loadProjects();
  await selectProject(created.id);
}

async function deleteCurrentProject() {
  if (!currentProject || !confirm(`Delete project "${currentProject.name}" and all its data?`)) return;
  await api(`/api/projects/${currentProject.id}`, { method: "DELETE" });
  currentProject = null;
  parkRunsPanel();
  document.getElementById("projectView").classList.add("hidden");
  document.getElementById("emptyState").classList.remove("hidden");
  await loadProjects();
}

function populateTestCaseSelects(tc = null) {
  document.getElementById("tcDisplay").innerHTML =
    refData.displays.map(d => `<option value="${d.id}" ${tc && tc.display_id === d.id ? "selected" : ""}>${d.model} (${d.display_panel_type}, ${d.max_refresh_rate}Hz)</option>`).join("");
  document.getElementById("tcFgConfig").innerHTML =
    `<option value="">None (Baseline)</option>` +
    refData.frame_gen_configs.map(c => `<option value="${c.id}" ${tc && tc.frame_gen_config_id === c.id ? "selected" : ""}>${formatFgConfigOption(c)}</option>`).join("");
  document.getElementById("tcSysProfile").innerHTML =
    `<option value="">None</option>` +
    refData.system_profiles.map(s => `<option value="${s.id}" ${tc && tc.system_profile_id === s.id ? "selected" : ""}>${s.gpu} / ${s.cpu} (${s.gpu_driver})</option>`).join("");
  document.getElementById("tcOs").innerHTML =
    `<option value="">None</option>` +
    refData.operating_systems.map(o => `<option value="${o.id}" ${tc && tc.operating_system_id === o.id ? "selected" : ""}>${o.type} ${o.distro || ""} ${o.version}</option>`).join("");
  document.getElementById("tcPeripheral").innerHTML =
    `<option value="">None</option>` +
    refData.peripherals.map(p => `<option value="${p.id}" ${tc && tc.peripheral_id === p.id ? "selected" : ""}>${p.model} (${p.type}, ${p.connection_method})</option>`).join("");
}

function fillTestCaseForm(tc, isEdit = false) {
  document.getElementById("tcApp").value = tc?.tested_app || "";
  document.getElementById("tcHz").value = tc?.tested_refresh_rate_hz ?? "240";
  document.getElementById("tcResW").value = tc?.tested_resolution_w ?? "3840";
  document.getElementById("tcResH").value = tc?.tested_resolution_h ?? "2160";
  document.getElementById("tcVsync").value = tc?.tested_v_sync_condition || "OFF";
  document.getElementById("tcVsyncProv").value = tc?.tested_v_sync_provider || "";
  document.getElementById("tcVrr").value = tc ? (tc.tested_vrr_condition ? "true" : "false") : "true";
  document.getElementById("tcLatTech").value = tc?.tested_latency_reduction_tech || "";
  document.getElementById("tcCap").value = tc?.tested_framerate_cap ?? "";
  document.getElementById("tcCapProv").value = tc?.tested_framerate_cap_provider || "";
  document.getElementById("tcStatus").value = isEdit ? (tc?.status || "PLANNED") : "PLANNED";
  populateTestCaseSelects(tc);
}

function openTestCaseModal() {
  if (!refData.displays.length) {
    alert("Add at least one Display in 'Hardware & Configs' first.");
    openModal("refModal");
    return;
  }
  editingCaseId = null;
  document.getElementById("tcModalTitle").textContent = "Add Test Case";
  document.getElementById("tcSubmitBtn").textContent = "Create Test Case";

  const tpl = lastUsedCaseTemplate || (currentCases.length ? currentCases[currentCases.length - 1] : null);
  document.getElementById("tcTemplateHint").textContent = tpl
    ? `Copied from #${tpl.id} ${tpl.tested_app}`
    : "";

  fillTestCaseForm(tpl, false);
  openModal("testCaseModal");
}

function openEditTestCaseModal(testCaseId) {
  const tc = currentCases.find(c => c.id === testCaseId);
  if (!tc) return;

  editingCaseId = tc.id;
  document.getElementById("tcModalTitle").textContent = `Edit Test Case #${tc.id}`;
  document.getElementById("tcSubmitBtn").textContent = "Save Changes";
  document.getElementById("tcTemplateHint").textContent = "";

  fillTestCaseForm(tc, true);
  openModal("testCaseModal");
}

async function saveTestCase(e) {
  e.preventDefault();
  const intOrNull = id => document.getElementById(id).value ? Number(document.getElementById(id).value) : null;
  const strOrNull = id => document.getElementById(id).value || null;

  const payload = {
    project_id: currentProject.id,
    display_id: Number(document.getElementById("tcDisplay").value),
    operating_system_id: intOrNull("tcOs"),
    system_profile_id: intOrNull("tcSysProfile"),
    peripheral_id: intOrNull("tcPeripheral"),
    frame_gen_config_id: intOrNull("tcFgConfig"),
    tested_app: document.getElementById("tcApp").value,
    tested_resolution_w: intOrNull("tcResW"),
    tested_resolution_h: intOrNull("tcResH"),
    tested_refresh_rate_hz: Number(document.getElementById("tcHz").value),
    tested_v_sync_condition: document.getElementById("tcVsync").value,
    tested_v_sync_provider: strOrNull("tcVsyncProv"),
    tested_vrr_condition: document.getElementById("tcVrr").value === "true",
    tested_latency_reduction_tech: strOrNull("tcLatTech"),
    tested_framerate_cap: intOrNull("tcCap"),
    tested_framerate_cap_provider: strOrNull("tcCapProv"),
    status: document.getElementById("tcStatus").value,
  };

  try {
    if (editingCaseId) {
      await api(`/api/test-cases/${editingCaseId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } else {
      await api("/api/test-cases", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }
  } catch (err) {
    alert(err.message);
    return;
  }

  lastUsedCaseTemplate = { ...payload };
  const savedId = editingCaseId;
  editingCaseId = null;
  closeModal("testCaseModal");
  await loadProjects();
  await loadTestCases();
  if (selectedCase && selectedCase.id === savedId) {
    await openRunsPanel(savedId);
  }
}

async function deleteTestCase(id) {
  if (!confirm("Delete this test case and all its runs?")) return;
  await api(`/api/test-cases/${id}`, { method: "DELETE" });
  if (selectedCase && selectedCase.id === id) closeRunsPanel();
  await loadProjects();
  await loadTestCases();
}

async function changeSelectedCaseStatus() {
  if (!selectedCase) return;
  const status = document.getElementById("runsStatusSelect").value;
  await api(`/api/test-cases/${selectedCase.id}/status`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  await loadTestCases();
  selectedCase = currentCases.find(c => c.id === selectedCase.id);
}

async function uploadOsltt(e) {
  e.preventDefault();
  if (!selectedCase) return;
  const formData = new FormData();
  formData.append("file", document.getElementById("oslttFile").files[0]);
  formData.append("title", document.getElementById("oslttTitle").value);
  formData.append("note", document.getElementById("oslttNote").value);

  try {
    await api(`/api/test-cases/${selectedCase.id}/import-osltt`, { method: "POST", body: formData });
    e.target.reset();
    await loadTestCases();
    await openRunsPanel(selectedCase.id);
  } catch (err) {
    alert(err.message);
  }
}

async function uploadCapFrameX(runId, input) {
  if (!input.files.length) return;
  const formData = new FormData();
  formData.append("file", input.files[0]);
  try {
    await api(`/api/test-runs/${runId}/import-capframex`, { method: "POST", body: formData });
    await openRunsPanel(selectedCase.id);
  } catch (err) {
    alert(err.message);
  }
}

async function toggleExcluded(measurementId, isExcluded) {
  await api(`/api/measurements/${measurementId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ is_excluded: isExcluded }),
  });
  await loadTestCases();
  await openRunsPanel(selectedCase.id);
}

async function deleteRun(runId) {
  if (!confirm("Delete this test run?")) return;
  await api(`/api/test-runs/${runId}`, { method: "DELETE" });
  await loadTestCases();
  await openRunsPanel(selectedCase.id);
}

init();