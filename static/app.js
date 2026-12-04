let projects = [];
let refData = {};
let currentProject = null;
let currentCases = [];
let selectedCase = null;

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

function openModal(id) { document.getElementById(id).classList.remove("hidden"); }
function closeModal(id) { document.getElementById(id).classList.add("hidden"); }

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

async function selectProject(projectId) {
  currentProject = projects.find(p => p.id === projectId);
  selectedCase = null;
  document.getElementById("runsPanel").classList.add("hidden");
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

function formatFgLabel(tc) {
  if (!tc.fg_technology) return "None";
  const factor = tc.fg_mode === "FIXED" && tc.fg_multiplier ? `X${tc.fg_multiplier}` :
                 tc.fg_mode === "ADAPTIVE" && tc.fg_target_fps ? `Adaptive ${tc.fg_target_fps}` : tc.fg_mode;
  return `${tc.fg_technology} ${factor}${tc.fg_quality_preset ? ` (${tc.fg_quality_preset})` : ""}`;
}

async function loadTestCases() {
  if (!currentProject) return;
  currentCases = await api(`/api/projects/${currentProject.id}/test-cases`);
  const tbody = document.getElementById("testCaseTable");
  tbody.innerHTML = currentCases.length
    ? currentCases.map(tc => `
        <tr class="hover:bg-slate-800/40 cursor-pointer ${selectedCase && selectedCase.id === tc.id ? "bg-slate-800/60" : ""}"
            onclick="openRunsPanel(${tc.id})">
          <td class="px-4 py-2.5">
            <div class="font-medium text-slate-100">${tc.tested_app}</div>
            <div class="text-xs text-slate-400">
              ${tc.tested_latency_reduction_tech || "No Lat-Tech"} · Cap: ${tc.tested_framerate_cap || "Uncapped"}
            </div>
          </td>
          <td class="px-4 py-2.5 text-xs text-slate-300">
            <div>${tc.display_model} (${tc.tested_refresh_rate_hz} Hz)</div>
            <div class="text-slate-500">V-Sync: ${tc.tested_v_sync_condition} · VRR: ${tc.tested_vrr_condition ? "ON" : "OFF"}</div>
          </td>
          <td class="px-4 py-2.5 text-xs text-slate-300">${formatFgLabel(tc)}</td>
          <td class="px-4 py-2.5 text-xs font-mono">
            <span class="${tc.run_count >= currentProject.target_runs_per_case ? "text-emerald-400" : "text-amber-400"}">
              ${tc.run_count} / ${currentProject.target_runs_per_case}
            </span>
          </td>
          <td class="px-4 py-2.5 font-mono text-emerald-300">${fmt(tc.stats.geomean)}</td>
          <td class="px-4 py-2.5 font-mono text-slate-400">${fmt(tc.stats.stddev)}</td>
          <td class="px-4 py-2.5">${statusBadge(tc.status)}</td>
          <td class="px-4 py-2.5 text-right" onclick="event.stopPropagation()">
            <button onclick="deleteTestCase(${tc.id})" class="text-xs text-rose-400 hover:text-rose-300">Delete</button>
          </td>
        </tr>`).join("")
    : `<tr><td colspan="8" class="px-4 py-8 text-center text-slate-500">No test cases yet. Click "+ Add Test Case".</td></tr>`;

  renderProjectChart();
}

function renderProjectChart() {
  const withData = currentCases.filter(tc => tc.stats.geomean !== null);
  const el = document.getElementById("projectChart");
  if (!withData.length) {
    el.innerHTML = `<div class="h-full flex items-center justify-center text-xs text-slate-500">Import OSLTT CSVs to see latency comparison chart.</div>`;
    return;
  }
  el.innerHTML = "";
  const labels = withData.map(tc => `#${tc.id} ${tc.tested_app} | ${formatFgLabel(tc)} | ${tc.tested_latency_reduction_tech || "No Tech"}`);
  Plotly.newPlot(el, [{
    type: "bar",
    x: labels,
    y: withData.map(tc => tc.stats.geomean),
    error_y: { type: "data", array: withData.map(tc => tc.stats.stddev || 0), visible: true, color: "#94a3b8" },
    marker: { color: "#10b981" },
  }], {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { color: "#cbd5e1", size: 11 },
    margin: { t: 10, r: 20, b: 80, l: 50 },
    yaxis: { title: "Total System Input Lag (ms)", gridcolor: "#1e293b" },
    xaxis: { tickangle: -15 },
  }, { responsive: true });
}

// --- Runs Inspector ---

async function openRunsPanel(testCaseId) {
  selectedCase = currentCases.find(c => c.id === testCaseId);
  if (!selectedCase) return;

  document.getElementById("runsPanel").classList.remove("hidden");
  document.getElementById("runsPanelTitle").textContent =
    `#${selectedCase.id} ${selectedCase.tested_app} — ${formatFgLabel(selectedCase)}`;
  document.getElementById("runsStatusSelect").value = selectedCase.status;

  const data = await api(`/api/test-cases/${testCaseId}/runs`);
  const agg = data.aggregate_stats;
  document.getElementById("runsAggregateStats").textContent =
    `Combined (${agg.count} valid shots): Geomean ${fmt(agg.geomean)} ms · Median ${fmt(agg.median)} ms · StdDev ${fmt(agg.stddev)} ms · P95 ${fmt(agg.p95)} ms`;

  renderRunsBoxChart(data.runs);
  renderRunsList(data.runs);
}

function closeRunsPanel() {
  selectedCase = null;
  document.getElementById("runsPanel").classList.add("hidden");
}

function renderRunsBoxChart(runs) {
  const el = document.getElementById("runsBoxChart");
  if (!runs.length) {
    el.innerHTML = `<div class="h-full flex items-center justify-center text-xs text-slate-500">No runs imported yet.</div>`;
    return;
  }
  el.innerHTML = "";
  const traces = runs.map(r => ({
    type: "box",
    name: r.title,
    y: r.measurements.filter(m => !m.is_excluded).map(m => m.total_system_input_lag_ms),
    boxpoints: "all",
    jitter: 0.3,
    marker: { color: r.is_anomaly ? "#f59e0b" : "#34d399" },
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

function renderRunsList(runs) {
  const container = document.getElementById("runsList");
  if (!runs.length) {
    container.innerHTML = `<p class="text-xs text-slate-500">Upload your first OSLTT CSV above.</p>`;
    return;
  }
  container.innerHTML = runs.map(r => {
    const lowShots = r.stats.count < currentProject.min_valid_shots_per_run;
    const perf = r.performance_capture;
    return `
      <div class="bg-slate-950 border border-slate-800 rounded-lg p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-2 flex-wrap">
            <span class="font-semibold text-sm text-slate-100">${r.title}</span>
            <span class="text-xs text-slate-500">(${r.file_name})</span>
            ${r.is_anomaly ? `<span class="text-xs bg-amber-950 text-amber-300 border border-amber-700 px-2 py-0.5 rounded">⚠ Anomaly vs other runs</span>` : ""}
            ${lowShots ? `<span class="text-xs bg-rose-950 text-rose-300 border border-rose-800 px-2 py-0.5 rounded">Low shots: ${r.stats.count}/${currentProject.min_valid_shots_per_run}</span>` : ""}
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
                ${r.measurements.map(m => `
                  <tr class="${m.is_excluded ? "opacity-40 line-through" : ""}">
                    <td class="px-2 py-1">${m.shot_number}</td>
                    <td class="px-2 py-1">${fmt(m.click_time_ms, 3)}</td>
                    <td class="px-2 py-1">${fmt(m.processing_latency_ms, 3)}</td>
                    <td class="px-2 py-1">${fmt(m.display_latency_ms, 3)}</td>
                    <td class="px-2 py-1 text-emerald-300">${fmt(m.total_system_input_lag_ms, 3)}</td>
                    <td class="px-2 py-1">
                      <input type="checkbox" ${m.is_excluded ? "checked" : ""}
                             onchange="toggleExcluded(${m.id}, this.checked)" />
                    </td>
                  </tr>`).join("")}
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
  document.getElementById("projectView").classList.add("hidden");
  document.getElementById("emptyState").classList.remove("hidden");
  await loadProjects();
}

function openTestCaseModal() {
  if (!refData.displays.length) {
    alert("Add at least one Display in 'Hardware & Configs' first.");
    openModal("refModal");
    return;
  }
  document.getElementById("tcDisplay").innerHTML =
    refData.displays.map(d => `<option value="${d.id}">${d.model} (${d.display_panel_type}, ${d.max_refresh_rate}Hz)</option>`).join("");
  document.getElementById("tcFgConfig").innerHTML =
    `<option value="">None (Baseline)</option>` +
    refData.frame_gen_configs.map(c => `<option value="${c.id}">${c.technology_name} ${c.mode} ${c.multiplier ? "X" + c.multiplier : ""} ${c.app_version || ""}</option>`).join("");
  document.getElementById("tcSysProfile").innerHTML =
    `<option value="">None</option>` +
    refData.system_profiles.map(s => `<option value="${s.id}">${s.gpu} / ${s.cpu} (${s.gpu_driver})</option>`).join("");
  document.getElementById("tcOs").innerHTML =
    `<option value="">None</option>` +
    refData.operating_systems.map(o => `<option value="${o.id}">${o.type} ${o.distro || ""} ${o.version}</option>`).join("");
  document.getElementById("tcPeripheral").innerHTML =
    `<option value="">None</option>` +
    refData.peripherals.map(p => `<option value="${p.id}">${p.model} (${p.type}, ${p.connection_method})</option>`).join("");

  openModal("testCaseModal");
}

async function createTestCase(e) {
  e.preventDefault();
  const intOrNull = id => document.getElementById(id).value ? Number(document.getElementById(id).value) : null;
  const strOrNull = id => document.getElementById(id).value || null;

  await api("/api/test-cases", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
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
    }),
  });
  closeModal("testCaseModal");
  await loadProjects();
  await loadTestCases();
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