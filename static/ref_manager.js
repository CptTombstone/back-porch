let activeRefTab = "fg";
let editingRefId = null;
let cloningRefItem = null;

const REF_TABS = [
  { id: "fg", label: "Frame Gen Configs" },
  { id: "display", label: "Displays" },
  { id: "system", label: "System Profiles" },
  { id: "os", label: "Operating Systems" },
  { id: "peripheral", label: "Peripherals" },
];

function switchRefTab(tabId) {
  activeRefTab = tabId;
  editingRefId = null;
  cloningRefItem = null;
  renderRefManager();
}

function cancelRefEdit() {
  editingRefId = null;
  cloningRefItem = null;
  renderRefManager();
}

function cloneRefItem(collectionKey, id) {
  const source = (refData[collectionKey] || []).find(item => item.id === id);
  if (!source) return;
  editingRefId = null;
  cloningRefItem = { ...source };
  delete cloningRefItem.id;
  renderRefManager();
}

function parseExtra(raw) {
  if (!raw) return {};
  try { return JSON.parse(raw); } catch { return {}; }
}

function getFormSource(collectionKey) {
  if (editingRefId) {
    return (refData[collectionKey] || []).find(item => item.id === editingRefId) || null;
  }
  return cloningRefItem;
}

function renderRefManager() {
  const tabsEl = document.getElementById("refTabs");
  const bodyEl = document.getElementById("refModalBody");
  if (!tabsEl || !bodyEl || !refData.frame_gen_technologies) return;

  tabsEl.innerHTML = REF_TABS.map(t => `
    <button type="button" onclick="switchRefTab('${t.id}')"
      class="px-3 py-1.5 text-xs font-medium rounded-t border-b-2 transition ${
        activeRefTab === t.id
          ? "border-emerald-400 text-emerald-300 bg-slate-800/60"
          : "border-transparent text-slate-400 hover:text-slate-200"
      }">
      ${t.label}
    </button>`).join("");

  if (activeRefTab === "fg") renderFgTab(bodyEl);
  else if (activeRefTab === "display") renderDisplayTab(bodyEl);
  else if (activeRefTab === "system") renderSystemTab(bodyEl);
  else if (activeRefTab === "os") renderOsTab(bodyEl);
  else if (activeRefTab === "peripheral") renderPeripheralTab(bodyEl);
}

// --- 1. Frame Gen Configs Tab ---
function renderFgTab(container) {
  const item = getFormSource("frame_gen_configs");
  const isEditing = Boolean(editingRefId);
  const extra = item ? parseExtra(item.extra_params) : {};
  const techOptions = refData.frame_gen_technologies
    .map(t => `<option value="${t.id}" ${item && item.technology_id === t.id ? "selected" : ""}>${t.name} (${t.vendor})</option>`)
    .join("");

  container.innerHTML = `
    <form onsubmit="saveFgConfig(event)" class="bg-slate-950/60 border border-slate-800 rounded-lg p-4 space-y-3">
      <div class="flex justify-between items-center">
        <span class="text-xs font-semibold uppercase tracking-wider text-emerald-400">
          ${isEditing ? `Editing FG Config #${editingRefId}` : cloningRefItem ? "New Frame Gen Config (Copied from Row)" : "New Frame Gen Config"}
        </span>
        ${(isEditing || cloningRefItem) ? `<button type="button" onclick="cancelRefEdit()" class="text-xs text-slate-400 hover:text-white">Clear / Cancel</button>` : ""}
      </div>
      <div class="grid grid-cols-2 md:grid-cols-3 gap-2.5 text-xs">
        <div>
          <label class="block text-slate-400 mb-1">Technology</label>
          <select id="rmFgTechId" onchange="updateRmFgVisibility()" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5">${techOptions}</select>
        </div>
        <div>
          <label class="block text-slate-400 mb-1">App Version</label>
          <input id="rmFgAppVer" value="${item?.app_version || ""}" placeholder="e.g. 3.2.2" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" />
        </div>
        <div>
          <label class="block text-slate-400 mb-1">Model Version</label>
          <input id="rmFgModelVer" value="${item?.model_version || ""}" placeholder="e.g. 3.1" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" />
        </div>
        <div>
          <label class="block text-slate-400 mb-1">Quality Preset</label>
          <input id="rmFgPreset" value="${item?.quality_preset || ""}" placeholder="e.g. Performance" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" />
        </div>
        <div>
          <label class="block text-slate-400 mb-1">Mode</label>
          <select id="rmFgMode" onchange="updateRmFgVisibility()" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5">
            ${["FIXED", "ADAPTIVE", "DYNAMIC"].map(m => `<option ${item?.mode === m ? "selected" : ""}>${m}</option>`).join("")}
          </select>
        </div>
        <div id="rmFgMultWrap">
          <label class="block text-slate-400 mb-1">Multiplier</label>
          <input id="rmFgMult" type="number" step="0.5" value="${item?.multiplier ?? ""}" placeholder="e.g. 2" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" />
        </div>
        <div id="rmFgTargetWrap" class="hidden">
          <label class="block text-slate-400 mb-1">Target FPS</label>
          <input id="rmFgTarget" type="number" value="${item?.target_fps ?? ""}" placeholder="e.g. 144" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" />
        </div>
      </div>

      <div id="rmLsfgWrap" class="grid grid-cols-3 gap-2.5 text-xs bg-slate-900/60 border border-slate-800 rounded p-2.5">
        <div>
          <label class="block text-slate-400 mb-1">Capture API</label>
          <select id="rmLsfgApi" class="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1.5">
            <option value="">None</option>
            <option value="DXGI" ${extra.capture_api === "DXGI" ? "selected" : ""}>DXGI</option>
            <option value="WGC" ${extra.capture_api === "WGC" ? "selected" : ""}>WGC</option>
          </select>
        </div>
        <div>
          <label class="block text-slate-400 mb-1">Queue Target</label>
          <select id="rmLsfgQt" class="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1.5">
            <option value="">None</option>
            ${[0, 1, 2].map(q => `<option value="${q}" ${extra.queue_target === q ? "selected" : ""}>${q}</option>`).join("")}
          </select>
        </div>
        <div>
          <label class="block text-slate-400 mb-1">Flow Scale (%)</label>
          <input id="rmLsfgFlow" type="number" min="25" max="100" value="${extra.flow_scale ?? ""}" placeholder="e.g. 100" class="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1.5" />
        </div>
      </div>

      <button type="submit" class="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium px-3.5 py-1.5 rounded">
        ${isEditing ? "Update FG Config" : "Add FG Config"}
      </button>
    </form>

    <div class="overflow-x-auto border border-slate-800 rounded-lg">
      <table class="w-full text-xs text-left">
        <thead class="bg-slate-800/70 text-slate-400 uppercase">
          <tr>
            <th class="px-3 py-2">Tech</th>
            <th class="px-3 py-2">App / Model</th>
            <th class="px-3 py-2">Preset</th>
            <th class="px-3 py-2">Mode / Factor</th>
            <th class="px-3 py-2">Extra Params</th>
            <th class="px-3 py-2 text-right">Actions</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-slate-800">
          ${refData.frame_gen_configs.map(c => {
            const ex = parseExtra(c.extra_params);
            const exText = Object.entries(ex).map(([k, v]) => `${k}: ${v}`).join(", ") || "—";
            const factor = c.mode === "FIXED" && c.multiplier ? `X${c.multiplier}` :
                           c.mode === "ADAPTIVE" && c.target_fps ? `Target ${c.target_fps}` : c.mode;
            return `
              <tr onclick="cloneRefItem('frame_gen_configs', ${c.id})"
                  title="Click row to copy into form"
                  class="cursor-pointer ${editingRefId === c.id ? "bg-emerald-950/30" : "hover:bg-slate-800/50"}">
                <td class="px-3 py-2 font-medium text-slate-200">${c.technology_name}</td>
                <td class="px-3 py-2 text-slate-300">${[c.app_version, c.model_version].filter(Boolean).join(" / ") || "—"}</td>
                <td class="px-3 py-2 text-slate-300">${c.quality_preset || "—"}</td>
                <td class="px-3 py-2 font-mono text-emerald-300">${factor}</td>
                <td class="px-3 py-2 font-mono text-slate-400">${exText}</td>
                <td class="px-3 py-2 text-right space-x-2 whitespace-nowrap" onclick="event.stopPropagation()">
                  <button type="button" onclick="editRefItem(${c.id})" class="text-sky-400 hover:text-sky-300">Edit</button>
                  <button type="button" onclick="deleteRefItem('/api/frame-gen-configs', ${c.id})" class="text-rose-400 hover:text-rose-300">Delete</button>
                </td>
              </tr>`;
          }).join("") || `<tr><td colspan="6" class="px-3 py-4 text-center text-slate-500">No Frame Gen configs yet.</td></tr>`}
        </tbody>
      </table>
    </div>`;

  updateRmFgVisibility();
}

function updateRmFgVisibility() {
  const mode = document.getElementById("rmFgMode").value;
  document.getElementById("rmFgMultWrap").classList.toggle("hidden", mode !== "FIXED");
  document.getElementById("rmFgTargetWrap").classList.toggle("hidden", mode !== "ADAPTIVE");

  const techId = Number(document.getElementById("rmFgTechId").value);
  const tech = refData.frame_gen_technologies.find(t => t.id === techId);
  document.getElementById("rmLsfgWrap").classList.toggle("hidden", !(tech && tech.name === "LSFG"));
}

async function saveFgConfig(e) {
  e.preventDefault();
  const mode = document.getElementById("rmFgMode").value;
  const techId = Number(document.getElementById("rmFgTechId").value);
  const tech = refData.frame_gen_technologies.find(t => t.id === techId);

  let extra = null;
  if (tech && tech.name === "LSFG") {
    const params = {};
    const apiVal = document.getElementById("rmLsfgApi").value;
    const qtVal = document.getElementById("rmLsfgQt").value;
    const flowVal = document.getElementById("rmLsfgFlow").value;
    if (apiVal) params.capture_api = apiVal;
    if (qtVal !== "") params.queue_target = Number(qtVal);
    if (flowVal !== "") params.flow_scale = Number(flowVal);
    if (Object.keys(params).length > 0) extra = params;
  }

  const payload = {
    technology_id: techId,
    app_version: document.getElementById("rmFgAppVer").value || null,
    model_version: document.getElementById("rmFgModelVer").value || null,
    quality_preset: document.getElementById("rmFgPreset").value || null,
    mode,
    multiplier: mode === "FIXED" && document.getElementById("rmFgMult").value ? Number(document.getElementById("rmFgMult").value) : null,
    target_fps: mode === "ADAPTIVE" && document.getElementById("rmFgTarget").value ? Number(document.getElementById("rmFgTarget").value) : null,
    extra_params: extra,
  };

  await submitRef("/api/frame-gen-configs", payload);
}

// --- 2. Displays Tab ---
function renderDisplayTab(container) {
  const item = getFormSource("displays");
  const isEditing = Boolean(editingRefId);
  container.innerHTML = `
    <form onsubmit="saveDisplay(event)" class="bg-slate-950/60 border border-slate-800 rounded-lg p-4 space-y-3">
      <div class="flex justify-between items-center">
        <span class="text-xs font-semibold uppercase tracking-wider text-emerald-400">
          ${isEditing ? `Editing Display #${editingRefId}` : cloningRefItem ? "New Display (Copied from Row)" : "New Display"}
        </span>
        ${(isEditing || cloningRefItem) ? `<button type="button" onclick="cancelRefEdit()" class="text-xs text-slate-400 hover:text-white">Clear / Cancel</button>` : ""}
      </div>
      <div class="grid grid-cols-2 md:grid-cols-3 gap-2.5 text-xs">
        <div><label class="block text-slate-400 mb-1">Model *</label><input id="rmDispModel" value="${item?.model || ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">Panel</label>
          <select id="rmDispPanel" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5">
            ${["OLED", "LCD", "LCD-with-FALD", "CRT"].map(p => `<option ${item?.display_panel_type === p ? "selected" : ""}>${p}</option>`).join("")}
          </select>
        </div>
        <div><label class="block text-slate-400 mb-1">Max Hz *</label><input id="rmDispHz" type="number" step="0.01" value="${item?.max_refresh_rate ?? ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">Max Width *</label><input id="rmDispW" type="number" value="${item?.max_resolution_w ?? ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">Max Height *</label><input id="rmDispH" type="number" value="${item?.max_resolution_h ?? ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">VRR Type</label>
          <select id="rmDispVrr" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5">
            ${["G-sync-compatible/Freesync", "G-sync-Module", "No-VRR"].map(v => `<option ${item?.vrr_type === v ? "selected" : ""}>${v}</option>`).join("")}
          </select>
        </div>
      </div>
      <button type="submit" class="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium px-3.5 py-1.5 rounded">${isEditing ? "Update Display" : "Add Display"}</button>
    </form>

    <div class="overflow-x-auto border border-slate-800 rounded-lg">
      <table class="w-full text-xs text-left">
        <thead class="bg-slate-800/70 text-slate-400 uppercase">
          <tr><th class="px-3 py-2">Model</th><th class="px-3 py-2">Panel</th><th class="px-3 py-2">Resolution</th><th class="px-3 py-2">Max Hz</th><th class="px-3 py-2">VRR</th><th class="px-3 py-2 text-right">Actions</th></tr>
        </thead>
        <tbody class="divide-y divide-slate-800">
          ${refData.displays.map(d => `
            <tr onclick="cloneRefItem('displays', ${d.id})"
                title="Click row to copy into form"
                class="cursor-pointer ${editingRefId === d.id ? "bg-emerald-950/30" : "hover:bg-slate-800/50"}">
              <td class="px-3 py-2 font-medium text-slate-200">${d.model}</td>
              <td class="px-3 py-2">${d.display_panel_type}</td>
              <td class="px-3 py-2 font-mono">${d.max_resolution_w}x${d.max_resolution_h}</td>
              <td class="px-3 py-2 font-mono">${d.max_refresh_rate}</td>
              <td class="px-3 py-2 text-slate-400">${d.vrr_type}</td>
              <td class="px-3 py-2 text-right space-x-2" onclick="event.stopPropagation()">
                <button type="button" onclick="editRefItem(${d.id})" class="text-sky-400 hover:text-sky-300">Edit</button>
                <button type="button" onclick="deleteRefItem('/api/displays', ${d.id})" class="text-rose-400 hover:text-rose-300">Delete</button>
              </td>
            </tr>`).join("") || `<tr><td colspan="6" class="px-3 py-4 text-center text-slate-500">No displays yet.</td></tr>`}
        </tbody>
      </table>
    </div>`;
}

async function saveDisplay(e) {
  e.preventDefault();
  await submitRef("/api/displays", {
    model: document.getElementById("rmDispModel").value,
    display_panel_type: document.getElementById("rmDispPanel").value,
    max_refresh_rate: Number(document.getElementById("rmDispHz").value),
    max_resolution_w: Number(document.getElementById("rmDispW").value),
    max_resolution_h: Number(document.getElementById("rmDispH").value),
    vrr_type: document.getElementById("rmDispVrr").value,
  });
}

// --- 3. System Profiles Tab ---
function renderSystemTab(container) {
  const item = getFormSource("system_profiles");
  const isEditing = Boolean(editingRefId);
  container.innerHTML = `
    <form onsubmit="saveSystem(event)" class="bg-slate-950/60 border border-slate-800 rounded-lg p-4 space-y-3">
      <div class="flex justify-between items-center">
        <span class="text-xs font-semibold uppercase tracking-wider text-emerald-400">${isEditing ? `Editing Profile #${editingRefId}` : cloningRefItem ? "New Profile (Copied from Row)" : "New System Profile"}</span>
        ${(isEditing || cloningRefItem) ? `<button type="button" onclick="cancelRefEdit()" class="text-xs text-slate-400 hover:text-white">Clear / Cancel</button>` : ""}
      </div>
      <div class="grid grid-cols-3 gap-2.5 text-xs">
        <div><label class="block text-slate-400 mb-1">CPU *</label><input id="rmSysCpu" value="${item?.cpu || ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">GPU *</label><input id="rmSysGpu" value="${item?.gpu || ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">GPU Driver *</label><input id="rmSysDrv" value="${item?.gpu_driver || ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
      </div>
      <button type="submit" class="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium px-3.5 py-1.5 rounded">${isEditing ? "Update Profile" : "Add Profile"}</button>
    </form>

    <div class="overflow-x-auto border border-slate-800 rounded-lg">
      <table class="w-full text-xs text-left">
        <thead class="bg-slate-800/70 text-slate-400 uppercase">
          <tr><th class="px-3 py-2">CPU</th><th class="px-3 py-2">GPU</th><th class="px-3 py-2">Driver</th><th class="px-3 py-2 text-right">Actions</th></tr>
        </thead>
        <tbody class="divide-y divide-slate-800">
          ${refData.system_profiles.map(s => `
            <tr onclick="cloneRefItem('system_profiles', ${s.id})"
                title="Click row to copy into form"
                class="cursor-pointer ${editingRefId === s.id ? "bg-emerald-950/30" : "hover:bg-slate-800/50"}">
              <td class="px-3 py-2">${s.cpu}</td>
              <td class="px-3 py-2 font-medium text-slate-200">${s.gpu}</td>
              <td class="px-3 py-2 font-mono text-slate-400">${s.gpu_driver}</td>
              <td class="px-3 py-2 text-right space-x-2" onclick="event.stopPropagation()">
                <button type="button" onclick="editRefItem(${s.id})" class="text-sky-400 hover:text-sky-300">Edit</button>
                <button type="button" onclick="deleteRefItem('/api/system-profiles', ${s.id})" class="text-rose-400 hover:text-rose-300">Delete</button>
              </td>
            </tr>`).join("") || `<tr><td colspan="4" class="px-3 py-4 text-center text-slate-500">No system profiles yet.</td></tr>`}
        </tbody>
      </table>
    </div>`;
}

async function saveSystem(e) {
  e.preventDefault();
  await submitRef("/api/system-profiles", {
    cpu: document.getElementById("rmSysCpu").value,
    gpu: document.getElementById("rmSysGpu").value,
    gpu_driver: document.getElementById("rmSysDrv").value,
  });
}

// --- 4. Operating Systems Tab ---
function renderOsTab(container) {
  const item = getFormSource("operating_systems");
  const isEditing = Boolean(editingRefId);
  container.innerHTML = `
    <form onsubmit="saveOs(event)" class="bg-slate-950/60 border border-slate-800 rounded-lg p-4 space-y-3">
      <div class="flex justify-between items-center">
        <span class="text-xs font-semibold uppercase tracking-wider text-emerald-400">${isEditing ? `Editing OS #${editingRefId}` : cloningRefItem ? "New OS (Copied from Row)" : "New Operating System"}</span>
        ${(isEditing || cloningRefItem) ? `<button type="button" onclick="cancelRefEdit()" class="text-xs text-slate-400 hover:text-white">Clear / Cancel</button>` : ""}
      </div>
      <div class="grid grid-cols-3 gap-2.5 text-xs">
        <div><label class="block text-slate-400 mb-1">Type</label>
          <select id="rmOsType" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5">
            ${["Windows", "Linux", "Mac"].map(t => `<option ${item?.type === t ? "selected" : ""}>${t}</option>`).join("")}
          </select>
        </div>
        <div><label class="block text-slate-400 mb-1">Distro (optional)</label><input id="rmOsDistro" value="${item?.distro || ""}" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">Version *</label><input id="rmOsVer" value="${item?.version || ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
      </div>
      <button type="submit" class="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium px-3.5 py-1.5 rounded">${isEditing ? "Update OS" : "Add OS"}</button>
    </form>

    <div class="overflow-x-auto border border-slate-800 rounded-lg">
      <table class="w-full text-xs text-left">
        <thead class="bg-slate-800/70 text-slate-400 uppercase">
          <tr><th class="px-3 py-2">Type</th><th class="px-3 py-2">Distro</th><th class="px-3 py-2">Version</th><th class="px-3 py-2 text-right">Actions</th></tr>
        </thead>
        <tbody class="divide-y divide-slate-800">
          ${refData.operating_systems.map(o => `
            <tr onclick="cloneRefItem('operating_systems', ${o.id})"
                title="Click row to copy into form"
                class="cursor-pointer ${editingRefId === o.id ? "bg-emerald-950/30" : "hover:bg-slate-800/50"}">
              <td class="px-3 py-2 font-medium text-slate-200">${o.type}</td>
              <td class="px-3 py-2">${o.distro || "—"}</td>
              <td class="px-3 py-2 font-mono text-slate-400">${o.version}</td>
              <td class="px-3 py-2 text-right space-x-2" onclick="event.stopPropagation()">
                <button type="button" onclick="editRefItem(${o.id})" class="text-sky-400 hover:text-sky-300">Edit</button>
                <button type="button" onclick="deleteRefItem('/api/operating-systems', ${o.id})" class="text-rose-400 hover:text-rose-300">Delete</button>
              </td>
            </tr>`).join("") || `<tr><td colspan="4" class="px-3 py-4 text-center text-slate-500">No operating systems yet.</td></tr>`}
        </tbody>
      </table>
    </div>`;
}

async function saveOs(e) {
  e.preventDefault();
  await submitRef("/api/operating-systems", {
    type: document.getElementById("rmOsType").value,
    distro: document.getElementById("rmOsDistro").value || null,
    version: document.getElementById("rmOsVer").value,
  });
}

// --- 5. Peripherals Tab ---
function renderPeripheralTab(container) {
  const item = getFormSource("peripherals");
  const isEditing = Boolean(editingRefId);
  container.innerHTML = `
    <form onsubmit="savePeripheral(event)" class="bg-slate-950/60 border border-slate-800 rounded-lg p-4 space-y-3">
      <div class="flex justify-between items-center">
        <span class="text-xs font-semibold uppercase tracking-wider text-emerald-400">${isEditing ? `Editing Peripheral #${editingRefId}` : cloningRefItem ? "New Peripheral (Copied from Row)" : "New Peripheral"}</span>
        ${(isEditing || cloningRefItem) ? `<button type="button" onclick="cancelRefEdit()" class="text-xs text-slate-400 hover:text-white">Clear / Cancel</button>` : ""}
      </div>
      <div class="grid grid-cols-2 md:grid-cols-4 gap-2.5 text-xs">
        <div><label class="block text-slate-400 mb-1">Model *</label><input id="rmPerModel" value="${item?.model || ""}" required class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
        <div><label class="block text-slate-400 mb-1">Type</label>
          <select id="rmPerType" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5">
            ${["MOUSE", "KEYBOARD", "CONTROLLER"].map(t => `<option ${item?.type === t ? "selected" : ""}>${t}</option>`).join("")}
          </select>
        </div>
        <div><label class="block text-slate-400 mb-1">Connection</label>
          <select id="rmPerConn" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5">
            ${["WIRED", "RADIO", "BLUETOOTH"].map(c => `<option ${item?.connection_method === c ? "selected" : ""}>${c}</option>`).join("")}
          </select>
        </div>
        <div><label class="block text-slate-400 mb-1">Polling (Hz)</label><input id="rmPerPoll" type="number" value="${item?.polling_rate_hz ?? ""}" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5" /></div>
      </div>
      <button type="submit" class="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium px-3.5 py-1.5 rounded">${isEditing ? "Update Peripheral" : "Add Peripheral"}</button>
    </form>

    <div class="overflow-x-auto border border-slate-800 rounded-lg">
      <table class="w-full text-xs text-left">
        <thead class="bg-slate-800/70 text-slate-400 uppercase">
          <tr><th class="px-3 py-2">Model</th><th class="px-3 py-2">Type</th><th class="px-3 py-2">Connection</th><th class="px-3 py-2">Polling</th><th class="px-3 py-2 text-right">Actions</th></tr>
        </thead>
        <tbody class="divide-y divide-slate-800">
          ${refData.peripherals.map(p => `
            <tr onclick="cloneRefItem('peripherals', ${p.id})"
                title="Click row to copy into form"
                class="cursor-pointer ${editingRefId === p.id ? "bg-emerald-950/30" : "hover:bg-slate-800/50"}">
              <td class="px-3 py-2 font-medium text-slate-200">${p.model}</td>
              <td class="px-3 py-2">${p.type}</td>
              <td class="px-3 py-2">${p.connection_method}</td>
              <td class="px-3 py-2 font-mono text-slate-400">${p.polling_rate_hz ? `${p.polling_rate_hz} Hz` : "—"}</td>
              <td class="px-3 py-2 text-right space-x-2" onclick="event.stopPropagation()">
                <button type="button" onclick="editRefItem(${p.id})" class="text-sky-400 hover:text-sky-300">Edit</button>
                <button type="button" onclick="deleteRefItem('/api/peripherals', ${p.id})" class="text-rose-400 hover:text-rose-300">Delete</button>
              </td>
            </tr>`).join("") || `<tr><td colspan="5" class="px-3 py-4 text-center text-slate-500">No peripherals yet.</td></tr>`}
        </tbody>
      </table>
    </div>`;
}

async function savePeripheral(e) {
  e.preventDefault();
  await submitRef("/api/peripherals", {
    model: document.getElementById("rmPerModel").value,
    type: document.getElementById("rmPerType").value,
    connection_method: document.getElementById("rmPerConn").value,
    polling_rate_hz: document.getElementById("rmPerPoll").value ? Number(document.getElementById("rmPerPoll").value) : null,
  });
}

// --- Shared CRUD helpers ---
function editRefItem(id) {
  cloningRefItem = null;
  editingRefId = id;
  renderRefManager();
}

async function submitRef(endpoint, payload) {
  const url = editingRefId ? `${endpoint}/${editingRefId}` : endpoint;
  const method = editingRefId ? "PUT" : "POST";
  await api(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  editingRefId = null;
  cloningRefItem = null;
  await loadReferenceData();
  if (currentProject) await loadTestCases();
}

async function deleteRefItem(endpoint, id) {
  if (!confirm("Delete this item?")) return;
  try {
    await api(`${endpoint}/${id}`, { method: "DELETE" });
    if (editingRefId === id) editingRefId = null;
    await loadReferenceData();
  } catch (err) {
    alert(err.message);
  }
}