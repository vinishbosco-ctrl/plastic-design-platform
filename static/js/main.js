/* ═══════════════════════════════════════════════════════════
   PolyMind — main.js
   Handles: nav, slider sync, presets, API calls,
   chart rendering, compare table, rankings chart,
   SMILES mode, model comparison panel.
   ═══════════════════════════════════════════════════════════ */

"use strict";

// ── Presets ───────────────────────────────────────────────────────────────────
const PRESETS = {
  pet: { bio_based: false, crystallinity: 0.35, chain_length: 180, polar_groups: 2,
         aromatic_rings: 1, cross_link: false, additive_plasticizer: 0.00, additive_filler: 0.10 },
  pla: { bio_based: true,  crystallinity: 0.37, chain_length: 100, polar_groups: 2,
         aromatic_rings: 0, cross_link: false, additive_plasticizer: 0.05, additive_filler: 0.00 },
  pha: { bio_based: true,  crystallinity: 0.55, chain_length: 90,  polar_groups: 2,
         aromatic_rings: 0, cross_link: false, additive_plasticizer: 0.00, additive_filler: 0.00 },
  pvc: { bio_based: false, crystallinity: 0.10, chain_length: 130, polar_groups: 1,
         aromatic_rings: 0, cross_link: false, additive_plasticizer: 0.30, additive_filler: 0.10 },
};

// ── Slider fields ─────────────────────────────────────────────────────────────
const SLIDERS = [
  "crystallinity", "chain_length", "polar_groups",
  "aromatic_rings", "additive_plasticizer", "additive_filler",
];
const SMILES_SLIDERS = ["smiles-additive_plasticizer", "smiles-additive_filler"];

// ── Property display config ───────────────────────────────────────────────────
const PROP_CONFIG = {
  tensile_strength_mpa: { label: "Tensile Strength", unit: "MPa",   icon: "💪", hi: "highlight" },
  density_g_cm3:        { label: "Density",          unit: "g/cm³", icon: "⚖️",  hi: "" },
  elongation_pct:       { label: "Elongation",       unit: "%",     icon: "↔️",  hi: "" },
  glass_transition_c:   { label: "Glass Trans. Tg",  unit: "°C",    icon: "🌡️",  hi: "" },
  melting_point_c:      { label: "Melting Point",    unit: "°C",    icon: "🔥",  hi: "" },
  o2_permeability:      { label: "O₂ Permeability",  unit: "cc·mm/m²·d", icon: "💨", hi: "" },
  biodegradability:     { label: "Biodegradability", unit: "/ 1.0", icon: "🌿",  hi: "highlight" },
  sustainability_score: { label: "Sustainability",   unit: "/ 100", icon: "♻️",  hi: "highlight" },
  env_impact_score:     { label: "Env. Impact",      unit: "/ 10",  icon: "🏭",  hi: "bad" },
};

// ── Model labels & colors ─────────────────────────────────────────────────────
const MODEL_CFG = {
  gbm: { label: "Gradient Boost", short: "GBM", color: "#58A6FF", icon: "📈" },
  xgb: { label: "XGBoost",        short: "XGB", color: "#E67E22", icon: "⚡" },
  nn:  { label: "Neural Network", short: "NN",  color: "#F97583", icon: "🧠" },
  gnn: { label: "Graph Net",      short: "GNN", color: "#BC8CFF", icon: "🕸️" },
};

// ── Radar config ──────────────────────────────────────────────────────────────
function radarNorm(p) {
  return [
    (p.sustainability_score || 0) / 100,
    p.biodegradability || 0,
    Math.min((p.tensile_strength_mpa || 0) / 150, 1),
    Math.min((p.elongation_pct || 0) / 400, 1),
    Math.min((p.melting_point_c || 0) / 300, 1),
    1 - (p.env_impact_score || 0) / 10,
  ];
}

// ── Chart instances ───────────────────────────────────────────────────────────
let radarChart     = null;
let rankingsChart  = null;
let lastApiData    = null;       // stores last full API response
let activeModelTab = "tensile_strength_mpa";

// ─────────────────────────────────────────────────────────────────────────────
// DOM READY
// ─────────────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  initNav();
  initSliders();
  initPresets();
  initPredictBtn();
  initSmilesMode();
  initModelCompTabs();
  loadMetadata();
  initComparePanel();
  initBatchTest();
  initQscarPanel();
});

// ── Navigation ────────────────────────────────────────────────────────────────
function initNav() {
  document.querySelectorAll(".nav-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(`panel-${btn.dataset.panel}`);
      if (panel) {
        panel.classList.add("active");
        if (btn.dataset.panel === "rankings") loadRankings();
      }
    });
  });
}

// ── Slider sync ───────────────────────────────────────────────────────────────
function initSliders() {
  // Main sliders
  SLIDERS.forEach(id => {
    const input   = document.getElementById(id);
    const display = document.getElementById(`${id}-val`);
    if (!input || !display) return;
    const update = () => { display.textContent = parseFloat(input.value).toFixed(2); };
    input.addEventListener("input", update);
    update();
  });
  // SMILES override sliders
  SMILES_SLIDERS.forEach(id => {
    const input   = document.getElementById(id);
    const display = document.getElementById(`${id}-val`);
    if (!input || !display) return;
    const update = () => { display.textContent = parseFloat(input.value).toFixed(2); };
    input.addEventListener("input", update);
    update();
  });
}

// ── Presets ───────────────────────────────────────────────────────────────────
function initPresets() {
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      document.getElementById("bio_based").checked  = p.bio_based;
      document.getElementById("cross_link").checked = p.cross_link;
      SLIDERS.forEach(id => {
        const el   = document.getElementById(id);
        const disp = document.getElementById(`${id}-val`);
        if (el && p[id] !== undefined) {
          el.value = p[id];
          disp.textContent = parseFloat(p[id]).toFixed(2);
        }
      });
    });
  });
}

// ── Read form values ──────────────────────────────────────────────────────────
function readFormValues() {
  return {
    bio_based:             document.getElementById("bio_based").checked ? 1 : 0,
    cross_link:            document.getElementById("cross_link").checked ? 1 : 0,
    crystallinity:         parseFloat(document.getElementById("crystallinity").value),
    chain_length:          parseFloat(document.getElementById("chain_length").value),
    polar_groups:          parseFloat(document.getElementById("polar_groups").value),
    aromatic_rings:        parseFloat(document.getElementById("aromatic_rings").value),
    additive_plasticizer:  parseFloat(document.getElementById("additive_plasticizer").value),
    additive_filler:       parseFloat(document.getElementById("additive_filler").value),
    use_gbm:               document.getElementById("use-gbm").checked,
    use_xgb:               document.getElementById("use-xgb").checked,
    use_nn:                document.getElementById("use-nn").checked,
    use_gnn:               document.getElementById("use-gnn").checked,
  };
}

// ── Predict button (slider mode) ──────────────────────────────────────────────
function initPredictBtn() {
  document.getElementById("btn-predict").addEventListener("click", async () => {
    const body = readFormValues();
    showLoading(true, "Running AI analysis…");
    try {
      const res  = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (data.error) { alert("Error: " + data.error); return; }
      lastApiData = data;
      renderResults(data);
    } catch (e) {
      alert("Could not reach the API. Make sure app.py is running.");
      console.error(e);
    } finally {
      showLoading(false);
    }
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// SMILES MODE
// ─────────────────────────────────────────────────────────────────────────────
function initSmilesMode() {
  // Tab switching
  document.querySelectorAll(".mode-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".mode-tab").forEach(t => t.classList.remove("active"));
      document.querySelectorAll(".input-mode-panel").forEach(p => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`mode-${tab.dataset.mode}`).classList.add("active");
    });
  });

  // Example SMILES buttons
  document.querySelectorAll(".smiles-ex-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.getElementById("smiles-input").value = btn.dataset.smiles;
      clearSmilesStatus();
      clearMolPreview();
    });
  });

  // Validate button
  document.getElementById("btn-validate-smiles").addEventListener("click", () => {
    validateAndPreviewSmiles();
  });

  // Real-time validate on enter
  document.getElementById("smiles-input").addEventListener("keydown", e => {
    if (e.key === "Enter") validateAndPreviewSmiles();
  });

  // Predict button (SMILES mode)
  document.getElementById("btn-predict-smiles").addEventListener("click", async () => {
    const smiles = document.getElementById("smiles-input").value.trim();
    if (!smiles) { setSmilesStatus("error", "Please enter a SMILES string."); return; }

    const body = {
      smiles,
      cross_link:           document.getElementById("smiles-cross_link").checked ? 1 : 0,
      additive_plasticizer: parseFloat(document.getElementById("smiles-additive_plasticizer").value),
      additive_filler:      parseFloat(document.getElementById("smiles-additive_filler").value),
      use_gbm:              document.getElementById("smiles-use-gbm").checked,
      use_xgb:              document.getElementById("smiles-use-xgb").checked,
      use_nn:               document.getElementById("smiles-use-nn").checked,
      use_gnn:              document.getElementById("smiles-use-gnn").checked,
    };

    showLoading(true, "Parsing SMILES & running all 3 models…");
    try {
      const res  = await fetch("/api/predict/smiles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (data.error) { setSmilesStatus("error", data.error); showLoading(false); return; }
      lastApiData = data;
      // Show molecular info preview
      if (data.molecular_info) renderMolPreview(data.molecular_info);
      renderResults(data, true);
    } catch (e) {
      alert("Could not reach the API. Make sure app.py is running.");
      console.error(e);
    } finally {
      showLoading(false);
    }
  });
}

async function validateAndPreviewSmiles() {
  const smiles = document.getElementById("smiles-input").value.trim();
  if (!smiles) { setSmilesStatus("error", "Empty SMILES."); return; }

  setSmilesStatus("loading", "Validating…");
  try {
    const res  = await fetch("/api/predict/smiles", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles }),
    });
    const data = await res.json();
    if (data.error) {
      setSmilesStatus("error", "❌ Invalid SMILES: " + data.error);
      clearMolPreview();
    } else {
      setSmilesStatus("ok", `✅ Valid — ${data.molecular_info?.molecular_formula || ""}`);
      if (data.molecular_info) renderMolPreview(data.molecular_info);
    }
  } catch (_) {
    setSmilesStatus("error", "⚠️ Server not reachable");
  }
}

function setSmilesStatus(type, msg) {
  const el = document.getElementById("smiles-status");
  el.textContent  = msg;
  el.className    = `smiles-status smiles-status--${type}`;
}
function clearSmilesStatus() {
  const el = document.getElementById("smiles-status");
  el.textContent = "";
  el.className   = "smiles-status";
}
function clearMolPreview() {
  document.getElementById("mol-preview").classList.add("hidden");
}

function renderMolPreview(info) {
  const grid = document.getElementById("mol-preview-grid");
  const items = [
    { label: "Formula",     val: info.molecular_formula },
    { label: "MW",          val: info.molecular_weight + " g/mol" },
    { label: "Atoms",       val: info.num_heavy_atoms + " heavy" },
    { label: "Arom. Rings", val: info.aromatic_rings },
    { label: "Polar Groups",val: info.polar_groups },
    { label: "H-Bond Don.", val: info.h_bond_donors },
    { label: "H-Bond Acc.", val: info.h_bond_acceptors },
    { label: "Frac. SP3",   val: (info.fraction_sp3 * 100).toFixed(0) + "%" },
    { label: "LogP",        val: info.logp },
    { label: "TPSA",        val: info.tpsa + " Ų" },
    { label: "Est. Cryst.", val: info.est_crystallinity },
    { label: "Est. Chain",  val: info.est_chain_length + " DPn" },
    { label: "Bio-based?",  val: info.bio_based_estimate ? "Likely ✅" : "Unlikely ❌" },
  ];
  grid.innerHTML = items.map(i => `
    <div class="mol-item">
      <span class="mol-label">${i.label}</span>
      <span class="mol-value">${i.val}</span>
    </div>`).join("");
  document.getElementById("mol-preview").classList.remove("hidden");
}

// ─────────────────────────────────────────────────────────────────────────────
// MODEL COMPARISON TABS
// ─────────────────────────────────────────────────────────────────────────────
function initModelCompTabs() {
  document.querySelectorAll(".mc-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".mc-tab").forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      activeModelTab = tab.dataset.target;
      if (lastApiData) renderModelCompBars(lastApiData, activeModelTab);
    });
  });
}

// ── Load metadata for hero strip ──────────────────────────────────────────────
async function loadMetadata() {
  try {
    const res  = await fetch("/api/metadata");
    const meta = await res.json();
    const el   = document.querySelector("#hero-models .stat-num");
    if (el) el.textContent = (meta.models_loaded + meta.xgb_models_loaded) ?? "—";
    // QSAR nav button visibility
    const qsarNav = document.getElementById("nav-qsar");
    if (qsarNav) {
      if (meta.qsar_available) {
        qsarNav.style.display = "";
      } else {
        qsarNav.style.display = "none";
      }
    }
  } catch (_) {}
}

// ─────────────────────────────────────────────────────────────────────────────
// RENDER RESULTS
// ─────────────────────────────────────────────────────────────────────────────
function renderResults(data, isSmilesMode = false) {
  const { predictions: P, analysis: A } = data;

  document.getElementById("empty-state").classList.add("hidden");
  document.getElementById("results-inner").classList.remove("hidden");

  renderTierBanner(A.sustainability_tier, P.sustainability_score);
  renderModelBadges(data);
  renderPropertyCards(P);
  renderModelCompBars(data, activeModelTab);
  renderRadar(P);
  renderStrengthsWeaknesses(A);
  renderAlternatives(A.alternatives);
  renderTips(A.improvement_tips);
}

// ── Tier banner ────────────────────────────────────────────────────────────────
function renderTierBanner(tier, score) {
  const banner = document.getElementById("tier-banner");
  banner.style.borderColor = tier.color;
  banner.style.background  = tier.color + "18";
  banner.style.color       = tier.color;
  document.getElementById("tier-icon").textContent  = tier.icon;
  document.getElementById("tier-label").textContent = tier.tier + " Sustainability";
  const scoreEl = document.getElementById("tier-score");
  scoreEl.textContent  = `Score: ${score?.toFixed(1)} / 100`;
  scoreEl.style.marginLeft  = "auto";
  scoreEl.style.fontFamily  = "var(--font-mono)";
}

// ── Model badges ───────────────────────────────────────────────────────────────
function renderModelBadges(data) {
  const container = document.getElementById("model-badges");
  const used = new Set(data.models_used || []);
  container.innerHTML = Object.entries(MODEL_CFG).map(([key, cfg]) => {
    const isUsed = used.has(key);
    return `
    <div class="model-badge ${isUsed ? "model-badge--active" : "model-badge--inactive"}">
      <span class="model-badge-icon">${cfg.icon}</span>
      <span class="model-badge-label">${cfg.label}</span>
      <span class="model-badge-status">${isUsed ? "Active" : "Off"}</span>
    </div>`;
  }).join("");
}

// ── Property cards ──────────────────────────────────────────────────────────────
function renderPropertyCards(P) {
  const grid = document.getElementById("props-grid");
  grid.innerHTML = "";
  Object.entries(PROP_CONFIG).forEach(([key, cfg]) => {
    if (!(key in P)) return;
    const val = P[key];
    let cls = cfg.hi;
    if (key === "env_impact_score") {
      cls = val > 7 ? "bad" : val > 4 ? "warn" : "highlight";
    }
    if (key === "biodegradability") {
      cls = val > 0.6 ? "highlight" : val > 0.3 ? "warn" : "bad";
    }
    const card = document.createElement("div");
    card.className = `prop-card ${cls}`;
    card.innerHTML = `
      <span class="prop-name">${cfg.icon} ${cfg.label}</span>
      <span class="prop-val">${formatVal(key, val)}</span>
      <span class="prop-unit">${cfg.unit}</span>`;
    grid.appendChild(card);
  });
}

function formatVal(key, val) {
  if (typeof val !== "number") return "—";
  if (key === "biodegradability") return val.toFixed(3);
  if (key === "sustainability_score" || key === "env_impact_score") return val.toFixed(1);
  if (key === "density_g_cm3") return val.toFixed(3);
  if (key === "elongation_pct") return val.toFixed(0);
  return val.toFixed(1);
}

// ── Model comparison bars ─────────────────────────────────────────────────────
function renderModelCompBars(data, target) {
  const container = document.getElementById("model-comp-bars");
  if (!data) { container.innerHTML = ""; return; }

  const gbmVal = data.predictions_gbm?.[target];
  const xgbVal = data.predictions_xgb?.[target];
  const nnVal  = data.predictions_nn?.[target];
  const gnnVal = data.predictions_gnn?.[target];
  const ensVal = data.predictions?.[target];

  const maxVal = Math.max(
    gbmVal || 0, xgbVal || 0, nnVal || 0, gnnVal || 0, ensVal || 0, 1
  );

  const rows = [
    { key: "gbm", val: gbmVal },
    { key: "xgb", val: xgbVal },
    { key: "nn",  val: nnVal },
    { key: "gnn", val: gnnVal },
    { key: "ens", val: ensVal, label: "Ensemble ★", color: "#2DBA6E", icon: "⬡" },
  ];

  const cfg = PROP_CONFIG[target] || { unit: "", label: target };

  container.innerHTML = rows.map(row => {
    const mc  = MODEL_CFG[row.key] || { label: row.label, color: row.color, icon: row.icon };
    const val = row.val;
    if (val === undefined || val === null || typeof val !== "number") return `
      <div class="mc-bar-row">
        <span class="mc-bar-label">${mc.icon} ${mc.label}</span>
        <span class="mc-bar-na">Not available</span>
      </div>`;
    const pct = Math.min(100, (Math.abs(val) / maxVal) * 100).toFixed(1);
    return `
      <div class="mc-bar-row">
        <span class="mc-bar-label">${mc.icon} ${mc.label}</span>
        <div class="mc-bar-track">
          <div class="mc-bar-fill" style="width:${pct}%;background:${mc.color}"></div>
        </div>
        <span class="mc-bar-value" style="color:${mc.color}">${val.toFixed(typeof val < 1 ? 3 : 1)} ${cfg.unit}</span>
      </div>`;
  }).join("");
}

// ── Radar chart ────────────────────────────────────────────────────────────────
function renderRadar(P) {
  const ctx = document.getElementById("radar-chart").getContext("2d");
  const values = radarNorm(P);

  if (radarChart) radarChart.destroy();
  radarChart = new Chart(ctx, {
    type: "radar",
    data: {
      labels: ["Sustainability", "Biodegradability", "Tensile Strength", "Elongation", "Thermal Stability", "Low Env. Impact"],
      datasets: [{
        label: "Your Material",
        data: values.map(v => +(v * 100).toFixed(1)),
        backgroundColor: "rgba(45,186,110,0.15)",
        borderColor: "#2DBA6E",
        pointBackgroundColor: "#2DBA6E",
        pointRadius: 4,
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 0, max: 100,
          ticks: { display: false },
          grid:  { color: "#30363D" },
          angleLines: { color: "#30363D" },
          pointLabels: { color: "#8B949E", font: { size: 11, family: "Space Grotesk" } },
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.raw.toFixed(0)} / 100 (normalised)`,
          },
        },
      },
    },
  });
}

// ── Strengths & weaknesses ────────────────────────────────────────────────────
function renderStrengthsWeaknesses(A) {
  const sl = document.getElementById("strengths-list");
  const wl = document.getElementById("weaknesses-list");
  sl.innerHTML = (A.material_strengths || []).map(s => `<li>${s}</li>`).join("") || "<li>None identified</li>";
  wl.innerHTML = (A.material_weaknesses || []).map(w => `<li>${w}</li>`).join("") || "<li>None identified</li>";
}

// ── Alternatives ──────────────────────────────────────────────────────────────
function renderAlternatives(alts) {
  const el = document.getElementById("alternatives-list");
  if (!alts || !alts.length) {
    el.innerHTML = "<p style='color:var(--text-dim);font-size:13px'>No more sustainable alternatives found with similar properties.</p>";
    return;
  }
  el.innerHTML = alts.map((a, i) => `
    <div class="alt-item">
      <div class="alt-rank">${i + 1}</div>
      <div class="alt-body">
        <div class="alt-name">${a.name} — ${a.full_name}</div>
        <div class="alt-sub">Sustainability: <strong style="color:var(--green)">${a.sustainability_score}</strong>/100
          &nbsp;·&nbsp; Biodegradability: <strong>${(a.biodegradability * 100).toFixed(0)}%</strong>
          &nbsp;·&nbsp; Gain vs yours: <strong style="color:var(--green)">+${a.sustainability_gain}</strong>
        </div>
        <div class="alt-chips">
          ${a.bio_based    ? '<span class="chip chip-green">🌿 Bio-based</span>'    : '<span class="chip chip-dim">Fossil-based</span>'}
          ${a.recyclable   ? '<span class="chip chip-blue">♻️ Recyclable</span>'    : ''}
          ${(a.strengths_over_input || []).slice(0,2).map(s => `<span class="chip chip-green">${s}</span>`).join("")}
          ${(a.weaknesses_vs_input  || []).slice(0,1).map(w => `<span class="chip chip-amber">${w}</span>`).join("")}
        </div>
        <div class="alt-notes">${a.notes || ""}</div>
        <div class="alt-sus-bar">
          <div class="alt-sus-fill" style="width:${a.sustainability_score}%"></div>
        </div>
      </div>
    </div>`).join("");
}

// ── Tips ──────────────────────────────────────────────────────────────────────
function renderTips(tips) {
  const el = document.getElementById("tips-list");
  el.innerHTML = (tips || []).map(t => `<li>${t}</li>`).join("");
}

// ─────────────────────────────────────────────────────────────────────────────
// COMPARE PANEL
// ─────────────────────────────────────────────────────────────────────────────
async function initComparePanel() {
  const plasticNames = [
    "PET","HDPE","LDPE","PVC","PP","PS","PC","Nylon","PLA","PHA","PBS","TPS","Cellulose"
  ];
  const container = document.getElementById("compare-checks");
  plasticNames.forEach(name => {
    const label = document.createElement("label");
    label.className = "compare-check-item";
    label.innerHTML = `<input type="checkbox" value="${name}"> ${name}`;
    container.appendChild(label);
  });

  document.getElementById("btn-compare").addEventListener("click", async () => {
    const checked = [...document.querySelectorAll("#compare-checks input:checked")]
      .map(i => i.value);
    if (checked.length < 2) { alert("Select at least 2 plastics to compare."); return; }
    const res  = await fetch(`/api/compare?names=${checked.join(",")}`);
    const data = await res.json();
    renderCompareTable(data.plastics);
  });
}

function renderCompareTable(plastics) {
  const names = Object.keys(plastics);
  const props = [
    { key: "sustainability_score", label: "Sustainability",    unit: "/100",       best: "max" },
    { key: "biodegradability",     label: "Biodegradability",  unit: "",           best: "max", fmt: v => (v*100).toFixed(0)+"%" },
    { key: "env_impact_score",     label: "Env. Impact",       unit: "/10",        best: "min" },
    { key: "tensile_strength_mpa", label: "Tensile Str.",      unit: "MPa",        best: "max" },
    { key: "density_g_cm3",        label: "Density",           unit: "g/cm³",      best: "min" },
    { key: "glass_transition_c",   label: "Glass Trans.",      unit: "°C",         best: null  },
    { key: "melting_point_c",      label: "Melting Point",     unit: "°C",         best: null  },
    { key: "bio_based",            label: "Bio-based",         unit: "",           best: null, fmt: v => v ? "✅" : "❌" },
    { key: "recyclable",           label: "Recyclable",        unit: "",           best: null, fmt: v => v ? "✅" : "❌" },
  ];

  let html = `<table class="compare-table">
    <thead><tr>
      <th>Property</th>
      ${names.map(n => `<th>${n}</th>`).join("")}
    </tr></thead><tbody>`;

  props.forEach(({ key, label, unit, best, fmt }) => {
    const vals    = names.map(n => plastics[n][key]);
    const numVals = vals.map(v => typeof v === "number" ? v : null).filter(v => v !== null);
    const bestVal = best === "max" ? Math.max(...numVals) : best === "min" ? Math.min(...numVals) : null;

    html += `<tr><td style="color:var(--text-dim);font-size:12px">${label}${unit ? ` (${unit})` : ""}</td>`;
    names.forEach(n => {
      const raw     = plastics[n][key];
      const display = fmt ? fmt(raw) : (typeof raw === "number" ? raw.toFixed(raw < 1 ? 3 : 1) : raw);
      const isBest  = best && typeof raw === "number" && raw === bestVal;
      const isWorst = best && typeof raw === "number" && numVals.length > 1 &&
                      raw === (best === "max" ? Math.min(...numVals) : Math.max(...numVals));
      html += `<td class="${isBest ? "best" : isWorst ? "worst" : ""}">${display}</td>`;
    });
    html += "</tr>";
  });

  html += "</tbody></table>";
  document.getElementById("compare-results").innerHTML = html;
}

// ─────────────────────────────────────────────────────────────────────────────
// RANKINGS PANEL
// ─────────────────────────────────────────────────────────────────────────────
async function loadRankings() {
  if (rankingsChart) return;
  const res  = await fetch("/api/rankings");
  const data = await res.json();
  renderRankingsChart(data);
  renderRankingsTable(data);
}

function renderRankingsChart(data) {
  const ctx = document.getElementById("rankings-chart").getContext("2d");
  const colors = data.map(d => {
    if (d.sustainability_score >= 70) return "#2DBA6E";
    if (d.sustainability_score >= 50) return "#58A6FF";
    if (d.sustainability_score >= 30) return "#D29922";
    return "#F85149";
  });

  rankingsChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: data.map(d => d.name),
      datasets: [{
        label: "Sustainability Score",
        data: data.map(d => d.sustainability_score),
        backgroundColor: colors,
        borderRadius: 6,
        borderSkipped: false,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          min: 0, max: 100,
          ticks: { color: "#8B949E" },
          grid:  { color: "#30363D" },
        },
        y: {
          ticks: { color: "#E6EDF3", font: { size: 13 } },
          grid:  { display: false },
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.raw} / 100`,
          },
        },
      },
    },
  });
}

function renderRankingsTable(data) {
  const tierColor = s => s >= 70 ? "#2DBA6E" : s >= 50 ? "#58A6FF" : s >= 30 ? "#D29922" : "#F85149";

  const rows = data.map((d, i) => `
    <tr>
      <td><span class="rank-num">${i + 1}</span></td>
      <td><strong>${d.name}</strong><br><span style="font-size:11px;color:var(--text-dim)">${d.full_name}</span></td>
      <td>
        <div class="sus-bar-inline">
          <div class="sus-bar-bg"><div class="sus-bar-fill" style="width:${d.sustainability_score}%;background:${tierColor(d.sustainability_score)}"></div></div>
          <span style="font-family:var(--font-mono);font-size:13px;color:${tierColor(d.sustainability_score)};min-width:32px">${d.sustainability_score}</span>
        </div>
      </td>
      <td style="font-family:var(--font-mono)">${(d.biodegradability * 100).toFixed(0)}%</td>
      <td>${d.bio_based ? '<span class="chip chip-green">Bio</span>' : '<span class="chip chip-dim">Fossil</span>'}</td>
      <td>${d.recyclable ? '<span class="chip chip-blue">Yes</span>' : '<span class="chip chip-dim">No</span>'}</td>
      <td style="font-size:12px;color:var(--text-dim);max-width:220px">${d.notes}</td>
    </tr>`).join("");

  document.getElementById("rankings-table").innerHTML = `
    <table class="rank-table">
      <thead><tr>
        <th>#</th><th>Plastic</th><th>Sustainability</th>
        <th>Biodeg.</th><th>Origin</th><th>Recyclable</th><th>Notes</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ── Utility ───────────────────────────────────────────────────────────────────
function showLoading(show, msg = "Analysing formulation…") {
  document.getElementById("loading-overlay").classList.toggle("hidden", !show);
  const msgEl = document.getElementById("loading-msg");
  if (msgEl) msgEl.textContent = msg;
}

// ─────────────────────────────────────────────────────────────────────────────
// BATCH TEST PANEL
// ─────────────────────────────────────────────────────────────────────────────
let batchChart = null;

function initBatchTest() {
  const dropZone  = document.getElementById("batch-drop-zone");
  const fileInput = document.getElementById("batch-file-input");
  const fileInfo  = document.getElementById("batch-file-info");
  const fileName  = document.getElementById("batch-file-name");
  const fileSize  = document.getElementById("batch-file-size");
  const clearBtn  = document.getElementById("batch-clear-btn");
  const predictBtn = document.getElementById("btn-batch-predict");

  if (!dropZone || !fileInput) return;

  let selectedFile = null;

  // Format file size
  function fmtSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  // Set selected file
  function setFile(file) {
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = fmtSize(file.size);
    fileInfo.classList.remove("hidden");
    predictBtn.disabled = false;
  }

  // Clear selected file
  function clearFile() {
    selectedFile = null;
    fileInput.value = "";
    fileInfo.classList.add("hidden");
    predictBtn.disabled = true;
  }

  // Click to browse
  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) setFile(fileInput.files[0]);
  });

  // Drag & drop
  dropZone.addEventListener("dragover", e => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
  });
  dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) setFile(e.dataTransfer.files[0]);
  });

  // Clear button
  clearBtn.addEventListener("click", e => {
    e.stopPropagation();
    clearFile();
  });

  // Predict button
  predictBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    const separator = document.getElementById("batch-separator").value;
    const hasHeader = document.getElementById("batch-has-header").value;
    const labelCol  = document.getElementById("batch-label-col").value;

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("separator", separator);
    formData.append("has_header", hasHeader);
    formData.append("label_column", labelCol);

    showLoading(true, "Running batch predictions… This may take a moment.");

    try {
      const res = await fetch("/api/batch-predict", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (data.error) {
        alert("Error: " + data.error);
        return;
      }
      renderBatchResults(data);
    } catch (e) {
      alert("Could not reach the API. Make sure app.py is running.");
      console.error(e);
    } finally {
      showLoading(false);
    }
  });
}

function renderBatchResults(data) {
  const resultsEl = document.getElementById("batch-results");
  resultsEl.classList.remove("hidden");

  const { predictions, metrics, summary } = data;
  const hasMetrics = metrics && Object.keys(metrics).length > 0;

  // ── Metrics cards ─────────────────────────────────────────────────────
  const metricsGrid = document.getElementById("batch-metrics-grid");
  let cards = [
    { icon: "🧪", val: summary.total_molecules, label: "Total Molecules", hl: false },
    { icon: "✅", val: summary.predicted_rb, label: "Predicted RB", hl: false },
    { icon: "❌", val: summary.predicted_nrb, label: "Predicted NRB", hl: false },
    { icon: "📊", val: summary.mean_biodeg.toFixed(3), label: "Mean Biodeg.", hl: false },
    { icon: "⏱️", val: summary.elapsed_seconds + "s", label: "Time Taken", hl: false },
  ];

  if (hasMetrics) {
    cards = [
      { icon: "🎯", val: (metrics.accuracy * 100).toFixed(1) + "%", label: "Accuracy", hl: true },
      { icon: "🔬", val: (metrics.precision * 100).toFixed(1) + "%", label: "Precision", hl: false },
      { icon: "📡", val: (metrics.recall * 100).toFixed(1) + "%", label: "Recall", hl: false },
      { icon: "⚡", val: (metrics.f1 * 100).toFixed(1) + "%", label: "F1 Score", hl: true },
      ...cards,
    ];
  }

  metricsGrid.innerHTML = cards.map(c => `
    <div class="batch-metric-card${c.hl ? ' highlight' : ''}">
      <div class="batch-metric-icon">${c.icon}</div>
      <div class="batch-metric-val">${c.val}</div>
      <div class="batch-metric-label">${c.label}</div>
    </div>
  `).join("");

  // ── Confusion matrix ──────────────────────────────────────────────────
  const cmCard = document.getElementById("batch-confusion-card");
  if (hasMetrics && metrics.confusion_matrix) {
    cmCard.style.display = "";
    const cm = metrics.confusion_matrix;
    document.getElementById("batch-confusion").innerHTML = `
      <div></div>
      <div class="batch-cm-header">Pred RB</div>
      <div class="batch-cm-header">Pred NRB</div>
      <div class="batch-cm-header" style="writing-mode:vertical-lr;transform:rotate(180deg)">Actual RB</div>
      <div class="batch-cm-cell batch-cm-tp"><span class="cm-count">${cm.tp}</span><span class="cm-label">True Pos</span></div>
      <div class="batch-cm-cell batch-cm-fn"><span class="cm-count">${cm.fn}</span><span class="cm-label">False Neg</span></div>
      <div class="batch-cm-header" style="writing-mode:vertical-lr;transform:rotate(180deg)">Actual NRB</div>
      <div class="batch-cm-cell batch-cm-fp"><span class="cm-count">${cm.fp}</span><span class="cm-label">False Pos</span></div>
      <div class="batch-cm-cell batch-cm-tn"><span class="cm-count">${cm.tn}</span><span class="cm-label">True Neg</span></div>
    `;
  } else {
    cmCard.style.display = "none";
  }

  // ── Histogram chart ───────────────────────────────────────────────────
  const bioScores = predictions.map(p => p.biodegradability);
  const bins = 20;
  const binWidth = 1.0 / bins;
  const histogram = new Array(bins).fill(0);
  bioScores.forEach(s => {
    const idx = Math.min(Math.floor(s / binWidth), bins - 1);
    histogram[idx]++;
  });
  const binLabels = histogram.map((_, i) => (i * binWidth).toFixed(2));
  const binColors = histogram.map((_, i) => {
    const midpoint = (i + 0.5) * binWidth;
    return midpoint >= 0.5 ? "rgba(45,186,110,0.7)" : "rgba(248,81,73,0.5)";
  });

  const ctx = document.getElementById("batch-chart").getContext("2d");
  if (batchChart) batchChart.destroy();
  batchChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: binLabels,
      datasets: [{
        label: "# Molecules",
        data: histogram,
        backgroundColor: binColors,
        borderRadius: 4,
        borderSkipped: false,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          title: { display: true, text: "Biodegradability Score", color: "#8B949E" },
          ticks: { color: "#8B949E", maxRotation: 45 },
          grid: { color: "#30363D" },
        },
        y: {
          title: { display: true, text: "Count", color: "#8B949E" },
          ticks: { color: "#8B949E" },
          grid: { color: "#30363D" },
          beginAtZero: true,
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: ctx => `Biodeg: ${ctx[0].label} – ${(parseFloat(ctx[0].label) + binWidth).toFixed(2)}`,
            label: ctx => ` ${ctx.raw} molecules`,
          },
        },
      },
    },
  });

  // ── Results table ─────────────────────────────────────────────────────
  const tableWrap = document.getElementById("batch-table-wrap");
  const tableSub  = document.getElementById("batch-table-sub");
  const shown     = predictions.slice(0, 50);
  const hasActual = shown.some(r => r.actual !== undefined);

  tableSub.textContent = predictions.length > 50
    ? `Showing first 50 of ${predictions.length} results`
    : `Showing all ${predictions.length} results`;

  let thead = `<tr><th>#</th><th>Biodeg. Score</th><th>Predicted</th>`;
  if (hasActual) thead += `<th>Actual</th><th>Result</th>`;
  thead += `</tr>`;

  const rows = shown.map((r, i) => {
    const cls = hasActual && r.correct !== undefined
      ? (r.correct ? "correct" : "incorrect")
      : "";
    let row = `<tr>
      <td class="mono">${r.row + 1}</td>
      <td class="mono">${r.biodegradability.toFixed(4)}</td>
      <td>${r.predicted_class === 1 ? "🟢 RB" : "🔴 NRB"}</td>`;
    if (hasActual) {
      row += `<td>${r.actual === 1 ? "RB" : "NRB"}</td>`;
      row += `<td class="${cls}">${r.correct ? "✅ Correct" : "❌ Wrong"}</td>`;
    }
    row += `</tr>`;
    return row;
  }).join("");

  tableWrap.innerHTML = `
    <table class="batch-table">
      <thead>${thead}</thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ─────────────────────────────────────────────────────────────
// QSAR PANEL
// ─────────────────────────────────────────────────────────────
function initQscarPanel() {
  const statusEl   = document.getElementById("qsar-status");
  const statusIcon = document.getElementById("qsar-status-icon");
  const statusText = document.getElementById("qsar-status-text");

  // Check QSAR model availability
  fetch("/api/metadata").then(r => r.json()).then(meta => {
    if (meta.qsar_available) {
      statusIcon.textContent = "✅";
      statusText.textContent = `QSAR model loaded (${meta.qsar_best_model}, F1=${meta.qsar_best_f1})`;
      statusEl.className = "qsar-status loaded";
    } else {
      statusIcon.textContent = "⚠️";
      statusText.textContent = "QSAR model not available. Run 'python models/train_qsar.py' to train it.";
      statusEl.className = "qsar-status missing";
    }
  }).catch(() => {
    statusIcon.textContent = "❌";
    statusText.textContent = "Could not reach API. Make sure app.py is running.";
    statusEl.className = "qsar-status missing";
  });

  // Tab switching
  document.querySelectorAll(".qsar-input-tabs .mode-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".qsar-input-tabs .mode-tab").forEach(t => t.classList.remove("active"));
      document.querySelectorAll(".qsar-mode").forEach(p => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById("qsar-mode-" + tab.dataset.qmode).classList.add("active");
    });
  });

  // CSV upload
  const dropZone  = document.getElementById("qsar-drop-zone");
  const fileInput = document.getElementById("qsar-file-input");
  const fileInfo  = document.getElementById("qsar-file-info");
  const fileName  = document.getElementById("qsar-file-name");
  const fileSize  = document.getElementById("qsar-file-size");
  const clearBtn  = document.getElementById("qsar-clear-btn");
  const csvBtn    = document.getElementById("btn-qsar-predict-csv");
  let qsarFile = null;

  function fmtSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function setQsarFile(file) {
    qsarFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = fmtSize(file.size);
    fileInfo.classList.remove("hidden");
    csvBtn.disabled = false;
  }

  function clearQsarFile() {
    qsarFile = null;
    fileInput.value = "";
    fileInfo.classList.add("hidden");
    csvBtn.disabled = true;
  }

  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) setQsarFile(fileInput.files[0]);
  });
  dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) setQsarFile(e.dataTransfer.files[0]);
  });
  clearBtn.addEventListener("click", e => { e.stopPropagation(); clearQsarFile(); });

  csvBtn.addEventListener("click", async () => {
    if (!qsarFile) return;
    const formData = new FormData();
    formData.append("file", qsarFile);
    formData.append("separator", ";");
    showLoading(true, "Running QSAR batch predictions…");
    try {
      const res = await fetch("/api/predict/qsar", { method: "POST", body: formData });
      const data = await res.json();
      if (data.error) { alert("Error: " + data.error); return; }
      renderQsarBatchResults(data);
    } catch (e) {
      alert("Could not reach API.");
    } finally {
      showLoading(false);
    }
  });

  // Manual paste
  const manualBtn = document.getElementById("btn-qsar-predict-manual");
  const textarea  = document.getElementById("qsar-descriptors-input");

  document.getElementById("qsar-example-btn").addEventListener("click", () => {
    textarea.value = "3.919, 2.6909, 0, 0, 0, 0, 0, 31.4, 2, 0, 0, 0, 3.106, 2.55, 9.002, 0, 0.96, 1.142, 0, 0, 0, 1.201, 0, 0, 0, 0, 1.932, 0.011, 0, 0, 4.489, 0, 0, 0, 0, 2.949, 1.591, 0, 7.253, 0, 0";
  });

  manualBtn.addEventListener("click", async () => {
    const raw = textarea.value.trim();
    if (!raw) { alert("Paste 41 comma-separated values."); return; }
    const nums = raw.split(/[,\s]+/).filter(s => s !== "").map(Number);
    if (nums.length < 10) { alert("Need at least 10 descriptor values."); return; }
    showLoading(true, "Predicting…");
    try {
      const res = await fetch("/api/predict/qsar", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ descriptors: nums }),
      });
      const data = await res.json();
      if (data.error) { alert("Error: " + data.error); return; }
      renderQsarSingleResult(data);
    } catch (e) {
      alert("Could not reach API.");
    } finally {
      showLoading(false);
    }
  });
}

function renderQsarSingleResult(data) {
  document.getElementById("qsar-results").classList.remove("hidden");
  document.getElementById("qsar-single-result").style.display = "flex";
  document.getElementById("qsar-batch-summary").classList.add("hidden");
  document.getElementById("qsar-batch-table-wrap").classList.add("hidden");

  const isRB = data.prediction === "RB";
  document.getElementById("qsar-result-icon").textContent = isRB ? "🟢" : "🔴";
  const labelEl = document.getElementById("qsar-result-label");
  labelEl.textContent = isRB ? "RB — Readily Biodegradable" : "NRB — Not Readily Biodegradable";
  labelEl.className = "qsar-result-label " + (isRB ? "rb" : "nrb");
  document.getElementById("qsar-result-prob").textContent = `Probability: ${data.probability.toFixed(4)}`;

  // SHAP explanations
  const fiContainer = document.getElementById("qsar-feature-importance");
  if (data.shap) {
    fiContainer.classList.remove("hidden");
    renderQsarFeatureImportance("qsar-fi-positive", data.shap.top_positive, "positive");
    renderQsarFeatureImportance("qsar-fi-negative", data.shap.top_negative, "negative");
  } else {
    fiContainer.classList.add("hidden");
  }
}

function renderQsarFeatureImportance(containerId, features, cls) {
  const el = document.getElementById(containerId);
  if (!features || features.length === 0) {
    el.innerHTML = '<div class="qsar-fi-item" style="color:var(--text-dim)">None</div>';
    return;
  }
  el.innerHTML = features.map(f => `
    <div class="qsar-fi-item">
      <span class="qsar-fi-name" title="${f.name}: ${f.interpretation || ''}">${f.name}</span>
      <span class="qsar-fi-impact ${cls}">${f.impact > 0 ? '+' : ''}${f.impact.toFixed(4)}</span>
    </div>
  `).join("");
}

function renderQsarBatchResults(data) {
  document.getElementById("qsar-results").classList.remove("hidden");
  document.getElementById("qsar-single-result").style.display = "none";
  document.getElementById("qsar-batch-summary").classList.remove("hidden");
  document.getElementById("qsar-batch-table-wrap").classList.remove("hidden");

  document.getElementById("qsar-total").textContent = data.total;
  document.getElementById("qsar-rb-count").textContent = data.rb_count;
  document.getElementById("qsar-nrb-count").textContent = data.nrb_count;

  const rows = data.results.map((r, i) => {
    const cls = r.prediction === "RB" ? "correct" : "incorrect";
    return `<tr>
      <td class="mono">${i + 1}</td>
      <td class="mono">${r.probability.toFixed(4)}</td>
      <td class="${cls}">${r.prediction === "RB" ? "🟢 RB" : "🔴 NRB"}</td>
    </tr>`;
  }).join("");

  document.getElementById("qsar-batch-table-wrap").innerHTML = `
    <table class="batch-table">
      <thead><tr><th>#</th><th>Probability</th><th>Prediction</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}
