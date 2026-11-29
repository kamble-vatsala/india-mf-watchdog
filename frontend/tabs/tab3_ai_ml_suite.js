/**
 * Tab 3: Modular 10-Model AI/ML & Quant Suite Controller
 * Strict "One Model = One View" pill bar with on-demand execution (fast & cloud-friendly).
 */

import { apiGet } from "/static/ui_helpers.js";
import { renderModel01, renderModel02, renderModel03, renderModel04, renderModel05 } from "/static/tabs/tab3_models_1_to_5.js";
import { renderModel06, renderModel07, renderModel08, renderModel09, renderModel10 } from "/static/tabs/tab3_models_6_to_10.js";

const MODEL_CATALOG = [
  { id: "m01", label: "M01 · CAPM / Ridge / Lasso" },
  { id: "m02", label: "M02 · KNN Peer Finder" },
  { id: "m03", label: "M03 · XGBoost + TreeSHAP" },
  { id: "m04", label: "M04 · Random Forest Alpha" },
  { id: "m05", label: "M05 · PCA + K-Means" },
  { id: "m06", label: "M06 · Isolation Forest" },
  { id: "m07", label: "M07 · GARCH(1,1) Vol" },
  { id: "m08", label: "M08 · Markov Regimes" },
  { id: "m09", label: "M09 · Deep MLP Neural" },
  { id: "m10", label: "M10 · Markowitz + Monte Carlo" },
];

export async function initTab3(root) {
  root.innerHTML = `
    <div class="control-bar">
      <div class="field grow">
        <label>Active Focus Scheme (Used by Single-Fund Models M01, M02, M03, M04, M06, M07 &amp; M09)</label>
        <select id="t3-scheme-select"><option>Loading Diversified schemes…</option></select>
      </div>
      <button class="btn" id="t3-run-active">Re-Run Active Model</button>
    </div>

    <div class="section-block" style="padding:14px 18px;">
      <div class="btn-group" id="t3-model-pills">
        ${MODEL_CATALOG.map((m, i) => `<button class="btn secondary ${i === 0 ? "active" : ""}" data-model="${m.id}">${m.label}</button>`).join("")}
      </div>
    </div>

    <div class="section-block" id="t3-stage">
      <div class="loader">Initializing 10-Model AI/ML Suite…</div>
    </div>
  `;

  const schSel = root.querySelector("#t3-scheme-select");
  const stage = root.querySelector("#t3-stage");
  let activeModel = "m01";

  const schData = await apiGet("/api/meta/schemes?equity_type=Diversified");
  const schemesList = schData.schemes || [];
  schSel.innerHTML = schemesList
    .map((s) => `<option value="${s.SchemeCode}">${s.AMC} — ${s.SchemeName} (${s.SEBICategory})</option>`)
    .join("");
  const q = schemesList.find((s) => s.SchemeName.toLowerCase().includes("quantum value"));
  if (q) schSel.value = String(q.SchemeCode);

  async function runActiveModel() {
    const code = Number(schSel.value);
    try {
      if (activeModel === "m01") await renderModel01(stage, code);
      else if (activeModel === "m02") await renderModel02(stage, code);
      else if (activeModel === "m03") await renderModel03(stage, code);
      else if (activeModel === "m04") await renderModel04(stage, code);
      else if (activeModel === "m05") await renderModel05(stage);
      else if (activeModel === "m06") await renderModel06(stage, code);
      else if (activeModel === "m07") await renderModel07(stage, code);
      else if (activeModel === "m08") await renderModel08(stage, 2);
      else if (activeModel === "m09") await renderModel09(stage, code);
      else if (activeModel === "m10") await renderModel10(stage, schemesList);
    } catch (err) {
      stage.innerHTML = `<div class="alert-item">Model execution error (${activeModel.toUpperCase()}): ${err.message}</div>`;
    }
  }

  root.querySelectorAll("#t3-model-pills button").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeModel = btn.dataset.model;
      root.querySelectorAll("#t3-model-pills button").forEach((b) => b.classList.toggle("active", b.dataset.model === activeModel));
      runActiveModel();
    });
  });

  root.querySelector("#t3-run-active").addEventListener("click", runActiveModel);
  schSel.addEventListener("change", () => {
    if (!["m05", "m08", "m10"].includes(activeModel)) runActiveModel();
  });

  await runActiveModel();
}