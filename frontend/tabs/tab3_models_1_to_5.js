/**
 * Tab 3 Sub-Module A: Renderers for AI/ML Models 1 through 5
 *   M01: CAPM & 8-Sector Regularized Factor Regression (OLS vs. Ridge L2 vs. Lasso L1)
 *   M02: KNN Behavioral Peer & Alternative Finder (+ ISIN Stock Overlap)
 *   M03: Embargoed Platt-Calibrated XGBoost + Exact TreeSHAP Drawdown Classifier
 *   M04: Embargoed Random Forest Quarterly Alpha Regressor + Permutation XAI
 *   M05: Unsupervised PCA + K-Means Fund Archetype Clustering
 */

import {
  apiGet,
  darkPlotLayout,
  fmtNum,
  fmtSigned,
  PLOT_CONFIG,
  renderGraphSummary,
  renderRationaleCards,
  renderTable,
  renderTableSummary,
  tierBadge,
} from "/static/ui_helpers.js";

// =============================================================================
// MODEL 1: CAPM Alpha/Beta & 8-Sector OLS vs. Ridge vs. Lasso
// =============================================================================
export async function renderModel01(stage, schemeCode) {
  stage.innerHTML = `<div class="loader">Running Model 1: CAPM &amp; 8-Sector Regularized Regression (80/20 Walk-Forward)…</div>`;
  const [res, uni] = await Promise.all([
    apiGet(`/api/models/m01/capm-factor/${schemeCode}`),
    apiGet(`/api/models/m01/capm-universe?equity_type=Diversified`),
  ]);

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 1: CAPM Alpha/Beta &amp; 8-Sector Style Attribution (OLS vs. Ridge L2 vs. Lasso L1)</h2>
      <span class="section-tag">model01_capm_ridge_beta.py · 80/20 Walk-Forward</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Focus Scheme</div><div class="kpi-value" style="font-size:1.0rem">${res.scheme_name}</div><div class="kpi-sub">${res.amc} · ${res.tier}</div></div>
      <div class="kpi-card"><div class="kpi-label">CAPM Market Beta (β)</div><div class="kpi-value cyan">${res.capm.market_beta}</div><div class="kpi-sub">CAPM R² vs Nifty 50: ${res.capm.capm_r2}</div></div>
      <div class="kpi-card"><div class="kpi-label">Annualized Jensen's Alpha</div><div class="kpi-value ${res.capm.jensen_alpha_ann_pct >= 0 ? "pos" : "neg"}">${res.capm.jensen_alpha_ann_pct >= 0 ? "+" : ""}${res.capm.jensen_alpha_ann_pct}%</div><div class="kpi-sub">Over ${res.capm.rf_annual_pct}% RBI 91D T-Bill</div></div>
      <div class="kpi-card"><div class="kpi-label">Best OOS Sector R²</div><div class="kpi-value pos">${res.eval_table[0].OOS_R2}</div><div class="kpi-sub">${res.eval_table[0].Model} (${res.test_days}d OOS)</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>🎯 Unseen OOS Parity Scatter (Actual vs. Ridge Predicted Daily Return %)</span></div>
        <div id="m01-parity" class="plot-box"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>🏭 8-Sector Behavioral Factor Betas (OLS vs. Ridge L2 vs. Lasso L1)</span></div>
        <div id="m01-betas" class="plot-box"></div>
        ${renderGraphSummary("Comparing OLS, Ridge (L2), and Lasso (L1) sector betas exposes true behavioral sector exposure directly from daily NAVs while diagnosing NSE multicollinearity via VIF.")}
      </div>
    </div>

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Out-of-Sample Model Benchmark (${res.test_range}) &amp; VIF Multicollinearity Table</h3>
    <div class="grid-2" style="margin-bottom:14px;">
      <div>${renderTable([
        { key: "Model", label: "Model" },
        { key: "Optimal_Lambda", label: "λ", num: true, render: (v) => fmtNum(v, 4) },
        { key: "Train_R2", label: "Train R²", num: true, render: (v) => fmtNum(v, 4) },
        { key: "OOS_R2", label: "OOS R²", num: true, render: (v) => fmtNum(v, 4) },
        { key: "OOS_MAE_Pct", label: "OOS MAE%", num: true, render: (v) => fmtNum(v, 4) },
        { key: "OOS_RMSE_Pct", label: "OOS RMSE%", num: true, render: (v) => fmtNum(v, 4) },
      ], res.eval_table)}</div>
      <div>${renderTable([
        { key: "NSE_Sector", label: "NSE Sector" },
        { key: "VIF_Multicollinearity", label: "VIF", num: true, render: (v) => fmtNum(v, 2) },
        { key: "OLS_Beta", label: "OLS β", num: true, render: (v) => fmtNum(v, 3) },
        { key: "Ridge_L2_Beta", label: "Ridge β", num: true, render: (v) => fmtNum(v, 3) },
        { key: "Lasso_L1_Beta", label: "Lasso β", num: true, render: (v) => fmtNum(v, 3) },
      ], res.factors_table)}</div>
    </div>
    ${renderTableSummary(res.notes.table_summary)}

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin:14px 0 8px;">Universe-Wide CAPM Jensen's Alpha &amp; Dominant Sector Driver (63 Diversified Funds)</h3>
    ${renderTable([
      { key: "AMC", label: "AMC" },
      { key: "Tier", label: "Tier", render: tierBadge },
      { key: "SchemeName", label: "Scheme Name" },
      { key: "CAPM_Beta", label: "Beta", num: true, render: (v) => fmtNum(v, 2) },
      { key: "Jensen_Alpha_AnnPct", label: "Jensen α%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Ridge_OOS_R2", label: "Ridge OOS R²", num: true, render: (v) => fmtNum(v, 3) },
      { key: "Dominant_Sector", label: "Top Sector Driver" },
      { key: "Dominant_Sector_Beta", label: "Top β", num: true, render: (v) => fmtNum(v, 3) },
    ], uni.rows, 20)}
    ${renderTableSummary(uni.notes.table_summary)}
    ${renderRationaleCards(res.notes)}
  `;

  const acts = res.parity_df.map((d) => d.Actual_Ret_Pct);
  const preds = res.parity_df.map((d) => d.Ridge_Pred_Pct);
  const lo = Math.min(...acts, ...preds);
  const hi = Math.max(...acts, ...preds);
  Plotly.newPlot("m01-parity", [
    { type: "scatter", mode: "markers", name: "Unseen OOS Days", x: acts, y: preds, text: res.parity_df.map((d) => d.Date), marker: { color: "#38bdf8", size: 6, opacity: 0.72 }, hovertemplate: "%{text}<br>Actual: %{x:+.2f}%<br>Predicted: %{y:+.2f}%<extra></extra>" },
    { type: "scatter", mode: "lines", name: "45° Perfect Fit", x: [lo, hi], y: [lo, hi], line: { color: "#f43f5e", dash: "dash", width: 1.5 } },
  ], darkPlotLayout({ xaxis: { title: "Actual Daily Return (%)", gridcolor: "rgba(51,72,110,0.35)" }, yaxis: { title: "Ridge Predicted Return (%)", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "closest" }), PLOT_CONFIG);

  const secs = res.factors_table.map((r) => r.NSE_Sector.replace("Nifty ", ""));
  Plotly.newPlot("m01-betas", [
    { type: "bar", name: "OLS", x: secs, y: res.factors_table.map((r) => r.OLS_Beta), marker: { color: "#64748b" } },
    { type: "bar", name: "Ridge (L2)", x: secs, y: res.factors_table.map((r) => r.Ridge_L2_Beta), marker: { color: "#38bdf8" } },
    { type: "bar", name: "Lasso (L1)", x: secs, y: res.factors_table.map((r) => r.Lasso_L1_Beta), marker: { color: "#10b981" } },
  ], darkPlotLayout({ barmode: "group", yaxis: { title: "Factor Beta (β)", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "x" }), PLOT_CONFIG);
}

// =============================================================================
// MODEL 2: KNN Behavioral Peer & Alternative Finder (+ ISIN Stock Overlap)
// =============================================================================
export async function renderModel02(stage, schemeCode, metric = "euclidean", excludeSameAmc = false) {
  stage.innerHTML = `<div class="loader">Running Model 2: Standardized KNN Behavioral Peer &amp; ISIN Overlap Discovery…</div>`;
  const [res, bench] = await Promise.all([
    apiGet(`/api/models/m02/knn-peers/${schemeCode}?k=6&metric=${metric}&equity_type=Diversified&exclude_same_amc=${excludeSameAmc}`),
    apiGet(`/api/models/m02/knn-benchmark?equity_type=Diversified`),
  ]);

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 2: KNN Behavioral Peer &amp; Alternative Finder (+ ISIN Overlap Verification)</h2>
      <span class="section-tag">model02_knn_peer_finder.py · StandardScaler + Metric Learning</span>
    </div>
    <div class="control-bar" style="background:var(--bg-input);margin-bottom:14px;">
      <div class="field">
        <label>Distance Metric</label>
        <select id="m02-metric">
          <option value="euclidean" ${metric === "euclidean" ? "selected" : ""}>Euclidean (L2 Magnitude)</option>
          <option value="cosine" ${metric === "cosine" ? "selected" : ""}>Cosine (Directional DNA)</option>
        </select>
      </div>
      <div class="field">
        <label>AMC Scope</label>
        <select id="m02-scope">
          <option value="false" ${!excludeSameAmc ? "selected" : ""}>All 10 AMCs (Detect Same-AMC Clones)</option>
          <option value="true" ${excludeSameAmc ? "selected" : ""}>External AMCs Only (Cross-AMC Substitutes)</option>
        </select>
      </div>
      <button class="btn" id="m02-rerun">Update KNN Peers</button>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>🎯 Behavioral Similarity vs. SEBI ISIN Stock Overlap Quadrant</span></div>
        <div id="m02-quad" class="plot-box"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>⚖️ Leave-One-Out KNN Sensitivity Benchmark (Euclidean vs. Cosine)</span></div>
        ${renderTable([
          { key: "Distance_Metric", label: "Metric" },
          { key: "K_Neighbors", label: "K", num: true },
          { key: "Avg_Similarity_Pct", label: "Avg Sim%", num: true, render: (v) => fmtNum(v, 1, "%") },
          { key: "Same_SEBI_Category_Pct", label: "Same Cat%", num: true, render: (v) => fmtNum(v, 1, "%") },
          { key: "Cross_Category_Discovery_Pct", label: "Cross-Cat%", num: true, render: (v) => `<strong style="color:#38bdf8">${fmtNum(v, 1, "%")}</strong>` },
          { key: "Cross_AMC_Peers_Pct", label: "Cross-AMC%", num: true, render: (v) => fmtNum(v, 1, "%") },
        ], bench.benchmark)}
        ${renderTableSummary(bench.notes.table_summary)}
      </div>
    </div>

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Top Behavioral Peers for ${res.target.SchemeName} (${res.target.AMC} · ${res.target.SEBICategory})</h3>
    ${renderTable([
      { key: "Rank", label: "#", num: true },
      { key: "AMC", label: "AMC" },
      { key: "SchemeName", label: "Peer Scheme" },
      { key: "SEBICategory", label: "Category" },
      { key: "SameCategory", label: "Cat Match" },
      { key: "Behavioral_Sim_Pct", label: "KNN Sim%", num: true, render: (v) => `<strong style="color:#38bdf8">${fmtNum(v, 1, "%")}</strong>` },
      { key: "ISIN_Overlap_Pct", label: "ISIN Overlap%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "Sortino_Ratio", label: "Sortino", num: true, render: (v) => fmtNum(v, 2) },
      {
        key: "Watchdog_Verdict",
        label: "Watchdog Verdict",
        render: (v) => {
          const cls = v.includes("Clone") ? "alert" : v.includes("Smart") ? "peer" : "warn";
          return `<span class="badge ${cls}">${v}</span>`;
        },
      },
    ], res.peers_df)}
    ${renderTableSummary(res.notes.table_summary)}
    ${renderRationaleCards(res.notes)}
  `;

  const bridged = res.peers_df.filter((p) => p.ISIN_Overlap_Pct !== null);
  Plotly.newPlot("m02-quad", [{
    type: "scatter",
    mode: "markers+text",
    x: bridged.map((p) => p.ISIN_Overlap_Pct),
    y: bridged.map((p) => p.Behavioral_Sim_Pct),
    text: bridged.map((p) => p.SchemeName.slice(0, 22)),
    textposition: "top center",
    textfont: { size: 10, color: "#e6edf7" },
    marker: {
      size: 13,
      color: bridged.map((p) => (p.ISIN_Overlap_Pct >= 50 ? "#f43f5e" : p.ISIN_Overlap_Pct < 25 ? "#10b981" : "#f59e0b")),
      line: { color: "#0b101b", width: 1.5 },
    },
    hovertemplate: "<b>%{text}</b><br>ISIN Overlap: %{x:.1f}%<br>KNN Similarity: %{y:.1f}%<extra></extra>",
  }], darkPlotLayout({
    xaxis: { title: "SEBI ISIN Weighted Stock Overlap (%) — Lower = Better Diversifier", range: [-5, 105], gridcolor: "rgba(51,72,110,0.35)" },
    yaxis: { title: "KNN Behavioral Similarity (%)", gridcolor: "rgba(51,72,110,0.35)" },
    hovermode: "closest",
    shapes: [
      { type: "line", x0: 25, x1: 25, y0: 0, y1: 1, yref: "paper", line: { color: "#10b981", dash: "dot", width: 1.5 } },
      { type: "line", x0: 50, x1: 50, y0: 0, y1: 1, yref: "paper", line: { color: "#f43f5e", dash: "dash", width: 1.5 } },
    ],
  }), PLOT_CONFIG);

  stage.querySelector("#m02-rerun").addEventListener("click", () => {
    renderModel02(stage, schemeCode, stage.querySelector("#m02-metric").value, stage.querySelector("#m02-scope").value === "true");
  });
}

// =============================================================================
// MODEL 3: Embargoed Platt-Calibrated XGBoost + Exact TreeSHAP Drawdown Risk
// =============================================================================
export async function renderModel03(stage, schemeCode) {
  stage.innerHTML = `<div class="loader">Running Model 3: Embargoed Calibrated XGBoost + Native TreeSHAP (20D Drawdown Classifier)…</div>`;
  const [res, uni] = await Promise.all([
    apiGet(`/api/models/m03/drawdown-scheme/${schemeCode}`),
    apiGet(`/api/models/m03/drawdown-radar?equity_type=Diversified`),
  ]);

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 3: Embargoed Platt-Calibrated XGBoost + Exact TreeSHAP Drawdown Classifier</h2>
      <span class="section-tag">model03_xgb_drawdown_classifier.py · 20-Day Purged Embargo</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Live 20D ≥4% Dip Prob (${res.latest_date})</div><div class="kpi-value ${res.live_risk_prob_pct >= 40 ? "neg" : res.live_risk_prob_pct >= 22 ? "warn" : "pos"}">${res.live_risk_prob_pct}%</div><div class="kpi-sub">${res.live_risk_band}</div></div>
      <div class="kpi-card"><div class="kpi-label">OOS Historical Event Base Rate</div><div class="kpi-value">${res.oos_base_rate_pct}%</div><div class="kpi-sub">${res.splits.test_days} unseen OOS days</div></div>
      <div class="kpi-card"><div class="kpi-label">Best Single-Fund Brier Score</div><div class="kpi-value cyan">${res.eval_table[0].Brier_Score}</div><div class="kpi-sub">${res.eval_table[0].Model}</div></div>
      <div class="kpi-card"><div class="kpi-label">Best Pooled Panel ROC-AUC</div><div class="kpi-value pos">${uni.panel_eval[0].ROC_AUC}</div><div class="kpi-sub">${uni.panel_eval[0].Model}</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>🔎 Exact TreeSHAP Local Drivers Today (${res.latest_date})</span></div>
        <div id="m03-shap-local" class="plot-box"></div>
        ${renderGraphSummary(`Positive red bars push ${res.scheme_name}'s 20-day crash log-odds upward today; negative green bars reduce crash risk.`)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>📉 Unseen OOS Risk Probability Timeline vs. Actual ≥4% Drawdowns</span></div>
        <div id="m03-timeline" class="plot-box"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:14px;">
      <div>
        <h3 style="font-size:0.88rem;color:var(--text-secondary);margin-bottom:6px;">Single-Fund OOS Benchmark (${res.scheme_name})</h3>
        ${renderTable([
          { key: "Model", label: "Classifier" },
          { key: "ROC_AUC", label: "ROC-AUC", num: true, render: (v) => fmtNum(v, 4) },
          { key: "PR_AUC", label: "PR-AUC", num: true, render: (v) => fmtNum(v, 4) },
          { key: "Brier_Score", label: "Brier Loss", num: true, render: (v) => fmtNum(v, 4) },
          { key: "Log_Loss", label: "Log Loss", num: true, render: (v) => fmtNum(v, 4) },
        ], res.eval_table)}
      </div>
      <div>
        <h3 style="font-size:0.88rem;color:var(--text-secondary);margin-bottom:6px;">Pooled 76K-Row Embargoed Panel Benchmark (Honest Linear vs. Tree Audit)</h3>
        ${renderTable([
          { key: "Model", label: "Pooled Classifier" },
          { key: "ROC_AUC", label: "ROC-AUC", num: true, render: (v) => fmtNum(v, 4) },
          { key: "PR_AUC", label: "PR-AUC", num: true, render: (v) => fmtNum(v, 4) },
          { key: "Brier_Score", label: "Brier Loss", num: true, render: (v) => fmtNum(v, 4) },
          { key: "Log_Loss", label: "Log Loss", num: true, render: (v) => fmtNum(v, 4) },
        ], uni.panel_eval)}
      </div>
    </div>
    ${renderTableSummary(uni.notes.table_summary)}

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin:14px 0 8px;">Live 63-Fund 20-Day Drawdown Risk Watchlist (Pooled Platt-Calibrated + Top TreeSHAP Driver)</h3>
    ${renderTable([
      { key: "AMC", label: "AMC" },
      { key: "Tier", label: "Tier", render: tierBadge },
      { key: "SchemeName", label: "Scheme Name" },
      { key: "RollVol_20D_Pct", label: "20D Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "Mom_20D_Pct", label: "20D Mom%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Drawdown_Risk_20D_Pct", label: "20D Risk%", num: true, render: (v) => `<strong>${fmtNum(v, 1, "%")}</strong>` },
      { key: "Risk_Band", label: "Risk Band", render: (v) => `<span class="badge ${v.startsWith("HIGH") ? "alert" : v.startsWith("ELEVATED") ? "warn" : "peer"}">${v}</span>` },
      { key: "Top_SHAP_Driver", label: "Top Live TreeSHAP Driver" },
    ], uni.radar, 25)}
    ${renderRationaleCards(res.notes)}
  `;

  const topLoc = res.local_shap_today.slice(0, 8).reverse();
  Plotly.newPlot("m03-shap-local", [{
    type: "bar",
    orientation: "h",
    y: topLoc.map((r) => `${r.Feature} (${r.Current_Value})`),
    x: topLoc.map((r) => r.SHAP_LogOdds_Impact),
    marker: { color: topLoc.map((r) => (r.SHAP_LogOdds_Impact >= 0 ? "#f43f5e" : "#10b981")) },
    hovertemplate: "%{y}<br>SHAP Log-Odds Impact: %{x:+.4f}<extra></extra>",
  }], darkPlotLayout({ margin: { l: 210, r: 22, t: 16, b: 40 }, xaxis: { title: "TreeSHAP Log-Odds Contribution", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "closest" }), PLOT_CONFIG);

  const events = res.oos_timeline.filter((d) => d.Actual_Drawdown_Event === 1);
  Plotly.newPlot("m03-timeline", [
    { x: res.oos_timeline.map((d) => d.Date), y: res.oos_timeline.map((d) => d.Calibrated_Risk_Prob_Pct), name: "Platt-Calibrated XGB Prob (%)", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 2 } },
    { x: res.oos_timeline.map((d) => d.Date), y: res.oos_timeline.map((d) => d.LogReg_Prob_Pct), name: "Logistic Baseline (%)", type: "scatter", mode: "lines", line: { color: "#94a3b8", width: 1.3, dash: "dot" } },
    { x: events.map((d) => d.Date), y: events.map((d) => d.Calibrated_Risk_Prob_Pct), name: "Actual ≥4% Drawdown Occurred", type: "scatter", mode: "markers", marker: { color: "#f43f5e", size: 6, symbol: "x" } },
  ], darkPlotLayout({ yaxis: { title: "Predicted 20D Crash Prob (%)", range: [0, 100], gridcolor: "rgba(51,72,110,0.35)" } }), PLOT_CONFIG);
}

// =============================================================================
// MODEL 4: Embargoed Random Forest Quarterly Alpha Regressor + Permutation XAI
// =============================================================================
export async function renderModel04(stage, schemeCode) {
  stage.innerHTML = `<div class="loader">Running Model 4: Embargoed Random Forest Alpha Panel (60-Trading-Day Purged Gap + OOS Permutation XAI)…</div>`;
  const res = await apiGet(`/api/models/m04/rf-alpha?equity_type=Diversified&focus_scheme_code=${schemeCode}`);
  const fl = res.focus_live;

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 4: Embargoed Random Forest Quarterly Alpha Regressor &amp; Permutation XAI</h2>
      <span class="section-tag">model04_random_forest_alpha.py · 60-Day Embargo · Honest Regime Audit</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Focus Fund Live 60D Alpha Signal</div><div class="kpi-value cyan">${fl.Pred_Fwd60D_Alpha_Pct >= 0 ? "+" : ""}${fl.Pred_Fwd60D_Alpha_Pct}%</div><div class="kpi-sub">${fl.SchemeName} (${fl.Alpha_Outlook})</div></div>
      <div class="kpi-card"><div class="kpi-label">150-Tree Bagging Band (P10 – P90)</div><div class="kpi-value">${fl.Tree_P10_Floor_Pct}% to +${fl.Tree_P90_Ceiling_Pct}%</div><div class="kpi-sub">Tree Disagreement Std: ${fl.Tree_Uncertainty_Std}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Unseen OOS Winner (RMSE)</div><div class="kpi-value warn" style="font-size:1.0rem">${res.eval_table[0].Model}</div><div class="kpi-sub">RMSE: ${res.eval_table[0].OOS_RMSE_Pct}% (${res.splits.test_rows.toLocaleString()} OOS rows)</div></div>
      <div class="kpi-card"><div class="kpi-label">Top Generalizing XAI Driver</div><div class="kpi-value pos" style="font-size:1.05rem">${res.xai_table[0].Feature}</div><div class="kpi-sub">OOS Perm Impact: +${res.xai_table[0].OOS_Permutation_RMSE_Impact}</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>🔎 Honest XAI: Out-of-Sample Permutation Impact (vs. Overfit In-Sample MDI)</span></div>
        <div id="m04-xai" class="plot-box"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>🌲 Top 12 Funds: Expected 60D Active Alpha with 150-Tree P10–P90 Bands</span></div>
        <div id="m04-bands" class="plot-box"></div>
        ${renderGraphSummary("Error bars show disagreement across all 150 bagged trees (P10 floor to P90 ceiling) — wider bars indicate lower statistical confidence.")}
      </div>
    </div>

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Honest OOS Regression &amp; Quant Rank-IC Benchmark (Train ≤ ${res.splits.train_end} | OOS ≥ ${res.splits.test_start})</h3>
    ${renderTable([
      { key: "Model", label: "Model" },
      { key: "OOS_MAE_Pct", label: "OOS MAE%", num: true, render: (v) => fmtNum(v, 3) },
      { key: "OOS_RMSE_Pct", label: "OOS RMSE%", num: true, render: (v) => fmtNum(v, 3) },
      { key: "Directional_HitRate_Pct", label: "Hit Rate%", num: true, render: (v) => fmtNum(v, 1, "%") },
      { key: "Spearman_Rank_IC", label: "Spearman Rank IC", num: true, render: (v) => fmtSigned(v, 4, "") },
    ], res.eval_table)}
    ${renderTableSummary("Honest Quant Discovery: On unseen 2025–2026 mean-reverting markets, the Zero-Alpha Naive Baseline beat both RF and Ridge on RMSE—proving quarterly return timing is noisy and why our Watchdog prioritizes risk, overlap, and volatility control.")}

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin:14px 0 8px;">Live 60-Day Relative Alpha Watchlist (with 150-Tree Uncertainty Intervals)</h3>
    ${renderTable([
      { key: "AMC", label: "AMC" },
      { key: "Tier", label: "Tier", render: tierBadge },
      { key: "SchemeName", label: "Scheme Name" },
      { key: "Trailing_60D_Alpha_Pct", label: "Trail 60D α%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Pred_Fwd60D_Alpha_Pct", label: "Pred Fwd 60D α%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Tree_P10_Floor_Pct", label: "P10 Floor%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Tree_P90_Ceiling_Pct", label: "P90 Ceiling%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Alpha_Outlook", label: "Outlook" },
    ], res.watchlist_df, 20)}
    ${renderTableSummary(res.notes.table_summary)}
    ${renderRationaleCards(res.notes)}
  `;

  const xai = [...res.xai_table].reverse();
  Plotly.newPlot("m04-xai", [{
    type: "bar",
    orientation: "h",
    y: xai.map((r) => r.Feature),
    x: xai.map((r) => r.OOS_Permutation_RMSE_Impact),
    marker: { color: xai.map((r) => (r.OOS_Permutation_RMSE_Impact > 0 ? "#10b981" : "#f43f5e")) },
    hovertemplate: "%{y}<br>OOS Permutation RMSE Impact: %{x:+.4f}<extra></extra>",
  }], darkPlotLayout({ margin: { l: 175, r: 22, t: 16, b: 40 }, xaxis: { title: "OOS Permutation Importance (>0 Helps Generalization)", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "closest" }), PLOT_CONFIG);

  const top12 = res.watchlist_df.slice(0, 12).reverse();
  Plotly.newPlot("m04-bands", [{
    type: "scatter",
    mode: "markers",
    y: top12.map((r) => r.SchemeName.slice(0, 28)),
    x: top12.map((r) => r.Pred_Fwd60D_Alpha_Pct),
    error_x: {
      type: "data",
      symmetric: false,
      array: top12.map((r) => Math.max(0, r.Tree_P90_Ceiling_Pct - r.Pred_Fwd60D_Alpha_Pct)),
      arrayminus: top12.map((r) => Math.max(0, r.Pred_Fwd60D_Alpha_Pct - r.Tree_P10_Floor_Pct)),
      color: "#94a3b8",
      thickness: 1.5,
    },
    marker: { color: "#38bdf8", size: 9 },
    hovertemplate: "%{y}<br>Mean Forecast: %{x:+.2f}%<extra></extra>",
  }], darkPlotLayout({ margin: { l: 195, r: 24, t: 16, b: 40 }, xaxis: { title: "Expected Forward 60D Active Alpha vs. Nifty 50 (%)", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "closest" }), PLOT_CONFIG);
}

// =============================================================================
// MODEL 5: Unsupervised PCA + K-Means Fund Archetype Clustering
// =============================================================================
export async function renderModel05(stage, nClusters = "") {
  stage.innerHTML = `<div class="loader">Running Model 5: Unsupervised PCA + K-Means Behavioral Fund Archetypes…</div>`;
  const q = nClusters ? `&n_clusters=${nClusters}` : "";
  const res = await apiGet(`/api/models/m05/pca-kmeans?equity_type=Diversified${q}`);

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 5: Unsupervised PCA Dimensionality Reduction &amp; K-Means Fund Archetypes</h2>
      <span class="section-tag">model05_pca_kmeans_archetypes.py · 10-Feature Standardized Space</span>
    </div>
    <div class="control-bar" style="background:var(--bg-input);margin-bottom:14px;">
      <div class="field">
        <label>Cluster Count (K)</label>
        <select id="m05-k">
          <option value="" ${!nClusters ? "selected" : ""}>Auto-Optimal (Silhouette K = ${res.chosen_k})</option>
          <option value="3" ${String(nClusters) === "3" ? "selected" : ""}>K = 3 Archetypes</option>
          <option value="4" ${String(nClusters) === "4" ? "selected" : ""}>K = 4 Archetypes</option>
          <option value="5" ${String(nClusters) === "5" ? "selected" : ""}>K = 5 Archetypes</option>
        </select>
      </div>
      <button class="btn" id="m05-rerun">Re-Cluster Universe</button>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">2D PCA Variance Captured</div><div class="kpi-value cyan">${res.var_explained_2d_pct}%</div><div class="kpi-sub">3D Variance: ${res.var_explained_3d_pct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Active Clusters (K)</div><div class="kpi-value">${res.chosen_k}</div><div class="kpi-sub">Deterministic (n_init = 30)</div></div>
      <div class="kpi-card"><div class="kpi-label">Silhouette Score</div><div class="kpi-value pos">${res.silhouette_score}</div><div class="kpi-sub">Higher = Cleaner Separation</div></div>
      <div class="kpi-card"><div class="kpi-label">Davies-Bouldin Index</div><div class="kpi-value">${res.davies_bouldin}</div><div class="kpi-sub">Lower = Tighter Clusters</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>🗺️ 2D PCA Behavioral Fund Archetype Map (${res.var_explained_2d_pct}% Variance)</span></div>
        <div id="m05-pca-map" class="plot-box tall"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>📉 Quantitative K-Selection (Silhouette Score &amp; Elbow Inertia)</span></div>
        <div id="m05-k-chart" class="plot-box tall"></div>
        ${renderGraphSummary("Comparing Silhouette Score (higher = better cluster cohesion) against Elbow Inertia validates cluster geometry objectively instead of guessing K.")}
      </div>
    </div>

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Discovered Behavioral Archetype Centroids (Original Financial Units)</h3>
    ${renderTable([
      { key: "Archetype", label: "Behavioral Archetype" },
      { key: "Fund_Count", label: "Funds", num: true },
      { key: "AnnReturn_Pct", label: "Ann Ret%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "AnnVolatility_Pct", label: "Ann Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "Sortino_Ratio", label: "Sortino", num: true, render: (v) => fmtNum(v, 2) },
      { key: "DownsideCapture_Pct", label: "Down Cap%", num: true, render: (v) => fmtNum(v, 1, "%") },
      { key: "R2_vs_Nifty50", label: "R² Nifty", num: true, render: (v) => fmtNum(v, 2) },
      { key: "Cpk", label: "Six Sigma Cpk", num: true, render: (v) => fmtNum(v, 2) },
    ], res.centroids_df)}
    ${renderTableSummary(res.notes.table_summary)}
    ${renderRationaleCards(res.notes)}
  `;

  const palette = ["#10b981", "#38bdf8", "#f59e0b", "#f43f5e", "#a78bfa"];
  const archNames = [...new Set(res.assignments_df.map((r) => r.Archetype))];
  const pcaTraces = archNames.map((name, i) => {
    const sub = res.assignments_df.filter((r) => r.Archetype === name);
    return {
      type: "scatter",
      mode: "markers",
      name,
      x: sub.map((r) => r.PC1),
      y: sub.map((r) => r.PC2),
      text: sub.map((r) => `${r.SchemeName} (${r.AMC}) | Sortino: ${r.Sortino_Ratio} | R²: ${r.R2_vs_Nifty50}`),
      marker: { size: 10, color: palette[i % palette.length], opacity: 0.88, line: { color: "#0b101b", width: 1 } },
      hovertemplate: "<b>%{text}</b><br>PC1: %{x:.2f} | PC2: %{y:.2f}<extra></extra>",
    };
  });
  Plotly.newPlot("m05-pca-map", pcaTraces, darkPlotLayout({
    xaxis: { title: `PC1 (${res.scree_df[0].Explained_Variance_Pct}% var — Stability / Cpk Axis)`, gridcolor: "rgba(51,72,110,0.35)" },
    yaxis: { title: `PC2 (${res.scree_df[1].Explained_Variance_Pct}% var — Downside / Sortino Axis)`, gridcolor: "rgba(51,72,110,0.35)" },
    hovermode: "closest",
  }), PLOT_CONFIG);

  Plotly.newPlot("m05-k-chart", [
    { type: "scatter", mode: "lines+markers", name: "Silhouette Score (Left)", x: res.k_benchmark_df.map((d) => d.K_Clusters), y: res.k_benchmark_df.map((d) => d.Silhouette_Score), line: { color: "#10b981", width: 2.5 }, marker: { size: 8 } },
    { type: "scatter", mode: "lines+markers", name: "Elbow Inertia SSE (Right)", x: res.k_benchmark_df.map((d) => d.K_Clusters), y: res.k_benchmark_df.map((d) => d.Inertia_SSE), yaxis: "y2", line: { color: "#38bdf8", width: 2, dash: "dot" }, marker: { size: 7 } },
  ], darkPlotLayout({
    xaxis: { title: "Number of Clusters (K)", dtick: 1, gridcolor: "rgba(51,72,110,0.35)" },
    yaxis: { title: "Silhouette Score", gridcolor: "rgba(51,72,110,0.35)" },
    yaxis2: { title: "Inertia (SSE)", overlaying: "y", side: "right", showgrid: false, tickfont: { color: "#38bdf8" } },
  }), PLOT_CONFIG);

  stage.querySelector("#m05-rerun").addEventListener("click", () => renderModel05(stage, stage.querySelector("#m05-k").value));
}