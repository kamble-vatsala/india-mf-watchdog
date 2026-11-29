/**
 * Tab 3 Sub-Module B: Renderers for AI/ML & Quant Models 6 through 10
 *   M06: Unsupervised Isolation Forest Multivariate NAV Anomaly Watchdog
 *   M07: GARCH(1,1) Conditional Volatility Clustering & Dynamic 95% VaR
 *   M08: Hamilton Markov-Switching Market Regimes & Crisis Shield Scorecard
 *   M09: Deep Learning MLP Neural Volatility Forecaster + Permutation XAI
 *   M10: Markowitz Ledoit-Wolf Efficient Frontier + 10,000-Path Block-Bootstrap Monte Carlo SIP
 */

import {
  apiGet,
  apiPost,
  darkPlotLayout,
  fmtINR,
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
// MODEL 6: Isolation Forest Multivariate NAV & Risk-Anomaly Watchdog
// =============================================================================
export async function renderModel06(stage, schemeCode) {
  stage.innerHTML = `<div class="loader">Running Model 6: Isolation Forest Multivariate Anomaly Watchdog (6 Joint Signals)…</div>`;
  const [res, uni] = await Promise.all([
    apiGet(`/api/models/m06/anomalies-scheme/${schemeCode}?contamination=0.02`),
    apiGet(`/api/models/m06/anomalies-universe?equity_type=Diversified&contamination=0.08`),
  ]);

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 6: Unsupervised Isolation Forest Multivariate NAV &amp; Decoupling Watchdog</h2>
      <span class="section-tag">model06_isolation_forest_anomalies.py · 75/25 Zero-Leakage Audit</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Live 30-Day Status</div><div class="kpi-value ${res.recent_30d_flags > 0 ? "warn" : "pos"}" style="font-size:1.0rem">${res.latest_status}</div><div class="kpi-sub">${res.scheme_name}</div></div>
      <div class="kpi-card"><div class="kpi-label">Unseen OOS Anomalies</div><div class="kpi-value cyan">${res.benchmark_df[0].OOS_Anomalies_Flagged}</div><div class="kpi-sub">Across ${res.oos_days} unseen OOS days</div></div>
      <div class="kpi-card"><div class="kpi-label">Hidden Shocks Missed by 3σ</div><div class="kpi-value neg">${res.benchmark_df[0].Hidden_Multivariate_Only}</div><div class="kpi-sub">Caught ONLY by multivariate trees</div></div>
      <div class="kpi-card"><div class="kpi-label">Universe Live 30D Outliers</div><div class="kpi-value warn">${uni.notes.outlier_funds_flagged} / ${uni.notes.total_scanned}</div><div class="kpi-sub">Cross-sectional 30D scan</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>🛰️ Unseen OOS NAV Anomaly Timeline (Isolation Forest Flags Highlighted)</span></div>
        <div id="m06-timeline" class="plot-box"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>⚖️ Multivariate Isolation Forest vs. Univariate 3σ &amp; Detected OOS Shocks</span></div>
        ${renderTable([
          { key: "Detector", label: "Detector" },
          { key: "OOS_Anomalies_Flagged", label: "Flags", num: true },
          { key: "OOS_Alert_Rate_Pct", label: "Rate%", num: true, render: (v) => fmtNum(v, 2, "%") },
          { key: "Hidden_Multivariate_Only", label: "Hidden Only", num: true, render: (v) => `<strong style="color:#f43f5e">${v}</strong>` },
        ], res.benchmark_df)}
        <div style="margin-top:10px;">${renderTable([
          { key: "DateStr", label: "Date" },
          { key: "FundRetPct", label: "Fund%", num: true, render: (v) => fmtSigned(v, 2) },
          { key: "NiftyRetPct", label: "Nifty%", num: true, render: (v) => fmtSigned(v, 2) },
          { key: "VIX_1D_Chg", label: "VIX Δ", num: true, render: (v) => fmtSigned(v, 2, "") },
          { key: "Anomaly_Severity_0_100", label: "Severity", num: true, render: (v) => fmtNum(v, 1) },
          { key: "Anomaly_Type", label: "Root Cause" },
        ], res.oos_anomalies_df, 10)}</div>
        ${renderTableSummary(res.notes.table_summary)}
      </div>
    </div>

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Cross-Sectional Live 30-Day Anomaly Radar (63 Diversified Funds)</h3>
    ${renderTable([
      { key: "AMC", label: "AMC" },
      { key: "Tier", label: "Tier", render: tierBadge },
      { key: "SchemeName", label: "Scheme Name" },
      { key: "Ret_30D_Pct", label: "30D Ret%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "ActiveAlpha_30D_Pct", label: "30D Active α%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Vol_30D_AnnPct", label: "30D Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "Live_Anomaly_Score_0_100", label: "Score / 100", num: true, render: (v) => `<strong>${fmtNum(v, 1)}</strong>` },
      { key: "Outlier_Reason", label: "Behavioral Reason" },
    ], uni.rows, 15)}
    ${renderTableSummary(uni.notes.table_summary)}
    ${renderRationaleCards(res.notes)}
  `;

  const oosOnly = res.timeline_df.filter((d) => d.Window === "Unseen OOS");
  const flags = oosOnly.filter((d) => d.Is_ISO_Anomaly);
  Plotly.newPlot("m06-timeline", [
    { x: oosOnly.map((d) => d.Date), y: oosOnly.map((d) => d.FundRetPct), name: "Daily Return (%)", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 1.5 } },
    { x: flags.map((d) => d.Date), y: flags.map((d) => d.FundRetPct), name: "Isolation Forest Anomaly", type: "scatter", mode: "markers", text: flags.map((d) => `${d.Anomaly_Type} (Severity ${d.Anomaly_Severity_0_100})`), marker: { color: "#f43f5e", size: 11, symbol: "diamond" }, hovertemplate: "%{x}<br>Ret: %{y:+.2f}%<br>%{text}<extra></extra>" },
  ], darkPlotLayout({ yaxis: { title: "Unseen OOS Daily Return (%)", gridcolor: "rgba(51,72,110,0.35)" } }), PLOT_CONFIG);
}

// =============================================================================
// MODEL 7: GARCH(1,1) Conditional Volatility Clustering & Dynamic 95% VaR
// =============================================================================
export async function renderModel07(stage, schemeCode) {
  stage.innerHTML = `<div class="loader">Running Model 7: GARCH(1,1)-Normal vs. Student-t Volatility Clustering &amp; Dynamic VaR…</div>`;
  const res = await apiGet(`/api/models/m07/garch-scheme/${schemeCode}`);
  const p = res.params;
  const ls = res.live_snapshot;

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 7: GARCH(1,1) Conditional Volatility Clustering &amp; Dynamic 95% VaR</h2>
      <span class="section-tag">model07_garch_volatility.py · ARCH-LM Verified · Student-t Fat Tails</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Engle ARCH-LM Test</div><div class="kpi-value pos">${res.arch_lm_test.lm_stat} (p=${res.arch_lm_test.p_value})</div><div class="kpi-sub">Clustering Confirmed: ${res.arch_lm_test.arch_effect_confirmed}</div></div>
      <div class="kpi-card"><div class="kpi-label">Current GARCH Ann. Vol</div><div class="kpi-value cyan">${ls.current_garch_ann_vol_pct}%</div><div class="kpi-sub">Long-Run Vol: ${ls.long_run_ann_vol_pct}% (${ls.vol_regime_ratio}x)</div></div>
      <div class="kpi-card"><div class="kpi-label">Persistence (α + β) &amp; Half-Life</div><div class="kpi-value">${p.persistence_ab}</div><div class="kpi-sub">Shock Half-Life: ${p.shock_half_life_days} trading days</div></div>
      <div class="kpi-card"><div class="kpi-label">Dynamic 95% 1-Day VaR</div><div class="kpi-value neg">${ls.dynamic_var95_1d_pct}%</div><div class="kpi-sub">Student-t df=${p.nu_df ?? "∞"} | Exceed: ${ls.dynamic_var_exceedance_pct}%</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>📉 GARCH(1,1) Conditional Volatility vs. 20D Rolling Vol (Last 2 Years)</span></div>
        <div id="m07-vol-ts" class="plot-box"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>🔭 Forward Conditional Volatility Term Structure (1D → 20D Mean Reversion)</span></div>
        <div id="m07-term" class="plot-box"></div>
        ${renderGraphSummary(`GARCH(1,1)-${res.chosen_distribution.toUpperCase()} projects volatility mean-reverting toward ${ls.long_run_ann_vol_pct}% with an expected 1-month 1σ move of ±${res.term_structure_df[res.term_structure_df.length - 1].Expected_1Sigma_Move_Pct}%.`)}
      </div>
    </div>

    <div class="grid-2" style="margin-bottom:14px;">
      <div>
        <h3 style="font-size:0.88rem;color:var(--text-secondary);margin-bottom:6px;">Zero-Leakage 80/20 OOS Volatility Forecast Benchmark (Lower QLIKE = Better)</h3>
        ${renderTable([
          { key: "Model", label: "Volatility Model" },
          { key: "OOS_QLIKE_Loss", label: "OOS QLIKE", num: true, render: (v) => `<strong style="color:#10b981">${fmtNum(v, 4)}</strong>` },
          { key: "OOS_5D_Vol_RMSE_Pct", label: "5D Vol RMSE%", num: true, render: (v) => fmtNum(v, 2, "%") },
          { key: "Train_AIC", label: "Train AIC", num: true, render: (v) => fmtNum(v, 1) },
        ], res.oos_benchmark_df)}
      </div>
      <div>
        <h3 style="font-size:0.88rem;color:var(--text-secondary);margin-bottom:6px;">Forward Volatility Term Structure (Analytical Recursive Forecast)</h3>
        ${renderTable([
          { key: "Horizon_Label", label: "Horizon" },
          { key: "Forecast_AnnVol_Pct", label: "Forecast Ann. Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
          { key: "Expected_1Sigma_Move_Pct", label: "Expected ±1σ Move%", num: true, render: (v) => fmtNum(v, 2, "%") },
        ], res.term_structure_df)}
      </div>
    </div>
    ${renderTableSummary(res.notes.table_summary)}
    ${renderRationaleCards(res.notes)}
  `;

  const recent = res.timeline_df.slice(-504);
  Plotly.newPlot("m07-vol-ts", [
    { x: recent.map((d) => d.Date), y: recent.map((d) => d.GARCH_AnnVol_Pct), name: `GARCH(1,1)-${res.chosen_distribution.toUpperCase()} Vol`, type: "scatter", line: { color: "#38bdf8", width: 2.2 } },
    { x: recent.map((d) => d.Date), y: recent.map((d) => d.Roll20D_AnnVol_Pct), name: "20D Rolling Vol", type: "scatter", line: { color: "#f59e0b", width: 1.4, dash: "dot" } },
  ], darkPlotLayout({ yaxis: { title: "Annualized Volatility (%)", gridcolor: "rgba(51,72,110,0.35)" } }), PLOT_CONFIG);

  Plotly.newPlot("m07-term", [
    { x: res.term_structure_df.map((d) => d.Horizon_Label), y: res.term_structure_df.map((d) => d.Forecast_AnnVol_Pct), name: "GARCH Forecast Vol (%)", type: "scatter", mode: "lines+markers", line: { color: "#10b981", width: 2.5 }, marker: { size: 10 } },
    { x: res.term_structure_df.map((d) => d.Horizon_Label), y: res.term_structure_df.map(() => ls.long_run_ann_vol_pct), name: "Long-Run Equilibrium Vol", type: "scatter", mode: "lines", line: { color: "#f43f5e", dash: "dash", width: 1.5 } },
  ], darkPlotLayout({ yaxis: { title: "Forecast Annualized Volatility (%)", gridcolor: "rgba(51,72,110,0.35)" } }), PLOT_CONFIG);
}

// =============================================================================
// MODEL 8: Hamilton Markov-Switching Market Regimes & Crisis Shield Scorecard
// =============================================================================
export async function renderModel08(stage, kRegimes = 2) {
  stage.innerHTML = `<div class="loader">Running Model 8: Hamilton Markov-Switching Regime EM Fit on Nifty 50 (First cold run takes ~20–40s; cached instantly thereafter)…</div>`;
  const res = await apiGet(`/api/models/m08/market-regimes?k_regimes=${kRegimes}`);

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 8: Hamilton Markov-Switching Market Regimes &amp; All-Weather Crisis Shields</h2>
      <span class="section-tag">model08_hmm_market_regimes.py · Causal Filtered vs. Smoothed Regimes</span>
    </div>
    <div class="control-bar" style="background:var(--bg-input);margin-bottom:14px;">
      <div class="field">
        <label>Markov State Count</label>
        <select id="m08-k">
          <option value="2" ${Number(kRegimes) === 2 ? "selected" : ""}>2-State (Calm Bull vs. High-Vol Stress)</option>
          <option value="3" ${Number(kRegimes) === 3 ? "selected" : ""}>3-State (Calm / Normal / Panic Crash)</option>
        </select>
      </div>
      <button class="btn" id="m08-rerun">Switch Regime Model</button>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Live Nifty 50 Regime (${res.latest_date})</div><div class="kpi-value ${res.current_stress_prob_pct >= 45 ? "neg" : "pos"}" style="font-size:1.0rem">${res.current_regime}</div><div class="kpi-sub">Causal Stress Prob: ${res.current_stress_prob_pct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Calm Bull Volatility</div><div class="kpi-value cyan">${res.regime_summary[0].Model_AnnVol_Pct}%</div><div class="kpi-sub">Expected Duration: ${res.regime_summary[0].Expected_Duration_Days}d</div></div>
      <div class="kpi-card"><div class="kpi-label">High-Vol Stress Volatility</div><div class="kpi-value neg">${res.regime_summary[res.regime_summary.length - 1].Model_AnnVol_Pct}%</div><div class="kpi-sub">Mean India VIX: ${res.regime_summary[res.regime_summary.length - 1].Mean_IndiaVIX}</div></div>
      <div class="kpi-card"><div class="kpi-label">Best Model Spec (BIC)</div><div class="kpi-value" style="font-size:0.95rem">${res.model_comparison[0].K_Regimes}-State HMM</div><div class="kpi-sub">BIC: ${res.model_comparison[0].BIC}</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>🌦️ Nifty 50 &amp; Causal Filtered Stress Probability Timeline (2019–2026)</span></div>
        <div id="m08-timeline" class="plot-box tall"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>🔄 Markov Regime Transition Matrix (%) &amp; 80/20 OOS Hamilton Filter Validation</span></div>
        <div id="m08-tm" class="plot-box" style="height:230px;"></div>
        <div style="margin-top:8px;">${renderTable([
          { key: "OOS_Predicted_Regime", label: "OOS Regime" },
          { key: "OOS_Trading_Days", label: "Days", num: true },
          { key: "Realized_AnnVol_Pct", label: "Realized Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
          { key: "External_IndiaVIX_Mean", label: "India VIX", num: true, render: (v) => fmtNum(v, 2) },
        ], res.oos_validation)}</div>
        ${renderGraphSummary("Zero-leakage 80/20 OOS Hamilton forward filter confirms predicted Stress days experience >3× higher realized volatility and sharply elevated India VIX.")}
      </div>
    </div>

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Top All-Weather Mutual Fund Crisis Shields During Nifty 50 Stress Regimes</h3>
    ${renderTable([
      { key: "AMC", label: "AMC" },
      { key: "Tier", label: "Tier", render: tierBadge },
      { key: "SchemeName", label: "Scheme Name" },
      { key: "Stress_Days_Lived", label: "Stress Days", num: true },
      { key: "Calm_AnnRet_Pct", label: "Calm AnnRet%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Stress_Alpha_Daily_Bps", label: "Stress α (bps/d)", num: true, render: (v) => fmtSigned(v, 1, "") },
      { key: "Stress_AnnVol_Pct", label: "Stress Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "Crisis_Shield_Score", label: "Shield Score", num: true, render: (v) => fmtNum(v, 2) },
    ], res.fund_regime_scorecard, 20)}
    ${renderTableSummary(res.notes.table_summary)}
    ${renderRationaleCards(res.notes)}
  `;

  Plotly.newPlot("m08-timeline", [
    { x: res.timeline.map((d) => d.Date), y: res.timeline.map((d) => d.Nifty50_Close), name: "Nifty 50 Close", type: "scatter", line: { color: "#38bdf8", width: 2 } },
    { x: res.timeline.map((d) => d.Date), y: res.timeline.map((d) => d.Filtered_Stress_Prob_Pct), name: "Causal Stress Prob (%)", yaxis: "y2", type: "scatter", fill: "tozeroy", fillcolor: "rgba(244,63,94,0.22)", line: { color: "#f43f5e", width: 1.2 } },
  ], darkPlotLayout({
    yaxis: { title: "Nifty 50 Level", gridcolor: "rgba(51,72,110,0.35)" },
    yaxis2: { title: "Stress Prob (%)", overlaying: "y", side: "right", range: [0, 100], showgrid: false, tickfont: { color: "#fb7185" } },
  }), PLOT_CONFIG);

  const hm = res.transition_matrix_heatmap;
  Plotly.newPlot("m08-tm", [{
    type: "heatmap",
    x: hm.x.map((s) => s.replace("To: ", "").slice(0, 20)),
    y: hm.y.map((s) => s.replace("From: ", "").slice(0, 20)),
    z: hm.z,
    zmin: 0, zmax: 100,
    colorscale: "Blues",
    text: hm.z.map((r) => r.map((v) => `${Number(v).toFixed(1)}%`)),
    texttemplate: "%{text}",
    hovertemplate: "%{y} → %{x}: %{z:.2f}%<extra></extra>",
  }], darkPlotLayout({ margin: { l: 135, r: 18, t: 16, b: 50 }, hovermode: "closest" }), PLOT_CONFIG);

  stage.querySelector("#m08-rerun").addEventListener("click", () => renderModel08(stage, Number(stage.querySelector("#m08-k").value)));
}

// =============================================================================
// MODEL 9: Deep Learning MLP Neural Volatility Forecaster + Permutation XAI
// =============================================================================
export async function renderModel09(stage, schemeCode) {
  stage.innerHTML = `<div class="loader">Running Model 9: Deep Learning MLP Neural Network vs. Ridge L2 &amp; Naive Persistence…</div>`;
  const res = await apiGet(`/api/models/m09/mlp-risk?equity_type=Diversified&focus_scheme_code=${schemeCode}`);
  const fl = res.focus_live;

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 9: Deep Learning MLP Neural Volatility Forecaster &amp; Bias-Variance Audit</h2>
      <span class="section-tag">model09_mlp_neural_risk.py · ${res.epochs_trained} Epochs · Permutation XAI</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Focus Fund Live 20D Forecast</div><div class="kpi-value cyan">${fl.MLP_Fwd20D_Vol_Pct}%</div><div class="kpi-sub">Current: ${fl.Current_20D_Vol_Pct}% (${fl.Vol_Direction})</div></div>
      <div class="kpi-card"><div class="kpi-label">Unseen OOS Winner (RMSE)</div><div class="kpi-value pos" style="font-size:1.0rem">${res.eval_table[0].Model}</div><div class="kpi-sub">RMSE: ${res.eval_table[0].OOS_RMSE_Pct}% | R²: ${res.eval_table[0].OOS_R2}</div></div>
      <div class="kpi-card"><div class="kpi-label">Top Systemic Risk Driver</div><div class="kpi-value warn" style="font-size:1.0rem">${res.xai_table[0].Feature}</div><div class="kpi-sub">2nd: ${res.xai_table[1].Feature}</div></div>
      <div class="kpi-card"><div class="kpi-label">Neural Convergence</div><div class="kpi-value">${res.epochs_trained} Epochs</div><div class="kpi-sub">${res.splits.test_rows.toLocaleString()} unseen OOS fund-weeks</div></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="chart-card">
        <div class="chart-title"><span>📉 Neural Network Training Loss Convergence Curve</span></div>
        <div id="m09-loss" class="plot-box"></div>
        ${renderGraphSummary(res.notes.graph_summary)}
      </div>
      <div class="chart-card">
        <div class="chart-title"><span>🔎 Explainable Deep Learning: Out-of-Sample Permutation Importance</span></div>
        <div id="m09-xai" class="plot-box"></div>
        ${renderGraphSummary("Nifty Bank 20D Vol and Nifty 50 20D Vol dominate forward mutual fund volatility — confirming our Module 5 look-through discovery that Indian equity risk transmits heavily through Banking.")}
      </div>
    </div>

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Honest OOS Volatility Forecasting Benchmark (Linear vs. Naive vs. Deep MLP)</h3>
    ${renderTable([
      { key: "Model", label: "Model" },
      { key: "OOS_MAE_Pct", label: "OOS MAE%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "OOS_RMSE_Pct", label: "OOS RMSE%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "OOS_R2", label: "OOS R²", num: true, render: (v) => fmtSigned(v, 4, "") },
      { key: "Spearman_Rank_Corr", label: "Spearman ρ", num: true, render: (v) => fmtNum(v, 4) },
    ], res.eval_table)}
    ${renderTableSummary(res.notes.table_summary)}

    <h3 style="font-size:0.9rem;color:var(--text-secondary);margin:14px 0 8px;">63-Fund Next-Month Neural Volatility Watchlist</h3>
    ${renderTable([
      { key: "AMC", label: "AMC" },
      { key: "Tier", label: "Tier", render: tierBadge },
      { key: "SchemeName", label: "Scheme Name" },
      { key: "Current_20D_Vol_Pct", label: "Curr 20D Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
      { key: "MLP_Fwd20D_Vol_Pct", label: "Forecast 20D Vol%", num: true, render: (v) => `<strong>${fmtNum(v, 2, "%")}</strong>` },
      { key: "Expected_Vol_Delta_Pct", label: "Delta%", num: true, render: (v) => fmtSigned(v, 2) },
      { key: "Vol_Direction", label: "Direction" },
    ], res.watchlist_df, 18)}
    ${renderRationaleCards(res.notes)}
  `;

  Plotly.newPlot("m09-loss", [{
    x: res.loss_curve_df.map((d) => d.Epoch),
    y: res.loss_curve_df.map((d) => d.Train_MSE_Loss),
    type: "scatter",
    mode: "lines",
    name: "Train MSE Loss",
    line: { color: "#818cf8", width: 2.4 },
  }], darkPlotLayout({ xaxis: { title: "Epoch", gridcolor: "rgba(51,72,110,0.35)" }, yaxis: { title: "Training Loss", gridcolor: "rgba(51,72,110,0.35)" } }), PLOT_CONFIG);

  const topX = res.xai_table.slice(0, 8).reverse();
  Plotly.newPlot("m09-xai", [{
    type: "bar",
    orientation: "h",
    y: topX.map((r) => r.Feature),
    x: topX.map((r) => r.OOS_Permutation_RMSE_Impact),
    marker: { color: topX.map((r) => (r.OOS_Permutation_RMSE_Impact >= 0 ? "#38bdf8" : "#64748b")) },
  }], darkPlotLayout({ margin: { l: 175, r: 22, t: 16, b: 40 }, xaxis: { title: "OOS Permutation RMSE Impact", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "closest" }), PLOT_CONFIG);
}

// =============================================================================
// MODEL 10: Markowitz Ledoit-Wolf Efficient Frontier + 10K-Path Monte Carlo SIP
// =============================================================================
export async function renderModel10(stage, schemesList) {
  const opts = schemesList
    .map((s) => `<option value="${s.SchemeCode}">${s.AMC} — ${s.SchemeName}</option>`)
    .join("");

  stage.innerHTML = `
    <div class="section-header">
      <h2>Model 10: Markowitz Ledoit-Wolf Efficient Frontier &amp; 10,000-Path Block-Bootstrap Monte Carlo SIP</h2>
      <span class="section-tag">model10_markowitz_monte_carlo.py · 70/30 OOS Backtest · 5-Day Block Bootstrap</span>
    </div>
    <div class="control-bar" style="background:var(--bg-input);margin-bottom:14px;">
      <div class="field grow"><label>Basket Fund 1</label><select id="m10-f1">${opts}</select></div>
      <div class="field grow"><label>Basket Fund 2</label><select id="m10-f2">${opts}</select></div>
      <div class="field grow"><label>Basket Fund 3</label><select id="m10-f3">${opts}</select></div>
      <div class="field grow"><label>Basket Fund 4</label><select id="m10-f4"><option value="">— Optional —</option>${opts}</select></div>
      <div class="field grow"><label>Basket Fund 5</label><select id="m10-f5"><option value="">— Optional —</option>${opts}</select></div>
      <div class="field"><label>Monthly SIP (₹)</label><input type="number" id="m10-sip" value="10000" min="1000" step="1000" /></div>
      <div class="field"><label>Horizon (Yrs)</label><select id="m10-yrs"><option value="3">3Y</option><option value="5" selected>5Y</option><option value="7">7Y</option><option value="10">10Y</option></select></div>
      <button class="btn" id="m10-run">Optimize &amp; Run 10,000 Paths</button>
    </div>
    <div id="m10-results"><div class="loader">Optimizing Ledoit-Wolf Efficient Frontier &amp; simulating 10,000 block-bootstrap SIP paths…</div></div>
  `;

  const matchCode = (kw) => {
    const f = schemesList.find((s) => s.SchemeName.toLowerCase().includes(kw.toLowerCase()));
    return f ? String(f.SchemeCode) : "";
  };
  const defaults = [
    matchCode("Quantum Value"),
    matchCode("Parag Parikh Flexi Cap"),
    matchCode("HDFC Flexi Cap"),
    matchCode("SBI FOCUSED"),
    matchCode("ICICI Prudential Focused"),
  ];
  [1, 2, 3, 4, 5].forEach((i, idx) => {
    const el = stage.querySelector(`#m10-f${i}`);
    if (defaults[idx]) el.value = defaults[idx];
  });

  async function executeM10() {
    const out = stage.querySelector("#m10-results");
    out.innerHTML = `<div class="loader">Running Ledoit-Wolf SLSQP Frontier + 10,000 Block-Bootstrap Monte Carlo SIP Paths…</div>`;
    const codes = [...new Set([1, 2, 3, 4, 5].map((i) => stage.querySelector(`#m10-f${i}`).value).filter(Boolean).map(Number))];
    if (codes.length < 2) {
      out.innerHTML = `<div class="alert-item">Please select at least 2 distinct funds for Markowitz optimization.</div>`;
      return;
    }

    try {
      const res = await apiPost("/api/models/m10/markowitz-mc", {
        scheme_codes: codes,
        monthly_sip_inr: Number(stage.querySelector("#m10-sip").value),
        horizon_years: Number(stage.querySelector("#m10-yrs").value),
        max_fund_weight: 0.50,
        n_paths: 10000,
      });
      const ms = res.mc_max_sharpe.summary;
      const eq = res.mc_equal_weight.summary;

      out.innerHTML = `
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-label">P50 Median SIP Corpus (${ms.years}Y)</div><div class="kpi-value pos">${fmtINR(ms.P50_Median_INR)}</div><div class="kpi-sub">${ms.P50_Median_XIRR_Pct}% XIRR (Invested: ${fmtINR(ms.total_invested_inr)})</div></div>
          <div class="kpi-card"><div class="kpi-label">P5 Crash Floor (Worst 5%)</div><div class="kpi-value warn">${fmtINR(ms.P5_CrashFloor_INR)}</div><div class="kpi-sub">${ms.P5_XIRR_Pct}% XIRR | Loss Prob: ${ms.Prob_CapitalLoss_Pct}%</div></div>
          <div class="kpi-card"><div class="kpi-label">P(Beat 12% XIRR Target)</div><div class="kpi-value cyan">${ms.Prob_BeatTargetXIRR_Pct}%</div><div class="kpi-sub">Equal-Weight Baseline: ${eq.Prob_BeatTargetXIRR_Pct}%</div></div>
          <div class="kpi-card"><div class="kpi-label">-30% Mid-Journey Crash Test</div><div class="kpi-value pos">${fmtINR(ms.CrashStress_P50_INR)}</div><div class="kpi-sub">${ms.CrashStress_ProbProfit_Pct}% still finish profitable</div></div>
          <div class="kpi-card"><div class="kpi-label">70/30 OOS Backtest Winner</div><div class="kpi-value" style="font-size:0.95rem">${res.oos_backtest_df[0].Strategy}</div><div class="kpi-sub">OOS Sharpe: ${res.oos_backtest_df[0].OOS_Sharpe} | MaxDD: ${res.oos_backtest_df[0].OOS_MaxDrawdown_Pct}%</div></div>
        </div>

        <div class="grid-2" style="margin-bottom:16px;">
          <div class="chart-card">
            <div class="chart-title"><span>📈 Markowitz Ledoit-Wolf Efficient Frontier &amp; 1,500 Feasible Portfolios</span></div>
            <div id="m10-frontier" class="plot-box tall"></div>
            ${renderGraphSummary(`Pareto Efficient Frontier across ${res.aligned_days.toLocaleString()} common NSE trading days (Ledoit-Wolf Shrinkage α = ${res.ledoit_wolf_shrinkage}); gold/emerald stars highlight Min-Variance and Max-Sharpe allocations.`)}
          </div>
          <div class="chart-card">
            <div class="chart-title"><span>🎲 10,000-Path 5-Day Block-Bootstrap SIP Wealth Fan Chart (P5 → P90)</span></div>
            <div id="m10-fan" class="plot-box tall"></div>
            ${renderGraphSummary(res.notes.graph_summary)}
          </div>
        </div>

        <div class="grid-2" style="margin-bottom:14px;">
          <div>
            <h3 style="font-size:0.88rem;color:var(--text-secondary);margin-bottom:6px;">Optimal Fund Weights Comparison (Max 50% Cap per Fund)</h3>
            ${renderTable([
              { key: "SchemeName", label: "Scheme" },
              { key: "Equal_Weight_Pct", label: "1/N%", num: true, render: (v) => fmtNum(v, 1, "%") },
              { key: "Risk_Parity_Pct", label: "RiskPar%", num: true, render: (v) => fmtNum(v, 1, "%") },
              { key: "Min_Var_Pct", label: "MinVar%", num: true, render: (v) => `<strong style="color:#38bdf8">${fmtNum(v, 1, "%")}</strong>` },
              { key: "Max_Sharpe_Pct", label: "MaxShrp%", num: true, render: (v) => `<strong style="color:#10b981">${fmtNum(v, 1, "%")}</strong>` },
            ], res.weights_df)}
          </div>
          <div>
            <h3 style="font-size:0.88rem;color:var(--text-secondary);margin-bottom:6px;">Zero-Leakage 70/30 OOS Backtest (${res.oos_days} Unseen Days)</h3>
            ${renderTable([
              { key: "Strategy", label: "Allocation Strategy" },
              { key: "OOS_CAGR_Pct", label: "OOS CAGR%", num: true, render: (v) => fmtSigned(v, 2) },
              { key: "OOS_AnnVol_Pct", label: "OOS Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
              { key: "OOS_Sharpe", label: "OOS Sharpe", num: true, render: (v) => `<strong>${fmtNum(v, 3)}</strong>` },
              { key: "OOS_MaxDrawdown_Pct", label: "OOS MaxDD%", num: true, render: (v) => fmtSigned(v, 2) },
            ], res.oos_backtest_df)}
          </div>
        </div>
        ${renderTableSummary(res.notes.table_summary)}
        ${renderRationaleCards(res.notes)}
      `;

      // Plot 1: Efficient Frontier + Random Cloud + Strategy Stars
      Plotly.newPlot("m10-frontier", [
        { type: "scatter", mode: "markers", name: "Feasible Portfolios", x: res.cloud_df.map((d) => d.AnnVol_Pct), y: res.cloud_df.map((d) => d.AnnReturn_Pct), marker: { color: res.cloud_df.map((d) => d.Sharpe_Ratio), colorscale: "Viridis", size: 5, opacity: 0.45 }, hovertemplate: "Vol: %{x:.2f}% | Ret: %{y:.2f}%<extra></extra>" },
        { type: "scatter", mode: "lines", name: "Efficient Frontier", x: res.frontier_df.map((d) => d.AnnVol_Pct), y: res.frontier_df.map((d) => d.AnnReturn_Pct), line: { color: "#38bdf8", width: 3 } },
        { type: "scatter", mode: "markers+text", name: "Optimized Strategies", x: res.strategies_df.map((d) => d.Expected_AnnVol_Pct), y: res.strategies_df.map((d) => d.Expected_AnnRet_Pct), text: res.strategies_df.map((d) => d.Strategy.split(" ")[0] + " " + d.Strategy.split(" ")[1]), textposition: "top right", textfont: { color: "#fef08a", size: 10 }, marker: { color: "#f59e0b", size: 13, symbol: "star", line: { color: "#0b101b", width: 1 } } },
      ], darkPlotLayout({ xaxis: { title: "Annualized Portfolio Volatility (%)", gridcolor: "rgba(51,72,110,0.35)" }, yaxis: { title: "Expected Annualized Return (%)", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "closest" }), PLOT_CONFIG);

      // Plot 2: 10,000-Path SIP Wealth Fan Chart (P5 -> P90)
      const fan = res.mc_max_sharpe.fan_chart_df;
      const xM = fan.map((d) => d.Month);
      Plotly.newPlot("m10-fan", [
        { x: xM, y: fan.map((d) => d.P90_BullUpside_INR), name: "P90 Bull Upside", type: "scatter", mode: "lines", line: { color: "rgba(16,185,129,0.5)", width: 1.2 } },
        { x: xM, y: fan.map((d) => d.P10_Downside_INR), name: "P10–P90 Band", type: "scatter", mode: "lines", fill: "tonexty", fillcolor: "rgba(56,189,248,0.14)", line: { color: "rgba(245,158,11,0.6)", width: 1.2 } },
        { x: xM, y: fan.map((d) => d.P50_Median_INR), name: "P50 Median Path", type: "scatter", mode: "lines", line: { color: "#10b981", width: 2.8 } },
        { x: xM, y: fan.map((d) => d.P5_CrashFloor_INR), name: "P5 Severe Crash Floor", type: "scatter", mode: "lines", line: { color: "#f43f5e", width: 1.8, dash: "dash" } },
        { x: xM, y: fan.map((d) => d.TotalInvested_INR), name: "Total Invested (₹)", type: "scatter", mode: "lines", line: { color: "#94a3b8", width: 1.5, dash: "dot" } },
      ], darkPlotLayout({ xaxis: { title: "SIP Month", gridcolor: "rgba(51,72,110,0.35)" }, yaxis: { title: "Projected Corpus (₹)", gridcolor: "rgba(51,72,110,0.35)" } }), PLOT_CONFIG);
    } catch (e) {
      out.innerHTML = `<div class="alert-item">${e.message}</div>`;
    }
  }

  stage.querySelector("#m10-run").addEventListener("click", executeM10);
  await executeM10();
}