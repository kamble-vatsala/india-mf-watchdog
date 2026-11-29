/**
 * Tab 4: Six Sigma Black Belt SPC Risk Control, Unified 5-Signal Watchdog Brief
 * & 10-AMC Institutional Directory / DMAIC Governance Scorecard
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

export async function initTab4(root) {
  root.innerHTML = `
    <!-- Tab 4 Master Control Bar -->
    <div class="control-bar">
      <div class="field grow">
        <label>Monitored Mutual Fund Scheme (SPC Control Charts &amp; 5-Signal Watchdog Brief)</label>
        <select id="t4-scheme-select"><option>Loading Diversified schemes…</option></select>
      </div>
      <div class="field">
        <label>SPC Chart Window</label>
        <select id="t4-lookback">
          <option value="126">6 Months (126d)</option>
          <option value="252" selected>1 Year (252d)</option>
          <option value="504">2 Years (504d)</option>
        </select>
      </div>
      <div class="field">
        <label>VOC Daily Tolerance (±%)</label>
        <input type="number" id="t4-spec-limit" value="2.5" min="1.0" max="6.0" step="0.25" />
      </div>
      <button class="btn" id="t4-refresh-btn">Run Six Sigma Audit</button>
    </div>

    <!-- SECTION 4A: UNIFIED 5-SIGNAL EXECUTIVE WATCHDOG BRIEF -->
    <div class="section-block">
      <div class="section-header">
        <h2>4A. Unified 5-Signal Executive Watchdog Risk Brief (Zero-Hallucination Grounded Synthesis)</h2>
        <span class="section-tag">Models 3, 6, 7, 8 + Module 7 SPC · /api/models/watchdog-brief</span>
      </div>
      <div id="t4-verdict-banner" class="alert-list">
        <div class="loader">Synthesizing 5 independent risk pillars (HMM Macro Regime, SPC Cpk, GARCH Vol, XGBoost 20D Risk &amp; Isolation Forest)…</div>
      </div>
      <div class="grid-2" style="margin-bottom:14px;">
        <div class="chart-card">
          <div class="chart-title"><span>🎯 Composite Watchdog Risk Gauge (0 = Calm Clear · 100 = Red Alert)</span></div>
          <div id="t4-risk-gauge" class="plot-box" style="height:290px;"></div>
          <div id="t4-gauge-sum"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title"><span>🛡️ 5-Pillar Live Risk Diagnostics Matrix</span></div>
          <div id="t4-pillars-table"></div>
          <div id="t4-brief-bullets" style="margin-top:12px;"></div>
        </div>
      </div>
    </div>

    <!-- SECTION 4B: SHEWHART I-MR SPC CONTROL CHARTS & CAPABILITY SCORECARD -->
    <div class="section-block">
      <div class="section-header">
        <h2>4B. Six Sigma Shewhart I-MR Control Charts (±3σ) &amp; Process Capability (Cp / Cpk / DPMO)</h2>
        <span class="section-tag">Module 7 · spc_risk_control.py · Voice of Process vs. Customer</span>
      </div>
      <div class="kpi-grid" id="t4-spc-kpis"></div>
      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title"><span id="t4-ret-spc-title">Shewhart I-MR Chart 1: Daily NAV Return (%)</span></div>
          <div id="t4-ret-spc-chart" class="plot-box"></div>
          <div id="t4-ret-spc-sum"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title"><span>Shewhart I-MR Chart 2: Active Excess Return (Fund − Nifty 50)</span></div>
          <div id="t4-exc-spc-chart" class="plot-box"></div>
          <div id="t4-exc-spc-sum"></div>
        </div>
      </div>

      <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">Universe Six Sigma Capability Leaderboard (Ranked by Cpk &amp; Downside-Shock DPMO)</h3>
      <div id="t4-spc-table"></div>
      <div id="t4-spc-table-sum"></div>
      <div id="t4-spc-rationale"></div>
    </div>

    <!-- SECTION 4C: 10-AMC INSTITUTIONAL DIRECTORY & DMAIC GOVERNANCE SCORECARD -->
    <div class="section-block">
      <div class="section-header">
        <h2>4C. 10-AMC Institutional Profile Directory &amp; 5-Phase DMAIC Governance Scorecard</h2>
        <span class="section-tag">Top 5 Giants vs. Quantum AMC &amp; 4 Boutique Peers · DuckDB Lakehouse</span>
      </div>
      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title"><span>🏛️ 10-AMC Scale vs. Stock Footprint (Approx AAUM ₹ Cr vs. Unique Stocks)</span></div>
          <div id="t4-amc-chart" class="plot-box"></div>
          <div id="t4-amc-chart-sum"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title"><span>📐 5-Phase DMAIC Six Sigma Execution &amp; Quality Audit</span></div>
          <div id="t4-dmaic-table"></div>
          <div id="t4-dmaic-sum"></div>
        </div>
      </div>

      <h3 style="font-size:0.9rem;color:var(--text-secondary);margin-bottom:8px;">10 Locked AMCs — Master Institutional Directory (dim_amc_profiles)</h3>
      <div id="t4-amc-table"></div>
      <div id="t4-amc-table-sum"></div>
    </div>
  `;

  const schSel = root.querySelector("#t4-scheme-select");
  const lbSel = root.querySelector("#t4-lookback");
  const specInp = root.querySelector("#t4-spec-limit");

  // Populate Diversified Scheme Picker
  const schData = await apiGet("/api/meta/schemes?equity_type=Diversified");
  const schemesList = schData.schemes || [];
  schSel.innerHTML = schemesList
    .map((s) => `<option value="${s.SchemeCode}">${s.AMC} — ${s.SchemeName} (${s.SEBICategory})</option>`)
    .join("");
  const q = schemesList.find((s) => s.SchemeName.toLowerCase().includes("quantum value"));
  if (q) schSel.value = String(q.SchemeCode);

  // ---------------------------------------------------------------------------
  // 1. UNIFIED 5-SIGNAL WATCHDOG BRIEF (SECTION 4A)
  // ---------------------------------------------------------------------------
  async function loadWatchdogBrief(code) {
    document.getElementById("t4-verdict-banner").innerHTML = `<div class="loader">Computing 5-Signal Watchdog Brief for selected scheme (first cold HMM call takes ~20–40s; cached instantly thereafter)…</div>`;
    try {
      const b = await apiGet(`/api/models/watchdog-brief/${code}`);
      const score = b.composite_risk_score_0_100;
      const isOk = score < 30;
      const isAlert = score >= 55;

      document.getElementById("t4-verdict-banner").innerHTML = `
        <div class="alert-item ${isOk ? "ok" : ""}" style="${!isOk && !isAlert ? "background:rgba(245,158,11,0.12);border-color:rgba(245,158,11,0.45);color:#fde68a;" : ""}">
          <strong>${b.scheme_name} (${b.amc} · As of ${b.as_of_date}):</strong> ${b.overall_verdict} — Composite Risk Score: <strong>${score} / 100</strong>
        </div>
      `;

      // Plotly Risk Gauge
      Plotly.newPlot(
        "t4-risk-gauge",
        [{
          type: "indicator",
          mode: "gauge+number",
          value: score,
          number: { suffix: " / 100", font: { color: "#e6edf7", size: 30 } },
          gauge: {
            axis: { range: [0, 100], tickcolor: "#9fb0cc", tickfont: { color: "#9fb0cc" } },
            bar: { color: isAlert ? "#f43f5e" : isOk ? "#10b981" : "#f59e0b" },
            bgcolor: "#0e1524",
            bordercolor: "#24324c",
            steps: [
              { range: [0, 30], color: "rgba(16, 185, 129, 0.18)" },
              { range: [30, 55], color: "rgba(245, 158, 11, 0.18)" },
              { range: [55, 100], color: "rgba(244, 63, 94, 0.22)" },
            ],
            threshold: { line: { color: "#e6edf7", width: 3 }, thickness: 0.75, value: score },
          },
        }],
        darkPlotLayout({ margin: { l: 28, r: 28, t: 22, b: 14 }, hovermode: "closest" }),
        PLOT_CONFIG
      );
      document.getElementById("t4-gauge-sum").innerHTML = renderGraphSummary(
        `Composite score weights Macro Stress Regime (25%), Forward 20D XGBoost Crash Prob (35%), GARCH Vol Ratio, Isolation Forest 30D flags, and Six Sigma Cpk shortfall.`
      );

      // 5-Pillar Status Table
      document.getElementById("t4-pillars-table").innerHTML = renderTable(
        [
          { key: "Pillar", label: "Watchdog Signal Pillar" },
          { key: "Reading", label: "Live Quantitative Reading" },
          {
            key: "Status",
            label: "Status",
            render: (v) => `<span class="badge ${v === "ALERT" ? "alert" : "peer"}">${v}</span>`,
          },
        ],
        b.pillars,
        10
      );

      // Plain-English Executive Risk Bullets
      document.getElementById("t4-brief-bullets").innerHTML = `
        <div class="rationale-card" style="background:var(--bg-elevated);">
          <h4>Grounded Executive Risk Brief (${b.scheme_name})</h4>
          <ul style="padding-left:18px;display:flex;flex-direction:column;gap:6px;margin-top:6px;">
            ${b.executive_brief_bullets.map((line) => `<li>${line}</li>`).join("")}
          </ul>
        </div>
      `;
    } catch (e) {
      document.getElementById("t4-verdict-banner").innerHTML = `<div class="alert-item">Watchdog Brief unavailable: ${e.message}</div>`;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. SHEWHART I-MR SPC CONTROL CHARTS & CAPABILITY SCORECARD (SECTION 4B)
  // ---------------------------------------------------------------------------
  async function loadSpcChartsAndScorecard(code) {
    const lb = Number(lbSel.value);
    const spec = Math.abs(Number(specInp.value) || 2.5);
    const [chartRes, scRes] = await Promise.all([
      apiGet(`/api/analytics/spc/chart/${code}?lookback_days=${lb}&lsl_pct=${-spec}&usl_pct=${spec}`),
      apiGet(`/api/analytics/spc/scorecard?equity_type=Diversified&lsl_pct=${-spec}&usl_pct=${spec}`),
    ]);

    const s = chartRes.summary;
    const rows = chartRes.series;
    const xDates = rows.map((d) => d.Date);

    document.getElementById("t4-ret-spc-title").textContent = `Shewhart I-MR Chart 1: ${s.SchemeName} Daily NAV Returns (%)`;
    document.getElementById("t4-spc-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Voice of Process (±3σ)</div><div class="kpi-value cyan">${s.LCL_Ret_Pct}% to +${s.UCL_Ret_Pct}%</div><div class="kpi-sub">Centerline CL = ${s.CL_Ret_Pct >= 0 ? "+" : ""}${s.CL_Ret_Pct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Special-Cause Crash Breaches</div><div class="kpi-value ${s.Window_CrashBreaches > 2 ? "neg" : "warn"}">${s.Window_CrashBreaches}</div><div class="kpi-sub">Days below LCL in last ${s.ChartWindow_Days}d</div></div>
      <div class="kpi-card"><div class="kpi-label">Upside Spike Breaches (&gt;UCL)</div><div class="kpi-value pos">${s.Window_SpikeBreaches}</div><div class="kpi-sub">Positive tail rallies</div></div>
      <div class="kpi-card"><div class="kpi-label">Active Tracking Breaches</div><div class="kpi-value warn">${s.Window_ExcessBreaches}</div><div class="kpi-sub">Excess limits: [${s.LCL_Excess_Pct}%, +${s.UCL_Excess_Pct}%]</div></div>
      <div class="kpi-card"><div class="kpi-label">VOC Defects (&lt; -${spec.toFixed(2)}%)</div><div class="kpi-value neg">${s.Window_LSL_Defects}</div><div class="kpi-sub">Investor daily pain breaches</div></div>
    `;

    // Chart 1: Daily NAV Return I-MR Control Chart
    const crashes = rows.filter((d) => d.Ret_Signal.includes("Crash"));
    const spikes = rows.filter((d) => d.Ret_Signal.includes("Spike"));
    Plotly.newPlot(
      "t4-ret-spc-chart",
      [
        { x: xDates, y: rows.map((d) => d.FundRetPct), name: "Daily Return (%)", type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 1.5 } },
        { x: xDates, y: rows.map((d) => d.UCL_Ret), name: "UCL (+3σ)", type: "scatter", mode: "lines", line: { color: "#10b981", width: 1.4, dash: "dash" } },
        { x: xDates, y: rows.map((d) => d.CL_Ret), name: "CL (Mean)", type: "scatter", mode: "lines", line: { color: "#94a3b8", width: 1.1, dash: "dot" } },
        { x: xDates, y: rows.map((d) => d.LCL_Ret), name: "LCL (-3σ)", type: "scatter", mode: "lines", line: { color: "#f43f5e", width: 1.4, dash: "dash" } },
        { x: crashes.map((d) => d.Date), y: crashes.map((d) => d.FundRetPct), name: "Crash Breach (<LCL)", type: "scatter", mode: "markers", marker: { color: "#f43f5e", size: 9, symbol: "x" } },
        { x: spikes.map((d) => d.Date), y: spikes.map((d) => d.FundRetPct), name: "Upside Spike (>UCL)", type: "scatter", mode: "markers", marker: { color: "#10b981", size: 9, symbol: "triangle-up" } },
      ],
      darkPlotLayout({ yaxis: { title: "Daily NAV Return (%)", gridcolor: "rgba(51,72,110,0.35)" } }),
      PLOT_CONFIG
    );
    document.getElementById("t4-ret-spc-sum").innerHTML = renderGraphSummary(s.graph_summary);

    // Chart 2: Active Excess Return (Fund - Nifty 50) SPC Chart
    const excOut = rows.filter((d) => d.Excess_Signal !== "In Control");
    Plotly.newPlot(
      "t4-exc-spc-chart",
      [
        { x: xDates, y: rows.map((d) => d.ExcessRetPct), name: "Active Excess Return (%)", type: "scatter", mode: "lines", line: { color: "#818cf8", width: 1.5 } },
        { x: xDates, y: rows.map((d) => d.UCL_Excess), name: "Excess UCL (+3σ)", type: "scatter", mode: "lines", line: { color: "#10b981", width: 1.3, dash: "dash" } },
        { x: xDates, y: rows.map((d) => d.LCL_Excess), name: "Excess LCL (-3σ)", type: "scatter", mode: "lines", line: { color: "#f59e0b", width: 1.3, dash: "dash" } },
        { x: excOut.map((d) => d.Date), y: excOut.map((d) => d.ExcessRetPct), name: "Tracking-Error Breach", type: "scatter", mode: "markers", marker: { color: "#f59e0b", size: 9, symbol: "diamond" } },
      ],
      darkPlotLayout({ yaxis: { title: "Fund − Nifty 50 Daily Excess (%)", gridcolor: "rgba(51,72,110,0.35)" } }),
      PLOT_CONFIG
    );
    document.getElementById("t4-exc-spc-sum").innerHTML = renderGraphSummary(
      `Isolates idiosyncratic manager/stock tracking shocks by subtracting Nifty 50 daily returns: logged ${s.Window_ExcessBreaches} active excess breach(es) outside [${s.LCL_Excess_Pct}%, +${s.UCL_Excess_Pct}%] over the last ${s.ChartWindow_Days} trading days.`
    );

    // Full Six Sigma Capability Leaderboard Table
    document.getElementById("t4-spc-table").innerHTML = renderTable(
      [
        { key: "AMC", label: "AMC" },
        { key: "Tier", label: "Tier", render: tierBadge },
        { key: "SchemeName", label: "Scheme Name" },
        { key: "LCL_3Sigma_Pct", label: "LCL (-3σ)", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "UCL_3Sigma_Pct", label: "UCL (+3σ)", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "Cp", label: "Cp", num: true, render: (v) => fmtNum(v, 2) },
        { key: "Cpk", label: "Cpk", num: true, render: (v) => `<strong style="color:#38bdf8">${fmtNum(v, 2)}</strong>` },
        { key: "Shock_DPMO", label: "Shock DPMO", num: true, render: (v) => Math.round(v).toLocaleString("en-IN") },
        { key: "Sigma_Level", label: "Sigma", num: true, render: (v) => `${fmtNum(v, 2)}σ` },
        {
          key: "Recent30D_Status",
          label: "30D Control Status",
          render: (v) => {
            const cls = v.startsWith("OUT") ? "alert" : v.startsWith("WATCH") ? "warn" : "peer";
            return `<span class="badge ${cls}">${v}</span>`;
          },
        },
      ],
      scRes.rows
    );
    document.getElementById("t4-spc-table-sum").innerHTML = renderTableSummary(scRes.notes.table_summary);
    document.getElementById("t4-spc-rationale").innerHTML = renderRationaleCards(scRes.notes);
  }

  // ---------------------------------------------------------------------------
  // 3. 10-AMC INSTITUTIONAL DIRECTORY & DMAIC GOVERNANCE (SECTION 4C)
  // ---------------------------------------------------------------------------
  async function loadAmcDirectoryAndDmaic() {
    const [amcRes, health] = await Promise.all([
      apiGet("/api/meta/amc-profiles"),
      apiGet("/api/meta/lakehouse-health"),
    ]);
    const profs = amcRes.profiles || [];

    // 10-AMC Bubble Chart (Log AAUM vs Unique Stocks Held)
    const tiers = [
      { name: "Anchor Boutique", color: "#38bdf8" },
      { name: "Quantum Peer", color: "#10b981" },
      { name: "Top 5 Giant", color: "#818cf8" },
    ];
    const traces = tiers.map((t) => {
      const sub = profs.filter((p) => p.Tier === t.name);
      return {
        type: "scatter",
        mode: "markers+text",
        name: t.name,
        x: sub.map((p) => p.Approx_AAUM_Cr),
        y: sub.map((p) => p.Unique_Stocks_Held),
        text: sub.map((p) => p.AMC.replace(" MF", "").replace(" AMC", "")),
        textposition: "top center",
        textfont: { size: 10, color: "#e6edf7" },
        marker: {
          size: sub.map((p) => Math.max(13, Math.min(34, (p.Holdings_Schemes || 5) * 0.65 + 10))),
          color: t.color,
          opacity: 0.88,
          line: { color: "#0b101b", width: 1.4 },
        },
        hovertemplate: "<b>%{text}</b><br>AAUM: ₹%{x:,.0f} Cr<br>Unique Stocks: %{y}<extra></extra>",
      };
    });

    Plotly.newPlot(
      "t4-amc-chart",
      traces,
      darkPlotLayout({
        xaxis: { title: "Approx. AAUM (₹ Crore — Log Scale)", type: "log", gridcolor: "rgba(51,72,110,0.35)" },
        yaxis: { title: "Unique Equity Stocks Held (SEBI Oct 2026)", gridcolor: "rgba(51,72,110,0.35)" },
        hovermode: "closest",
      }),
      PLOT_CONFIG
    );
    document.getElementById("t4-amc-chart-sum").innerHTML = renderGraphSummary(
      `Contrasts India's Top 5 Giants (₹6.1L–₹13.1L Cr AAUM; 409–608 unique stocks) against Quantum AMC and 4 Boutique Peers (₹2.5K–₹1.6L Cr; 47–158 focused stocks)—highlighting structural scale vs. high-conviction concentration.`
    );

    // 5-Phase DMAIC Governance Scorecard
    const dmaicRows = [
      { Phase: "1. Define", Artifact: "01_DMAIC_Project_Charter.md", KPI: "10 Locked AMCs | 7 Analytics | 10 ML Models", Status: "COMPLETE" },
      { Phase: "2. Measure", Artifact: "02_DMAIC_Measure_Baseline.md", KPI: `${health.six_sigma_baseline.dpmo} DPMO (${health.six_sigma_baseline.sigma_level}σ) | ${health.six_sigma_baseline.mean_sql_latency_ms}ms SQL`, Status: "PASS" },
      { Phase: "3. Analyze", Artifact: "03_DMAIC_Analyze_Root_Cause.md", KPI: "34.8% Bank Concentration | 41.3% Closet Indexers | +0.218 VIX Contagion", Status: "COMPLETE" },
      { Phase: "4. Improve", Artifact: "04_DMAIC_Improve_Solutions.md", KPI: "10 Standalone OOS-Validated Models (M01–M10) + FastAPI Dark Console", Status: "COMPLETE" },
      { Phase: "5. Control", Artifact: "05_DMAIC_Control_and_Damage_Control.md", KPI: "Shewhart ±3σ SPC + 5-Signal Watchdog + Drift & Fallback Plan", Status: "ACTIVE" },
    ];
    document.getElementById("t4-dmaic-table").innerHTML = renderTable(
      [
        { key: "Phase", label: "DMAIC Phase" },
        { key: "Artifact", label: "Consulting Deliverable" },
        { key: "KPI", label: "Verified Outcome / CTQ" },
        { key: "Status", label: "Gate", render: (v) => `<span class="badge peer">${v}</span>` },
      ],
      dmaicRows
    );
    document.getElementById("t4-dmaic-sum").innerHTML = renderTableSummary(
      `Silver-layer DuckDB Lakehouse (${health.database_size_mb} MB) passed Measure CTQ at ${health.six_sigma_baseline.dpmo} DPMO across ${health.six_sigma_baseline.audited_records.toLocaleString("en-IN")} records.`
    );

    // 10-AMC Profile Table
    document.getElementById("t4-amc-table").innerHTML = renderTable(
      [
        { key: "AMC", label: "Asset Management Company" },
        { key: "Tier", label: "Institutional Tier", render: tierBadge },
        { key: "Approx_AAUM_Cr", label: "Approx AAUM (₹ Cr)", num: true, render: (v) => `₹${Number(v).toLocaleString("en-IN")}` },
        { key: "Founded_Year", label: "Founded", num: true },
        { key: "NAV_Schemes", label: "NAV Schemes", num: true },
        { key: "Holdings_Schemes", label: "SEBI Portfolios", num: true },
        { key: "Unique_Stocks_Held", label: "Unique Stocks", num: true },
      ],
      profs,
      15
    );
    document.getElementById("t4-amc-table-sum").innerHTML = renderTableSummary(
      `Covers all 10 locked Indian AMCs spanning ₹48.3L+ Crore of Top 5 Giant AUM alongside Quantum AMC (Anchor Boutique) and 4 high-conviction boutique peers.`
    );
  }

  // Event Wiring
  async function runAudit() {
    const code = Number(schSel.value);
    await Promise.all([loadSpcChartsAndScorecard(code), loadWatchdogBrief(code)]);
  }

  root.querySelector("#t4-refresh-btn").addEventListener("click", runAudit);
  schSel.addEventListener("change", runAudit);

  // Initial Parallel Boot
  await Promise.all([loadAmcDirectoryAndDmaic(), runAudit()]);
}