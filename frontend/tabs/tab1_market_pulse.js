/**
 * Tab 1: Market Pulse, Returns, Dedicated SIP Engine, Risk & Sector Contagion
 * Strictly keeps Module 1 (Returns Engine) and Module 2 (SIP Wealth Engine) cleanly decoupled,
 * alongside Module 3 (Risk & Drawdowns) and Module 4 (Animated Sector Bubble Race & Panic Correlation).
 */

import {
  apiGet,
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

let sectorPulseCache = null;

export async function initTab1(root) {
  root.innerHTML = `
    <!-- Global Tab 1 Control Bar -->
    <div class="control-bar">
      <div class="field">
        <label>Equity Mandate</label>
        <select id="t1-equity-type">
          <option value="Diversified" selected>Diversified Core Equity (63)</option>
          <option value="Sectoral/Thematic">Sectoral / Thematic (83)</option>
          <option value="All">All Equity Schemes (146)</option>
        </select>
      </div>
      <div class="field grow">
        <label>Active Focus Scheme (Rolling Returns, SIP Simulator &amp; Underwater Drawdown)</label>
        <select id="t1-scheme-select"><option>Loading schemes…</option></select>
      </div>
      <button class="btn" id="t1-refresh-btn">Refresh Fund Analytics</button>
    </div>

    <!-- SECTION 1A: MODULE 1 — MULTI-HORIZON RETURNS & ROLLING CONSISTENCY -->
    <div class="section-block">
      <div class="section-header">
        <h2>1A. Multi-Horizon Returns &amp; Rolling Consistency (Time-Weighted Fund Performance)</h2>
        <span class="section-tag">Module 1 · returns_engine.py</span>
      </div>
      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title">
            <span id="t1-roll-title">Rolling 1-Year Return Consistency vs. Nifty 50</span>
            <span class="pill cyan" id="t1-roll-badge">Beat Nifty: —</span>
          </div>
          <div id="t1-roll-chart" class="plot-box"></div>
          <div id="t1-roll-summary"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title"><span>Top 12 Schemes by 3-Year CAGR (Direct Growth)</span></div>
          <div id="t1-ret-bar-chart" class="plot-box"></div>
          <div id="t1-ret-bar-summary"></div>
        </div>
      </div>
      <div id="t1-returns-table"></div>
      <div id="t1-returns-table-sum"></div>
      <div id="t1-returns-rationale"></div>
    </div>

    <!-- SECTION 1B: MODULE 2 — DEDICATED SIP WEALTH, STEP-UP XIRR & COPQ ENGINE -->
    <div class="section-block">
      <div class="section-header">
        <h2>1B. Dedicated SIP Wealth, Annual Step-Up XIRR &amp; Regular-Plan COPQ Engine</h2>
        <span class="section-tag">Module 2 · sip_wealth_engine.py (Decoupled)</span>
      </div>
      <div class="control-bar" style="background:var(--bg-input);margin-bottom:14px;">
        <div class="field">
          <label>Monthly SIP (₹)</label>
          <input type="number" id="t1-sip-amt" value="10000" min="500" max="500000" step="1000" />
        </div>
        <div class="field">
          <label>Horizon (Years)</label>
          <select id="t1-sip-years">
            <option value="3">3 Years</option>
            <option value="5" selected>5 Years</option>
            <option value="7">7 Years</option>
          </select>
        </div>
        <div class="field">
          <label>Annual Step-Up (%)</label>
          <select id="t1-sip-stepup">
            <option value="0" selected>0% (Flat SIP)</option>
            <option value="10">+10% / Year</option>
            <option value="15">+15% / Year</option>
          </select>
        </div>
        <div class="field">
          <label>Regular Plan Drag (%)</label>
          <input type="number" id="t1-sip-drag" value="1.0" min="0.2" max="2.5" step="0.1" />
        </div>
        <button class="btn" id="t1-run-sip-btn">Simulate SIP &amp; COPQ</button>
      </div>
      <div class="kpi-grid" id="t1-sip-kpis"></div>
      <div class="chart-card">
        <div class="chart-title"><span id="t1-sip-title">Direct vs. Regular SIP Wealth Growth &amp; Hidden Commission Erosion (COPQ)</span></div>
        <div id="t1-sip-chart" class="plot-box"></div>
        <div id="t1-sip-summary"></div>
      </div>
      <div id="t1-sip-rationale"></div>
    </div>

    <!-- SECTION 1C: MODULE 3 — RISK, UNDERWATER DRAWDOWNS & TAIL LOSS (VaR/CVaR) -->
    <div class="section-block">
      <div class="section-header">
        <h2>1C. Crash Resilience, Underwater Drawdowns &amp; Tail Risk (Sortino, Capture &amp; 95% CVaR)</h2>
        <span class="section-tag">Module 3 · risk_drawdown_engine.py</span>
      </div>
      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title"><span id="t1-dd-title">Underwater Drawdown Curve (Fund vs. Nifty 50)</span></div>
          <div id="t1-dd-chart" class="plot-box"></div>
          <div id="t1-dd-summary"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title"><span>Rolling 30-Day &amp; 90-Day Annualized Volatility (%)</span></div>
          <div id="t1-vol-chart" class="plot-box"></div>
          <div id="t1-vol-summary"></div>
        </div>
      </div>
      <div id="t1-risk-table"></div>
      <div id="t1-risk-table-sum"></div>
      <div id="t1-risk-rationale"></div>
    </div>

    <!-- SECTION 1D: MODULE 4 — NSE SECTOR ROTATION, ANIMATED BUBBLE RACE & CORRELATION CONTAGION -->
    <div class="section-block">
      <div class="section-header">
        <h2>1D. NSE Sector Rotation, Panic Correlation Contagion &amp; Animated Bubble Race (2019–2026)</h2>
        <span class="section-tag">Module 4 · sector_pulse_engine.py</span>
      </div>
      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title">
            <span>🎬 Interactive Risk-vs-Return Sector Bubble Race (Click Play ▶)</span>
            <span class="pill cyan" id="t1-anim-badge">91 Monthly Frames</span>
          </div>
          <div id="t1-bubble-chart" class="plot-box tall"></div>
          <div id="t1-bubble-summary"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title">
            <span>🔥 Cross-Sector Correlation Heatmap (Calm vs. Panic)</span>
            <div class="btn-group">
              <button class="btn secondary active" data-corr="calm">Calm (VIX &lt; 20)</button>
              <button class="btn secondary" data-corr="stress">Panic (VIX ≥ 20)</button>
              <button class="btn secondary" data-corr="full">All Days</button>
            </div>
          </div>
          <div id="t1-corr-chart" class="plot-box tall"></div>
          <div id="t1-corr-summary"></div>
        </div>
      </div>
      <div id="t1-sector-table"></div>
      <div id="t1-sector-table-sum"></div>
      <div id="t1-sector-rationale"></div>
    </div>
  `;

  const eqSel = root.querySelector("#t1-equity-type");
  const schSel = root.querySelector("#t1-scheme-select");

  async function populateSchemes(eqType) {
    const data = await apiGet(`/api/meta/schemes?equity_type=${encodeURIComponent(eqType)}`);
    schSel.innerHTML = data.schemes
      .map((s) => `<option value="${s.SchemeCode}">${s.AMC} — ${s.SchemeName} (${s.SEBICategory})</option>`)
      .join("");
    const q = data.schemes.find((s) => s.SchemeName.toLowerCase().includes("quantum value"));
    if (q) schSel.value = String(q.SchemeCode);
  }

  async function loadReturnsAndRiskUniverse(eqType) {
    const [retData, riskData] = await Promise.all([
      apiGet(`/api/analytics/returns?equity_type=${encodeURIComponent(eqType)}`),
      apiGet(`/api/analytics/risk?equity_type=${encodeURIComponent(eqType)}`),
    ]);

    // Top 12 3Y CAGR horizontal bar chart
    const top12 = retData.rows.filter((r) => r.CAGR_3Y_Pct !== null).slice(0, 12).reverse();
    Plotly.newPlot(
      "t1-ret-bar-chart",
      [{
        type: "bar",
        orientation: "h",
        y: top12.map((r) => r.SchemeName.slice(0, 34)),
        x: top12.map((r) => r.CAGR_3Y_Pct),
        marker: { color: top12.map((r) => (r.Tier === "Top 5 Giant" ? "#818cf8" : "#38bdf8")) },
        text: top12.map((r) => `${r.CAGR_3Y_Pct}%`),
        textposition: "outside",
        hovertemplate: "%{y}<br>3Y CAGR: %{x:.2f}%<extra></extra>",
      }],
      darkPlotLayout({ margin: { l: 210, r: 46, t: 16, b: 36 }, xaxis: { title: "3-Year CAGR (%)", gridcolor: "rgba(51,72,110,0.35)" }, hovermode: "closest" }),
      PLOT_CONFIG
    );
    document.getElementById("t1-ret-bar-summary").innerHTML = renderGraphSummary(retData.notes.key_insight);

    // Multi-Horizon Returns Table
    document.getElementById("t1-returns-table").innerHTML = renderTable(
      [
        { key: "AMC", label: "AMC" },
        { key: "Tier", label: "Tier", render: tierBadge },
        { key: "SchemeName", label: "Scheme Name" },
        { key: "Ret_1M_Pct", label: "1M Abs%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "Ret_3M_Pct", label: "3M Abs%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "Ret_6M_Pct", label: "6M Abs%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "CAGR_1Y_Pct", label: "1Y CAGR", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "CAGR_3Y_Pct", label: "3Y CAGR", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "CAGR_5Y_Pct", label: "5Y CAGR", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "Median_Roll1Y_Pct", label: "Med Roll 1Y", num: true, render: (v) => fmtSigned(v, 2) },
      ],
      retData.rows
    );
    document.getElementById("t1-returns-table-sum").innerHTML = renderTableSummary(retData.notes.table_summary);
    document.getElementById("t1-returns-rationale").innerHTML = renderRationaleCards(retData.notes);

    // Risk & Drawdown Scorecard Table
    document.getElementById("t1-risk-table").innerHTML = renderTable(
      [
        { key: "AMC", label: "AMC" },
        { key: "Tier", label: "Tier", render: tierBadge },
        { key: "SchemeName", label: "Scheme Name" },
        { key: "AnnVolatility_Pct", label: "Ann Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
        { key: "Sharpe_Ratio", label: "Sharpe", num: true, render: (v) => fmtNum(v, 2) },
        { key: "Sortino_Ratio", label: "Sortino", num: true, render: (v) => fmtNum(v, 2) },
        { key: "Beta_vs_Nifty50", label: "Beta", num: true, render: (v) => fmtNum(v, 2) },
        { key: "MaxDrawdown_Pct", label: "Max DD%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "UpsideCapture_Pct", label: "Up Cap%", num: true, render: (v) => fmtNum(v, 1, "%") },
        { key: "DownsideCapture_Pct", label: "Down Cap%", num: true, render: (v) => fmtNum(v, 1, "%") },
        { key: "CVaR_95_1D_Pct", label: "95% CVaR", num: true, render: (v) => fmtSigned(v, 2) },
      ],
      riskData.rows
    );
    document.getElementById("t1-risk-table-sum").innerHTML = renderTableSummary(riskData.notes.table_summary);
    document.getElementById("t1-risk-rationale").innerHTML = renderRationaleCards(riskData.notes);
  }

  async function loadFocusSchemeCharts(code) {
    // Rolling Returns (Module 1) + Risk Time-Series (Module 3)
    try {
      const roll = await apiGet(`/api/analytics/returns/rolling/${code}`);
      document.getElementById("t1-roll-title").textContent = `Rolling 1Y Return: ${roll.summary.SchemeName} vs. Nifty 50`;
      document.getElementById("t1-roll-badge").textContent = `Beat Nifty 50: ${roll.summary.Roll1Y_BeatNifty50_Rate ?? "—"}%`;
      Plotly.newPlot(
        "t1-roll-chart",
        [
          { x: roll.series.map((d) => d.Date), y: roll.series.map((d) => d.Rolling_1Y_Pct), name: roll.summary.SchemeName, type: "scatter", mode: "lines", line: { color: "#38bdf8", width: 2 } },
          { x: roll.series.map((d) => d.Date), y: roll.series.map((d) => d.Nifty50_Roll1Y_Pct), name: "Nifty 50 (1Y Rolling)", type: "scatter", mode: "lines", line: { color: "#94a3b8", width: 1.5, dash: "dot" } },
        ],
        darkPlotLayout({ yaxis: { title: "Rolling 1Y Return (%)", gridcolor: "rgba(51,72,110,0.35)" } }),
        PLOT_CONFIG
      );
      document.getElementById("t1-roll-summary").innerHTML = renderGraphSummary(roll.summary.graph_summary);
    } catch (_) {
      document.getElementById("t1-roll-chart").innerHTML = `<div class="loader">Rolling 1Y chart requires &gt;1 year of NAV history for this newer scheme.</div>`;
      document.getElementById("t1-roll-summary").innerHTML = "";
    }

    const rts = await apiGet(`/api/analytics/risk/timeseries/${code}`);
    document.getElementById("t1-dd-title").textContent = `Underwater Drawdown: ${rts.summary.SchemeName} vs. Nifty 50`;
    Plotly.newPlot(
      "t1-dd-chart",
      [
        { x: rts.series.map((d) => d.Date), y: rts.series.map((d) => d.Fund_Drawdown_Pct), name: rts.summary.SchemeName, type: "scatter", fill: "tozeroy", line: { color: "#f43f5e", width: 1.8 }, fillcolor: "rgba(244,63,94,0.18)" },
        { x: rts.series.map((d) => d.Date), y: rts.series.map((d) => d.Nifty_Drawdown_Pct), name: "Nifty 50", type: "scatter", line: { color: "#94a3b8", width: 1.3, dash: "dot" } },
      ],
      darkPlotLayout({ yaxis: { title: "Drawdown from Peak (%)", gridcolor: "rgba(51,72,110,0.35)" } }),
      PLOT_CONFIG
    );
    document.getElementById("t1-dd-summary").innerHTML = renderGraphSummary(rts.summary.graph_summary);

    Plotly.newPlot(
      "t1-vol-chart",
      [
        { x: rts.series.map((d) => d.Date), y: rts.series.map((d) => d.RollVol_30D_Pct), name: "Fund 30D Ann Vol", type: "scatter", line: { color: "#f59e0b", width: 1.8 } },
        { x: rts.series.map((d) => d.Date), y: rts.series.map((d) => d.RollVol_90D_Pct), name: "Fund 90D Ann Vol", type: "scatter", line: { color: "#38bdf8", width: 1.8 } },
        { x: rts.series.map((d) => d.Date), y: rts.series.map((d) => d.Nifty_RollVol_30D_Pct), name: "Nifty 50 30D Vol", type: "scatter", line: { color: "#64748b", width: 1.2, dash: "dot" } },
      ],
      darkPlotLayout({ yaxis: { title: "Annualized Volatility (%)", gridcolor: "rgba(51,72,110,0.35)" } }),
      PLOT_CONFIG
    );
    document.getElementById("t1-vol-summary").innerHTML = renderGraphSummary(
      `Latest 30-day annualized volatility for ${rts.summary.SchemeName} is ${rts.summary.Latest_30D_AnnVol_Pct}%; compare 30D spikes against the smoother 90D baseline to spot regime expansion.`
    );
  }

  async function runSipSimulation() {
    const code = schSel.value;
    const amt = document.getElementById("t1-sip-amt").value;
    const yrs = document.getElementById("t1-sip-years").value;
    const step = document.getElementById("t1-sip-stepup").value;
    const drag = document.getElementById("t1-sip-drag").value;

    const sip = await apiGet(
      `/api/analytics/sip/simulate/${code}?monthly_sip_inr=${amt}&years=${yrs}&annual_step_up_pct=${step}&regular_ter_drag_pct=${drag}`
    );
    const s = sip.summary;

    document.getElementById("t1-sip-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Total Invested (${s.MonthsInvested} mo)</div><div class="kpi-value">${fmtINR(s.TotalInvested_INR)}</div><div class="kpi-sub">${s.SIP_Mode} SIP</div></div>
      <div class="kpi-card"><div class="kpi-label">Direct Plan Final Corpus</div><div class="kpi-value pos">${fmtINR(s.Direct_FinalValue_INR)}</div><div class="kpi-sub">Gain: ${fmtINR(s.Direct_WealthGain_INR)} (${s.Wealth_Multiple_x}x)</div></div>
      <div class="kpi-card"><div class="kpi-label">Direct Exact XIRR</div><div class="kpi-value cyan">${s.Direct_XIRR_Pct ?? "—"}%</div><div class="kpi-sub">Regular Est XIRR: ${s.Regular_EstXIRR_Pct ?? "—"}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Six Sigma COPQ (Fee Drag)</div><div class="kpi-value neg">${fmtINR(s.COPQ_ExpenseDrag_INR)}</div><div class="kpi-sub">Lost to ${drag}% Regular commission</div></div>
      <div class="kpi-card"><div class="kpi-label">Equivalent Day-1 Lumpsum</div><div class="kpi-value">${fmtINR(s.Equivalent_Lumpsum_INR)}</div><div class="kpi-sub">Same total capital invested Day 1</div></div>
    `;

    document.getElementById("t1-sip-title").textContent = `SIP Wealth Curve (${s.SIP_Mode}): ${s.SchemeName}`;
    Plotly.newPlot(
      "t1-sip-chart",
      [
        { x: sip.curve.map((d) => d.Date), y: sip.curve.map((d) => d.DirectValue_INR), name: "Direct Growth Corpus (₹)", type: "scatter", mode: "lines", line: { color: "#10b981", width: 2.5 } },
        { x: sip.curve.map((d) => d.Date), y: sip.curve.map((d) => d.RegularValue_INR), name: `Regular Plan Est (-${drag}% TER)`, type: "scatter", mode: "lines", line: { color: "#f59e0b", width: 1.8, dash: "dash" } },
        { x: sip.curve.map((d) => d.Date), y: sip.curve.map((d) => d.TotalInvested_INR), name: "Cumulative Invested (₹)", type: "scatter", mode: "lines", line: { color: "#64748b", width: 1.5, dash: "dot" } },
      ],
      darkPlotLayout({ yaxis: { title: "Portfolio Value (₹)", gridcolor: "rgba(51,72,110,0.35)" } }),
      PLOT_CONFIG
    );
    document.getElementById("t1-sip-summary").innerHTML = renderGraphSummary(s.graph_summary);
    document.getElementById("t1-sip-rationale").innerHTML = renderRationaleCards({
      finance_context: s.finance_context,
      ds_methodology: s.ds_methodology,
      key_insight: s.graph_summary,
    });
  }

  function renderCorrelationHeatmap(mode) {
    if (!sectorPulseCache) return;
    const reg = sectorPulseCache.correlation_regimes;
    const hm = mode === "calm" ? reg.heatmap_calm : mode === "stress" ? reg.heatmap_stress : reg.heatmap_full;
    const avg = mode === "calm" ? reg.avg_corr_calm : mode === "stress" ? reg.avg_corr_stress : reg.avg_corr_full;

    Plotly.newPlot(
      "t1-corr-chart",
      [{
        type: "heatmap",
        x: hm.x,
        y: hm.y,
        z: hm.z,
        zmin: 0.15,
        zmax: 1.0,
        colorscale: "YlOrRd",
        text: hm.z.map((row) => row.map((v) => v !== null ? v.toFixed(2) : "")),
        texttemplate: "%{text}",
        textfont: { size: 10 },
        hovertemplate: "%{y} ↔ %{x}<br>Correlation: %{z:.3f}<extra></extra>",
      }],
      darkPlotLayout({
        title: { text: `Mean Pairwise Correlation = ${avg.toFixed(3)} (Contagion Spike: +${reg.contagion_jump.toFixed(3)})`, font: { size: 12, color: "#fbbf24" } },
        margin: { l: 105, r: 20, t: 38, b: 95 },
        xaxis: { tickangle: -35, tickfont: { size: 10, color: "#9fb0cc" } },
        yaxis: { tickfont: { size: 10, color: "#9fb0cc" } },
        hovermode: "closest",
      }),
      PLOT_CONFIG
    );
    document.getElementById("t1-corr-summary").innerHTML = renderGraphSummary(reg.graph_summary);
  }

  async function loadSectorPulseAndAnimation() {
    const [sp, race] = await Promise.all([
      apiGet("/api/analytics/sector-pulse?vix_threshold=20"),
      apiGet("/api/analytics/sector-pulse/bubble-race?window_days=90"),
    ]);
    sectorPulseCache = sp;

    // 1. Correlation Heatmap (default: Calm)
    renderCorrelationHeatmap("calm");

    // 2. Interactive Plotly Play-Button Animated Sector Bubble Race
    const months = [...new Set(race.frames.map((f) => f.YearMonth))];
    document.getElementById("t1-anim-badge").textContent = `${race.summary.total_frames} Frames (${race.summary.date_range})`;

    const byMonth = {};
    race.frames.forEach((f) => {
      if (!byMonth[f.YearMonth]) byMonth[f.YearMonth] = [];
      byMonth[f.YearMonth].push(f);
    });

    const palette = {
      "Nifty Bank": "#38bdf8", "Nifty IT": "#818cf8", "Nifty Pharma": "#10b981",
      "Nifty Auto": "#f59e0b", "Nifty FMCG": "#2dd4bf", "Nifty Metal": "#f97316",
      "Nifty Realty": "#f43f5e", "Nifty Energy": "#a78bfa", "Nifty 50": "#e2e8f0",
    };

    const makeTrace = (rows) => ({
      type: "scatter",
      mode: "markers+text",
      x: rows.map((r) => r.Roll_AnnVol_Pct),
      y: rows.map((r) => r.Roll_Ret_Pct),
      text: rows.map((r) => r.IndexName.replace("Nifty ", "")),
      textposition: "top center",
      textfont: { size: 10, color: "#e6edf7" },
      marker: {
        size: rows.map((r) => Math.max(12, Math.min(34, r.BubbleSize * 0.9))),
        color: rows.map((r) => palette[r.IndexName] || "#38bdf8"),
        opacity: 0.88,
        line: { color: "#0b101b", width: 1.2 },
      },
      hovertemplate: "<b>%{text}</b><br>90D Ann Vol: %{x:.1f}%<br>90D Return: %{y:+.1f}%<extra></extra>",
    });

    const frames = months.map((m) => ({ name: m, data: [makeTrace(byMonth[m])] }));
    const initMonth = months[months.length - 1];

    Plotly.newPlot(
      "t1-bubble-chart",
      [makeTrace(byMonth[initMonth])],
      darkPlotLayout({
        xaxis: { title: "90-Day Annualized Volatility (% Risk)", range: [6, 62], gridcolor: "rgba(51,72,110,0.35)" },
        yaxis: { title: "90-Day Rolling Return (%)", range: [-42, 48], gridcolor: "rgba(51,72,110,0.35)" },
        hovermode: "closest",
        margin: { l: 55, r: 18, t: 22, b: 82 },
        updatemenus: [{
          type: "buttons",
          showactive: false,
          x: 0.0, y: -0.22,
          direction: "left",
          bgcolor: "#182338",
          bordercolor: "#33486e",
          font: { color: "#e6edf7", size: 11 },
          buttons: [
            { label: "▶ Play", method: "animate", args: [null, { fromcurrent: true, frame: { duration: 220, redraw: true }, transition: { duration: 120 } }] },
            { label: "⏸ Pause", method: "animate", args: [[null], { mode: "immediate", frame: { duration: 0 }, transition: { duration: 0 } }] },
          ],
        }],
        sliders: [{
          active: months.length - 1,
          x: 0.24, len: 0.74, y: -0.18,
          currentvalue: { prefix: "Month: ", font: { color: "#38bdf8", size: 11 } },
          font: { color: "#9fb0cc", size: 9 },
          steps: months.map((m) => ({
            label: m, method: "animate",
            args: [[m], { mode: "immediate", frame: { duration: 0, redraw: true }, transition: { duration: 0 } }],
          })),
        }],
      }),
      PLOT_CONFIG
    ).then(() => Plotly.addFrames("t1-bubble-chart", frames));

    document.getElementById("t1-bubble-summary").innerHTML = renderGraphSummary(race.summary.graph_summary);

    // 3. Sector Rotation Table
    document.getElementById("t1-sector-table").innerHTML = renderTable(
      [
        { key: "IndexName", label: "NSE Index" },
        { key: "Ret_1M_Pct", label: "1M Abs%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "Ret_3M_Pct", label: "3M Abs%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "Ret_6M_Pct", label: "6M Abs%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "CAGR_1Y_Pct", label: "1Y CAGR", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "CAGR_3Y_Pct", label: "3Y CAGR", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "AnnVol_Pct", label: "Ann Vol%", num: true, render: (v) => fmtNum(v, 2, "%") },
        { key: "MaxDrawdown_Pct", label: "Max DD%", num: true, render: (v) => fmtSigned(v, 2) },
        { key: "Rotation_Quadrant", label: "RRG Quadrant" },
      ],
      sp.scorecard
    );
    document.getElementById("t1-sector-table-sum").innerHTML = renderTableSummary(sp.notes.table_summary);
    document.getElementById("t1-sector-rationale").innerHTML = renderRationaleCards(sp.notes);
  }

  // Event Wiring
  eqSel.addEventListener("change", async () => {
    await populateSchemes(eqSel.value);
    await Promise.all([
      loadReturnsAndRiskUniverse(eqSel.value),
      loadFocusSchemeCharts(schSel.value),
      runSipSimulation(),
    ]);
  });

  root.querySelector("#t1-refresh-btn").addEventListener("click", () => {
    loadFocusSchemeCharts(schSel.value);
    runSipSimulation();
  });

  schSel.addEventListener("change", () => {
    loadFocusSchemeCharts(schSel.value);
    runSipSimulation();
  });

  root.querySelector("#t1-run-sip-btn").addEventListener("click", runSipSimulation);

  root.querySelectorAll("[data-corr]").forEach((btn) => {
    btn.addEventListener("click", () => {
      root.querySelectorAll("[data-corr]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderCorrelationHeatmap(btn.dataset.corr);
    });
  });

  // Initial Parallel Boot for Tab 1
  await populateSchemes(eqSel.value);
  await Promise.all([
    loadReturnsAndRiskUniverse(eqSel.value),
    loadFocusSchemeCharts(schSel.value),
    runSipSimulation(),
    loadSectorPulseAndAnimation(),
  ]);
}