/**
 * Tab 2: Cross-AMC ISIN Overlap Watchdog, 6-Axis Normalized Fund DNA Radar,
 * SEBI Feb 2026 50% Compliance Scanner & Closet Indexing Detector (Modules 5 & 6)
 */

import {
  apiGet,
  apiPost,
  darkPlotLayout,
  fmtNum,
  PLOT_CONFIG,
  renderGraphSummary,
  renderRationaleCards,
  renderTable,
  renderTableSummary,
  tierBadge,
} from "/static/ui_helpers.js";

const RADAR_COLORS = [
  { line: "#38bdf8", fill: "rgba(56, 189, 248, 0.16)" },
  { line: "#10b981", fill: "rgba(16, 185, 129, 0.16)" },
  { line: "#f59e0b", fill: "rgba(245, 158, 11, 0.15)" },
  { line: "#f43f5e", fill: "rgba(244, 63, 94, 0.15)" },
];

export async function initTab2(root) {
  root.innerHTML = `
    <!-- SECTION 2A: MULTI-FUND ISIN OVERLAP WATCHDOG -->
    <div class="section-block">
      <div class="section-header">
        <h2>2A. Cross-AMC ISIN Stock Overlap &amp; Look-Through Concentration Watchdog</h2>
        <span class="section-tag">Module 5 · amc_overlap_watchdog.py · SEBI Feb 2026 Formula</span>
      </div>

      <div class="control-bar" style="background:var(--bg-input);margin-bottom:14px;">
        <div class="field grow"><label>Fund Slot 1 (Required)</label><select id="t2-ov-1"></select></div>
        <div class="field grow"><label>Fund Slot 2 (Required)</label><select id="t2-ov-2"></select></div>
        <div class="field grow"><label>Fund Slot 3 (Optional)</label><select id="t2-ov-3"></select></div>
        <div class="field grow"><label>Fund Slot 4 (Optional)</label><select id="t2-ov-4"></select></div>
        <div class="field grow"><label>Fund Slot 5 (Optional)</label><select id="t2-ov-5"></select></div>
        <button class="btn" id="t2-run-overlap-btn">Audit Portfolio Overlap</button>
      </div>

      <div class="alert-list" id="t2-overlap-alerts"></div>
      <div class="kpi-grid" id="t2-overlap-kpis"></div>

      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title"><span>🔥 Pairwise ISIN-Matched Weighted Overlap Matrix (%)</span></div>
          <div id="t2-overlap-heatmap" class="plot-box"></div>
          <div id="t2-overlap-hm-sum"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title"><span>🏭 Look-Through Combined Sector Exposure (% of Total Capital)</span></div>
          <div id="t2-sector-bar" class="plot-box"></div>
          <div id="t2-sector-bar-sum"></div>
        </div>
      </div>

      <h3 style="font-size:0.92rem;color:var(--text-secondary);margin-bottom:8px;">Top 25 Look-Through Consensus Stock Holdings Across Selected Funds</h3>
      <div id="t2-stocks-table"></div>
      <div id="t2-stocks-table-sum"></div>
      <div id="t2-overlap-rationale"></div>
    </div>

    <!-- SECTION 2B: 6-AXIS NORMALIZED FUND DNA RADAR -->
    <div class="section-block">
      <div class="section-header">
        <h2>2B. 6-Axis Normalized Fund DNA Radar (45–99 Percentile Scale)</h2>
        <span class="section-tag">Module 6 · fund_dna_radar.py</span>
      </div>

      <div class="control-bar" style="background:var(--bg-input);margin-bottom:14px;">
        <div class="field">
          <label>DNA Mandate</label>
          <select id="t2-dna-eqtype">
            <option value="Diversified" selected>Diversified Core (63)</option>
            <option value="Sectoral/Thematic">Sectoral / Thematic (83)</option>
            <option value="All">All Schemes (146)</option>
          </select>
        </div>
        <div class="field grow"><label>Compare Fund 1</label><select id="t2-dna-1"></select></div>
        <div class="field grow"><label>Compare Fund 2</label><select id="t2-dna-2"></select></div>
        <div class="field grow"><label>Compare Fund 3</label><select id="t2-dna-3"></select></div>
        <div class="field grow"><label>Compare Fund 4</label><select id="t2-dna-4"></select></div>
        <button class="btn" id="t2-run-dna-btn">Plot DNA Radar</button>
      </div>

      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title"><span>🕸️ Head-to-Head 6-Axis Fund DNA Spider Chart</span></div>
          <div id="t2-dna-radar" class="plot-box tall"></div>
          <div id="t2-dna-radar-sum"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title"><span>🥇 Pillar-by-Pillar Winners &amp; Head-to-Head Scorecard</span></div>
          <div class="kpi-grid" id="t2-dna-winners" style="grid-template-columns:repeat(2,1fr);"></div>
          <div id="t2-dna-head-table"></div>
        </div>
      </div>

      <h3 style="font-size:0.92rem;color:var(--text-secondary);margin-bottom:8px;">Full Universe 6-Axis Fund DNA Leaderboard</h3>
      <div id="t2-dna-full-table"></div>
      <div id="t2-dna-full-sum"></div>
      <div id="t2-dna-rationale"></div>
    </div>

    <!-- SECTION 2C: SEBI 50% OVERLAP COMPLIANCE AUDIT & CLOSET INDEXER DETECTOR -->
    <div class="section-block">
      <div class="section-header">
        <h2>2C. SEBI 50% Same-AMC Overlap Scanner &amp; Closet Indexing Audit (R² vs. Nifty 50)</h2>
        <span class="section-tag">Module 5 · Regulatory &amp; Active-Share Governance</span>
      </div>

      <div class="grid-2" style="margin-bottom:16px;">
        <div class="chart-card">
          <div class="chart-title">
            <span>🎭 Closet Indexing Detector (R² vs. Tracking Error)</span>
            <span class="pill rose" id="t2-ci-badge">Closet Indexers: —</span>
          </div>
          <div id="t2-ci-scatter" class="plot-box"></div>
          <div id="t2-ci-scatter-sum"></div>
        </div>
        <div class="chart-card">
          <div class="chart-title">
            <span>⚖️ Same-AMC Intra-Fund Pairs Exceeding SEBI 50% Overlap Cap</span>
            <span class="pill amber" id="t2-sebi-badge">Breaches: —</span>
          </div>
          <div id="t2-sebi-table"></div>
          <div id="t2-sebi-table-sum"></div>
        </div>
      </div>

      <h3 style="font-size:0.92rem;color:var(--text-secondary);margin-bottom:8px;">Active Management Classification Table (Ranked by R² vs. Nifty 50)</h3>
      <div id="t2-ci-table"></div>
      <div id="t2-ci-table-sum"></div>
    </div>
  `;

  // Helper to match a default fund cleanly by AMC + keyword
  function findTitle(list, amcKw, titleKw) {
    const m = list.find(
      (x) =>
        x.AMC.toLowerCase().includes(amcKw.toLowerCase()) &&
        x.SchemeTitle.toLowerCase().includes(titleKw.toLowerCase())
    );
    return m ? m.SchemeTitle : "";
  }

  function findSchemeCode(list, kw) {
    const m = list.find((x) => x.SchemeName.toLowerCase().includes(kw.toLowerCase()));
    return m ? String(m.SchemeCode) : "";
  }

  // ---------------------------------------------------------------------------
  // 1. POPULATE & RUN SECTION 2A (OVERLAP WATCHDOG)
  // ---------------------------------------------------------------------------
  const holdData = await apiGet("/api/meta/holdings-schemes");
  const holdList = holdData.holdings_schemes || [];
  const baseHoldOpts = holdList
    .map((h) => `<option value="${h.SchemeTitle.replace(/"/g, "&quot;")}">${h.AMC} — ${h.SchemeTitle} (${h.StockCount} stocks)</option>`)
    .join("");

  const ovSelects = [1, 2, 3, 4, 5].map((i) => root.querySelector(`#t2-ov-${i}`));
  ovSelects.forEach((sel, idx) => {
    sel.innerHTML = (idx >= 2 ? `<option value="">— None (Exclude Slot) —</option>` : "") + baseHoldOpts;
  });

  const defaultBasket = [
    findTitle(holdList, "Quantum", "Value"),
    findTitle(holdList, "PPFAS", "Flexi"),
    findTitle(holdList, "HDFC", "Large Cap"),
    findTitle(holdList, "SBI", "Flexi"),
    findTitle(holdList, "Helios", "Flexi"),
  ];
  ovSelects.forEach((sel, idx) => {
    if (defaultBasket[idx]) sel.value = defaultBasket[idx];
  });

  async function runOverlapWatchdog() {
    const picked = [...new Set(ovSelects.map((s) => s.value).filter(Boolean))];
    if (picked.length < 2) {
      document.getElementById("t2-overlap-alerts").innerHTML = `<div class="alert-item">Please select at least 2 distinct SEBI schemes to run the ISIN Overlap Watchdog.</div>`;
      return;
    }

    const wd = await apiPost("/api/analytics/overlap/watchdog", { scheme_titles: picked });
    const m = wd.metrics;

    // Alerts
    document.getElementById("t2-overlap-alerts").innerHTML = wd.alerts
      .map((a) => `<div class="alert-item ${a.startsWith("HEALTHY") ? "ok" : ""}">${a}</div>`)
      .join("");

    // KPIs
    document.getElementById("t2-overlap-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Peak Pairwise Overlap</div><div class="kpi-value ${m.max_pairwise_overlap_pct > 50 ? "neg" : m.max_pairwise_overlap_pct >= 25 ? "warn" : "pos"}">${m.max_pairwise_overlap_pct}%</div><div class="kpi-sub">Avg across pairs: ${m.avg_pairwise_overlap_pct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Top Sector Exposure</div><div class="kpi-value ${m.top_sector_weight_pct >= 25 ? "neg" : "cyan"}">${m.top_sector_weight_pct}%</div><div class="kpi-sub">${m.top_sector}</div></div>
      <div class="kpi-card"><div class="kpi-label">Top 10 Stocks Weight</div><div class="kpi-value warn">${m.top10_stock_weight_pct}%</div><div class="kpi-sub">Top 5 stocks: ${m.top5_stock_weight_pct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Effective Stocks (1/HHI)</div><div class="kpi-value cyan">${m.effective_stocks_neff}</div><div class="kpi-sub">Out of ${m.total_unique_stocks} unique ISINs</div></div>
      <div class="kpi-card"><div class="kpi-label">Portfolio HHI Score</div><div class="kpi-value">${m.hhi_score}</div><div class="kpi-sub">&lt; 250 = Broad | &gt; 500 = Concentrated</div></div>
    `;

    // Heatmap
    const hm = wd.overlap_heatmap;
    const shortLabels = hm.x.map((s) => (s.length > 26 ? `${s.slice(0, 24)}…` : s));
    Plotly.newPlot(
      "t2-overlap-heatmap",
      [{
        type: "heatmap",
        x: shortLabels,
        y: shortLabels,
        z: hm.z,
        zmin: 0,
        zmax: 100,
        colorscale: "Viridis",
        text: hm.z.map((r) => r.map((v) => `${Number(v).toFixed(1)}%`)),
        texttemplate: "%{text}",
        textfont: { size: 11 },
        hovertemplate: "%{y} ↔ %{x}<br>ISIN Weighted Overlap: %{z:.2f}%<extra></extra>",
      }],
      darkPlotLayout({
        margin: { l: 150, r: 20, t: 18, b: 100 },
        xaxis: { tickangle: -28, tickfont: { size: 10, color: "#cbd5e1" } },
        yaxis: { tickfont: { size: 10, color: "#cbd5e1" } },
        hovermode: "closest",
      }),
      PLOT_CONFIG
    );
    document.getElementById("t2-overlap-hm-sum").innerHTML = renderGraphSummary(wd.notes.graph_summary);

    // Combined Sector Exposure Horizontal Bar
    const topSec = wd.sector_exposure.slice(0, 10).reverse();
    Plotly.newPlot(
      "t2-sector-bar",
      [{
        type: "bar",
        orientation: "h",
        y: topSec.map((s) => s.Sector),
        x: topSec.map((s) => s.CombinedSectorWt_Pct),
        marker: { color: topSec.map((s) => (s.CombinedSectorWt_Pct >= 25 ? "#f43f5e" : "#38bdf8")) },
        text: topSec.map((s) => `${s.CombinedSectorWt_Pct}%`),
        textposition: "outside",
        hovertemplate: "%{y}<br>Combined Weight: %{x:.2f}%<extra></extra>",
      }],
      darkPlotLayout({
        margin: { l: 185, r: 48, t: 18, b: 40 },
        xaxis: { title: "Combined Look-Through Portfolio Weight (%)", gridcolor: "rgba(51,72,110,0.35)" },
        hovermode: "closest",
      }),
      PLOT_CONFIG
    );
    document.getElementById("t2-sector-bar-sum").innerHTML = renderGraphSummary(
      `Look-through sector decomposition highlights ${m.top_sector} at ${m.top_sector_weight_pct}% (bars in crimson exceed the 25% single-sector concentration alert band).`
    );

    // Top 25 Consensus Stocks Table
    document.getElementById("t2-stocks-table").innerHTML = renderTable(
      [
        { key: "StockName", label: "Company / Stock Name" },
        { key: "ISIN", label: "ISIN" },
        { key: "Sector", label: "Sector" },
        { key: "FundsHolding", label: "Funds Holding", num: true, render: (v) => `<span class="badge ${v >= 4 ? "alert" : "cyan"}">${v} / ${m.num_funds}</span>` },
        { key: "CombinedWeight_Pct", label: "Combined Wt%", num: true, render: (v) => fmtNum(v, 2, "%") },
        { key: "MaxSingleFundWt_Pct", label: "Max Single Fund Wt%", num: true, render: (v) => fmtNum(v, 2, "%") },
      ],
      wd.top_combined_stocks,
      25
    );
    document.getElementById("t2-stocks-table-sum").innerHTML = renderTableSummary(wd.notes.table_summary);
    document.getElementById("t2-overlap-rationale").innerHTML = renderRationaleCards(wd.notes);
  }

  // ---------------------------------------------------------------------------
  // 2. POPULATE & RUN SECTION 2B (6-AXIS FUND DNA RADAR)
  // ---------------------------------------------------------------------------
  const dnaEqSel = root.querySelector("#t2-dna-eqtype");
  const dnaSelects = [1, 2, 3, 4].map((i) => root.querySelector(`#t2-dna-${i}`));

  async function loadDnaUniverseAndDefaults(eqType) {
    const dnaData = await apiGet(`/api/analytics/fund-dna?equity_type=${encodeURIComponent(eqType)}`);
    const rows = dnaData.rows || [];

    const opts = rows
      .map((r) => `<option value="${r.SchemeCode}">${r.AMC} — ${r.SchemeName} (${r.Overall_DNA_Rating})</option>`)
      .join("");
    dnaSelects.forEach((sel, idx) => {
      sel.innerHTML = (idx >= 2 ? `<option value="">— None —</option>` : "") + opts;
    });

    const defaults = [
      findSchemeCode(rows, "Quantum Value"),
      findSchemeCode(rows, "Parag Parikh Flexi Cap"),
      findSchemeCode(rows, "HDFC Flexi Cap"),
      findSchemeCode(rows, "Helios Flexi Cap"),
    ];
    dnaSelects.forEach((sel, idx) => {
      if (defaults[idx]) sel.value = defaults[idx];
      else if (rows[idx]) sel.value = String(rows[idx].SchemeCode);
    });

    // Full DNA Leaderboard Table
    document.getElementById("t2-dna-full-table").innerHTML = renderTable(
      [
        { key: "AMC", label: "AMC" },
        { key: "Tier", label: "Tier", render: tierBadge },
        { key: "SchemeName", label: "Scheme Name" },
        { key: "Overall_DNA_Rating", label: "Overall DNA", num: true, render: (v) => `<strong style="color:#38bdf8">${fmtNum(v, 1)}</strong>` },
        { key: "DNA_Profile_Tag", label: "Behavioral Tag" },
        { key: "Compounding_Score", label: "Compounding", num: true, render: (v) => fmtNum(v, 1) },
        { key: "Consistency_Score", label: "Consistency", num: true, render: (v) => fmtNum(v, 1) },
        { key: "RiskAdj_Alpha_Score", label: "Sortino Alpha", num: true, render: (v) => fmtNum(v, 1) },
        { key: "Downside_Shield_Score", label: "Down Shield", num: true, render: (v) => fmtNum(v, 1) },
        { key: "Tail_Safety_Score", label: "Tail CVaR", num: true, render: (v) => fmtNum(v, 1) },
        { key: "Active_Diff_Score", label: "Active Diff", num: true, render: (v) => fmtNum(v, 1) },
      ],
      rows
    );
    document.getElementById("t2-dna-full-sum").innerHTML = renderTableSummary(dnaData.notes.table_summary);
    document.getElementById("t2-dna-rationale").innerHTML = renderRationaleCards(dnaData.notes);

    await runDnaComparison();
  }

  async function runDnaComparison() {
    const codes = [...new Set(dnaSelects.map((s) => s.value).filter(Boolean).map(Number))];
    if (!codes.length) return;

    const comp = await apiPost("/api/analytics/fund-dna/compare", {
      scheme_codes: codes,
      equity_type: dnaEqSel.value,
    });

    // Closed-polygon Plotly Scatterpolar Spider Chart
    const traces = comp.radar_series.map((s, idx) => {
      const c = RADAR_COLORS[idx % RADAR_COLORS.length];
      return {
        type: "scatterpolar",
        name: `${s.SchemeName} (${s.Overall_DNA_Rating})`,
        r: [...s.values, s.values[0]],
        theta: [...s.axes, s.axes[0]],
        fill: "toself",
        fillcolor: c.fill,
        line: { color: c.line, width: 2.2 },
        hovertemplate: `<b>${s.SchemeName}</b><br>%{theta}: %{r:.1f}/99<extra></extra>`,
      };
    });

    Plotly.newPlot(
      "t2-dna-radar",
      traces,
      darkPlotLayout({
        margin: { l: 45, r: 45, t: 38, b: 36 },
        hovermode: "closest",
        polar: {
          bgcolor: "rgba(14, 21, 36, 0.75)",
          radialaxis: {
            visible: true,
            range: [40, 100],
            gridcolor: "rgba(51, 72, 110, 0.45)",
            tickfont: { size: 10, color: "#9fb0cc" },
          },
          angularaxis: {
            gridcolor: "rgba(51, 72, 110, 0.45)",
            tickfont: { size: 11, color: "#e6edf7" },
          },
        },
      }),
      PLOT_CONFIG
    );
    document.getElementById("t2-dna-radar-sum").innerHTML = renderGraphSummary(comp.notes.graph_summary);

    // Pillar-by-Pillar Winners KPI Strip
    document.getElementById("t2-dna-winners").innerHTML = Object.entries(comp.pillar_winners)
      .map(
        ([pillar, winner]) => `
        <div class="kpi-card">
          <div class="kpi-label">${pillar}</div>
          <div class="kpi-sub" style="color:var(--text-primary);font-weight:600;margin-top:5px;">${winner}</div>
        </div>`
      )
      .join("");

    // Compact Head-to-Head Table
    document.getElementById("t2-dna-head-table").innerHTML = renderTable(
      [
        { key: "SchemeName", label: "Scheme" },
        { key: "Overall_DNA_Rating", label: "Overall", num: true, render: (v) => fmtNum(v, 1) },
        { key: "DNA_Profile_Tag", label: "Tag" },
      ],
      comp.comparison_table,
      6
    );
  }

  // ---------------------------------------------------------------------------
  // 3. LOAD SECTION 2C (SEBI 50% COMPLIANCE & CLOSET INDEXING DETECTOR)
  // ---------------------------------------------------------------------------
  async function loadGovernanceAudits() {
    const [sebi, ci] = await Promise.all([
      apiGet("/api/analytics/overlap/sebi-audit?threshold_pct=50"),
      apiGet("/api/analytics/overlap/closet-indexers?equity_type=Diversified&r2_threshold=0.85"),
    ]);

    // SEBI 50% Table
    document.getElementById("t2-sebi-badge").textContent = `${sebi.notes.pairs_above_50pct} / ${sebi.notes.total_same_amc_pairs_audited} Pairs > 50%`;
    document.getElementById("t2-sebi-table").innerHTML = renderTable(
      [
        { key: "AMC", label: "AMC" },
        { key: "Scheme_A", label: "Scheme A" },
        { key: "Scheme_B", label: "Scheme B" },
        { key: "SharedStocks", label: "Shared", num: true },
        { key: "WeightedOverlap_Pct", label: "Overlap%", num: true, render: (v) => `<span class="val-neg">${fmtNum(v, 2, "%")}</span>` },
      ],
      sebi.rows,
      45
    );
    document.getElementById("t2-sebi-table-sum").innerHTML = renderTableSummary(sebi.notes.table_summary);

    // Closet Indexing Scatter (R² vs Tracking Error)
    document.getElementById("t2-ci-badge").textContent = `${ci.notes.closet_indexer_count} / ${ci.notes.total_evaluated} Flagged (R² ≥ 0.85)`;
    const groups = [
      { name: "Closet Indexer Alert (High R²)", color: "#f43f5e" },
      { name: "Benchmark-Aware Active", color: "#f59e0b" },
      { name: "High-Conviction Differentiated", color: "#10b981" },
    ];
    const scatterTraces = groups.map((g) => {
      const sub = ci.rows.filter((r) => r.ActiveClassification === g.name);
      return {
        type: "scatter",
        mode: "markers",
        name: g.name,
        x: sub.map((r) => r.R2_vs_Nifty50),
        y: sub.map((r) => r.TrackingError_AnnPct),
        text: sub.map((r) => `${r.SchemeName} (${r.AMC})`),
        marker: { size: 9, color: g.color, opacity: 0.88, line: { color: "#0b101b", width: 1 } },
        hovertemplate: "<b>%{text}</b><br>R² vs Nifty 50: %{x:.3f}<br>Tracking Error: %{y:.2f}%<extra></extra>",
      };
    });

    Plotly.newPlot(
      "t2-ci-scatter",
      scatterTraces,
      darkPlotLayout({
        xaxis: { title: "R² vs. Nifty 50 (Higher = Closer to Index)", gridcolor: "rgba(51,72,110,0.35)" },
        yaxis: { title: "Annualized Tracking Error (%)", gridcolor: "rgba(51,72,110,0.35)" },
        hovermode: "closest",
        shapes: [{
          type: "line",
          x0: 0.85, x1: 0.85, y0: 0, y1: 1, yref: "paper",
          line: { color: "#f43f5e", width: 1.8, dash: "dash" },
        }],
      }),
      PLOT_CONFIG
    );
    document.getElementById("t2-ci-scatter-sum").innerHTML = renderGraphSummary(
      `Funds to the right of the dashed R² = 0.85 threshold closely mirror Nifty 50 with low tracking error—investors should verify whether their active expense ratio is justified vs. a low-cost Nifty 50 index fund.`
    );

    // Full Closet Indexers Table
    document.getElementById("t2-ci-table").innerHTML = renderTable(
      [
        { key: "AMC", label: "AMC" },
        { key: "Tier", label: "Tier", render: tierBadge },
        { key: "SchemeName", label: "Scheme Name" },
        { key: "SEBICategory", label: "SEBI Category" },
        { key: "R2_vs_Nifty50", label: "R² vs Nifty", num: true, render: (v) => fmtNum(v, 4) },
        { key: "Beta_vs_Nifty50", label: "Beta", num: true, render: (v) => fmtNum(v, 2) },
        { key: "TrackingError_AnnPct", label: "Tracking Err%", num: true, render: (v) => fmtNum(v, 2, "%") },
        {
          key: "ActiveClassification",
          label: "Active Verdict",
          render: (v) => {
            const cls = v.startsWith("Closet") ? "alert" : v.startsWith("Benchmark") ? "warn" : "peer";
            return `<span class="badge ${cls}">${v}</span>`;
          },
        },
      ],
      ci.rows
    );
    document.getElementById("t2-ci-table-sum").innerHTML = renderTableSummary(ci.notes.table_summary);
  }

  // Event Wiring
  root.querySelector("#t2-run-overlap-btn").addEventListener("click", runOverlapWatchdog);
  root.querySelector("#t2-run-dna-btn").addEventListener("click", runDnaComparison);
  dnaEqSel.addEventListener("change", () => loadDnaUniverseAndDefaults(dnaEqSel.value));

  // Parallel Initial Boot for Tab 2
  await Promise.all([
    runOverlapWatchdog(),
    loadDnaUniverseAndDefaults(dnaEqSel.value),
    loadGovernanceAudits(),
  ]);
}