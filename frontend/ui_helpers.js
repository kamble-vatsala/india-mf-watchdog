/**
 * Shared Dark-Mode UI Helpers, API Client, Formatters & Mandatory Summary Components
 * Used across all 4 modular tabs (frontend/tabs/tab1..tab4.js)
 */

export async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`API ${res.status}: ${errText}`);
  }
  return res.json();
}

export async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`API ${res.status}: ${errText}`);
  }
  return res.json();
}

export function fmtNum(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return `<span class="val-muted">—</span>`;
  }
  return `${Number(val).toFixed(digits)}${suffix}`;
}

export function fmtSigned(val, digits = 2, suffix = "%") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return `<span class="val-muted">—</span>`;
  }
  const n = Number(val);
  const cls = n > 0 ? "val-pos" : n < 0 ? "val-neg" : "";
  const sign = n > 0 ? "+" : "";
  return `<span class="${cls}">${sign}${n.toFixed(digits)}${suffix}</span>`;
}

export function fmtINR(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return `₹${Math.round(Number(val)).toLocaleString("en-IN")}`;
}

export function tierBadge(tier) {
  const t = String(tier || "");
  if (t.includes("Anchor")) return `<span class="badge anchor">${t}</span>`;
  if (t.includes("Peer")) return `<span class="badge peer">${t}</span>`;
  return `<span class="badge giant">${t}</span>`;
}

export function renderRationaleCards(notes) {
  if (!notes) return "";
  return `
    <div class="rationale-grid">
      <div class="rationale-card">
        <h4>Domain &amp; Finance Context</h4>
        <p>${notes.finance_context || "—"}</p>
      </div>
      <div class="rationale-card">
        <h4>Data Science &amp; Statistical Method</h4>
        <p>${notes.ds_methodology || "—"}</p>
      </div>
      <div class="rationale-card">
        <h4>Key Analytical Insight</h4>
        <p>${notes.key_insight || "—"}</p>
      </div>
    </div>
  `;
}

export function renderGraphSummary(text) {
  if (!text) return "";
  return `<div class="summary-box"><strong>📊 Graph Summary:</strong> ${text}</div>`;
}

export function renderTableSummary(text) {
  if (!text) return "";
  return `<div class="summary-box table-sum"><strong>📋 Table Summary:</strong> ${text}</div>`;
}

export function darkPlotLayout(overrides = {}) {
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(14, 21, 36, 0.65)",
    font: { family: "Inter, Segoe UI, sans-serif", color: "#cbd5e1", size: 12 },
    margin: { l: 55, r: 22, t: 32, b: 48 },
    xaxis: {
      gridcolor: "rgba(51, 72, 110, 0.35)",
      zerolinecolor: "rgba(148, 163, 184, 0.35)",
      tickfont: { color: "#9fb0cc" },
    },
    yaxis: {
      gridcolor: "rgba(51, 72, 110, 0.35)",
      zerolinecolor: "rgba(148, 163, 184, 0.35)",
      tickfont: { color: "#9fb0cc" },
    },
    legend: {
      orientation: "h",
      y: 1.09,
      x: 0,
      bgcolor: "rgba(0,0,0,0)",
      font: { size: 11, color: "#cbd5e1" },
    },
    hovermode: "x unified",
    ...overrides,
  };
}

export const PLOT_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d"],
};

export function renderTable(columns, rows, maxRows = 65) {
  if (!rows || !rows.length) {
    return `<div class="loader">No records available for the current filter.</div>`;
  }
  const sliced = rows.slice(0, maxRows);
  const thead = columns.map((c) => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("");
  const tbody = sliced
    .map((r) => {
      const tds = columns
        .map((c) => {
          const content = c.render ? c.render(r[c.key], r) : (r[c.key] ?? "—");
          return `<td class="${c.num ? "num" : ""}">${content}</td>`;
        })
        .join("");
      return `<tr>${tds}</tr>`;
    })
    .join("");
  return `<div class="table-wrap"><table><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`;
}