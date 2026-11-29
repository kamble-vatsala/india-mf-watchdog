# India Mutual Fund & Stock Risk Watchdog (`india-mf-watchdog`)
### Enterprise AI/ML, Econometrics, Portfolio Optimization & Six Sigma DMAIC Analytics Platform

> **Live Cloud Run Console (Mumbai `asia-south1`):** [https://india-mf-watchdog-vatsala.cloud.run](https://india-mf-watchdog-vatsala.cloud.run)  
> **Live Interactive Swagger API Docs (35+ Endpoints):** [https://india-mf-watchdog-vatsala.cloud.run/docs](https://india-mf-watchdog-vatsala.cloud.run/docs)  
> *(Hosted on zero-cost scale-to-zero Google Cloud Run — first load after idle wakes in ~5 seconds.)*

An end-to-end, 100% free and open-source quantitative risk-monitoring platform auditing **10 Indian Asset Management Companies (Top 5 Giants + Quantum AMC & 4 Boutique Peers)** across **146 Direct-Growth Equity Schemes (63 Diversified + 83 Sectoral/Thematic)**, **NSE Sectoral Benchmarks & India VIX (2019–2026)**, and **SEBI Statutory Monthly Portfolios**.

Built under a strict **Six Sigma Black Belt DMAIC** framework and **"One Model = One File"** modular engineering standard—powered by a **4.51 MB Silver-Layer DuckDB Lakehouse**, a **Modular FastAPI Backend (35+ REST endpoints)**, and a **Dark-Mode 4-Tab Interactive Plotly.js Web Console**.

---

## 1. Platform Architecture

```text
Public Statutory Data (AMFI NAVs · NSE Indices & India VIX · SEBI Monthly AMC Portfolios)
                                     │
                                     ▼
               src/pipeline/ (6 ETL & Standardization Scripts)
           [Six Sigma Measure Audit: 53.4 DPMO (~5.35σ) · 4.51 MB]
                                     │
                                     ▼
                 data/mf_lakehouse.duckdb (Read-Only Silver Lakehouse)
                    ┌────────────────┴────────────────┐
                    ▼                                 ▼
      src/analytics/ (7 Modules)          src/models/ (10 Standalone Models)
   • Returns & Rolling Consistency       • M01 CAPM / Ridge L2 / Lasso L1 RBSA
   • Decoupled SIP XIRR & COPQ Drag      • M02 KNN Peer Finder (+ ISIN Overlap)
   • Risk, Drawdowns & 95%/99% CVaR      • M03 Embargoed Platt-XGBoost + TreeSHAP
   • Sector Rotation & VIX Contagion     • M04 Embargoed Random Forest Alpha + XAI
   • SEBI 50% ISIN Overlap & Closet Idx  • M05 Unsupervised PCA + K-Means Archetypes
   • 6-Axis Normalized Fund DNA Radar    • M06 Isolation Forest Anomaly Watchdog
   • Six Sigma Shewhart SPC & Cpk/DPMO   • M07 GARCH(1,1)-t Volatility & Dyn VaR
                                         • M08 Hamilton Markov-Switching Regimes
                                         • M09 Deep Learning MLP Neural Volatility
                                         • M10 Ledoit-Wolf Markowitz + 10K Monte Carlo
                    └────────────────┬────────────────┘
                                     ▼
               src/api/ (Modular FastAPI + @ttl_cache · 126 ms Warm)
                                     │
                                     ▼
          frontend/ (Dark-Mode 4-Tab Interactive Plotly.js Web Console)
```

---

## 2. Repository Structure (Strict Modularity)

```text
india-mf-watchdog/
├── docs_consulting/          # 5-Phase Six Sigma DMAIC Consulting Deliverables (01–05)
├── data/
│   └── mf_lakehouse.duckdb   # Compact 4.51 MB Silver-Layer Read-Only Lakehouse
├── src/
│   ├── pipeline/             # 6 Ingestion, Cleaning & DuckDB Lakehouse ETL scripts
│   ├── analytics/            # 7 Decoupled Phase A Financial Analytics engines
│   ├── models/               # 10 Standalone Phase B AI/ML/Quant models (model01..model10)
│   └── api/                  # Modular FastAPI routers (meta, analytics, models, utils, main)
├── frontend/
│   ├── index.html            # Dark-Mode Console Shell + Live Lakehouse Health Banner
│   ├── styles.css            # Institutional Obsidian Dark Theme
│   ├── ui_helpers.js         # Shared API client, Plotly dark layouts & summary cards
│   └── tabs/                 # Lazy-loaded ES6 tab modules (tab1..tab4 + tab3 model split)
├── Dockerfile                # Lightweight Python 3.12-slim Cloud Run container
├── .dockerignore             # Excludes venv & raw downloads from container builds
├── .gitignore                # Clean Git hygiene keeping Silver DuckDB portable
└── requirements.txt          # Minimal 100% open-source Python runtime dependencies
```

---

## 3. Phase A: 7 Financial Analytics Modules (`src/analytics/`)

1. **`returns_engine.py`** — SEBI-compliant multi-horizon trailing returns (`1M–YTD` Absolute %, `1Y–5Y` CAGR %) and daily Rolling 1Y/3Y return consistency vs. Nifty 50.
2. **`sip_wealth_engine.py`** — Strictly decoupled Money-Weighted SIP Simulator supporting Flat & Annual Step-Up SIPs (`+10% / +15%`), exact Newton/Brent XIRR, and Six Sigma **COPQ** quantification of Regular-plan commission drag.
3. **`risk_drawdown_engine.py`** — Annualized volatility, Sharpe & Sortino ratios (anchored to India's `5.88%` RBI 91-Day T-Bill yield), underwater drawdown curves, Upside/Downside Capture ratios, and non-parametric 95%/99% VaR & CVaR.
4. **`sector_pulse_engine.py`** — NSE 8-sector Relative Rotation Quadrants, Calm (`VIX < 20`) vs. Panic (`VIX >= 20`) Correlation Contagion proof (`+0.218` jump), and a **91-frame interactive Play-button Sector Bubble Race (2019–2026)**.
5. **`amc_overlap_watchdog.py`** — Cross-AMC SEBI Feb 2026 ISIN weighted stock overlap ($\sum \min(w_A, w_B)$), look-through HHI & Effective Stock Count ($N_{\text{eff}}$), Same-AMC `> 50%` SEBI compliance scanner, and Closet Indexer detector ($R^2 \ge 0.85$).
6. **`fund_dna_radar.py`** — 6-Axis Normalized Percentile Fund DNA (`45–99` scale) powering head-to-head closed-polygon Spider Charts across Compounding, Consistency, Sortino Alpha, Downside Shield, Tail CVaR Safety, and Active Differentiation.
7. **`spc_risk_control.py`** — Six Sigma Black Belt Shewhart I-MR (`±3σ`) control charts for Daily NAV Returns and Active Excess Returns (`Fund − Nifty 50`), Process Capability ($C_p, C_{pk}$), and Downside-Shock DPMO.

---

## 4. Phase B: Empirical 10-Model AI/ML & Quant Scorecard (`src/models/`)

Every model follows **"One Model = One File"** with a standalone `if __name__ == "__main__":` terminal audit, strict chronological/embargoed validation (`20–60` trading-day purged gaps), zero look-ahead leakage, and honest benchmarking against simple linear and naive baselines:

| # | Standalone Module | Paradigm | Verified Out-of-Sample / Audit Result | Core Portfolio & Risk Takeaway |
| :-: | :--- | :--- | :--- | :--- |
| **M01** | `model01_capm_ridge_beta.py` | OLS vs. Ridge ($L_2$) vs. Lasso ($L_1$) | *Quantum Value* 80/20 OOS $R^2 = \mathbf{0.9248}$ (RMSE `0.214%`); `93.7%` of 63 funds positive Jensen's Alpha (Median `+5.10%`). | Infers true sector tilts (`Bank β=0.266`, `IT β=0.179`) directly from daily NAVs between SEBI filings. |
| **M02** | `model02_knn_peer_finder.py` | KNN Metric Learning (Euclidean/Cosine) | LOO ($K=5$): **`82.9%`** of closest behavioral peers sit under a **different SEBI category** (`76.5%` cross-AMC). | Separates **Redundant Clones** (*Quantum ELSS: `97.48%` overlap*) from **Smart Diversifying Twins** (*SBI Flexi: `20.05%` overlap*). |
| **M03** | `model03_xgb_drawdown_classifier.py` | Embargoed Platt-XGBoost + TreeSHAP | Pooled 76K fund-days: **Logistic Regression (`ROC-AUC 0.6324`, `Brier 0.1625`)** beat XGBoost (`0.5558`); **Platt Calibration** tightened Brier on both pooled & single-fund runs. | Linear baselines generalize better on smooth cross-sectional risk features; TreeSHAP explains live risk transparently. |
| **M04** | `model04_random_forest_alpha.py` | Embargoed Random Forest (60D Alpha) | Unseen 2025–2026 OOS (`3,890` fund-weeks): **Zero-Alpha Naive (`RMSE 4.122%`)** beat RF (`4.272%`) & Ridge (`4.363%`); Rank IC inverted (`-0.395`). | **Honest Quant Proof:** Quarterly return-timing inverted during mean reversion; OOS Permutation XAI proved only `Fund_Mom_120D` generalized. |
| **M05** | `model05_pca_kmeans_archetypes.py` | Unsupervised PCA + K-Means | 2D PCA captured **`81.7%`** variance (3D: `92.4%`); $K=3$ (`Silhouette 0.442`) isolated **10 Defensive Alpha Anchors** vs. **50 Core Trackers** vs. **3 Low-Beta Laggards**. | Enables true style diversification across behavioral clusters rather than superficial AMC diversification. |
| **M06** | `model06_isolation_forest_anomalies.py` | Unsupervised Isolation Forest (6 Signals) | Caught **`2` Hidden Multivariate Shocks** in 476 unseen OOS days missed by Univariate `3σ` (including `2025-04-07`: VIX `+9.03`, Severity `75.9/100`). | Detects joint macro panics and idiosyncratic decoupling shocks invisible to single-metric control limits. |
| **M07** | `model07_garch_volatility.py` | GARCH(1,1) Normal vs. Student-$t$ | Engle ARCH-LM `Stat = 354.85` (`p = 0.0000`); **GARCH(1,1)-t (`df = 6.48`)** won OOS **QLIKE (`1.2252`)** & **5D Vol RMSE (`5.15%`)** over Rolling & Static baselines. | Quantifies fat-tailed volatility clustering (`α+β = 0.9697`, half-life `22.5` days) and crash-adaptive Dynamic 95% VaR. |
| **M08** | `model08_hmm_market_regimes.py` | Hamilton Markov-Switching Regimes | Stress Vol (`39.73%`) = **`3.33×`** Calm Vol (`11.93%`); Mean India VIX jumps `15.94 → 29.65`. Zero-leakage 80/20 OOS filter confirmed `3.25×` vol separation. | Tracks live Nifty 50 Causal Stress Probability and ranks all 63 funds as All-Weather Crisis Shields. |
| **M09** | `model09_mlp_neural_risk.py` | Deep Learning MLP (`64→32→16`) vs. Ridge | **Ridge $L_2$ (`OOS RMSE 3.95%`, $R^2 = 0.448$, `ρ = 0.703`)** beat Naive (`5.15%`) & raw-target MLP (`6.52%`); XAI proved `NiftyBank_Vol_20D` & `Nifty50_Vol_20D` dominate risk. | Demonstrates disciplined bias-variance diagnostics on right-skewed financial volatility regimes. |
| **M10** | `model10_markowitz_monte_carlo.py` | Ledoit-Wolf MPT + 10K Block Bootstrap | 70/30 OOS Backtest (`583` unseen days): **Min-Variance (`Sharpe 0.177`, `MaxDD -11.75%`)** beat Max-Sharpe & `1/N`. 10K-Path 5Y SIP: P50 **₹9.80L** (`19.7%` XIRR), `92.8%` profit even after `-30%` crash. | Covariance shrinkage + 5-day block bootstrap delivers realistic crash-floor survival probabilities preserving fat tails. |

---

## 5. Dark-Mode 4-Tab Interactive Web Console (`frontend/`)

- **Tab 1 — Market Pulse, Returns, SIP & Risk:** Multi-horizon leaderboards, Rolling 1Y consistency, decoupled Step-Up SIP & COPQ Simulator, Underwater Drawdowns, Calm vs. Panic Correlation Heatmaps, and the Play-button 91-frame Sector Bubble Race.
- **Tab 2 — AMC Overlap Watchdog & Fund DNA:** Interactive 5-fund ISIN Overlap Heatmap, look-through Banking/Sector concentration alerts, 6-Axis Fund DNA Spider Chart, SEBI 50% intra-AMC compliance table, and Closet Indexer scatter plot.
- **Tab 3 — 10-Model AI/ML & Quant Suite:** On-demand 10-model pill workbench (`M01`–`M10`) surfacing live TreeSHAP drivers, OOS Permutation XAI, 2D PCA Cluster Maps, GARCH Term Structures, Shaded Markov Regimes, and Markowitz + 10,000-Path SIP Fan Charts.
- **Tab 4 — Six Sigma SPC Control & Watchdog Brief:** Unified 5-Signal Composite Risk Gauge (`0–100`), synchronized Shewhart `±3σ` SPC charts, $C_p/C_{pk}$ & Shock DPMO leaderboard, 10-AMC Institutional Directory, and live 5-Phase DMAIC tracker.

---

## 6. Six Sigma DMAIC Consulting Deliverables (`docs_consulting/`)

1. **`01_DMAIC_Project_Charter.md`** — Problem statement, 10-AMC scope, CTQs, and zero-cost guardrails.
2. **`02_DMAIC_Measure_Baseline.md`** — Silver Lakehouse audit (`53.4 DPMO`, `~5.35σ`, `57 ms` mean SQL latency).
3. **`03_DMAIC_Analyze_Root_Cause.md`** — Key EDA discoveries (`34.8%` look-through Banking concentration, `41.3%` Closet Indexers, `+0.218` VIX panic contagion).
4. **`04_DMAIC_Improve_Solutions.md`** — Complete 10-model empirical validation report.
5. **`05_DMAIC_Control_and_Damage_Control.md`** — Ongoing Shewhart SPC monitoring, monthly SEBI refresh SOP, and automated drift/outage fallbacks.

---

## 7. Quick Local Run (Under 60 Seconds)

```bash
git clone <your-repo-url>
cd india-mf-watchdog
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS / Linux:      source venv/bin/activate
pip install -r requirements.txt
uvicorn src.api.main:app --reload --port 8000
```

- **Dark-Mode 4-Tab Web Console:** `http://127.0.0.1:8000`
- **Interactive Swagger API Docs (35+ Endpoints):** `http://127.0.0.1:8000/docs`
- **Run Any Standalone Model in Terminal:** `python src/models/model10_markowitz_monte_carlo.py`

---

## 8. Free Zero-Cost Google Cloud Run Deployment (`asia-south1`)

```bash
gcloud run deploy india-mf-watchdog \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 2 \
  --memory 1Gi \
  --cpu 1 \
  --timeout 180
```

> **Regulatory Disclaimer:** Built strictly for educational quantitative risk analytics and portfolio diagnostics using public statutory disclosures (AMFI, NSE, SEBI). Outputs do not constitute personalized SEBI-registered investment advice.