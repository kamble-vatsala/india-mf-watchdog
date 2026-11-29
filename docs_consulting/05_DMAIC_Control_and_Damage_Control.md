# Phase 5: DMAIC Control Plan, Operational Monitoring & Damage Control Playbook
## Project 2A: Indian Mutual Fund & Stock Risk Watchdog

- **Governance Standard:** Six Sigma Black Belt Control Phase + Enterprise MLOps Fallback Design
- **Production Runtime:** Read-Only Silver DuckDB Lakehouse (`4.51 MB`) + Modular FastAPI + Dark-Mode 4-Tab Console
- **Cost Ceiling:** Strictly **₹0 / Free Tier** (Google Cloud Run scale-to-zero, open-source Python/Plotly stack)

---

## 1. Ongoing Statistical Process Control (SPC) Monitoring Matrix

| Process / Risk Metric | Measurement Frequency | In-Control Standard (Target) | Warning / Out-of-Control Trigger | Automated / Human Control Action |
| :--- | :--- | :--- | :--- | :--- |
| **Lakehouse Data Quality (DPMO)** | Monthly ETL Refresh | `< 100 DPMO` (`> 5.2σ`; Baseline `53.4 DPMO`) | Any null NAV, duplicate `(Date, SchemeCode)`, or `DPMO > 250` | Halt DuckDB promotion; quarantine Bronze batch; retain previous Silver snapshot. |
| **Fund Daily Risk Process (Module 7 SPC)** | Daily Market Close | Returns within `±3σ` I-MR limits & `Cpk ≥ 0.75` | `> 2` breaches below `LCL (-3σ)` in 30 days OR `≥ 3` active tracking-error breaches | Trigger `OUT OF CONTROL` badge on Tab 4; audit holdings for idiosyncratic stock shock. |
| **Macro Stress Regime (Model 8 HMM)** | Daily Nifty 50 Close | Causal Filtered `P(Stress) < 25%` (`Calm Bull`) | `P(Stress) ≥ 45%` AND `India VIX ≥ 20` | Flip Watchdog Brief banner to `AMBER/RED`; recommend staggering lumpsum entries into SIPs. |
| **GARCH(1,1) Tail Risk Calibration (Model 7)** | Quarterly Audit | Empirical 95% VaR exceedance rate within `3.5%–7.0%` | Exceedance rate `> 8.0%` or `α + β ≥ 0.999` (IGARCH) | Refit Student-$t$ degrees of freedom ($\nu$); fall back to 20D Rolling Vol if MLE fails to converge. |
| **Drawdown Classifier Calibration (Model 3)** | Quarterly Walk-Forward | OOS Brier Score `≤ 0.175` (beating uncalibrated tree) | Platt Brier Score degrades by `> +0.03` vs. Logistic Baseline | Automatically route primary risk scores to **Pooled Logistic Regression** (proven OOS winner at `0.1625` Brier). |
| **API Warm Response Latency (CTQ)** | Continuous (`/api/health`) | Warm endpoint `< 250 ms` (Baseline: `126 ms`) | Warm latency `> 500 ms` or memory `> 80%` | Verify `@ttl_cache` hit rates; keep `n_paths ≤ 10,000` cap on Model 10 Monte Carlo. |

---

## 2. Monthly Data Refresh Standard Operating Procedure (SOP)

Indian AMCs publish statutory monthly portfolio disclosures by the **10th of each following month**. Refreshing the Silver Lakehouse takes `< 3 minutes` locally:
1. Run `python src/pipeline/01_ingest_amfi_nav.py` to append the latest daily AMFI Direct-Growth NAVs.
2. Run `python src/pipeline/02_ingest_nse_benchmarks.py` to append Nifty 50, India VIX, and all 8 NSE Sectoral Indices.
3. Drop updated monthly AMC Excel/CSV disclosures into `data/raw_holdings/` and run `python src/pipeline/03_standardize_holdings.py`.
4. Rebuild and verify Silver DuckDB via `python src/pipeline/04_build_duckdb_lakehouse.py` and confirm `DPMO < 100` before redeploying the container.

---

## 3. Enterprise "Damage Control" Playbook (Failure & Drift Mitigation)

| # | Failure / Risk Scenario | Early Detection Signal | Immediate Automated / Operational Fallback (Damage Control) |
| :-: | :--- | :--- | :--- |
| **1** | **Upstream Source Outage** (AMFI `mfapi.in` or Yahoo Finance rate-limit / schema change) | Non-200 HTTP status or `< 95%` expected rows during pipeline run | **Immutable Last-Good Lakehouse:** Live FastAPI container reads strictly from the pre-validated local `mf_lakehouse.duckdb` — zero live dependency on external APIs during user sessions! |
| **2** | **Regime Inversion / ML Overfitting** (e.g., Momentum alpha flips negative like Model 4 `2025–2026`, or raw MLP overfits COVID skew like Model 9) | OOS RMSE exceeds Naive/Linear baseline or Rank IC turns negative | **Transparent Baseline Promotion:** Every ML screen displays Naive & Linear baselines alongside ML/DL. Portfolio allocation defaults to **Ledoit-Wolf Minimum Variance** (proven `70/30` OOS Sharpe winner) rather than noisy return-chasing. |
| **3** | **SEBI Scheme Renaming / Merger** (e.g., *Bluechip* → *Large Cap*, *Value Discovery* → *Value*) | Drop in `bridge_scheme_map` match count (`< 50` bridged schemes) | Fuzzy ISIN + SchemeCode matcher flags unbridged schemes cleanly as `"Holdings Unbridged"` (`N/A`) instead of crashing Model 2 KNN or Tab 2 Overlap. |
| **4** | **Cold-Start Latency on Heavy Econometrics** (Model 8 Markov-Switching EM restarts) | First cold request `> 15s` after scale-to-zero | FastAPI `@ttl_cache(ttl_seconds=3600)` caches results in memory for all subsequent requests (`< 50 ms`), and Cloud Run request timeout is set to `180s` with graceful browser loading indicators. |
| **5** | **Accidental Cloud Spend / Traffic Spike** | Unusual bot traffic hitting heavy POST endpoints | Enforce Google Cloud Run hard caps: `--min-instances=0`, `--max-instances=2`, `--concurrency=40`, `--memory=1Gi`, and a **₹50 / $1 GCP Budget Alert** ensuring guaranteed ₹0 free-tier operation. |

---

## 4. Regulatory & Ethical AI Compliance Guardrail
This platform is strictly an **educational quantitative risk-monitoring and portfolio-analytics system** built exclusively on public statutory disclosures (AMFI NAVs, NSE Indices, SEBI monthly AMC portfolios). It displays explicit disclaimers on every page stating that outputs do not constitute personalized SEBI-registered investment advice.