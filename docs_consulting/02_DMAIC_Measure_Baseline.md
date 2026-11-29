# Phase 2: DMAIC Measure — Data Quality Baseline & SQL Latency Audit
## Project 2A: Indian Mutual Fund & Stock Risk Watchdog

- **Lakehouse Artifact:** `data/mf_lakehouse.duckdb` (**2.26 MB**)
- **Universe Covered:** 10 Locked AMCs (Top 5 Giants + Quantum AMC + 4 Boutique Peers)
- **Measurement Date:** November 2026 (Daily NAVs & NSE Indices through `2026-11-27`; SEBI Holdings as of `Oct 2026`)

---

## 1. Silver-Layer DuckDB Lakehouse Inventory

| Table Name | Row Count | Columns | Architectural Role |
| :--- | :---: | :---: | :--- |
| `dim_amc_profiles` | 10 | 12 | 10-AMC institutional profile directory (Tier, AAUM, Philosophy) |
| `dim_schemes` | 146 | 12 | Master Direct-Growth equity catalog (`63` Diversified, `83` Sectoral/Thematic) |
| `fact_daily_nav` | 195,679 | 10 | Daily AMFI NAVs (`2019–2026`) + SQL-computed `DailyReturn` & `LogReturn` |
| `fact_nse_benchmarks` | 21,340 | 11 | Nifty 50, Nifty 500, India VIX & 8 NSE Sectoral Indices + stationary returns |
| `fact_amc_holdings` | 10,419 | 9 | Official SEBI Oct 2026 equity stock holdings (`ISIN`, `Sector`, `WeightPct`) |
| `bridge_scheme_map` | 128 | 7 | Automated same-AMC bridge linking AMFI `SchemeCode` ↔ SEBI `SchemeTitle` |

---

## 2. Six Sigma Data Quality Baseline (DPMO Audit)

| Quality Metric | Audited Opportunities | Defects Found | Defect Rate | DPMO | Target Spec | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Daily NAV Sanity (`NAV > 0`, `|Ret| <= 25%`)** | 195,679 | 0 | 0.0000% | 0.0 | `< 10,000` | **PASS** |
| **SEBI Holdings (`12-char ISIN`, `0 < Wt <= 35%`)** | 10,419 | 11 | 0.1056% | 1,055.8 | `< 10,000` | **PASS** |
| **Combined Lakehouse Data Quality** | **206,098** | **11** | **0.0053%** | **53.4 DPMO** | **`< 10,000 DPMO`** | **PASS (~5.35σ)** |

---

## 3. Automated SQL Latency Benchmark (Measurement System Analysis)

| Production Query Benchmark | Measured Latency | Target USL | Status |
| :--- | :---: | :---: | :---: |
| Q1: Scheme Catalog Filter (`EquityType = 'Diversified'`) | 12.34 ms | 250 ms | **PASS** |
| Q2: Single Fund NAV + Nifty 50 Date Join | 66.61 ms | 250 ms | **PASS** |
| Q3: Cross-AMC Top 20 Widely Held Stocks | 135.03 ms | 250 ms | **PASS** |
| Q4: Pairwise ISIN Stock Overlap (2 Schemes) | 22.09 ms | 250 ms | **PASS** |
| Q5: AMC Tier Aggregated Sector Exposure | 33.46 ms | 250 ms | **PASS** |
| **Overall Mean Silver-Layer SQL Latency** | **53.91 ms** | **< 250 ms** | **PASS (4.6x headroom)** |