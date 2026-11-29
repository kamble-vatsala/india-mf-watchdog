# Phase 3: DMAIC Analyze — Empirical Root-Cause Diagnostics
## Project 2A: Indian Mutual Fund & Stock Risk Watchdog

- **Analytical Scope:** 7 Standalone Modules (`src/analytics/`) executed against `data/mf_lakehouse.duckdb` (`2.26 MB`, `146` schemes, `10` AMCs, `2019–Nov 2026`)
- **Objective:** Replace investor assumptions with statistical proof of the **"Vital Few" root causes** driving hidden portfolio concentration, downside crashes, and fee leakage.

---

## 1. Empirical Root-Cause Findings (Vital Few)

| Root Cause Dimension | Analytical Module | Hard Empirical Evidence (10-AMC Lakehouse) | Strategic Implication |
| :--- | :--- | :--- | :--- |
| **1. Hidden Cross-AMC Concentration** | `amc_overlap_watchdog.py` | A 5-fund cross-AMC basket (*Quantum Value, PPFAS Flexi, HDFC Large Cap, SBI Flexi, Helios Flexi*) holds **183 unique stocks**, yet **all 5 hold ICICI Bank, HDFC Bank, Kotak Bank, Bharti Airtel & SBI**. Just **10 stocks absorb 32.45%** of capital (`Effective Stocks = 50.9`), and **Banking & Financial Services alone = 34.81%**. | Buying multiple AMCs does **not** guarantee diversification without ISIN-level look-through auditing. |
| **2. Systemic Closet Indexing** | `amc_overlap_watchdog.py` | **26 of 63 Diversified funds (41.3%)** exhibit $R^2 \ge 0.85$ with Beta $\approx 1.0$ against Nifty 50 (Large-Cap funds reach `0.92–0.985` $R^2$). | Investors paying active management fees on high-$R^2$ funds largely receive disguised index exposure. |
| **3. Panic Correlation Contagion** | `sector_pulse_engine.py` | Mean pairwise correlation across India's 8 NSE Sectors jumps from **`0.408`** in Calm markets (`1,511` days, India VIX `< 20`) to **`0.626`** in Stress/Panics (`421` days, VIX `>= 20`) — a **`+0.218` contagion spike**. | Static diversification fails precisely during high-VIX sell-offs; requires dynamic volatility/regime modeling (**Models 7 & 8**). |
| **4. Regular-Plan Expense Drag (COPQ)** | `sip_wealth_engine.py` | A 5-year ₹10,000/mo SIP (`+10%/yr` Step-Up) in *Quantum Value Fund* loses **₹25,072** to a typical `1.0%` Regular-plan commission drag (and **₹27,602** on *HDFC Flexi Cap* flat SIP). | Silent compounding fee drag represents preventable **Cost of Poor Quality (COPQ)**. |
| **5. Intra-AMC Structural Duplication** | `amc_overlap_watchdog.py` | Audited **3,527 intra-AMC equity pairs**; **41 pairs (`1.16%`)** exceed SEBI's `50%` overlap threshold (e.g., *Quantum ELSS vs Value `97.48%`*, *PPFAS ELSS vs Flexi `72.28%`*, *Helios Flexi vs Large & Mid `70.41%`*). | Investors holding an AMC's ELSS and Flagship Value/Flexi fund together often hold near-identical portfolios. |
| **6. Horizon & Survivorship Bias** | `risk_drawdown_engine.py`, `fund_dna_radar.py`, `spc_risk_control.py` | Younger post-2022 boutique schemes (*Samco Small Cap `-11.83%` MaxDD*, *Old Bridge Flexi Cap `-11.53%`*) appear safer than full-cycle anchors (*PPFAS Flexi `-31.20%`*, *Quantum Value `-40.05%`*) strictly because they bypassed the **March 2020 COVID crash** (`-38.44%` Nifty 50). | All ML risk models and dashboard leaderboards must transparently separate **full-cycle (pre-2020)** vs. **post-2022** histories. |

---

## 2. Six Sigma Hygiene Backlog Identified for Phase 4 (Improve)
1. **Footnote Cleaning:** Strip trailing footnote symbols (`£` on `HDFC Bank Ltd.£`) in `fact_amc_holdings`.
2. **Kotak Sheet Filtering:** Exclude 3-letter ETF/Index sheet tabs (`NTF`, `STF`, `BEF`, `PBT`) from active equity overlap scans.
3. **Model Bridge to Phase B:** Because NSE sectors exhibit strong multicollinearity (`0.408–0.626`, peaking at `0.714` between Energy & Metal), **Model 1** must compare **OLS vs. Ridge ($L_2$) vs. Lasso ($L_1$)** regularization rather than relying on naive OLS factor regression.