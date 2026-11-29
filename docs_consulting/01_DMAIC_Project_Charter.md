# Phase 1: DMAIC Define — Project Charter
## Project Title: Indian Mutual Fund & Stock Risk Watchdog (Project 2A)

- **Methodology:** Lean Six Sigma DMAIC + Agile Data Science Delivery
- **Project Lead:** Lead Data Scientist & Six Sigma Black Belt Consultant
- **Domain & Compliance:** 100% Public SEBI / AMFI / NSE Data (Zero proprietary or employer-restricted data)
- **Operational Budget:** ₹0 / $0 (100% Free Open-Source Stack + BigQuery Sandbox + Google Cloud Run Scale-to-Zero)

---

## 1. Problem Statement ("As-Is" Baseline)
Retail investors and wealth advisors in India typically evaluate Mutual Funds using static monthly PDF factsheets and fragmented web portals. Auditing cross-fund stock overlap across multiple AMCs, comparing sector volatility against NSE benchmarks, and detecting abnormal NAV risk breaches manually takes **45–60 minutes per portfolio**. Because investors often hold 4–5 schemes that secretly own the same top Nifty 50 stocks ("closet indexing"), hidden concentration risk frequently goes undetected until a market drawdown hits.

## 2. Goal Statement ("To-Be" Target)
Build and deploy a dark-mode, cloud-hosted **Indian Mutual Fund & Stock Watchdog** backed by a **DuckDB Lakehouse** that ingests public AMFI daily NAVs, NSE sectoral indices, and official SEBI monthly AMC portfolio disclosures. The platform will:
1. Reduce multi-fund overlap and risk audit time from **~45 minutes to < 2 seconds** (`< 250 ms` warm API latency).
2. Deliver **6 standalone financial analytics modules** (covering `1M, 3M, 6M, YTD, 1Y, 3Y, 5Y, Since Inception` & Rolling Returns) and **10 standalone AI/ML/Quant models** ("One Model = One File").
3. Provide **Six Sigma SPC Control Charts ($\mu \pm 3\sigma$)**, **Executive BI (BigQuery + Looker Studio)**, and **plain-English Graph/Table Summaries** for transparent stakeholder decision-making.

---

## 3. Voice of the Customer (VOC) → Critical to Quality (CTQ)

| Stakeholder (VOC) | Need / Pain Point | Critical to Quality (CTQ) Requirement |
| :--- | :--- | :--- |
| **Retail Investor / Advisor** | *"Am I actually diversified, or do my 4 funds hold the same stocks?"* | Exact ISIN-matched **Weighted Stock Overlap %** & **Sector Concentration Alerts** in `< 250 ms`. |
| **Chief Risk Officer / CIO** | *"Is this fund's recent drop normal volatility or a structural breakdown?"* | **Six Sigma 3-Sigma SPC Control Charts**, **Max Drawdown**, and **HMM/GARCH Regime Alerts**. |
| **Technical Recruiter / DS Lead** | *"How did you prevent data leakage and explain your ML predictions?"* | Strict **Walk-Forward Validation**, **SHAP XAI**, **"One Model = One File"** modularity, and on-screen rationale notes. |

---

## 4. Locked v1.0 Scope: 10-AMC Universe
Selected using 5 objective criteria: *AUM Scale Tier (Giants vs. Boutiques), Philosophy Contrast, Matching SEBI Equity Categories, Historical Depth, and Direct-Growth Standardization.*

1. **Top 5 Indian AMCs (Giants):** SBI MF, ICICI Prudential MF, HDFC MF, Nippon India MF, Kotak Mahindra MF
2. **Anchor Boutique AMC:** Quantum AMC (Deep-Value, Direct-Only)
3. **Quantum Strategic Peers:** PPFAS (Parag Parikh) MF, Old Bridge AMC, Samco AMC, Helios AMC

---

## 5. SIPOC High-Level Process Map

| **S**uppliers | **I**nputs | **P**rocess | **O**utputs | **C**ustomers |
| :--- | :--- | :--- | :--- | :--- |
| AMFI (`api.mfapi.in`), NSE (`yfinance`), Official SEBI Monthly AMC Disclosures (`.xlsx`) | Daily NAVs, NSE Sector Indices & India VIX, Monthly Stock Holdings (`ISIN`, `Sector`, `Weight %`) | 1. Ingest & Clean (`src/pipeline/`)<br>2. Store in DuckDB Lakehouse<br>3. Run 6 Analytics + 10 ML Models<br>4. Serve via FastAPI & BigQuery | 4-Tab Dark-Mode Cloud Run Web Console, Looker Studio Executive Scorecard, 5-Phase DMAIC Docs | Retail Investors, Wealth Advisors, CIOs, Technical Recruiters |

---

## 6. Baseline vs. Target KPIs

| KPI Metric | As-Is Baseline | To-Be Target | Measurement Method |
| :--- | :--- | :--- | :--- |
| **Portfolio Overlap & Risk Audit Time** | ~45–60 minutes (manual) | **< 2 seconds** | End-to-end UI workflow timer |
| **Warm API Response Latency** | N/A (manual Excel/PDF) | **< 250 ms** | Live FastAPI latency meter |
| **Data Quality Defect Rate (Missing ISIN / Bad Weights)** | Unmeasured | **< 1.0% (< 10,000 DPMO)** | Automated DuckDB Measure script |
| **Cloud Idle Hosting Cost** | N/A | **₹0 / month** | Google Cloud Run `min-instances=0` |