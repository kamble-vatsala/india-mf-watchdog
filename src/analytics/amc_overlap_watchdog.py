"""
Analytics Module 5 of 7: Cross-AMC ISIN Stock Overlap, Concentration & Closet Indexing Watchdog
- Implements SEBI's Feb 2026 Portfolio Overlap Formula: Overlap(A, B) = SUM(min(w_A,i, w_B,i)) matched by ISIN
- Computes 4-Part Pairwise Decomposition: Overlap %, Active Overweight %, Exclusive Stocks %, Cash/Non-Equity %
- Runs Multi-Fund Look-Through Portfolio Watchdog: Combined Stock Exposure, Sector Concentration, HHI & Alerts
- Scans Same-AMC Equity Pairs against SEBI's 50% Overlap Cap
- Detects Potential Closet Indexers via Daily Return R-Squared (>= 0.85) against Nifty 50
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

# Institutional & SEBI 2026 Thresholds
SEBI_OVERLAP_CAP_PCT = 50.0
MODERATE_OVERLAP_PCT = 25.0
CLOSET_INDEX_R2_THRESHOLD = 0.85


def _load_holdings_for_schemes(scheme_titles: list[str] | None = None) -> pd.DataFrame:
    """Loads clean SEBI equity stock holdings from DuckDB (read-only)."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    if scheme_titles:
        placeholders = ", ".join(["?"] * len(scheme_titles))
        df = con.execute(
            f"""
            SELECT AMC, Tier, SchemeTitle, ISIN, StockName, Sector, WeightPct
            FROM fact_amc_holdings
            WHERE SchemeTitle IN ({placeholders})
            ORDER BY SchemeTitle, WeightPct DESC
            """,
            scheme_titles,
        ).df()
    else:
        df = con.execute("""
            SELECT AMC, Tier, SchemeTitle, ISIN, StockName, Sector, WeightPct
            FROM fact_amc_holdings
            ORDER BY AMC, SchemeTitle, WeightPct DESC
        """).df()
    con.close()
    return df


def compute_pairwise_overlap(scheme_a: str, scheme_b: str) -> dict:
    """
    Computes exact SEBI-standard ISIN-matched weighted overlap and 4-part decomposition
    between two Mutual Fund schemes.
    """
    df = _load_holdings_for_schemes([scheme_a, scheme_b])
    df_a = df[df["SchemeTitle"] == scheme_a].copy()
    df_b = df[df["SchemeTitle"] == scheme_b].copy()

    if df_a.empty or df_b.empty:
        return {}

    merged = pd.merge(
        df_a[["ISIN", "StockName", "Sector", "WeightPct"]],
        df_b[["ISIN", "StockName", "Sector", "WeightPct"]],
        on="ISIN",
        how="outer",
        suffixes=("_A", "_B"),
    )
    merged["StockName"] = merged["StockName_A"].fillna(merged["StockName_B"])
    merged["Sector"] = merged["Sector_A"].fillna(merged["Sector_B"])
    merged["Weight_A"] = merged["WeightPct_A"].fillna(0.0)
    merged["Weight_B"] = merged["WeightPct_B"].fillna(0.0)
    merged["SharedOverlap_Pct"] = np.minimum(merged["Weight_A"], merged["Weight_B"])

    total_eq_a = float(df_a["WeightPct"].sum())
    total_eq_b = float(df_b["WeightPct"].sum())
    overlap_pct = round(float(merged["SharedOverlap_Pct"].sum()), 2)

    shared_df = merged[merged["SharedOverlap_Pct"] > 0].sort_values("SharedOverlap_Pct", ascending=False)
    shared_count = int(len(shared_df))
    union_count = int(len(merged))
    jaccard_pct = round((shared_count / max(1, union_count)) * 100.0, 1)

    # 4-Part Decomposition for Fund A vs Fund B
    overweight_a = round(float(np.maximum(shared_df["Weight_A"] - shared_df["Weight_B"], 0.0).sum()), 2)
    exclusive_a = round(float(merged.loc[merged["Weight_B"] == 0, "Weight_A"].sum()), 2)
    cash_non_eq_a = round(max(0.0, 100.0 - total_eq_a), 2)

    if overlap_pct > SEBI_OVERLAP_CAP_PCT:
        band = "HIGH (>50% — Close Substitutes / SEBI Cap Zone)"
    elif overlap_pct >= MODERATE_OVERLAP_PCT:
        band = "MODERATE (25%–50% — Partial Duplication)"
    else:
        band = "LOW (<25% — Genuine Diversification)"

    top_shared = shared_df[["ISIN", "StockName", "Sector", "Weight_A", "Weight_B", "SharedOverlap_Pct"]].head(10).copy()
    for c in ("Weight_A", "Weight_B", "SharedOverlap_Pct"):
        top_shared[c] = top_shared[c].round(2)

    return {
        "scheme_a": scheme_a,
        "scheme_b": scheme_b,
        "amc_a": df_a["AMC"].iloc[0],
        "amc_b": df_b["AMC"].iloc[0],
        "stocks_a": int(len(df_a)),
        "stocks_b": int(len(df_b)),
        "shared_stocks": shared_count,
        "jaccard_count_pct": jaccard_pct,
        "weighted_overlap_pct": overlap_pct,
        "overlap_band": band,
        "decomposition_a": {
            "Overlap_Pct": overlap_pct,
            "ActiveOverweight_Pct": overweight_a,
            "ExclusiveStocks_Pct": exclusive_a,
            "CashOrNonEquity_Pct": cash_non_eq_a,
        },
        "top_shared_stocks": top_shared,
    }


def analyze_portfolio_overlap_watchdog(
    scheme_titles: list[str],
    portfolio_weights: list[float] | None = None,
) -> dict:
    """
    Full Multi-Fund Watchdog (2 to 5+ schemes):
      1. Builds NxN Pairwise ISIN-Matched Weighted Overlap Matrix
      2. Computes Look-Through Combined Stock Exposure (actual % of investor's total money in each stock)
      3. Computes Combined Sector Exposure, Herfindahl-Hirschman Index (HHI), and Effective Stock Count (1/HHI)
      4. Generates Systemic Concentration Alerts & Plain-English Recruiter/Graph/Table Summaries
    """
    df = _load_holdings_for_schemes(scheme_titles)
    valid_schemes = [s for s in scheme_titles if s in set(df["SchemeTitle"])]
    if len(valid_schemes) < 2:
        return {}

    n = len(valid_schemes)
    if portfolio_weights is None or len(portfolio_weights) != n:
        p_weights = np.full(n, 1.0 / n)
    else:
        arr = np.array(portfolio_weights, dtype=float)
        p_weights = arr / arr.sum()

    weight_map = dict(zip(valid_schemes, p_weights))

    # 1. Pivot Scheme x ISIN matrix for instant vectorized pairwise overlap
    piv = df.pivot_table(index="ISIN", columns="SchemeTitle", values="WeightPct", aggfunc="sum", fill_value=0.0)
    piv = piv[valid_schemes]

    mat = np.zeros((n, n), dtype=float)
    pair_records = []
    for i in range(n):
        mat[i, i] = 100.0
        for j in range(i + 1, n):
            ov = round(float(np.minimum(piv.iloc[:, i].values, piv.iloc[:, j].values).sum()), 2)
            mat[i, j] = ov
            mat[j, i] = ov
            pair_records.append({
                "Scheme_A": valid_schemes[i],
                "Scheme_B": valid_schemes[j],
                "WeightedOverlap_Pct": ov,
                "Status": "HIGH (>50%)" if ov > SEBI_OVERLAP_CAP_PCT else ("MODERATE" if ov >= MODERATE_OVERLAP_PCT else "LOW"),
            })

    overlap_matrix_df = pd.DataFrame(mat, index=valid_schemes, columns=valid_schemes)
    pairs_df = pd.DataFrame(pair_records).sort_values("WeightedOverlap_Pct", ascending=False).reset_index(drop=True)
    avg_pair_overlap = round(float(pairs_df["WeightedOverlap_Pct"].mean()), 2)
    max_pair = pairs_df.iloc[0]

    # 2. Look-Through Combined Stock Exposure across investor's total portfolio
    stock_meta = df.groupby("ISIN", as_index=False).agg(StockName=("StockName", "first"), Sector=("Sector", "first"))
    df["PortfolioContribution_Pct"] = df.apply(lambda r: r["WeightPct"] * weight_map[r["SchemeTitle"]], axis=1)

    combined_stocks = (
        df.groupby("ISIN", as_index=False)
        .agg(
            CombinedWeight_Pct=("PortfolioContribution_Pct", "sum"),
            FundsHolding=("SchemeTitle", "nunique"),
            MaxSingleFundWt_Pct=("WeightPct", "max"),
        )
        .merge(stock_meta, on="ISIN", how="left")
        .sort_values("CombinedWeight_Pct", ascending=False)
        .reset_index(drop=True)
    )
    combined_stocks["CombinedWeight_Pct"] = combined_stocks["CombinedWeight_Pct"].round(2)
    combined_stocks["MaxSingleFundWt_Pct"] = combined_stocks["MaxSingleFundWt_Pct"].round(2)

    # 3. Herfindahl-Hirschman Index (HHI) & Effective Number of Stocks (N_eff)
    # Normalize equity weights to sum to 1.0 for pure equity concentration math
    eq_total_wt = float(combined_stocks["CombinedWeight_Pct"].sum())
    w_frac = (combined_stocks["CombinedWeight_Pct"] / max(eq_total_wt, 1e-6)).values
    hhi_0_10000 = round(float(np.sum((w_frac * 100.0) ** 2)), 1)
    effective_stocks = round(10000.0 / max(hhi_0_10000, 1.0), 1)
    top5_stock_wt = round(float(combined_stocks.head(5)["CombinedWeight_Pct"].sum()), 2)
    top10_stock_wt = round(float(combined_stocks.head(10)["CombinedWeight_Pct"].sum()), 2)

    # 4. Look-Through Combined Sector Concentration
    sector_exp = (
        combined_stocks.groupby("Sector", as_index=False)
        .agg(
            CombinedSectorWt_Pct=("CombinedWeight_Pct", "sum"),
            UniqueStocks=("ISIN", "nunique"),
        )
        .sort_values("CombinedSectorWt_Pct", ascending=False)
        .reset_index(drop=True)
    )
    sector_exp["CombinedSectorWt_Pct"] = sector_exp["CombinedSectorWt_Pct"].round(2)
    top_sec = sector_exp.iloc[0]
    top2_sec_wt = round(float(sector_exp.head(2)["CombinedSectorWt_Pct"].sum()), 2)

    # 5. Systemic Concentration Alerts
    alerts = []
    if float(max_pair["WeightedOverlap_Pct"]) > SEBI_OVERLAP_CAP_PCT:
        alerts.append(
            f"HIGH OVERLAP ALERT: '{max_pair['Scheme_A']}' and '{max_pair['Scheme_B']}' overlap by "
            f"{max_pair['WeightedOverlap_Pct']}% (>50% threshold — close substitutes)."
        )
    if float(top_sec["CombinedSectorWt_Pct"]) >= 25.0:
        alerts.append(
            f"SECTOR CONCENTRATION ALERT: {top_sec['CombinedSectorWt_Pct']}% of your combined portfolio sits in "
            f"'{top_sec['Sector']}' alone (Top 2 sectors = {top2_sec_wt}%)."
        )
    if top10_stock_wt >= 30.0:
        alerts.append(
            f"TOP-10 STOCK CONCENTRATION: Just 10 companies account for {top10_stock_wt}% of your total "
            f"{n}-fund portfolio (Effective Stock Count = {effective_stocks} out of {len(combined_stocks)} unique stocks)."
        )
    if not alerts:
        alerts.append("HEALTHY DIVERSIFICATION: No pairwise overlap >50% or single-sector concentration >25% detected.")

    notes = {
        "finance_context": (
            "Following SEBI's February 2026 Portfolio Overlap Circular, true overlap is measured strictly by ISIN "
            "using SUM(min(w_A, w_B))—not by counting stock names. Real portfolio risk depends on BOTH pairwise "
            "overlap (duplication) and look-through concentration (how much total money sits in one stock or sector)."
        ),
        "ds_methodology": (
            "Vectorized ISIN-Matrix Intersection + Herfindahl-Hirschman Index (HHI = SUM(w_i^2)): Maps multi-fund "
            "holdings into a unified look-through vector to compute Effective Number of Stocks (N_eff = 10,000 / HHI) "
            "and surface hidden multi-AMC consensus bets."
        ),
        "key_insight": (
            f"Across this {n}-fund basket ({len(combined_stocks)} total unique stocks): Average pairwise overlap is "
            f"{avg_pair_overlap}% (Peak: {max_pair['WeightedOverlap_Pct']}% between {max_pair['Scheme_A']} & {max_pair['Scheme_B']}). "
            f"Top 10 stocks absorb {top10_stock_wt}% of capital (Effective Stocks: {effective_stocks}); "
            f"largest sector bet is {top_sec['Sector']} at {top_sec['CombinedSectorWt_Pct']}%."
        ),
        "graph_summary": (
            f"Overlap Heatmap reveals a peak pairwise duplication of {max_pair['WeightedOverlap_Pct']}% "
            f"(average {avg_pair_overlap}% across {len(pairs_df)} pairs), while {top_sec['Sector']} dominates "
            f"look-through exposure at {top_sec['CombinedSectorWt_Pct']}%."
        ),
        "table_summary": (
            f"Top 10 consensus stocks account for {top10_stock_wt}% of combined portfolio weight across {n} schemes "
            f"(HHI = {hhi_0_10000}, Effective Stock Count = {effective_stocks})."
        ),
    }

    return {
        "schemes": valid_schemes,
        "overlap_matrix": overlap_matrix_df,
        "pairs_df": pairs_df,
        "combined_stocks": combined_stocks,
        "sector_exposure": sector_exp,
        "metrics": {
            "num_funds": n,
            "total_unique_stocks": int(len(combined_stocks)),
            "effective_stocks_neff": effective_stocks,
            "hhi_score": hhi_0_10000,
            "avg_pairwise_overlap_pct": avg_pair_overlap,
            "max_pairwise_overlap_pct": float(max_pair["WeightedOverlap_Pct"]),
            "top5_stock_weight_pct": top5_stock_wt,
            "top10_stock_weight_pct": top10_stock_wt,
            "top_sector": str(top_sec["Sector"]),
            "top_sector_weight_pct": float(top_sec["CombinedSectorWt_Pct"]),
        },
        "alerts": alerts,
        "notes": notes,
    }


def scan_same_amc_sebi_50pct_breaches(threshold_pct: float = SEBI_OVERLAP_CAP_PCT) -> tuple[pd.DataFrame, dict]:
    """
    Audits all 10 AMCs in DuckDB to find intra-AMC active equity scheme pairs whose
    ISIN-matched weighted overlap exceeds SEBI's 50% overlap ceiling.
    """
    df = _load_holdings_for_schemes()
    breach_rows = []
    total_pairs_checked = 0

    for amc, grp in df.groupby("AMC", sort=True):
        piv = grp.pivot_table(index="ISIN", columns="SchemeTitle", values="WeightPct", aggfunc="sum", fill_value=0.0)
        schemes = list(piv.columns)
        m = len(schemes)
        if m < 2:
            continue
        vals = piv.to_numpy(dtype=float)  # shape: (n_isin, m)
        tier = grp["Tier"].iloc[0]

        for i in range(m):
            for j in range(i + 1, m):
                total_pairs_checked += 1
                ov = float(np.minimum(vals[:, i], vals[:, j]).sum())
                if ov > threshold_pct:
                    shared_cnt = int(np.sum((vals[:, i] > 0) & (vals[:, j] > 0)))
                    breach_rows.append({
                        "AMC": amc,
                        "Tier": tier,
                        "Scheme_A": schemes[i],
                        "Scheme_B": schemes[j],
                        "SharedStocks": shared_cnt,
                        "WeightedOverlap_Pct": round(ov, 2),
                    })

    breach_df = pd.DataFrame(breach_rows)
    if not breach_df.empty:
        breach_df = breach_df.sort_values("WeightedOverlap_Pct", ascending=False).reset_index(drop=True)

    breach_rate = round((len(breach_df) / max(1, total_pairs_checked)) * 100.0, 2)
    notes = {
        "total_same_amc_pairs_audited": total_pairs_checked,
        "pairs_above_50pct": int(len(breach_df)),
        "breach_rate_pct": breach_rate,
        "table_summary": (
            f"Audited {total_pairs_checked:,} intra-AMC equity pairs across all 10 AMCs: "
            f"{len(breach_df)} pairs ({breach_rate}%) exceed the {threshold_pct:.0f}% weighted overlap threshold "
            f"(note: SEBI's Feb 2026 50% cap specifically governs Thematic/Sectoral & Value-vs-Contra pairs, excluding Large Cap)."
        ),
    }
    return breach_df, notes


def detect_closet_indexers(
    equity_type: str = "Diversified",
    r2_threshold: float = CLOSET_INDEX_R2_THRESHOLD,
) -> tuple[pd.DataFrame, dict]:
    """
    Regresses daily returns of active equity funds against Nifty 50 to compute R-Squared (R^2),
    Tracking Error (% annualized), and Active Beta—flagging potential Closet Indexers (R^2 >= 0.85).
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    where_clause = "" if equity_type == "All" else f"AND n.EquityType = '{equity_type}'"
    df = con.execute(f"""
        SELECT
            n.Date, n.SchemeCode, n.SchemeName, n.AMC, n.Tier, n.SEBICategory,
            n.DailyReturn AS FundRet, b.DailyReturn AS NiftyRet
        FROM fact_daily_nav n
        INNER JOIN fact_nse_benchmarks b
          ON n.Date = b.Date AND b.IndexName = 'Nifty 50'
        WHERE n.DailyReturn IS NOT NULL AND b.DailyReturn IS NOT NULL
        {where_clause}
        ORDER BY n.SchemeCode, n.Date
    """).df()
    con.close()

    if df.empty:
        return pd.DataFrame(), {}

    rows = []
    for code, grp in df.groupby("SchemeCode", sort=False):
        if len(grp) < 120:
            continue
        rf = grp["FundRet"].astype(float).values
        rm = grp["NiftyRet"].astype(float).values

        corr = float(np.corrcoef(rf, rm)[0, 1])
        r_squared = round(corr ** 2, 4)
        var_m = float(np.var(rm, ddof=1))
        beta = round(float(np.cov(rf, rm, ddof=1)[0, 1]) / max(var_m, 1e-10), 2)
        tracking_err = round(float(np.std(rf - rm, ddof=1) * np.sqrt(252) * 100.0), 2)

        if r_squared >= r2_threshold and 0.85 <= beta <= 1.15:
            flag = "Closet Indexer Alert (High R²)"
        elif r_squared >= 0.70:
            flag = "Benchmark-Aware Active"
        else:
            flag = "High-Conviction Differentiated"

        rows.append({
            "SchemeCode": int(code),
            "AMC": grp["AMC"].iloc[0],
            "Tier": grp["Tier"].iloc[0],
            "SchemeName": grp["SchemeName"].iloc[0],
            "SEBICategory": grp["SEBICategory"].iloc[0],
            "R2_vs_Nifty50": r_squared,
            "Beta_vs_Nifty50": beta,
            "TrackingError_AnnPct": tracking_err,
            "ActiveClassification": flag,
        })

    out_df = pd.DataFrame(rows).sort_values("R2_vs_Nifty50", ascending=False).reset_index(drop=True)
    closet_cnt = int((out_df["ActiveClassification"].str.startswith("Closet")).sum())
    high_conv_cnt = int((out_df["ActiveClassification"].str.startswith("High-Conviction")).sum())

    notes = {
        "total_evaluated": int(len(out_df)),
        "closet_indexer_count": closet_cnt,
        "high_conviction_count": high_conv_cnt,
        "table_summary": (
            f"Evaluated {len(out_df)} {equity_type} funds against Nifty 50: flagged {closet_cnt} potential "
            f"Closet Indexers (R² >= {r2_threshold:.2f} with Beta ~1.0) vs. {high_conv_cnt} High-Conviction "
            f"Differentiated funds (R² < 0.70)."
        ),
    }
    return out_df, notes


if __name__ == "__main__":
    print("🕵️  Testing Module 5 (amc_overlap_watchdog.py): ISIN Overlap, SEBI 50% Audit & Closet Indexers...")

    # Pick 5 popular flagship schemes across Giants + Quantum + Peers directly from DuckDB
    con = duckdb.connect(str(DB_PATH), read_only=True)
    avail = con.execute("SELECT DISTINCT AMC, SchemeTitle FROM fact_amc_holdings").df()
    con.close()

    def _find_scheme(amc_kw: str, title_kw: str) -> str | None:
        sub = avail[
            avail["AMC"].str.contains(amc_kw, case=False, na=False)
            & avail["SchemeTitle"].str.contains(title_kw, case=False, na=False)
        ]
        return str(sub["SchemeTitle"].iloc[0]) if not sub.empty else None

    basket = [
        _find_scheme("Quantum", "Value"),
        _find_scheme("PPFAS", "Flexi"),
        _find_scheme("HDFC", "Large Cap"),
        _find_scheme("SBI", "Flexi"),
        _find_scheme("Helios", "Flexi"),
    ]
    basket = [s for s in basket if s]

    print(f"\n📦 1. Multi-Fund Investor Watchdog ({len(basket)}-Fund Basket: Giants vs. Quantum & Peers):")
    for s in basket:
        print(f"   • {s}")

    wd = analyze_portfolio_overlap_watchdog(basket)
    print("\n🔥 Pairwise ISIN-Matched Weighted Overlap Matrix (%):")
    print(wd["overlap_matrix"].to_string())

    print("\n🚨 Systemic Concentration Alerts:")
    for a in wd["alerts"]:
        print(f"   • {a}")

    print("\n🏦 Top 10 Combined Look-Through Stock Exposures (% of Total Investor Portfolio):")
    print(wd["combined_stocks"][["StockName", "Sector", "FundsHolding", "CombinedWeight_Pct"]].head(10).to_string(index=False))

    print("\n🏭 Top 6 Combined Sector Exposures:")
    print(wd["sector_exposure"].head(6).to_string(index=False))

    print(f"\n📊 Graph Summary:\n   {wd['notes']['graph_summary']}")

    # 2. Same-AMC SEBI 50% Overlap Audit
    breach_df, b_notes = scan_same_amc_sebi_50pct_breaches(50.0)
    print(f"\n⚖️  2. Same-AMC SEBI 50% Overlap Audit ({b_notes['pairs_above_50pct']} / {b_notes['total_same_amc_pairs_audited']} pairs > 50%):")
    if not breach_df.empty:
        print(breach_df.head(10).to_string(index=False))
    print(f"   📋 {b_notes['table_summary']}")

    # 3. Closet Indexing Detector (R² vs Nifty 50)
    ci_df, ci_notes = detect_closet_indexers("Diversified", r2_threshold=0.85)
    print(f"\n🎭 3. Closet Indexing Audit (Top 8 Highest R² vs. Nifty 50 — Diversified Funds):")
    print(ci_df[["AMC", "Tier", "SchemeName", "SEBICategory", "R2_vs_Nifty50", "Beta_vs_Nifty50", "TrackingError_AnnPct", "ActiveClassification"]].head(8).to_string(index=False))
    print(f"\n   🌟 Most Differentiated Diversified Funds (Lowest R² vs. Nifty 50):")
    print(ci_df[["AMC", "Tier", "SchemeName", "SEBICategory", "R2_vs_Nifty50", "Beta_vs_Nifty50", "ActiveClassification"]].tail(6).to_string(index=False))
    print(f"   📋 {ci_notes['table_summary']}")