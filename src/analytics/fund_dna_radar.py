"""
Analytics Module 6 of 7: 6-Axis Normalized Fund DNA Radar (45–99 Percentile Scale)
- Composes Modules 1 (Returns), 3 (Risk & Tail Loss), and 5 (Active Differentiation) via DRY imports
- Normalizes 6 core quality dimensions onto an outlier-robust 45–99 percentile radar scale:
    1. Compounding_Score           (3Y CAGR, fallback to 1Y CAGR / AnnReturn)
    2. Consistency_Score           (Median Rolling 1Y Return)
    3. RiskAdj_Alpha_Score         (Sortino Ratio over India's 5.88% RBI T-Bill)
    4. Downside_Shield_Score       (Horizon-fair composite of low Downside Capture + low Volatility)
    5. Tail_Safety_Score           (Shallower 95% 1-Day CVaR / Expected Shortfall)
    6. Active_Diff_Score           (1 - R² vs Nifty 50; penalizes Closet Indexing)
- Computes Weighted Overall_DNA_Rating & Head-to-Head Spider Chart Payloads
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.returns_engine import compute_multi_horizon_returns
from src.analytics.risk_drawdown_engine import compute_risk_drawdown_scorecard
from src.analytics.amc_overlap_watchdog import detect_closet_indexers

DNA_AXES = [
    "Compounding_Score",
    "Consistency_Score",
    "RiskAdj_Alpha_Score",
    "Downside_Shield_Score",
    "Tail_Safety_Score",
    "Active_Diff_Score",
]

DNA_AXIS_LABELS = {
    "Compounding_Score": "Compounding Power",
    "Consistency_Score": "Rolling Consistency",
    "RiskAdj_Alpha_Score": "Risk-Adj Alpha (Sortino)",
    "Downside_Shield_Score": "Downside Shield",
    "Tail_Safety_Score": "Tail-Crash Safety (CVaR)",
    "Active_Diff_Score": "Active Differentiation",
}


def _scale_45_99(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Maps a numeric series to a 45–99 percentile score (robust to extreme outliers & NaNs)."""
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() < 2:
        return pd.Series(72.0, index=series.index)
    pct = s.rank(pct=True, ascending=higher_is_better)
    # Fill any remaining missing values with neutral category median rank (0.50 -> 72.0)
    pct = pct.fillna(0.50)
    return (45.0 + 54.0 * pct).round(1)


def _assign_dna_tag(row: pd.Series) -> str:
    """Assigns an intuitive plain-English behavioral tag based on a fund's 6 DNA pillars."""
    if row["Active_Diff_Score"] < 55.0 and row["Compounding_Score"] < 75.0:
        return "Benchmark Hugger (Low Active Share)"
    if row["Compounding_Score"] >= 78.0 and row["Downside_Shield_Score"] >= 70.0 and row["RiskAdj_Alpha_Score"] >= 75.0:
        return "All-Weather Compounder"
    if row["Downside_Shield_Score"] >= 78.0 and row["Tail_Safety_Score"] >= 75.0:
        return "Defensive Risk Anchor"
    if row["Compounding_Score"] >= 78.0 and row["Downside_Shield_Score"] < 65.0:
        return "High-Octane Alpha Hunter"
    if row["Active_Diff_Score"] >= 80.0:
        return "High-Conviction Contrarian"
    return "Balanced Core Equity"


def compute_fund_dna_scores(equity_type: str = "Diversified") -> tuple[pd.DataFrame, dict]:
    """
    Computes 6-Axis Normalized Fund DNA scores (45–99) and weighted Overall_DNA_Rating
    across all schemes matching equity_type ('Diversified', 'Sectoral/Thematic', or 'All').
    """
    ret_df, _ = compute_multi_horizon_returns(equity_type=equity_type)
    risk_df, _ = compute_risk_drawdown_scorecard(equity_type=equity_type)
    ci_df, _ = detect_closet_indexers(equity_type=equity_type)

    if ret_df.empty or risk_df.empty:
        return pd.DataFrame(), {}

    merged = (
        ret_df[[
            "SchemeCode", "AMC", "Tier", "SchemeName", "SEBICategory", "EquityType",
            "CAGR_1Y_Pct", "CAGR_3Y_Pct", "CAGR_5Y_Pct", "Median_Roll1Y_Pct"
        ]]
        .merge(
            risk_df[[
                "SchemeCode", "TradingDays", "AnnReturn_Pct", "AnnVolatility_Pct",
                "Sortino_Ratio", "DownsideCapture_Pct", "CVaR_95_1D_Pct"
            ]],
            on="SchemeCode",
            how="inner",
        )
        .merge(
            ci_df[["SchemeCode", "R2_vs_Nifty50", "ActiveClassification"]],
            on="SchemeCode",
            how="left",
        )
    )

    if merged.empty:
        return pd.DataFrame(), {}

    # Horizon-safe fallback chains so younger boutique funds (<3Y) are scored fairly without NaN drops
    comp_metric = merged["CAGR_3Y_Pct"].fillna(merged["CAGR_1Y_Pct"]).fillna(merged["AnnReturn_Pct"])
    cons_metric = merged["Median_Roll1Y_Pct"].fillna(merged["AnnReturn_Pct"])

    # Pillar 1–6 Normalization (45–99 Percentile Scale)
    merged["Compounding_Score"] = _scale_45_99(comp_metric, higher_is_better=True)
    merged["Consistency_Score"] = _scale_45_99(cons_metric, higher_is_better=True)
    merged["RiskAdj_Alpha_Score"] = _scale_45_99(merged["Sortino_Ratio"], higher_is_better=True)

    # Pillar 4 (Downside Shield): 50% low Downside Capture + 50% low Annualized Volatility (horizon-fair)
    dn_cap_score = _scale_45_99(merged["DownsideCapture_Pct"], higher_is_better=False)
    low_vol_score = _scale_45_99(merged["AnnVolatility_Pct"], higher_is_better=False)
    merged["Downside_Shield_Score"] = (0.50 * dn_cap_score + 0.50 * low_vol_score).round(1)

    # Pillar 5 (Tail Safety): CVaR is negative (e.g., -1.91% is BETTER than -2.89%, so higher_is_better=True)
    merged["Tail_Safety_Score"] = _scale_45_99(merged["CVaR_95_1D_Pct"], higher_is_better=True)

    # Pillar 6 (Active Differentiation): lower R² vs Nifty 50 = higher active conviction
    merged["Active_Diff_Score"] = _scale_45_99(merged["R2_vs_Nifty50"], higher_is_better=False)

    # Weighted Overall Fund DNA Rating (Balanced Institutional Weights)
    merged["Overall_DNA_Rating"] = (
        0.20 * merged["Compounding_Score"]
        + 0.15 * merged["Consistency_Score"]
        + 0.22 * merged["RiskAdj_Alpha_Score"]
        + 0.18 * merged["Downside_Shield_Score"]
        + 0.15 * merged["Tail_Safety_Score"]
        + 0.10 * merged["Active_Diff_Score"]
    ).round(1)

    merged["DNA_Profile_Tag"] = merged.apply(_assign_dna_tag, axis=1)
    dna_df = merged.sort_values("Overall_DNA_Rating", ascending=False).reset_index(drop=True)

    top_fund = dna_df.iloc[0]
    all_weather_cnt = int((dna_df["DNA_Profile_Tag"] == "All-Weather Compounder").sum())

    notes = {
        "finance_context": (
            "No single metric defines a great Mutual Fund. The 6-Axis Fund DNA Radar balances raw compounding "
            "and rolling consistency against Sortino alpha, downside protection, tail-crash safety (95% CVaR), "
            "and genuine active differentiation (anti-closet-indexing)."
        ),
        "ds_methodology": (
            "Outlier-Robust Percentile Rank Scaling (45–99): Non-parametric ranks eliminate scale distortion across "
            "heterogeneous units (%, ratios, R²). Using Downside Capture & Volatility (rather than raw MaxDD) "
            "keeps scoring fair across funds launched before and after the 2020 COVID crash."
        ),
        "key_insight": (
            f"Across {len(dna_df)} {equity_type} schemes, {all_weather_cnt} qualify as 'All-Weather Compounders'. "
            f"#1 Overall DNA Leader: {top_fund['SchemeName']} ({top_fund['AMC']}) with {top_fund['Overall_DNA_Rating']}/99 "
            f"(Alpha: {top_fund['RiskAdj_Alpha_Score']}, Downside Shield: {top_fund['Downside_Shield_Score']}, "
            f"Tail Safety: {top_fund['Tail_Safety_Score']})."
        ),
        "table_summary": (
            f"Ranked {len(dna_df)} {equity_type} equity schemes on a balanced 6-axis DNA scorecard (45–99 scale); "
            f"compare individual pillar scores to match each fund's DNA to your risk tolerance."
        ),
    }
    return dna_df, notes


def compare_funds_dna(scheme_codes: list[int], equity_type: str = "Diversified") -> dict:
    """
    Returns head-to-head 6-Axis Radar payload and plain-English Graph Summary
    for 2 to 4 selected Mutual Fund schemes.
    """
    dna_df, base_notes = compute_fund_dna_scores(equity_type=equity_type)
    sub = dna_df[dna_df["SchemeCode"].isin(scheme_codes)].copy()
    if sub.empty:
        return {}

    radar_series = []
    for _, r in sub.iterrows():
        radar_series.append({
            "SchemeCode": int(r["SchemeCode"]),
            "AMC": r["AMC"],
            "SchemeName": r["SchemeName"],
            "Overall_DNA_Rating": float(r["Overall_DNA_Rating"]),
            "DNA_Profile_Tag": r["DNA_Profile_Tag"],
            "axes": [DNA_AXIS_LABELS[a] for a in DNA_AXES],
            "values": [float(r[a]) for a in DNA_AXES],
        })

    # Identify pillar winners across the selected funds
    pillar_winners = {}
    for axis in DNA_AXES:
        best_row = sub.sort_values(axis, ascending=False).iloc[0]
        pillar_winners[DNA_AXIS_LABELS[axis]] = f"{best_row['SchemeName']} ({best_row[axis]})"

    leader = sub.sort_values("Overall_DNA_Rating", ascending=False).iloc[0]
    safest = sub.sort_values("Downside_Shield_Score", ascending=False).iloc[0]

    return {
        "radar_series": radar_series,
        "comparison_table": sub[["AMC", "Tier", "SchemeName", "Overall_DNA_Rating", "DNA_Profile_Tag"] + DNA_AXES],
        "pillar_winners": pillar_winners,
        "notes": {
            **base_notes,
            "graph_summary": (
                f"Head-to-Head DNA Radar across {len(sub)} funds: {leader['SchemeName']} leads Overall DNA "
                f"({leader['Overall_DNA_Rating']}/99 — {leader['DNA_Profile_Tag']}), while {safest['SchemeName']} "
                f"provides the strongest Downside Shield ({safest['Downside_Shield_Score']}/99)."
            ),
        },
    }


if __name__ == "__main__":
    print("🧬 Testing Module 6 (fund_dna_radar.py): 6-Axis Normalized Fund DNA Radar (45–99 Scale)...")
    dna_df, notes = compute_fund_dna_scores(equity_type="Diversified")

    cols = ["AMC", "Tier", "SchemeName", "Overall_DNA_Rating", "DNA_Profile_Tag"] + DNA_AXES
    print("\n🏆 Top 10 Diversified Funds by Overall 6-Axis Fund DNA Rating:")
    print(dna_df[cols].head(10).to_string(index=False))

    print("\n🏛️  Quantum AMC & Boutique Peers DNA Profile:")
    boutiques = dna_df[dna_df["Tier"] != "Top 5 Giant"]
    print(boutiques[cols].head(12).to_string(index=False))

    print(f"\n💡 Key Insight:\n   {notes['key_insight']}")

    # Run a 4-Fund Head-to-Head Radar Comparison (Quantum Value vs PPFAS vs HDFC Flexi Cap vs Helios Flexi Cap)
    target_kws = ["Quantum Value", "Parag Parikh Flexi Cap", "HDFC Flexi Cap", "Helios Flexi Cap"]
    picked_codes = []
    for kw in target_kws:
        m = dna_df[dna_df["SchemeName"].str.contains(kw, case=False, na=False)]
        if not m.empty:
            picked_codes.append(int(m.iloc[0]["SchemeCode"]))

    comp = compare_funds_dna(picked_codes, equity_type="Diversified")
    print(f"\n🕸️  4-Fund Head-to-Head DNA Radar Comparison:")
    print(comp["comparison_table"].to_string(index=False))
    print("\n🥇 Pillar-by-Pillar Winners:")
    for pillar, winner in comp["pillar_winners"].items():
        print(f"   • {pillar:<26}: {winner}")
    print(f"\n📊 Graph Summary:\n   {comp['notes']['graph_summary']}")