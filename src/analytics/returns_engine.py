"""
Analytics Module 1 of 7: Multi-Horizon Trailing Returns & Rolling Consistency Engine
- Strictly evaluates Fund Manager / NAV performance (Time-Weighted)
- SEBI-compliant horizons: 1M, 3M, 6M, YTD (Absolute %) & 1Y, 3Y, 5Y, Since 2019 (CAGR %)
- Computes Rolling 1Y (252d) & Rolling 3Y (756d) return series and consistency metrics
"""

from pathlib import Path
import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"


def _lookup_nav_on_or_before(
    dates: pd.Series, navs: pd.Series, target_date: pd.Timestamp, max_gap_days: int = 12
) -> float | None:
    """Holiday-safe NAV lookup: snaps to nearest prior NSE trading day within tolerance."""
    eligible = dates <= target_date
    if not eligible.any():
        earliest = dates.iloc[0]
        if (earliest - target_date).days <= 5:
            return float(navs.iloc[0])
        return None
    idx = eligible[eligible].index[-1]
    found_date = dates.loc[idx]
    if (target_date - found_date).days > max_gap_days:
        return None
    return float(navs.loc[idx])


def compute_multi_horizon_returns(equity_type: str = "Diversified") -> tuple[pd.DataFrame, dict]:
    """
    Computes 1M, 3M, 6M, YTD (Absolute %) and 1Y, 3Y, 5Y, Since 2019 (CAGR %)
    plus Rolling 1Y consistency across schemes matching equity_type
    ('Diversified', 'Sectoral/Thematic', or 'All').
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    where_clause = "" if equity_type == "All" else f"WHERE EquityType = '{equity_type}'"
    nav_df = con.execute(f"""
        SELECT Date, SchemeCode, SchemeName, AMC, Tier, SEBICategory, EquityType, NAV
        FROM fact_daily_nav
        {where_clause}
        ORDER BY SchemeCode, Date
    """).df()
    con.close()

    if nav_df.empty:
        return pd.DataFrame(), {}

    nav_df["Date"] = pd.to_datetime(nav_df["Date"])
    rows = []

    for code, grp in nav_df.groupby("SchemeCode", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        dates = grp["Date"]
        navs = grp["NAV"]

        latest_dt = dates.iloc[-1]
        latest_nav = float(navs.iloc[-1])
        start_dt = dates.iloc[0]
        start_nav = float(navs.iloc[0])
        span_years = max((latest_dt - start_dt).days / 365.25, 0.01)

        def abs_ret(months: int) -> float | None:
            past = _lookup_nav_on_or_before(dates, navs, latest_dt - pd.DateOffset(months=months))
            return round(((latest_nav / past) - 1.0) * 100.0, 2) if past and past > 0 else None

        def cagr_ret(yrs: int) -> float | None:
            past = _lookup_nav_on_or_before(dates, navs, latest_dt - pd.DateOffset(years=yrs))
            return round((((latest_nav / past) ** (1.0 / yrs)) - 1.0) * 100.0, 2) if past and past > 0 else None

        prev_yr_end = pd.Timestamp(year=latest_dt.year - 1, month=12, day=31)
        ytd_nav = _lookup_nav_on_or_before(dates, navs, prev_yr_end)
        ret_ytd = round(((latest_nav / ytd_nav) - 1.0) * 100.0, 2) if ytd_nav and ytd_nav > 0 else None

        if span_years >= 1.0:
            ret_inc = round((((latest_nav / start_nav) ** (1.0 / span_years)) - 1.0) * 100.0, 2)
        else:
            ret_inc = round(((latest_nav / start_nav) - 1.0) * 100.0, 2)

        roll_1y = ((navs / navs.shift(252)) - 1.0) * 100.0
        roll_1y_valid = roll_1y.dropna()
        med_roll_1y = round(float(roll_1y_valid.median()), 2) if len(roll_1y_valid) >= 20 else None
        pct_beat_12 = round(float((roll_1y_valid >= 12.0).mean() * 100.0), 1) if len(roll_1y_valid) >= 20 else None

        rows.append({
            "SchemeCode": int(code),
            "AMC": grp["AMC"].iloc[0],
            "Tier": grp["Tier"].iloc[0],
            "SchemeName": grp["SchemeName"].iloc[0],
            "SEBICategory": grp["SEBICategory"].iloc[0],
            "EquityType": grp["EquityType"].iloc[0],
            "LatestNAV": round(latest_nav, 2),
            "Ret_1M_Pct": abs_ret(1),
            "Ret_3M_Pct": abs_ret(3),
            "Ret_6M_Pct": abs_ret(6),
            "Ret_YTD_Pct": ret_ytd,
            "CAGR_1Y_Pct": cagr_ret(1),
            "CAGR_3Y_Pct": cagr_ret(3),
            "CAGR_5Y_Pct": cagr_ret(5),
            "CAGR_Since2019_Pct": ret_inc,
            "Median_Roll1Y_Pct": med_roll_1y,
            "Roll1Y_Beat12Pct_Rate": pct_beat_12,
        })

    matrix_df = pd.DataFrame(rows).sort_values(
        ["CAGR_3Y_Pct", "CAGR_1Y_Pct"], ascending=[False, False], na_position="last"
    ).reset_index(drop=True)

    valid_3y = matrix_df.dropna(subset=["CAGR_3Y_Pct"])
    top_3y = valid_3y.iloc[0] if not valid_3y.empty else matrix_df.iloc[0]
    med_3y = round(float(valid_3y["CAGR_3Y_Pct"].median()), 2) if not valid_3y.empty else 0.0

    notes = {
        "finance_context": (
            "Per SEBI performance disclosure norms, periods under 1 year (1M, 3M, 6M, YTD) are strictly reported as "
            "Absolute Returns (never annualized), while periods >= 1 year (1Y, 3Y, 5Y) use Compounded Annualized "
            "Growth Rate (CAGR). Median Rolling 1Y Return removes start-date luck."
        ),
        "ds_methodology": (
            "Holiday-Safe Point-in-Time Snapping + Rolling Window Distributions: Lookbacks snap to the nearest prior "
            "NSE trading day within 12 calendar days, returning clean NaN for younger boutique schemes (<5Y history)."
        ),
        "key_insight": (
            f"Across {len(matrix_df)} {equity_type} equity schemes: Median 3Y CAGR is {med_3y}%. "
            f"Top 3Y compounder: {top_3y['SchemeName']} ({top_3y['AMC']}) at {top_3y['CAGR_3Y_Pct']}% CAGR "
            f"(1Y: {top_3y['CAGR_1Y_Pct']}%, Median Rolling 1Y: {top_3y['Median_Roll1Y_Pct']}%)."
        ),
        "table_summary": (
            f"Evaluated {len(matrix_df)} {equity_type} Direct-Growth schemes across 8 horizons; "
            f"younger funds with <5Y history cleanly show NaN for 5Y CAGR while retaining full short-term metrics."
        ),
    }
    return matrix_df, notes


def get_scheme_rolling_returns(scheme_code: int) -> tuple[pd.DataFrame, dict]:
    """
    Returns daily Rolling 1Y (252 trading days) and Rolling 3Y CAGR (756 trading days)
    time-series plus summary statistics for a single Mutual Fund scheme vs. Nifty 50.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT
            n.Date, n.SchemeName, n.AMC, n.NAV,
            b.Close AS Nifty50_Close
        FROM fact_daily_nav n
        LEFT JOIN fact_nse_benchmarks b
          ON n.Date = b.Date AND b.IndexName = 'Nifty 50'
        WHERE n.SchemeCode = ?
        ORDER BY n.Date
    """, [scheme_code]).df()
    con.close()

    if df.empty or len(df) < 260:
        return pd.DataFrame(), {}

    df["Date"] = pd.to_datetime(df["Date"])
    df["Rolling_1Y_Pct"] = (((df["NAV"] / df["NAV"].shift(252)) - 1.0) * 100.0).round(2)
    df["Nifty50_Roll1Y_Pct"] = (((df["Nifty50_Close"] / df["Nifty50_Close"].shift(252)) - 1.0) * 100.0).round(2)
    df["Rolling_3Y_CAGR_Pct"] = ((((df["NAV"] / df["NAV"].shift(756)) ** (1.0 / 3.0)) - 1.0) * 100.0).round(2)

    valid_1y = df["Rolling_1Y_Pct"].dropna()
    valid_3y = df["Rolling_3Y_CAGR_Pct"].dropna()
    beat_nifty = (df["Rolling_1Y_Pct"] > df["Nifty50_Roll1Y_Pct"]).dropna()

    summary = {
        "SchemeCode": int(scheme_code),
        "SchemeName": df["SchemeName"].iloc[0],
        "AMC": df["AMC"].iloc[0],
        "Roll1Y_Median_Pct": round(float(valid_1y.median()), 2),
        "Roll1Y_Min_Pct": round(float(valid_1y.min()), 2),
        "Roll1Y_Max_Pct": round(float(valid_1y.max()), 2),
        "Roll1Y_Beat12Pct_Rate": round(float((valid_1y >= 12.0).mean() * 100.0), 1),
        "Roll1Y_BeatNifty50_Rate": round(float(beat_nifty.mean() * 100.0), 1) if len(beat_nifty) else None,
        "Roll3Y_Median_CAGR_Pct": round(float(valid_3y.median()), 2) if len(valid_3y) >= 20 else None,
        "graph_summary": (
            f"Across {len(valid_1y):,} daily rolling 1-year windows, {df['SchemeName'].iloc[0]} delivered a "
            f"median 1Y return of {valid_1y.median():.2f}% (range: {valid_1y.min():.1f}% to {valid_1y.max():.1f}%) "
            f"and beat Nifty 50 in {beat_nifty.mean()*100:.1f}% of all rolling 1-year holding periods."
        ),
    }

    out_df = df[["Date", "NAV", "Rolling_1Y_Pct", "Nifty50_Roll1Y_Pct", "Rolling_3Y_CAGR_Pct"]].dropna(
        subset=["Rolling_1Y_Pct"]
    ).reset_index(drop=True)
    out_df["Date"] = out_df["Date"].dt.strftime("%Y-%m-%d")
    return out_df, summary


if __name__ == "__main__":
    print("📈 Testing Module 1 (returns_engine.py): Multi-Horizon & Rolling Returns...")
    mat_df, notes = compute_multi_horizon_returns(equity_type="Diversified")

    cols = ["AMC", "Tier", "SchemeName", "Ret_1M_Pct", "Ret_3M_Pct", "CAGR_1Y_Pct", "CAGR_3Y_Pct", "CAGR_5Y_Pct", "Median_Roll1Y_Pct"]
    print("\n🏆 Top 5 Diversified Schemes (3Y CAGR):")
    print(mat_df[cols].head(5).to_string(index=False))
    print(f"\n💡 Key Insight: {notes['key_insight']}")

    # Inspect Rolling 1Y/3Y Consistency vs Nifty 50 on Parag Parikh Flexi Cap or top scheme
    ppfas = mat_df[mat_df["AMC"] == "PPFAS MF"]
    sample_code = int(ppfas.iloc[0]["SchemeCode"]) if not ppfas.empty else int(mat_df.iloc[0]["SchemeCode"])
    roll_df, roll_sum = get_scheme_rolling_returns(sample_code)
    print(f"\n🔄 Rolling Consistency vs. Nifty 50 ({roll_sum['SchemeName']}):")
    for k in ("Roll1Y_Median_Pct", "Roll1Y_Min_Pct", "Roll1Y_Max_Pct", "Roll1Y_Beat12Pct_Rate", "Roll1Y_BeatNifty50_Rate", "Roll3Y_Median_CAGR_Pct"):
        print(f"   • {k:<26}: {roll_sum[k]}")
    print(f"\n📊 Graph Summary: {roll_sum['graph_summary']}")