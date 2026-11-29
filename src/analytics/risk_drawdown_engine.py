"""
Analytics Module 3 of 7: Volatility, Underwater Drawdowns, Capture Ratios & Tail Risk (VaR/CVaR)
- Anchored to India's 91-Day GOI T-Bill Risk-Free Yield (5.88% p.a., Nov 2026 CCIL benchmark)
- Computes Annualized Volatility, Downside Deviation, Sharpe, Sortino, Calmar, Beta
- Computes Maximum Drawdown %, Longest Underwater Recovery (Trading Days), Monthly Up/Down Capture
- Computes Non-Parametric Historical 95%/99% VaR and 95% CVaR (Expected Shortfall)
- Provides daily Underwater Drawdown & Rolling 30D/90D Volatility curves vs. Nifty 50
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

# Default Indian Risk-Free Rate: RBI/CCIL 91-Day Treasury Bill Yield (Nov 2026)
DEFAULT_RF_PCT = 5.88
TRADING_DAYS_YR = 252


def _longest_underwater_days(drawdown_series: pd.Series) -> int:
    """Counts the longest consecutive stretch (in trading days) spent below a prior peak."""
    is_underwater = drawdown_series < 0
    if not is_underwater.any():
        return 0
    # Group consecutive underwater streaks
    streak_groups = (~is_underwater).cumsum()
    underwater_lengths = is_underwater.groupby(streak_groups).sum()
    return int(underwater_lengths.max())


def _monthly_capture_ratios(dates: pd.Series, fund_ret: pd.Series, bench_ret: pd.Series) -> tuple[float | None, float | None]:
    """
    Computes Morningstar-standard Upside & Downside Capture Ratios (%)
    using monthly compounded returns vs. Nifty 50.
    """
    tmp = pd.DataFrame({
        "YM": pd.to_datetime(dates).dt.to_period("M"),
        "f": fund_ret.values,
        "b": bench_ret.values,
    }).dropna()

    if len(tmp) < 40:
        return None, None

    monthly = tmp.groupby("YM", as_index=False).agg(
        f_m=("f", lambda s: float(np.prod(1.0 + s) - 1.0)),
        b_m=("b", lambda s: float(np.prod(1.0 + s) - 1.0)),
    )

    up = monthly[monthly["b_m"] > 0]
    down = monthly[monthly["b_m"] < 0]

    up_cap = None
    if len(up) >= 3:
        f_up = (np.prod(1.0 + up["f_m"]) ** (12.0 / len(up))) - 1.0
        b_up = (np.prod(1.0 + up["b_m"]) ** (12.0 / len(up))) - 1.0
        if abs(b_up) > 1e-6:
            up_cap = round((f_up / b_up) * 100.0, 1)

    down_cap = None
    if len(down) >= 3:
        f_dn = (np.prod(1.0 + down["f_m"]) ** (12.0 / len(down))) - 1.0
        b_dn = (np.prod(1.0 + down["b_m"]) ** (12.0 / len(down))) - 1.0
        if abs(b_dn) > 1e-6:
            down_cap = round((f_dn / b_dn) * 100.0, 1)

    return up_cap, down_cap


def compute_risk_drawdown_scorecard(
    equity_type: str = "Diversified",
    risk_free_rate_pct: float = DEFAULT_RF_PCT,
) -> tuple[pd.DataFrame, dict]:
    """
    Computes institutional risk, drawdown, capture, and tail-risk metrics
    across all schemes matching equity_type ('Diversified', 'Sectoral/Thematic', or 'All').
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    where_clause = "" if equity_type == "All" else f"AND n.EquityType = '{equity_type}'"
    df = con.execute(f"""
        SELECT
            n.Date, n.SchemeCode, n.SchemeName, n.AMC, n.Tier,
            n.SEBICategory, n.EquityType, n.NAV, n.DailyReturn AS FundRet,
            b.DailyReturn AS NiftyRet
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

    df["Date"] = pd.to_datetime(df["Date"])
    rf_annual = risk_free_rate_pct / 100.0
    rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS_YR) - 1.0

    rows = []
    for code, grp in df.groupby("SchemeCode", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        if len(grp) < 60:
            continue

        r_f = grp["FundRet"].astype(float)
        r_m = grp["NiftyRet"].astype(float)
        nav = grp["NAV"].astype(float)

        # Annualized geometric return & volatility over aligned trading history
        n_days = len(r_f)
        ann_return = float((nav.iloc[-1] / nav.iloc[0]) ** (TRADING_DAYS_YR / n_days) - 1.0)
        ann_vol = float(r_f.std(ddof=1) * np.sqrt(TRADING_DAYS_YR))

        # Downside deviation relative to daily risk-free hurdle
        downside_diff = np.minimum(r_f - rf_daily, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(TRADING_DAYS_YR))

        sharpe = round((ann_return - rf_annual) / ann_vol, 2) if ann_vol > 1e-6 else None
        sortino = round((ann_return - rf_annual) / downside_dev, 2) if downside_dev > 1e-6 else None

        # Underwater Drawdown & Recovery
        running_peak = nav.cummax()
        dd_series = (nav / running_peak) - 1.0
        max_dd_pct = round(float(dd_series.min()) * 100.0, 2)  # Negative percentage
        current_dd_pct = round(float(dd_series.iloc[-1]) * 100.0, 2)
        longest_uw_days = _longest_underwater_days(dd_series)

        calmar = round((ann_return * 100.0) / abs(max_dd_pct), 2) if abs(max_dd_pct) > 0.1 else None

        # Market Beta vs. Nifty 50
        cov_fm = float(np.cov(r_f, r_m, ddof=1)[0, 1])
        var_m = float(np.var(r_m, ddof=1))
        beta = round(cov_fm / var_m, 2) if var_m > 1e-10 else None

        # Monthly Upside / Downside Capture vs. Nifty 50
        up_cap, down_cap = _monthly_capture_ratios(grp["Date"], r_f, r_m)

        # Non-Parametric Historical VaR (95% & 99%) and Conditional VaR / Expected Shortfall (95%)
        var_95 = float(np.percentile(r_f, 5))
        var_99 = float(np.percentile(r_f, 1))
        tail_95 = r_f[r_f <= var_95]
        cvar_95 = float(tail_95.mean()) if len(tail_95) > 0 else var_95

        rows.append({
            "SchemeCode": int(code),
            "AMC": grp["AMC"].iloc[0],
            "Tier": grp["Tier"].iloc[0],
            "SchemeName": grp["SchemeName"].iloc[0],
            "SEBICategory": grp["SEBICategory"].iloc[0],
            "TradingDays": n_days,
            "AnnReturn_Pct": round(ann_return * 100.0, 2),
            "AnnVolatility_Pct": round(ann_vol * 100.0, 2),
            "Sharpe_Ratio": sharpe,
            "Sortino_Ratio": sortino,
            "Calmar_Ratio": calmar,
            "Beta_vs_Nifty50": beta,
            "MaxDrawdown_Pct": max_dd_pct,
            "CurrentDrawdown_Pct": current_dd_pct,
            "MaxUnderwater_Days": longest_uw_days,
            "UpsideCapture_Pct": up_cap,
            "DownsideCapture_Pct": down_cap,
            "VaR_95_1D_Pct": round(var_95 * 100.0, 2),
            "VaR_99_1D_Pct": round(var_99 * 100.0, 2),
            "CVaR_95_1D_Pct": round(cvar_95 * 100.0, 2),
        })

    score_df = pd.DataFrame(rows).sort_values(
        ["Sortino_Ratio", "Sharpe_Ratio"], ascending=[False, False], na_position="last"
    ).reset_index(drop=True)

    best_sortino = score_df.iloc[0]
    safest_dd = score_df.sort_values("MaxDrawdown_Pct", ascending=False).iloc[0]  # Least negative
    med_vol = round(float(score_df["AnnVolatility_Pct"].median()), 2)
    med_dd = round(float(score_df["MaxDrawdown_Pct"].median()), 2)

    notes = {
        "finance_context": (
            f"Anchored to India's {risk_free_rate_pct:.2f}% RBI 91-Day T-Bill risk-free rate, Sortino Ratio "
            f"improves on Sharpe by penalizing only downside volatility. Downside Capture < 100% proves a fund "
            f"loses less than Nifty 50 during market sell-offs, while 95% CVaR quantifies average 1-day panic losses."
        ),
        "ds_methodology": (
            "Non-Parametric Tail-Risk & Running-Peak Decomposition: Daily NAVs are inner-joined with Nifty 50 on exact "
            "NSE trading dates. Empirical percentiles (VaR/CVaR) avoid Gaussian bell-curve assumptions, while monthly "
            "compounded regimes produce institutional Upside/Downside Capture ratios."
        ),
        "key_insight": (
            f"Across {len(score_df)} {equity_type} funds: Median Annualized Volatility is {med_vol}% and Median Max "
            f"Drawdown is {med_dd}%. Top downside-adjusted performer: {best_sortino['SchemeName']} ({best_sortino['AMC']}) "
            f"with Sortino {best_sortino['Sortino_Ratio']} & Downside Capture {best_sortino['DownsideCapture_Pct']}%. "
            f"Shallowest historical crash: {safest_dd['SchemeName']} ({safest_dd['MaxDrawdown_Pct']}%)."
        ),
        "table_summary": (
            f"Ranked {len(score_df)} {equity_type} schemes by Sortino Ratio (Rf = {risk_free_rate_pct:.2f}%). "
            f"Compare DownsideCapture_Pct (< 85% = strong crash cushion) and MaxUnderwater_Days before selecting high-return funds."
        ),
    }
    return score_df, notes


def get_scheme_risk_timeseries(scheme_code: int) -> tuple[pd.DataFrame, dict]:
    """
    Returns daily Underwater Drawdown Curve (Fund vs. Nifty 50) and
    Rolling 30-Day / 90-Day Annualized Volatility time-series for interactive Plotly charts.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT
            n.Date, n.SchemeName, n.AMC, n.NAV, n.DailyReturn AS FundRet,
            b.Close AS Nifty50, b.DailyReturn AS NiftyRet
        FROM fact_daily_nav n
        INNER JOIN fact_nse_benchmarks b
          ON n.Date = b.Date AND b.IndexName = 'Nifty 50'
        WHERE n.SchemeCode = ?
        ORDER BY n.Date
    """, [scheme_code]).df()
    con.close()

    if df.empty or len(df) < 35:
        return pd.DataFrame(), {}

    df["Date"] = pd.to_datetime(df["Date"])
    df["Fund_Drawdown_Pct"] = (((df["NAV"] / df["NAV"].cummax()) - 1.0) * 100.0).round(2)
    df["Nifty_Drawdown_Pct"] = (((df["Nifty50"] / df["Nifty50"].cummax()) - 1.0) * 100.0).round(2)

    df["RollVol_30D_Pct"] = (df["FundRet"].rolling(30).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0).round(2)
    df["RollVol_90D_Pct"] = (df["FundRet"].rolling(90).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0).round(2)
    df["Nifty_RollVol_30D_Pct"] = (df["NiftyRet"].rolling(30).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0).round(2)

    scheme_name = df["SchemeName"].iloc[0]
    amc = df["AMC"].iloc[0]
    fund_max_dd = float(df["Fund_Drawdown_Pct"].min())
    nifty_max_dd = float(df["Nifty_Drawdown_Pct"].min())
    worst_dt = df.loc[df["Fund_Drawdown_Pct"].idxmin(), "Date"].strftime("%Y-%m-%d")
    latest_vol30 = float(df["RollVol_30D_Pct"].dropna().iloc[-1])

    summary = {
        "SchemeCode": int(scheme_code),
        "SchemeName": scheme_name,
        "AMC": amc,
        "Fund_MaxDrawdown_Pct": fund_max_dd,
        "Nifty_MaxDrawdown_Pct": nifty_max_dd,
        "WorstDrawdown_Date": worst_dt,
        "Latest_30D_AnnVol_Pct": latest_vol30,
        "graph_summary": (
            f"{scheme_name} ({amc}) recorded a peak-to-trough Max Drawdown of {fund_max_dd:.2f}% on {worst_dt} "
            f"(vs. Nifty 50's {nifty_max_dd:.2f}% over the same horizon), with current 30-day annualized volatility at {latest_vol30:.2f}%."
        ),
    }

    out_df = df[[
        "Date", "Fund_Drawdown_Pct", "Nifty_Drawdown_Pct",
        "RollVol_30D_Pct", "RollVol_90D_Pct", "Nifty_RollVol_30D_Pct"
    ]].copy()
    out_df["Date"] = out_df["Date"].dt.strftime("%Y-%m-%d")
    return out_df, summary


if __name__ == "__main__":
    print("🛡️  Testing Module 3 (risk_drawdown_engine.py): Volatility, Drawdowns, Capture & Tail Risk...")
    score_df, notes = compute_risk_drawdown_scorecard(equity_type="Diversified")

    cols = [
        "AMC", "Tier", "SchemeName", "AnnVolatility_Pct", "Sharpe_Ratio",
        "Sortino_Ratio", "Beta_vs_Nifty50", "MaxDrawdown_Pct",
        "UpsideCapture_Pct", "DownsideCapture_Pct", "CVaR_95_1D_Pct"
    ]
    print("\n🏆 Top 10 Diversified Funds by Sortino Ratio (Downside-Adjusted Efficiency):")
    print(score_df[cols].head(10).to_string(index=False))

    print("\n🏛️  Quantum AMC & Boutique Peers Risk Profile (Diversified):")
    boutiques = score_df[score_df["Tier"] != "Top 5 Giant"]
    print(boutiques[cols].head(12).to_string(index=False))

    print(f"\n💡 Key Insight:\n   {notes['key_insight']}")

    # Inspect Underwater Drawdown & Rolling Vol time-series on Quantum Value Fund
    q_df = score_df[score_df["SchemeName"].str.contains("Quantum Value", case=False, na=False)]
    sample_code = int(q_df.iloc[0]["SchemeCode"]) if not q_df.empty else int(score_df.iloc[0]["SchemeCode"])
    ts_df, ts_sum = get_scheme_risk_timeseries(sample_code)
    print(f"\n📉 Underwater Drawdown & Volatility Trace ({ts_sum['SchemeName']}):")
    print(f"   • Rows generated: {len(ts_df):,} trading days | Worst Trough: {ts_sum['Fund_MaxDrawdown_Pct']}% on {ts_sum['WorstDrawdown_Date']}")
    print(f"   • Current 30D Annualized Vol: {ts_sum['Latest_30D_AnnVol_Pct']}%")
    print(f"\n📊 Graph Summary:\n   {ts_sum['graph_summary']}")