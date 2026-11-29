"""
Analytics Module 7 of 7: Six Sigma Black Belt SPC Control Charts, Capability (Cp/Cpk) & Shock DPMO
- Strictly separates Voice of the Process (Shewhart I-MR UCL/LCL via MR_bar / d2, d2 = 1.128)
  from Voice of the Customer (Investor Daily Risk Tolerance Spec Limits: LSL = -2.50%, USL = +2.50%)
- Builds two SPC Control Charts per scheme:
    1. Daily NAV Return I-MR Control Chart (detects absolute crash/spike shocks & run-rule streaks)
    2. Active Excess Return (Fund - Nifty 50) SPC Chart (detects idiosyncratic tracking-error breaches)
- Computes Process Capability (Cp, Cpk), Downside-Shock DPMO (days < -2.50%), and Six Sigma Level
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

# Shewhart I-MR constant for subgroup size n = 2
D2_IMR = 1.128

# Default Voice of the Customer (VOC) Daily Return Specification Limits (%)
DEFAULT_LSL_PCT = -2.50
DEFAULT_USL_PCT = 2.50


def _estimate_sigma_level(defect_rate: float) -> float:
    """Converts an empirical defect rate (0 to 1) into a Six Sigma level (with standard 1.5σ shift)."""
    if defect_rate <= 0.0:
        return 6.00
    if defect_rate >= 0.9999:
        return 0.00
    z_val = float(norm.ppf(1.0 - defect_rate)) + 1.5
    return round(max(0.0, min(6.0, z_val)), 2)


def _max_run_below_center(series: pd.Series, center_line: float) -> int:
    """Western Electric Run-Rule Check: longest consecutive trading days below the centerline."""
    below = series < center_line
    if not below.any():
        return 0
    groups = (~below).cumsum()
    return int(below.groupby(groups).sum().max())


def compute_spc_capability_scorecard(
    equity_type: str = "Diversified",
    lsl_pct: float = DEFAULT_LSL_PCT,
    usl_pct: float = DEFAULT_USL_PCT,
) -> tuple[pd.DataFrame, dict]:
    """
    Audits every equity scheme matching equity_type on Six Sigma Process Capability (Cp, Cpk),
    3-Sigma Special-Cause Breach Rates, Downside-Shock DPMO (returns < LSL), and Sigma Level.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    where_clause = "" if equity_type == "All" else f"AND n.EquityType = '{equity_type}'"
    df = con.execute(f"""
        SELECT
            n.Date, n.SchemeCode, n.SchemeName, n.AMC, n.Tier, n.SEBICategory,
            n.DailyReturn * 100.0 AS FundRetPct,
            (n.DailyReturn - b.DailyReturn) * 100.0 AS ExcessRetPct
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
        if len(grp) < 60:
            continue

        ret = grp["FundRetPct"].astype(float)
        exc = grp["ExcessRetPct"].astype(float)
        n_obs = len(ret)

        # 1. Voice of the Process (Shewhart I-MR Short-Term Sigma & 3-Sigma Limits)
        mu = float(ret.mean())
        mr_bar = float(ret.diff().abs().dropna().mean())
        sigma_mr = mr_bar / D2_IMR if mr_bar > 1e-8 else float(ret.std(ddof=1))
        sigma_overall = float(ret.std(ddof=1))

        ucl = mu + 3.0 * sigma_mr
        lcl = mu - 3.0 * sigma_mr

        neg_3sig_breaches = int((ret < lcl).sum())
        pos_3sig_breaches = int((ret > ucl).sum())
        total_3sig_breaches = neg_3sig_breaches + pos_3sig_breaches
        breach_rate_pct = round((total_3sig_breaches / n_obs) * 100.0, 2)

        # Active Excess Return (Tracking Difference) 3-Sigma Breaches
        exc_mu = float(exc.mean())
        exc_mr = float(exc.diff().abs().dropna().mean())
        exc_sig = exc_mr / D2_IMR if exc_mr > 1e-8 else float(exc.std(ddof=1))
        exc_breaches = int(((exc < exc_mu - 3.0 * exc_sig) | (exc > exc_mu + 3.0 * exc_sig)).sum())

        # Western Electric Run-Rule (longest streak below mean daily return)
        max_neg_streak = _max_run_below_center(ret, mu)

        # 2. Voice of the Customer (Process Capability Cp, Cpk against ±2.50% daily risk tolerance)
        cp = round((usl_pct - lsl_pct) / (6.0 * sigma_overall), 2) if sigma_overall > 1e-8 else None
        cpu = (usl_pct - mu) / (3.0 * sigma_overall) if sigma_overall > 1e-8 else 0.0
        cpl = (mu - lsl_pct) / (3.0 * sigma_overall) if sigma_overall > 1e-8 else 0.0
        cpk = round(min(cpu, cpl), 2)

        # 3. Downside-Shock Defects (Daily Loss worse than LSL = -2.50%) -> DPMO & Sigma Level
        downside_defects = int((ret < lsl_pct).sum())
        defect_rate = downside_defects / n_obs
        shock_dpmo = round(defect_rate * 1_000_000.0, 1)
        sigma_level = _estimate_sigma_level(defect_rate)

        # Recent 30-Day Control Status (Is the fund currently In-Control or Alerting?)
        recent_30 = ret.tail(30)
        recent_neg_breaches = int((recent_30 < lcl).sum())
        if recent_neg_breaches >= 2:
            status = "OUT OF CONTROL (Recent Crash Breaches)"
        elif recent_neg_breaches == 1:
            status = "WATCH (1 Recent 3σ Dip)"
        elif cpk is not None and cpk >= 0.85:
            status = "IN CONTROL (High Capability)"
        else:
            status = "IN CONTROL (Elevated Volatility)"

        rows.append({
            "SchemeCode": int(code),
            "AMC": grp["AMC"].iloc[0],
            "Tier": grp["Tier"].iloc[0],
            "SchemeName": grp["SchemeName"].iloc[0],
            "SEBICategory": grp["SEBICategory"].iloc[0],
            "TradingDays": n_obs,
            "MeanDailyRet_Pct": round(mu, 4),
            "UCL_3Sigma_Pct": round(ucl, 2),
            "LCL_3Sigma_Pct": round(lcl, 2),
            "Neg_3Sigma_Shocks": neg_3sig_breaches,
            "Tracking_3Sigma_Breaches": exc_breaches,
            "MaxBelowMean_Streak": max_neg_streak,
            "Cp": cp,
            "Cpk": cpk,
            "DownsideDefects_LtLSL": downside_defects,
            "Shock_DPMO": shock_dpmo,
            "Sigma_Level": sigma_level,
            "Recent30D_Status": status,
        })

    spc_df = pd.DataFrame(rows).sort_values(
        ["Cpk", "Shock_DPMO"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)

    most_capable = spc_df.iloc[0]
    least_capable = spc_df.iloc[-1]
    med_cpk = round(float(spc_df["Cpk"].median()), 2)
    med_dpmo = round(float(spc_df["Shock_DPMO"].median()), 1)
    watch_or_ooc = int(spc_df["Recent30D_Status"].str.startswith(("OUT OF CONTROL", "WATCH")).sum())

    notes = {
        "finance_context": (
            f"Six Sigma SPC separates normal equity volatility (Common-Cause Noise) from true structural shocks "
            f"(Special-Cause Breaches beyond ±3σ). Process Capability (Cpk) and Downside-Shock DPMO measure how "
            f"consistently each fund stays inside an investor's daily risk tolerance band ({lsl_pct:.2f}% to +{usl_pct:.2f}%)."
        ),
        "ds_methodology": (
            "Shewhart Individuals & Moving Range (I-MR) Control Charts (sigma_hat = MR_bar / 1.128) applied strictly "
            "to stationary Daily Returns & Active Excess Returns (Fund − Nifty 50). Empirical DPMO counts true "
            "fat-tail downside breaches (< LSL) without assuming Gaussian normality."
        ),
        "key_insight": (
            f"Across {len(spc_df)} {equity_type} schemes: Median Cpk is {med_cpk} and Median Downside-Shock DPMO is "
            f"{med_dpmo:,.1f}. Most stable/capable process: {most_capable['SchemeName']} ({most_capable['AMC']}) "
            f"with Cpk {most_capable['Cpk']} ({most_capable['Sigma_Level']}σ, {most_capable['Shock_DPMO']:,.0f} DPMO). "
            f"Currently {watch_or_ooc} schemes show a 3σ dip within the last 30 trading days."
        ),
        "table_summary": (
            f"Audited {len(spc_df)} {equity_type} funds against ±{usl_pct:.2f}% daily tolerance: higher Cpk and lower "
            f"Shock_DPMO identify funds with far fewer severe single-day crashes (highest volatility tail: {least_capable['SchemeName']})."
        ),
    }
    return spc_df, notes


def get_scheme_spc_control_chart(
    scheme_code: int,
    lookback_days: int = 252,
    lsl_pct: float = DEFAULT_LSL_PCT,
    usl_pct: float = DEFAULT_USL_PCT,
) -> tuple[pd.DataFrame, dict]:
    """
    Generates complete Shewhart I-MR Control Chart time-series for one Mutual Fund scheme
    (covering BOTH Daily NAV Returns and Active Excess Returns vs. Nifty 50) for Plotly Tab 4.
    Limits are calibrated on full history; chart defaults to the most recent `lookback_days` (1Y)
    so recruiters can inspect crisp daily control points without visual crowding.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT
            n.Date, n.SchemeName, n.AMC, n.Tier, n.NAV,
            n.DailyReturn * 100.0 AS FundRetPct,
            b.DailyReturn * 100.0 AS NiftyRetPct,
            (n.DailyReturn - b.DailyReturn) * 100.0 AS ExcessRetPct
        FROM fact_daily_nav n
        INNER JOIN fact_nse_benchmarks b
          ON n.Date = b.Date AND b.IndexName = 'Nifty 50'
        WHERE n.SchemeCode = ? AND n.DailyReturn IS NOT NULL AND b.DailyReturn IS NOT NULL
        ORDER BY n.Date
    """, [scheme_code]).df()
    con.close()

    if df.empty or len(df) < 40:
        return pd.DataFrame(), {}

    df["Date"] = pd.to_datetime(df["Date"])
    ret = df["FundRetPct"].astype(float)
    exc = df["ExcessRetPct"].astype(float)

    # Full-history Shewhart I-MR Calibration (Voice of the Process)
    cl_ret = float(ret.mean())
    sig_ret = float(ret.diff().abs().dropna().mean()) / D2_IMR
    ucl_ret = cl_ret + 3.0 * sig_ret
    lcl_ret = cl_ret - 3.0 * sig_ret

    cl_exc = float(exc.mean())
    sig_exc = float(exc.diff().abs().dropna().mean()) / D2_IMR
    ucl_exc = cl_exc + 3.0 * sig_exc
    lcl_exc = cl_exc - 3.0 * sig_exc

    # Flag every point on full history before slicing display window
    df["CL_Ret"] = round(cl_ret, 3)
    df["UCL_Ret"] = round(ucl_ret, 3)
    df["LCL_Ret"] = round(lcl_ret, 3)
    df["Ret_Signal"] = np.where(
        ret < lcl_ret, "Special-Cause Crash (< LCL)",
        np.where(ret > ucl_ret, "Special-Cause Spike (> UCL)", "In Control")
    )

    df["CL_Excess"] = round(cl_exc, 3)
    df["UCL_Excess"] = round(ucl_exc, 3)
    df["LCL_Excess"] = round(lcl_exc, 3)
    df["Excess_Signal"] = np.where(
        exc < lcl_exc, "Active Lag Breach (< LCL)",
        np.where(exc > ucl_exc, "Active Surge (> UCL)", "In Control")
    )

    # Slice recent lookback window for crisp chart rendering
    chart_df = df.tail(lookback_days).copy().reset_index(drop=True)
    chart_df["Date"] = chart_df["Date"].dt.strftime("%Y-%m-%d")

    win_crash_breaches = int((chart_df["Ret_Signal"] == "Special-Cause Crash (< LCL)").sum())
    win_spike_breaches = int((chart_df["Ret_Signal"] == "Special-Cause Spike (> UCL)").sum())
    win_excess_breaches = int((chart_df["Excess_Signal"] != "In Control").sum())
    win_lsl_defects = int((chart_df["FundRetPct"] < lsl_pct).sum())

    scheme_name = df["SchemeName"].iloc[0]
    amc = df["AMC"].iloc[0]

    summary = {
        "SchemeCode": int(scheme_code),
        "SchemeName": scheme_name,
        "AMC": amc,
        "FullHistory_Days": int(len(df)),
        "ChartWindow_Days": int(len(chart_df)),
        "CL_Ret_Pct": round(cl_ret, 3),
        "UCL_Ret_Pct": round(ucl_ret, 2),
        "LCL_Ret_Pct": round(lcl_ret, 2),
        "UCL_Excess_Pct": round(ucl_exc, 2),
        "LCL_Excess_Pct": round(lcl_exc, 2),
        "Window_CrashBreaches": win_crash_breaches,
        "Window_SpikeBreaches": win_spike_breaches,
        "Window_ExcessBreaches": win_excess_breaches,
        "Window_LSL_Defects": win_lsl_defects,
        "graph_summary": (
            f"Shewhart I-MR Control Chart for {scheme_name} ({amc}) sets 3σ limits at [{lcl_ret:.2f}%, +{ucl_ret:.2f}%] "
            f"(CL = {cl_ret:+.3f}%). Over the last {len(chart_df)} trading days, the fund logged {win_crash_breaches} "
            f"special-cause crash breaches (< LCL), {win_spike_breaches} upside spikes (> UCL), and {win_excess_breaches} "
            f"active tracking-error breaches vs. Nifty 50."
        ),
    }
    return chart_df, summary


if __name__ == "__main__":
    print("📐 Testing Module 7 (spc_risk_control.py): Six Sigma SPC Control Charts, Cp/Cpk & Shock DPMO...")
    spc_df, notes = compute_spc_capability_scorecard(equity_type="Diversified")

    cols = [
        "AMC", "Tier", "SchemeName", "LCL_3Sigma_Pct", "UCL_3Sigma_Pct",
        "Neg_3Sigma_Shocks", "Cp", "Cpk", "Shock_DPMO", "Sigma_Level", "Recent30D_Status"
    ]
    print("\n🏆 Top 10 Most Statistically Stable / Capable Diversified Funds (Ranked by Cpk & Low Shock DPMO):")
    print(spc_df[cols].head(10).to_string(index=False))

    print("\n🏛️  Quantum AMC & Boutique Peers SPC Capability Profile:")
    boutiques = spc_df[spc_df["Tier"] != "Top 5 Giant"]
    print(boutiques[cols].head(12).to_string(index=False))

    print(f"\n💡 Key Insight:\n   {notes['key_insight']}")

    # Inspect 1-Year Shewhart I-MR Chart payload on Quantum Value Fund
    q_df = spc_df[spc_df["SchemeName"].str.contains("Quantum Value", case=False, na=False)]
    sample_code = int(q_df.iloc[0]["SchemeCode"]) if not q_df.empty else int(spc_df.iloc[0]["SchemeCode"])
    chart_df, chart_sum = get_scheme_spc_control_chart(sample_code, lookback_days=252)

    print(f"\n📉 1-Year Shewhart I-MR Control Chart Trace ({chart_sum['SchemeName']}):")
    print(f"   • Daily Return Limits (3σ): LCL = {chart_sum['LCL_Ret_Pct']}% | CL = {chart_sum['CL_Ret_Pct']}% | UCL = +{chart_sum['UCL_Ret_Pct']}%")
    print(f"   • Active Excess Limits (3σ): LCL = {chart_sum['LCL_Excess_Pct']}% | UCL = +{chart_sum['UCL_Excess_Pct']}%")
    print(f"   • Last 252d Events: {chart_sum['Window_CrashBreaches']} crash breaches | {chart_sum['Window_SpikeBreaches']} upside spikes | {chart_sum['Window_ExcessBreaches']} tracking breaches")
    print(f"\n📊 Graph Summary:\n   {chart_sum['graph_summary']}")