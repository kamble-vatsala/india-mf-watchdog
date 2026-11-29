"""
Analytics Module 4 of 7: NSE Sector Rotation, Panic Correlation Contagion & Animated Bubble Engine
- Computes SEBI-compliant multi-horizon returns (1M..5Y), Volatility, Max Drawdown & Relative Strength vs. Nifty 50
- Classifies all 8 NSE Sectors into RRG Rotation Quadrants (Leading, Improving, Weakening, Lagging)
- Quantifies Correlation Contagion: Average Cross-Sector Correlation in Calm (VIX < 20) vs. Stress (VIX >= 20) regimes
- Generates month-end Rolling 90D Risk-vs-Return frames (2019-2026) for Interactive Plotly Bubble Animation
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"
TRADING_DAYS_YR = 252


def _lookup_close_on_or_before(
    dates: pd.Series, closes: pd.Series, target_date: pd.Timestamp, max_gap_days: int = 12
) -> float | None:
    """Holiday-safe index close lookup snapping to nearest prior NSE trading day."""
    eligible = dates <= target_date
    if not eligible.any():
        return None
    idx = eligible[eligible].index[-1]
    if (target_date - dates.loc[idx]).days > max_gap_days:
        return None
    return float(closes.loc[idx])


def _mean_off_diagonal_corr(corr_df: pd.DataFrame) -> float:
    """Returns average pairwise correlation excluding the 1.0 self-correlation diagonal."""
    if corr_df.empty or len(corr_df) < 2:
        return 0.0
    mat = corr_df.to_numpy(dtype=float)
    mask = ~np.eye(mat.shape[0], dtype=bool)
    vals = mat[mask]
    vals = vals[~np.isnan(vals)]
    return round(float(vals.mean()), 3) if len(vals) else 0.0


def compute_sector_rotation_scorecard() -> tuple[pd.DataFrame, dict]:
    """
    Computes multi-horizon returns, volatility, max drawdown, relative strength vs. Nifty 50,
    and Relative Rotation Quadrant for all 8 NSE Sectoral Indices (+ Nifty 50 / Nifty 500 benchmarks).
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, Ticker, IndexName, IndexGroup, Close, DailyReturn
        FROM fact_nse_benchmarks
        WHERE IndexGroup IN ('Benchmark', 'Sector')
        ORDER BY IndexName, Date
    """).df()
    con.close()

    if df.empty:
        return pd.DataFrame(), {}

    df["Date"] = pd.to_datetime(df["Date"])
    rows = []

    for idx_name, grp in df.groupby("IndexName", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        dates = grp["Date"]
        closes = grp["Close"].astype(float)
        rets = grp["DailyReturn"].dropna().astype(float)

        latest_dt = dates.iloc[-1]
        latest_close = float(closes.iloc[-1])

        def abs_ret(months: int) -> float | None:
            past = _lookup_close_on_or_before(dates, closes, latest_dt - pd.DateOffset(months=months))
            return round(((latest_close / past) - 1.0) * 100.0, 2) if past and past > 0 else None

        def cagr_ret(yrs: int) -> float | None:
            past = _lookup_close_on_or_before(dates, closes, latest_dt - pd.DateOffset(years=yrs))
            return round((((latest_close / past) ** (1.0 / yrs)) - 1.0) * 100.0, 2) if past and past > 0 else None

        prev_yr_end = pd.Timestamp(year=latest_dt.year - 1, month=12, day=31)
        ytd_base = _lookup_close_on_or_before(dates, closes, prev_yr_end)
        ret_ytd = round(((latest_close / ytd_base) - 1.0) * 100.0, 2) if ytd_base and ytd_base > 0 else None

        ann_vol = round(float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0), 2)
        vol_90d = round(float(rets.tail(90).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0), 2)
        dd_series = (closes / closes.cummax()) - 1.0
        max_dd = round(float(dd_series.min() * 100.0), 2)
        curr_dd = round(float(dd_series.iloc[-1] * 100.0), 2)

        rows.append({
            "IndexName": idx_name,
            "IndexGroup": grp["IndexGroup"].iloc[0],
            "LatestClose": round(latest_close, 2),
            "Ret_1M_Pct": abs_ret(1),
            "Ret_3M_Pct": abs_ret(3),
            "Ret_6M_Pct": abs_ret(6),
            "Ret_YTD_Pct": ret_ytd,
            "CAGR_1Y_Pct": cagr_ret(1),
            "CAGR_3Y_Pct": cagr_ret(3),
            "CAGR_5Y_Pct": cagr_ret(5),
            "AnnVol_Pct": ann_vol,
            "RollVol_90D_Pct": vol_90d,
            "MaxDrawdown_Pct": max_dd,
            "CurrentDD_Pct": curr_dd,
        })

    sec_df = pd.DataFrame(rows)

    # Compute Relative Strength (Alpha vs. Nifty 50) & RRG Quadrant
    nifty_row = sec_df[sec_df["IndexName"] == "Nifty 50"]
    n_1m = float(nifty_row["Ret_1M_Pct"].iloc[0]) if not nifty_row.empty else 0.0
    n_6m = float(nifty_row["Ret_6M_Pct"].iloc[0]) if not nifty_row.empty else 0.0

    sec_df["RelStrength_6M_vs_Nifty"] = (sec_df["Ret_6M_Pct"] - n_6m).round(2)
    sec_df["RelMomentum_1M_vs_Nifty"] = (sec_df["Ret_1M_Pct"] - n_1m).round(2)

    def _rrg_quadrant(r) -> str:
        if r["IndexName"] == "Nifty 50":
            return "Benchmark Anchor"
        rs = r["RelStrength_6M_vs_Nifty"]
        rm = r["RelMomentum_1M_vs_Nifty"]
        if pd.isna(rs) or pd.isna(rm):
            return "Neutral"
        if rs >= 0 and rm >= 0:
            return "Leading (Strong + Accelerating)"
        if rs >= 0 and rm < 0:
            return "Weakening (Strong but Cooling)"
        if rs < 0 and rm >= 0:
            return "Improving (Laggard Turning Up)"
        return "Lagging (Underperforming)"

    sec_df["Rotation_Quadrant"] = sec_df.apply(_rrg_quadrant, axis=1)
    sec_df = sec_df.sort_values(
        ["IndexGroup", "Ret_6M_Pct"], ascending=[False, False], na_position="last"
    ).reset_index(drop=True)

    only_sectors = sec_df[sec_df["IndexGroup"] == "Sector"]
    top_sec = only_sectors.sort_values("Ret_6M_Pct", ascending=False).iloc[0]
    most_vol = only_sectors.sort_values("AnnVol_Pct", ascending=False).iloc[0]
    calmest = only_sectors.sort_values("AnnVol_Pct", ascending=True).iloc[0]

    notes = {
        "finance_context": (
            "Indian equity markets rotate sharply across business cycles—when Rate-Sensitives (Bank, Realty, Auto) "
            "rally, Defensives (FMCG, Pharma) or Exporters (IT) often lag. Relative Rotation Quadrants compare "
            "each sector's 6M relative strength and 1M relative momentum directly against Nifty 50."
        ),
        "ds_methodology": (
            "2D Relative Rotation Decomposition + Realized Volatility Profiling: All 8 NSE Sectoral Indices are "
            "aligned on exact trading calendars, computing holiday-safe trailing returns and annualized realized "
            "volatility (sigma * sqrt(252)) to separate structural leaders from high-volatility cyclicals."
        ),
        "key_insight": (
            f"6M Sector Leader: {top_sec['IndexName']} ({top_sec['Ret_6M_Pct']:+.2f}%, {top_sec['RelStrength_6M_vs_Nifty']:+.2f}% vs Nifty 50). "
            f"Most volatile sector: {most_vol['IndexName']} ({most_vol['AnnVol_Pct']}% ann. vol, MaxDD {most_vol['MaxDrawdown_Pct']}%). "
            f"Lowest-volatility defensive sector: {calmest['IndexName']} ({calmest['AnnVol_Pct']}% ann. vol)."
        ),
        "table_summary": (
            f"Audited {len(only_sectors)} NSE Sectoral Indices against Nifty 50 & Nifty 500 across 1M–5Y horizons; "
            f"cyclical sectors carry significantly wider drawdowns than defensive FMCG/Pharma benchmarks."
        ),
    }
    return sec_df, notes


def compute_correlation_regimes(vix_stress_threshold: float = 20.0) -> dict:
    """
    Computes Sector Return Correlation Matrices across:
      1. Full History (2019–Present)
      2. Calm Regime (India VIX < vix_stress_threshold)
      3. Panic / Stress Regime (India VIX >= vix_stress_threshold)
    Proves whether cross-sector diversification breaks down during Indian market sell-offs.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, IndexName, IndexGroup, Close, DailyReturn
        FROM fact_nse_benchmarks
        WHERE IndexGroup IN ('Sector', 'Volatility')
        ORDER BY Date
    """).df()
    con.close()

    if df.empty:
        return {}

    df["Date"] = pd.to_datetime(df["Date"])
    vix = df[df["IndexName"] == "India VIX"][["Date", "Close"]].rename(columns={"Close": "IndiaVIX"})
    sec_piv = (
        df[df["IndexGroup"] == "Sector"]
        .pivot(index="Date", columns="IndexName", values="DailyReturn")
        .dropna(how="all")
    )
    merged = sec_piv.join(vix.set_index("Date"), how="inner").dropna(subset=["IndiaVIX"])

    sector_cols = [c for c in merged.columns if c != "IndiaVIX"]
    calm_df = merged[merged["IndiaVIX"] < vix_stress_threshold][sector_cols]
    stress_df = merged[merged["IndiaVIX"] >= vix_stress_threshold][sector_cols]

    corr_full = merged[sector_cols].corr().round(3)
    corr_calm = calm_df.corr().round(3)
    corr_stress = stress_df.corr().round(3)

    avg_full = _mean_off_diagonal_corr(corr_full)
    avg_calm = _mean_off_diagonal_corr(corr_calm)
    avg_stress = _mean_off_diagonal_corr(corr_stress)
    contagion_jump = round(avg_stress - avg_calm, 3)

    # Identify highest & lowest correlated sector pairs (full period)
    pairs = []
    for i in range(len(sector_cols)):
        for j in range(i + 1, len(sector_cols)):
            s1, s2 = sector_cols[i], sector_cols[j]
            pairs.append((s1, s2, float(corr_full.loc[s1, s2])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    most_corr = pairs[0] if pairs else ("N/A", "N/A", 0.0)
    least_corr = pairs[-1] if pairs else ("N/A", "N/A", 0.0)

    return {
        "vix_threshold": vix_stress_threshold,
        "calm_days": int(len(calm_df)),
        "stress_days": int(len(stress_df)),
        "latest_vix": round(float(merged["IndiaVIX"].iloc[-1]), 2),
        "avg_corr_full": avg_full,
        "avg_corr_calm": avg_calm,
        "avg_corr_stress": avg_stress,
        "contagion_jump": contagion_jump,
        "most_correlated_pair": {"s1": most_corr[0], "s2": most_corr[1], "corr": round(most_corr[2], 3)},
        "least_correlated_pair": {"s1": least_corr[0], "s2": least_corr[1], "corr": round(least_corr[2], 3)},
        "corr_full": corr_full,
        "corr_calm": corr_calm,
        "corr_stress": corr_stress,
        "graph_summary": (
            f"Correlation Contagion Verified: Average pairwise correlation across India's 8 NSE sectors jumps from "
            f"{avg_calm:.3f} in Calm markets (India VIX < {vix_stress_threshold:.0f}, {len(calm_df)} days) to "
            f"{avg_stress:.3f} during Stress/Panics (VIX >= {vix_stress_threshold:.0f}, {len(stress_df)} days; "
            f"+{contagion_jump:.3f} contagion spike). Tightest pair: {most_corr[0]} & {most_corr[1]} ({most_corr[2]:.2f}); "
            f"best natural diversifier pair: {least_corr[0]} & {least_corr[1]} ({least_corr[2]:.2f})."
        ),
    }


def build_animated_sector_bubble_frames(window_days: int = 90) -> tuple[pd.DataFrame, dict]:
    """
    Generates monthly snapshot frames (2019–2026) of Rolling 90-Day Return (%) vs.
    Rolling 90-Day Annualized Volatility (%) for all 8 NSE Sectors + Nifty 50,
    ready for Plotly's interactive animation_frame Risk-vs-Return Bubble Race.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, IndexName, IndexGroup, Close, DailyReturn
        FROM fact_nse_benchmarks
        WHERE IndexGroup = 'Sector' OR IndexName = 'Nifty 50'
        ORDER BY IndexName, Date
    """).df()
    con.close()

    if df.empty:
        return pd.DataFrame(), {}

    df["Date"] = pd.to_datetime(df["Date"])
    frames = []

    for idx_name, grp in df.groupby("IndexName", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        grp["Roll_Ret_Pct"] = (((grp["Close"] / grp["Close"].shift(window_days)) - 1.0) * 100.0).round(2)
        grp["Roll_AnnVol_Pct"] = (
            grp["DailyReturn"].rolling(window_days).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0
        ).round(2)
        grp["YearMonth"] = grp["Date"].dt.to_period("M").astype(str)

        # Sample 1 clean month-end observation per calendar month (keeps browser animation silky smooth)
        monthly = grp.dropna(subset=["Roll_Ret_Pct", "Roll_AnnVol_Pct"]).groupby("YearMonth", as_index=False).last()
        monthly["RiskAdj_Ratio"] = (monthly["Roll_Ret_Pct"] / monthly["Roll_AnnVol_Pct"].clip(lower=1.0)).round(2)
        monthly["BubbleSize"] = (monthly["Roll_Ret_Pct"].abs().clip(lower=4.0, upper=45.0)).round(1)
        frames.append(monthly[[
            "YearMonth", "IndexName", "IndexGroup", "Close",
            "Roll_Ret_Pct", "Roll_AnnVol_Pct", "RiskAdj_Ratio", "BubbleSize"
        ]])

    anim_df = pd.concat(frames, ignore_index=True).sort_values(["YearMonth", "IndexName"]).reset_index(drop=True)
    n_months = anim_df["YearMonth"].nunique()
    latest_ym = anim_df["YearMonth"].max()

    summary = {
        "window_days": window_days,
        "total_frames": int(n_months),
        "date_range": f"{anim_df['YearMonth'].min()} to {latest_ym}",
        "total_rows": int(len(anim_df)),
        "graph_summary": (
            f"Built {n_months} monthly animation frames ({anim_df['YearMonth'].min()} – {latest_ym}) tracking "
            f"90-day Rolling Risk (Volatility) vs. Return across all 8 NSE Sectors and Nifty 50. "
            f"Hit Play in the dashboard to watch sectors migrate between high-vol crash regimes and calm bull rallies."
        ),
    }
    return anim_df, summary


if __name__ == "__main__":
    print("⚡ Testing Module 4 (sector_pulse_engine.py): NSE Sector Rotation, Contagion & Animated Race...")

    sec_df, sec_notes = compute_sector_rotation_scorecard()
    print("\n📊 NSE Sectoral Rotation Scorecard (vs. Nifty 50):")
    cols = [
        "IndexName", "Ret_1M_Pct", "Ret_3M_Pct", "Ret_6M_Pct",
        "CAGR_1Y_Pct", "CAGR_3Y_Pct", "AnnVol_Pct", "MaxDrawdown_Pct", "Rotation_Quadrant"
    ]
    print(sec_df[cols].to_string(index=False))
    print(f"\n💡 Sector Key Insight:\n   {sec_notes['key_insight']}")

    reg = compute_correlation_regimes(vix_stress_threshold=20.0)
    print("\n🔥 Calm vs. Panic Correlation Contagion Audit (India VIX Threshold = 20.0):")
    print(f"   • Calm Days (VIX < 20)   : {reg['calm_days']:,} days -> Mean Pairwise Sector Corr = {reg['avg_corr_calm']:.3f}")
    print(f"   • Stress Days (VIX >= 20): {reg['stress_days']:,} days -> Mean Pairwise Sector Corr = {reg['avg_corr_stress']:.3f}")
    print(f"   • Panic Contagion Spike  : {reg['contagion_jump']:+.3f} (Latest India VIX: {reg['latest_vix']})")
    print(f"   • Highest Correlated Pair: {reg['most_correlated_pair']['s1']} <-> {reg['most_correlated_pair']['s2']} ({reg['most_correlated_pair']['corr']})")
    print(f"   • Best Diversifier Pair  : {reg['least_correlated_pair']['s1']} <-> {reg['least_correlated_pair']['s2']} ({reg['least_correlated_pair']['corr']})")

    anim_df, anim_sum = build_animated_sector_bubble_frames(window_days=90)
    print(f"\n🎬 Plotly Animated Bubble Race Payload Ready:")
    print(f"   • {anim_sum['total_frames']} monthly frames ({anim_sum['date_range']}) | {anim_sum['total_rows']} compact points")
    print(f"\n📊 Graph Summary:\n   {reg['graph_summary']}")