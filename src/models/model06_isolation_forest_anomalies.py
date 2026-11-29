"""
Model 6 of 10 (One Model = One File): Unsupervised Isolation Forest NAV & Risk-Anomaly Watchdog
- Paradigm: Unsupervised Tree-Based Multivariate Anomaly Detection (IsolationForest)
- Two Institutional Modes:
    1. Single-Fund Daily NAV Watchdog (75% Chronological Train -> 25% Unseen OOS Anomaly Detection)
       Engineers 6 simultaneous signals (Fund Return, Active Excess Return, CAPM Decoupling Residual,
       5D/20D Vol Surge Ratio, Local 20D Return Z-Score & India VIX 1-Day Jump).
       Benchmarks Multivariate Isolation Forest vs. Univariate 3-Sigma to prove "Hidden Anomaly" capture.
    2. Cross-Sectional Universe Anomaly Radar (Scans all 63 Diversified funds' current 30-day risk behavior
       to flag schemes behaving anomalously right now across the 10-AMC universe).
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

DAILY_ANOMALY_FEATURES = [
    "FundRetPct",
    "ExcessRetPct",
    "Decoupling_Residual_Pct",
    "VolSurge_5_20",
    "Ret_ZScore_20D",
    "VIX_1D_Chg",
]


def _load_macro_daily() -> pd.DataFrame:
    """Loads daily Nifty 50 return (%) and India VIX level/1-day change from DuckDB."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, IndexName, Close, DailyReturn * 100.0 AS RetPct
        FROM fact_nse_benchmarks
        WHERE IndexName IN ('Nifty 50', 'India VIX')
        ORDER BY Date
    """).df()
    con.close()

    df["Date"] = pd.to_datetime(df["Date"])
    n50 = df[df["IndexName"] == "Nifty 50"].sort_values("Date")[["Date", "RetPct"]].rename(columns={"RetPct": "NiftyRetPct"})
    vix = df[df["IndexName"] == "India VIX"].sort_values("Date")[["Date", "Close"]].rename(columns={"Close": "IndiaVIX"})
    vix["VIX_1D_Chg"] = vix["IndiaVIX"] - vix["IndiaVIX"].shift(1)

    macro = pd.merge(n50, vix, on="Date", how="inner").dropna()
    return macro


def _classify_anomaly_root_cause(row: pd.Series) -> str:
    """Translates a multivariate Isolation Forest flag into an actionable financial root cause."""
    f_ret = float(row["FundRetPct"])
    n_ret = float(row["NiftyRetPct"])
    decoup = float(row["Decoupling_Residual_Pct"])
    vix_chg = float(row["VIX_1D_Chg"])
    vol_surge = float(row["VolSurge_5_20"])

    if f_ret < -1.5 and n_ret < -1.5 and vix_chg > 1.0:
        return "Systemic Macro Panic (Market + VIX Shock)"
    if abs(decoup) >= 1.25 and np.sign(f_ret) != np.sign(n_ret):
        return "Idiosyncratic Decoupling (Moved Opposite to Market)"
    if f_ret >= 1.8 and decoup > 0.8:
        return "Positive Alpha Surge (Upside Outlier)"
    if f_ret <= -1.8:
        return "Acute Downside Tail Shock"
    if vol_surge >= 1.75:
        return "Sudden Volatility Regime Spike"
    return "Multivariate Joint Behavioral Anomaly"


def detect_scheme_nav_anomalies(
    scheme_code: int,
    contamination: float = 0.02,
    train_ratio: float = 0.75,
) -> dict:
    """
    Fits an Isolation Forest strictly on the chronological 75% historical baseline of one Mutual Fund
    and scores the unseen 25% OOS window to detect multivariate NAV/tracking/volatility anomalies.
    Compares Multivariate Isolation Forest against Univariate 3-Sigma Z-Score bounds.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    fund_df = con.execute("""
        SELECT Date, SchemeCode, SchemeName, AMC, Tier, SEBICategory, NAV, DailyReturn * 100.0 AS FundRetPct
        FROM fact_daily_nav
        WHERE SchemeCode = ? AND DailyReturn IS NOT NULL
        ORDER BY Date
    """, [scheme_code]).df()
    con.close()

    if fund_df.empty:
        return {}

    fund_df["Date"] = pd.to_datetime(fund_df["Date"])
    macro = _load_macro_daily()
    df = pd.merge(fund_df, macro, on="Date", how="inner").sort_values("Date").reset_index(drop=True)

    if len(df) < 120:
        return {}

    # Engineer strictly causal multivariate features (using only data <= t)
    df["ExcessRetPct"] = df["FundRetPct"] - df["NiftyRetPct"]

    # Estimate baseline Beta strictly on training slice to avoid look-ahead leakage
    split_idx = int(len(df) * train_ratio)
    tr_slice = df.iloc[:split_idx]
    var_n = float(np.var(tr_slice["NiftyRetPct"], ddof=1))
    train_beta = float(np.cov(tr_slice["FundRetPct"], tr_slice["NiftyRetPct"], ddof=1)[0, 1]) / max(var_n, 1e-8)

    df["Decoupling_Residual_Pct"] = df["FundRetPct"] - (train_beta * df["NiftyRetPct"])

    vol5 = df["FundRetPct"].rolling(5).std(ddof=1)
    vol20 = df["FundRetPct"].rolling(20).std(ddof=1)
    df["VolSurge_5_20"] = (vol5 / vol20.clip(lower=0.15)).clip(upper=5.0)

    mean20 = df["FundRetPct"].rolling(20).mean()
    df["Ret_ZScore_20D"] = (df["FundRetPct"] - mean20) / vol20.clip(lower=0.15)

    df = df.dropna(subset=DAILY_ANOMALY_FEATURES).reset_index(drop=True)
    if len(df) < 100:
        return {}

    # Recompute split index cleanly after dropping initial 20-day warm-up rows
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    oos_df = df.iloc[split_idx:].copy()

    # 1. Fit Isolation Forest strictly on training baseline (zero future leakage)
    iso_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(
            n_estimators=200,
            contamination=contamination,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    iso_pipe.fit(train_df[DAILY_ANOMALY_FEATURES])

    # Score full history & unseen OOS window
    raw_scores = iso_pipe.decision_function(df[DAILY_ANOMALY_FEATURES]).astype(np.float64)
    preds = iso_pipe.predict(df[DAILY_ANOMALY_FEATURES])  # -1 = Anomaly, 1 = Normal

    # Convert decision_function into intuitive 0–100 Severity Index (higher = more anomalous)
    s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
    severity_0_100 = np.round((1.0 - (raw_scores - s_min) / max(s_max - s_min, 1e-8)) * 100.0, 1)

    df["Window"] = np.where(df.index < split_idx, "Train Baseline", "Unseen OOS")
    df["ISO_Score"] = np.round(raw_scores, 4)
    df["Anomaly_Severity_0_100"] = severity_0_100
    df["Is_ISO_Anomaly"] = preds == -1

    # 2. Benchmark vs. Univariate 3-Sigma Bounds (calibrated strictly on training baseline)
    tr_mu = float(train_df["FundRetPct"].mean())
    tr_sig = float(train_df["FundRetPct"].std(ddof=1))
    df["Is_Univariate_3Sigma"] = (df["FundRetPct"] < tr_mu - 3.0 * tr_sig) | (df["FundRetPct"] > tr_mu + 3.0 * tr_sig)

    df["Anomaly_Type"] = np.where(df["Is_ISO_Anomaly"], df.apply(_classify_anomaly_root_cause, axis=1), "Normal Trading Day")

    # Audit strictly on the Unseen 25% OOS Window
    oos_eval = df[df["Window"] == "Unseen OOS"].copy()
    iso_oos_cnt = int(oos_eval["Is_ISO_Anomaly"].sum())
    uni_oos_cnt = int(oos_eval["Is_Univariate_3Sigma"].sum())
    both_oos_cnt = int((oos_eval["Is_ISO_Anomaly"] & oos_eval["Is_Univariate_3Sigma"]).sum())
    hidden_multivar_cnt = int((oos_eval["Is_ISO_Anomaly"] & (~oos_eval["Is_Univariate_3Sigma"])).sum())
    oos_rate_pct = round((iso_oos_cnt / max(1, len(oos_eval))) * 100.0, 2)

    # Extract Top Recent OOS Anomalies Log
    oos_anomalies = oos_eval[oos_eval["Is_ISO_Anomaly"]].sort_values("ISO_Score", ascending=True).copy()
    oos_anomalies["DateStr"] = oos_anomalies["Date"].dt.strftime("%Y-%m-%d")
    for c in ("FundRetPct", "NiftyRetPct", "ExcessRetPct", "Decoupling_Residual_Pct", "VolSurge_5_20", "VIX_1D_Chg"):
        oos_anomalies[c] = np.round(oos_anomalies[c].astype(np.float64), 2)

    recent_30_flags = int(df.tail(30)["Is_ISO_Anomaly"].sum())
    latest_row = df.iloc[-1]
    latest_status = "ANOMALY ALERT TODAY" if bool(latest_row["Is_ISO_Anomaly"]) else (
        f"RECENT WATCH ({recent_30_flags} flag(s) in last 30d)" if recent_30_flags > 0 else "CLEAN / NORMAL (0 flags in 30d)"
    )

    benchmark_df = pd.DataFrame([
        {
            "Detector": "Multivariate Isolation Forest (6 Signals)",
            "OOS_Days_Audited": int(len(oos_eval)),
            "OOS_Anomalies_Flagged": iso_oos_cnt,
            "OOS_Alert_Rate_Pct": oos_rate_pct,
            "Hidden_Multivariate_Only": hidden_multivar_cnt,
        },
        {
            "Detector": "Univariate 3-Sigma Z-Score (1 Signal)",
            "OOS_Days_Audited": int(len(oos_eval)),
            "OOS_Anomalies_Flagged": uni_oos_cnt,
            "OOS_Alert_Rate_Pct": round((uni_oos_cnt / max(1, len(oos_eval))) * 100.0, 2),
            "Hidden_Multivariate_Only": 0,
        },
    ])

    scheme_name = str(df["SchemeName"].iloc[0])
    amc = str(df["AMC"].iloc[0])
    worst_oos = oos_anomalies.iloc[0] if not oos_anomalies.empty else None

    timeline_df = df[[
        "Date", "Window", "NAV", "FundRetPct", "NiftyRetPct",
        "Decoupling_Residual_Pct", "Anomaly_Severity_0_100",
        "Is_ISO_Anomaly", "Is_Univariate_3Sigma", "Anomaly_Type"
    ]].copy()
    timeline_df["Date"] = timeline_df["Date"].dt.strftime("%Y-%m-%d")
    for c in ("NAV", "FundRetPct", "NiftyRetPct", "Decoupling_Residual_Pct"):
        timeline_df[c] = np.round(timeline_df[c].astype(np.float64), 2)

    worst_msg = (
        f"Strongest unseen OOS anomaly: {worst_oos['DateStr']} (Fund {worst_oos['FundRetPct']:+.2f}% vs. Nifty "
        f"{worst_oos['NiftyRetPct']:+.2f}%, Severity {worst_oos['Anomaly_Severity_0_100']}/100 — {worst_oos['Anomaly_Type']})."
        if worst_oos is not None else "Zero unseen OOS anomalies detected."
    )

    notes = {
        "finance_context": (
            "Univariate 3-Sigma control charts catch obvious market crashes, but miss subtle multi-dimensional "
            "anomalies—such as a fund dropping sharply while Nifty 50 rallies on a calm day. Isolation Forest "
            "monitors 6 risk/decoupling dimensions simultaneously to flag hidden behavioral shocks early."
        ),
        "ds_methodology": (
            f"Zero-Leakage Chronological Isolation Forest (200 iTrees, contamination={contamination*100:.1f}%): "
            f"Fitted strictly on the first {len(train_df)} trading days (Train Beta = {train_beta:.2f}), then "
            f"evaluated on {len(oos_eval)} unseen OOS trading days. Shorter random-tree isolation paths yield higher severity scores."
        ),
        "key_insight": (
            f"Across {len(oos_eval)} unseen OOS days for {scheme_name} ({amc}), Isolation Forest flagged {iso_oos_cnt} "
            f"multivariate anomalies ({oos_rate_pct}% rate), including {hidden_multivar_cnt} HIDDEN multivariate shocks "
            f"missed by univariate 3-Sigma ({both_oos_cnt} overlapped). {worst_msg}"
        ),
        "graph_summary": (
            f"Anomaly Timeline overlays Isolation Forest Severity (0–100) onto {scheme_name}'s NAV & daily returns: "
            f"current 30-day watchdog status is '{latest_status}'."
        ),
        "table_summary": (
            f"Multivariate Isolation Forest captured {hidden_multivar_cnt} joint decoupling/volatility anomalies in unseen "
            f"OOS data that passed undetected inside traditional univariate ±3σ limits."
        ),
    }

    return {
        "scheme_code": int(scheme_code),
        "scheme_name": scheme_name,
        "amc": amc,
        "train_beta": round(train_beta, 3),
        "train_days": int(len(train_df)),
        "oos_days": int(len(oos_eval)),
        "latest_status": latest_status,
        "recent_30d_flags": recent_30_flags,
        "benchmark_df": benchmark_df,
        "oos_anomalies_df": oos_anomalies[[
            "DateStr", "FundRetPct", "NiftyRetPct", "Decoupling_Residual_Pct",
            "VolSurge_5_20", "VIX_1D_Chg", "Anomaly_Severity_0_100",
            "Is_Univariate_3Sigma", "Anomaly_Type"
        ]].reset_index(drop=True),
        "timeline_df": timeline_df,
        "notes": notes,
    }


def scan_universe_live_anomalies(
    equity_type: str = "Diversified",
    contamination: float = 0.08,
) -> tuple[pd.DataFrame, dict]:
    """
    Cross-Sectional Live Anomaly Scanner across all schemes matching equity_type:
    Extracts each fund's recent 30-trading-day behavioral signature (30D Return, 30D Active Alpha,
    30D Annualized Volatility, Vol-Ratio vs. 120D, Worst 1-Day Drop in 30D, and Active Tracking Error)
    and fits Isolation Forest to spotlight funds behaving unusually RIGHT NOW relative to peer norms.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    where_clause = "" if equity_type == "All" else f"AND n.EquityType = '{equity_type}'"
    df = con.execute(f"""
        SELECT
            n.Date, n.SchemeCode, n.SchemeName, n.AMC, n.Tier, n.SEBICategory, n.NAV,
            n.DailyReturn * 100.0 AS FundRetPct,
            b.DailyReturn * 100.0 AS NiftyRetPct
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
        r30 = grp.tail(30)
        r120 = grp.tail(120)

        ret_30d = float(((r30["NAV"].iloc[-1] / r30["NAV"].iloc[0]) - 1.0) * 100.0)
        nifty_30d = float((np.prod(1.0 + r30["NiftyRetPct"] / 100.0) - 1.0) * 100.0)
        active_30d = ret_30d - nifty_30d

        vol_30d = float(r30["FundRetPct"].std(ddof=1) * np.sqrt(252))
        vol_120d = float(r120["FundRetPct"].std(ddof=1) * np.sqrt(252))
        vol_ratio = vol_30d / max(vol_120d, 1.0)

        worst_1d = float(r30["FundRetPct"].min())
        te_30d = float((r30["FundRetPct"] - r30["NiftyRetPct"]).std(ddof=1) * np.sqrt(252))

        rows.append({
            "SchemeCode": int(code),
            "AMC": grp["AMC"].iloc[0],
            "Tier": grp["Tier"].iloc[0],
            "SchemeName": grp["SchemeName"].iloc[0],
            "SEBICategory": grp["SEBICategory"].iloc[0],
            "Ret_30D_Pct": round(ret_30d, 2),
            "ActiveAlpha_30D_Pct": round(active_30d, 2),
            "Vol_30D_AnnPct": round(vol_30d, 2),
            "VolRatio_30_120": round(vol_ratio, 2),
            "Worst_1D_30D_Pct": round(worst_1d, 2),
            "TrackErr_30D_Pct": round(te_30d, 2),
        })

    snap_df = pd.DataFrame(rows)
    feat_cols = ["Ret_30D_Pct", "ActiveAlpha_30D_Pct", "Vol_30D_AnnPct", "VolRatio_30_120", "Worst_1D_30D_Pct", "TrackErr_30D_Pct"]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(n_estimators=200, contamination=contamination, random_state=42)),
    ])
    pipe.fit(snap_df[feat_cols])
    scores = pipe.decision_function(snap_df[feat_cols]).astype(np.float64)
    flags = pipe.predict(snap_df[feat_cols]) == -1

    s_min, s_max = float(scores.min()), float(scores.max())
    snap_df["Live_Anomaly_Score_0_100"] = np.round((1.0 - (scores - s_min) / max(s_max - s_min, 1e-8)) * 100.0, 1)
    snap_df["Watchdog_Flag"] = np.where(flags, "OUTLIER BEHAVIOR ALERT", "Normal Peer Behavior")

    # Plain-English explanation of WHY each outlier stood out
    med_vol = float(snap_df["Vol_30D_AnnPct"].median())
    med_te = float(snap_df["TrackErr_30D_Pct"].median())
    reasons = []
    for _, r in snap_df.iterrows():
        if r["Watchdog_Flag"] != "OUTLIER BEHAVIOR ALERT":
            reasons.append("Within Normal 30D Peer Band")
        elif r["ActiveAlpha_30D_Pct"] <= -5.0:
            reasons.append("Sharp 30D Active Underperformance")
        elif r["ActiveAlpha_30D_Pct"] >= 5.0:
            reasons.append("Unusual 30D Positive Alpha Surge")
        elif r["Vol_30D_AnnPct"] > med_vol * 1.35:
            reasons.append("Elevated 30D Volatility / Tail Drop")
        elif r["TrackErr_30D_Pct"] > med_te * 1.4:
            reasons.append("High Active Decoupling vs. Nifty 50")
        else:
            reasons.append("Multi-Metric Outlier Profile")
    snap_df["Outlier_Reason"] = reasons

    snap_df = snap_df.sort_values("Live_Anomaly_Score_0_100", ascending=False).reset_index(drop=True)
    alert_cnt = int(flags.sum())
    top_out = snap_df.iloc[0]

    notes = {
        "total_scanned": int(len(snap_df)),
        "outlier_funds_flagged": alert_cnt,
        "table_summary": (
            f"Cross-Sectional Isolation Forest scanned {len(snap_df)} {equity_type} funds over the last 30 trading days: "
            f"flagged {alert_cnt} behavioral outlier schemes (highest severity: {top_out['SchemeName']} at "
            f"{top_out['Live_Anomaly_Score_0_100']}/100 — {top_out['Outlier_Reason']})."
        ),
    }
    return snap_df, notes


if __name__ == "__main__":
    print("🛰️  Testing Model 6 of 10 (model06_isolation_forest_anomalies.py): Isolation Forest NAV & Risk-Anomaly Watchdog...")

    # 1. Cross-Sectional Universe Live Anomaly Scan (Last 30 Trading Days across 63 Diversified Funds)
    uni_df, uni_notes = scan_universe_live_anomalies(equity_type="Diversified", contamination=0.08)
    print(f"\n🚨 1. Cross-Sectional 30-Day Live Anomaly Radar ({uni_notes['outlier_funds_flagged']}/{uni_notes['total_scanned']} Funds Flagged):")
    u_cols = ["AMC", "Tier", "SchemeName", "Ret_30D_Pct", "ActiveAlpha_30D_Pct", "Vol_30D_AnnPct", "Worst_1D_30D_Pct", "Live_Anomaly_Score_0_100", "Outlier_Reason"]
    print(uni_df[u_cols].head(8).to_string(index=False))
    print(f"\n📋 Universe Summary:\n   {uni_notes['table_summary']}")

    # 2. Single-Fund Zero-Leakage Daily NAV Anomaly Watchdog on Quantum Value Fund
    q_match = uni_df[uni_df["SchemeName"].str.contains("Quantum Value", case=False, na=False)]
    target_code = int(q_match.iloc[0]["SchemeCode"]) if not q_match.empty else int(uni_df.iloc[0]["SchemeCode"])
    res = detect_scheme_nav_anomalies(target_code, contamination=0.02)

    print(f"\n🔬 2. Single-Fund Multivariate NAV Watchdog: {res['scheme_name']} ({res['amc']})")
    print(f"   • Chronological Split: {res['train_days']}d Baseline (Train Beta = {res['train_beta']}) -> {res['oos_days']}d Unseen OOS Audit")
    print(f"   • Live 30-Day Watchdog Status: {res['latest_status']}")

    print("\n⚖️  Multivariate Isolation Forest vs. Univariate 3-Sigma Benchmark (Unseen OOS Window):")
    print(res["benchmark_df"].to_string(index=False))

    print("\n📜 Top Unseen OOS Anomalies Detected (Sorted by Severity):")
    if not res["oos_anomalies_df"].empty:
        print(res["oos_anomalies_df"].head(8).to_string(index=False))

    print(f"\n💡 Model 6 Key Insight:\n   {res['notes']['key_insight']}")
    print(f"\n📊 Graph Summary:\n   {res['notes']['graph_summary']}")