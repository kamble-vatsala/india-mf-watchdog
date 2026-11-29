"""
Model 3 of 10 (One Model = One File): Embargoed Calibrated XGBoost + Exact TreeSHAP Drawdown Classifier
- Target: Binary Forward Risk Event — Does the fund suffer a >= 4.0% drawdown within the next 20 trading days?
- Validation: Strict 3-Way Embargoed Chronological Split (65% Train -> 20d Embargo -> 15% Calibration -> 20d Embargo -> 20% OOS Test)
  Eliminates forward-label overlap leakage (Lopez de Prado purged/embargoed methodology).
- Benchmark: Logistic Regression (Linear Baseline) vs. Raw XGBoost vs. Platt-Calibrated XGBoost
  Evaluated on ROC-AUC, PR-AUC (Average Precision), Brier Score Loss & Log Loss
- Explainability (XAI): Exact TreeSHAP via XGBoost native C++ pred_contribs=True (Global OOS + Today's Local Drivers)
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

TRADING_DAYS_YR = 252
DEFAULT_HORIZON_DAYS = 20
DEFAULT_DRAWDOWN_PCT = -4.0

FEATURE_COLS = [
    "Fund_RollVol_20D",
    "Fund_RollVol_60D",
    "Vol_Accel_Ratio",
    "Fund_Mom_20D",
    "Fund_Mom_60D",
    "Dist_From_252D_Peak_Pct",
    "NegDays_Last20D",
    "IndiaVIX_Level",
    "IndiaVIX_5D_Chg",
    "Nifty50_Mom_20D",
    "Nifty50_RollVol_20D",
    "Active_RelMom_20D",
]


def _load_macro_context() -> pd.DataFrame:
    """Loads Nifty 50 and India VIX from DuckDB and engineers strictly causal macro risk features."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, IndexName, Close, DailyReturn
        FROM fact_nse_benchmarks
        WHERE IndexName IN ('Nifty 50', 'India VIX')
        ORDER BY Date
    """).df()
    con.close()

    df["Date"] = pd.to_datetime(df["Date"])
    n50 = df[df["IndexName"] == "Nifty 50"].sort_values("Date").copy()
    vix = df[df["IndexName"] == "India VIX"].sort_values("Date").copy()

    n50["Nifty50_Mom_20D"] = ((n50["Close"] / n50["Close"].shift(20)) - 1.0) * 100.0
    n50["Nifty50_RollVol_20D"] = n50["DailyReturn"].rolling(20).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0

    vix["IndiaVIX_Level"] = vix["Close"].astype(float)
    vix["IndiaVIX_5D_Chg"] = vix["IndiaVIX_Level"] - vix["IndiaVIX_Level"].shift(5)

    macro = pd.merge(
        n50[["Date", "Nifty50_Mom_20D", "Nifty50_RollVol_20D"]],
        vix[["Date", "IndiaVIX_Level", "IndiaVIX_5D_Chg"]],
        on="Date",
        how="inner",
    ).dropna()
    return macro


def _engineer_scheme_features(
    fund_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    drawdown_threshold_pct: float = DEFAULT_DRAWDOWN_PCT,
) -> pd.DataFrame:
    """Engineers 12 causal risk features + forward 20-day drawdown target for one scheme."""
    g = fund_df.sort_values("Date").reset_index(drop=True).copy()
    nav = g["NAV"].astype(float)
    ret = g["DailyReturn"].astype(float)

    g["Fund_RollVol_20D"] = ret.rolling(20).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0
    g["Fund_RollVol_60D"] = ret.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0
    g["Vol_Accel_Ratio"] = g["Fund_RollVol_20D"] / g["Fund_RollVol_60D"].clip(lower=1.0)
    g["Fund_Mom_20D"] = ((nav / nav.shift(20)) - 1.0) * 100.0
    g["Fund_Mom_60D"] = ((nav / nav.shift(60)) - 1.0) * 100.0
    g["Dist_From_252D_Peak_Pct"] = ((nav / nav.rolling(252, min_periods=60).max()) - 1.0) * 100.0
    g["NegDays_Last20D"] = (ret < 0).rolling(20).sum()

    # Forward-looking minimum NAV over [t+1, t+horizon_days] (strictly future target only)
    future_min_nav = nav.iloc[::-1].rolling(horizon_days, min_periods=horizon_days).min().iloc[::-1].shift(-1)
    g["Fwd_MaxDD_Pct"] = ((future_min_nav / nav) - 1.0) * 100.0
    g["Target_Drawdown"] = np.where(
        g["Fwd_MaxDD_Pct"].notna(),
        (g["Fwd_MaxDD_Pct"] <= drawdown_threshold_pct).astype(float),
        np.nan,
    )

    merged = pd.merge(g, macro_df, on="Date", how="inner")
    merged["Active_RelMom_20D"] = merged["Fund_Mom_20D"] - merged["Nifty50_Mom_20D"]
    merged = merged.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    return merged


def _fit_platt_calibrator(raw_probs_cal: np.ndarray, y_cal: np.ndarray):
    """Fits monotonic Platt Sigmoid Calibration on out-of-sample calibration log-odds."""
    if len(np.unique(y_cal)) < 2 or len(y_cal) < 25:
        return None
    clipped = np.clip(raw_probs_cal, 1e-5, 1.0 - 1e-5)
    log_odds = logit(clipped).reshape(-1, 1)
    cal_lr = LogisticRegression(C=10.0, solver="lbfgs")
    cal_lr.fit(log_odds, y_cal)
    return cal_lr


def _apply_platt_calibrator(cal_lr, raw_probs: np.ndarray) -> np.ndarray:
    if cal_lr is None:
        return raw_probs
    clipped = np.clip(raw_probs, 1e-5, 1.0 - 1e-5)
    return cal_lr.predict_proba(logit(clipped).reshape(-1, 1))[:, 1]


def _classify_risk_band(prob_pct: float) -> str:
    if prob_pct >= 40.0:
        return "HIGH ALERT (>=40%)"
    if prob_pct >= 22.0:
        return "ELEVATED WATCH (22%–40%)"
    return "CALM / NORMAL (<22%)"


def _safe_eval_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    p = np.clip(probs, 1e-5, 1.0 - 1e-5)
    has_both = len(np.unique(y_true)) == 2
    return {
        "ROC_AUC": round(float(roc_auc_score(y_true, p)), 4) if has_both else None,
        "PR_AUC": round(float(average_precision_score(y_true, p)), 4) if has_both else None,
        "Brier_Score": round(float(brier_score_loss(y_true, p)), 4),
        "Log_Loss": round(float(log_loss(y_true, p, labels=[0, 1])), 4),
    }


def train_scheme_drawdown_classifier(
    scheme_code: int,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    drawdown_threshold_pct: float = DEFAULT_DRAWDOWN_PCT,
) -> dict:
    """
    Trains & evaluates Logistic Regression vs. Raw XGBoost vs. Platt-Calibrated XGBoost
    on one Mutual Fund using a strict 3-way embargoed chronological split, and computes
    exact TreeSHAP global + latest-day local risk attributions.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    fund_df = con.execute("""
        SELECT Date, SchemeCode, SchemeName, AMC, Tier, SEBICategory, NAV, DailyReturn
        FROM fact_daily_nav
        WHERE SchemeCode = ? AND DailyReturn IS NOT NULL
        ORDER BY Date
    """, [scheme_code]).df()
    con.close()

    if fund_df.empty:
        return {}

    fund_df["Date"] = pd.to_datetime(fund_df["Date"])
    macro_df = _load_macro_context()
    full_df = _engineer_scheme_features(fund_df, macro_df, horizon_days, drawdown_threshold_pct)

    labeled_df = full_df.dropna(subset=["Target_Drawdown"]).reset_index(drop=True)
    if len(labeled_df) < 220:
        return {}

    # Strict 3-Way Embargoed Chronological Split (65% Train | 20d gap | 15% Cal | 20d gap | 20% Test)
    n = len(labeled_df)
    tr_end = int(n * 0.65)
    cal_start = tr_end + horizon_days
    cal_end = int(n * 0.80)
    te_start = cal_end + horizon_days

    if te_start >= n - 25 or cal_start >= cal_end - 20:
        return {}

    train_df = labeled_df.iloc[:tr_end]
    cal_df = labeled_df.iloc[cal_start:cal_end]
    test_df = labeled_df.iloc[te_start:]

    X_train, y_train = train_df[FEATURE_COLS], train_df["Target_Drawdown"].astype(int).values
    X_cal, y_cal = cal_df[FEATURE_COLS], cal_df["Target_Drawdown"].astype(int).values
    X_test, y_test = test_df[FEATURE_COLS], test_df["Target_Drawdown"].astype(int).values

    # 1. Baseline Linear Model: StandardScaler + Logistic Regression
    lr_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, random_state=42))
    lr_pipe.fit(X_train, y_train)
    lr_probs_test = lr_pipe.predict_proba(X_test)[:, 1]

    # 2. Regularized XGBoost Classifier (Shallow trees prevent financial noise memorization)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.80,
        colsample_bytree=0.80,
        min_child_weight=12,
        reg_lambda=5.0,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_clf.fit(X_train, y_train)
    xgb_raw_cal = xgb_clf.predict_proba(X_cal)[:, 1]
    xgb_raw_test = xgb_clf.predict_proba(X_test)[:, 1]

    # 3. Chronological Platt Sigmoid Calibration (fitted strictly on held-out calibration slice)
    platt_lr = _fit_platt_calibrator(xgb_raw_cal, y_cal)
    xgb_cal_test = _apply_platt_calibrator(platt_lr, xgb_raw_test)

    # Benchmark Evaluation Table
    eval_rows = [
        {"Model": "Logistic Regression (Baseline)", **_safe_eval_metrics(y_test, lr_probs_test)},
        {"Model": "XGBoost (Raw Uncalibrated)", **_safe_eval_metrics(y_test, xgb_raw_test)},
        {"Model": "XGBoost + Platt Sigmoid Calibration", **_safe_eval_metrics(y_test, xgb_cal_test)},
    ]
    eval_df = pd.DataFrame(eval_rows).sort_values("Brier_Score", ascending=True).reset_index(drop=True)

    # 4. Exact Native TreeSHAP (Global OOS + Latest Live Trading Day)
    booster = xgb_clf.get_booster()
    shap_test_mat = booster.predict(xgb.DMatrix(X_test, feature_names=FEATURE_COLS), pred_contribs=True)
    shap_test_vals = shap_test_mat[:, :-1]  # Drop last column (base log-odds bias)

    global_shap_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Mean_Abs_SHAP": np.round(np.abs(shap_test_vals).mean(axis=0), 4),
        "Mean_Signed_SHAP": np.round(shap_test_vals.mean(axis=0), 4),
    }).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

    # Live Latest-Day Risk Forecast & Local SHAP Explanation
    latest_row = full_df.iloc[-1:]
    latest_date = latest_row["Date"].iloc[0].strftime("%Y-%m-%d")
    raw_latest_prob = float(xgb_clf.predict_proba(latest_row[FEATURE_COLS])[:, 1][0])
    cal_latest_prob = float(_apply_platt_calibrator(platt_lr, np.array([raw_latest_prob]))[0])
    live_prob_pct = round(cal_latest_prob * 100.0, 1)

    shap_live_vec = booster.predict(xgb.DMatrix(latest_row[FEATURE_COLS], feature_names=FEATURE_COLS), pred_contribs=True)[0]
    base_log_odds = float(shap_live_vec[-1])
    local_shap_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Current_Value": [round(float(latest_row[c].iloc[0]), 2) for c in FEATURE_COLS],
        "SHAP_LogOdds_Impact": np.round(shap_live_vec[:-1], 4),
    })
    local_shap_df["Direction"] = np.where(
        local_shap_df["SHAP_LogOdds_Impact"] > 0, "Increases Crash Risk (+)", "Reduces Crash Risk (-)"
    )
    local_shap_df = local_shap_df.reindex(
        local_shap_df["SHAP_LogOdds_Impact"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)

    # OOS Calibration / Timeline Curve (for Plotly Risk-Probability Timeline Chart in Tab 3)
    oos_timeline_df = pd.DataFrame({
        "Date": test_df["Date"].dt.strftime("%Y-%m-%d").values,
        "NAV": np.round(test_df["NAV"].values, 2),
        "Actual_Drawdown_Event": y_test,
        "Calibrated_Risk_Prob_Pct": np.round(xgb_cal_test * 100.0, 1),
        "Raw_XGB_Prob_Pct": np.round(xgb_raw_test * 100.0, 1),
        "LogReg_Prob_Pct": np.round(lr_probs_test * 100.0, 1),
    })

    scheme_name = str(fund_df["SchemeName"].iloc[0])
    amc = str(fund_df["AMC"].iloc[0])
    base_rate_test = round(float(y_test.mean() * 100.0), 1)
    best_brier_row = eval_df.iloc[0]
    top_global_feat = global_shap_df.iloc[0]
    top_live_feat = local_shap_df.iloc[0]

    notes = {
        "finance_context": (
            f"Rather than guessing noisy next-day price ticks, institutional risk desks forecast forward drawdown regimes—"
            f"specifically the probability of a >= {abs(drawdown_threshold_pct):.1f}% dip within the next {horizon_days} "
            f"trading days (~1 month)—to guide lumpsum staggering and stress preparedness."
        ),
        "ds_methodology": (
            f"Strict 3-Way Embargoed Chronological Split ({len(train_df)} train | {horizon_days}d embargo | "
            f"{len(cal_df)} Platt calibration | {horizon_days}d embargo | {len(test_df)} unseen OOS test days). "
            f"Purging {horizon_days} days between splits eliminates forward-label leakage; Platt Sigmoid scaling "
            f"minimizes Brier Score Loss while native C++ TreeSHAP provides exact additive feature explanations."
        ),
        "key_insight": (
            f"As of {latest_date}, {scheme_name} ({amc}) carries a {live_prob_pct}% calibrated probability of a "
            f"{drawdown_threshold_pct:.1f}% drawdown over the next {horizon_days} trading days [{_classify_risk_band(live_prob_pct)}]. "
            f"Top OOS global risk driver: {top_global_feat['Feature']} (Mean |SHAP| = {top_global_feat['Mean_Abs_SHAP']:.3f}); "
            f"top live driver today: {top_live_feat['Feature']} = {top_live_feat['Current_Value']} ({top_live_feat['Direction']})."
        ),
        "graph_summary": (
            f"Across {len(test_df)} unseen OOS trading days (empirical event rate: {base_rate_test}%), "
            f"{best_brier_row['Model']} achieved the lowest Brier Score ({best_brier_row['Brier_Score']:.4f}, "
            f"ROC-AUC = {best_brier_row['ROC_AUC']}), tracking drawdown clusters transparently via TreeSHAP."
        ),
        "table_summary": (
            f"Evaluated 3 classifiers on unseen OOS test data ({test_df['Date'].min().strftime('%Y-%m-%d')} to "
            f"{test_df['Date'].max().strftime('%Y-%m-%d')}): Platt Sigmoid Calibration aligns tree probabilities "
            f"against true empirical drawdown frequencies."
        ),
    }

    return {
        "scheme_code": int(scheme_code),
        "scheme_name": scheme_name,
        "amc": amc,
        "latest_date": latest_date,
        "live_risk_prob_pct": live_prob_pct,
        "live_risk_band": _classify_risk_band(live_prob_pct),
        "oos_base_rate_pct": base_rate_test,
        "base_prob_pct": round(float(expit(base_log_odds) * 100.0), 1),
        "splits": {
            "train_days": int(len(train_df)),
            "cal_days": int(len(cal_df)),
            "test_days": int(len(test_df)),
            "embargo_days": int(horizon_days),
        },
        "eval_table": eval_df,
        "global_shap": global_shap_df,
        "local_shap_today": local_shap_df,
        "oos_timeline": oos_timeline_df,
        "notes": notes,
    }


def run_universe_drawdown_radar(
    equity_type: str = "Diversified",
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    drawdown_threshold_pct: float = DEFAULT_DRAWDOWN_PCT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Trains a Pooled Cross-Sectional Platt-Calibrated XGBoost across all schemes matching equity_type
    using strict market-wide calendar cutoff dates (zero cross-fund future leakage), then scores
    today's live 20-day drawdown probability and top TreeSHAP risk driver for every fund.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    where_clause = "" if equity_type == "All" else f"AND EquityType = '{equity_type}'"
    nav_df = con.execute(f"""
        SELECT Date, SchemeCode, SchemeName, AMC, Tier, SEBICategory, NAV, DailyReturn
        FROM fact_daily_nav
        WHERE DailyReturn IS NOT NULL
        {where_clause}
        ORDER BY SchemeCode, Date
    """).df()
    con.close()

    if nav_df.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    nav_df["Date"] = pd.to_datetime(nav_df["Date"])
    macro_df = _load_macro_context()

    all_panels = []
    latest_rows = []
    for code, grp in nav_df.groupby("SchemeCode", sort=False):
        if len(grp) < 90:
            continue
        feat_g = _engineer_scheme_features(grp, macro_df, horizon_days, drawdown_threshold_pct)
        if feat_g.empty:
            continue
        latest_rows.append(feat_g.iloc[-1:])
        labeled = feat_g.dropna(subset=["Target_Drawdown"])
        if not labeled.empty:
            all_panels.append(labeled)

    panel_df = pd.concat(all_panels, ignore_index=True).sort_values("Date").reset_index(drop=True)
    live_df = pd.concat(latest_rows, ignore_index=True)

    # Strict market-wide calendar cutoff dates with 20-trading-day embargo gaps
    unique_dates = np.sort(panel_df["Date"].unique())
    n_dt = len(unique_dates)
    d_tr_end = unique_dates[int(n_dt * 0.65)]
    d_cal_start = unique_dates[min(n_dt - 1, int(n_dt * 0.65) + horizon_days)]
    d_cal_end = unique_dates[int(n_dt * 0.80)]
    d_te_start = unique_dates[min(n_dt - 1, int(n_dt * 0.80) + horizon_days)]

    tr = panel_df[panel_df["Date"] <= d_tr_end]
    cal = panel_df[(panel_df["Date"] >= d_cal_start) & (panel_df["Date"] <= d_cal_end)]
    te = panel_df[panel_df["Date"] >= d_te_start]

    X_tr, y_tr = tr[FEATURE_COLS], tr["Target_Drawdown"].astype(int).values
    X_cal, y_cal = cal[FEATURE_COLS], cal["Target_Drawdown"].astype(int).values
    X_te, y_te = te[FEATURE_COLS], te["Target_Drawdown"].astype(int).values

    # Fit Pooled Baseline + XGBoost + Chronological Platt Calibrator
    lr_mod = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, random_state=42)).fit(X_tr, y_tr)
    xgb_mod = xgb.XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.80,
        colsample_bytree=0.80,
        min_child_weight=25,
        reg_lambda=8.0,
        eval_metric="logloss",
        random_state=42,
    ).fit(X_tr, y_tr)

    platt = _fit_platt_calibrator(xgb_mod.predict_proba(X_cal)[:, 1], y_cal)

    p_lr_te = lr_mod.predict_proba(X_te)[:, 1]
    p_raw_te = xgb_mod.predict_proba(X_te)[:, 1]
    p_cal_te = _apply_platt_calibrator(platt, p_raw_te)

    panel_eval_df = pd.DataFrame([
        {"Model": "Pooled Logistic Regression", **_safe_eval_metrics(y_te, p_lr_te)},
        {"Model": "Pooled XGBoost (Raw)", **_safe_eval_metrics(y_te, p_raw_te)},
        {"Model": "Pooled XGBoost + Platt Calibration", **_safe_eval_metrics(y_te, p_cal_te)},
    ]).sort_values("Brier_Score", ascending=True).reset_index(drop=True)

    # Score every fund's latest trading day + extract top local TreeSHAP risk driver
    live_raw = xgb_mod.predict_proba(live_df[FEATURE_COLS])[:, 1]
    live_cal = _apply_platt_calibrator(platt, live_raw)
    shap_live = xgb_mod.get_booster().predict(xgb.DMatrix(live_df[FEATURE_COLS], feature_names=FEATURE_COLS), pred_contribs=True)[:, :-1]

    top_drivers = []
    for i in range(len(live_df)):
        j = int(np.argmax(np.abs(shap_live[i])))
        sign = "+" if shap_live[i, j] > 0 else "-"
        top_drivers.append(f"{FEATURE_COLS[j]} ({sign}{abs(shap_live[i, j]):.2f})")

    radar_df = pd.DataFrame({
        "SchemeCode": live_df["SchemeCode"].astype(int),
        "AMC": live_df["AMC"],
        "Tier": live_df["Tier"],
        "SchemeName": live_df["SchemeName"],
        "SEBICategory": live_df["SEBICategory"],
        "AsOfDate": live_df["Date"].dt.strftime("%Y-%m-%d"),
        "RollVol_20D_Pct": live_df["Fund_RollVol_20D"].round(2),
        "Mom_20D_Pct": live_df["Fund_Mom_20D"].round(2),
        "Drawdown_Risk_20D_Pct": np.round(live_cal * 100.0, 1),
        "Risk_Band": [_classify_risk_band(p * 100.0) for p in live_cal],
        "Top_SHAP_Driver": top_drivers,
    }).sort_values("Drawdown_Risk_20D_Pct", ascending=False).reset_index(drop=True)

    high_cnt = int((radar_df["Drawdown_Risk_20D_Pct"] >= 40.0).sum())
    elev_cnt = int(((radar_df["Drawdown_Risk_20D_Pct"] >= 22.0) & (radar_df["Drawdown_Risk_20D_Pct"] < 40.0)).sum())
    med_prob = round(float(radar_df["Drawdown_Risk_20D_Pct"].median()), 1)
    best_panel = panel_eval_df.iloc[0]

    notes = {
        "panel_train_rows": int(len(tr)),
        "panel_test_rows": int(len(te)),
        "table_summary": (
            f"Pooled Embargoed Panel Model ({len(tr):,} train / {len(te):,} unseen OOS test fund-days; "
            f"Best Brier: {best_panel['Brier_Score']:.4f}, ROC-AUC: {best_panel['ROC_AUC']}): "
            f"Across {len(radar_df)} {equity_type} funds today, Median 20D Crash Risk (>=4% dip) is {med_prob}% "
            f"({high_cnt} High Alert, {elev_cnt} Elevated Watch)."
        ),
    }
    return radar_df, panel_eval_df, notes


if __name__ == "__main__":
    print("🚨 Testing Model 3 of 10 (model03_xgb_drawdown_classifier.py): Calibrated XGBoost + Exact TreeSHAP...")

    # 1. Pooled Market-Wide Embargoed Benchmark & Live Risk Radar
    radar_df, panel_eval, panel_notes = run_universe_drawdown_radar(equity_type="Diversified")
    print(f"\n⚖️  1. Pooled Cross-Sectional Embargoed OOS Benchmark ({panel_notes['panel_train_rows']:,} train / {panel_notes['panel_test_rows']:,} OOS test rows):")
    print(panel_eval.to_string(index=False))

    print("\n🔥 Top 8 Highest 20-Day Drawdown Risk Funds Today (>=4% Dip Probability):")
    r_cols = ["AMC", "Tier", "SchemeName", "RollVol_20D_Pct", "Mom_20D_Pct", "Drawdown_Risk_20D_Pct", "Risk_Band", "Top_SHAP_Driver"]
    print(radar_df[r_cols].head(8).to_string(index=False))

    print("\n🛡️  5 Calmest / Lowest 20-Day Drawdown Risk Funds Today:")
    print(radar_df[r_cols].tail(5).to_string(index=False))
    print(f"\n📋 Panel Summary:\n   {panel_notes['table_summary']}")

    # 2. Single-Scheme Embargoed Deep-Dive + Exact TreeSHAP on Quantum Value Fund
    q_match = radar_df[radar_df["SchemeName"].str.contains("Quantum Value", case=False, na=False)]
    target_code = int(q_match.iloc[0]["SchemeCode"]) if not q_match.empty else int(radar_df.iloc[0]["SchemeCode"])
    res = train_scheme_drawdown_classifier(target_code)

    print(f"\n🔬 2. Single-Fund Embargoed Deep-Dive & TreeSHAP: {res['scheme_name']} ({res['amc']})")
    sp = res["splits"]
    print(f"   • Splits: {sp['train_days']}d Train | {sp['embargo_days']}d Embargo | {sp['cal_days']}d Platt Cal | {sp['embargo_days']}d Embargo | {sp['test_days']}d OOS Test")
    print(f"   • Live Forecast ({res['latest_date']}): {res['live_risk_prob_pct']}% Risk [{res['live_risk_band']}] (OOS Event Base Rate: {res['oos_base_rate_pct']}%)")

    print("\n   OOS Calibration Benchmark (Single Fund):")
    print(res["eval_table"].to_string(index=False))

    print("\n   🌍 Global OOS TreeSHAP Top 6 Risk Drivers:")
    print(res["global_shap"].head(6).to_string(index=False))

    print(f"\n   🔎 Local TreeSHAP Breakdown for Today ({res['latest_date']}):")
    print(res["local_shap_today"].head(6).to_string(index=False))

    print(f"\n💡 Model 3 Key Insight:\n   {res['notes']['key_insight']}")