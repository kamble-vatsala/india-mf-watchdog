"""
Model 4 of 10 (One Model = One File): Embargoed Random Forest Forward-Alpha Regressor & XAI
- Target: Forward 60-Trading-Day (~1 Quarter) Active Excess Return vs. Nifty 50 (%)
  (Removes market-direction noise to isolate cross-sectional fund outperformance)
- Validation: Weekly Snapshot Grid + Strict 60-Trading-Day (12-Week) Embargoed Chronological Split
  (Eliminates overlapping forward-window leakage and reduces serial autocorrelation)
- Benchmark: Zero-Alpha Naive Baseline vs. Ridge (L2) vs. Random Forest Regressor (Bagging)
  Evaluated on OOS MAE, OOS RMSE, Directional Hit Rate (%) & Spearman Rank Information Coefficient (IC)
- Explainability (XAI): Contrasts In-Sample Tree Impurity (MDI) vs. Out-of-Sample Permutation Importance
- Uncertainty Quantification: Extracts per-tree P10/P90 dispersion bands across all 150 bagged trees
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

TRADING_DAYS_YR = 252
DEFAULT_HORIZON_DAYS = 60  # ~1 Quarter (12 trading weeks)

FEATURE_COLS = [
    "Fund_Mom_20D",
    "Fund_Mom_60D",
    "Fund_Mom_120D",
    "Active_Alpha_20D",
    "Active_Alpha_60D",
    "Active_Alpha_120D",
    "Fund_RollVol_20D",
    "Fund_RollVol_60D",
    "Vol_Ratio_20_60",
    "Trailing_Sharpe_60D",
    "Dist_From_252D_Peak_Pct",
    "IndiaVIX_Level",
]


def _load_macro_benchmarks() -> pd.DataFrame:
    """Loads Nifty 50 & India VIX from DuckDB and computes Nifty trailing & forward 60D returns."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, IndexName, Close
        FROM fact_nse_benchmarks
        WHERE IndexName IN ('Nifty 50', 'India VIX')
        ORDER BY Date
    """).df()
    con.close()

    df["Date"] = pd.to_datetime(df["Date"])
    n50 = df[df["IndexName"] == "Nifty 50"].sort_values("Date").reset_index(drop=True).copy()
    vix = df[df["IndexName"] == "India VIX"].sort_values("Date").reset_index(drop=True).copy()

    n50["Nifty_Mom_20D"] = ((n50["Close"] / n50["Close"].shift(20)) - 1.0) * 100.0
    n50["Nifty_Mom_60D"] = ((n50["Close"] / n50["Close"].shift(60)) - 1.0) * 100.0
    n50["Nifty_Mom_120D"] = ((n50["Close"] / n50["Close"].shift(120)) - 1.0) * 100.0
    n50["Nifty_Fwd_60D"] = ((n50["Close"].shift(-DEFAULT_HORIZON_DAYS) / n50["Close"]) - 1.0) * 100.0

    vix["IndiaVIX_Level"] = vix["Close"].astype(float)

    macro = pd.merge(
        n50[["Date", "Nifty_Mom_20D", "Nifty_Mom_60D", "Nifty_Mom_120D", "Nifty_Fwd_60D"]],
        vix[["Date", "IndiaVIX_Level"]],
        on="Date",
        how="inner",
    )
    return macro


def _build_scheme_alpha_features(fund_df: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    """Engineers 12 causal alpha/momentum/volatility features + forward 60D active alpha target."""
    g = fund_df.sort_values("Date").reset_index(drop=True).copy()
    nav = g["NAV"].astype(float)
    ret = g["DailyReturn"].astype(float)

    g["Fund_Mom_20D"] = ((nav / nav.shift(20)) - 1.0) * 100.0
    g["Fund_Mom_60D"] = ((nav / nav.shift(60)) - 1.0) * 100.0
    g["Fund_Mom_120D"] = ((nav / nav.shift(120)) - 1.0) * 100.0
    g["Fund_RollVol_20D"] = ret.rolling(20).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0
    g["Fund_RollVol_60D"] = ret.rolling(60).std(ddof=1) * np.sqrt(TRADING_DAYS_YR) * 100.0
    g["Vol_Ratio_20_60"] = g["Fund_RollVol_20D"] / g["Fund_RollVol_60D"].clip(lower=1.0)
    g["Trailing_Sharpe_60D"] = g["Fund_Mom_60D"] / g["Fund_RollVol_60D"].clip(lower=2.0)
    g["Dist_From_252D_Peak_Pct"] = ((nav / nav.rolling(252, min_periods=60).max()) - 1.0) * 100.0

    # Strictly forward target: Fund 60D return minus Nifty 50 60D return
    g["Fund_Fwd_60D"] = ((nav.shift(-DEFAULT_HORIZON_DAYS) / nav) - 1.0) * 100.0

    m = pd.merge(g, macro_df, on="Date", how="inner")
    m["Active_Alpha_20D"] = m["Fund_Mom_20D"] - m["Nifty_Mom_20D"]
    m["Active_Alpha_60D"] = m["Fund_Mom_60D"] - m["Nifty_Mom_60D"]
    m["Active_Alpha_120D"] = m["Fund_Mom_120D"] - m["Nifty_Mom_120D"]
    m["Target_Fwd60D_ActiveAlpha_Pct"] = m["Fund_Fwd_60D"] - m["Nifty_Fwd_60D"]

    m = m.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    return m


def _evaluate_alpha_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes MAE, RMSE, Directional Hit Rate (%), and Spearman Rank Information Coefficient (IC)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))

    # Directional hit rate: Did predicted sign match whether fund beat (>0) or lagged (<0) Nifty 50?
    if np.allclose(y_pred, 0.0):
        hit_rate = float(np.mean(y_true >= 0.0) * 100.0)
        rank_ic = 0.0
    else:
        hit_rate = float(np.mean((y_pred >= 0.0) == (y_true >= 0.0)) * 100.0)
        ic_val, _ = spearmanr(y_true, y_pred)
        rank_ic = float(ic_val) if np.isfinite(ic_val) else 0.0

    return {
        "OOS_MAE_Pct": round(mae, 3),
        "OOS_RMSE_Pct": round(rmse, 3),
        "Directional_HitRate_Pct": round(hit_rate, 1),
        "Spearman_Rank_IC": round(rank_ic, 4),
    }


def _classify_alpha_outlook(pred_alpha: float) -> str:
    if pred_alpha >= 2.0:
        return "OUTPERFORM SIGNAL (+2%+)"
    if pred_alpha <= -1.0:
        return "UNDERPERFORM WATCH (<-1%)"
    return "NEUTRAL / IN-LINE"


def run_random_forest_alpha_engine(
    equity_type: str = "Diversified",
    focus_scheme_code: int | None = None,
) -> dict:
    """
    Trains an Embargoed Walk-Forward Pooled Random Forest Regressor across all schemes matching equity_type
    on weekly snapshots, benchmarks against Naive & Ridge (L2), computes OOS Permutation Importance vs. MDI,
    and outputs today's Forward 60-Day Active Alpha Watchlist with per-tree P10–P90 uncertainty bands.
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
        return {}

    nav_df["Date"] = pd.to_datetime(nav_df["Date"])
    macro_df = _load_macro_benchmarks()

    # Build causal features per fund
    weekly_panels = []
    live_rows = []
    for code, grp in nav_df.groupby("SchemeCode", sort=False):
        if len(grp) < 130:
            continue
        feat_g = _build_scheme_alpha_features(grp, macro_df)
        if feat_g.empty:
            continue

        # Capture latest available trading day for live forward forecast
        live_rows.append(feat_g.iloc[-1:])

        # Downsample labeled history to clean weekly snapshots (every 5th trading day) to cut serial correlation
        labeled = feat_g.dropna(subset=["Target_Fwd60D_ActiveAlpha_Pct"]).reset_index(drop=True)
        if len(labeled) >= 20:
            weekly_panels.append(labeled.iloc[::5])

    panel_df = pd.concat(weekly_panels, ignore_index=True).sort_values("Date").reset_index(drop=True)
    live_df = pd.concat(live_rows, ignore_index=True)

    # Strict Chronological Calendar Split with 60-Trading-Day (~85 calendar days) Embargo Gap
    unique_dates = np.sort(panel_df["Date"].unique())
    n_dt = len(unique_dates)
    train_cutoff = pd.Timestamp(unique_dates[int(n_dt * 0.72)])
    embargo_cutoff = train_cutoff + pd.Timedelta(days=90)  # >= 60 trading days purged

    tr_df = panel_df[panel_df["Date"] <= train_cutoff].copy()
    te_df = panel_df[panel_df["Date"] >= embargo_cutoff].copy()

    if len(tr_df) < 200 or len(te_df) < 100:
        return {}

    X_tr = tr_df[FEATURE_COLS]
    y_tr = tr_df["Target_Fwd60D_ActiveAlpha_Pct"].to_numpy(dtype=np.float64)
    X_te = te_df[FEATURE_COLS]
    y_te = te_df["Target_Fwd60D_ActiveAlpha_Pct"].to_numpy(dtype=np.float64)

    # 1. Benchmark A: Zero-Alpha Naive Baseline (assumes every fund matches Nifty 50)
    pred_naive = np.zeros_like(y_te, dtype=np.float64)

    # 2. Benchmark B: Ridge Regression (L2 Linear Baseline)
    ridge_pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30)))
    ridge_pipe.fit(X_tr, y_tr)
    pred_ridge = ridge_pipe.predict(X_te).astype(np.float64)

    # 3. Primary Model: Random Forest Regressor (Bagging Ensemble — Depth & Leaf Regularized)
    rf_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=25,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_tr, y_tr)
    pred_rf = rf_model.predict(X_te).astype(np.float64)

    eval_df = pd.DataFrame([
        {"Model": "Zero-Alpha Naive Baseline", **_evaluate_alpha_predictions(y_te, pred_naive)},
        {"Model": "Ridge Regression (L2 Linear)", **_evaluate_alpha_predictions(y_te, pred_ridge)},
        {"Model": "Random Forest Regressor (Bagging)", **_evaluate_alpha_predictions(y_te, pred_rf)},
    ]).sort_values("OOS_RMSE_Pct", ascending=True).reset_index(drop=True)

    # 4. Explainable AI (XAI): In-Sample MDI vs. Out-of-Sample Permutation Importance
    perm = permutation_importance(
        rf_model, X_te, y_te, n_repeats=8, random_state=42, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    xai_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "InSample_RF_MDI_Pct": np.round(rf_model.feature_importances_ * 100.0, 2),
        "OOS_Permutation_RMSE_Impact": np.round(perm.importances_mean.astype(np.float64), 4),
        "OOS_Perm_Std": np.round(perm.importances_std.astype(np.float64), 4),
    }).sort_values("OOS_Permutation_RMSE_Impact", ascending=False).reset_index(drop=True)

    # 5. Live Forward 60-Day Alpha Watchlist + Bagged Tree Uncertainty Bands (P10 / Mean / P90)
    X_live_np = live_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    # Query every individual tree in the 150-tree forest to quantify ensemble disagreement
    tree_preds = np.vstack([tree.predict(X_live_np) for tree in rf_model.estimators_]).astype(np.float64)
    mean_pred = tree_preds.mean(axis=0)
    std_pred = tree_preds.std(axis=0)
    p10_pred = np.percentile(tree_preds, 10, axis=0)
    p90_pred = np.percentile(tree_preds, 90, axis=0)

    watchlist_df = pd.DataFrame({
        "SchemeCode": live_df["SchemeCode"].astype(int).values,
        "AMC": live_df["AMC"].values,
        "Tier": live_df["Tier"].values,
        "SchemeName": live_df["SchemeName"].values,
        "SEBICategory": live_df["SEBICategory"].values,
        "AsOfDate": live_df["Date"].dt.strftime("%Y-%m-%d").values,
        "Trailing_60D_Alpha_Pct": np.round(live_df["Active_Alpha_60D"].to_numpy(dtype=np.float64), 2),
        "Pred_Fwd60D_Alpha_Pct": np.round(mean_pred, 2),
        "Tree_P10_Floor_Pct": np.round(p10_pred, 2),
        "Tree_P90_Ceiling_Pct": np.round(p90_pred, 2),
        "Tree_Uncertainty_Std": np.round(std_pred, 2),
        "Alpha_Outlook": [_classify_alpha_outlook(v) for v in mean_pred],
    }).sort_values("Pred_Fwd60D_Alpha_Pct", ascending=False).reset_index(drop=True)

    # 6. Optional Focus-Scheme OOS Timeline (Actual vs. RF Predicted 60D Active Alpha)
    if focus_scheme_code is None:
        q_match = watchlist_df[watchlist_df["SchemeName"].str.contains("Quantum Value", case=False, na=False)]
        focus_scheme_code = int(q_match.iloc[0]["SchemeCode"]) if not q_match.empty else int(watchlist_df.iloc[0]["SchemeCode"])

    te_with_preds = te_df[["Date", "SchemeCode", "SchemeName", "AMC", "Target_Fwd60D_ActiveAlpha_Pct"]].copy()
    te_with_preds["RF_Pred_Alpha_Pct"] = np.round(pred_rf, 2)
    te_with_preds["Ridge_Pred_Alpha_Pct"] = np.round(pred_ridge, 2)

    focus_oos = te_with_preds[te_with_preds["SchemeCode"] == focus_scheme_code].copy()
    focus_oos["Date"] = focus_oos["Date"].dt.strftime("%Y-%m-%d")
    focus_oos["Actual_Alpha_Pct"] = np.round(focus_oos["Target_Fwd60D_ActiveAlpha_Pct"].to_numpy(dtype=np.float64), 2)
    focus_live = watchlist_df[watchlist_df["SchemeCode"] == focus_scheme_code].iloc[0].to_dict()

    rf_eval = eval_df[eval_df["Model"].str.startswith("Random Forest")].iloc[0]
    best_eval = eval_df.iloc[0]
    top_xai = xai_df.iloc[0]
    top_fund = watchlist_df.iloc[0]

    notes = {
        "finance_context": (
            "Forecasting raw market returns is dominated by unpredictable macro shocks. By modeling Forward 60-Day "
            "Active Excess Return (Fund − Nifty 50), we strip out market beta and measure cross-sectional fund "
            "outperformance using the institutional Spearman Rank Information Coefficient (IC)."
        ),
        "ds_methodology": (
            f"Weekly-Sampled Embargoed Walk-Forward Validation ({len(tr_df):,} train / {len(te_df):,} unseen OOS "
            f"fund-weeks; 90-calendar-day / 60-trading-day embargo purged between splits). Random Forest Bagging "
            f"(150 depth-regularized trees) reduces variance and yields direct P10–P90 ensemble uncertainty bands, "
            f"audited honestly via Out-of-Sample Permutation Importance."
        ),
        "key_insight": (
            f"Unseen OOS Winner: {best_eval['Model']} (RMSE = {best_eval['OOS_RMSE_Pct']}%, Hit Rate = "
            f"{best_eval['Directional_HitRate_Pct']}%, Rank IC = {best_eval['Spearman_Rank_IC']:+.4f}). "
            f"Random Forest achieved {rf_eval['Directional_HitRate_Pct']}% directional accuracy (Rank IC = "
            f"{rf_eval['Spearman_Rank_IC']:+.4f}). Top generalizing OOS alpha driver: {top_xai['Feature']}. "
            f"Top live 60D alpha signal today: {top_fund['SchemeName']} ({top_fund['Pred_Fwd60D_Alpha_Pct']:+.2f}%)."
        ),
        "graph_summary": (
            f"Out-of-sample Permutation Importance vs. In-Sample MDI confirms {top_xai['Feature']} is the strongest "
            f"generalizing predictor of quarterly active alpha, while tree dispersion bands highlight forecast uncertainty."
        ),
        "table_summary": (
            f"Scored {len(watchlist_df)} {equity_type} schemes for forward 60-day relative outperformance vs. Nifty 50; "
            f"compare Pred_Fwd60D_Alpha_Pct alongside the Tree_P10_Floor to Tree_P90_Ceiling spread before acting."
        ),
    }

    return {
        "splits": {
            "train_rows": int(len(tr_df)),
            "test_rows": int(len(te_df)),
            "train_end": train_cutoff.strftime("%Y-%m-%d"),
            "test_start": embargo_cutoff.strftime("%Y-%m-%d"),
            "embargo_calendar_days": 90,
        },
        "eval_table": eval_df,
        "xai_table": xai_df,
        "watchlist_df": watchlist_df,
        "focus_live": focus_live,
        "focus_oos_df": focus_oos[["Date", "Actual_Alpha_Pct", "RF_Pred_Alpha_Pct", "Ridge_Pred_Alpha_Pct"]],
        "notes": notes,
    }


if __name__ == "__main__":
    print("🌲 Testing Model 4 of 10 (model04_random_forest_alpha.py): Embargoed Random Forest Forward-Alpha Regressor...")
    res = run_random_forest_alpha_engine(equity_type="Diversified")

    sp = res["splits"]
    print(f"\n📅 Walk-Forward Embargoed Weekly Panel:")
    print(f"   • Train ({sp['train_rows']:,} fund-weeks) <= {sp['train_end']} | 60-Trading-Day Embargo | Unseen OOS Test ({sp['test_rows']:,} fund-weeks) >= {sp['test_start']}")

    print("\n⚖️  1. Out-of-Sample Regression & Quant IC Benchmark (Naive vs. Ridge L2 vs. Random Forest):")
    print(res["eval_table"].to_string(index=False))

    print("\n🔎 2. Explainable AI (XAI): In-Sample MDI vs. Out-of-Sample Permutation Importance (Top 8):")
    print(res["xai_table"].head(8).to_string(index=False))

    w_cols = [
        "AMC", "Tier", "SchemeName", "Trailing_60D_Alpha_Pct",
        "Pred_Fwd60D_Alpha_Pct", "Tree_P10_Floor_Pct", "Tree_P90_Ceiling_Pct", "Alpha_Outlook"
    ]
    print("\n🚀 3. Top 8 Highest Expected 60-Day Relative Alpha Funds vs. Nifty 50 (with Tree Uncertainty Bands):")
    print(res["watchlist_df"][w_cols].head(8).to_string(index=False))

    print("\n⚠️  4. Bottom 5 Lowest Expected 60-Day Relative Alpha Funds vs. Nifty 50:")
    print(res["watchlist_df"][w_cols].tail(5).to_string(index=False))

    fl = res["focus_live"]
    print(f"\n🎯 5. Focus Fund Snapshot — {fl['SchemeName']} ({fl['AMC']}):")
    print(f"   • As Of {fl['AsOfDate']} | Trailing 60D Alpha: {fl['Trailing_60D_Alpha_Pct']:+.2f}% -> Predicted Fwd 60D Alpha: {fl['Pred_Fwd60D_Alpha_Pct']:+.2f}%")
    print(f"   • 150-Tree Bagging Band: P10 Floor = {fl['Tree_P10_Floor_Pct']:+.2f}% | P90 Ceiling = {fl['Tree_P90_Ceiling_Pct']:+.2f}% (Std = {fl['Tree_Uncertainty_Std']:.2f}%)")
    print(f"   • OOS Historical Weekly Checkpoints Evaluated: {len(res['focus_oos_df'])} weeks")

    print(f"\n💡 Model 4 Key Insight:\n   {res['notes']['key_insight']}")
    print(f"\n📊 Graph Summary:\n   {res['notes']['graph_summary']}")