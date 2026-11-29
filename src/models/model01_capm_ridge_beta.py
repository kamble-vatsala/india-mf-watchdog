"""
Model 1 of 10 (One Model = One File): CAPM Alpha/Beta & Sector Factor Regularized Regression
- Paradigms: OLS Linear Regression vs. Ridge (L2) vs. Lasso (L1)
- Validation: Strict 80/20 Chronological Walk-Forward Split + 5-Fold TimeSeriesSplit CV (Zero Leakage)
- Quant Diagnostics:
    1. Single-Factor CAPM: Annualized Jensen's Alpha (%) & Market Beta vs. Nifty 50 (Rf = 5.88% RBI T-Bill)
    2. 8-Sector Returns-Based Style Analysis (RBSA): Infers hidden sector tilts purely from daily NAV returns
    3. Multicollinearity Proof: Computes Variance Inflation Factor (VIF) across India's 8 NSE Sectors
    4. Out-of-Sample (OOS) Model Benchmark: Compares OLS, RidgeCV, and LassoCV on MAE, RMSE & OOS R²
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

DEFAULT_RF_PCT = 5.88
TRADING_DAYS_YR = 252
SECTOR_ORDER = [
    "Nifty Bank", "Nifty IT", "Nifty Pharma", "Nifty Auto",
    "Nifty FMCG", "Nifty Metal", "Nifty Realty", "Nifty Energy"
]


def _load_sector_and_nifty_returns() -> pd.DataFrame:
    """Loads daily % returns for Nifty 50 and all 8 NSE Sectoral Indices pivoted by Date."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, IndexName, DailyReturn * 100.0 AS RetPct
        FROM fact_nse_benchmarks
        WHERE (IndexGroup = 'Sector' OR IndexName = 'Nifty 50')
          AND DailyReturn IS NOT NULL
        ORDER BY Date
    """).df()
    con.close()

    df["Date"] = pd.to_datetime(df["Date"])
    piv = df.pivot(index="Date", columns="IndexName", values="RetPct").dropna()
    return piv


def _compute_vif_scores(x_df: pd.DataFrame) -> dict[str, float]:
    """Computes Variance Inflation Factor (VIF) via diagonal of inverse correlation matrix."""
    corr = x_df.corr().to_numpy(dtype=float)
    try:
        inv_corr = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        inv_corr = np.linalg.pinv(corr)
    vifs = np.diag(inv_corr)
    return {col: round(float(v), 2) for col, v in zip(x_df.columns, vifs)}


def analyze_scheme_factor_model(
    scheme_code: int,
    rf_annual_pct: float = DEFAULT_RF_PCT,
    train_ratio: float = 0.80,
) -> dict:
    """
    Runs complete CAPM + 8-Sector Factor Regression (OLS vs. Ridge L2 vs. Lasso L1)
    using a strict chronological 80/20 walk-forward split for one Mutual Fund scheme.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    fund_df = con.execute("""
        SELECT Date, SchemeCode, SchemeName, AMC, Tier, SEBICategory, DailyReturn * 100.0 AS FundRetPct
        FROM fact_daily_nav
        WHERE SchemeCode = ? AND DailyReturn IS NOT NULL
        ORDER BY Date
    """, [scheme_code]).df()
    con.close()

    if fund_df.empty:
        return {}

    fund_df["Date"] = pd.to_datetime(fund_df["Date"])
    bench_piv = _load_sector_and_nifty_returns()

    merged = fund_df.set_index("Date").join(bench_piv, how="inner").dropna()
    sector_cols = [c for c in SECTOR_ORDER if c in merged.columns]

    if len(merged) < 120 or len(sector_cols) < 4:
        return {}

    scheme_name = str(merged["SchemeName"].iloc[0])
    amc = str(merged["AMC"].iloc[0])
    tier = str(merged["Tier"].iloc[0])

    # 1. Single-Factor CAPM (Full Aligned History, Excess Returns over Daily RBI T-Bill)
    rf_daily_pct = ((1.0 + rf_annual_pct / 100.0) ** (1.0 / TRADING_DAYS_YR) - 1.0) * 100.0
    y_excess = (merged["FundRetPct"] - rf_daily_pct).to_numpy(dtype=float)
    x_nifty_excess = (merged["Nifty 50"] - rf_daily_pct).to_numpy(dtype=float).reshape(-1, 1)

    capm_ols = LinearRegression().fit(x_nifty_excess, y_excess)
    capm_beta = round(float(capm_ols.coef_[0]), 3)
    capm_alpha_daily = float(capm_ols.intercept_)
    # Annualize Jensen's Alpha (compounded daily alpha)
    capm_alpha_ann_pct = round((((1.0 + capm_alpha_daily / 100.0) ** TRADING_DAYS_YR) - 1.0) * 100.0, 2)
    capm_r2 = round(float(r2_score(y_excess, capm_ols.predict(x_nifty_excess))), 4)

    # 2. Strict 80/20 Chronological Walk-Forward Split (Zero Future Leakage)
    split_idx = int(len(merged) * train_ratio)
    train_df = merged.iloc[:split_idx]
    test_df = merged.iloc[split_idx:]

    X_train = train_df[sector_cols]
    y_train = train_df["FundRetPct"].to_numpy(dtype=float)
    X_test = test_df[sector_cols]
    y_test = test_df["FundRetPct"].to_numpy(dtype=float)

    # Multicollinearity Diagnostic (VIF on training sector matrix)
    vif_map = _compute_vif_scores(X_train)
    max_vif_sec = max(vif_map, key=vif_map.get)
    max_vif_val = vif_map[max_vif_sec]

    # TimeSeriesSplit CV inside training set only (zero leakage during lambda tuning)
    tscv = TimeSeriesSplit(n_splits=5)

    # Fit 3 Competing Models
    ols = LinearRegression().fit(X_train, y_train)
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 40), cv=tscv).fit(X_train, y_train)
    lasso = LassoCV(cv=tscv, random_state=42, max_iter=5000).fit(X_train, y_train)

    models = {
        "OLS Linear Regression": (ols, 0.0),
        "Ridge Regression (L2)": (ridge, round(float(ridge.alpha_), 2)),
        "Lasso Regression (L1)": (lasso, round(float(lasso.alpha_), 5)),
    }

    eval_rows = []
    preds_map = {}
    for m_name, (m_obj, alpha_val) in models.items():
        y_pred_tr = m_obj.predict(X_train)
        y_pred_te = m_obj.predict(X_test)
        preds_map[m_name] = y_pred_te

        nonzero = int(np.sum(np.abs(m_obj.coef_) > 1e-4))
        eval_rows.append({
            "Model": m_name,
            "Optimal_Lambda": alpha_val,
            "Train_R2": round(float(r2_score(y_train, y_pred_tr)), 4),
            "OOS_R2": round(float(r2_score(y_test, y_pred_te)), 4),
            "OOS_MAE_Pct": round(float(mean_absolute_error(y_test, y_pred_te)), 4),
            "OOS_RMSE_Pct": round(float(root_mean_squared_error(y_test, y_pred_te)), 4),
            "Active_Sectors_Used": nonzero,
        })

    eval_df = pd.DataFrame(eval_rows).sort_values("OOS_RMSE_Pct", ascending=True).reset_index(drop=True)
    best_model_row = eval_df.iloc[0]

    # 3. Sector Factor Beta Attribution Table (OLS vs Ridge vs Lasso + VIF)
    factor_rows = []
    for i, sec in enumerate(sector_cols):
        factor_rows.append({
            "NSE_Sector": sec,
            "VIF_Multicollinearity": vif_map[sec],
            "OLS_Beta": round(float(ols.coef_[i]), 4),
            "Ridge_L2_Beta": round(float(ridge.coef_[i]), 4),
            "Lasso_L1_Beta": round(float(lasso.coef_[i]), 4),
        })
    factors_df = pd.DataFrame(factor_rows).sort_values("Ridge_L2_Beta", ascending=False).reset_index(drop=True)

    # Top 2 behavioral sector drivers from Ridge (L2) & pruned sectors from Lasso (L1)
    top1 = factors_df.iloc[0]
    top2 = factors_df.iloc[1]
    pruned_by_lasso = factors_df[factors_df["Lasso_L1_Beta"].abs() < 1e-4]["NSE_Sector"].tolist()

    # 4. Out-of-Sample Parity Scatter Payload (Actual vs Ridge Predicted daily returns)
    parity_df = pd.DataFrame({
        "Date": test_df.index.strftime("%Y-%m-%d"),
        "Actual_Ret_Pct": np.round(y_test, 3),
        "Ridge_Pred_Pct": np.round(preds_map["Ridge Regression (L2)"], 3),
        "OLS_Pred_Pct": np.round(preds_map["OLS Linear Regression"], 3),
        "Lasso_Pred_Pct": np.round(preds_map["Lasso Regression (L1)"], 3),
    })

    notes = {
        "finance_context": (
            f"CAPM separates Market Beta (systematic Nifty 50 exposure) from Annualized Jensen's Alpha (skill above "
            f"India's {rf_annual_pct:.2f}% RBI T-Bill). Returns-Based Style Analysis (RBSA) regresses daily NAVs against "
            f"all 8 NSE Sectors to expose a fund's true behavioral sector bets—even between monthly SEBI disclosures."
        ),
        "ds_methodology": (
            f"Strict 80/20 Chronological Walk-Forward Validation ({len(train_df)} train / {len(test_df)} unseen OOS test days) "
            f"+ 5-Fold TimeSeriesSplit CV. Because NSE sectors share strong multicollinearity (Peak VIF = {max_vif_val} "
            f"on {max_vif_sec}), Ridge (L2) stabilizes correlated sector betas while Lasso (L1) zeroes out noisy sectors."
        ),
        "key_insight": (
            f"{scheme_name} ({amc}) carries CAPM Market Beta = {capm_beta} & Annualized Jensen's Alpha = {capm_alpha_ann_pct:+.2f}% "
            f"(CAPM R² = {capm_r2:.3f}). Best OOS Sector Model: {best_model_row['Model']} (OOS R² = {best_model_row['OOS_R2']:.3f}, "
            f"OOS RMSE = {best_model_row['OOS_RMSE_Pct']:.3f}%). Top behavioral sector drivers: {top1['NSE_Sector']} "
            f"(β={top1['Ridge_L2_Beta']:.3f}) & {top2['NSE_Sector']} (β={top2['Ridge_L2_Beta']:.3f})."
        ),
        "graph_summary": (
            f"Out-of-sample parity scatter across {len(test_df)} unseen trading days confirms {best_model_row['Model']} "
            f"explains {best_model_row['OOS_R2']*100:.1f}% of {scheme_name}'s daily return variance (MAE = {best_model_row['OOS_MAE_Pct']:.2f}%), "
            f"driven primarily by {top1['NSE_Sector']} and {top2['NSE_Sector']}."
        ),
        "table_summary": (
            f"Benchmarking OLS vs. Ridge (L2) vs. Lasso (L1) under multicollinearity (max VIF = {max_vif_val}): "
            f"Lasso pruned {len(pruned_by_lasso)} low-impact sector(s) to exact zero ({', '.join(pruned_by_lasso) if pruned_by_lasso else 'None'}), "
            f"while Ridge stabilized correlated sector weights."
        ),
    }

    return {
        "scheme_code": int(scheme_code),
        "scheme_name": scheme_name,
        "amc": amc,
        "tier": tier,
        "train_days": int(len(train_df)),
        "test_days": int(len(test_df)),
        "train_range": f"{train_df.index.min().strftime('%Y-%m-%d')} to {train_df.index.max().strftime('%Y-%m-%d')}",
        "test_range": f"{test_df.index.min().strftime('%Y-%m-%d')} to {test_df.index.max().strftime('%Y-%m-%d')}",
        "capm": {
            "market_beta": capm_beta,
            "jensen_alpha_ann_pct": capm_alpha_ann_pct,
            "capm_r2": capm_r2,
            "rf_annual_pct": rf_annual_pct,
        },
        "eval_table": eval_df,
        "factors_table": factors_df,
        "parity_df": parity_df,
        "notes": notes,
    }


def run_universe_capm_summary(
    equity_type: str = "Diversified",
    rf_annual_pct: float = DEFAULT_RF_PCT,
) -> tuple[pd.DataFrame, dict]:
    """
    Fast universe-wide CAPM + Ridge Dominant Sector scan across all schemes matching equity_type.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    where_clause = "" if equity_type == "All" else f"AND EquityType = '{equity_type}'"
    nav_df = con.execute(f"""
        SELECT Date, SchemeCode, SchemeName, AMC, Tier, SEBICategory, DailyReturn * 100.0 AS FundRetPct
        FROM fact_daily_nav
        WHERE DailyReturn IS NOT NULL
        {where_clause}
        ORDER BY SchemeCode, Date
    """).df()
    con.close()

    if nav_df.empty:
        return pd.DataFrame(), {}

    nav_df["Date"] = pd.to_datetime(nav_df["Date"])
    bench_piv = _load_sector_and_nifty_returns()
    sector_cols = [c for c in SECTOR_ORDER if c in bench_piv.columns]
    rf_daily_pct = ((1.0 + rf_annual_pct / 100.0) ** (1.0 / TRADING_DAYS_YR) - 1.0) * 100.0

    rows = []
    for code, grp in nav_df.groupby("SchemeCode", sort=False):
        m = grp.set_index("Date").join(bench_piv, how="inner").dropna()
        if len(m) < 120:
            continue

        y_exc = (m["FundRetPct"] - rf_daily_pct).to_numpy(dtype=float)
        x_mkt = (m["Nifty 50"] - rf_daily_pct).to_numpy(dtype=float).reshape(-1, 1)
        capm = LinearRegression().fit(x_mkt, y_exc)
        beta = round(float(capm.coef_[0]), 2)
        alpha_ann = round((((1.0 + float(capm.intercept_) / 100.0) ** TRADING_DAYS_YR) - 1.0) * 100.0, 2)
        capm_r2 = round(float(r2_score(y_exc, capm.predict(x_mkt))), 3)

        # Fast Ridge (alpha=10.0) to identify top behavioral sector driver
        split = int(len(m) * 0.80)
        X_tr, y_tr = m[sector_cols].iloc[:split], m["FundRetPct"].iloc[:split].to_numpy(dtype=float)
        X_te, y_te = m[sector_cols].iloc[split:], m["FundRetPct"].iloc[split:].to_numpy(dtype=float)
        r_mod = RidgeCV(alphas=[1.0, 10.0, 50.0, 200.0]).fit(X_tr, y_tr)
        oos_r2 = round(float(r2_score(y_te, r_mod.predict(X_te))), 3)
        dom_idx = int(np.argmax(r_mod.coef_))

        rows.append({
            "SchemeCode": int(code),
            "AMC": grp["AMC"].iloc[0],
            "Tier": grp["Tier"].iloc[0],
            "SchemeName": grp["SchemeName"].iloc[0],
            "SEBICategory": grp["SEBICategory"].iloc[0],
            "CAPM_Beta": beta,
            "Jensen_Alpha_AnnPct": alpha_ann,
            "CAPM_R2": capm_r2,
            "Ridge_OOS_R2": oos_r2,
            "Dominant_Sector": sector_cols[dom_idx],
            "Dominant_Sector_Beta": round(float(r_mod.coef_[dom_idx]), 3),
        })

    out_df = pd.DataFrame(rows).sort_values("Jensen_Alpha_AnnPct", ascending=False).reset_index(drop=True)
    top_alpha = out_df.iloc[0]
    med_alpha = round(float(out_df["Jensen_Alpha_AnnPct"].median()), 2)
    pos_alpha_pct = round(float((out_df["Jensen_Alpha_AnnPct"] > 0).mean() * 100.0), 1)

    notes = {
        "table_summary": (
            f"Across {len(out_df)} {equity_type} funds: {pos_alpha_pct}% delivered positive annualized Jensen's Alpha "
            f"(Median Alpha: {med_alpha:+.2f}%). Top risk-adjusted alpha generator: {top_alpha['SchemeName']} "
            f"({top_alpha['AMC']}) at {top_alpha['Jensen_Alpha_AnnPct']:+.2f}% (Beta {top_alpha['CAPM_Beta']})."
        )
    }
    return out_df, notes


if __name__ == "__main__":
    print("🤖 Testing Model 1 of 10 (model01_capm_ridge_beta.py): CAPM & Regularized Sector Factor Regression...")

    # 1. Universe CAPM & Dominant Sector Scan
    uni_df, uni_notes = run_universe_capm_summary(equity_type="Diversified")
    cols = ["AMC", "Tier", "SchemeName", "CAPM_Beta", "Jensen_Alpha_AnnPct", "Ridge_OOS_R2", "Dominant_Sector", "Dominant_Sector_Beta"]
    print("\n🏆 Top 8 Diversified Funds by Annualized Jensen's Alpha (CAPM + Ridge Sector Driver):")
    print(uni_df[cols].head(8).to_string(index=False))
    print(f"\n📋 Universe Table Summary:\n   {uni_notes['table_summary']}")

    # 2. Deep-Dive OLS vs Ridge (L2) vs Lasso (L1) on Quantum Value Fund
    q_row = uni_df[uni_df["SchemeName"].str.contains("Quantum Value", case=False, na=False)]
    target_code = int(q_row.iloc[0]["SchemeCode"]) if not q_row.empty else int(uni_df.iloc[0]["SchemeCode"])
    res = analyze_scheme_factor_model(target_code)

    print(f"\n🔬 Deep-Dive Walk-Forward Factor Audit: {res['scheme_name']} ({res['amc']})")
    print(f"   • Train Window ({res['train_days']}d): {res['train_range']} | Unseen OOS Test ({res['test_days']}d): {res['test_range']}")
    print(f"   • CAPM: Market Beta = {res['capm']['market_beta']} | Annualized Jensen's Alpha = {res['capm']['jensen_alpha_ann_pct']:+.2f}% | CAPM R² = {res['capm']['capm_r2']}")

    print("\n⚖️  Out-of-Sample Model Benchmark (OLS vs. Ridge L2 vs. Lasso L1):")
    print(res["eval_table"].to_string(index=False))

    print("\n🏭 8-Sector Behavioral Factor Betas & VIF Multicollinearity Diagnostic:")
    print(res["factors_table"].to_string(index=False))

    print(f"\n💡 Model 1 Key Insight:\n   {res['notes']['key_insight']}")
    print(f"\n📊 Graph Summary:\n   {res['notes']['graph_summary']}")