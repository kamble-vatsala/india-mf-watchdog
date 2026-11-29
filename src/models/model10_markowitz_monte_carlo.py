"""
Model 10 of 10 (One Model = One File): Markowitz MPT Efficient Frontier & 10,000-Path Block-Bootstrap Monte Carlo
- Portfolio Optimization (Modern Portfolio Theory + Shrinkage):
    1. Uses Ledoit-Wolf Shrinkage Covariance (prevents noisy sample-covariance 'error maximization')
    2. Benchmarks 4 Institutional Allocations (0%–50% per-fund bounds, Rf = 5.88% RBI 91-Day T-Bill):
       Equal Weight (1/N) | Inverse-Vol Risk Parity | Minimum Variance | Maximum Sharpe (Tangency)
    3. Zero-Leakage 70/30 Chronological OOS Portfolio Backtest proving out-of-sample risk/return behavior
    4. Generates 30-Point Pareto Efficient Frontier + 1,500 Feasible Portfolios for Plotly Tab 3
- Stochastic Wealth & Crash Simulation:
    1. 10,000-Path Vectorized 5-Day Moving Block-Bootstrap Monte Carlo SIP Simulator (default Rs 10k/mo, 5Y)
       Preserves real Indian equity fat tails, volatility clustering & cross-fund panic correlation
    2. Computes P5/P10/P25/P50/P75/P90 Fan-Chart Paths, P(XIRR >= 12%), P(Capital Loss) & -30% Crash Stress Test
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

DEFAULT_RF_PCT = 5.88
TRADING_DAYS_YR = 252
TRADING_DAYS_MO = 21


def _load_aligned_basket_returns(scheme_codes: list[int]) -> tuple[pd.DataFrame, dict[int, dict]]:
    """Loads aligned daily returns (inner-joined on common NSE trading dates) for selected schemes."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    placeholders = ", ".join(["?"] * len(scheme_codes))
    df = con.execute(
        f"""
        SELECT Date, SchemeCode, SchemeName, AMC, Tier, SEBICategory, DailyReturn
        FROM fact_daily_nav
        WHERE SchemeCode IN ({placeholders}) AND DailyReturn IS NOT NULL
        ORDER BY Date
        """,
        scheme_codes,
    ).df()
    con.close()

    if df.empty:
        return pd.DataFrame(), {}

    df["Date"] = pd.to_datetime(df["Date"])
    meta = {}
    for code, grp in df.groupby("SchemeCode"):
        meta[int(code)] = {
            "SchemeName": str(grp["SchemeName"].iloc[0]),
            "AMC": str(grp["AMC"].iloc[0]),
            "Tier": str(grp["Tier"].iloc[0]),
            "SEBICategory": str(grp["SEBICategory"].iloc[0]),
        }

    piv = df.pivot(index="Date", columns="SchemeCode", values="DailyReturn").dropna()
    # Preserve user ordering for available codes
    ordered_cols = [c for c in scheme_codes if c in piv.columns]
    return piv[ordered_cols].astype(np.float64), meta


def _portfolio_stats(weights: np.ndarray, mu_ann: np.ndarray, cov_ann: np.ndarray, rf_ann: float) -> tuple[float, float, float]:
    """Returns (annualized_return, annualized_vol, sharpe_ratio) as decimals."""
    ret = float(weights @ mu_ann)
    vol = float(np.sqrt(max(weights @ cov_ann @ weights, 1e-12)))
    sharpe = (ret - rf_ann) / vol if vol > 1e-8 else 0.0
    return ret, vol, sharpe


def _solve_markowitz_strategies(
    ret_mat: np.ndarray,
    rf_ann: float = DEFAULT_RF_PCT / 100.0,
    max_weight: float = 0.50,
) -> dict:
    """
    Computes Ledoit-Wolf shrunk covariance and solves 4 bounded long-only portfolio strategies:
    Equal Weight (1/N), Inverse-Vol Risk Parity, Minimum Variance, and Maximum Sharpe Ratio.
    """
    n_assets = ret_mat.shape[1]
    eff_max_w = max(max_weight, (1.0 / n_assets) + 0.05)

    # Annualized expected returns (arithmetic mean * 252) & Ledoit-Wolf shrunk covariance
    mu_ann = np.mean(ret_mat, axis=0) * TRADING_DAYS_YR
    lw = LedoitWolf().fit(ret_mat)
    cov_ann = lw.covariance_ * TRADING_DAYS_YR
    shrinkage_alpha = float(lw.shrinkage_)

    bounds = tuple((0.0, eff_max_w) for _ in range(n_assets))
    sum_to_one = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    w0 = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

    # 1. Equal Weight (1/N Baseline)
    w_eq = w0.copy()

    # 2. Inverse-Volatility Risk Parity (capped cleanly to max_weight)
    vols = np.sqrt(np.maximum(np.diag(cov_ann), 1e-10))
    w_rp = (1.0 / vols) / np.sum(1.0 / vols)
    w_rp = np.minimum(w_rp, eff_max_w)
    w_rp = w_rp / np.sum(w_rp)

    # 3. Minimum Variance Portfolio (SLSQP)
    res_mv = minimize(
        lambda w: float(w @ cov_ann @ w),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_to_one],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w_mv = res_mv.x if res_mv.success else w_rp.copy()
    w_mv = np.clip(w_mv, 0.0, eff_max_w)
    w_mv = w_mv / np.sum(w_mv)

    # 4. Maximum Sharpe Ratio / Tangency Portfolio (SLSQP)
    def _neg_sharpe(w: np.ndarray) -> float:
        r, v, s = _portfolio_stats(w, mu_ann, cov_ann, rf_ann)
        return -s

    res_ms = minimize(
        _neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_to_one],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w_ms = res_ms.x if res_ms.success else w_eq.copy()
    w_ms = np.clip(w_ms, 0.0, eff_max_w)
    w_ms = w_ms / np.sum(w_ms)

    return {
        "mu_ann": mu_ann,
        "cov_ann": cov_ann,
        "shrinkage_alpha": round(shrinkage_alpha, 4),
        "weights": {
            "Equal Weight (1/N Naive)": w_eq,
            "Inverse-Vol Risk Parity": w_rp,
            "Minimum Variance (Ledoit-Wolf)": w_mv,
            "Max Sharpe Tangency (Ledoit-Wolf)": w_ms,
        },
        "eff_max_weight": eff_max_w,
    }


def _compute_efficient_frontier(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    rf_ann: float,
    max_weight: float,
    n_frontier: int = 30,
    n_cloud: int = 1500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Computes Pareto-optimal Efficient Frontier curve and Monte Carlo random feasible portfolio cloud."""
    n_assets = len(mu_ann)
    bounds = tuple((0.0, max_weight) for _ in range(n_assets))
    w0 = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

    # Start strictly at the Minimum Variance portfolio (true Pareto-efficient upper frontier only)
    res_mv = minimize(
        lambda w: float(w @ cov_ann @ w), w0, method="SLSQP", bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    res_max_r = minimize(
        lambda w: -float(w @ mu_ann), w0, method="SLSQP", bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    r_lo = float(res_mv.x @ mu_ann) if res_mv.success else float(np.min(mu_ann))
    r_hi = float(res_max_r.x @ mu_ann) if res_max_r.success else float(np.max(mu_ann))

    target_rets = np.linspace(r_lo, r_hi, n_frontier)
    frontier_rows = []
    for tr in target_rets:
        cons = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=tr: float(w @ mu_ann) - t},
        ]
        res = minimize(lambda w: float(w @ cov_ann @ w), w0, method="SLSQP", bounds=bounds, constraints=cons)
        if res.success:
            r, v, s = _portfolio_stats(res.x, mu_ann, cov_ann, rf_ann)
            frontier_rows.append({
                "AnnReturn_Pct": round(r * 100.0, 2),
                "AnnVol_Pct": round(v * 100.0, 2),
                "Sharpe_Ratio": round(s, 3),
            })

    frontier_df = (
        pd.DataFrame(frontier_rows)
        .drop_duplicates(subset=["AnnReturn_Pct"])
        .sort_values("AnnReturn_Pct", ascending=True)
        .reset_index(drop=True)
    )

    # Random feasible portfolios (Dirichlet draws filtered to max_weight) for Plotly background cloud
    rng = np.random.default_rng(42)
    raw_w = rng.dirichlet(np.ones(n_assets), size=n_cloud * 3)
    feasible_w = raw_w[np.max(raw_w, axis=1) <= max_weight][:n_cloud]
    if len(feasible_w) < 200:
        feasible_w = raw_w[:n_cloud]

    cloud_rets = (feasible_w @ mu_ann) * 100.0
    cloud_vols = np.sqrt(np.einsum("ij,jk,ik->i", feasible_w, cov_ann, feasible_w)) * 100.0
    cloud_sharpes = (cloud_rets / 100.0 - rf_ann) / np.maximum(cloud_vols / 100.0, 1e-6)

    cloud_df = pd.DataFrame({
        "AnnReturn_Pct": np.round(cloud_rets, 2),
        "AnnVol_Pct": np.round(cloud_vols, 2),
        "Sharpe_Ratio": np.round(cloud_sharpes, 3),
    })
    return frontier_df, cloud_df


def _eval_realized_portfolio_oos(ret_mat_oos: np.ndarray, weights: np.ndarray, rf_ann: float) -> dict:
    """Evaluates fixed portfolio weights strictly on unseen chronological OOS daily returns."""
    port_r = ret_mat_oos @ weights
    n = len(port_r)
    cum = np.cumprod(1.0 + port_r)
    cagr = (cum[-1] ** (TRADING_DAYS_YR / max(n, 1))) - 1.0
    ann_vol = float(np.std(port_r, ddof=1) * np.sqrt(TRADING_DAYS_YR))
    sharpe = (cagr - rf_ann) / ann_vol if ann_vol > 1e-8 else 0.0
    running_peak = np.maximum.accumulate(cum)
    max_dd = float(np.min((cum / running_peak) - 1.0))

    return {
        "OOS_CAGR_Pct": round(float(cagr * 100.0), 2),
        "OOS_AnnVol_Pct": round(float(ann_vol * 100.0), 2),
        "OOS_Sharpe": round(float(sharpe), 3),
        "OOS_MaxDrawdown_Pct": round(float(max_dd * 100.0), 2),
    }


def run_block_bootstrap_monte_carlo_sip(
    daily_port_returns: np.ndarray,
    monthly_sip_inr: float = 10000.0,
    years: int = 5,
    n_paths: int = 10000,
    block_size_days: int = 5,
    target_xirr_pct: float = 12.0,
    crash_shock_pct: float = -30.0,
) -> dict:
    """
    Runs a vectorized 10,000-path 5-Day Moving Block-Bootstrap Monte Carlo SIP simulation.
    Preserves real Indian equity fat tails & short-term volatility clustering.
    Also runs a mid-journey Black-Swan Crash Stress Test (injecting a -30% shock at Year 3).
    """
    rng = np.random.default_rng(42)
    n_months = int(years * 12)
    n_days_total = n_months * TRADING_DAYS_MO
    n_hist = len(daily_port_returns)

    # Pre-build overlapping 5-day historical return blocks (circular wrap for boundary fairness)
    padded = np.concatenate([daily_port_returns, daily_port_returns[: block_size_days - 1]])
    blocks = np.lib.stride_tricks.sliding_window_view(padded, block_size_days)  # shape: (n_hist, block_size)

    n_blocks_needed = int(np.ceil(n_days_total / block_size_days))
    block_indices = rng.integers(0, len(blocks), size=(n_paths, n_blocks_needed))
    sim_daily = blocks[block_indices].reshape(n_paths, n_blocks_needed * block_size_days)[:, :n_days_total]

    # Compound each 21-trading-day slice into monthly return factors: shape (n_paths, n_months)
    monthly_factors = np.prod(1.0 + sim_daily.reshape(n_paths, n_months, TRADING_DAYS_MO), axis=2)

    # Vectorized Monthly SIP compounding across all 10,000 paths simultaneously
    wealth_paths = np.zeros((n_paths, n_months), dtype=np.float64)
    stress_paths = np.zeros((n_paths, n_months), dtype=np.float64)
    crash_month = max(1, n_months // 2)  # Mid-journey crash at ~Month 30
    crash_mult = 1.0 + (crash_shock_pct / 100.0)

    bal = np.zeros(n_paths, dtype=np.float64)
    bal_stress = np.zeros(n_paths, dtype=np.float64)
    for m in range(n_months):
        f_m = monthly_factors[:, m]
        bal = (bal + monthly_sip_inr) * f_m
        wealth_paths[:, m] = bal

        f_stress = f_m * crash_mult if m == crash_month else f_m
        bal_stress = (bal_stress + monthly_sip_inr) * f_stress
        stress_paths[:, m] = bal_stress

    total_invested = float(monthly_sip_inr * n_months)

    # Compute exact theoretical 12% XIRR target corpus for the exact same monthly schedule
    r_mo_target = (1.0 + target_xirr_pct / 100.0) ** (1.0 / 12.0) - 1.0
    target_corpus = float(monthly_sip_inr * sum((1.0 + r_mo_target) ** (n_months - m) for m in range(n_months)))

    # Fan Chart Percentiles across every month (1..60)
    months_arr = np.arange(1, n_months + 1)
    fan_df = pd.DataFrame({
        "Month": months_arr,
        "Year": np.round(months_arr / 12.0, 2),
        "TotalInvested_INR": np.round(months_arr * monthly_sip_inr, 0),
        "P5_CrashFloor_INR": np.round(np.percentile(wealth_paths, 5, axis=0), 0),
        "P10_Downside_INR": np.round(np.percentile(wealth_paths, 10, axis=0), 0),
        "P25_Cautious_INR": np.round(np.percentile(wealth_paths, 25, axis=0), 0),
        "P50_Median_INR": np.round(np.percentile(wealth_paths, 50, axis=0), 0),
        "P75_Optimistic_INR": np.round(np.percentile(wealth_paths, 75, axis=0), 0),
        "P90_BullUpside_INR": np.round(np.percentile(wealth_paths, 90, axis=0), 0),
    })

    final_vals = wealth_paths[:, -1]
    final_stress = stress_paths[:, -1]

    # Fast approximate annualized XIRR for terminal quantiles via binary search on schedule FV
    def _corpus_to_xirr(corpus: float) -> float:
        lo, hi = -0.50, 1.50
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            rm = (1.0 + mid) ** (1.0 / 12.0) - 1.0
            fv = monthly_sip_inr * sum((1.0 + rm) ** (n_months - m) for m in range(n_months))
            if fv < corpus:
                lo = mid
            else:
                hi = mid
        return round(0.5 * (lo + hi) * 100.0, 2)

    p5_fin = float(np.percentile(final_vals, 5))
    p10_fin = float(np.percentile(final_vals, 10))
    p50_fin = float(np.percentile(final_vals, 50))
    p90_fin = float(np.percentile(final_vals, 90))
    stress_p50 = float(np.percentile(final_stress, 50))

    prob_loss = round(float(np.mean(final_vals < total_invested) * 100.0), 2)
    prob_beat_target = round(float(np.mean(final_vals >= target_corpus) * 100.0), 1)
    prob_stress_profit = round(float(np.mean(final_stress >= total_invested) * 100.0), 1)

    summary = {
        "n_paths": n_paths,
        "block_size_days": block_size_days,
        "years": years,
        "monthly_sip_inr": monthly_sip_inr,
        "total_invested_inr": round(total_invested, 0),
        "target_xirr_pct": target_xirr_pct,
        "target_corpus_inr": round(target_corpus, 0),
        "P5_CrashFloor_INR": round(p5_fin, 0),
        "P5_XIRR_Pct": _corpus_to_xirr(p5_fin),
        "P10_Downside_INR": round(p10_fin, 0),
        "P50_Median_INR": round(p50_fin, 0),
        "P50_Median_XIRR_Pct": _corpus_to_xirr(p50_fin),
        "P90_BullUpside_INR": round(p90_fin, 0),
        "P90_XIRR_Pct": _corpus_to_xirr(p90_fin),
        "Prob_CapitalLoss_Pct": prob_loss,
        "Prob_BeatTargetXIRR_Pct": prob_beat_target,
        "CrashStress_Shock_Pct": crash_shock_pct,
        "CrashStress_Month": crash_month,
        "CrashStress_P50_INR": round(stress_p50, 0),
        "CrashStress_ProbProfit_Pct": prob_stress_profit,
    }
    return {"fan_chart_df": fan_df, "summary": summary}


def run_markowitz_and_monte_carlo(
    scheme_codes: list[int],
    monthly_sip_inr: float = 10000.0,
    horizon_years: int = 5,
    max_fund_weight: float = 0.50,
    rf_annual_pct: float = DEFAULT_RF_PCT,
    n_paths: int = 10000,
) -> dict:
    """
    Master Model 10 Runner:
      1. Aligns daily returns across the selected multi-AMC portfolio basket
      2. Runs Zero-Leakage 70/30 Chronological OOS Backtest across 4 strategies
      3. Fits Full-Sample Ledoit-Wolf Markowitz Efficient Frontier & Optimal Allocations
      4. Runs 10,000-Path 5-Day Block-Bootstrap Monte Carlo SIP + -30% Crash Stress on Max-Sharpe vs. Equal-Weight
    """
    piv, meta = _load_aligned_basket_returns(scheme_codes)
    if piv.empty or piv.shape[1] < 2 or len(piv) < 220:
        return {}

    rf_ann = rf_annual_pct / 100.0
    ret_mat = piv.to_numpy(dtype=np.float64)
    codes = list(piv.columns)

    # 1. Zero-Leakage 70/30 Chronological OOS Portfolio Backtest
    split_idx = int(len(piv) * 0.70)
    tr_mat = ret_mat[:split_idx]
    oos_mat = ret_mat[split_idx:]

    oos_sol = _solve_markowitz_strategies(tr_mat, rf_ann=rf_ann, max_weight=max_fund_weight)
    oos_rows = []
    for strat_name, w in oos_sol["weights"].items():
        m_oos = _eval_realized_portfolio_oos(oos_mat, w, rf_ann)
        oos_rows.append({"Strategy": strat_name, **m_oos})
    oos_backtest_df = pd.DataFrame(oos_rows).sort_values("OOS_Sharpe", ascending=False).reset_index(drop=True)

    # 2. Full-Sample Production Ledoit-Wolf Optimization & Efficient Frontier
    full_sol = _solve_markowitz_strategies(ret_mat, rf_ann=rf_ann, max_weight=max_fund_weight)
    mu_ann = full_sol["mu_ann"]
    cov_ann = full_sol["cov_ann"]

    strat_rows = []
    for strat_name, w in full_sol["weights"].items():
        r, v, s = _portfolio_stats(w, mu_ann, cov_ann, rf_ann)
        strat_rows.append({
            "Strategy": strat_name,
            "Expected_AnnRet_Pct": round(r * 100.0, 2),
            "Expected_AnnVol_Pct": round(v * 100.0, 2),
            "Sharpe_Ratio": round(s, 3),
        })
    strategies_df = pd.DataFrame(strat_rows).sort_values("Sharpe_Ratio", ascending=False).reset_index(drop=True)

    # Weights Comparison Matrix (Fund x Strategy %)
    w_rows = []
    for i, c in enumerate(codes):
        w_rows.append({
            "SchemeCode": int(c),
            "AMC": meta[c]["AMC"],
            "Tier": meta[c]["Tier"],
            "SchemeName": meta[c]["SchemeName"],
            "Hist_AnnRet_Pct": round(float(mu_ann[i] * 100.0), 2),
            "Hist_AnnVol_Pct": round(float(np.sqrt(cov_ann[i, i]) * 100.0), 2),
            "Equal_Weight_Pct": round(float(full_sol["weights"]["Equal Weight (1/N Naive)"][i] * 100.0), 1),
            "Risk_Parity_Pct": round(float(full_sol["weights"]["Inverse-Vol Risk Parity"][i] * 100.0), 1),
            "Min_Var_Pct": round(float(full_sol["weights"]["Minimum Variance (Ledoit-Wolf)"][i] * 100.0), 1),
            "Max_Sharpe_Pct": round(float(full_sol["weights"]["Max Sharpe Tangency (Ledoit-Wolf)"][i] * 100.0), 1),
        })
    weights_df = pd.DataFrame(w_rows).sort_values("Max_Sharpe_Pct", ascending=False).reset_index(drop=True)

    frontier_df, cloud_df = _compute_efficient_frontier(
        mu_ann, cov_ann, rf_ann, full_sol["eff_max_weight"], n_frontier=30, n_cloud=1500
    )

    # 3. 10,000-Path Block-Bootstrap Monte Carlo SIP on Max-Sharpe Portfolio vs. Equal-Weight Baseline
    w_ms = full_sol["weights"]["Max Sharpe Tangency (Ledoit-Wolf)"]
    w_eq = full_sol["weights"]["Equal Weight (1/N Naive)"]

    mc_max_sharpe = run_block_bootstrap_monte_carlo_sip(
        ret_mat @ w_ms, monthly_sip_inr=monthly_sip_inr, years=horizon_years, n_paths=n_paths
    )
    mc_equal_wt = run_block_bootstrap_monte_carlo_sip(
        ret_mat @ w_eq, monthly_sip_inr=monthly_sip_inr, years=horizon_years, n_paths=n_paths
    )

    best_oos = oos_backtest_df.iloc[0]
    ms_sum = mc_max_sharpe["summary"]
    eq_sum = mc_equal_wt["summary"]

    notes = {
        "finance_context": (
            f"Markowitz Modern Portfolio Theory (MPT) solves for the exact fund weights maximizing risk-adjusted return "
            f"(Sharpe over India's {rf_annual_pct:.2f}% RBI T-Bill) under a {max_fund_weight*100:.0f}% single-fund cap. "
            f"Pairing optimization with 10,000-path Block-Bootstrap Monte Carlo shows investors not just average outcomes, "
            f"but realistic crash-floor survival probabilities."
        ),
        "ds_methodology": (
            f"Ledoit-Wolf Shrinkage Covariance (α = {full_sol['shrinkage_alpha']}) stabilizes noisy sample correlations "
            f"inside convex SLSQP optimization, verified via a zero-leakage 70/30 chronological OOS backtest. "
            f"Monte Carlo uses 5-day Moving Block Bootstrap ({n_paths:,} paths) to preserve fat Indian equity tails & volatility clustering."
        ),
        "key_insight": (
            f"Zero-Leakage OOS Backtest Winner ({len(oos_mat)} unseen days): {best_oos['Strategy']} "
            f"(OOS Sharpe = {best_oos['OOS_Sharpe']}, OOS CAGR = {best_oos['OOS_CAGR_Pct']}%, MaxDD = {best_oos['OOS_MaxDrawdown_Pct']}%). "
            f"10,000-Path 5Y Rs {monthly_sip_inr:,.0f}/mo SIP (Max-Sharpe Mix, Rs {ms_sum['total_invested_inr']:,.0f} invested): "
            f"P50 Median = Rs {ms_sum['P50_Median_INR']:,.0f} ({ms_sum['P50_Median_XIRR_Pct']}% XIRR) | "
            f"P5 Crash Floor = Rs {ms_sum['P5_CrashFloor_INR']:,.0f} | P(Beat 12% XIRR) = {ms_sum['Prob_BeatTargetXIRR_Pct']}% "
            f"(vs. {eq_sum['Prob_BeatTargetXIRR_Pct']}% for Equal Weight)."
        ),
        "graph_summary": (
            f"Efficient Frontier & 10,000-Path SIP Fan Chart show Max-Sharpe Ledoit-Wolf allocation lifting median "
            f"5-year SIP wealth to Rs {ms_sum['P50_Median_INR']:,.0f} while maintaining {ms_sum['CrashStress_ProbProfit_Pct']}% "
            f"profit probability even if a sudden -30% crash hits mid-journey (Month {ms_sum['CrashStress_Month']})."
        ),
        "table_summary": (
            f"Benchmarked 4 bounded allocations across {len(codes)} funds ({len(piv):,} aligned trading days: "
            f"{piv.index.min().strftime('%Y-%m-%d')} to {piv.index.max().strftime('%Y-%m-%d')}); compare OOS_Sharpe "
            f"and OOS_MaxDrawdown_Pct before finalizing weights."
        ),
    }

    return {
        "aligned_days": int(len(piv)),
        "aligned_range": f"{piv.index.min().strftime('%Y-%m-%d')} to {piv.index.max().strftime('%Y-%m-%d')}",
        "oos_days": int(len(oos_mat)),
        "ledoit_wolf_shrinkage": full_sol["shrinkage_alpha"],
        "weights_df": weights_df,
        "strategies_df": strategies_df,
        "oos_backtest_df": oos_backtest_df,
        "frontier_df": frontier_df,
        "cloud_df": cloud_df,
        "mc_max_sharpe": mc_max_sharpe,
        "mc_equal_weight": mc_equal_wt,
        "notes": notes,
    }


if __name__ == "__main__":
    print("🎯 Testing Model 10 of 10 (model10_markowitz_monte_carlo.py): Markowitz MPT + 10,000-Path Block-Bootstrap Monte Carlo...")

    # Assemble a realistic 5-fund cross-AMC investor basket (Giants + Quantum + Peers)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    target_patterns = [
        "%Quantum Value%",
        "%Parag Parikh Flexi Cap%",
        "%HDFC Flexi Cap%",
        "%SBI FOCUSED%",
        "%ICICI Prudential Focused%",
    ]
    picked_codes = []
    for pat in target_patterns:
        row = con.execute(
            "SELECT SchemeCode, AMC, SchemeName FROM dim_schemes WHERE EquityType = 'Diversified' AND SchemeName LIKE ? LIMIT 1",
            [pat],
        ).df()
        if not row.empty:
            picked_codes.append(int(row.iloc[0]["SchemeCode"]))
    con.close()

    res = run_markowitz_and_monte_carlo(
        picked_codes,
        monthly_sip_inr=10000.0,
        horizon_years=5,
        max_fund_weight=0.50,
        n_paths=10000,
    )

    print(f"\n📅 Aligned Portfolio History: {res['aligned_days']:,} common NSE trading days ({res['aligned_range']})")
    print(f"🧊 Ledoit-Wolf Covariance Shrinkage Intensity (α): {res['ledoit_wolf_shrinkage']}")

    print("\n⚖️  1. Zero-Leakage 70/30 Chronological OOS Portfolio Backtest (Fixed Train Weights -> Unseen Test Days):")
    print(res["oos_backtest_df"].to_string(index=False))

    print("\n🧩 2. Full-Sample Ledoit-Wolf Optimal Fund Allocations (Max 50% Cap per Fund):")
    w_cols = ["AMC", "SchemeName", "Hist_AnnRet_Pct", "Hist_AnnVol_Pct", "Equal_Weight_Pct", "Risk_Parity_Pct", "Min_Var_Pct", "Max_Sharpe_Pct"]
    print(res["weights_df"][w_cols].to_string(index=False))

    print("\n📈 3. In-Sample Efficient Frontier Strategy Comparison (Rf = 5.88% RBI T-Bill):")
    print(res["strategies_df"].to_string(index=False))
    print(f"   • Efficient Frontier Points Generated: {len(res['frontier_df'])} Pareto points + {len(res['cloud_df']):,} random feasible portfolios")

    ms = res["mc_max_sharpe"]["summary"]
    eq = res["mc_equal_weight"]["summary"]
    print(f"\n🎲 4. 10,000-Path 5-Day Block-Bootstrap Monte Carlo SIP (Rs {ms['monthly_sip_inr']:,.0f}/mo × {ms['years']}Y | Invested: Rs {ms['total_invested_inr']:,.0f}):")
    mc_comp = pd.DataFrame([
        {
            "Portfolio": "Max-Sharpe (Ledoit-Wolf)",
            "P5_CrashFloor": f"Rs {ms['P5_CrashFloor_INR']:,.0f} ({ms['P5_XIRR_Pct']}%)",
            "P50_Median": f"Rs {ms['P50_Median_INR']:,.0f} ({ms['P50_Median_XIRR_Pct']}%)",
            "P90_BullUpside": f"Rs {ms['P90_BullUpside_INR']:,.0f} ({ms['P90_XIRR_Pct']}%)",
            "Prob_Loss": f"{ms['Prob_CapitalLoss_Pct']}%",
            "Prob_Beat12Pct": f"{ms['Prob_BeatTargetXIRR_Pct']}%",
            "Crash30_P50": f"Rs {ms['CrashStress_P50_INR']:,.0f} ({ms['CrashStress_ProbProfit_Pct']}% profit)",
        },
        {
            "Portfolio": "Equal Weight (1/N Naive)",
            "P5_CrashFloor": f"Rs {eq['P5_CrashFloor_INR']:,.0f} ({eq['P5_XIRR_Pct']}%)",
            "P50_Median": f"Rs {eq['P50_Median_INR']:,.0f} ({eq['P50_Median_XIRR_Pct']}%)",
            "P90_BullUpside": f"Rs {eq['P90_BullUpside_INR']:,.0f} ({eq['P90_XIRR_Pct']}%)",
            "Prob_Loss": f"{eq['Prob_CapitalLoss_Pct']}%",
            "Prob_Beat12Pct": f"{eq['Prob_BeatTargetXIRR_Pct']}%",
            "Crash30_P50": f"Rs {eq['CrashStress_P50_INR']:,.0f} ({eq['CrashStress_ProbProfit_Pct']}% profit)",
        },
    ])
    print(mc_comp.to_string(index=False))

    print(f"\n💡 Model 10 Key Insight:\n   {res['notes']['key_insight']}")
    print(f"\n📊 Graph Summary:\n   {res['notes']['graph_summary']}")