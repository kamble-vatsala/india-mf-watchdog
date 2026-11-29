"""
FastAPI Phase B AI/ML/Quant Router (/api/models/*)
Maps cleanly 1-to-1 onto all 10 Standalone Model Files (src/models/model01..model10):
  - M01: CAPM Alpha/Beta & 8-Sector OLS vs. Ridge (L2) vs. Lasso (L1)
  - M02: KNN Behavioral Peer & Alternative Finder (+ ISIN Stock Overlap)
  - M03: Embargoed Platt-Calibrated XGBoost + Exact TreeSHAP Drawdown Classifier
  - M04: Embargoed Random Forest Quarterly Alpha Regressor + Permutation XAI
  - M05: Unsupervised PCA + K-Means Fund Archetype Clustering
  - M06: Unsupervised Isolation Forest Multivariate NAV Anomaly Watchdog
  - M07: GARCH(1,1) Conditional Volatility Clustering & Dynamic 95% VaR
  - M08: Hamilton Markov-Switching Market Regimes & Crisis Shield Scorecard
  - M09: Deep Learning MLP Neural Volatility Forecaster + Permutation XAI
  - M10: Markowitz Ledoit-Wolf Efficient Frontier + 10,000-Path Block-Bootstrap Monte Carlo SIP
  + Unified Executive Watchdog Risk Brief (/api/models/watchdog-brief/{scheme_code}) for Tab 4
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.analytics.spc_risk_control import compute_spc_capability_scorecard
from src.api.utils import matrix_df_to_heatmap, sanitize_for_json, ttl_cache

from src.models.model01_capm_ridge_beta import analyze_scheme_factor_model, run_universe_capm_summary
from src.models.model02_knn_peer_finder import evaluate_knn_distance_benchmark, find_behavioral_peers
from src.models.model03_xgb_drawdown_classifier import run_universe_drawdown_radar, train_scheme_drawdown_classifier
from src.models.model04_random_forest_alpha import run_random_forest_alpha_engine
from src.models.model05_pca_kmeans_archetypes import run_pca_kmeans_archetypes
from src.models.model06_isolation_forest_anomalies import detect_scheme_nav_anomalies, scan_universe_live_anomalies
from src.models.model07_garch_volatility import analyze_scheme_garch_volatility, scan_universe_garch_volatility
from src.models.model08_hmm_market_regimes import run_market_regime_detector
from src.models.model09_mlp_neural_risk import run_mlp_neural_risk_engine
from src.models.model10_markowitz_monte_carlo import run_markowitz_and_monte_carlo

router = APIRouter(prefix="/api/models", tags=["Phase B: 10-Model AI/ML/Quant Suite"])


class MarkowitzMonteCarloRequest(BaseModel):
    scheme_codes: list[int] = Field(..., min_length=2, max_length=10)
    monthly_sip_inr: float = Field(10000.0, ge=500.0, le=1000000.0)
    horizon_years: int = Field(5, ge=1, le=10)
    max_fund_weight: float = Field(0.50, ge=0.20, le=1.00)
    rf_annual_pct: float = Field(5.88, ge=0.0, le=15.0)
    n_paths: int = Field(10000, ge=1000, le=10000)


# ==============================================================================
# MODEL 1: CAPM & Regularized 8-Sector Factor Regression (OLS vs Ridge vs Lasso)
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m01_universe(equity_type: str, rf_pct: float) -> dict:
    df, notes = run_universe_capm_summary(equity_type=equity_type, rf_annual_pct=rf_pct)
    return sanitize_for_json({"count": len(df), "rows": df, "notes": notes})


@ttl_cache(ttl_seconds=3600)
def _cached_m01_scheme(scheme_code: int, rf_pct: float) -> dict:
    res = analyze_scheme_factor_model(scheme_code=scheme_code, rf_annual_pct=rf_pct)
    return sanitize_for_json(res) if res else {}


@router.get("/m01/capm-universe")
def api_m01_universe(equity_type: str = Query("Diversified"), rf_pct: float = Query(5.88, ge=0.0, le=15.0)):
    return _cached_m01_universe(equity_type, rf_pct)


@router.get("/m01/capm-factor/{scheme_code}")
def api_m01_scheme(scheme_code: int, rf_pct: float = Query(5.88, ge=0.0, le=15.0)):
    res = _cached_m01_scheme(scheme_code, rf_pct)
    if not res:
        raise HTTPException(status_code=404, detail=f"Insufficient history for Model 1 on SchemeCode {scheme_code}.")
    return res


# ==============================================================================
# MODEL 2: KNN Behavioral Peer & Alternative Finder (+ ISIN Stock Overlap)
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m02_benchmark(equity_type: str) -> dict:
    df, notes = evaluate_knn_distance_benchmark(equity_type=equity_type)
    return sanitize_for_json({"benchmark": df, "notes": notes})


@ttl_cache(ttl_seconds=3600)
def _cached_m02_peers(scheme_code: int, k: int, metric: str, equity_type: str, exclude_same_amc: bool) -> dict:
    res = find_behavioral_peers(
        scheme_code=scheme_code, k=k, metric=metric, equity_type=equity_type, exclude_same_amc=exclude_same_amc
    )
    return sanitize_for_json(res) if res else {}


@router.get("/m02/knn-benchmark")
def api_m02_benchmark(equity_type: str = Query("Diversified")):
    return _cached_m02_benchmark(equity_type)


@router.get("/m02/knn-peers/{scheme_code}")
def api_m02_peers(
    scheme_code: int,
    k: int = Query(5, ge=2, le=10),
    metric: str = Query("euclidean", pattern="^(euclidean|cosine)$"),
    equity_type: str = Query("Diversified"),
    exclude_same_amc: bool = Query(False),
):
    res = _cached_m02_peers(scheme_code, k, metric, equity_type, exclude_same_amc)
    if not res:
        raise HTTPException(status_code=404, detail=f"SchemeCode {scheme_code} not found in {equity_type} KNN universe.")
    return res


# ==============================================================================
# MODEL 3: Embargoed Platt-Calibrated XGBoost + Exact TreeSHAP Drawdown Classifier
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m03_radar(equity_type: str) -> dict:
    radar_df, panel_eval, notes = run_universe_drawdown_radar(equity_type=equity_type)
    return sanitize_for_json({"radar": radar_df, "panel_eval": panel_eval, "notes": notes})


@ttl_cache(ttl_seconds=3600)
def _cached_m03_scheme(scheme_code: int) -> dict:
    res = train_scheme_drawdown_classifier(scheme_code=scheme_code)
    return sanitize_for_json(res) if res else {}


@router.get("/m03/drawdown-radar")
def api_m03_radar(equity_type: str = Query("Diversified")):
    return _cached_m03_radar(equity_type)


@router.get("/m03/drawdown-scheme/{scheme_code}")
def api_m03_scheme(scheme_code: int):
    res = _cached_m03_scheme(scheme_code)
    if not res:
        raise HTTPException(status_code=404, detail=f"Insufficient history for Model 3 on SchemeCode {scheme_code}.")
    return res


# ==============================================================================
# MODEL 4: Embargoed Random Forest Quarterly Active-Alpha Regressor & XAI
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m04_rf(equity_type: str, focus_scheme_code: int | None) -> dict:
    res = run_random_forest_alpha_engine(equity_type=equity_type, focus_scheme_code=focus_scheme_code)
    return sanitize_for_json(res) if res else {}


@router.get("/m04/rf-alpha")
def api_m04_rf_alpha(
    equity_type: str = Query("Diversified"),
    focus_scheme_code: int | None = Query(None),
):
    res = _cached_m04_rf(equity_type, focus_scheme_code)
    if not res:
        raise HTTPException(status_code=404, detail="Unable to compute Random Forest alpha panel.")
    return res


# ==============================================================================
# MODEL 5: Unsupervised PCA + K-Means Behavioral Fund Archetypes
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m05_pca_kmeans(equity_type: str, n_clusters: int | None) -> dict:
    res = run_pca_kmeans_archetypes(equity_type=equity_type, n_clusters=n_clusters)
    return sanitize_for_json(res) if res else {}


@router.get("/m05/pca-kmeans")
def api_m05_pca_kmeans(
    equity_type: str = Query("Diversified"),
    n_clusters: int | None = Query(None, ge=2, le=7),
):
    res = _cached_m05_pca_kmeans(equity_type, n_clusters)
    if not res:
        raise HTTPException(status_code=404, detail="Unable to compute PCA + K-Means archetypes.")
    return res


# ==============================================================================
# MODEL 6: Unsupervised Isolation Forest Multivariate NAV Anomaly Watchdog
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m06_universe(equity_type: str, contamination: float) -> dict:
    df, notes = scan_universe_live_anomalies(equity_type=equity_type, contamination=contamination)
    return sanitize_for_json({"rows": df, "notes": notes})


@ttl_cache(ttl_seconds=3600)
def _cached_m06_scheme(scheme_code: int, contamination: float) -> dict:
    res = detect_scheme_nav_anomalies(scheme_code=scheme_code, contamination=contamination)
    return sanitize_for_json(res) if res else {}


@router.get("/m06/anomalies-universe")
def api_m06_universe(
    equity_type: str = Query("Diversified"),
    contamination: float = Query(0.08, ge=0.01, le=0.25),
):
    return _cached_m06_universe(equity_type, contamination)


@router.get("/m06/anomalies-scheme/{scheme_code}")
def api_m06_scheme(
    scheme_code: int,
    contamination: float = Query(0.02, ge=0.005, le=0.15),
):
    res = _cached_m06_scheme(scheme_code, contamination)
    if not res:
        raise HTTPException(status_code=404, detail=f"Insufficient history for Model 6 on SchemeCode {scheme_code}.")
    return res


# ==============================================================================
# MODEL 7: GARCH(1,1) Conditional Volatility Clustering & Dynamic 95% VaR
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m07_universe(equity_type: str) -> dict:
    df, notes = scan_universe_garch_volatility(equity_type=equity_type)
    return sanitize_for_json({"rows": df, "notes": notes})


@ttl_cache(ttl_seconds=3600)
def _cached_m07_scheme(scheme_code: int) -> dict:
    res = analyze_scheme_garch_volatility(scheme_code=scheme_code)
    return sanitize_for_json(res) if res else {}


@router.get("/m07/garch-universe")
def api_m07_universe(equity_type: str = Query("Diversified")):
    return _cached_m07_universe(equity_type)


@router.get("/m07/garch-scheme/{scheme_code}")
def api_m07_scheme(scheme_code: int):
    res = _cached_m07_scheme(scheme_code)
    if not res:
        raise HTTPException(status_code=404, detail=f"Insufficient history (>=180d) for GARCH on SchemeCode {scheme_code}.")
    return res


# ==============================================================================
# MODEL 8: Hamilton Markov-Switching Market Regimes & Crisis Shield Scorecard
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m08_regimes(k_regimes: int) -> dict:
    res = run_market_regime_detector(k_regimes=k_regimes)
    tm_df = res["transition_matrix_df"]
    tm_table = tm_df.reset_index().rename(columns={"index": "From_Regime"})
    return sanitize_for_json({
        "k_regimes": res["k_regimes"],
        "latest_date": res["latest_date"],
        "current_regime": res["current_regime"],
        "current_stress_prob_pct": res["current_stress_prob_pct"],
        "model_comparison": res["model_comparison_df"],
        "regime_summary": res["regime_summary_df"],
        "transition_matrix_table": tm_table,
        "transition_matrix_heatmap": matrix_df_to_heatmap(tm_df),
        "oos_validation": res["oos_validation_df"],
        "timeline": res["timeline_df"],
        "fund_regime_scorecard": res["fund_regime_scorecard_df"],
        "notes": res["notes"],
    })


@router.get("/m08/market-regimes")
def api_m08_regimes(k_regimes: int = Query(2, ge=2, le=3)):
    return _cached_m08_regimes(k_regimes)


# ==============================================================================
# MODEL 9: Deep Learning MLP Neural Volatility Forecaster + Permutation XAI
# ==============================================================================
@ttl_cache(ttl_seconds=3600)
def _cached_m09_mlp(equity_type: str, focus_scheme_code: int | None) -> dict:
    res = run_mlp_neural_risk_engine(equity_type=equity_type, focus_scheme_code=focus_scheme_code)
    return sanitize_for_json(res) if res else {}


@router.get("/m09/mlp-risk")
def api_m09_mlp_risk(
    equity_type: str = Query("Diversified"),
    focus_scheme_code: int | None = Query(None),
):
    res = _cached_m09_mlp(equity_type, focus_scheme_code)
    if not res:
        raise HTTPException(status_code=404, detail="Unable to run Deep MLP neural risk panel.")
    return res


# ==============================================================================
# MODEL 10: Markowitz Ledoit-Wolf Efficient Frontier + 10K-Path Monte Carlo SIP
# ==============================================================================
@router.post("/m10/markowitz-mc")
def api_m10_markowitz_mc(req: MarkowitzMonteCarloRequest):
    res = run_markowitz_and_monte_carlo(
        scheme_codes=req.scheme_codes,
        monthly_sip_inr=req.monthly_sip_inr,
        horizon_years=req.horizon_years,
        max_fund_weight=req.max_fund_weight,
        rf_annual_pct=req.rf_annual_pct,
        n_paths=req.n_paths,
    )
    if not res:
        raise HTTPException(
            status_code=400,
            detail="Selected funds require at least 220 common aligned NSE trading days for Markowitz + Monte Carlo.",
        )
    return sanitize_for_json(res)


# ==============================================================================
# TAB 4 UNIFIED EXECUTIVE WATCHDOG BRIEF (Grounded 5-Signal Risk Synthesis)
# ==============================================================================
@ttl_cache(ttl_seconds=1800)
def _cached_watchdog_brief(scheme_code: int) -> dict:
    """
    Synthesizes 5 independent risk pillars (SPC Cpk, Isolation Forest, GARCH(1,1),
    Markov Market Regime, and Calibrated XGBoost Drawdown Risk) into one plain-English
    executive Watchdog Risk Brief with zero external paid-API dependency.
    """
    spc_df, _ = compute_spc_capability_scorecard(equity_type="All")
    spc_match = spc_df[spc_df["SchemeCode"] == scheme_code]
    if spc_match.empty:
        return {}

    s_row = spc_match.iloc[0]
    m08 = _cached_m08_regimes(2)
    m06 = _cached_m06_scheme(scheme_code, 0.02)
    m07 = _cached_m07_scheme(scheme_code)
    m03 = _cached_m03_scheme(scheme_code)

    # Compute an intuitive 0-100 Composite Watchdog Risk Score (lower = calmer, higher = alert)
    stress_prob = float(m08.get("current_stress_prob_pct") or 15.0)
    dd_prob = float(m03.get("live_risk_prob_pct") or 20.0) if m03 else 20.0
    garch_ratio = float(m07["live_snapshot"].get("vol_regime_ratio") or 1.0) if m07 else 1.0
    iso_30d = int(m06.get("recent_30d_flags") or 0) if m06 else 0
    cpk_val = float(s_row["Cpk"]) if s_row["Cpk"] is not None else 0.75

    composite_score = round(
        min(
            100.0,
            max(
                5.0,
                0.25 * stress_prob
                + 0.35 * dd_prob
                + 20.0 * max(0.0, garch_ratio - 0.75)
                + 8.0 * min(iso_30d, 3)
                + 15.0 * max(0.0, 1.0 - cpk_val),
            ),
        ),
        1,
    )

    if composite_score >= 55.0:
        overall_verdict = "RED ALERT — Elevated Tail & Regime Risk (Stagger Entries / Audit Exposure)"
    elif composite_score >= 30.0:
        overall_verdict = "AMBER WATCH — Normal Equity Turbulence (Maintain Disciplined SIP)"
    else:
        overall_verdict = "GREEN CLEAR — Calm Macro & In-Control Fund Process"

    pillars = [
        {
            "Pillar": "1. Macro Market Regime (Model 8 HMM)",
            "Reading": f"{m08['current_regime']} ({stress_prob:.1f}% Stress Prob)",
            "Status": "ALERT" if stress_prob >= 45.0 else "NORMAL",
        },
        {
            "Pillar": "2. Six Sigma Stability (Module 7 SPC)",
            "Reading": f"Cpk = {s_row['Cpk']} | {s_row['Sigma_Level']}σ | {s_row['Shock_DPMO']:,.0f} DPMO",
            "Status": "ALERT" if "OUT OF CONTROL" in str(s_row["Recent30D_Status"]) else "NORMAL",
        },
        {
            "Pillar": "3. Conditional Volatility (Model 7 GARCH)",
            "Reading": (
                f"Current {m07['live_snapshot']['current_garch_ann_vol_pct']}% vs. Long-Run "
                f"{m07['live_snapshot']['long_run_ann_vol_pct']}% | Dyn 95% VaR: {m07['live_snapshot']['dynamic_var95_1d_pct']}%"
                if m07 else "History < 180d (GARCH Skipped)"
            ),
            "Status": "ALERT" if garch_ratio >= 1.25 else "NORMAL",
        },
        {
            "Pillar": "4. Forward 20D Crash Risk (Model 3 XGB+SHAP)",
            "Reading": (
                f"{dd_prob:.1f}% Prob of >=4% Dip [{m03['live_risk_band']}]"
                if m03 else "History < 220d (XGBoost Skipped)"
            ),
            "Status": "ALERT" if dd_prob >= 40.0 else "NORMAL",
        },
        {
            "Pillar": "5. Multivariate Anomalies (Model 6 IsoForest)",
            "Reading": m06["latest_status"] if m06 else "History < 120d (IsoForest Skipped)",
            "Status": "ALERT" if iso_30d >= 2 else "NORMAL",
        },
    ]

    brief_bullets = [
        f"Macro Backdrop ({m08['latest_date']}): Nifty 50 sits in '{m08['current_regime']}' with a {stress_prob:.1f}% causal probability of a High-Vol Stress regime.",
        f"Six Sigma Process Capability: {s_row['SchemeName']} ({s_row['AMC']}) carries Cpk = {s_row['Cpk']} ({s_row['Sigma_Level']}σ) with daily 3σ limits at [{s_row['LCL_3Sigma_Pct']}%, +{s_row['UCL_3Sigma_Pct']}%] — status: {s_row['Recent30D_Status']}.",
        (
            f"Dynamic Volatility & Tail Risk: GARCH(1,1) estimates current annualized volatility at {m07['live_snapshot']['current_garch_ann_vol_pct']}% "
            f"(Shock Half-Life: {m07['params']['shock_half_life_days']} trading days) and 1-day 95% Dynamic VaR at {m07['live_snapshot']['dynamic_var95_1d_pct']}%."
            if m07 else "GARCH volatility requires >=180 trading days; monitor via SPC bounds."
        ),
        (
            f"Forward 20D Crash Watch & Anomalies: Calibrated XGBoost puts 20-day >=4% drawdown risk at {dd_prob:.1f}% "
            f"(top TreeSHAP driver: {m03['local_shap_today'][0]['Feature']} = {m03['local_shap_today'][0]['Current_Value']}), "
            f"while Isolation Forest reports '{m06['latest_status'] if m06 else 'N/A'}'."
            if m03 else "Forward XGBoost risk requires >=220 trading days of history."
        ),
    ]

    return sanitize_for_json({
        "scheme_code": int(scheme_code),
        "scheme_name": str(s_row["SchemeName"]),
        "amc": str(s_row["AMC"]),
        "tier": str(s_row["Tier"]),
        "as_of_date": m08["latest_date"],
        "composite_risk_score_0_100": composite_score,
        "overall_verdict": overall_verdict,
        "pillars": pillars,
        "executive_brief_bullets": brief_bullets,
    })


@router.get("/watchdog-brief/{scheme_code}")
def api_watchdog_brief(scheme_code: int):
    res = _cached_watchdog_brief(scheme_code)
    if not res:
        raise HTTPException(status_code=404, detail=f"No Watchdog Brief available for SchemeCode {scheme_code}.")
    return res