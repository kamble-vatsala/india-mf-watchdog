"""
FastAPI Phase A Analytics Router (/api/analytics/*)
Maps 1-to-1 onto all 7 Standalone Financial Analytics Modules (src/analytics/):
  1. /returns          & /returns/rolling/{scheme_code}  -> returns_engine.py
  2. /sip/simulate     & /sip/compare                    -> sip_wealth_engine.py
  3. /risk             & /risk/timeseries/{scheme_code}  -> risk_drawdown_engine.py
  4. /sector-pulse     & /sector-pulse/bubble-race       -> sector_pulse_engine.py
  5. /overlap/watchdog, /overlap/sebi-audit, /overlap/closet-indexers -> amc_overlap_watchdog.py
  6. /fund-dna         & /fund-dna/compare               -> fund_dna_radar.py
  7. /spc/scorecard    & /spc/chart/{scheme_code}        -> spc_risk_control.py
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.analytics.returns_engine import compute_multi_horizon_returns, get_scheme_rolling_returns
from src.analytics.sip_wealth_engine import compare_multi_scheme_sip, simulate_scheme_sip
from src.analytics.risk_drawdown_engine import compute_risk_drawdown_scorecard, get_scheme_risk_timeseries
from src.analytics.sector_pulse_engine import (
    build_animated_sector_bubble_frames,
    compute_correlation_regimes,
    compute_sector_rotation_scorecard,
)
from src.analytics.amc_overlap_watchdog import (
    analyze_portfolio_overlap_watchdog,
    detect_closet_indexers,
    scan_same_amc_sebi_50pct_breaches,
)
from src.analytics.fund_dna_radar import compare_funds_dna, compute_fund_dna_scores
from src.analytics.spc_risk_control import compute_spc_capability_scorecard, get_scheme_spc_control_chart
from src.api.utils import matrix_df_to_heatmap, sanitize_for_json, ttl_cache

router = APIRouter(prefix="/api/analytics", tags=["Phase A: 7 Financial Analytics Modules"])


# --- Request Bodies for Multi-Fund Endpoints ---
class MultiFundOverlapRequest(BaseModel):
    scheme_titles: list[str] = Field(..., min_length=2, max_length=8)
    portfolio_weights: list[float] | None = None


class MultiFundSIPRequest(BaseModel):
    scheme_codes: list[int] = Field(..., min_length=1, max_length=8)
    monthly_sip_inr: float = Field(10000.0, ge=500.0, le=1000000.0)
    years: int = Field(5, ge=1, le=8)
    annual_step_up_pct: float = Field(0.0, ge=0.0, le=50.0)


class MultiFundDNARequest(BaseModel):
    scheme_codes: list[int] = Field(..., min_length=1, max_length=6)
    equity_type: str = "Diversified"


# ==============================================================================
# MODULE 1: Multi-Horizon Trailing Returns & Rolling Consistency
# ==============================================================================
@ttl_cache(ttl_seconds=1800)
def _cached_returns_matrix(equity_type: str) -> dict:
    df, notes = compute_multi_horizon_returns(equity_type=equity_type)
    return sanitize_for_json({"count": len(df), "rows": df, "notes": notes})


@router.get("/returns")
def api_multi_horizon_returns(equity_type: str = Query("Diversified")):
    return _cached_returns_matrix(equity_type)


@router.get("/returns/rolling/{scheme_code}")
def api_scheme_rolling_returns(scheme_code: int):
    df, summary = get_scheme_rolling_returns(scheme_code)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"Insufficient rolling history for SchemeCode {scheme_code}.")
    return sanitize_for_json({"summary": summary, "series": df})


# ==============================================================================
# MODULE 2: Dedicated SIP Wealth, Step-Up SIP, Exact XIRR & COPQ Drag
# ==============================================================================
@router.get("/sip/simulate/{scheme_code}")
def api_simulate_sip(
    scheme_code: int,
    monthly_sip_inr: float = Query(10000.0, ge=500.0, le=1000000.0),
    years: int = Query(5, ge=1, le=8),
    annual_step_up_pct: float = Query(0.0, ge=0.0, le=50.0),
    regular_ter_drag_pct: float = Query(1.0, ge=0.0, le=3.0),
):
    curve_df, summary = simulate_scheme_sip(
        scheme_code=scheme_code,
        monthly_sip_inr=monthly_sip_inr,
        years=years,
        annual_step_up_pct=annual_step_up_pct,
        regular_ter_drag_pct=regular_ter_drag_pct,
    )
    if curve_df.empty:
        raise HTTPException(status_code=404, detail=f"Unable to simulate SIP for SchemeCode {scheme_code}.")
    return sanitize_for_json({"summary": summary, "curve": curve_df})


@router.post("/sip/compare")
def api_compare_sip(req: MultiFundSIPRequest):
    comp_df, notes = compare_multi_scheme_sip(
        scheme_codes=req.scheme_codes,
        monthly_sip_inr=req.monthly_sip_inr,
        years=req.years,
        annual_step_up_pct=req.annual_step_up_pct,
    )
    return sanitize_for_json({"rows": comp_df, "notes": notes})


# ==============================================================================
# MODULE 3: Volatility, Underwater Drawdowns, Capture Ratios & VaR/CVaR
# ==============================================================================
@ttl_cache(ttl_seconds=1800)
def _cached_risk_scorecard(equity_type: str, rf_pct: float) -> dict:
    df, notes = compute_risk_drawdown_scorecard(equity_type=equity_type, risk_free_rate_pct=rf_pct)
    return sanitize_for_json({"count": len(df), "rows": df, "notes": notes})


@router.get("/risk")
def api_risk_scorecard(
    equity_type: str = Query("Diversified"),
    rf_pct: float = Query(5.88, ge=0.0, le=15.0),
):
    return _cached_risk_scorecard(equity_type, rf_pct)


@router.get("/risk/timeseries/{scheme_code}")
def api_risk_timeseries(scheme_code: int):
    ts_df, summary = get_scheme_risk_timeseries(scheme_code)
    if ts_df.empty:
        raise HTTPException(status_code=404, detail=f"No risk time-series available for SchemeCode {scheme_code}.")
    return sanitize_for_json({"summary": summary, "series": ts_df})


# ==============================================================================
# MODULE 4: NSE Sector Rotation, Panic Correlation Contagion & Animated Bubble Race
# ==============================================================================
@ttl_cache(ttl_seconds=1800)
def _cached_sector_pulse(vix_threshold: float) -> dict:
    sec_df, sec_notes = compute_sector_rotation_scorecard()
    reg = compute_correlation_regimes(vix_stress_threshold=vix_threshold)
    return sanitize_for_json({
        "scorecard": sec_df,
        "notes": sec_notes,
        "correlation_regimes": {
            "vix_threshold": reg.get("vix_threshold"),
            "calm_days": reg.get("calm_days"),
            "stress_days": reg.get("stress_days"),
            "latest_vix": reg.get("latest_vix"),
            "avg_corr_full": reg.get("avg_corr_full"),
            "avg_corr_calm": reg.get("avg_corr_calm"),
            "avg_corr_stress": reg.get("avg_corr_stress"),
            "contagion_jump": reg.get("contagion_jump"),
            "most_correlated_pair": reg.get("most_correlated_pair"),
            "least_correlated_pair": reg.get("least_correlated_pair"),
            "graph_summary": reg.get("graph_summary"),
            "heatmap_full": matrix_df_to_heatmap(reg.get("corr_full")),
            "heatmap_calm": matrix_df_to_heatmap(reg.get("corr_calm")),
            "heatmap_stress": matrix_df_to_heatmap(reg.get("corr_stress")),
        },
    })


@ttl_cache(ttl_seconds=1800)
def _cached_bubble_race(window_days: int) -> dict:
    anim_df, summary = build_animated_sector_bubble_frames(window_days=window_days)
    return sanitize_for_json({"summary": summary, "frames": anim_df})


@router.get("/sector-pulse")
def api_sector_pulse(vix_threshold: float = Query(20.0, ge=10.0, le=40.0)):
    return _cached_sector_pulse(vix_threshold)


@router.get("/sector-pulse/bubble-race")
def api_sector_bubble_race(window_days: int = Query(90, ge=30, le=252)):
    return _cached_bubble_race(window_days)


# ==============================================================================
# MODULE 5: Cross-AMC ISIN Stock Overlap, SEBI 50% Audit & Closet Indexers
# ==============================================================================
@router.post("/overlap/watchdog")
def api_overlap_watchdog(req: MultiFundOverlapRequest):
    wd = analyze_portfolio_overlap_watchdog(
        scheme_titles=req.scheme_titles,
        portfolio_weights=req.portfolio_weights,
    )
    if not wd:
        raise HTTPException(status_code=400, detail="Select at least 2 valid SEBI portfolio schemes.")
    return sanitize_for_json({
        "schemes": wd["schemes"],
        "metrics": wd["metrics"],
        "alerts": wd["alerts"],
        "overlap_heatmap": matrix_df_to_heatmap(wd["overlap_matrix"]),
        "pairs": wd["pairs_df"],
        "top_combined_stocks": wd["combined_stocks"].head(25),
        "sector_exposure": wd["sector_exposure"],
        "notes": wd["notes"],
    })


@ttl_cache(ttl_seconds=1800)
def _cached_sebi_audit(threshold_pct: float) -> dict:
    df, notes = scan_same_amc_sebi_50pct_breaches(threshold_pct=threshold_pct)
    return sanitize_for_json({"rows": df, "notes": notes})


@ttl_cache(ttl_seconds=1800)
def _cached_closet_indexers(equity_type: str, r2_threshold: float) -> dict:
    df, notes = detect_closet_indexers(equity_type=equity_type, r2_threshold=r2_threshold)
    return sanitize_for_json({"rows": df, "notes": notes})


@router.get("/overlap/sebi-audit")
def api_sebi_50pct_audit(threshold_pct: float = Query(50.0, ge=20.0, le=90.0)):
    return _cached_sebi_audit(threshold_pct)


@router.get("/overlap/closet-indexers")
def api_closet_indexers(
    equity_type: str = Query("Diversified"),
    r2_threshold: float = Query(0.85, ge=0.50, le=0.99),
):
    return _cached_closet_indexers(equity_type, r2_threshold)


# ==============================================================================
# MODULE 6: 6-Axis Normalized Fund DNA Radar (45–99 Percentile Scale)
# ==============================================================================
@ttl_cache(ttl_seconds=1800)
def _cached_fund_dna(equity_type: str) -> dict:
    df, notes = compute_fund_dna_scores(equity_type=equity_type)
    return sanitize_for_json({"count": len(df), "rows": df, "notes": notes})


@router.get("/fund-dna")
def api_fund_dna_scores(equity_type: str = Query("Diversified")):
    return _cached_fund_dna(equity_type)


@router.post("/fund-dna/compare")
def api_fund_dna_compare(req: MultiFundDNARequest):
    res = compare_funds_dna(scheme_codes=req.scheme_codes, equity_type=req.equity_type)
    if not res:
        raise HTTPException(status_code=404, detail="No matching funds found for DNA Radar comparison.")
    return sanitize_for_json(res)


# ==============================================================================
# MODULE 7: Six Sigma Black Belt SPC Control Charts, Cp/Cpk & Shock DPMO
# ==============================================================================
@ttl_cache(ttl_seconds=1800)
def _cached_spc_scorecard(equity_type: str, lsl_pct: float, usl_pct: float) -> dict:
    df, notes = compute_spc_capability_scorecard(equity_type=equity_type, lsl_pct=lsl_pct, usl_pct=usl_pct)
    return sanitize_for_json({"count": len(df), "rows": df, "notes": notes})


@router.get("/spc/scorecard")
def api_spc_scorecard(
    equity_type: str = Query("Diversified"),
    lsl_pct: float = Query(-2.50, ge=-10.0, le=-0.5),
    usl_pct: float = Query(2.50, ge=0.5, le=10.0),
):
    return _cached_spc_scorecard(equity_type, lsl_pct, usl_pct)


@router.get("/spc/chart/{scheme_code}")
def api_spc_control_chart(
    scheme_code: int,
    lookback_days: int = Query(252, ge=60, le=1500),
    lsl_pct: float = Query(-2.50, ge=-10.0, le=-0.5),
    usl_pct: float = Query(2.50, ge=0.5, le=10.0),
):
    chart_df, summary = get_scheme_spc_control_chart(
        scheme_code=scheme_code, lookback_days=lookback_days, lsl_pct=lsl_pct, usl_pct=usl_pct
    )
    if chart_df.empty:
        raise HTTPException(status_code=404, detail=f"No SPC control chart available for SchemeCode {scheme_code}.")
    return sanitize_for_json({"summary": summary, "series": chart_df})