"""
Analytics Module 2 of 7: Dedicated SIP Wealth, Step-Up SIP, Exact XIRR & COPQ Engine
- Strictly evaluates Investor Cash-Flow Experience (Money-Weighted XIRR via Brent's Method)
- Supports Flat Monthly SIP AND Annual Step-Up SIP (e.g., +10% every year)
- Compares SIP vs. Equivalent Lumpsum & quantifies Six Sigma COPQ (Direct vs. Regular expense drag)
- Supports side-by-side multi-fund SIP leaderboard comparison
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"


def compute_xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float | None:
    """Computes exact annualized XIRR (%) via bounded Brent root-finding (guaranteed convergence)."""
    if len(cashflows) < 2:
        return None
    t0 = cashflows[0][0]
    years = np.array([(d - t0).days / 365.25 for d, _ in cashflows], dtype=float)
    amounts = np.array([cf for _, cf in cashflows], dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(amounts / ((1.0 + rate) ** years)))

    try:
        rate = brentq(npv, -0.95, 5.0, maxiter=200)
        return round(rate * 100.0, 2)
    except Exception:
        return None


def simulate_scheme_sip(
    scheme_code: int,
    monthly_sip_inr: float = 10000.0,
    years: int = 5,
    annual_step_up_pct: float = 0.0,
    regular_ter_drag_pct: float = 1.00,
) -> tuple[pd.DataFrame, dict]:
    """
    Simulates a monthly SIP (first NSE trading day of each month) for one scheme.
    Supports optional Annual Step-Up % (e.g., 10% yearly SIP increase), Lumpsum benchmark,
    and Six Sigma COPQ (Direct vs. Regular ~1.0% annual expense drag).
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("""
        SELECT Date, SchemeName, AMC, Tier, SEBICategory, NAV
        FROM fact_daily_nav
        WHERE SchemeCode = ?
        ORDER BY Date
    """, [scheme_code]).df()
    con.close()

    if df.empty or len(df) < 30:
        return pd.DataFrame(), {}

    df["Date"] = pd.to_datetime(df["Date"])
    scheme_name = df["SchemeName"].iloc[0]
    amc = df["AMC"].iloc[0]

    latest_dt = df["Date"].iloc[-1]
    cutoff_dt = latest_dt - pd.DateOffset(years=years)
    sip_window = df[df["Date"] >= cutoff_dt].copy()
    if len(sip_window) < 30:
        sip_window = df.copy()

    sip_window["YearMonth"] = sip_window["Date"].dt.to_period("M")
    monthly_buys = sip_window.groupby("YearMonth", as_index=False).first().sort_values("Date").reset_index(drop=True)

    first_buy_dt = monthly_buys["Date"].iloc[0]
    drag_rate = regular_ter_drag_pct / 100.0
    step_rate = annual_step_up_pct / 100.0

    cum_invested = 0.0
    cum_units_direct = 0.0
    cum_units_regular = 0.0
    cashflows_direct = []
    cashflows_regular = []
    curve_rows = []

    for m_idx, r in monthly_buys.iterrows():
        dt = r["Date"]
        nav_dir = float(r["NAV"])
        elapsed_yrs = (dt - first_buy_dt).days / 365.25
        nav_reg = nav_dir * ((1.0 - drag_rate) ** elapsed_yrs)

        # Apply Annual Step-Up every 12 installments
        step_year = m_idx // 12
        installment = round(monthly_sip_inr * ((1.0 + step_rate) ** step_year), 0)

        cum_invested += installment
        cum_units_direct += installment / nav_dir
        cum_units_regular += installment / nav_reg

        cashflows_direct.append((dt, -installment))
        cashflows_regular.append((dt, -installment))

        val_dir = cum_units_direct * nav_dir
        val_reg = cum_units_regular * nav_reg

        curve_rows.append({
            "Date": dt.strftime("%Y-%m-%d"),
            "Installment_INR": installment,
            "NAV": round(nav_dir, 2),
            "TotalInvested_INR": round(cum_invested, 0),
            "DirectValue_INR": round(val_dir, 0),
            "RegularValue_INR": round(val_reg, 0),
            "COPQ_CommissionDrag_INR": round(val_dir - val_reg, 0),
        })

    latest_nav_dir = float(sip_window["NAV"].iloc[-1])
    total_yrs = (latest_dt - first_buy_dt).days / 365.25
    latest_nav_reg = latest_nav_dir * ((1.0 - drag_rate) ** total_yrs)

    final_val_direct = round(cum_units_direct * latest_nav_dir, 0)
    final_val_regular = round(cum_units_regular * latest_nav_reg, 0)
    copq_loss_inr = round(final_val_direct - final_val_regular, 0)

    cashflows_direct.append((latest_dt, final_val_direct))
    cashflows_regular.append((latest_dt, final_val_regular))

    xirr_direct = compute_xirr(cashflows_direct)
    xirr_regular = compute_xirr(cashflows_regular)

    lumpsum_val = round((cum_invested / float(monthly_buys["NAV"].iloc[0])) * latest_nav_dir, 0)
    wealth_multiple = round(final_val_direct / max(1.0, cum_invested), 2)

    curve_df = pd.DataFrame(curve_rows)
    step_label = f"+{annual_step_up_pct:.0f}%/yr Step-Up" if annual_step_up_pct > 0 else "Flat"
    summary = {
        "SchemeCode": int(scheme_code),
        "SchemeName": scheme_name,
        "AMC": amc,
        "SIP_Mode": step_label,
        "MonthsInvested": len(monthly_buys),
        "StartingSIP_INR": monthly_sip_inr,
        "TotalInvested_INR": round(cum_invested, 0),
        "Direct_FinalValue_INR": final_val_direct,
        "Direct_WealthGain_INR": round(final_val_direct - cum_invested, 0),
        "Wealth_Multiple_x": wealth_multiple,
        "Direct_XIRR_Pct": xirr_direct,
        "Regular_EstFinalValue_INR": final_val_regular,
        "Regular_EstXIRR_Pct": xirr_regular,
        "COPQ_ExpenseDrag_INR": copq_loss_inr,
        "Equivalent_Lumpsum_INR": lumpsum_val,
        "finance_context": (
            "SIP investors deploy capital across different market cycles, so CAGR cannot measure SIP performance. "
            "XIRR (Extended Internal Rate of Return) solves the exact annualized rate accounting for the date "
            "and rupee size of every monthly installment."
        ),
        "ds_methodology": (
            "Bounded Brent Root-Finding (scipy.optimize.brentq) on cash-flow NPV = 0, paired with a Six Sigma "
            "COPQ counterfactual modeling a 1.0% annual Regular-plan distributor commission drag."
        ),
        "graph_summary": (
            f"A Rs {monthly_sip_inr:,.0f}/month ({step_label}) SIP in {scheme_name} over {len(monthly_buys)} months "
            f"invested Rs {cum_invested:,.0f} and grew to Rs {final_val_direct:,.0f} ({wealth_multiple}x, {xirr_direct}% XIRR). "
            f"A {regular_ter_drag_pct:.1f}% Regular-plan commission drag would have silently eroded Rs {copq_loss_inr:,.0f} (COPQ)."
        ),
    }
    return curve_df, summary


def compare_multi_scheme_sip(
    scheme_codes: list[int],
    monthly_sip_inr: float = 10000.0,
    years: int = 5,
    annual_step_up_pct: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Runs side-by-side SIP XIRR & COPQ comparison across multiple selected schemes."""
    rows = []
    for code in scheme_codes:
        _, s = simulate_scheme_sip(code, monthly_sip_inr, years, annual_step_up_pct)
        if s:
            rows.append({
                "SchemeCode": s["SchemeCode"],
                "AMC": s["AMC"],
                "SchemeName": s["SchemeName"],
                "Months": s["MonthsInvested"],
                "TotalInvested_INR": s["TotalInvested_INR"],
                "Direct_FinalValue_INR": s["Direct_FinalValue_INR"],
                "WealthGain_INR": s["Direct_WealthGain_INR"],
                "Direct_XIRR_Pct": s["Direct_XIRR_Pct"],
                "COPQ_ExpenseDrag_INR": s["COPQ_ExpenseDrag_INR"],
            })

    comp_df = pd.DataFrame(rows).sort_values("Direct_XIRR_Pct", ascending=False).reset_index(drop=True)
    leader = comp_df.iloc[0] if not comp_df.empty else None
    notes = {
        "table_summary": (
            f"Compared {len(comp_df)} schemes on a Rs {monthly_sip_inr:,.0f}/mo SIP over {years}Y. "
            f"Top SIP wealth builder: {leader['SchemeName']} ({leader['AMC']}) at {leader['Direct_XIRR_Pct']}% XIRR "
            f"(Rs {leader['Direct_FinalValue_INR']:,.0f} final corpus)."
            if leader is not None else "No schemes available for SIP comparison."
        )
    }
    return comp_df, notes


if __name__ == "__main__":
    print("💰 Testing Module 2 (sip_wealth_engine.py): Dedicated SIP, Step-Up XIRR & COPQ Engine...")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    # Grab 5 flagship schemes across Giants & Boutiques for a live side-by-side SIP test
    sample_df = con.execute("""
        SELECT SchemeCode, AMC, SchemeName FROM dim_schemes
        WHERE EquityType = 'Diversified'
          AND (
              SchemeName LIKE '%Quantum Value%'
              OR SchemeName LIKE '%Parag Parikh Flexi Cap%'
              OR SchemeName LIKE '%HDFC Flexi Cap%'
              OR SchemeName LIKE '%SBI Contra%'
              OR SchemeName LIKE '%Helios Flexi Cap%'
          )
        ORDER BY AMC
    """).df()
    con.close()

    codes = sample_df["SchemeCode"].tolist()
    comp_df, comp_notes = compare_multi_scheme_sip(codes, monthly_sip_inr=10000.0, years=5, annual_step_up_pct=0.0)
    print("\n🏆 5-Year Rs 10,000/mo Flat SIP Comparison (Giants vs. Quantum & Peers):")
    print(comp_df[["AMC", "SchemeName", "Months", "TotalInvested_INR", "Direct_FinalValue_INR", "Direct_XIRR_Pct", "COPQ_ExpenseDrag_INR"]].to_string(index=False))
    print(f"\n📋 Table Summary:\n   {comp_notes['table_summary']}")

    # Also test a +10% Annual Step-Up SIP on Quantum Value Fund
    q_row = sample_df[sample_df["AMC"] == "Quantum AMC"]
    q_code = int(q_row.iloc[0]["SchemeCode"]) if not q_row.empty else codes[0]
    _, step_sum = simulate_scheme_sip(q_code, monthly_sip_inr=10000.0, years=5, annual_step_up_pct=10.0)
    print(f"\n🚀 +10%/yr Step-Up SIP Test ({step_sum['SchemeName']}):")
    print(f"   • Total Invested: Rs {step_sum['TotalInvested_INR']:,.0f} -> Final Direct Corpus: Rs {step_sum['Direct_FinalValue_INR']:,.0f} ({step_sum['Direct_XIRR_Pct']}% XIRR)")
    print(f"   • COPQ Regular-Plan Drag: Rs {step_sum['COPQ_ExpenseDrag_INR']:,.0f}")
    print(f"\n📊 Graph Summary:\n   {step_sum['graph_summary']}")