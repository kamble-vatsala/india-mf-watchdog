"""
Step 2A (Upgraded): Auto-Discover & Fetch Public AMFI Daily NAVs
- Reads official AMFI NAVAll.txt master registry (100% Free, No API Key)
- Filters for our 10 Locked AMCs (Top 5 Giants + Quantum + 4 Boutique Peers)
- Captures Core Diversified + Sectoral/Thematic Equity Schemes with clean toggle tags
- Downloads daily historical NAVs (2019-Present) in parallel via api.mfapi.in
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

NAVALL_URLS = [
    "https://portal.amfiindia.com/spages/NAVAll.txt",
    "https://www.amfiindia.com/spages/NAVAll.txt",
]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

# 10 Locked AMCs mapped to official AMFI AMC header substrings
AMC_REGISTRY = {
    "sbi mutual fund": ("SBI MF", "Top 5 Giant"),
    "icici prudential mutual fund": ("ICICI Prudential MF", "Top 5 Giant"),
    "hdfc mutual fund": ("HDFC MF", "Top 5 Giant"),
    "nippon india mutual fund": ("Nippon India MF", "Top 5 Giant"),
    "kotak mahindra mutual fund": ("Kotak Mahindra MF", "Top 5 Giant"),
    "quantum mutual fund": ("Quantum AMC", "Anchor Boutique"),
    "ppfas mutual fund": ("PPFAS MF", "Quantum Peer"),
    "old bridge mutual fund": ("Old Bridge AMC", "Quantum Peer"),
    "samco mutual fund": ("Samco AMC", "Quantum Peer"),
    "helios mutual fund": ("Helios AMC", "Quantum Peer"),
}

EXCLUDE_KEYWORDS = (
    "idcw", "dividend", "bonus", "payout", "reinvestment",
    "segregated", "institutional", "unclaimed", "sweep", "annual"
)


EQUITY_CATEGORY_KEYWORDS = (
    "equity", "large cap", "mid cap", "small cap", "flexi cap", "multi cap",
    "large & mid", "value", "contra", "focused", "elss", "dividend yield",
    "sectoral", "thematic"
)
NON_EQUITY_EXCLUDE = ("debt", "liquid", "money market", "gilt", "overnight", "hybrid", "arbitrage", "bond", "fof", "gold", "silver", "index", "etf")


def parse_amfi_master_equity_schemes() -> pd.DataFrame:
    """Downloads AMFI NAVAll.txt (supports 2026 8-column schema) and extracts Open-Ended Direct-Growth Equity schemes."""
    print("🌐 Downloading official AMFI master registry (NAVAll.txt)...")
    raw_text = ""
    for url in NAVALL_URLS:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            if resp.status_code == 200 and "Scheme Code" in resp.text[:500]:
                raw_text = resp.text
                print(f"   ✅ Connected to {url} ({len(raw_text):,} chars)")
                break
        except Exception as exc:
            print(f"   ⚠️  {url} failed: {exc}")

    if not raw_text:
        raise RuntimeError("Could not download valid NAVAll.txt from AMFI portals.")

    current_category = ""
    current_amc_short = None
    current_tier = None
    is_open_ended_equity = False

    rows = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low_line = line.lower()

        # 1. Detect Open-Ended Equity Category Header
        if "open ended schemes" in low_line and ";" not in line:
            has_eq = any(k in low_line for k in EQUITY_CATEGORY_KEYWORDS)
            has_non_eq = any(bad in low_line for bad in NON_EQUITY_EXCLUDE)
            if has_eq and not has_non_eq:
                is_open_ended_equity = True
                m = re.search(r"\((.+)\)", line)
                cat_raw = m.group(1).strip() if m else "Equity"
                current_category = cat_raw.split("-")[-1].strip() if "-" in cat_raw else cat_raw
            else:
                is_open_ended_equity = False
                current_category = ""
            continue
        elif ("close ended schemes" in low_line or "interval fund schemes" in low_line) and ";" not in line:
            is_open_ended_equity = False
            continue

        if not is_open_ended_equity:
            continue

        # 2. Detect AMC Header (lines without semicolons)
        if ";" not in line:
            matched = False
            for official_key, (short_name, tier) in AMC_REGISTRY.items():
                if official_key in low_line:
                    current_amc_short = short_name
                    current_tier = tier
                    matched = True
                    break
            if not matched:
                current_amc_short = None
                current_tier = None
            continue

        # 3. Parse Scheme Row (Handles both 8-col 2026 format and legacy 6-col format)
        if not current_amc_short:
            continue

        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 6 or not parts[0].isdigit():
            continue

        scheme_code = int(parts[0])
        isin = parts[1] if parts[1] != "-" else ""
        scheme_name = parts[3]

        if len(parts) >= 8:
            plan_col = parts[4].lower()
            option_col = parts[5].lower()
            full_descriptor = f"{scheme_name} {plan_col} {option_col}".lower()
            is_direct = "direct" in plan_col or "direct" in scheme_name.lower()
            is_growth = "growth" in option_col or "growth" in scheme_name.lower()
        else:
            full_descriptor = scheme_name.lower()
            is_direct = "direct" in full_descriptor
            is_growth = "growth" in full_descriptor

        if not (is_direct and is_growth):
            continue
        if any(bad in full_descriptor for bad in EXCLUDE_KEYWORDS):
            continue

        equity_type = "Sectoral/Thematic" if ("sectoral" in current_category.lower() or "thematic" in current_category.lower()) else "Diversified"

        rows.append({
            "SchemeCode": scheme_code,
            "ISIN": isin,
            "SchemeName": scheme_name,
            "AMC": current_amc_short,
            "Tier": current_tier,
            "SEBICategory": current_category,
            "EquityType": equity_type,
            "PlanType": "Direct",
        })

    if not rows:
        print("⚠️  Still 0 rows. Please share 3 sample lines from NAVAll.txt.")
        return pd.DataFrame()

    master_df = pd.DataFrame(rows).drop_duplicates(subset=["SchemeCode"]).reset_index(drop=True)
    print(f"✅ Discovered {len(master_df)} Direct-Growth Equity schemes across {master_df['AMC'].nunique()} AMCs.")
    return master_df

def fetch_single_scheme_history(meta: dict, start_date: str = "2019-01-01") -> tuple[pd.DataFrame | None, dict | None]:
    """Fetches daily historical NAVs for one scheme from api.mfapi.in."""
    code = meta["SchemeCode"]
    url = f"https://api.mfapi.in/mf/{code}"
    try:
        resp = requests.get(url, timeout=25)
        resp.raise_for_status()
        records = resp.json().get("data", [])
        if not records:
            return None, None

        df = pd.DataFrame(records)
        df["Date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
        df["NAV"] = pd.to_numeric(df["nav"], errors="coerce")
        df = df.dropna(subset=["Date", "NAV"])
        df = df[df["Date"] >= pd.Timestamp(start_date)]
        df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

        # Six Sigma completeness gate: skip brand-new NFOs with < 60 trading days
        if len(df) < 60:
            return None, None

        df["SchemeCode"] = code
        df["ISIN"] = meta["ISIN"]
        df["SchemeName"] = meta["SchemeName"]
        df["AMC"] = meta["AMC"]
        df["Tier"] = meta["Tier"]
        df["SEBICategory"] = meta["SEBICategory"]
        df["EquityType"] = meta["EquityType"]
        df["PlanType"] = meta["PlanType"]

        cat_row = {
            **meta,
            "StartDate": df["Date"].min().strftime("%Y-%m-%d"),
            "EndDate": df["Date"].max().strftime("%Y-%m-%d"),
            "TradingDays": len(df),
            "LatestNAV": round(float(df["NAV"].iloc[-1]), 2),
        }
        return df, cat_row
    except Exception:
        return None, None


def run_amfi_ingestion():
    master_df = parse_amfi_master_equity_schemes()
    if master_df.empty:
        raise RuntimeError("No schemes matched in AMFI NAVAll.txt.")

    print(f"🚀 Downloading daily NAV history (2019–Present) for {len(master_df)} schemes in parallel...")
    all_navs = []
    catalog_rows = []

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(fetch_single_scheme_history, row._asdict() if hasattr(row, "_asdict") else row)
            for row in master_df.to_dict(orient="records")
        ]
        for idx, fut in enumerate(as_completed(futures), 1):
            nav_df, cat_row = fut.result()
            if nav_df is not None and cat_row is not None:
                all_navs.append(nav_df)
                catalog_rows.append(cat_row)
            if idx % 20 == 0 or idx == len(futures):
                print(f"   ... processed {idx}/{len(futures)} schemes ({len(catalog_rows)} valid >= 60 days)")

    final_nav_df = pd.concat(all_navs, ignore_index=True)
    catalog_df = pd.DataFrame(catalog_rows).sort_values(["Tier", "AMC", "EquityType", "SEBICategory"]).reset_index(drop=True)

    nav_path = RAW_DIR / "amfi_navs.parquet"
    cat_path = RAW_DIR / "amfi_scheme_catalog.parquet"
    final_nav_df.to_parquet(nav_path, index=False)
    catalog_df.to_parquet(cat_path, index=False)

    print(f"\n🎉 AMFI Ingestion Complete! Saved {len(final_nav_df):,} daily NAV rows across {len(catalog_df)} schemes.")
    print("\n📊 Coverage Matrix (AMC × EquityType):")
    pivot = pd.crosstab(catalog_df["AMC"], catalog_df["EquityType"], margins=True)
    print(pivot.to_string())


if __name__ == "__main__":
    run_amfi_ingestion()