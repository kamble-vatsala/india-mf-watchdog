"""
Step 2C (Upgraded v2): Official SEBI Monthly AMC Portfolio Holdings Parser (All 10 AMCs)
- Auto-detects true Excel binary format (handles .xlsx, legacy .xls, AND .xlsx misnamed as .xls)
- Fixes SBI/Helios '% to AUM' header & 'SCHEME NAME :' adjacent-cell title extraction
- Fixes Pharma/Biotech vs IT sector classification
- Excludes Passive (Index/ETF), Arbitrage, FOF, Debt, Liquid & Conservative Hybrid sheets
Output: data/raw/amc_holdings.parquet
"""

from pathlib import Path
import re
import openpyxl
import pandas as pd
import xlrd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HOLDINGS_DIR = PROJECT_ROOT / "data" / "raw" / "amc_holdings"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

AMC_FILE_KEYWORDS = [
    ("sbi", "SBI MF", "Top 5 Giant"),
    ("icici", "ICICI Prudential MF", "Top 5 Giant"),
    ("hdfc", "HDFC MF", "Top 5 Giant"),
    ("nippon", "Nippon India MF", "Top 5 Giant"),
    ("kotak", "Kotak Mahindra MF", "Top 5 Giant"),
    ("quantum", "Quantum AMC", "Anchor Boutique"),
    ("ppfas", "PPFAS MF", "Quantum Peer"),
    ("parag", "PPFAS MF", "Quantum Peer"),
    ("oldbridge", "Old Bridge AMC", "Quantum Peer"),
    ("old_bridge", "Old Bridge AMC", "Quantum Peer"),
    ("old bridge", "Old Bridge AMC", "Quantum Peer"),
    ("samco", "Samco AMC", "Quantum Peer"),
    ("helios", "Helios AMC", "Quantum Peer"),
]

DEBT_RATING_MARKERS = (
    "crisil", "icra", "care", "fitch", "ind aaa", "ind aa", "a1+", "sov",
    "sovereign", "bwr", "acuite", "unrated", "tri-party", "treps", "reverse repo",
    "t-bill", "treasury", "g-sec", "commercial paper", "certificate of deposit",
    "debenture", "ncd", "mutual fund units", "net receivables", "cash & cash"
)

NON_ACTIVE_EQUITY_KEYWORDS = (
    "liquid", "overnight", "money market", "gilt", "bond", "debt", "credit risk",
    "ultra short", "low duration", "short duration", "medium duration", "long duration",
    "floating", "banking and psu", "banking & psu", "corporate", "dynamic term",
    "arbitrage", "gold", "silver", "etf", "index fund", "fof", "fund of fund",
    "equity savings", "multi asset", "multi-asset", "balanced advantage",
    "dynamic asset", "conservative hybrid", "hybrid-debt", "hybrid debt",
    "life cycle", "fixed maturity", "charity", "nifty 50 ", "nifty 100",
    "nifty 200", "nifty 500", "nifty next", "nifty midcap", "nifty smallcap",
    "bse sensex", "bse 500", "nasdaq"
)

ISIN_REGEX = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def detect_amc_from_path(file_path: Path) -> tuple[str, str]:
    rel = str(file_path.relative_to(HOLDINGS_DIR)).lower()
    for kw, amc_name, tier in AMC_FILE_KEYWORDS:
        if kw in rel:
            return amc_name, tier
    return file_path.stem.split("_")[0].upper(), "Other"


def standardize_sector(industry_raw: str) -> str:
    """Maps AMFI industry labels into 12 clean NSE Sector Buckets (Pharma checked BEFORE IT!)."""
    low = str(industry_raw or "").lower()
    if any(k in low for k in ("pharma", "health", "hospital", "biotech", "diagnostic", "medical")):
        return "Healthcare & Pharma"
    if any(k in low for k in ("bank", "financ", "insur", "nbfc", "capital market", "housing", "fintech")):
        return "Banking & Financial Services"
    if any(k in low for k in ("it -", "software", "information tech", "internet", "interactive media", "semiconductor", "computer", "cloud")):
        return "Information Technology"
    if any(k in low for k in ("auto", "tyre", "vehicle")):
        return "Automobile & Auto"
    if any(k in low for k in ("fmcg", "food", "beverage", "personal", "household", "tobacco", "consumer", "retail", "leisure", "hotel", "textile", "apparel")):
        return "FMCG & Consumer"
    if any(k in low for k in ("oil", "gas", "petroleum", "power", "energy", "coal", "utilit")):
        return "Oil, Gas & Energy"
    if any(k in low for k in ("capital good", "industrial", "aerospace", "defense", "defence", "engineering", "electrical", "infra", "transport", "logistics", "port")):
        return "Capital Goods & Infra"
    if any(k in low for k in ("metal", "mining", "steel", "aluminium", "cement", "mineral", "material")):
        return "Metals & Materials"
    if any(k in low for k in ("telecom", "media", "entertain", "communication")):
        return "Telecom & Media"
    if any(k in low for k in ("realty", "real estate", "construction")):
        return "Realty & Construction"
    if any(k in low for k in ("chemical", "fertiliz", "agro", "pesticide")):
        return "Chemicals & Agri"
    return "Other Equity"


def clean_text(val) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def parse_percentage(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace("%", "").replace(",", "")
    if not s or s in ("-", "nil", "na", "n/a", "$"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def iter_workbook_sheets(fpath: Path):
    """Auto-detects ZIP (.xlsx) vs BIFF (.xls) via magic bytes; uses binary stream so misnamed .xls files open cleanly."""
    with open(fpath, "rb") as fh:
        magic = fh.read(4)

    if magic == b"PK\x03\x04":
        with open(fpath, "rb") as fh:
            wb = openpyxl.load_workbook(fh, read_only=True, data_only=True)
            try:
                for sname in wb.sheetnames:
                    ws = wb[sname]
                    yield sname, list(ws.iter_rows(values_only=True))
            finally:
                wb.close()
    else:
        wb = xlrd.open_workbook(fpath)
        for sname in wb.sheet_names():
            sh = wb.sheet_by_name(sname)
            rows = [tuple(sh.cell_value(r, c) for c in range(sh.ncols)) for r in range(sh.nrows)]
            yield sname, rows


def extract_scheme_title(preview_rows: list, sheet_name: str, source_file: str) -> str:
    """Cleanly extracts scheme title, handling 'SCHEME NAME : | <Actual Name>' adjacent-cell templates."""
    # Pass 1: Explicit 'SCHEME NAME :' label -> grab adjacent non-empty cell
    for row in preview_rows:
        cells = [clean_text(c) for c in row]
        for idx, txt in enumerate(cells):
            low = txt.lower()
            if "scheme name" in low or "name of the scheme" in low or "name of scheme" in low:
                # If value is after colon in same cell
                if ":" in txt and len(txt.split(":", 1)[1].strip()) > 5:
                    return txt.split(":", 1)[1].strip()
                # Otherwise grab next non-empty cell in same row
                for nxt in cells[idx + 1:]:
                    if len(nxt) > 5:
                        return nxt

    # Pass 2: Look for descriptive title row containing Fund/Scheme/ELSS
    for row in preview_rows:
        for cell in row:
            txt = clean_text(cell)
            low = txt.lower()
            if len(txt) < 8:
                continue
            if any(skip in low for skip in ("scheme name", "portfolio statement", "monthly portfolio", "statement as on", "back to index")):
                continue
            if low.endswith("mutual fund"):
                continue
            if any(k in low for k in ("fund", "elss", "flexi", "large", "mid cap", "small cap", "value", "contra", "focused")):
                return txt

    if sheet_name.lower() not in ("sheet1", "sheet 1", "portfolio", "index"):
        return sheet_name
    return Path(source_file).stem


def parse_single_sheet_rows(rows: list, sheet_name: str, amc_name: str, tier: str, source_file: str) -> list[dict]:
    if not rows or sheet_name.strip().lower() in ("index", "summary", "contents", "disclaimer"):
        return []

    preview_rows = rows[:35]

    # 1. Detect SEBI Header Row (ISIN + % to Net Assets / % to AUM)
    header_idx = None
    col_map = {}
    for idx, row in enumerate(preview_rows):
        cells = [clean_text(c).lower() for c in row]
        if not any("isin" in c for c in cells):
            continue

        isin_col = next((i for i, c in enumerate(cells) if c == "isin" or "isin" in c), None)
        weight_col = next(
            (i for i, c in enumerate(cells) if any(k in c for k in (
                "% to net", "% of net", "% to nav", "net assets", "% to aum", "% of aum", "to aum", "weight"
            ))),
            None,
        )
        name_col = next(
            (i for i, c in enumerate(cells) if any(k in c for k in (
                "name of the instrument", "name of instrument", "instrument", "security", "company", "stock", "issuer"
            ))),
            None,
        )
        ind_col = next(
            (i for i, c in enumerate(cells) if any(k in c for k in ("industry", "sector", "rating"))),
            None,
        )

        if isin_col is not None and weight_col is not None:
            header_idx = idx
            col_map = {
                "isin": isin_col,
                "weight": weight_col,
                "name": name_col if name_col is not None else max(0, isin_col - 1),
                "industry": ind_col,
            }
            break

    if header_idx is None:
        return []

    # 2. Extract Scheme Title & clean parenthetical SEBI category descriptions
    raw_title = extract_scheme_title(preview_rows[:header_idx], sheet_name, source_file)
    # Remove trailing SEBI tagline e.g. "(An open-ended equity scheme...)" or "Portfolio of ... as on ..."
    scheme_title = re.sub(r"\(an open[- ]?ended.*$", "", raw_title, flags=re.IGNORECASE).strip()
    scheme_title = re.sub(r"^portfolio of\s+", "", scheme_title, flags=re.IGNORECASE)
    scheme_title = re.sub(r"\s+as on\s+.*$", "", scheme_title, flags=re.IGNORECASE).strip()
    if not scheme_title:
        scheme_title = raw_title

    # Filter out non-active-equity schemes using BOTH title AND filename
    check_title = f"{scheme_title} {Path(source_file).stem}".lower()
    if any(k in check_title for k in NON_ACTIVE_EQUITY_KEYWORDS):
        return []

    # 3. Extract equity rows
    extracted = []
    in_debt_section = False

    for row in rows[header_idx + 1:]:
        if not row:
            continue
        row_text = " ".join(clean_text(c).lower() for c in row if c is not None)
        if not row_text:
            continue

        if any(m in row_text for m in ("debt instruments", "money market instruments", "securitised debt", "derivatives", "treps", "reverse repo")):
            if "equity" not in row_text:
                in_debt_section = True
                continue
        if any(m in row_text for m in ("equity & equity related", "foreign equity", "overseas equity", "international equity")):
            in_debt_section = False
            continue
        if in_debt_section:
            continue

        # Locate ISIN (primary column, with 1-cell fallback for slightly shifted templates)
        isin_raw = clean_text(row[col_map["isin"]]).upper() if col_map["isin"] < len(row) else ""
        if not ISIN_REGEX.match(isin_raw):
            continue
        if isin_raw.startswith("IN00"):
            continue
        if isin_raw.startswith("INE") and isin_raw[9:11] in ("07", "08", "14"):
            continue

        stock_name = clean_text(row[col_map["name"]]) if col_map["name"] < len(row) else ""
        # Handle horizontally merged 'Name of Instrument' headers (e.g., Kotak puts header at col 0, stock name at col 2)
        if not stock_name or stock_name.isdigit():
            for c_idx in range(col_map["isin"] - 1, -1, -1):
                if c_idx < len(row):
                    cand = clean_text(row[c_idx])
                    if cand and not cand.isdigit() and len(cand) > 1:
                        stock_name = cand
                        break
        industry_raw = clean_text(row[col_map["industry"]]) if (col_map["industry"] is not None and col_map["industry"] < len(row)) else ""
        weight_val = parse_percentage(row[col_map["weight"]]) if col_map["weight"] < len(row) else None

        if not stock_name or weight_val is None or weight_val <= 0:
            continue

        combined_check = f"{stock_name} {industry_raw}".lower()
        if any(bad in combined_check for bad in DEBT_RATING_MARKERS):
            continue

        extracted.append({
            "AMC": amc_name,
            "Tier": tier,
            "SchemeTitle": scheme_title,
            "SheetName": sheet_name,
            "StockName": stock_name,
            "ISIN": isin_raw,
            "IndustryRaw": industry_raw or "Unclassified",
            "Sector": standardize_sector(industry_raw),
            "RawWeight": weight_val,
            "SourceFile": source_file,
        })

    if not extracted:
        return []

    # 4. Auto-detect decimal percentage (0.085 -> 8.50)
    total_raw = sum(r["RawWeight"] for r in extracted)
    multiplier = 100.0 if total_raw <= 1.5 else 1.0
    for r in extracted:
        r["WeightPct"] = round(r.pop("RawWeight") * multiplier, 4)

    total_equity_pct = sum(r["WeightPct"] for r in extracted)
    if total_equity_pct < 55.0 or total_equity_pct > 115.0:
        return []

    return extracted


def run_holdings_ingestion():
    excel_files = sorted(
        [p for p in HOLDINGS_DIR.rglob("*") if p.suffix.lower() in (".xlsx", ".xls") and not p.name.startswith("~$")]
    )
    if not excel_files:
        print(f"📂 No Excel files found inside {HOLDINGS_DIR}")
        return

    print(f"🚀 Parsing {len(excel_files)} SEBI Monthly Portfolio workbook(s) across all 10 AMCs...")
    all_holdings = []

    for fpath in excel_files:
        amc_name, tier = detect_amc_from_path(fpath)
        file_schemes = 0
        file_rows = 0
        try:
            for sname, rows in iter_workbook_sheets(fpath):
                parsed = parse_single_sheet_rows(rows, sname, amc_name, tier, fpath.name)
                if parsed:
                    all_holdings.extend(parsed)
                    file_schemes += 1
                    file_rows += len(parsed)
            if file_schemes > 0:
                print(f"   ✅ [{amc_name}] {fpath.name} -> {file_schemes} active equity scheme(s), {file_rows} holdings")
        except Exception as exc:
            print(f"   ⚠️  Error reading {fpath.name}: {exc}")

    if not all_holdings:
        print("⚠️  0 equity holdings extracted.")
        return

    df = pd.DataFrame(all_holdings)
    df = (
        df.groupby(["AMC", "Tier", "SchemeTitle", "ISIN"], as_index=False)
        .agg({
            "StockName": "first",
            "IndustryRaw": "first",
            "Sector": "first",
            "WeightPct": "sum",
            "SourceFile": "first",
        })
    )
    df["WeightPct"] = df["WeightPct"].round(4)

    out_path = RAW_DIR / "amc_holdings.parquet"
    df.to_parquet(out_path, index=False)

    print(f"\n🎉 SEBI Holdings Ingestion Complete! Saved {len(df):,} clean active-equity stock rows to {out_path.name}")
    audit = (
        df.groupby(["AMC", "Tier"], as_index=False)
        .agg(
            ActiveEquitySchemes=("SchemeTitle", "nunique"),
            TotalHoldingsRows=("ISIN", "count"),
            UniqueStocks=("ISIN", "nunique"),
        )
        .sort_values(["Tier", "AMC"])
    )
    print("\n📋 10-AMC SEBI Holdings Ingestion Audit:")
    print(audit.to_string(index=False))

    print("\n🔍 Top 10 Most Widely Held Stocks Across All 10 AMCs:")
    top_stocks = (
        df.groupby(["ISIN", "StockName", "Sector"], as_index=False)
        .agg(SchemesHolding=("SchemeTitle", "nunique"), AvgWeightPct=("WeightPct", "mean"))
        .sort_values("SchemesHolding", ascending=False)
        .head(10)
    )
    top_stocks["AvgWeightPct"] = top_stocks["AvgWeightPct"].round(2)
    print(top_stocks.to_string(index=False))


if __name__ == "__main__":
    run_holdings_ingestion()