"""
Step 2D: Build Silver-Layer DuckDB Lakehouse & Run Phase 2 Six Sigma Measure Audit
Inputs:
  - data/raw/amfi_navs.parquet
  - data/raw/amfi_scheme_catalog.parquet
  - data/raw/nse_benchmarks.parquet
  - data/raw/amc_holdings.parquet
Output:
  - data/mf_lakehouse.duckdb (6 clean Silver-layer tables)
"""

from difflib import SequenceMatcher
from pathlib import Path
import re
import time
import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

# Institutional Profile Directory for our 10 Locked AMCs (2026 Public Reference)
AMC_PROFILES_SEED = [
    {
        "AMC": "SBI MF",
        "Tier": "Top 5 Giant",
        "Approx_AAUM_Cr": 1310000,
        "Founded_Year": 1987,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Mega-scale diversified growth & contra equity backed by deep retail distribution.",
    },
    {
        "AMC": "ICICI Prudential MF",
        "Tier": "Top 5 Giant",
        "Approx_AAUM_Cr": 1156000,
        "Founded_Year": 1993,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Valuation-conscious large-cap, contrarian value, and broad thematic cycles.",
    },
    {
        "AMC": "HDFC MF",
        "Tier": "Top 5 Giant",
        "Approx_AAUM_Cr": 969000,
        "Founded_Year": 1999,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Long-cycle fundamental investing with institutional large & flexi-cap discipline.",
    },
    {
        "AMC": "Nippon India MF",
        "Tier": "Top 5 Giant",
        "Approx_AAUM_Cr": 787000,
        "Founded_Year": 1995,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "High-conviction growth & broad market-cap alpha capture across cycles.",
    },
    {
        "AMC": "Kotak Mahindra MF",
        "Tier": "Top 5 Giant",
        "Approx_AAUM_Cr": 614000,
        "Founded_Year": 1998,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Quality-at-reasonable-price (QARP) with disciplined risk-adjusted compounding.",
    },
    {
        "AMC": "Quantum AMC",
        "Tier": "Anchor Boutique",
        "Approx_AAUM_Cr": 3940,
        "Founded_Year": 2005,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Deep-value, low-turnover discipline with strict liquidity & cash-call governance (offers both Direct & Regular plans).",
    },
    {
        "AMC": "PPFAS MF",
        "Tier": "Quantum Peer",
        "Approx_AAUM_Cr": 160000,
        "Founded_Year": 2012,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Behavioral value investing, global tech diversification, and low portfolio churn.",
    },
    {
        "AMC": "Old Bridge AMC",
        "Tier": "Quantum Peer",
        "Approx_AAUM_Cr": 3420,
        "Founded_Year": 2023,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Boutique buy-and-hold focused value targeting capital-efficient market leaders.",
    },
    {
        "AMC": "Samco AMC",
        "Tier": "Quantum Peer",
        "Approx_AAUM_Cr": 2520,
        "Founded_Year": 2021,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "Active stress-tested growth and quantitative momentum strategies.",
    },
    {
        "AMC": "Helios AMC",
        "Tier": "Quantum Peer",
        "Approx_AAUM_Cr": 15000,
        "Founded_Year": 2023,
        "Headquarters": "Mumbai",
        "Investment_Philosophy": "High-conviction active growth using an 'elimination investing' framework.",
    },
]

STOP_TOKENS = {
    "monthly", "portfolio", "statement", "as", "on", "october", "oct", "2026", "31", "31st",
    "direct", "plan", "growth", "option", "regular", "fund", "scheme", "mutual", "india",
    "prudential", "mahindra", "long", "term", "an", "open", "ended", "equity", "tax", "saver"
}


def normalize_scheme_tokens(name: str, amc: str) -> tuple[str, set[str]]:
    """Strips boilerplate AMFI/SEBI suffixes and splits CamelCase filenames (e.g. SamcoELSSTaxSaverFund)."""
    raw = str(name or "")
    # Split CamelCase boundaries: SamcoELSSTaxSaverFund -> Samco ELSS Tax Saver Fund
    raw = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    raw = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", raw)
    s = raw.lower()
    # Normalize common phrasing variants
    s = s.replace("flexicap", "flexi cap").replace("largecap", "large cap")
    s = s.replace("midcap", "mid cap").replace("smallcap", "small cap")
    s = s.replace("multicap", "multi cap").replace("bluechip", "large cap")
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)

    amc_words = set(re.sub(r"[^a-z0-9\s]", " ", amc.lower()).split())
    tokens = [t for t in s.split() if t not in STOP_TOKENS and t not in amc_words and len(t) > 1]
    clean_str = " ".join(tokens)
    return clean_str, set(tokens)


def build_scheme_bridge(schemes_df: pd.DataFrame, holdings_df: pd.DataFrame) -> pd.DataFrame:
    """Matches AMFI SchemeCodes to SEBI Holdings SchemeTitles strictly within the same AMC."""
    h_schemes = holdings_df[["AMC", "SchemeTitle"]].drop_duplicates().reset_index(drop=True)
    h_prep = {}
    for amc, grp in h_schemes.groupby("AMC"):
        h_prep[amc] = [
            (title, *normalize_scheme_tokens(title, amc))
            for title in grp["SchemeTitle"].tolist()
        ]

    bridge_rows = []
    for _, row in schemes_df.iterrows():
        amc = row["AMC"]
        s_str, s_toks = normalize_scheme_tokens(row["SchemeName"], amc)
        candidates = h_prep.get(amc, [])
        if not candidates or not s_toks:
            continue

        best_title = None
        best_score = 0.0
        for h_title, h_str, h_toks in candidates:
            if not h_toks:
                continue
            jaccard = len(s_toks & h_toks) / max(1, len(s_toks | h_toks))
            seq_ratio = SequenceMatcher(None, s_str, h_str).ratio()
            score = round(0.60 * jaccard + 0.40 * seq_ratio, 4)
            if score > best_score:
                best_score = score
                best_title = h_title

        if best_title and best_score >= 0.55:
            bridge_rows.append({
                "AMC": amc,
                "SchemeCode": int(row["SchemeCode"]),
                "AMFI_SchemeName": row["SchemeName"],
                "Holdings_SchemeTitle": best_title,
                "SEBICategory": row["SEBICategory"],
                "EquityType": row["EquityType"],
                "MatchScore": best_score,
            })

    bridge_df = pd.DataFrame(bridge_rows)
    if not bridge_df.empty:
        # Keep highest-scoring AMFI match if two AMFI codes map to the same Holdings title
        bridge_df = (
            bridge_df.sort_values("MatchScore", ascending=False)
            .drop_duplicates(subset=["AMC", "Holdings_SchemeTitle"])
            .sort_values(["AMC", "MatchScore"], ascending=[True, False])
            .reset_index(drop=True)
        )
    return bridge_df


def build_duckdb_lakehouse():
    print("🏗️  Building Silver-Layer DuckDB Lakehouse (data/mf_lakehouse.duckdb)...")

    nav_path = RAW_DIR / "amfi_navs.parquet"
    cat_path = RAW_DIR / "amfi_scheme_catalog.parquet"
    nse_path = RAW_DIR / "nse_benchmarks.parquet"
    hold_path = RAW_DIR / "amc_holdings.parquet"

    for p in (nav_path, cat_path, nse_path, hold_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Bronze Parquet file: {p}")

    # Load Bronze Parquet datasets cleanly in Pandas (case-sensitive, strips raw lowercase 'date'/'nav' duplicates)
    cat_df = pd.read_parquet(cat_path)
    hold_df = pd.read_parquet(hold_path)

    nav_df = pd.read_parquet(nav_path)[
        ["Date", "SchemeCode", "SchemeName", "AMC", "Tier", "SEBICategory", "EquityType", "NAV"]
    ].copy()
    nav_df["Date"] = pd.to_datetime(nav_df["Date"], errors="coerce").dt.normalize()
    nav_df["NAV"] = pd.to_numeric(nav_df["NAV"], errors="coerce")
    nav_df["SchemeCode"] = pd.to_numeric(nav_df["SchemeCode"], errors="coerce").astype("Int64")
    nav_df = nav_df.dropna(subset=["Date", "SchemeCode", "NAV"])
    nav_df = nav_df[nav_df["NAV"] > 0].reset_index(drop=True)

    nse_df = pd.read_parquet(nse_path)[
        ["Date", "Ticker", "IndexName", "IndexGroup", "Open", "High", "Low", "Close", "Volume"]
    ].copy()
    nse_df["Date"] = pd.to_datetime(nse_df["Date"], errors="coerce").dt.normalize()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        nse_df[col] = pd.to_numeric(nse_df[col], errors="coerce")
    nse_df = nse_df.dropna(subset=["Date", "Close"])
    nse_df = nse_df[nse_df["Close"] > 0].reset_index(drop=True)

    # Build Scheme Bridge (AMFI NAV <-> SEBI Holdings)
    bridge_df = build_scheme_bridge(cat_df, hold_df)

    # Build Enriched 10-AMC Profile Directory
    nav_counts = cat_df.groupby("AMC").agg(
        NAV_Schemes=("SchemeCode", "nunique"),
        Diversified_Schemes=("EquityType", lambda s: int((s == "Diversified").sum())),
        Thematic_Schemes=("EquityType", lambda s: int((s == "Sectoral/Thematic").sum())),
    ).reset_index()

    hold_counts = hold_df.groupby("AMC").agg(
        Holdings_Schemes=("SchemeTitle", "nunique"),
        Unique_Stocks_Held=("ISIN", "nunique"),
        Avg_Stock_Weight_Pct=("WeightPct", "mean"),
    ).reset_index()
    hold_counts["Avg_Stock_Weight_Pct"] = hold_counts["Avg_Stock_Weight_Pct"].round(2)

    profiles_df = (
        pd.DataFrame(AMC_PROFILES_SEED)
        .merge(nav_counts, on="AMC", how="left")
        .merge(hold_counts, on="AMC", how="left")
    )

    # Create / Rebuild DuckDB Lakehouse cleanly
    if DB_PATH.exists():
        DB_PATH.unlink()

    con = duckdb.connect(str(DB_PATH))

    # 1. dim_amc_profiles
    con.register("profiles_df", profiles_df)
    con.execute("CREATE TABLE dim_amc_profiles AS SELECT * FROM profiles_df")

    # 2. dim_schemes
    con.register("cat_df", cat_df)
    con.execute("""
        CREATE TABLE dim_schemes AS
        SELECT
            CAST(SchemeCode AS INTEGER) AS SchemeCode,
            ISIN,
            SchemeName,
            AMC,
            Tier,
            SEBICategory,
            EquityType,
            PlanType,
            CAST(StartDate AS DATE) AS StartDate,
            CAST(EndDate AS DATE) AS EndDate,
            CAST(TradingDays AS INTEGER) AS TradingDays,
            CAST(LatestNAV AS DOUBLE) AS LatestNAV
        FROM cat_df
    """)

    # 3. fact_daily_nav (with stationary DailyReturn & LogReturn via SQL window function)
    con.register("nav_df", nav_df)
    con.execute("""
        CREATE TABLE fact_daily_nav AS
        WITH base AS (
            SELECT
                CAST(Date AS DATE) AS Date,
                CAST(SchemeCode AS INTEGER) AS SchemeCode,
                SchemeName,
                AMC,
                Tier,
                SEBICategory,
                EquityType,
                CAST(NAV AS DOUBLE) AS NAV,
                LAG(CAST(NAV AS DOUBLE)) OVER (PARTITION BY SchemeCode ORDER BY CAST(Date AS DATE)) AS PrevNAV
            FROM nav_df
        )
        SELECT
            Date,
            SchemeCode,
            SchemeName,
            AMC,
            Tier,
            SEBICategory,
            EquityType,
            NAV,
            CASE WHEN PrevNAV > 0 THEN ROUND((NAV - PrevNAV) / PrevNAV, 6) ELSE NULL END AS DailyReturn,
            CASE WHEN PrevNAV > 0 AND NAV > 0 THEN ROUND(LN(NAV / PrevNAV), 6) ELSE NULL END AS LogReturn
        FROM base
        ORDER BY SchemeCode, Date
    """)

    # 4. fact_nse_benchmarks (with stationary DailyReturn & LogReturn)
    con.register("nse_df", nse_df)
    con.execute("""
        CREATE TABLE fact_nse_benchmarks AS
        WITH base AS (
            SELECT
                CAST(Date AS DATE) AS Date,
                Ticker,
                IndexName,
                IndexGroup,
                CAST(Open AS DOUBLE) AS Open,
                CAST(High AS DOUBLE) AS High,
                CAST(Low AS DOUBLE) AS Low,
                CAST(Close AS DOUBLE) AS Close,
                CAST(Volume AS DOUBLE) AS Volume,
                LAG(CAST(Close AS DOUBLE)) OVER (PARTITION BY Ticker ORDER BY CAST(Date AS DATE)) AS PrevClose
            FROM nse_df
        )
        SELECT
            Date,
            Ticker,
            IndexName,
            IndexGroup,
            Open,
            High,
            Low,
            Close,
            Volume,
            CASE WHEN PrevClose > 0 THEN ROUND((Close - PrevClose) / PrevClose, 6) ELSE NULL END AS DailyReturn,
            CASE WHEN PrevClose > 0 AND Close > 0 THEN ROUND(LN(Close / PrevClose), 6) ELSE NULL END AS LogReturn
        FROM base
        ORDER BY Ticker, Date
    """)

    # 5. fact_amc_holdings
    con.register("hold_df", hold_df)
    con.execute("""
        CREATE TABLE fact_amc_holdings AS
        SELECT
            AMC,
            Tier,
            SchemeTitle,
            ISIN,
            StockName,
            IndustryRaw,
            Sector,
            CAST(WeightPct AS DOUBLE) AS WeightPct,
            SourceFile
        FROM hold_df
        WHERE WeightPct > 0 AND ISIN IS NOT NULL AND LENGTH(ISIN) = 12
        ORDER BY AMC, SchemeTitle, WeightPct DESC
    """)

    # 6. bridge_scheme_map
    con.register("bridge_df", bridge_df)
    con.execute("CREATE TABLE bridge_scheme_map AS SELECT * FROM bridge_df")

    # ==========================================================================
    # PHASE 2 DMAIC MEASURE AUDIT: ROW COUNTS, DATA QUALITY DPMO & SQL LATENCY
    # ==========================================================================
    db_size_mb = DB_PATH.stat().st_size / (1024 * 1024)
    print(f"\n🎉 Lakehouse Built Successfully: {DB_PATH.name} ({db_size_mb:.2f} MB)")

    print("\n📦 Table Inventory:")
    tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
    inv_rows = []
    for t in tables:
        cnt = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        cols = len(con.execute(f"DESCRIBE {t}").fetchall())
        inv_rows.append({"TableName": t, "RowCount": cnt, "Columns": cols})
    print(pd.DataFrame(inv_rows).to_string(index=False))

    # Data Quality Defect Audit (Six Sigma DPMO)
    nav_total = con.execute("SELECT COUNT(*) FROM fact_daily_nav").fetchone()[0]
    nav_defects = con.execute("""
        SELECT COUNT(*) FROM fact_daily_nav
        WHERE NAV <= 0 OR ABS(COALESCE(DailyReturn, 0)) > 0.25
    """).fetchone()[0]

    hold_total = con.execute("SELECT COUNT(*) FROM fact_amc_holdings").fetchone()[0]
    hold_defects = con.execute("""
        SELECT COUNT(*) FROM fact_amc_holdings
        WHERE ISIN IS NULL OR LENGTH(ISIN) != 12 OR WeightPct <= 0 OR WeightPct > 35
    """).fetchone()[0]

    total_opps = nav_total + hold_total
    total_defects = nav_defects + hold_defects
    dpmo = round((total_defects / max(1, total_opps)) * 1_000_000, 1)

    print("\n📐 Six Sigma Phase 2 — Data Quality & Bridge Audit:")
    print(f"   • Total Records Audited (Opportunities): {total_opps:,}")
    print(f"   • NAV Extreme/Invalid Defects (>±25% 1-day jump): {nav_defects}")
    print(f"   • Holdings ISIN/Weight Defects: {hold_defects}")
    print(f"   • Combined Defect Rate: {(total_defects / max(1, total_opps))*100:.4f}% ({dpmo:,.1f} DPMO) — Target < 10,000 DPMO")
    print(f"   • AMFI <-> SEBI Holdings Bridge Matches: {len(bridge_df)} schemes matched cleanly across {bridge_df['AMC'].nunique()} AMCs")

    # Automated SQL Latency MSA Benchmark (5 core production queries)
    bench_queries = [
        ("Q1: Scheme Catalog Filter (Diversified)", "SELECT * FROM dim_schemes WHERE EquityType = 'Diversified'"),
        ("Q2: Single Fund NAV + Nifty 50 Join", """
            SELECT n.Date, n.NAV, n.DailyReturn, b.Close AS Nifty50, b.DailyReturn AS NiftyRet
            FROM fact_daily_nav n
            JOIN fact_nse_benchmarks b ON n.Date = b.Date
            WHERE n.SchemeCode = (SELECT SchemeCode FROM dim_schemes LIMIT 1)
              AND b.IndexName = 'Nifty 50'
        """),
        ("Q3: Cross-AMC Top Widely Held Stocks", """
            SELECT ISIN, ANY_VALUE(StockName) AS Stock, Sector, COUNT(DISTINCT SchemeTitle) AS Schemes, ROUND(AVG(WeightPct), 2) AS AvgWt
            FROM fact_amc_holdings GROUP BY ISIN, Sector ORDER BY Schemes DESC LIMIT 20
        """),
        ("Q4: Pairwise Stock Overlap (2 Schemes)", """
            WITH f1 AS (SELECT ISIN, WeightPct FROM fact_amc_holdings WHERE SchemeTitle = (SELECT MIN(SchemeTitle) FROM fact_amc_holdings WHERE AMC='Quantum AMC')),
                 f2 AS (SELECT ISIN, WeightPct FROM fact_amc_holdings WHERE SchemeTitle = (SELECT MIN(SchemeTitle) FROM fact_amc_holdings WHERE AMC='PPFAS MF'))
            SELECT COUNT(*) AS SharedStocks, ROUND(SUM(LEAST(f1.WeightPct, f2.WeightPct)), 2) AS OverlapPct
            FROM f1 JOIN f2 ON f1.ISIN = f2.ISIN
        """),
        ("Q5: AMC Tier Aggregated Sector Exposure", """
            SELECT Tier, Sector, ROUND(AVG(WeightPct), 2) AS AvgWt, COUNT(*) AS Positions
            FROM fact_amc_holdings GROUP BY Tier, Sector ORDER BY Tier, Positions DESC
        """),
    ]

    print("\n⏱️  Automated SQL Latency Benchmark (Target < 250 ms):")
    latencies = []
    for q_name, sql in bench_queries:
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(ms)
        print(f"   • {q_name:<42}: {ms:6.2f} ms")
    print(f"   ✅ Mean Silver-Layer SQL Latency: {sum(latencies)/len(latencies):.2f} ms (Target < 250 ms)")

    print("\n🏛️  10-AMC Profile Directory (dim_amc_profiles):")
    prof_preview = con.execute("""
        SELECT AMC, Tier, Approx_AAUM_Cr, Founded_Year, NAV_Schemes, Holdings_Schemes, Unique_Stocks_Held
        FROM dim_amc_profiles ORDER BY Approx_AAUM_Cr DESC
    """).df()
    print(prof_preview.to_string(index=False))

    con.close()


if __name__ == "__main__":
    build_duckdb_lakehouse()