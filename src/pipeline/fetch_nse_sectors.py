"""
Step 2B: Fetch Public NSE Benchmarks, Sectoral Indices & India VIX
Source: 100% Free Yahoo Finance Public NSE Feeds via yfinance (No API Key)
Output: data/raw/nse_benchmarks.parquet
"""

from pathlib import Path
import time
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

NSE_INDICES = [
    # --- Core Market Benchmarks ---
    {"ticker": "^NSEI", "index_name": "Nifty 50", "group": "Benchmark"},
    {"ticker": "^CRSLDX", "index_name": "Nifty 500", "group": "Benchmark"},
    # --- Volatility / Fear Gauge ---
    {"ticker": "^INDIAVIX", "index_name": "India VIX", "group": "Volatility"},
    # --- 8 Major NSE Sectoral Indices ---
    {"ticker": "^NSEBANK", "index_name": "Nifty Bank", "group": "Sector"},
    {"ticker": "^CNXIT", "index_name": "Nifty IT", "group": "Sector"},
    {"ticker": "^CNXPHARMA", "index_name": "Nifty Pharma", "group": "Sector"},
    {"ticker": "^CNXAUTO", "index_name": "Nifty Auto", "group": "Sector"},
    {"ticker": "^CNXFMCG", "index_name": "Nifty FMCG", "group": "Sector"},
    {"ticker": "^CNXMETAL", "index_name": "Nifty Metal", "group": "Sector"},
    {"ticker": "^CNXREALTY", "index_name": "Nifty Realty", "group": "Sector"},
    {"ticker": "^CNXENERGY", "index_name": "Nifty Energy", "group": "Sector"},
]


def fetch_single_index(spec: dict, start_date: str = "2019-01-01") -> tuple[pd.DataFrame | None, dict | None]:
    """Fetches daily historical OHLCV for a single NSE index with clean timezone-naive dates."""
    ticker = spec["ticker"]
    try:
        hist = yf.Ticker(ticker).history(start=start_date, auto_adjust=True)
        if hist is None or hist.empty:
            print(f"   ⚠️  No data returned for {spec['index_name']} ({ticker})")
            return None, None

        df = hist.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        df["Date"] = pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize()

        # Keep clean numeric OHLCV columns
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["Date", "Close"])
        df = df[df["Close"] > 0]
        df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

        df["Ticker"] = ticker
        df["IndexName"] = spec["index_name"]
        df["IndexGroup"] = spec["group"]

        out_df = df[["Date", "Ticker", "IndexName", "IndexGroup", "Open", "High", "Low", "Close", "Volume"]]
        summary = {
            "IndexName": spec["index_name"],
            "Ticker": ticker,
            "IndexGroup": spec["group"],
            "StartDate": out_df["Date"].min().strftime("%Y-%m-%d"),
            "EndDate": out_df["Date"].max().strftime("%Y-%m-%d"),
            "TradingDays": len(out_df),
            "LatestClose": round(float(out_df["Close"].iloc[-1]), 2),
        }
        print(f"   ✅ [{spec['group']}] {spec['index_name']} ({ticker}) -> {len(out_df)} days | Latest: {summary['LatestClose']}")
        return out_df, summary
    except Exception as exc:
        print(f"   ⚠️  Error fetching {spec['index_name']} ({ticker}): {exc}")
        return None, None


def run_nse_ingestion():
    print("🚀 Starting Public NSE Benchmarks, Sectors & India VIX Ingestion...")
    all_frames = []
    summaries = []

    for spec in NSE_INDICES:
        df, summary = fetch_single_index(spec, start_date="2019-01-01")
        if df is not None and summary is not None:
            all_frames.append(df)
            summaries.append(summary)
        time.sleep(0.3)

    if not all_frames:
        raise RuntimeError("No NSE index data could be downloaded. Check internet connection.")

    final_df = pd.concat(all_frames, ignore_index=True)
    out_path = RAW_DIR / "nse_benchmarks.parquet"
    final_df.to_parquet(out_path, index=False)

    summary_df = pd.DataFrame(summaries)
    print(f"\n🎉 NSE Ingestion Complete! Saved {len(final_df):,} rows across {len(summary_df)} indices to {out_path.name}")
    print("\n📋 NSE Index Coverage Summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    run_nse_ingestion()