"""
Model 2 of 10 (One Model = One File): K-Nearest Neighbors (KNN) Behavioral Peer & Alternative Finder
- Paradigm: Instance-Based Metric Learning (StandardScaler + NearestNeighbors)
- Distance Benchmark: Compares Euclidean (L2 magnitude) vs. Cosine (directional DNA) across K in {3, 5, 7}
- Domain Enrichment: Cross-checks each KNN Behavioral Peer against its actual SEBI ISIN Stock Overlap %
  via bridge_scheme_map to separate 'Smart Diversifying Twins' (Low Overlap) from 'Redundant Clones' (High Overlap)
"""

from pathlib import Path
import sys
import duckdb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.returns_engine import compute_multi_horizon_returns
from src.analytics.risk_drawdown_engine import compute_risk_drawdown_scorecard
from src.analytics.amc_overlap_watchdog import compute_pairwise_overlap, detect_closet_indexers

DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"

# 9 Compact Behavioral Features (avoids Curse of Dimensionality while capturing full return/risk/active DNA)
KNN_FEATURES = [
    "AnnReturn_Pct",
    "Roll1Y_Proxy_Pct",
    "AnnVolatility_Pct",
    "Sortino_Ratio",
    "Beta_vs_Nifty50",
    "UpsideCapture_Pct",
    "DownsideCapture_Pct",
    "CVaR_95_1D_Pct",
    "R2_vs_Nifty50",
]


def _build_behavioral_feature_matrix(equity_type: str = "Diversified") -> pd.DataFrame:
    """Composes Phase A analytics modules + bridge_scheme_map into one clean behavioral table."""
    ret_df, _ = compute_multi_horizon_returns(equity_type=equity_type)
    risk_df, _ = compute_risk_drawdown_scorecard(equity_type=equity_type)
    ci_df, _ = detect_closet_indexers(equity_type=equity_type)

    if ret_df.empty or risk_df.empty:
        return pd.DataFrame()

    con = duckdb.connect(str(DB_PATH), read_only=True)
    bridge_df = con.execute("SELECT SchemeCode, Holdings_SchemeTitle FROM bridge_scheme_map").df()
    con.close()

    df = (
        ret_df[["SchemeCode", "AMC", "Tier", "SchemeName", "SEBICategory", "EquityType", "CAGR_3Y_Pct", "Median_Roll1Y_Pct"]]
        .merge(
            risk_df[[
                "SchemeCode", "AnnReturn_Pct", "AnnVolatility_Pct", "Sortino_Ratio",
                "Beta_vs_Nifty50", "UpsideCapture_Pct", "DownsideCapture_Pct", "CVaR_95_1D_Pct"
            ]],
            on="SchemeCode",
            how="inner",
        )
        .merge(ci_df[["SchemeCode", "R2_vs_Nifty50"]], on="SchemeCode", how="left")
        .merge(bridge_df, on="SchemeCode", how="left")
    )

    df["Roll1Y_Proxy_Pct"] = df["Median_Roll1Y_Pct"].fillna(df["AnnReturn_Pct"])
    return df.reset_index(drop=True)


def evaluate_knn_distance_benchmark(equity_type: str = "Diversified") -> tuple[pd.DataFrame, dict]:
    """
    Leave-One-Out (LOO) Sensitivity Benchmark comparing Euclidean (L2) vs. Cosine Distance
    across K in {3, 5, 7}. Measures:
      - Mean Neighbor Distance
      - Same-SEBI-Category Purity % (how often behavioral peers share the same SEBI label)
      - Cross-Category Discovery % (behavioral peers hiding under a different SEBI category)
      - Cross-AMC Discovery % (behavioral peers from a different AMC)
    """
    df = _build_behavioral_feature_matrix(equity_type=equity_type)
    if len(df) < 10:
        return pd.DataFrame(), {}

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_scaled = pipe.fit_transform(df[KNN_FEATURES])
    cats = df["SEBICategory"].values
    amcs = df["AMC"].values

    bench_rows = []
    for metric in ("euclidean", "cosine"):
        for k in (3, 5, 7):
            nn = NearestNeighbors(n_neighbors=min(k + 1, len(df)), metric=metric)
            nn.fit(X_scaled)
            dists, idxs = nn.kneighbors(X_scaled)

            # Drop column 0 (the fund itself at distance 0)
            nbr_dists = dists[:, 1:]
            nbr_idxs = idxs[:, 1:]

            same_cat_hits = []
            diff_amc_hits = []
            for i in range(len(df)):
                same_cat_hits.append(np.mean(cats[nbr_idxs[i]] == cats[i]))
                diff_amc_hits.append(np.mean(amcs[nbr_idxs[i]] != amcs[i]))

            purity_pct = round(float(np.mean(same_cat_hits) * 100.0), 1)
            cross_cat_pct = round(100.0 - purity_pct, 1)
            cross_amc_pct = round(float(np.mean(diff_amc_hits) * 100.0), 1)

            # Convert average distance into intuitive 0-100% similarity score
            if metric == "cosine":
                avg_sim_pct = round(float(np.mean(np.clip(1.0 - nbr_dists, 0.0, 1.0)) * 100.0), 1)
            else:
                avg_sim_pct = round(float(np.mean(1.0 / (1.0 + nbr_dists)) * 100.0), 1)

            bench_rows.append({
                "Distance_Metric": metric.capitalize(),
                "K_Neighbors": k,
                "Avg_Distance": round(float(np.mean(nbr_dists)), 3),
                "Avg_Similarity_Pct": avg_sim_pct,
                "Same_SEBI_Category_Pct": purity_pct,
                "Cross_Category_Discovery_Pct": cross_cat_pct,
                "Cross_AMC_Peers_Pct": cross_amc_pct,
            })

    bench_df = pd.DataFrame(bench_rows)
    euc_5 = bench_df[(bench_df["Distance_Metric"] == "Euclidean") & (bench_df["K_Neighbors"] == 5)].iloc[0]
    notes = {
        "table_summary": (
            f"Leave-One-Out KNN Audit across {len(df)} {equity_type} funds (Euclidean, K=5): "
            f"{euc_5['Cross_Category_Discovery_Pct']}% of a fund's closest behavioral peers actually sit under a "
            f"DIFFERENT SEBI category label (and {euc_5['Cross_AMC_Peers_Pct']}% come from other AMCs), proving why "
            f"metric learning beats rigid category labels."
        )
    }
    return bench_df, notes


def find_behavioral_peers(
    scheme_code: int,
    k: int = 5,
    metric: str = "euclidean",
    equity_type: str = "Diversified",
    exclude_same_amc: bool = False,
) -> dict:
    """
    Finds the Top-K Behavioral Peers for a target Mutual Fund using standardized KNN
    ('euclidean' or 'cosine'), enriched with actual ISIN-matched SEBI Stock Overlap %
    and actionable Substitution Tags.
    """
    df = _build_behavioral_feature_matrix(equity_type=equity_type)
    if df.empty or scheme_code not in set(df["SchemeCode"]):
        return {}

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_scaled = pipe.fit_transform(df[KNN_FEATURES])

    target_idx = int(df.index[df["SchemeCode"] == scheme_code][0])
    target_row = df.iloc[target_idx]
    target_hold_title = target_row["Holdings_SchemeTitle"] if pd.notna(target_row["Holdings_SchemeTitle"]) else None

    nn = NearestNeighbors(n_neighbors=len(df), metric=metric)
    nn.fit(X_scaled)
    dists, idxs = nn.kneighbors(X_scaled[target_idx : target_idx + 1])

    peer_rows = []
    for dist, idx in zip(dists[0][1:], idxs[0][1:]):
        cand = df.iloc[int(idx)]
        if exclude_same_amc and cand["AMC"] == target_row["AMC"]:
            continue

        if metric == "cosine":
            sim_pct = round(float(np.clip(1.0 - dist, 0.0, 1.0) * 100.0), 1)
        else:
            sim_pct = round(float((1.0 / (1.0 + dist)) * 100.0), 1)

        # Cross-check real SEBI ISIN Portfolio Overlap % if both schemes are bridged
        overlap_pct = None
        cand_hold_title = cand["Holdings_SchemeTitle"] if pd.notna(cand["Holdings_SchemeTitle"]) else None
        if target_hold_title and cand_hold_title:
            ov_res = compute_pairwise_overlap(str(target_hold_title), str(cand_hold_title))
            if ov_res:
                overlap_pct = ov_res["weighted_overlap_pct"]

        # Actionable Recommendation Tag combining Behavioral Similarity + Stock Overlap
        if overlap_pct is None:
            rec_tag = "Behavioral Peer (Holdings Unbridged)"
        elif overlap_pct >= 50.0:
            rec_tag = "Redundant Clone Alert (High Overlap)"
        elif overlap_pct < 25.0:
            rec_tag = "Smart Diversifying Twin (Low Overlap)"
        else:
            rec_tag = "Moderate-Overlap Substitute"

        peer_rows.append({
            "Rank": len(peer_rows) + 1,
            "SchemeCode": int(cand["SchemeCode"]),
            "AMC": cand["AMC"],
            "Tier": cand["Tier"],
            "SchemeName": cand["SchemeName"],
            "SEBICategory": cand["SEBICategory"],
            "SameCategory": "Yes" if cand["SEBICategory"] == target_row["SEBICategory"] else "No (Cross-Cat)",
            "Distance": round(float(dist), 3),
            "Behavioral_Sim_Pct": sim_pct,
            "ISIN_Overlap_Pct": overlap_pct,
            "AnnVolatility_Pct": cand["AnnVolatility_Pct"],
            "Sortino_Ratio": cand["Sortino_Ratio"],
            "Beta_vs_Nifty50": cand["Beta_vs_Nifty50"],
            "DownsideCapture_Pct": cand["DownsideCapture_Pct"],
            "Watchdog_Verdict": rec_tag,
        })
        if len(peer_rows) >= k:
            break

    peers_df = pd.DataFrame(peer_rows)
    top_peer = peers_df.iloc[0] if not peers_df.empty else None
    smart_twins = peers_df[peers_df["Watchdog_Verdict"].str.startswith("Smart Diversifying")]

    target_profile = {
        "SchemeCode": int(target_row["SchemeCode"]),
        "AMC": target_row["AMC"],
        "Tier": target_row["Tier"],
        "SchemeName": target_row["SchemeName"],
        "SEBICategory": target_row["SEBICategory"],
        "AnnReturn_Pct": float(target_row["AnnReturn_Pct"]),
        "AnnVolatility_Pct": float(target_row["AnnVolatility_Pct"]),
        "Sortino_Ratio": float(target_row["Sortino_Ratio"]),
        "Beta_vs_Nifty50": float(target_row["Beta_vs_Nifty50"]),
        "DownsideCapture_Pct": float(target_row["DownsideCapture_Pct"]) if pd.notna(target_row["DownsideCapture_Pct"]) else None,
        "R2_vs_Nifty50": float(target_row["R2_vs_Nifty50"]) if pd.notna(target_row["R2_vs_Nifty50"]) else None,
    }

    best_twin_note = (
        f"Best Diversifying Twin: {smart_twins.iloc[0]['SchemeName']} ({smart_twins.iloc[0]['AMC']}) — "
        f"{smart_twins.iloc[0]['Behavioral_Sim_Pct']}% behavioral match with only {smart_twins.iloc[0]['ISIN_Overlap_Pct']}% stock overlap."
        if not smart_twins.empty
        else "All bridged peers carry moderate-to-high stock overlap; check lower-overlap cross-AMC pairs."
    )

    notes = {
        "finance_context": (
            "SEBI category labels group funds by mandate, not by realized risk-return behavior. Pairing KNN "
            "Behavioral Similarity with ISIN Stock Overlap lets investors discover true substitutes—or 'Smart "
            "Diversifying Twins' that behave smoothly like your favorite fund while holding different stocks."
        ),
        "ds_methodology": (
            f"Instance-Based Metric Learning ({metric.capitalize()} KNN on 9 Z-score standardized behavioral features "
            f"via StandardScaler). Standardization eliminates unit-scale distortion (e.g., Capture % vs. Beta), "
            f"while keeping dimensionality compact (p = 9) avoids the Curse of Dimensionality."
        ),
        "key_insight": (
            f"Closest behavioral peer to {target_row['SchemeName']} ({target_row['AMC']}): "
            f"{top_peer['SchemeName']} ({top_peer['AMC']}, {top_peer['SEBICategory']}) with "
            f"{top_peer['Behavioral_Sim_Pct']}% similarity and {top_peer['ISIN_Overlap_Pct']}% ISIN overlap. "
            f"{best_twin_note}"
            if top_peer is not None else "No behavioral peers found."
        ),
        "graph_summary": (
            f"2D Similarity vs. Stock-Overlap Quadrant plots the top {len(peers_df)} KNN peers for "
            f"{target_row['SchemeName']}: upper-left funds offer high behavioral consistency with minimal stock duplication."
        ),
        "table_summary": (
            f"Identified top {len(peers_df)} {metric.capitalize()} KNN peers for {target_row['SchemeName']}; "
            f"{int((peers_df['SameCategory'] != 'Yes').sum())}/{len(peers_df)} peers come from different SEBI categories."
        ),
    }

    return {
        "target": target_profile,
        "metric": metric,
        "k": k,
        "peers_df": peers_df,
        "notes": notes,
    }


if __name__ == "__main__":
    print("🧭 Testing Model 2 of 10 (model02_knn_peer_finder.py): KNN Behavioral Peer & Alternative Finder...")

    # 1. Leave-One-Out Distance & K Sensitivity Benchmark
    bench_df, bench_notes = evaluate_knn_distance_benchmark(equity_type="Diversified")
    print("\n⚖️  1. Leave-One-Out KNN Benchmark (Euclidean vs. Cosine across K = 3, 5, 7):")
    print(bench_df.to_string(index=False))
    print(f"\n📋 Benchmark Summary:\n   {bench_notes['table_summary']}")

    # 2. Live Peer Discovery for Quantum Value Fund (All Peers, Euclidean K=5)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    q_row = con.execute("""
        SELECT SchemeCode, SchemeName FROM dim_schemes
        WHERE EquityType = 'Diversified' AND SchemeName LIKE '%Quantum Value%'
        LIMIT 1
    """).df()
    ppfas_row = con.execute("""
        SELECT SchemeCode, SchemeName FROM dim_schemes
        WHERE EquityType = 'Diversified' AND SchemeName LIKE '%Parag Parikh Flexi Cap%'
        LIMIT 1
    """).df()
    con.close()

    cols = [
        "Rank", "AMC", "SchemeName", "SEBICategory", "SameCategory",
        "Behavioral_Sim_Pct", "ISIN_Overlap_Pct", "Sortino_Ratio", "Watchdog_Verdict"
    ]

    if not q_row.empty:
        q_code = int(q_row.iloc[0]["SchemeCode"])
        res_q = find_behavioral_peers(q_code, k=5, metric="euclidean", exclude_same_amc=False)
        print(f"\n🔍 2. Top 5 Behavioral Peers for {res_q['target']['SchemeName']} (Euclidean KNN + ISIN Overlap):")
        print(res_q["peers_df"][cols].to_string(index=False))
        print(f"\n💡 Key Insight:\n   {res_q['notes']['key_insight']}")

    # 3. Cross-AMC Alternative Discovery for Parag Parikh Flexi Cap (Cosine Similarity, Excluding Same AMC)
    if not ppfas_row.empty:
        p_code = int(ppfas_row.iloc[0]["SchemeCode"])
        res_p = find_behavioral_peers(p_code, k=5, metric="cosine", exclude_same_amc=True)
        print(f"\n🌟 3. Top 5 Cross-AMC Alternatives for {res_p['target']['SchemeName']} (Cosine KNN, External AMCs Only):")
        print(res_p["peers_df"][cols].to_string(index=False))
        print(f"\n📊 Graph Summary:\n   {res_p['notes']['graph_summary']}")