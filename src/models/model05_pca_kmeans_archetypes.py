"""
Model 5 of 10 (One Model = One File): Unsupervised PCA + K-Means Fund Archetype Clustering
- Paradigm: Dimensionality Reduction (PCA) + Centroid Partitioning (K-Means)
- Feature Space: 10 Standardized Behavioral Features spanning Return, Volatility, Downside Capture,
  Sortino Efficiency, Tail Crash Safety (CVaR), Active Differentiation (R², Tracking Error) & Six Sigma Cpk
- Quantitative K-Selection: Benchmarks K = 2..7 on Elbow Inertia, Silhouette Score, Calinski-Harabasz & Davies-Bouldin
- Interpretability: Exposes PCA Scree Variance, PC1/PC2/PC3 Factor Loadings & Auto-Named Institutional Archetypes
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.returns_engine import compute_multi_horizon_returns
from src.analytics.risk_drawdown_engine import compute_risk_drawdown_scorecard
from src.analytics.amc_overlap_watchdog import detect_closet_indexers
from src.analytics.spc_risk_control import compute_spc_capability_scorecard

CLUSTER_FEATURES = [
    "AnnReturn_Pct",
    "Roll1Y_Proxy_Pct",
    "AnnVolatility_Pct",
    "Sortino_Ratio",
    "Beta_vs_Nifty50",
    "UpsideCapture_Pct",
    "DownsideCapture_Pct",
    "CVaR_95_1D_Pct",
    "R2_vs_Nifty50",
    "Cpk",
]


def _load_archetype_feature_matrix(equity_type: str = "Diversified") -> pd.DataFrame:
    """Composes Phase A analytics modules (DRY) into a clean 10-feature behavioral table."""
    ret_df, _ = compute_multi_horizon_returns(equity_type=equity_type)
    risk_df, _ = compute_risk_drawdown_scorecard(equity_type=equity_type)
    ci_df, _ = detect_closet_indexers(equity_type=equity_type)
    spc_df, _ = compute_spc_capability_scorecard(equity_type=equity_type)

    if ret_df.empty or risk_df.empty:
        return pd.DataFrame()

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
        .merge(ci_df[["SchemeCode", "R2_vs_Nifty50", "TrackingError_AnnPct"]], on="SchemeCode", how="left")
        .merge(spc_df[["SchemeCode", "Cpk", "Shock_DPMO"]], on="SchemeCode", how="left")
    )

    df["Roll1Y_Proxy_Pct"] = df["Median_Roll1Y_Pct"].fillna(df["AnnReturn_Pct"])
    return df.reset_index(drop=True)


def _auto_name_archetypes(centroids_df: pd.DataFrame) -> dict[int, str]:
    """
    Assigns clean, strictly unique institutional Archetype names to each K-Means cluster
    by inspecting each centroid's relative Return, Sortino, Volatility, R² & Cpk profile.
    """
    remaining = set(centroids_df["Cluster_ID"].tolist())
    labels: dict[int, str] = {}

    # 1. Highest R² (with moderate/low tracking error) -> Core Benchmark Trackers
    if remaining:
        sub = centroids_df[centroids_df["Cluster_ID"].isin(remaining)]
        cid = int(sub.sort_values(["R2_vs_Nifty50", "Beta_vs_Nifty50"], ascending=[False, False]).iloc[0]["Cluster_ID"])
        labels[cid] = "Core Benchmark Trackers (High R²)"
        remaining.remove(cid)

    # 2. Highest Sortino + Highest Cpk balance -> Defensive Alpha Compounders
    if remaining:
        sub = centroids_df[centroids_df["Cluster_ID"].isin(remaining)].copy()
        sub["def_score"] = sub["Sortino_Ratio"].rank(pct=True) + sub["Cpk"].rank(pct=True) - sub["DownsideCapture_Pct"].rank(pct=True)
        cid = int(sub.sort_values("def_score", ascending=False).iloc[0]["Cluster_ID"])
        labels[cid] = "Defensive Alpha Anchors (Low Downside)"
        remaining.remove(cid)
    
    # 2b. Low-beta / low-return differentiated laggards (e.g., heavily hedged or high-cash funds)
    if remaining:
        sub = centroids_df[centroids_df["Cluster_ID"].isin(remaining)]
        laggards = sub[(sub["AnnReturn_Pct"] < 5.0) & (sub["R2_vs_Nifty50"] < 0.55)]
        if not laggards.empty:
            cid = int(laggards.sort_values("AnnReturn_Pct", ascending=True).iloc[0]["Cluster_ID"])
            labels[cid] = "Low-Beta Defensive Laggards (Low R²)"
            remaining.remove(cid)
    
    
    # 3. Highest Volatility / Beta / Upside Capture -> High-Octane Aggressive Growers
    if remaining:
        sub = centroids_df[centroids_df["Cluster_ID"].isin(remaining)].copy()
        sub["agg_score"] = sub["AnnVolatility_Pct"].rank(pct=True) + sub["UpsideCapture_Pct"].rank(pct=True)
        cid = int(sub.sort_values("agg_score", ascending=False).iloc[0]["Cluster_ID"])
        labels[cid] = "High-Octane Aggressive Growers"
        remaining.remove(cid)

    # 4. Lowest R² among remaining -> High-Conviction Differentiated Boutiques
    if remaining:
        sub = centroids_df[centroids_df["Cluster_ID"].isin(remaining)]
        cid = int(sub.sort_values("R2_vs_Nifty50", ascending=True).iloc[0]["Cluster_ID"])
        labels[cid] = "High-Conviction Contrarian / Niche"
        remaining.remove(cid)

    # 5+. Fallback descriptive names if K >= 5
    fallback_names = [
        "Balanced All-Cap Core",
        "Deep-Value Tactical Stabilizers",
        "Emerging Cyclical Challengers",
    ]
    for idx, cid in enumerate(sorted(remaining)):
        labels[cid] = fallback_names[idx % len(fallback_names)]

    return labels


def run_pca_kmeans_archetypes(
    equity_type: str = "Diversified",
    n_clusters: int | None = None,
) -> dict:
    """
    Runs full Unsupervised PCA + K-Means Fund Archetype Discovery:
      1. Standardizes 10 behavioral features (Z-score scaling)
      2. Computes full PCA Scree Variance + PC1/PC2/PC3 Loadings
      3. Benchmarks K = 2..7 on Inertia, Silhouette, Calinski-Harabasz & Davies-Bouldin
      4. Fits K-Means (either user-chosen K or best practical Silhouette K in 3..5)
      5. Returns 2D/3D PCA coordinates, Cluster Centroids, Tier x Archetype Cross-Tab & Summaries
    """
    df = _load_archetype_feature_matrix(equity_type=equity_type)
    if len(df) < 10:
        return {}

    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_scaled = prep.fit_transform(df[CLUSTER_FEATURES])

    # 1. Principal Component Analysis (Full Scree + Top-3 Loadings)
    pca_full = PCA(random_state=42)
    pcs = pca_full.fit_transform(X_scaled)
    exp_var = pca_full.explained_variance_ratio_ * 100.0
    cum_var = np.cumsum(exp_var)

    scree_df = pd.DataFrame({
        "Component": [f"PC{i + 1}" for i in range(len(exp_var))],
        "Explained_Variance_Pct": np.round(exp_var, 2),
        "Cumulative_Variance_Pct": np.round(cum_var, 2),
    })

    # PCA Loadings (How much each raw behavioral metric drives PC1, PC2, PC3)
    loadings_df = pd.DataFrame({
        "Feature": CLUSTER_FEATURES,
        "PC1_Loading": np.round(pca_full.components_[0], 3),
        "PC2_Loading": np.round(pca_full.components_[1], 3),
        "PC3_Loading": np.round(pca_full.components_[2], 3),
    })
    loadings_df["Primary_Axis"] = loadings_df[["PC1_Loading", "PC2_Loading", "PC3_Loading"]].abs().idxmax(axis=1).str.replace("_Loading", "")
    loadings_df = loadings_df.reindex(loadings_df["PC1_Loading"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    # 2. Automated K-Selection Benchmark (K = 2..7) on Standardized Space
    k_rows = []
    max_k = min(7, len(df) - 2)
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=30, random_state=42)
        lbls = km.fit_predict(X_scaled)
        k_rows.append({
            "K_Clusters": k,
            "Inertia_SSE": round(float(km.inertia_), 1),
            "Silhouette_Score": round(float(silhouette_score(X_scaled, lbls)), 4),
            "Calinski_Harabasz": round(float(calinski_harabasz_score(X_scaled, lbls)), 2),
            "Davies_Bouldin": round(float(davies_bouldin_score(X_scaled, lbls)), 4),
        })
    k_bench_df = pd.DataFrame(k_rows)

    # Pick optimal practical K in [3, 5] maximizing Silhouette Score unless explicitly specified
    if n_clusters is None:
        practical = k_bench_df[(k_bench_df["K_Clusters"] >= 3) & (k_bench_df["K_Clusters"] <= 5)]
        chosen_k = int(practical.sort_values("Silhouette_Score", ascending=False).iloc[0]["K_Clusters"])
    else:
        chosen_k = max(2, min(int(n_clusters), max_k))

    # 3. Fit Final Deterministic K-Means Model
    final_km = KMeans(n_clusters=chosen_k, n_init=30, random_state=42)
    cluster_ids = final_km.fit_predict(X_scaled)
    final_sil = round(float(silhouette_score(X_scaled, cluster_ids)), 4)
    final_db = round(float(davies_bouldin_score(X_scaled, cluster_ids)), 4)

    df["Cluster_ID"] = cluster_ids
    df["PC1"] = np.round(pcs[:, 0], 3)
    df["PC2"] = np.round(pcs[:, 1], 3)
    df["PC3"] = np.round(pcs[:, 2], 3)

    # 4. Build Centroid Profile Table (in readable original units) & Auto-Name Archetypes
    centroids_df = (
        df.groupby("Cluster_ID", as_index=False)
        .agg(
            Fund_Count=("SchemeCode", "count"),
            AnnReturn_Pct=("AnnReturn_Pct", "mean"),
            AnnVolatility_Pct=("AnnVolatility_Pct", "mean"),
            Sortino_Ratio=("Sortino_Ratio", "mean"),
            Beta_vs_Nifty50=("Beta_vs_Nifty50", "mean"),
            UpsideCapture_Pct=("UpsideCapture_Pct", "mean"),
            DownsideCapture_Pct=("DownsideCapture_Pct", "mean"),
            CVaR_95_1D_Pct=("CVaR_95_1D_Pct", "mean"),
            R2_vs_Nifty50=("R2_vs_Nifty50", "mean"),
            Cpk=("Cpk", "mean"),
        )
    )
    for c in centroids_df.columns:
        if c not in ("Cluster_ID", "Fund_Count"):
            centroids_df[c] = centroids_df[c].round(2)

    name_map = _auto_name_archetypes(centroids_df)
    centroids_df.insert(1, "Archetype", centroids_df["Cluster_ID"].map(name_map))
    centroids_df = centroids_df.sort_values("Sortino_Ratio", ascending=False).reset_index(drop=True)

    df["Archetype"] = df["Cluster_ID"].map(name_map)

    # 5. Cross-Tab: Archetypes x AMC Tier (Giants vs. Quantum & Boutique Peers)
    tier_crosstab = pd.crosstab(df["Archetype"], df["Tier"], margins=True, margins_name="Total").reset_index()

    # Identify top PC1 & PC2 financial drivers for plain-English interpretation
    pc1_top = loadings_df.iloc[0]["Feature"]
    pc2_top = loadings_df.reindex(loadings_df["PC2_Loading"].abs().sort_values(ascending=False).index).iloc[0]["Feature"]
    var_2d = round(float(cum_var[1]), 1)
    var_3d = round(float(cum_var[2]), 1)
    best_arch = centroids_df.iloc[0]

    notes = {
        "finance_context": (
            "SEBI categories label what a fund promises to buy, not how it actually behaves across market cycles. "
            "Unsupervised PCA + K-Means discovers hidden Behavioral Archetypes—letting investors build truly "
            "diversified portfolios by combining funds from distinct risk-return clusters rather than overlapping clones."
        ),
        "ds_methodology": (
            f"Z-Score Standardization (StandardScaler) -> PCA (2D captures {var_2d}% of 10-feature variance; 3D captures "
            f"{var_3d}%) -> Deterministic K-Means (n_init=30). Optimal K = {chosen_k} validated via Silhouette Score "
            f"({final_sil:.4f}) and Davies-Bouldin Index ({final_db:.4f}) across K = 2..{max_k}."
        ),
        "key_insight": (
            f"Segmented {len(df)} {equity_type} funds into {chosen_k} distinct Behavioral Archetypes "
            f"(Silhouette = {final_sil:.3f}). PC1 ({exp_var[0]:.1f}% var) is driven primarily by {pc1_top}; "
            f"PC2 ({exp_var[1]:.1f}% var) by {pc2_top}. Strongest risk-adjusted cluster: '{best_arch['Archetype']}' "
            f"({best_arch['Fund_Count']} funds; Avg Sortino = {best_arch['Sortino_Ratio']}, Avg Downside Capture = {best_arch['DownsideCapture_Pct']}%)."
        ),
        "graph_summary": (
            f"2D PCA Behavioral Map captures {var_2d}% of total fund variation across {len(df)} schemes: "
            f"funds plotted close together share near-identical risk/return DNA regardless of AMC or SEBI category label."
        ),
        "table_summary": (
            f"K-Means (K={chosen_k}) partitioned {len(df)} schemes into cleanly separated behavioral archetypes; "
            f"pair one fund from '{best_arch['Archetype']}' with a different cluster to maximize true style diversification."
        ),
    }

    return {
        "chosen_k": chosen_k,
        "silhouette_score": final_sil,
        "davies_bouldin": final_db,
        "var_explained_2d_pct": var_2d,
        "var_explained_3d_pct": var_3d,
        "scree_df": scree_df,
        "loadings_df": loadings_df,
        "k_benchmark_df": k_bench_df,
        "centroids_df": centroids_df,
        "tier_crosstab": tier_crosstab,
        "assignments_df": df[[
            "SchemeCode", "AMC", "Tier", "SchemeName", "SEBICategory",
            "Cluster_ID", "Archetype", "PC1", "PC2", "PC3",
            "AnnReturn_Pct", "AnnVolatility_Pct", "Sortino_Ratio",
            "DownsideCapture_Pct", "R2_vs_Nifty50", "Cpk"
        ]].sort_values(["Archetype", "Sortino_Ratio"], ascending=[True, False]).reset_index(drop=True),
        "notes": notes,
    }


if __name__ == "__main__":
    print("🧩 Testing Model 5 of 10 (model05_pca_kmeans_archetypes.py): Unsupervised PCA + K-Means Fund Archetypes...")
    res = run_pca_kmeans_archetypes(equity_type="Diversified")

    print(f"\n📉 1. PCA Scree / Explained Variance (2D = {res['var_explained_2d_pct']}% | 3D = {res['var_explained_3d_pct']}%):")
    print(res["scree_df"].head(5).to_string(index=False))

    print("\n🧭 2. PCA Axis Interpretability (Top Feature Loadings on PC1, PC2, PC3):")
    print(res["loadings_df"].to_string(index=False))

    print(f"\n⚖️  3. Quantitative K-Selection Benchmark (Auto-Selected K = {res['chosen_k']} | Silhouette = {res['silhouette_score']}):")
    print(res["k_benchmark_df"].to_string(index=False))

    print(f"\n🏷️  4. Discovered Behavioral Fund Archetypes (Centroid Profiles, K = {res['chosen_k']}):")
    c_cols = ["Archetype", "Fund_Count", "AnnReturn_Pct", "AnnVolatility_Pct", "Sortino_Ratio", "DownsideCapture_Pct", "R2_vs_Nifty50", "Cpk"]
    print(res["centroids_df"][c_cols].to_string(index=False))

    print("\n🏛️  5. AMC Tier × Behavioral Archetype Distribution (Giants vs. Quantum & Boutique Peers):")
    print(res["tier_crosstab"].to_string(index=False))

    print("\n🔍 6. Where Do Our Anchor & Flagship Funds Land?")
    assign = res["assignments_df"]
    flagships = assign[
        assign["SchemeName"].str.contains(
            "Quantum Value|Quantum ELSS|Parag Parikh Flexi|HDFC Flexi|HDFC Large Cap|SBI Contra|SBI FOCUSED|Helios Flexi|Old Bridge Flexi|Samco Small Cap",
            case=False, na=False
        )
    ]
    print(flagships[["AMC", "Tier", "SchemeName", "Archetype", "PC1", "PC2", "Sortino_Ratio", "R2_vs_Nifty50"]].to_string(index=False))

    print(f"\n💡 Model 5 Key Insight:\n   {res['notes']['key_insight']}")
    print(f"\n📊 Graph Summary:\n   {res['notes']['graph_summary']}")