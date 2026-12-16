import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

from src.config import ROOT
from src.data.load import load_clean
from src.clustering import features as feats


def _sample_features(X: np.ndarray, sample_size: int = 5000, seed: int = 42) -> np.ndarray:
    """Take a reproducible random sample so pairwise distance matrices fit in RAM."""
    if len(X) <= sample_size:
        return X
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=sample_size, replace=False)
    return X[idx]


def plot_dendrogram(X_sample: np.ndarray, out_path: Path) -> None:
    """Compute Ward linkage matrix and save a dendrogram truncated to the top 30 merges."""
    Z = linkage(X_sample, method="ward")
    plt.figure(figsize=(12, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=9.0,
        show_contracted=True,
    )
    plt.title("Hierarchical Clustering Dendrogram (Top 30 Merges, Ward Linkage, n=5,000)")
    plt.xlabel("Cluster Index or (Sample Size in Merged Node)")
    plt.ylabel("Ward Linkage Distance")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pca_clusters(X_sample: np.ndarray, labels: np.ndarray, title: str, out_path: Path) -> None:
    """Project scaled 6D features into 2D via PCA strictly for visualization."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sample)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=10, alpha=0.7)
    plt.colorbar(scatter, label="Cluster ID")
    plt.title(title)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def run(cfg: dict) -> pd.DataFrame:
    """Entry point called by main.py for --algorithm agglomerative."""
    seed = cfg.get("random_state", 42)
    tables_dir = ROOT / cfg.get("outputs", {}).get("tables", "outputs/tables")
    figures_dir = ROOT / cfg.get("outputs", {}).get("figures", "outputs/figures")

    # 1. Load cleaned dataset and apply Jenny's Milestone 1 feature preparation & scaling
    df = load_clean(cfg)
    df_prep = feats.prepare(df)
    transformer = feats.build_transformer()
    X_scaled = np.asarray(transformer.fit_transform(df_prep))

    # 2. Sample 5,000 rows with seed 42 (avoids 1.4B pairwise distances on 53,427 rows)
    X_sample = _sample_features(X_scaled, sample_size=5000, seed=seed)

    # 3. Draw and save the dendrogram (top 30 merges)
    plot_dendrogram(X_sample, figures_dir / "hierarchical_dendrogram.png")

    results = []

    # 4. Baseline model: sklearn defaults (n_clusters=2, linkage="ward")
    t0 = time.perf_counter()
    base_model = AgglomerativeClustering(n_clusters=2, linkage="ward")
    base_labels = base_model.fit_predict(X_sample)
    base_time = time.perf_counter() - t0

    results.append({
        "algorithm": "agglomerative",
        "config": "baseline",
        "params": "n_clusters=2, linkage=ward",
        "k": 2,
        "silhouette": round(float(silhouette_score(X_sample, base_labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_sample, base_labels)), 4),
        "fit_seconds": round(base_time, 3),
    })

    # 5. Grid search over n_clusters (2..10) and linkage ("ward", "complete", "average")
    search_records = []
    best_row = None
    best_labels = None
    best_sil = -1.0

    for link in ["ward", "complete", "average"]:
        for k in range(2, 11):
            t0 = time.perf_counter()
            model = AgglomerativeClustering(n_clusters=k, linkage=link)
            labels = model.fit_predict(X_sample)
            elapsed = time.perf_counter() - t0

            sil = float(silhouette_score(X_sample, labels))
            db = float(davies_bouldin_score(X_sample, labels))
            _, counts = np.unique(labels, return_counts=True)
            min_cluster_size = int(counts.min())
            valid = min_cluster_size >= 10

            search_records.append({
                "linkage": link,
                "k": k,
                "min_cluster_size": min_cluster_size,
                "valid_min_size_10": valid,
                "silhouette": round(sil, 4),
                "davies_bouldin": round(db, 4),
                "fit_seconds": round(elapsed, 3),
            })

            if valid and sil > best_sil:
                best_sil = sil
                best_labels = labels
                best_row = {
                    "algorithm": "agglomerative",
                    "config": "optimized",
                    "params": f"n_clusters={k}, linkage={link}",
                    "k": k,
                    "silhouette": round(sil, 4),
                    "davies_bouldin": round(db, 4),
                    "fit_seconds": round(elapsed, 3),
                }

    if best_row is None:
        best_row = results[0].copy()
        best_row["config"] = "optimized"
        best_labels = base_labels

    results.append(best_row)

    # 6. Save 2D PCA cluster visualization for the optimized hierarchical model
    plot_pca_clusters(
        X_sample,
        best_labels,
        f"Optimized Agglomerative Clustering ({best_row['params']})",
        figures_dir / "hierarchical_pca.png",
    )

    # 7. Save summary results table and full grid search log
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(results)
    out_df.to_csv(tables_dir / "agglomerative_results.csv", index=False)
    pd.DataFrame(search_records).to_csv(tables_dir / "agglomerative_search.csv", index=False)
    return out_df
