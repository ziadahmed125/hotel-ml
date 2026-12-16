import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

from src.config import ROOT
from src.data.load import load_clean
from src.clustering import features as feats


def _sample_features(X: np.ndarray, sample_size: int = 5000, seed: int = 42) -> np.ndarray:
    """Take the exact same reproducible 5,000-row sample as hierarchical clustering."""
    if len(X) <= sample_size:
        return X
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=sample_size, replace=False)
    return X[idx]


def compute_k_distance_and_knee(X_sample: np.ndarray, k: int, out_path: Path) -> float:
    """
    Compute each point's distance to its k-th nearest neighbor, sort ascending,
    detect the point of maximum curvature (the 'knee'), and save the k-distance plot.
    """
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X_sample)
    distances, _ = nn.kneighbors(X_sample)

    k_distances = np.sort(distances[:, k - 1])

    n_points = len(k_distances)
    coords = np.column_stack((np.arange(n_points), k_distances))
    line_vec = coords[-1] - coords[0]
    line_vec_norm = line_vec / np.linalg.norm(line_vec)
    vec_from_first = coords - coords[0]
    proj = np.outer(np.dot(vec_from_first, line_vec_norm), line_vec_norm)
    dist_to_line = np.linalg.norm(vec_from_first - proj, axis=1)
    knee_idx = int(np.argmax(dist_to_line))
    knee_eps = float(k_distances[knee_idx])

    plt.figure(figsize=(9, 5))
    plt.plot(k_distances, linewidth=1.5, label=f"{k}-NN sorted distance")
    plt.axhline(knee_eps, color="red", linestyle="--", label=f"Detected knee eps ≈ {knee_eps:.2f}")
    plt.scatter([knee_idx], [knee_eps], color="red", zorder=5)
    plt.title(f"DBSCAN k-Distance Plot (k={k}, n=5,000)")
    plt.xlabel("Bookings Sorted by Distance")
    plt.ylabel(f"Distance to {k}-th Nearest Neighbor")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

    return knee_eps


def _evaluate_dbscan(X_sample: np.ndarray, labels: np.ndarray) -> tuple[int, float, float, float]:
    """
    Compute number of clusters (excluding -1 noise), noise percentage,
    and silhouette / Davies-Bouldin on non-noise points only.
    """
    noise_mask = labels == -1
    noise_pct = float(noise_mask.mean() * 100.0)

    valid_mask = ~noise_mask
    valid_labels = labels[valid_mask]
    unique_clusters = set(valid_labels)
    n_clusters = len(unique_clusters)

    if n_clusters < 2 or valid_mask.sum() < 2:
        return n_clusters, noise_pct, float("nan"), float("nan")

    sil = float(silhouette_score(X_sample[valid_mask], valid_labels))
    db = float(davies_bouldin_score(X_sample[valid_mask], valid_labels))
    return n_clusters, noise_pct, sil, db


def plot_dbscan_pca(X_sample: np.ndarray, labels: np.ndarray, title: str, out_path: Path) -> None:
    """2D PCA visualization highlighting noise points (-1) separately from clusters."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sample)
    plt.figure(figsize=(8, 6))

    noise = labels == -1
    if noise.any():
        plt.scatter(coords[noise, 0], coords[noise, 1], c="lightgray", s=8, alpha=0.5, label="Noise (-1)")

    clustered = ~noise
    if clustered.any():
        scatter = plt.scatter(
            coords[clustered, 0],
            coords[clustered, 1],
            c=labels[clustered],
            cmap="tab10",
            s=12,
            alpha=0.8,
        )
        plt.colorbar(scatter, label="Cluster ID")

    plt.title(title)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    if noise.any():
        plt.legend(loc="upper right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def run(cfg: dict) -> pd.DataFrame:
    """Entry point called by main.py for --algorithm dbscan."""
    seed = cfg.get("random_state", 42)
    tables_dir = ROOT / cfg.get("outputs", {}).get("tables", "outputs/tables")
    figures_dir = ROOT / cfg.get("outputs", {}).get("figures", "outputs/figures")

    # 1. Load cleaned data and extract the 6 scaled features
    df = load_clean(cfg)
    df_prep = feats.prepare(df)
    transformer = feats.build_transformer()
    X_scaled = np.asarray(transformer.fit_transform(df_prep))
    X_sample = _sample_features(X_scaled, sample_size=5000, seed=seed)

    # 2. Generate k-distance plot (k=5) to locate the knee for eps
    knee_eps = compute_k_distance_and_knee(
        X_sample, k=5, out_path=figures_dir / "dbscan_k_distance.png"
    )

    results = []

    # 3. Baseline DBSCAN: sklearn defaults (eps=0.5, min_samples=5)
    t0 = time.perf_counter()
    base_labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X_sample)
    base_time = time.perf_counter() - t0
    base_k, base_noise, base_sil, base_db = _evaluate_dbscan(X_sample, base_labels)

    results.append({
        "algorithm": "dbscan",
        "config": "baseline",
        "params": "eps=0.5, min_samples=5",
        "k": base_k,
        "silhouette": round(base_sil, 4) if not np.isnan(base_sil) else np.nan,
        "davies_bouldin": round(base_db, 4) if not np.isnan(base_db) else np.nan,
        "fit_seconds": round(base_time, 3),
        "noise_pct": round(base_noise, 2),
    })

    # 4. Grid search over eps values around the knee and min_samples in [5, 10, 20]
    eps_candidates = sorted(set(
        round(val, 2) for val in [
            knee_eps * 0.7,
            knee_eps * 0.85,
            knee_eps,
            knee_eps * 1.15,
            knee_eps * 1.3,
            0.75,
            1.0,
            1.25,
            1.5,
        ] if val > 0.1
    ))

    search_records = []
    best_row = None
    best_labels = None
    best_sil = -1.0

    for eps in eps_candidates:
        for ms in [5, 10, 20]:
            t0 = time.perf_counter()
            labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_sample)
            elapsed = time.perf_counter() - t0

            k_found, noise_pct, sil, db = _evaluate_dbscan(X_sample, labels)
            valid = k_found >= 2 and not np.isnan(sil) and noise_pct <= 40.0

            search_records.append({
                "eps": eps,
                "min_samples": ms,
                "k": k_found,
                "noise_pct": round(noise_pct, 2),
                "valid_noise_le_40": valid,
                "silhouette": round(sil, 4) if not np.isnan(sil) else np.nan,
                "davies_bouldin": round(db, 4) if not np.isnan(db) else np.nan,
                "fit_seconds": round(elapsed, 3),
            })

            if valid and sil > best_sil:
                best_sil = sil
                best_labels = labels
                best_row = {
                    "algorithm": "dbscan",
                    "config": "optimized",
                    "params": f"eps={eps}, min_samples={ms}",
                    "k": k_found,
                    "silhouette": round(sil, 4),
                    "davies_bouldin": round(db, 4),
                    "fit_seconds": round(elapsed, 3),
                    "noise_pct": round(noise_pct, 2),
                }

    if best_row is None:
        best_row = results[0].copy()
        best_row["config"] = "optimized"
        best_labels = base_labels

    results.append(best_row)

    # 5. Save 2D PCA plot for the optimized DBSCAN run
    plot_dbscan_pca(
        X_sample,
        best_labels,
        f"Optimized DBSCAN ({best_row['params']}, noise={best_row['noise_pct']}%)",
        figures_dir / "dbscan_pca.png",
    )

    # 6. Save summary results table and full grid search log
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(results)
    out_df.to_csv(tables_dir / "dbscan_results.csv", index=False)
    pd.DataFrame(search_records).to_csv(tables_dir / "dbscan_search.csv", index=False)
    return out_df
