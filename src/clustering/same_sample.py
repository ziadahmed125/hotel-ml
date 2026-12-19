"""Compare the four clustering algorithms on the SAME bookings.

    python -m src.clustering.same_sample

K-Means and GMM are trained on all the bookings. Agglomerative and DBSCAN use a sample of
5,000, because comparing every pair of 53,427 bookings is too expensive. To compare the
scores in a fair way, we score all four here on these same 5,000 bookings.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src.clustering import features as feats
from src.clustering.gmm import STABLE
from src.clustering.hierarchical import _sample_features
from src.config import ROOT, load_config
from src.data.load import load_clean


def run(cfg: dict) -> pd.DataFrame:
    seed = cfg["seed"]
    df = feats.prepare(load_clean(cfg))
    X = np.asarray(feats.build_transformer().fit_transform(df))
    X_sample = _sample_features(X, sample_size=5000, seed=seed)  # the same sample as in the other files

    # The best settings of each algorithm. K-Means and GMM learn from all the bookings,
    # and then predict() gives the cluster of the 5,000 sampled ones.
    kmeans = KMeans(n_clusters=8, n_init=10, random_state=seed).fit(X)
    gmm = GaussianMixture(n_components=8, covariance_type="full", random_state=seed, **STABLE).fit(X)
    labels = {
        "kmeans": kmeans.predict(X_sample),
        "gmm": gmm.predict(X_sample),
        "agglomerative": AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X_sample),
        "dbscan": DBSCAN(eps=0.89, min_samples=20).fit_predict(X_sample),
    }

    # DBSCAN marks some bookings as noise (-1). A score that ignores them is too kind to DBSCAN.
    # So we score twice: on all 5,000 (the noise is one extra group), and only on the bookings
    # that are not noise, for all four algorithms.
    no_noise = labels["dbscan"] != -1
    rows = []
    for name, label in labels.items():
        rows.append({
            "algorithm": name,
            "k": len(set(label) - {-1}),
            "noise_pct": (label == -1).mean() * 100,
            "silhouette_all": silhouette_score(X_sample, label),
            "davies_bouldin_all": davies_bouldin_score(X_sample, label),
            "silhouette_no_noise": silhouette_score(X_sample[no_noise], label[no_noise]),
            "davies_bouldin_no_noise": davies_bouldin_score(X_sample[no_noise], label[no_noise]),
        })

    table = pd.DataFrame(rows).round(3)
    table.to_csv(ROOT / cfg["outputs"]["tables"] / "clustering_same_sample.csv", index=False)
    print(table.to_string(index=False))
    print(f"Bookings: {len(X_sample)} in the sample, {no_noise.sum()} without the DBSCAN noise")
    return table


if __name__ == "__main__":
    run(load_config())
