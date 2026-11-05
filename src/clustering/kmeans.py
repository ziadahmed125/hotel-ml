"""K-Means baseline (python main.py cluster --algorithm kmeans).

Milestone 1: K-Means with scikit-learn's default settings (k = 8) on the full
dataset, scored with Silhouette (higher is better) and Davies-Bouldin (lower
is better). Also runs a k = 2..10 sweep as a first look for Milestone 2 tuning.
No target column is used anywhere.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline

from src.config import ROOT
from src.data.load import load_clean
from src.clustering import features as feats

SILHOUETTE_SAMPLE = 10_000  # silhouette is O(n^2): score a fixed random sample


def evaluate(X, labels, seed) -> dict:
    return {"silhouette": silhouette_score(X, labels, sample_size=SILHOUETTE_SAMPLE, random_state=seed),
            "davies_bouldin": davies_bouldin_score(X, labels)}


def run(cfg: dict) -> pd.DataFrame:
    seed = cfg["seed"]
    df = feats.prepare(load_clean(cfg))
    transformer = feats.build_transformer()
    X = transformer.fit_transform(df[feats.CLUSTER_COLS])
    print(f"Rows: {len(df)}   clustering features: {feats.CLUSTER_COLS}")

    base = KMeans(random_state=seed)  # all defaults = the untuned baseline
    labels = base.fit_predict(X)
    row = {"algorithm": "kmeans", "config": "baseline (defaults)", "k": base.n_clusters,
           "inertia": base.inertia_, **evaluate(X, labels, seed)}
    tables = ROOT / cfg["outputs"]["tables"]
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(tables / "kmeans_baseline.csv", index=False)
    print(pd.DataFrame([row]).round(3).to_string(index=False))

    joblib.dump(Pipeline([("prep", transformer), ("kmeans", base)]), ROOT / "artifacts" / "kmeans_baseline.joblib")

    profile = _profile(df, labels)
    profile.to_csv(tables / "kmeans_baseline_profile.csv")
    print(profile.round(2).to_string())

    sweep_rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sweep_rows.append({"k": k, "inertia": km.inertia_, **evaluate(X, km.labels_, seed)})
    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(tables / "kmeans_k_sweep.csv", index=False)
    print(sweep.round(3).to_string(index=False))

    _plot(cfg, X, labels, sweep, seed)
    return sweep


def _profile(df, labels) -> pd.DataFrame:
    """Average booking in each cluster, plus its most common market segment / customer type."""
    g = df.assign(cluster=labels).groupby("cluster")
    profile = g[feats.CLUSTER_COLS].mean()
    profile.insert(0, "size", g.size())
    profile["IsRepeatedGuest"] = g["IsRepeatedGuest"].mean()
    for col in ["MarketSegment", "CustomerType"]:
        profile[f"top_{col}"] = g[col].agg(lambda s: s.value_counts().index[0])
    return profile


def _plot(cfg, X, labels, sweep, seed):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(sweep["k"], sweep["inertia"], marker="o")
    axes[0].set(title="Elbow: inertia vs k", xlabel="k", ylabel="inertia")
    axes[1].plot(sweep["k"], sweep["silhouette"], marker="o", label="silhouette (higher better)")
    axes[1].plot(sweep["k"], sweep["davies_bouldin"], marker="s", label="Davies-Bouldin (lower better)")
    axes[1].set(title="Internal scores vs k", xlabel="k")
    axes[1].legend()
    sample = pd.Series(range(len(X))).sample(5000, random_state=seed).to_numpy()
    pts = PCA(n_components=2, random_state=seed).fit_transform(X)[sample]
    axes[2].scatter(pts[:, 0], pts[:, 1], c=labels[sample], s=4, cmap="tab10")
    axes[2].set(title="Baseline K-Means (k=8) on first 2 PCA components", xlabel="PC1", ylabel="PC2")
    out = ROOT / cfg["outputs"]["figures"] / "kmeans_baseline.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")
