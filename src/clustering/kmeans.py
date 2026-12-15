"""K-Means: baseline and optimized (python main.py cluster --algorithm kmeans).

Baseline:  scikit-learn's default settings (k = 8) on the full dataset.
Optimized: a grid search over GRID. Every combination is fitted on all bookings
and scored with Silhouette (higher is better) and Davies-Bouldin (lower is
better). choose_k() holds the rule that picks the winner.
No target column is used anywhere, neither as a feature nor to choose k.
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from src.config import ROOT
from src.data.load import load_clean
from src.clustering import features as feats

SILHOUETTE_SAMPLE = 10_000  # silhouette is O(n^2): score a fixed random sample
GRID = {"n_clusters": list(range(2, 11)), "n_init": [10, 20]}
TOLERANCE = 0.01  # silhouette we accept losing for a simpler model

# Short name of each optimized cluster, written after reading kmeans_profile.csv.
# If the features, the grid or the seed change, read the new profile table and rename.
CLUSTER_NAMES = {
    0: "Last-minute couples",
    1: "Solo travelers booking early",
    2: "Longer stays over a weekend",
    3: "Groups of three adults",
    4: "Families with children",
    5: "Last-minute solo travelers",
    6: "Weekday-only couples",
    7: "Weekend breaks",
}


def evaluate(X, labels, seed) -> dict:
    return {"silhouette": silhouette_score(X, labels, sample_size=SILHOUETTE_SAMPLE, random_state=seed),
            "davies_bouldin": davies_bouldin_score(X, labels)}


def choose_k(search: pd.DataFrame) -> pd.Series:
    """The rule that picks the winner. Returns its row of the search table.

    1. For each k keep the n_init with the lowest inertia (a tie keeps the cheaper one).
    2. Start from the k with the highest silhouette.
    3. A smaller k replaces it if its silhouette is within TOLERANCE of the best
       and its Davies-Bouldin is lower or equal. If several smaller k qualify,
       take the one with the lowest Davies-Bouldin.

    Steps 1-3 were written before the search was run, except the last sentence:
    it first said "take the smallest k", which picked k = 7 although k = 8 beats
    it on both scores. A k that loses on both scores should never win.
    """
    per_k = search.sort_values(["n_clusters", "inertia", "n_init"]).drop_duplicates("n_clusters")
    best = per_k.loc[per_k["silhouette"].idxmax()]
    simpler = per_k[(per_k["n_clusters"] < best["n_clusters"])
                    & (per_k["silhouette"] >= best["silhouette"] - TOLERANCE)
                    & (per_k["davies_bouldin"] <= best["davies_bouldin"])]
    return best if simpler.empty else simpler.loc[simpler["davies_bouldin"].idxmin()]


def run(cfg: dict) -> pd.DataFrame:
    seed = cfg["seed"]
    df = feats.prepare(load_clean(cfg))
    transformer = feats.build_transformer()
    X = transformer.fit_transform(df[feats.CLUSTER_COLS])
    tables = ROOT / cfg["outputs"]["tables"]
    tables.mkdir(parents=True, exist_ok=True)
    print(f"Rows: {len(df)}   clustering features: {feats.CLUSTER_COLS}")

    # Grid search
    rows = []
    for params in ParameterGrid(GRID):
        start = time.perf_counter()
        km = KMeans(random_state=seed, **params).fit(X)
        seconds = time.perf_counter() - start
        rows.append({**params, "inertia": km.inertia_, **evaluate(X, km.labels_, seed), "fit_seconds": seconds})
    search = pd.DataFrame(rows).sort_values(["n_clusters", "n_init"])
    search.to_csv(tables / "kmeans_search.csv", index=False)
    print(search.round(4).to_string(index=False))
    print(f"Grid search: {len(search)} fits, {search['fit_seconds'].sum():.1f} s of fitting")

    # Baseline: all defaults
    start = time.perf_counter()
    base = KMeans(random_state=seed).fit(X)
    base_seconds = time.perf_counter() - start
    base_scores = {"inertia": base.inertia_, **evaluate(X, base.labels_, seed)}
    pd.DataFrame([{"algorithm": "kmeans", "config": "baseline (defaults)", "k": base.n_clusters, **base_scores}]
                 ).to_csv(tables / "kmeans_baseline.csv", index=False)
    profile(df, base.labels_).to_csv(tables / "kmeans_baseline_profile.csv")
    save_model(transformer, "kmeans", base, "baseline")

    # Optimized: the winner of the rule in choose_k()
    chosen = choose_k(search)
    params = {"n_clusters": int(chosen["n_clusters"]), "n_init": int(chosen["n_init"])}
    final = KMeans(random_state=seed, **params).fit(X)
    save_model(transformer, "kmeans", final, "optimized")

    results = pd.DataFrame([
        {"algorithm": "kmeans", "config": "baseline", "params": f"defaults (k={base.n_clusters})",
         "k": base.n_clusters, **base_scores, "fit_seconds": base_seconds},
        {"algorithm": "kmeans", "config": "optimized", "params": str(params), "k": params["n_clusters"],
         **chosen[["inertia", "silhouette", "davies_bouldin", "fit_seconds"]]},
    ])
    results.to_csv(tables / "kmeans_results.csv", index=False)
    print(results.round(3).to_string(index=False))

    final_profile = profile(df, final.labels_, CLUSTER_NAMES)
    final_profile.to_csv(tables / "kmeans_profile.csv")
    print(final_profile.round(2).to_string())

    # Milestone 1 view of the search (n_init = 10 only), then the Milestone 2 figure
    sweep = search[search["n_init"] == 10]
    sweep[["n_clusters", "inertia", "silhouette", "davies_bouldin"]].rename(
        columns={"n_clusters": "k"}).to_csv(tables / "kmeans_k_sweep.csv", index=False)
    _plot(cfg, X, base.labels_, sweep, base.n_clusters, seed,
          f"Baseline K-Means (k={base.n_clusters})", "kmeans_baseline.png")
    _plot(cfg, X, final.labels_, search[search["n_init"] == params["n_init"]], params["n_clusters"], seed,
          f"Optimized K-Means (k={params['n_clusters']})", "kmeans_optimized.png", CLUSTER_NAMES)
    return results


def save_model(transformer, name, model, config) -> None:
    """Scaling + model in one Pipeline, so a new booking gets a cluster without refitting."""
    out = ROOT / "artifacts" / f"{name}_{config}.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(Pipeline([("prep", transformer), (name, model)]), out)


def profile(df, labels, names=None) -> pd.DataFrame:
    """Average booking in each cluster, plus its most common market segment / customer type."""
    g = df.assign(cluster=labels).groupby("cluster")
    table = g[feats.CLUSTER_COLS].mean()
    table.insert(0, "size", g.size())
    table["IsRepeatedGuest"] = g["IsRepeatedGuest"].mean()
    for col in ["MarketSegment", "CustomerType"]:
        table[f"top_{col}"] = g[col].agg(lambda s: s.value_counts().index[0])
    if names is not None:
        fits = set(names) == set(table.index)  # never show names written for another k
        table.insert(0, "name", [names[c] if fits else "unnamed" for c in table.index])
    return table


def plot_pca(ax, X, labels, seed, title, names=None) -> None:
    """5,000 random bookings on the first 2 PCA components (PCA is only for drawing)."""
    sample = pd.Series(range(len(X))).sample(5000, random_state=seed).to_numpy()
    pca = PCA(n_components=2, random_state=seed)
    pts = pca.fit_transform(X)[sample]
    colors = plt.get_cmap("tab10")
    for c in sorted(set(labels)):
        mine = labels[sample] == c
        label = f"{c}: {names[c]}" if names and c in names else str(c)
        ax.scatter(pts[mine, 0], pts[mine, 1], s=4, color=colors(c), label=label)
    var = pca.explained_variance_ratio_
    ax.set(title=f"{title} on first 2 PCA components",
           xlabel=f"PC1 ({var[0]:.0%} of variance)", ylabel=f"PC2 ({var[1]:.0%} of variance)")
    ax.legend(fontsize=7, markerscale=3)


def save_figure(cfg, fig, name) -> None:
    out = ROOT / cfg["outputs"]["figures"] / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


def _plot(cfg, X, labels, scores, k, seed, title, filename, names=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ks = scores["n_clusters"]
    axes[0].plot(ks, scores["inertia"], marker="o")
    axes[0].set(title="Elbow: inertia vs k", xlabel="k", ylabel="inertia")
    axes[1].plot(ks, scores["silhouette"], marker="o", label="silhouette (higher better)")
    axes[1].plot(ks, scores["davies_bouldin"], marker="s", label="Davies-Bouldin (lower better)")
    axes[1].set(title="Internal scores vs k", xlabel="k")
    for ax in axes[:2]:
        ax.axvline(k, color="gray", linestyle="--", label=f"k = {k}")
        ax.legend()
    plot_pca(axes[2], X, labels, seed, title, names)
    save_figure(cfg, fig, filename)
