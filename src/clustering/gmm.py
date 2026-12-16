"""Gaussian Mixture: baseline and optimized (python main.py cluster --algorithm gmm).

Baseline:  8 components (same as the K-Means baseline), other settings default.
Optimized: a grid search over GRID, scored with BIC (lower is better) and
Silhouette. choose_components() holds the rule that picks the winner.

Why the search also fixes STABLE: our features hold many repeated whole numbers
(90% of bookings have 0 kids, 71% have 2 adults). With the default settings a
component can shrink onto one such value until its variance is almost 0, and BIC
then rewards that collapse instead of a good grouping.
No target column is used anywhere, neither as a feature nor to choose settings.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid

from src.config import ROOT
from src.data.load import load_clean
from src.clustering import features as feats
from src.clustering.kmeans import evaluate, plot_pca, profile, save_figure, save_model

GRID = {"n_components": list(range(2, 11)), "covariance_type": ["full", "diag", "tied", "spherical"]}
# The same for every combination. reg_covar adds 0.1 to each variance (the features have
# variance 1), so no component can collapse onto a single value. n_init=3 keeps the best of 3 starts.
# reg_covar is not part of GRID because BIC would always pick the smallest value (the collapse).
STABLE = {"reg_covar": 0.1, "n_init": 3}
FLAT_SHARE = 0.9  # the BIC curve counts as flat once it has made 90% of its total drop

# Short name of each optimized cluster, written after reading gmm_profile.csv.
# If the features, the grid or the seed change, read the new profile table and rename.
CLUSTER_NAMES = {
    0: "Solo travelers",
    1: "Weekend-only stays",
    2: "Groups of three adults",
    3: "Weekday-only couples",
    4: "Couples with children",
    5: "Unusual bookings (very long or very cheap)",
    6: "Couples staying over a weekend",
    7: "Children without exactly two adults",
}


def choose_components(search: pd.DataFrame) -> pd.Series:
    """The rule, fixed before the search was run. Returns the winning row.

    1. Keep the covariance type that reaches the lowest BIC.
    2. If its lowest BIC is inside the grid, take that number of components.
    3. If it is at the edge (BIC is still falling), keep the component counts
       where the curve is already flat and take the highest silhouette of those.
    """
    best = search.loc[search["bic"].idxmin()]
    if best["n_components"] < search["n_components"].max():
        return best
    curve = search[search["covariance_type"] == best["covariance_type"]]
    first = curve.loc[curve["n_components"].idxmin(), "bic"]
    flat = curve[first - curve["bic"] >= FLAT_SHARE * (first - best["bic"])]
    return flat.loc[flat["silhouette"].idxmax()]


def fit_and_score(X, seed, **params):
    """One fit: the model, its cluster labels and its row of scores."""
    start = time.perf_counter()
    gm = GaussianMixture(random_state=seed, **params).fit(X)
    seconds = time.perf_counter() - start
    labels = gm.predict(X)  # the most likely component of each booking
    return gm, labels, {"bic": gm.bic(X), **evaluate(X, labels, seed), "fit_seconds": seconds,
                        "converged": gm.converged_}


def run(cfg: dict) -> pd.DataFrame:
    seed = cfg["seed"]
    df = feats.prepare(load_clean(cfg))
    transformer = feats.build_transformer()
    X = transformer.fit_transform(df[feats.CLUSTER_COLS])
    tables = ROOT / cfg["outputs"]["tables"]
    tables.mkdir(parents=True, exist_ok=True)
    print(f"Rows: {len(df)}   clustering features: {feats.CLUSTER_COLS}")

    search = pd.DataFrame([{**params, **fit_and_score(X, seed, **STABLE, **params)[2]} for params in ParameterGrid(GRID)])
    search = search.sort_values(["covariance_type", "n_components"])
    search.to_csv(tables / "gmm_search.csv", index=False)
    print(search.round(4).to_string(index=False))
    print(f"Grid search: {len(search)} fits, {search['fit_seconds'].sum():.1f} s of fitting")

    # Baseline: all defaults except the number of components
    base, _, base_scores = fit_and_score(X, seed, n_components=8)
    save_model(transformer, "gmm", base, "baseline")

    # Optimized: the winner of the rule in choose_components()
    chosen = choose_components(search)
    params = {"n_components": int(chosen["n_components"]), "covariance_type": chosen["covariance_type"], **STABLE}
    final, labels, final_scores = fit_and_score(X, seed, **params)
    save_model(transformer, "gmm", final, "optimized")

    results = pd.DataFrame([
        {"algorithm": "gmm", "config": "baseline", "params": "defaults (n_components=8, full)", "k": 8, **base_scores},
        {"algorithm": "gmm", "config": "optimized", "params": str(params), "k": params["n_components"], **final_scores},
    ])
    results.to_csv(tables / "gmm_results.csv", index=False)
    print(results.round(3).to_string(index=False))

    final_profile = profile(df, labels, CLUSTER_NAMES)
    final_profile.to_csv(tables / "gmm_profile.csv")
    print(final_profile.round(2).to_string())

    _plot_bic(cfg, search, params)
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_pca(ax, X, labels, seed, f"Optimized GMM ({params['n_components']} components, "
             f"{params['covariance_type']})", CLUSTER_NAMES)
    save_figure(cfg, fig, "gmm_optimized.png")
    return results


def _plot_bic(cfg, search, params):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for cov, curve in search.groupby("covariance_type"):
        axes[0].plot(curve["n_components"], curve["bic"], marker="o", label=cov)
        axes[1].plot(curve["n_components"], curve["silhouette"], marker="o", label=cov)
    axes[0].set(title="BIC vs components (lower is better)", xlabel="n_components", ylabel="BIC")
    axes[1].set(title="Silhouette vs components (higher is better)", xlabel="n_components", ylabel="silhouette")
    for ax in axes:
        ax.axvline(params["n_components"], color="gray", linestyle="--",
                   label=f"chosen: {params['n_components']}, {params['covariance_type']}")
        ax.legend()
    save_figure(cfg, fig, "gmm_bic.png")
