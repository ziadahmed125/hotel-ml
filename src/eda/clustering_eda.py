"""EDA for the clustering features (python main.py eda --task clustering)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ROOT
from src.data.load import load_clean
from src.clustering import features as feats


def _save(fig, cfg: dict, name: str) -> None:
    out = ROOT / cfg["outputs"]["figures"] / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


def run(cfg: dict) -> None:
    df = feats.prepare(load_clean(cfg))
    X = df[feats.CLUSTER_COLS]

    skew = X.skew().to_frame("skew_raw")
    skew["skew_after_log1p"] = [np.log1p(np.maximum(0, X[c])).skew() for c in X.columns]
    skew["log1p_used"] = [c in feats.LOG_COLS for c in X.columns]

    tables = ROOT / cfg["outputs"]["tables"]
    tables.mkdir(parents=True, exist_ok=True)
    skew.to_csv(tables / "clustering_feature_skew.csv")
    print(f"Rows used for clustering: {len(df)}")
    print(skew.round(2))

    skewed = feats.LOG_COLS + ["ADR"]
    fig, axes = plt.subplots(2, len(skewed), figsize=(14, 6))
    for i, col in enumerate(skewed):
        axes[0, i].hist(X[col], bins=50, color="#4f8a5b")
        axes[0, i].set_title(f"{col} (raw)")
        axes[1, i].hist(np.log1p(np.maximum(0, X[col])), bins=50, color="#4f8a5b")
        axes[1, i].set_title(f"{col} (log1p)")
    _save(fig, cfg, "clustering_feature_distributions.png")

    corr = X.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation of clustering features")
    _save(fig, cfg, "clustering_feature_correlation.png")
