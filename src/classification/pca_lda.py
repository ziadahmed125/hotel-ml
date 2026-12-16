"""PCA and LDA experiments for IsCanceled (python main.py reduce --task classification).

1. Explained variance: fit the shared preprocessing + PCA on the TRAINING rows,
   plot the cumulative explained variance and keep enough components for 95%.
2. With vs without PCA for two models (Logistic Regression and KNN): the same
   model settings, the only difference is the PCA step.
3. Original vs PCA vs LDA features for Logistic Regression. LDA can give at most
   (number of classes - 1) = 1 component, because IsCanceled has 2 classes.

PCA and LDA sit INSIDE the pipeline (prep -> PCA or LDA -> model), so they are
fitted on training rows only, again inside every CV fold. Models are compared
on the validation rows. The test rows are never loaded here.
Every fitted pipeline (preprocessing + PCA/LDA + model) is saved in artifacts/,
so the fitted PCA and LDA objects can be reused without refitting.
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.features import classification as feats
from src.preprocessing.common import build_preprocessor

SEED = 42
VARIANCE_TO_KEEP = 0.95


def make_models() -> dict:
    """The same settings with and without PCA/LDA.

    Logistic Regression uses the best settings from Shahd's tuning (C=0.1,
    class_weight="balanced"). KNN uses its defaults (5 neighbors).
    """
    return {
        "logistic_regression": lambda: LogisticRegression(C=0.1, class_weight="balanced",
                                                          max_iter=1000, random_state=SEED),
        "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }


def make_prep():
    # PCA and LDA need a normal (dense) table, not a sparse one-hot matrix.
    return build_preprocessor(feats.NUM_COLS, feats.CAT_COLS).set_params(sparse_threshold=0)


def make_pipeline(model, reducer=None) -> Pipeline:
    steps = [("prep", make_prep())]
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("model", model))
    return Pipeline(steps)


def scores(y_true, y_pred, y_prob) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "pr_auc": average_precision_score(y_true, y_prob)}


def run(cfg: dict, *_args, **_kwargs) -> pd.DataFrame:
    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])
    X_tr, y_tr = feats.get_xy(df.loc[split["train"]])
    X_va, y_va = feats.get_xy(df.loc[split["val"]])
    print(f"Train rows: {len(X_tr)}   validation rows: {len(X_va)}")

    # 1. Explained variance, learned from the training rows only.
    n_components, n_inputs = explained_variance(cfg, X_tr)

    # 2 and 3. The comparisons.
    models = make_models()
    experiments = [
        ("logistic_regression", "original", None),
        ("logistic_regression", "pca", PCA(n_components=n_components, random_state=SEED)),
        ("logistic_regression", "lda", LinearDiscriminantAnalysis(n_components=1)),
        ("knn", "original", None),
        ("knn", "pca", PCA(n_components=n_components, random_state=SEED)),
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, features, reducer in experiments:
        pipe = make_pipeline(models[name](), reducer)
        cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["f1", "roc_auc"], n_jobs=-1)
        start = time.perf_counter()
        pipe.fit(X_tr, y_tr)                  # training rows only
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        y_pred, y_prob = pipe.predict(X_va), pipe.predict_proba(X_va)[:, 1]
        predict_seconds = time.perf_counter() - start   # KNN does its real work here
        n_used = {"original": n_inputs, "pca": n_components, "lda": 1}[features]

        row = {"model": name, "config": "baseline", "features": features, "n_features": n_used,
               "cv_f1_mean": cv_res["test_f1"].mean(), "cv_roc_auc_mean": cv_res["test_roc_auc"].mean()}
        row.update({f"val_{k}": v for k, v in scores(y_va, y_pred, y_prob).items()})
        row["fit_seconds"] = fit_seconds
        row["predict_seconds"] = predict_seconds
        rows.append(row)
        print(f"  {name:20s} {features:9s} {n_used:3d} inputs   val F1 {row['val_f1']:.3f}   "
              f"ROC-AUC {row['val_roc_auc']:.3f}   fit {fit_seconds:.1f} s   predict {predict_seconds:.1f} s")
        art = ROOT / "artifacts" / f"classification_{name}_{features}.joblib"
        art.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, art)                # fitted prep + PCA/LDA + model, reusable
        if features == "lda":
            plot_lda(cfg, pipe, X_va, y_va)

    table = pd.DataFrame(rows)
    out = ROOT / cfg["outputs"]["tables"] / "pca_lda_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    cols = ["model", "features", "n_features", "cv_f1_mean", "val_f1", "val_recall",
            "val_precision", "val_roc_auc", "fit_seconds", "predict_seconds"]
    print("\n" + table[cols].round(3).to_string(index=False))
    print(f"Saved {out}")
    return table


def explained_variance(cfg, X_tr) -> tuple[int, int]:
    """Fit prep + PCA (all components) on the training rows and pick the 95% point."""
    Z = make_prep().fit_transform(X_tr)
    pca = PCA(random_state=SEED).fit(Z)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative, VARIANCE_TO_KEEP) + 1)
    n_inputs = Z.shape[1]
    print(f"Inputs after preprocessing: {n_inputs}   components for "
          f"{VARIANCE_TO_KEEP:.0%} of the variance: {n_components}")
    print("  first components explain: " + ", ".join(
        f"PC{i + 1} {r:.1%}" for i, r in enumerate(pca.explained_variance_ratio_[:5])))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(1, len(cumulative) + 1)
    ax.bar(x, pca.explained_variance_ratio_, color="#9bb7d4", label="each component")
    ax.plot(x, cumulative, color="#1f4e79", marker=".", label="cumulative")
    ax.axhline(VARIANCE_TO_KEEP, color="grey", linestyle="--")
    ax.axvline(n_components, color="#c0504d", linestyle="--",
               label=f"{n_components} components = {cumulative[n_components - 1]:.1%}")
    ax.set_xlabel("principal component")
    ax.set_ylabel("share of variance explained")
    ax.set_title(f"PCA on the prepared training inputs ({n_inputs} columns)")
    ax.legend(loc="center right")
    out = ROOT / cfg["outputs"]["figures"] / "pca_explained_variance.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")

    table = pd.DataFrame({"component": x, "explained_variance_ratio": pca.explained_variance_ratio_,
                          "cumulative": cumulative})
    table.to_csv(ROOT / cfg["outputs"]["tables"] / "pca_explained_variance.csv", index=False)
    return n_components, n_inputs


def plot_lda(cfg, pipe, X_va, y_va):
    """The single LDA component on the validation rows, one histogram per class."""
    z = pipe[:-1].transform(X_va).ravel()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(z[y_va.to_numpy() == 0], bins=60, alpha=0.6, density=True, label="kept")
    ax.hist(z[y_va.to_numpy() == 1], bins=60, alpha=0.6, density=True, label="canceled")
    ax.set_xlabel("LDA component 1")
    ax.set_ylabel("density")
    ax.set_title("LDA: the one direction that best separates canceled from kept (validation)")
    ax.legend()
    out = ROOT / cfg["outputs"]["figures"] / "lda_projection.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")
