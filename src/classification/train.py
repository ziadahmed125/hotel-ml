"""IsCanceled classification baseline (python main.py train --task classification).

Milestone 1: untuned models only. Each model is a full Pipeline (preprocessing
+ model), so the imputer, scaler and encoder are fitted on training rows only.
Reports stratified 5-fold CV on the train split and scores on the validation
split. The test split is NOT touched here.
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.features import classification as feats
from src.preprocessing.common import build_preprocessor

# The dummy model always predicts "not canceled": accuracy alone would look fine, F1 shows it is useless.
MODELS = {
    "dummy_majority": DummyClassifier(strategy="most_frequent"),
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
}
# zero_division=0: the dummy model never predicts "canceled", so its precision is 0, not an error.
CV_SCORING = {"accuracy": "accuracy", "precision": make_scorer(precision_score, zero_division=0),
              "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(feats.NUM_COLS, feats.CAT_COLS)), ("model", model)])


def scores(y_true, y_pred, y_prob) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "pr_auc": average_precision_score(y_true, y_prob)}


def run(cfg: dict, model: str = "all") -> pd.DataFrame:
    seed = cfg["seed"]
    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])
    X_tr, y_tr = feats.get_xy(df.loc[split["train"]])
    X_va, y_va = feats.get_xy(df.loc[split["val"]])
    print(f"Train rows: {len(X_tr)}   validation rows: {len(X_va)}   "
          f"features: {X_tr.shape[1]}   train cancel rate: {y_tr.mean():.3f}")

    names = list(MODELS) if model == "all" else [model]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for name in names:
        pipe = make_pipeline(MODELS[name])
        cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=CV_SCORING)
        start = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_seconds = time.perf_counter() - start
        y_pred, y_prob = pipe.predict(X_va), pipe.predict_proba(X_va)[:, 1]

        row = {"model": name, "config": "baseline (untuned)"}
        for k in CV_SCORING:
            row[f"cv_{k}_mean"] = cv_res[f"test_{k}"].mean()
        row.update({f"val_{k}": v for k, v in scores(y_va, y_pred, y_prob).items()})
        row["fit_seconds"] = fit_seconds
        rows.append(row)

        art = ROOT / "artifacts" / f"classification_{name}_baseline.joblib"
        art.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, art)
        if name == "logistic_regression":
            _plot_validation(cfg, pipe, X_va, y_va)

    table = pd.DataFrame(rows)
    out = ROOT / cfg["outputs"]["tables"] / "classification_baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table[["model", "cv_f1_mean", "cv_roc_auc_mean", "val_accuracy", "val_precision",
                 "val_recall", "val_f1", "val_roc_auc", "val_pr_auc"]].round(3).to_string(index=False))
    print(f"Saved {out}")
    return table


def _plot_validation(cfg, pipe, X_va, y_va):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay.from_estimator(pipe, X_va, y_va, display_labels=["kept", "canceled"],
                                          cmap="Blues", ax=axes[0], colorbar=False)
    axes[0].set_title("Logistic Regression: confusion matrix (validation)")
    RocCurveDisplay.from_estimator(pipe, X_va, y_va, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[1].set_title("ROC curve (validation)")
    out = ROOT / cfg["outputs"]["figures"] / "classification_logreg_baseline_validation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")
