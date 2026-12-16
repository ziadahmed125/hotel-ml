"""IsCanceled classification models (Shahd).

    python main.py train --task classification [--model NAME]   # baselines, default settings
    python main.py tune  --task classification [--model NAME]   # tuned with tune_model()

Every model is a full Pipeline (preprocessing + model), so the imputer, scaler
and encoder are fitted on training rows only. Every row of the results table
gets the SAME protocol, so the comparison is fair:
    - stratified 5-fold cross-validation on the training rows
    - scores on the validation rows
Tuning (RandomizedSearchCV through tune_model) uses stratified 3-fold CV on the
training rows and F1 as the metric. The test split is NOT touched here: the final
model is chosen and tested once in src/classification/evaluate.py.
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             average_precision_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.features import classification as feats
from src.preprocessing.common import build_preprocessor
from src.evaluation.results import save_results
from src.tuning.search import tune_model

SEED = 42
RESULTS_FILE = "classification_results.csv"


def make_models() -> dict:
    """Baseline models: default settings (only the seed is fixed)."""
    return {
        # Always predicts "not canceled": the minimum bar every real model must beat.
        "dummy_majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "random_forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss"),
    }


MODELS = make_models()   # same names as Milestone 1, in case main.py reads MODELS


# Search spaces (write these in the report). "model__" = the pipeline step called "model".
SEARCH_SPACES = {
    "logistic_regression": {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [10, 20, None],
        "model__min_samples_leaf": [1, 2, 5],
        "model__class_weight": [None, "balanced"],
    },
    "xgboost": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.05, 0.1, 0.2],
        "model__subsample": [0.8, 1.0],
        # 2.3 ~ 70% not canceled / 30% canceled: XGBoost's version of class_weight="balanced"
        "model__scale_pos_weight": [1, 2.3],
    },
}
# Logistic Regression has only 5 x 2 = 10 combinations, so all of them are tried.
N_ITER = {"logistic_regression": 10, "random_forest": 15, "xgboost": 15}

# zero_division=0: the dummy never predicts "canceled", so its precision is 0, not an error.
CV_SCORING = {"accuracy": "accuracy", "precision": make_scorer(precision_score, zero_division=0),
              "recall": "recall", "f1": "f1", "roc_auc": "roc_auc",
              "pr_auc": "average_precision"}


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(feats.NUM_COLS, feats.CAT_COLS)), ("model", model)])


def scores(y_true, y_pred, y_prob) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "pr_auc": average_precision_score(y_true, y_prob)}


def load_train_val(cfg: dict):
    """Training and validation rows only. The test rows are never loaded here."""
    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])
    X_tr, y_tr = feats.get_xy(df.loc[split["train"]])
    X_va, y_va = feats.get_xy(df.loc[split["val"]])
    return X_tr, y_tr, X_va, y_va


def run(cfg: dict, model: str = "all", tune: bool = False) -> pd.DataFrame:
    """train command: baselines. tune command: tune=True (or call tune() below)."""
    X_tr, y_tr, X_va, y_va = load_train_val(cfg)
    print(f"Train rows: {len(X_tr)}   validation rows: {len(X_va)}   "
          f"features: {X_tr.shape[1]}   train cancel rate: {y_tr.mean():.3f}")
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = make_models()

    if tune:
        names = list(SEARCH_SPACES) if model == "all" else [model]
    else:
        names = list(models) if model == "all" else [model]
    for name in names:
        if name not in models or (tune and name not in SEARCH_SPACES):
            raise SystemExit(f"Unknown model '{name}'. Choose from: {', '.join(SEARCH_SPACES)} or all")

    rows = []
    for name in names:
        pipe = make_pipeline(clone(models[name]))
        if tune:
            rows.append(_tune_one(cfg, name, pipe, X_tr, y_tr, X_va, y_va, cv5))
        else:
            rows.append(_evaluate(cfg, name, "baseline", pipe, X_tr, y_tr, X_va, y_va, cv5))
            if name == "logistic_regression":
                # Recall fix, step 1: the same baseline with class_weight="balanced",
                # so the report can show recall before and after.
                balanced = make_pipeline(LogisticRegression(max_iter=1000, random_state=SEED,
                                                            class_weight="balanced"))
                rows.append(_evaluate(cfg, name, "baseline_balanced", balanced,
                                      X_tr, y_tr, X_va, y_va, cv5))

    table = _save_rows(cfg, rows)
    _plot_comparison(cfg, table)
    return table


def tune(cfg: dict, model: str = "all") -> pd.DataFrame:
    return run(cfg, model, tune=True)


def _tune_one(cfg, name, pipe, X_tr, y_tr, X_va, y_va, cv5) -> dict:
    print(f"\nTuning {name} ({N_ITER[name]} settings x 3 folds, scoring = F1) ...")
    cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    # Omar's shared helper (src/tuning/search.py): RandomizedSearchCV on the training rows only.
    best_pipe, best_params, best_cv_f1, search_seconds = tune_model(
        pipe, SEARCH_SPACES[name], X_tr, y_tr,
        cv=cv3, scoring="f1", seed=SEED, n_iter=N_ITER[name])
    print(f"  best settings: {best_params}   CV F1 (3-fold): {best_cv_f1:.3f}   "
          f"search time: {search_seconds:.0f} s")

    # Same protocol as the baselines: 5-fold CV + validation, with the best settings.
    tuned = make_pipeline(clone(make_models()[name])).set_params(**best_params)
    row = _evaluate(cfg, name, "tuned", tuned, X_tr, y_tr, X_va, y_va, cv5)
    row["search_cv_f1"] = best_cv_f1
    row["search_seconds"] = search_seconds
    row["best_params"] = json.dumps({k.replace("model__", ""): v for k, v in best_params.items()})
    return row


def _evaluate(cfg, name, config, pipe, X_tr, y_tr, X_va, y_va, cv5) -> dict:
    cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv5, scoring=CV_SCORING, n_jobs=-1)
    start = time.perf_counter()
    pipe.fit(X_tr, y_tr)                      # training rows only
    fit_seconds = time.perf_counter() - start
    y_pred, y_prob = pipe.predict(X_va), pipe.predict_proba(X_va)[:, 1]

    row = {"model": name, "config": config, "features": "original"}
    for k in CV_SCORING:
        row[f"cv_{k}_mean"] = cv_res[f"test_{k}"].mean()
    row["cv_f1_std"] = cv_res["test_f1"].std()
    row.update({f"val_{k}": v for k, v in scores(y_va, y_pred, y_prob).items()})
    row["fit_seconds"] = fit_seconds
    row["best_params"] = ""
    print(f"  {name:20s} {config:18s} val F1 {row['val_f1']:.3f}  recall {row['val_recall']:.3f}  "
          f"precision {row['val_precision']:.3f}  ROC-AUC {row['val_roc_auc']:.3f}")

    art = ROOT / "artifacts" / f"classification_{name}_{config}.joblib"
    art.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, art)
    if name != "dummy_majority" and config != "baseline_balanced":
        _plot_validation(cfg, pipe, X_va, y_va, name, config)
    return row


def _save_rows(cfg, rows) -> pd.DataFrame:
    """Add/replace rows in outputs/tables/classification_results.csv with Omar's shared helper
    (other rows, e.g. Logy's PCA/LDA rows, are kept)."""
    out = ROOT / cfg["outputs"]["tables"] / RESULTS_FILE
    new = save_results(rows, out)
    view = new[new["features"] == "original"]
    order = {"baseline": 0, "baseline_balanced": 1, "tuned": 2}
    view = view.sort_values(["model", "config"], key=lambda s: s.map(order) if s.name == "config" else s)
    cols = ["model", "config", "cv_f1_mean", "val_accuracy", "val_precision",
            "val_recall", "val_f1", "val_roc_auc", "val_pr_auc", "fit_seconds"]
    print("\n" + view[cols].round(3).to_string(index=False))
    print(f"Saved {out}")
    return view


def _plot_validation(cfg, pipe, X_va, y_va, name, config):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay.from_estimator(pipe, X_va, y_va, display_labels=["kept", "canceled"],
                                          cmap="Blues", ax=axes[0], colorbar=False)
    axes[0].set_title(f"{name} ({config}): confusion matrix (validation)")
    RocCurveDisplay.from_estimator(pipe, X_va, y_va, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[1].set_title("ROC curve (validation)")
    out = ROOT / cfg["outputs"]["figures"] / f"classification_{name}_{config}_validation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _plot_comparison(cfg, table: pd.DataFrame):
    """Validation F1 and recall for every model and setting: the baseline-vs-tuned figure."""
    t = table[table["model"] != "dummy_majority"]
    if t.empty:
        return
    labels = [f"{m}\n{c}" for m, c in zip(t["model"], t["config"])]
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(t)), 4.5))
    for i, metric in enumerate(["val_precision", "val_recall", "val_f1"]):
        ax.bar(x + (i - 1) * 0.27, t[metric], width=0.27, label=metric.replace("val_", ""))
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("validation score")
    ax.set_title("IsCanceled: baseline vs tuned (validation rows)")
    ax.legend()
    out = ROOT / cfg["outputs"]["figures"] / "classification_baseline_vs_tuned.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")
