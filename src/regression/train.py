"""ADR regression baseline (python main.py train --task regression).

Milestone 1: untuned models only. Each model is a full Pipeline (preprocessing
+ model), so the imputer, scaler and encoder are fitted on training rows only.
Reports 5-fold CV on the train split and scores on the validation split.
The test split is NOT touched here.
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.features import regression as feats
from src.preprocessing.common import build_preprocessor

# The dummy model always predicts the training mean: any real model must beat it.
MODELS = {
    "dummy_mean": lambda seed: DummyRegressor(strategy="mean"),
    "linear_regression": lambda seed: LinearRegression(),
}
CV_SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(feats.NUM_COLS, feats.CAT_COLS)), ("model", model)])


def scores(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred)}


def run(cfg: dict, model: str = "all") -> pd.DataFrame:
    seed = cfg["seed"]
    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])
    # prepare() drops the ADR entry error, so keep only split rows that still exist.
    X_tr, y_tr = feats.get_xy(df[df.index.isin(split["train"])])
    X_va, y_va = feats.get_xy(df[df.index.isin(split["val"])])
    print(f"Train rows: {len(X_tr)}   validation rows: {len(X_va)}   features: {X_tr.shape[1]}")

    names = list(MODELS) if model == "all" else [model]
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for name in names:
        pipe = make_pipeline(MODELS[name](seed))
        cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=CV_SCORING)
        start = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_seconds = time.perf_counter() - start
        val = scores(y_va, pipe.predict(X_va))

        row = {"model": name, "config": "baseline (untuned)"}
        for k in CV_SCORING:
            sign = 1 if k == "R2" else -1
            row[f"cv_{k}_mean"] = sign * cv_res[f"test_{k}"].mean()
            row[f"cv_{k}_std"] = cv_res[f"test_{k}"].std()
        row.update({f"val_{k}": v for k, v in val.items()})
        row["fit_seconds"] = fit_seconds
        rows.append(row)

        art = ROOT / "artifacts" / f"regression_{name}_baseline.joblib"
        art.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, art)
        if name == "linear_regression":
            _plot_predictions(cfg, y_va, pipe.predict(X_va))

    table = pd.DataFrame(rows)
    out = ROOT / cfg["outputs"]["tables"] / "regression_baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table[["model", "cv_MAE_mean", "cv_RMSE_mean", "cv_R2_mean", "val_MAE", "val_RMSE", "val_R2"]]
          .round(3).to_string(index=False))
    print(f"Saved {out}")
    return table


def _plot_predictions(cfg, y_true, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_true, y_pred, s=4, alpha=0.3)
    lim = [0, max(y_true.max(), y_pred.max())]
    axes[0].plot(lim, lim, color="red", linewidth=1)
    axes[0].set(title="Linear Regression: predicted vs actual ADR (validation)",
                xlabel="actual ADR", ylabel="predicted ADR")
    axes[1].hist(y_true - y_pred, bins=80)
    axes[1].set(title="Residuals (actual - predicted)", xlabel="ADR error")
    out = ROOT / cfg["outputs"]["figures"] / "regression_linear_baseline_validation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")
