"""ADR regression models.

    python main.py train --task regression [--model NAME]   # baseline: default settings
    python main.py tune --task regression [--model NAME]    # tuned: RandomizedSearchCV

Each model is a full Pipeline (preprocessing + model), so the imputer, scaler
and encoder are fitted on training rows only. Scores come from cross-validation
on the train split and from the validation split. The test split is NOT touched
here: it is used once, at the end, by src/regression/evaluate.py.
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor  # Added for KNN regression
from sklearn.tree import DecisionTreeRegressor  # Added for Decision Tree regression
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.evaluation.results import save_results
from src.features import regression as feats
from src.preprocessing.common import build_preprocessor
from src.tuning.search import tune_model

# Every model here is trained with its default settings by `train` (the baseline).
# The dummy model always predicts the training mean: any real model must beat it.
MODELS = {
    "dummy_mean": DummyRegressor(strategy="mean"),
    "linear_regression": LinearRegression(),
    # --- Omar: knn, decision_tree ---
    # Baseline KNN: uses default k=5 neighbors as the benchmark to beat during tuning.
    "knn": KNeighborsRegressor(n_neighbors=5),
    # Baseline Decision Tree: random_state=42 ensures reproducible splits across runs.
    "decision_tree": DecisionTreeRegressor(random_state=42),
    # --- Ziad: random_forest, xgboost ---
    "random_forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    # n_jobs=1: the search already runs several fits at the same time
    "xgboost": XGBRegressor(random_state=42, n_jobs=1),
}

# Settings tried by `tune`. Names start with "model__" (the pipeline's model step).
# The dummy and Linear Regression have nothing to tune, so they are not listed.
SEARCH_SPACES = {
    # --- Omar: knn, decision_tree ---
    "knn": {
        # Number of nearest neighbors to average for the prediction
        "model__n_neighbors": [3, 5, 10, 15, 25, 50],
        # "uniform": all neighbors weighted equally; "distance": closer neighbors weigh more
        "model__weights": ["uniform", "distance"],
        # Distance metric: p=1 is Manhattan distance, p=2 is Euclidean distance
        "model__p": [1, 2],
    },
    "decision_tree": {
        # Maximum tree depth (None lets the tree expand until leaves are pure or hit min_samples)
        "model__max_depth": [5, 10, 15, 20, None],
        # Minimum samples required at a leaf node (higher values prevent overfitting)
        "model__min_samples_leaf": [1, 5, 10, 20, 50],
        # Minimum samples required to split an internal node
        "model__min_samples_split": [2, 10, 50],
    },
    # --- Ziad: random_forest, xgboost ---
    "random_forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [10, 20, 30, None],
        "model__min_samples_leaf": [1, 2, 5],
        "model__max_features": ["sqrt", 0.5, 1.0],
    },
    "xgboost": {
        "model__n_estimators": [200, 400, 800],
        "model__max_depth": [3, 5, 7, 9],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
    },
}

CV_SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
TUNE_SCORING = "neg_root_mean_squared_error"  # tuning keeps the settings with the lowest RMSE
RESULTS_TABLE = "regression_results.csv"


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(feats.NUM_COLS, feats.CAT_COLS)), ("model", model)])


def scores(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred)}


def load_train_val(cfg: dict):
    """X and y of the train and validation splits. The test split stays untouched."""
    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])
    # prepare() drops the ADR entry error, so keep only split rows that still exist.
    X_tr, y_tr = feats.get_xy(df[df.index.isin(split["train"])])
    X_va, y_va = feats.get_xy(df[df.index.isin(split["val"])])
    print(f"Train rows: {len(X_tr)}   validation rows: {len(X_va)}   features: {X_tr.shape[1]}")
    return X_tr, y_tr, X_va, y_va


def save_model(pipe, name: str, config: str) -> None:
    art = ROOT / "artifacts" / f"regression_{name}_{config}.joblib"
    art.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, art)


def save_table(cfg: dict, rows: list[dict]) -> None:
    out = ROOT / cfg["outputs"]["tables"] / RESULTS_TABLE
    table = save_results(rows, out)
    cols = ["model", "config", "cv_RMSE_mean", "val_MAE", "val_RMSE", "val_R2", "fit_seconds"]
    print(table[cols].round(3).to_string(index=False))
    print(f"Saved {out}")


def run(cfg: dict, model: str = "all") -> None:
    """Baseline: every model in MODELS with its default settings."""
    X_tr, y_tr, X_va, y_va = load_train_val(cfg)
    names = list(MODELS) if model == "all" else [model]
    cv = KFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    rows = []
    for name in names:
        pipe = make_pipeline(MODELS[name])
        cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=CV_SCORING)
        start = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_seconds = time.perf_counter() - start

        row = {"model": name, "config": "baseline", "features": "original"}
        for k in CV_SCORING:
            sign = 1 if k == "R2" else -1
            row[f"cv_{k}_mean"] = sign * cv_res[f"test_{k}"].mean()
            row[f"cv_{k}_std"] = cv_res[f"test_{k}"].std()
        row.update({f"val_{k}": v for k, v in scores(y_va, pipe.predict(X_va)).items()})
        row["fit_seconds"] = fit_seconds
        row["best_params"] = ""
        rows.append(row)

        save_model(pipe, name, "baseline")
        if name == "linear_regression":
            _plot_predictions(cfg, y_va, pipe.predict(X_va))
    save_table(cfg, rows)


def tune(cfg: dict, model: str = "all") -> None:
    """Tuned: RandomizedSearchCV over SEARCH_SPACES, with 3-fold CV on the train split only."""
    names = list(SEARCH_SPACES) if model == "all" else [model]
    missing = [name for name in names if name not in SEARCH_SPACES]
    if not names or missing:
        print(f"No search space for {missing or 'any model'} yet: add it to SEARCH_SPACES in src/regression/train.py")
        return
    X_tr, y_tr, X_va, y_va = load_train_val(cfg)
    cv = KFold(n_splits=3, shuffle=True, random_state=cfg["seed"])
    rows = []
    for name in names:
        print(f"Tuning {name} ...")
        pipe, best_params, best_cv, seconds = tune_model(
            make_pipeline(MODELS[name]), SEARCH_SPACES[name], X_tr, y_tr,
            cv=cv, scoring=TUNE_SCORING, seed=cfg["seed"])
        print(f"  best settings: {best_params}")

        row = {"model": name, "config": "tuned", "features": "original", "cv_RMSE_mean": -best_cv}
        row.update({f"val_{k}": v for k, v in scores(y_va, pipe.predict(X_va)).items()})
        row["fit_seconds"] = seconds  # for tuned models: the whole search, all tries
        row["best_params"] = str(best_params)
        rows.append(row)
        save_model(pipe, name, "tuned")
    save_table(cfg, rows)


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
