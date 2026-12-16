import pandas as pd
from sklearn.datasets import make_regression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.evaluation.results import save_results
from src.tuning.search import tune_model


def test_tune_model_returns_one_of_the_tried_settings():
    X, y = make_regression(n_samples=60, n_features=3, random_state=0)
    pipe = Pipeline([("model", KNeighborsRegressor())])
    best, params, score, seconds = tune_model(pipe, {"model__n_neighbors": [1, 3, 5]}, X, y,
                                              cv=3, scoring="neg_root_mean_squared_error", seed=42)
    assert params["model__n_neighbors"] in (1, 3, 5)
    assert best.predict(X).shape == (60,)
    assert seconds >= 0


def test_save_results_replaces_old_rows(tmp_path):
    path = tmp_path / "results.csv"
    save_results([{"model": "knn", "config": "baseline", "features": "original", "val_RMSE": 30.0}], path)
    save_results([{"model": "knn", "config": "tuned", "features": "original", "val_RMSE": 25.0}], path)
    table = save_results([{"model": "knn", "config": "baseline", "features": "original", "val_RMSE": 28.0}], path)
    assert len(table) == 2
    assert table.loc[table["config"] == "baseline", "val_RMSE"].item() == 28.0
    assert len(pd.read_csv(path)) == 2
