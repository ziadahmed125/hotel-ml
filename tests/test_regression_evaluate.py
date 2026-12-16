import pandas as pd

from src.regression.evaluate import pick_final


def test_pick_final_takes_lowest_validation_rmse_among_tuned_models():
    results = pd.DataFrame([
        {"model": "linear_regression", "config": "baseline", "features": "original", "val_RMSE": 10.0},
        {"model": "random_forest", "config": "tuned", "features": "original", "val_RMSE": 18.0},
        {"model": "xgboost", "config": "tuned", "features": "original", "val_RMSE": 16.0},
        {"model": "knn", "config": "tuned", "features": "original", "val_RMSE": 21.0},
    ])
    assert pick_final(results)["model"] == "xgboost"
