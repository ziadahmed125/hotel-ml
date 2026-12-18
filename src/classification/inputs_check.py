"""Leakage check for two inputs of the cancellation model.

    python -m src.classification.inputs_check

We keep ADR and DaysInWaitingList because they are known when the booking is confirmed.
To be sure, we train the final model with and without them. If one of them gave away
the answer, the score would drop a lot without it.
"""
import json

import pandas as pd
from sklearn.pipeline import Pipeline

from src.classification.train import make_models, scores
from src.config import ROOT, load_config
from src.data.load import load_clean
from src.data.split import load_split
from src.features import classification as feats
from src.preprocessing.common import build_preprocessor

# Name of the test -> columns removed from the inputs.
TESTS = {
    "all inputs": [],
    "without ADR": ["ADR"],
    "without DaysInWaitingList": ["DaysInWaitingList"],
    "without both": ["ADR", "DaysInWaitingList"],
}


def run(cfg: dict) -> pd.DataFrame:
    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])
    X_tr, y_tr = feats.get_xy(df.loc[split["train"]])
    X_va, y_va = feats.get_xy(df.loc[split["val"]])

    # The best XGBoost settings found by the tuning.
    tables = ROOT / cfg["outputs"]["tables"]
    results = pd.read_csv(tables / "classification_results.csv")
    best = results[(results["model"] == "xgboost") & (results["config"] == "tuned")].iloc[0]
    settings = json.loads(best["best_params"])

    rows = []
    for name, removed in TESTS.items():
        # The same model and settings every time: only the input columns change.
        num_cols = [c for c in feats.NUM_COLS if c not in removed]
        model = make_models()["xgboost"].set_params(**settings)
        pipe = Pipeline([("prep", build_preprocessor(num_cols, feats.CAT_COLS)), ("model", model)])
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_va)[:, 1]  # column 1 = the probability of "canceled"
        val = scores(y_va, (prob >= 0.5).astype(int), prob)
        rows.append({"inputs": name, **{f"val_{k}": v for k, v in val.items()}})

    table = pd.DataFrame(rows)
    table.to_csv(tables / "classification_inputs_check.csv", index=False)
    print(table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    run(load_config())
