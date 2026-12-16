"""Final ADR model (python main.py evaluate --task regression).

Rule: the tuned model with the lowest validation RMSE in regression_results.csv.
The chosen model is scored once on the test split, the only place the test
rows are used, and saved for the app as artifacts/regression_final.joblib.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.features import regression as feats
from src.regression.train import RESULTS_TABLE, scores


def pick_final(results: pd.DataFrame) -> pd.Series:
    """The tuned model (original features) with the lowest validation RMSE."""
    tuned = results[(results["config"] == "tuned") & (results["features"] == "original")]
    return tuned.sort_values("val_RMSE").iloc[0]


def run(cfg: dict) -> None:
    tables = ROOT / cfg["outputs"]["tables"]
    results = pd.read_csv(tables / RESULTS_TABLE)
    if not (results["config"] == "tuned").any():
        print("No tuned models yet: run python main.py tune --task regression")
        return

    best = pick_final(results)
    name = best["model"]
    print(f"Final model: {name}   validation RMSE {best['val_RMSE']:.2f}   settings: {best['best_params']}")

    model_file = ROOT / "artifacts" / f"regression_{name}_tuned.joblib"
    if not model_file.exists():
        print(f"{model_file.name} not found: run python main.py tune --task regression --model {name}")
        return
    pipe = joblib.load(model_file)

    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])
    X_te, y_te = feats.get_xy(df[df.index.isin(split["test"])])
    y_pred = pipe.predict(X_te)
    test_scores = {k: float(v) for k, v in scores(y_te, y_pred).items()}

    row = {"model": name, "config": "tuned", "best_params": best["best_params"],
           "val_RMSE": best["val_RMSE"], "test_rows": len(X_te),
           **{f"test_{k}": v for k, v in test_scores.items()}}
    pd.DataFrame([row]).to_csv(tables / "regression_test.csv", index=False)
    print(pd.DataFrame([row]).drop(columns="best_params").round(3).to_string(index=False))

    final = {"model": pipe, "name": name, "test_scores": test_scores}
    joblib.dump(final, ROOT / "artifacts" / "regression_final.joblib")
    print("Saved artifacts/regression_final.joblib and outputs/tables/regression_test.csv")

    _plot_test(cfg, name, y_te, y_pred)


def _plot_test(cfg, name, y_true, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_true, y_pred, s=4, alpha=0.3)
    lim = [0, max(y_true.max(), y_pred.max())]
    axes[0].plot(lim, lim, color="red", linewidth=1)
    axes[0].set(title=f"Final model ({name}): predicted vs actual ADR (test)",
                xlabel="actual ADR", ylabel="predicted ADR")
    axes[1].hist(y_true - y_pred, bins=80)
    axes[1].set(title="Residuals (actual - predicted)", xlabel="ADR error")
    out = ROOT / cfg["outputs"]["figures"] / "regression_final_test.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")
