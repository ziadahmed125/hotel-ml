"""Final IsCanceled model (python main.py evaluate --task classification).

Run this ONCE, after all tuning is finished:
  1. Pick the final model: the TUNED model with the best validation F1
     (read from outputs/tables/classification_results.csv).
  2. Pick the probability threshold with the best F1 on the VALIDATION rows
     (0.5 is not best for unbalanced classes: only 30% of bookings cancel).
  3. Score the model once on the TEST rows, with that threshold.
  4. Save artifacts/classification_final.joblib for the app, the test table and figure.
The test rows are used only in step 3, so the test score stays an honest estimate.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix, f1_score

from src.classification.train import RESULTS_FILE, scores
from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.features import classification as feats

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def run(cfg: dict, *_args, **_kwargs) -> dict:
    # 1. Model-selection rule: tuned model with the highest validation F1.
    results = pd.read_csv(ROOT / cfg["outputs"]["tables"] / RESULTS_FILE, keep_default_na=False)
    tuned = results[results["config"] == "tuned"]
    if tuned.empty:
        raise SystemExit("No tuned models yet. Run: python main.py tune --task classification --model all")
    best = tuned.sort_values("val_f1", ascending=False).iloc[0]
    name = best["model"]
    pipe = joblib.load(ROOT / "artifacts" / f"classification_{name}_tuned.joblib")
    print("Validation F1 of the tuned models:")
    print(tuned[["model", "val_f1", "val_recall", "val_roc_auc"]].round(3).to_string(index=False))
    print(f"Final model (best validation F1): {name}  {best['best_params']}")

    df = feats.prepare(load_clean(cfg))
    split = load_split(cfg["data"]["split_path"])

    # 2. Threshold chosen on the validation rows only.
    X_va, y_va = feats.get_xy(df.loc[split["val"]])
    prob_va = pipe.predict_proba(X_va)[:, 1]
    f1s = [f1_score(y_va, (prob_va >= t).astype(int)) for t in THRESHOLDS]
    threshold = float(THRESHOLDS[int(np.argmax(f1s))])
    val_05 = scores(y_va, (prob_va >= 0.5).astype(int), prob_va)
    val_best = scores(y_va, (prob_va >= threshold).astype(int), prob_va)
    print(f"Threshold 0.50 -> validation F1 {val_05['f1']:.3f}, recall {val_05['recall']:.3f}")
    print(f"Threshold {threshold:.2f} -> validation F1 {val_best['f1']:.3f}, recall {val_best['recall']:.3f}")

    # 3. Test rows: used once, here.
    X_te, y_te = feats.get_xy(df.loc[split["test"]])
    prob_te = pipe.predict_proba(X_te)[:, 1]
    pred_te = (prob_te >= threshold).astype(int)
    test_scores = scores(y_te, pred_te, prob_te)
    tn, fp, fn, tp = confusion_matrix(y_te, pred_te).ravel()

    test_row = {"model": name, "threshold": threshold, **test_scores,
                "tn": tn, "fp": fp, "fn": fn, "tp": tp, "test_rows": len(y_te)}
    out = ROOT / cfg["outputs"]["tables"] / "classification_test.csv"
    pd.DataFrame([test_row]).to_csv(out, index=False)
    print("\nTEST results (final model, run once):")
    print(pd.DataFrame([test_row]).round(3).to_string(index=False))
    print(f"Saved {out}")

    _plot(cfg, name, threshold, y_va, prob_va, y_te, pred_te, prob_te)

    # 4. The file the app loads.
    final = {"model": pipe, "name": name, "threshold": threshold,
             "test_scores": test_scores, "val_scores": val_best,
             "best_params": best["best_params"]}
    art = ROOT / "artifacts" / "classification_final.joblib"
    joblib.dump(final, art)
    print(f"Saved {art}")
    return final


def _plot(cfg, name, threshold, y_va, prob_va, y_te, pred_te, prob_te):
    from sklearn.metrics import precision_score, recall_score
    prec = [precision_score(y_va, (prob_va >= t).astype(int), zero_division=0) for t in THRESHOLDS]
    rec = [recall_score(y_va, (prob_va >= t).astype(int)) for t in THRESHOLDS]
    f1 = [f1_score(y_va, (prob_va >= t).astype(int)) for t in THRESHOLDS]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(THRESHOLDS, prec, label="precision")
    axes[0].plot(THRESHOLDS, rec, label="recall")
    axes[0].plot(THRESHOLDS, f1, label="F1")
    axes[0].axvline(threshold, color="grey", linestyle="--", label=f"chosen {threshold:.2f}")
    axes[0].set_xlabel("probability threshold")
    axes[0].set_title("Choosing the threshold (validation rows)")
    axes[0].legend()
    ConfusionMatrixDisplay.from_predictions(y_te, pred_te, display_labels=["kept", "canceled"],
                                            cmap="Blues", ax=axes[1], colorbar=False)
    axes[1].set_title(f"{name}: confusion matrix (TEST)")
    RocCurveDisplay.from_predictions(y_te, prob_te, ax=axes[2], name=name)
    axes[2].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[2].set_title("ROC curve (TEST)")
    out = ROOT / cfg["outputs"]["figures"] / "classification_final_test.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")
