"""One results table per task, shared by train, tune, PCA/LDA and the app.

Each row is one model in one setting (baseline / tuned) on one feature set
(original / pca / lda). Running a command again replaces its old rows, so the
table never has duplicates.
"""
import pandas as pd

KEY = ["model", "config", "features"]


def save_results(rows: list[dict], path) -> pd.DataFrame | None:
    if not rows:
        return None
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        same = old[KEY].apply(tuple, axis=1).isin(set(new[KEY].apply(tuple, axis=1)))
        new = pd.concat([old[~same], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new
