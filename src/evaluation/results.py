"""Saves the scores of the models in one table per task.

If a model is run again, its old row is replaced, so no row appears twice.
"""
import pandas as pd

# These three columns together are the name of a row.
KEY = ["model", "config", "features"]


def save_results(rows: list[dict], path) -> pd.DataFrame | None:
    if not rows:
        return None
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        # same = True for the old rows that have the same name as one of the new rows
        same = old[KEY].apply(tuple, axis=1).isin(set(new[KEY].apply(tuple, axis=1)))
        new = pd.concat([old[~same], new], ignore_index=True)  # ~ means not: drop them, add the new ones
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new
