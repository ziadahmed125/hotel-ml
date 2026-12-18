"""Saves the scores of the models in one table per task.

If a model is run again, its old row is replaced, so no row appears twice.
"""
import pandas as pd

# These three columns together are the name of a row,
# for example ("knn", "tuned", "original"). No two rows have the same name.
KEY = ["model", "config", "features"]


def save_results(rows: list[dict], path) -> pd.DataFrame | None:
    """Add new rows to the table. A model that was run again replaces its old row."""
    if not rows:
        return None
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        # Which old rows do we replace? Make the name of every old row and check if it is
        # also in the new rows. same is True or False for each old row.
        same = old[KEY].apply(tuple, axis=1).isin(set(new[KEY].apply(tuple, axis=1)))
        # ~ means "not": keep the old rows that are not replaced, and add the new ones below.
        new = pd.concat([old[~same], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new
