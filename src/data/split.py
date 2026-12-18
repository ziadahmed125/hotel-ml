"""ONE shared train/val/test split for the whole team.

Saved as original H2.csv row numbers. Every pair loads this file instead of
splitting on its own, so the test set is identical for all tasks and nobody
touches the test part until the final evaluation.
"""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT


def make_split(df: pd.DataFrame, cfg: dict) -> dict:
    s, seed = cfg["split"], cfg["seed"]
    y = df[s["stratify_on"]]
    train_val, test = train_test_split(df.index, test_size=s["test_size"], stratify=y, random_state=seed)
    rel_val = s["val_size"] / (1 - s["test_size"])  # val_size is a share of all rows; this turns it into a share of what is left after the test cut
    train, val = train_test_split(train_val, test_size=rel_val, stratify=y.loc[train_val], random_state=seed)
    return {"train": sorted(map(int, train)), "val": sorted(map(int, val)), "test": sorted(map(int, test))}


def save_split(split: dict, path: str) -> None:
    with open(ROOT / path, "w", encoding="utf-8") as f:
        json.dump(split, f)


def load_split(path: str) -> dict:
    with open(ROOT / path, encoding="utf-8") as f:
        return json.load(f)


def get_part(df: pd.DataFrame, split: dict, part: str) -> pd.DataFrame:
    """df.loc rows for 'train' or 'val'. Use 'test' only for final evaluation."""
    return df.loc[split[part]]
