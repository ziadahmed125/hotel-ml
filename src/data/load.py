"""Loading + STATELESS cleaning only.

Nothing here learns statistics from the data (no means, no encoders), so it is
safe to run before the train/val/test split. Anything that is fitted lives in
src/preprocessing and is fitted on the training split only.
"""
import numpy as np
import pandas as pd

from src.config import ROOT


def load_raw(raw_path: str, expected_shape=(79330, 31)) -> pd.DataFrame:
    df = pd.read_csv(ROOT / raw_path)
    assert tuple(df.shape) == tuple(expected_shape), f"Unexpected shape {df.shape}"
    return df


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    df = df.copy()
    # Several text columns are fixed-width padded in the source ("HB       ").
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    # Agent / Company store missing values as the literal string "NULL".
    df[["Agent", "Company"]] = df[["Agent", "Company"]].replace("NULL", np.nan)
    if drop_duplicates:
        df = df.drop_duplicates()
    # Row index = original row number in H2.csv, kept so splits are traceable.
    return df


def load_clean(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    return clean(load_raw(d["raw_path"], d["expected_shape"]), d["drop_duplicates"])
