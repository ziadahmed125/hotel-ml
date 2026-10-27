"""Basic data-quality overview (python main.py analyze). Pairs add their own EDA modules."""
import pandas as pd

from src.config import ROOT


def overview(raw: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    text = raw.select_dtypes(include=["object", "string"]).apply(lambda s: s.str.strip())
    table = pd.DataFrame({
        "dtype": raw.dtypes.astype(str),
        "n_missing": raw.isna().sum(),
        "n_NULL_string": (text == "NULL").sum().reindex(raw.columns, fill_value=0),
        "n_unique": raw.nunique(),
    })
    out = ROOT / out_dir / "data_overview.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    print(f"Shape: {raw.shape}   exact duplicate rows: {raw.duplicated().sum()}")
    print(f"Cancellation rate: {raw['IsCanceled'].mean():.3f}")
    print(table[(table.n_missing > 0) | (table.n_NULL_string > 0)])
    print(f"Saved {out}")
    return table
