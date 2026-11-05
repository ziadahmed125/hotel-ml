"""EDA for the IsCanceled target (python main.py eda --task classification).

Uses the TRAIN split only. Besides the usual cancel-rate plots it writes a
leakage check: the cancel rate for each column we suspect is filled in after
the prediction point. A rate close to 0% or 100% is a warning sign.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def _save(fig, cfg, name):
    out = ROOT / cfg["outputs"]["figures"] / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


def leakage_check(df: pd.DataFrame) -> pd.DataFrame:
    """Cancel rate when a suspicious condition is true vs false."""
    checks = {
        "RequiredCarParkingSpaces > 0": df["RequiredCarParkingSpaces"] > 0,
        "AssignedRoomType != ReservedRoomType": df["AssignedRoomType"] != df["ReservedRoomType"],
        "BookingChanges > 0": df["BookingChanges"] > 0,
        "TotalOfSpecialRequests > 0": df["TotalOfSpecialRequests"] > 0,
        "Country == PRT": df["Country"] == "PRT",
        "DaysInWaitingList > 0": df["DaysInWaitingList"] > 0,
    }
    rows = []
    for name, mask in checks.items():
        rows.append({"condition": name,
                     "n_true": int(mask.sum()),
                     "cancel_rate_true": df.loc[mask, "IsCanceled"].mean(),
                     "cancel_rate_false": df.loc[~mask, "IsCanceled"].mean()})
    return pd.DataFrame(rows)


def run(cfg: dict) -> None:
    df = load_clean(cfg)
    train = df.loc[load_split(cfg["data"]["split_path"])["train"]]
    tables = ROOT / cfg["outputs"]["tables"]
    tables.mkdir(parents=True, exist_ok=True)

    print(f"Train rows: {len(train)}   cancel rate: {train['IsCanceled'].mean():.3f}")
    print(pd.crosstab(train["ReservationStatus"], train["IsCanceled"]))

    leak = leakage_check(train)
    leak.to_csv(tables / "classification_leakage_check.csv", index=False)
    print(leak.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["DepositType", "MarketSegment", "CustomerType"]):
        train.groupby(col)["IsCanceled"].mean().sort_values().plot.barh(ax=ax, color="#b5523b")
        ax.set(title=f"Cancel rate by {col}", xlabel="cancel rate", xlim=(0, 1))
    _save(fig, cfg, "classification_cancel_rate_by_category.png")

    bins = [-1, 7, 30, 90, 180, 365, train["LeadTime"].max()]
    labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]
    lead = train.groupby(pd.cut(train["LeadTime"], bins, labels=labels), observed=False)["IsCanceled"].mean()
    by_month = train.groupby("ArrivalDateMonth")["IsCanceled"].mean().reindex(MONTHS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    lead.plot.bar(ax=axes[0], color="#b5523b")
    axes[0].set(title="Cancel rate by lead time (days)", ylabel="cancel rate")
    by_month.plot(marker="o", ax=axes[1], color="#b5523b")
    axes[1].set(title="Cancel rate by arrival month", ylabel="cancel rate")
    axes[1].set_xticks(range(12), [m[:3] for m in MONTHS])
    _save(fig, cfg, "classification_cancel_rate_by_time.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    leak.set_index("condition")[["cancel_rate_true", "cancel_rate_false"]].plot.barh(ax=ax)
    ax.set(title="Leakage check (train): cancel rate when the condition is true vs false",
           xlabel="cancel rate", ylabel="")
    ax.legend(loc="lower right")
    _save(fig, cfg, "classification_leakage_check.png")
