"""EDA for the ADR regression target (python main.py eda --task regression).

Uses the TRAIN split only, so nothing about the test set influences our choices.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT
from src.data.load import load_clean
from src.data.split import load_split
from src.features import regression as feats

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def _save(fig, cfg, name):
    out = ROOT / cfg["outputs"]["figures"] / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved {out}")


def run(cfg: dict) -> None:
    df = load_clean(cfg)
    train = df.loc[load_split(cfg["data"]["split_path"])["train"]]
    adr = train["ADR"]

    summary = adr.describe(percentiles=[.01, .25, .5, .75, .99]).to_frame("ADR").T
    summary["skew"] = adr.skew()
    summary["n_zero"] = int((adr == 0).sum())
    summary["n_above_max_valid"] = int((adr > feats.MAX_VALID_ADR).sum())
    tables = ROOT / cfg["outputs"]["tables"]
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "regression_adr_summary.csv", index=False)
    print(summary.round(2).to_string(index=False))

    # Who gets ADR = 0? Mostly complimentary stays, which are real bookings, so they are kept.
    zero = train[adr == 0]["MarketSegment"].value_counts().rename("n_zero_adr")
    zero.to_csv(tables / "regression_zero_adr_by_segment.csv")

    clean = feats.prepare(train)
    skew = clean[feats.NUM_COLS].skew().sort_values(ascending=False).rename("skew")
    skew.to_csv(tables / "regression_numeric_skew.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    clean["ADR"].plot.hist(bins=80, ax=axes[0], color="#3b6ea5")
    axes[0].set(title="ADR distribution (train, after removing the 5400 entry error)", xlabel="ADR")
    axes[1].boxplot(clean["ADR"], vert=False)
    axes[1].set(title="ADR outliers", xlabel="ADR")
    _save(fig, cfg, "regression_adr_distribution.png")

    fig, ax = plt.subplots(figsize=(11, 4))
    by_month = [clean.loc[clean["ArrivalDateMonth"] == m, "ADR"] for m in MONTHS]
    ax.boxplot(by_month, tick_labels=[m[:3] for m in MONTHS], showfliers=False)
    ax.set(title="ADR by arrival month (seasonality)", ylabel="ADR")
    _save(fig, cfg, "regression_adr_by_month.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    clean.groupby("ReservedRoomType")["ADR"].median().plot.bar(ax=axes[0], color="#3b6ea5")
    axes[0].set(title="Median ADR by reserved room type", ylabel="ADR")
    clean.groupby("MarketSegment")["ADR"].median().sort_values().plot.barh(ax=axes[1], color="#3b6ea5")
    axes[1].set(title="Median ADR by market segment", xlabel="ADR")
    _save(fig, cfg, "regression_adr_by_room_and_segment.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    clean.groupby("TotalGuests")["ADR"].median().plot(marker="o", ax=ax)
    ax.set(title="Median ADR by number of guests", ylabel="ADR")
    _save(fig, cfg, "regression_adr_by_guests.png")
