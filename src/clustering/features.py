"""Clustering: which booking attributes define a segment, and how they are scaled."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

CLUSTER_COLS = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Kids",
    "ADR",
]

LOG_COLS = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights"]

PROFILE_COLS = [
    "MarketSegment",
    "CustomerType",
    "DepositType",
    "DistributionChannel",
    "IsRepeatedGuest",
]

EXCLUDED = {
    "IsCanceled": "booking outcome; clusters would just rediscover canceled vs not",
    "ReservationStatus": "final outcome, same as IsCanceled plus No-Show",
    "ReservationStatusDate": "date of the final outcome",
    "AssignedRoomType": "decided at check-in",
    "RequiredCarParkingSpaces": "recorded at arrival, zero for every canceled booking",
    "BookingChanges": "final count, depends on how long the booking stayed alive",
    "TotalOfSpecialRequests": "final count, depends on how long the booking stayed alive",
}

MAX_VALID_ADR = 1000


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df[(df["ADR"] >= 0) & (df["ADR"] <= MAX_VALID_ADR)].copy()
    children = df["Children"].fillna(0) if "Children" in df.columns else 0
    babies = df["Babies"].fillna(0) if "Babies" in df.columns else 0
    df["Kids"] = children + babies
    return df


def build_transformer() -> ColumnTransformer:
    other = [c for c in CLUSTER_COLS if c not in LOG_COLS]
    return ColumnTransformer([
        (
            "log",
            Pipeline([
                ("log1p", FunctionTransformer(np.log1p)),
                ("scale", StandardScaler()),
            ]),
            LOG_COLS,
        ),
        (
            "num",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            other,
        ),
    ])
