"""ADR regression: prediction point, input columns and excluded columns.

Prediction point: the moment the booking is confirmed in the PMS (it has left
the waiting list), which is when the hotel quotes the daily rate. Only fields
that are already known at that moment are used as inputs.
"""
import pandas as pd

TARGET = "ADR"

NUM_COLS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "DaysInWaitingList", "TotalNights", "TotalGuests",
]
CAT_COLS = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType",
]

# Columns deliberately left out, with the reason (used in the leakage audit).
EXCLUDED = {
    "IsCanceled": "outcome of the booking, only known later",
    "ReservationStatus": "final status, set at check-out or cancellation",
    "ReservationStatusDate": "date of the final status, a future event",
    "AssignedRoomType": "decided at check-in, after the rate is quoted",
    "BookingChanges": "counts amendments made after confirmation; a change can alter the rate",
    "RequiredCarParkingSpaces": "final value, can be requested later or at arrival",
    "TotalOfSpecialRequests": "final value, requests can be added after confirmation",
}

# One booking has ADR = 5400 while the next highest is 510: treated as an entry error.
MAX_VALID_ADR = 1000


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless row filter + derived columns, so it is safe to run before the split."""
    df = df[(df[TARGET] >= 0) & (df[TARGET] <= MAX_VALID_ADR)].copy()
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    return df


def get_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[NUM_COLS + CAT_COLS], df[TARGET]
