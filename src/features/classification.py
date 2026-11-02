"""IsCanceled classification: prediction point, input columns and excluded columns.

Prediction point: the moment the booking is confirmed in the PMS (it has left
the waiting list). The model answers "will this new booking be canceled?", so
anything that is only filled in or updated later in the booking's life is out.
"""
import pandas as pd

TARGET = "IsCanceled"

NUM_COLS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "DaysInWaitingList", "ADR", "TotalNights", "TotalGuests",
]
CAT_COLS = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType",
]

# Columns deliberately left out, with the reason (used in the leakage audit).
# The cancel-rate evidence for each is produced by `python main.py eda --task classification`.
EXCLUDED = {
    "ReservationStatus": "direct leak: 'Canceled'/'No-Show' is the target itself",
    "ReservationStatusDate": "set when the booking is canceled or checked out, a future event",
    "AssignedRoomType": "assigned at check-in, so a room different from the reserved one means the guest arrived",
    "BookingChanges": "keeps growing after confirmation; bookings that are canceled early have less time to change",
    "RequiredCarParkingSpaces": "recorded at arrival: no canceled booking has a parking space",
    "TotalOfSpecialRequests": "final count, requests can be added after confirmation",
    "Country": "often only confirmed at check-in, so canceled bookings keep a default value",
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless derived columns, so it is safe to run before the split."""
    df = df.copy()
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    return df


def get_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[NUM_COLS + CAT_COLS], df[TARGET]
