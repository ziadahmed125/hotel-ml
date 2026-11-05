import pandas as pd

from src.features import regression as feats


def test_no_excluded_or_target_column_is_an_input():
    inputs = set(feats.NUM_COLS + feats.CAT_COLS)
    assert not inputs & set(feats.EXCLUDED)
    assert feats.TARGET not in inputs


def test_prepare_drops_adr_entry_error_and_adds_totals():
    df = pd.DataFrame({"ADR": [100.0, 5400.0], "StaysInWeekendNights": [1, 1], "StaysInWeekNights": [2, 2],
                       "Adults": [2, 2], "Children": [None, 1.0], "Babies": [0, 0]})
    out = feats.prepare(df)
    assert out["ADR"].tolist() == [100.0]
    assert out["TotalNights"].tolist() == [3]
    assert out["TotalGuests"].tolist() == [2]
