from src.features import classification as feats


def test_no_excluded_or_target_column_is_an_input():
    inputs = set(feats.NUM_COLS + feats.CAT_COLS)
    assert not inputs & set(feats.EXCLUDED)
    assert feats.TARGET not in inputs


def test_reservation_status_is_excluded():
    # ReservationStatus is the target in disguise (Canceled / No-Show / Check-Out).
    assert "ReservationStatus" in feats.EXCLUDED
    assert "ReservationStatusDate" in feats.EXCLUDED
