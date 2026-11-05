import numpy as np
import pandas as pd
import pytest
from src.clustering import features as feats


def test_no_outcome_column_is_used_for_distance():
    assert not set(feats.CLUSTER_COLS) & set(feats.EXCLUDED)
    assert "IsCanceled" not in feats.CLUSTER_COLS + feats.PROFILE_COLS


def test_transformer_scales_every_cluster_column():
    df = pd.DataFrame({
        "LeadTime": [0, 10, 300],
        "StaysInWeekendNights": [0, 2, 4],
        "StaysInWeekNights": [1, 3, 10],
        "Adults": [1, 2, 3],
        "Children": [0.0, None, 2.0],
        "Babies": [0, 0, 1],
        "ADR": [50.0, 100.0, 200.0],
    })
    prepared = feats.prepare(df)
    transformer = feats.build_transformer()
    X = transformer.fit_transform(prepared[feats.CLUSTER_COLS])

    assert X.shape == (3, len(feats.CLUSTER_COLS))
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(X.std(axis=0), 1.0, atol=1e-7)


def test_prepare_filters_extreme_and_negative_adr():
    df = pd.DataFrame({
        "LeadTime": [10, 20, 30],
        "StaysInWeekendNights": [1, 1, 1],
        "StaysInWeekNights": [2, 2, 2],
        "Adults": [2, 2, 2],
        "Children": [0, 0, 0],
        "Babies": [0, 0, 0],
        "ADR": [-10.0, 150.0, 5400.0],
    })
    prepared = feats.prepare(df)
    assert len(prepared) == 1
    assert prepared.iloc[0]["ADR"] == 150.0


def test_kids_feature_calculation():
    df = pd.DataFrame({
        "Children": [None, 1.0, 2.0],
        "Babies": [0, 1, 0],
        "ADR": [100.0, 100.0, 100.0],
    })
    prepared = feats.prepare(df)
    assert prepared["Kids"].tolist() == [0.0, 2.0, 2.0]
