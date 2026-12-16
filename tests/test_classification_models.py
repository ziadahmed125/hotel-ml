"""Quick checks for the classification models (no training, runs in a second)."""
from src.classification.train import N_ITER, SEARCH_SPACES, make_models


def test_three_tuned_models_with_search_spaces():
    assert set(SEARCH_SPACES) == {"logistic_regression", "random_forest", "xgboost"}
    assert set(N_ITER) == set(SEARCH_SPACES)


def test_search_space_names_point_to_the_model_step():
    for space in SEARCH_SPACES.values():
        assert all(key.startswith("model__") for key in space)


def test_every_model_uses_seed_42():
    for name, model in make_models().items():
        if name == "dummy_majority":     # "most frequent" has no randomness
            continue
        params = model.get_params()
        if "random_state" in params:
            assert params["random_state"] == 42
