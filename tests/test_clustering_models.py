import pandas as pd

from src.clustering.gmm import choose_components
from src.clustering.kmeans import choose_k, profile


def kmeans_search(rows):
    return pd.DataFrame(rows, columns=["n_clusters", "n_init", "inertia", "silhouette", "davies_bouldin"])


def test_choose_k_takes_highest_silhouette_when_no_simpler_k_is_as_good():
    search = kmeans_search([(3, 10, 300, 0.20, 1.0), (4, 10, 200, 0.195, 1.5), (5, 10, 100, 0.30, 1.2)])
    assert choose_k(search)["n_clusters"] == 5


def test_choose_k_never_returns_a_k_that_loses_on_both_scores():
    # 7 and 8 are both within 0.01 of 9, but 8 beats 7 on silhouette and Davies-Bouldin
    search = kmeans_search([(7, 10, 300, 0.237, 1.33), (8, 10, 200, 0.241, 1.30), (9, 10, 100, 0.245, 1.34)])
    assert choose_k(search)["n_clusters"] == 8


def test_choose_k_uses_the_n_init_with_lowest_inertia():
    search = kmeans_search([(3, 10, 120, 0.40, 1.0), (3, 20, 100, 0.30, 1.1)])
    assert choose_k(search)["n_init"] == 20


def gmm_search(bics, silhouettes):
    return pd.DataFrame({"n_components": range(2, 2 + len(bics)), "covariance_type": "full",
                         "bic": bics, "silhouette": silhouettes})


def test_choose_components_takes_lowest_bic_inside_the_grid():
    assert choose_components(gmm_search([100, 50, 80], [0.3, 0.1, 0.2]))["n_components"] == 3


def test_choose_components_uses_silhouette_on_the_flat_part_at_the_edge():
    # BIC still falls at 5 (the edge); 4 and 5 made 90% of the drop, 4 has the better silhouette
    assert choose_components(gmm_search([100, 60, 9, 0], [0.5, 0.4, 0.3, 0.2]))["n_components"] == 4


def test_profile_does_not_reuse_names_from_another_k():
    df = pd.DataFrame({"LeadTime": [1, 2], "StaysInWeekendNights": [0, 1], "StaysInWeekNights": [1, 1],
                       "Adults": [1, 2], "Kids": [0, 0], "ADR": [50.0, 90.0], "IsRepeatedGuest": [0, 1],
                       "MarketSegment": ["Direct", "Groups"], "CustomerType": ["Transient", "Group"]})
    assert list(profile(df, [0, 1], {0: "a", 1: "b"})["name"]) == ["a", "b"]
    assert list(profile(df, [0, 1], {0: "a", 1: "b", 2: "c"})["name"]) == ["unnamed", "unnamed"]
