"""Shared tuning helper, used by regression and classification.

RandomizedSearchCV tries random combinations from a search space and scores
each one with cross-validation on the TRAINING rows only. The test split is
never passed in here.
"""
import time

from sklearn.model_selection import ParameterGrid, RandomizedSearchCV


def tune_model(pipe, space, X, y, cv, scoring, seed, n_iter=15):
    """Return (best pipeline, best settings, best CV score, seconds the search took).

    Setting names start with "model__" because the model step of every pipeline
    is called "model". The best pipeline is already refit on all of X.
    """
    n_iter = min(n_iter, len(ParameterGrid(space)))  # never more tries than combinations
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=cv, scoring=scoring,
                                random_state=seed, n_jobs=-1)
    start = time.perf_counter()
    search.fit(X, y)
    seconds = time.perf_counter() - start
    return search.best_estimator_, search.best_params_, search.best_score_, seconds
