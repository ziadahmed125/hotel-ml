"""The tuning function, used by regression and classification.

RandomizedSearchCV tries random combinations of settings and scores each one with
cross-validation on the training rows. The validation and test rows are not used here.
"""
import time

from sklearn.model_selection import ParameterGrid, RandomizedSearchCV


def tune_model(pipe, space, X, y, cv, scoring, seed, n_iter=15):
    """Return the best pipeline, its settings, its CV score and the search time in seconds.

    The names of the settings start with "model__" because the pipeline step is called "model".
    """
    n_iter = min(n_iter, len(ParameterGrid(space)))  # never more tries than combinations
    # 15 tries x 3 folds = 45 trainings. n_jobs=-1 uses all the processor cores.
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=cv, scoring=scoring,
                                random_state=seed, n_jobs=-1)
    start = time.perf_counter()
    search.fit(X, y)
    seconds = time.perf_counter() - start
    # best_estimator_ is already trained again on all the training rows.
    return search.best_estimator_, search.best_params_, search.best_score_, seconds
