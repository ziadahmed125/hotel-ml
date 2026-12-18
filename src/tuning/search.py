"""The tuning function, used by regression and classification.

RandomizedSearchCV tries random combinations of settings and scores each one with
cross-validation on the training rows. The validation and test rows are not used here.
"""
import time

from sklearn.model_selection import ParameterGrid, RandomizedSearchCV


def tune_model(pipe, space, X, y, cv, scoring, seed, n_iter=15):
    """Find good settings for a model and return it already trained.

    pipe     the preprocessing + the model
    space    the values we want to try for each setting
    X, y     the training rows only
    cv       how the training rows are cut into folds
    scoring  what "best" means: the lowest RMSE for the price, the highest F1 for the cancellation

    Returns the best pipeline, its settings, its CV score and the search time in seconds.
    """
    # ParameterGrid counts all the combinations. We can't try more than there are.
    n_iter = min(n_iter, len(ParameterGrid(space)))

    # Why random and not every combination? XGBoost alone has 432 for the price. 15 random tries
    # are much faster and usually almost as good: 15 tries x 3 folds = 45 trainings.
    # The seed chooses the same 15 every time, and n_jobs=-1 uses all the processor cores.
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=cv, scoring=scoring,
                                random_state=seed, n_jobs=-1)

    # Run the search and measure how long it takes.
    start = time.perf_counter()
    search.fit(X, y)
    seconds = time.perf_counter() - start

    # best_estimator_ is the winner, already trained again on all the training rows.
    return search.best_estimator_, search.best_params_, search.best_score_, seconds
