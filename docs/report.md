# CSE382 Milestone 1 - Progress Report

Each member writes only the sections marked with their name, so pull requests
do not conflict. Replace your `_TODO_` line with your text.

## 1. Data understanding and EDA
### 1.1 Dataset overview, cleaning and the ADR target (Ziad)
_TODO (Ziad)_

### 1.2 Cancellations (Logy)
_TODO (Logy)_

### 1.3 Clustering features (Jenny)
_TODO (Jenny)_

## 2. Prediction points and feature choices
### 2.1 Regression (ADR) (Ziad)
_TODO (Ziad)_

### 2.2 Classification (IsCanceled) (Logy)
_TODO (Logy)_

### 2.3 Clustering (Jenny)
_TODO (Jenny)_

## 3. Preliminary leakage audit
### 3.1 Regression (Ziad)
_TODO (Ziad)_

### 3.2 Classification (Logy)
_TODO (Logy)_

### 3.3 Clustering (Jenny)
_TODO (Jenny)_

## 4. Split strategy and preprocessing pipelines (Omar)
**Stateless cleaning before the split** (`src/data/load.py`): strip the
fixed-width padding from text columns, turn the literal string `"NULL"` in
`Agent`/`Company` into a real missing value, and drop exact duplicate rows
(79,330 -> 53,428 rows; 25,902 duplicates). None of these steps learns anything
from the data, so running them before the split cannot leak information.
Dropping duplicates first also guarantees that an identical booking cannot sit
in both train and test.

**One shared split** (`src/data/split.py`, `python main.py split`): 70% train /
15% validation / 15% test, stratified on `IsCanceled`, seed 42.

| Part | Rows |
|---|---|
| Train | 37,398 |
| Validation | 8,015 |
| Test | 8,015 |

The split is saved as original row numbers in `data/splits/split_indices.json`,
so every task uses exactly the same rows. Model choices are made with 5-fold CV
on the train split plus the validation split. The test split was not used in
Milestone 1 and is kept for the final evaluation.

**Fitted preprocessing lives inside the model pipeline**
(`src/preprocessing/common.py`). Each model is a scikit-learn `Pipeline` of
preprocessor + model, so the imputer, scaler and encoder are fitted on
training rows only. During cross-validation they are re-fitted on each
training fold, so validation folds never influence them.

- Numeric columns: median imputation (only `Children` has missing values),
  then `StandardScaler`.
- Categorical columns: missing values become their own category `"missing"`
  (for `Company` "no company" carries information), then one-hot encoding with
  `min_frequency=50`. Rare agents, companies and countries are grouped into one
  "infrequent" column, and an unseen category at prediction time does not crash
  the model (`handle_unknown="infrequent_if_exist"`).

Fitted pipelines are saved to `artifacts/` with joblib (not committed to git).

## 5. Initial untuned results
### 5.1 Regression (Omar)
Command: `python main.py train --task regression`. Inputs: the 25 columns
chosen in Section 2.1. Rows: 37,397 train / 8,015 validation (the one booking
with ADR = 5400 is removed as an entry error).

| Model (untuned) | CV MAE | CV RMSE | CV R² | Val MAE | Val RMSE | Val R² |
|---|---|---|---|---|---|---|
| Dummy (always predicts the mean) | 31.86 | 42.18 | 0.00 | 32.07 | 42.56 | 0.00 |
| Linear Regression | 15.68 ± 0.17 | 23.13 ± 0.57 | 0.70 | 15.55 | 22.90 | 0.71 |

CV = mean ± std over 5 folds of the train split.

- Linear Regression cuts the average error in half compared to always
  predicting the mean: it is off by about 15.5 per night on a typical ADR of
  about 105.
- CV and validation scores are almost the same, so the model is not
  overfitting. It is underfitting instead: a straight-line model cannot learn
  interactions such as "August + room type F + 3 adults is expensive".
- The residual plot (`outputs/figures/regression_linear_baseline_validation.png`)
  shows the largest errors on expensive bookings and on ADR = 0 bookings.

Results table: `outputs/tables/regression_baseline.csv`.

### 5.2 Classification (Shahd)
_TODO (Shahd)_

### 5.3 Clustering (Karma)
_TODO (Karma)_

## 6. Member contributions (Ziad)
_TODO (Ziad)_

## 7. Plan for remaining work
### 7.1 Regression (Omar)
- Add K-Nearest Neighbors and Decision Tree regressors (Omar), and Random
  Forest and XGBoost (Ziad), each first untuned, then tuned.
- Tuning: `RandomizedSearchCV` with 5-fold CV on the train split, optimizing
  RMSE. The search space and best parameters for every model are saved to
  `outputs/tables/`.
- Compare all models on validation RMSE / MAE / R², then pick the deployed
  model by lowest validation RMSE. Only that final model is scored once on the
  test split.
- PCA experiment: the same models with and without PCA (Ziad).
- Save the selected pipeline to `artifacts/` for the application to load.

### 7.2 Classification (Shahd)
_TODO (Shahd)_

### 7.3 Clustering (Karma)
_TODO (Karma)_

### 7.4 Application and final report (Ziad)
_TODO (Ziad)_
