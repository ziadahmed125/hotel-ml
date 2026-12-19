# CSE382 - City Hotel (H2) Booking Demand: Regression, Classification, Clustering

**Repository:** https://github.com/ziadahmed125/hotel-ml
**Submitted commit (Milestone 2):** `e4722b5`
**Submitted commit (Milestone 1):** `e9fce68`
**Final report:** [docs/Milestone_2_Report.pdf](docs/Milestone_2_Report.pdf)
**Milestone 1 report:** [docs/Milestone_1_Report.pdf](docs/Milestone_1_Report.pdf)

## Team
| Name | Student ID | GitHub | Pair / role |
|---|---|---|---|
| Ziad Ahmed | 24P0303 | ziadahmed125 | Regression: features and data analysis (team lead) |
| Omar | 24P0205 | Omarash1 | Regression: models |
| Loujein Fawzi (Logy) | 2400679 | logy553 | Classification: features and data analysis |
| Shahd | 2400973 | shahdmaged | Classification: models |
| Jenny | 24P0243 | Jennysam06 | Clustering: features |
| Karma | 24P0309 | kkarmaamr18 | Clustering: K-Means |

## Setup (Windows PowerShell)
```powershell
git clone https://github.com/ziadahmed125/hotel-ml.git
cd hotel-ml
python -m venv .venv      # Python 3.12 or 3.13
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows:** keep the project in a short folder, such as `C:\hotel-ml`. In a folder with a very long path, the installation stops with "The filename or extension is too long".

## Run
```powershell
python main.py download   # downloads H2.csv to data/raw/
python main.py analyze    # data overview -> outputs/tables/data_overview.csv
python main.py split      # shared split -> data/splits/split_indices.json
python main.py eda --task regression       # ADR plots/tables -> outputs/
python main.py eda --task classification   # cancel-rate plots + leakage check
python main.py eda --task clustering       # clustering feature plots
python main.py train --task regression     # baseline models, CV + validation scores
python main.py train --task classification
python main.py tune --task regression --model xgboost       # or knn, decision_tree, random_forest, all
python main.py tune --task classification --model xgboost   # or logistic_regression, random_forest, all
python main.py evaluate --task regression       # final model -> artifacts/regression_final.joblib
python main.py evaluate --task classification   # final model -> artifacts/classification_final.joblib
python main.py reduce --task classification     # PCA and LDA experiments
python -m src.classification.inputs_check       # leakage check: with and without ADR and waiting list
python main.py cluster --algorithm all          # or kmeans, gmm, agglomerative, dbscan
python -m src.clustering.same_sample           # compares the four algorithms on the same bookings
streamlit run app.py      # the web app (needs the two final model files)
pytest                    # tests
```

## Column naming
Original H2 source labels (spec Section 4) are used unchanged in code.

## Notes
- `data/raw/` and `artifacts/` are not committed. Re-create them with the commands above.
- If KNN tuning runs out of memory, use fewer CPU cores: `$env:LOKY_MAX_CPU_COUNT = 4`, then run it again.
- Exact duplicate rows are dropped before splitting (see the final report, Section III).
