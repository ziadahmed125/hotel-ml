# CSE382 - City Hotel (H2) Booking Demand: Regression, Classification, Clustering

**Repository:** https://github.com/<owner>/<repo>
**Submitted commit (Milestone 1):** `<commit SHA>`

## Team
| Name | Student ID | GitHub | Pair / role |
|---|---|---|---|
| Ziad Ahmed | | | |
| | | | |
| | | | |
| | | | |
| | | | |
| | | | |

## Setup (Windows PowerShell)
```powershell
git clone https://github.com/<owner>/<repo>.git
cd <repo>
python -m venv .venv      # Python 3.12 or 3.13
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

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
python main.py cluster --algorithm kmeans
pytest                    # tests
```

## Column naming
Original H2 source labels (spec Section 4) are used unchanged in code.

## Notes
- `data/raw/` and `artifacts/` are not committed. Re-create them with the commands above.
- Exact duplicate rows are dropped before splitting (see report Section 4).
