import pandas as pd
from src.config import ROOT


EXPECTED_COLUMNS = [
    "algorithm",
    "config",
    "params",
    "k",
    "silhouette",
    "davies_bouldin",
    "fit_seconds",
    "noise_pct",
]


def run(cfg: dict) -> pd.DataFrame:
    """
    Entry point called by main.py when running --algorithm all.
    Executes K-Means, GMM, Agglomerative, and DBSCAN, then merges their
    results into outputs/tables/clustering_comparison.csv.
    """
    from src.clustering.kmeans import run as run_kmeans
    from src.clustering.gmm import run as run_gmm
    from src.clustering.hierarchical import run as run_hierarchical
    from src.clustering.dbscan import run as run_dbscan

    run_kmeans(cfg)
    run_gmm(cfg)
    run_hierarchical(cfg)
    run_dbscan(cfg)

    tables_dir = ROOT / cfg.get("outputs", {}).get("tables", "outputs/tables")

    result_files = [
        tables_dir / "kmeans_results.csv",
        tables_dir / "gmm_results.csv",
        tables_dir / "agglomerative_results.csv",
        tables_dir / "dbscan_results.csv",
    ]

    frames = []
    for path in result_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Ensure all four clustering algorithms ran successfully."
            )
        df = pd.read_csv(path)
        if "noise_pct" not in df.columns:
            df["noise_pct"] = 0.0
        for col in EXPECTED_COLUMNS:
            if col not in df.columns:
                df[col] = None
        frames.append(df[EXPECTED_COLUMNS])

    comparison_df = pd.concat(frames, ignore_index=True)

    algo_order = {"kmeans": 0, "gmm": 1, "agglomerative": 2, "dbscan": 3}
    config_order = {"baseline": 0, "optimized": 1}
    comparison_df["_algo_rank"] = comparison_df["algorithm"].str.lower().map(algo_order).fillna(99)
    comparison_df["_cfg_rank"] = comparison_df["config"].str.lower().map(config_order).fillna(99)
    comparison_df = (
        comparison_df.sort_values(["_algo_rank", "_cfg_rank"])
        .drop(columns=["_algo_rank", "_cfg_rank"])
        .reset_index(drop=True)
    )

    out_path = tables_dir / "clustering_comparison.csv"
    tables_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(out_path, index=False)
    return comparison_df
