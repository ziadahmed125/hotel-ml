"""CSE382 City Hotel (H2) project - command-line entry point.

    python main.py download   # fetch H2.csv into data/raw/
    python main.py analyze    # data-quality overview -> outputs/tables/
    python main.py split      # create the shared train/val/test split
    python main.py eda --task regression | classification | clustering
    python main.py train --task regression | classification [--model NAME]
    python main.py tune --task regression | classification [--model NAME]
    python main.py evaluate --task regression | classification
    python main.py reduce --task classification
    python main.py cluster --algorithm kmeans | gmm | agglomerative | dbscan | all
"""
import argparse

from src.config import load_config


def cmd_download(cfg, args):
    from src.data.download import download_h2
    download_h2(cfg["data"]["url"], cfg["data"]["raw_path"], force=args.force)


def cmd_analyze(cfg, args):
    from src.data.load import load_raw
    from src.eda.overview import overview
    overview(load_raw(cfg["data"]["raw_path"], cfg["data"]["expected_shape"]), cfg["outputs"]["tables"])


def cmd_split(cfg, args):
    from src.data.load import load_clean
    from src.data.split import make_split, save_split
    df = load_clean(cfg)
    split = make_split(df, cfg)
    save_split(split, cfg["data"]["split_path"])
    print(f"Clean rows: {len(df)} -> " + ", ".join(f"{k}: {len(v)}" for k, v in split.items()))


# Each function below runs one command. The import is inside the function,
# so a command loads only the files it needs and starts faster.

def cmd_eda(cfg, args):
    if args.task == "regression":
        from src.eda.regression_eda import run
    elif args.task == "classification":
        from src.eda.classification_eda import run
    else:
        from src.eda.clustering_eda import run
    run(cfg)


def cmd_train(cfg, args):
    if args.task == "regression":
        from src.regression.train import run
    else:
        from src.classification.train import run
    run(cfg, args.model)


def cmd_tune(cfg, args):
    if args.task == "regression":
        from src.regression.train import tune
    else:
        from src.classification.train import tune
    tune(cfg, args.model)


def cmd_evaluate(cfg, args):
    if args.task == "regression":
        from src.regression.evaluate import run
    else:
        from src.classification.evaluate import run
    run(cfg)


def cmd_reduce(cfg, args):
    from src.classification.pca_lda import run
    run(cfg)


def cmd_cluster(cfg, args):
    if args.algorithm == "kmeans":
        from src.clustering.kmeans import run
    elif args.algorithm == "gmm":
        from src.clustering.gmm import run
    elif args.algorithm == "agglomerative":
        from src.clustering.hierarchical import run
    elif args.algorithm == "dbscan":
        from src.clustering.dbscan import run
    else:
        from src.clustering.compare import run
    run(cfg)


def main():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel ML project")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="download H2.csv")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_download)
    sub.add_parser("analyze", help="data-quality overview").set_defaults(func=cmd_analyze)
    sub.add_parser("split", help="create shared train/val/test split").set_defaults(func=cmd_split)
    # --task chooses the part of the project, and choices gives a clear error for any other word.
    # set_defaults(func=...) remembers the function, and the last line of main() calls it.
    p = sub.add_parser("eda", help="task-specific EDA plots and tables")
    p.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    p.set_defaults(func=cmd_eda)
    p = sub.add_parser("train", help="train models with default settings (baseline)")
    p.add_argument("--task", required=True, choices=["regression", "classification"])
    p.add_argument("--model", default="all", help="model name from the task's MODELS, or 'all'")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("tune", help="tune models with RandomizedSearchCV on the training split")
    p.add_argument("--task", required=True, choices=["regression", "classification"])
    p.add_argument("--model", default="all", help="model name from the task's SEARCH_SPACES, or 'all'")
    p.set_defaults(func=cmd_tune)
    p = sub.add_parser("evaluate", help="score the final model once on the test split")
    p.add_argument("--task", required=True, choices=["regression", "classification"])
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("reduce", help="PCA and LDA experiments")
    p.add_argument("--task", required=True, choices=["classification"])
    p.set_defaults(func=cmd_reduce)
    p = sub.add_parser("cluster", help="run a clustering algorithm ('all' runs every one and compares them)")
    p.add_argument("--algorithm", required=True, choices=["kmeans", "gmm", "agglomerative", "dbscan", "all"])
    p.set_defaults(func=cmd_cluster)
    args = parser.parse_args()
    args.func(load_config(), args)


if __name__ == "__main__":
    main()
