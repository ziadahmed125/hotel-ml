"""CSE382 City Hotel (H2) project - command-line entry point.

    python main.py download   # fetch H2.csv into data/raw/
    python main.py analyze    # data-quality overview -> outputs/tables/
    python main.py split      # create the shared train/val/test split
    python main.py eda --task regression | classification | clustering
    python main.py train --task regression | classification [--model NAME]
    python main.py cluster --algorithm kmeans
"""
import argparse
from importlib import import_module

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


# Each task's code lives in its own module, so every pair edits only its own files.
def cmd_eda(cfg, args):
    import_module(f"src.eda.{args.task}_eda").run(cfg)


def cmd_train(cfg, args):
    import_module(f"src.{args.task}.train").run(cfg, args.model)


def cmd_cluster(cfg, args):
    import_module(f"src.clustering.{args.algorithm}").run(cfg)


def main():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel ML project")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="download H2.csv")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_download)
    sub.add_parser("analyze", help="data-quality overview").set_defaults(func=cmd_analyze)
    sub.add_parser("split", help="create shared train/val/test split").set_defaults(func=cmd_split)
    p = sub.add_parser("eda", help="task-specific EDA plots and tables")
    p.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    p.set_defaults(func=cmd_eda)
    p = sub.add_parser("train", help="train and evaluate models on train/validation")
    p.add_argument("--task", required=True, choices=["regression", "classification"])
    p.add_argument("--model", default="all", help="model name from the task's MODELS, or 'all'")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("cluster", help="run a clustering algorithm")
    p.add_argument("--algorithm", required=True, choices=["kmeans"])
    p.set_defaults(func=cmd_cluster)
    args = parser.parse_args()
    args.func(load_config(), args)


if __name__ == "__main__":
    main()
