import pytest

from src.config import ROOT, load_config
from src.data.load import load_clean
from src.data.split import make_split

cfg = load_config()
pytestmark = pytest.mark.skipif(not (ROOT / cfg["data"]["raw_path"]).exists(),
                                reason="run `python main.py download` first")


def test_cleaning_removes_padding_and_null_strings():
    df = load_clean(cfg)
    assert not (df["Meal"].str.endswith(" ")).any()
    assert not (df["Agent"] == "NULL").any()


def test_split_is_disjoint_and_complete():
    df = load_clean(cfg)
    s = make_split(df, cfg)
    tr, va, te = map(set, (s["train"], s["val"], s["test"]))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == len(df)
