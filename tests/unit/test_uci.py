"""Tests de normalisation du jeu UCI et du résumé d'exploration."""

import numpy as np
import pandas as pd

from pipelines.eda_uci import summarize
from pipelines.uci import EXPECTED_COLS, FEATURE_COLS, ID, TARGET, normalize

UCI_NAMES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    *[f"BILL_AMT{i}" for i in range(1, 7)],
    *[f"PAY_AMT{i}" for i in range(1, 7)],
]  # fmt: skip


def make_frame(n: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {name: rng.integers(0, 5, n) for name in UCI_NAMES}
    data["LIMIT_BAL"] = rng.integers(10_000, 500_000, n)
    data["AGE"] = rng.integers(21, 70, n)
    data["SEX"] = rng.integers(1, 3, n)
    data["EDUCATION"] = rng.integers(0, 7, n)
    data["MARRIAGE"] = rng.integers(0, 4, n)
    df = pd.DataFrame(data)
    df.insert(0, "ID", range(1, n + 1))
    df["default payment next month"] = rng.integers(0, 2, n)
    return df


def test_normalize_named_layout():
    out = normalize(make_frame())
    assert list(out.columns) == EXPECTED_COLS
    assert out[ID].iloc[0] == "C-00001"
    assert "PAY_1" in out.columns


def test_normalize_positional_layout():
    named = make_frame()
    positional = named.drop(columns=["ID", "default payment next month"])
    positional.columns = [f"X{i}" for i in range(1, 24)]
    positional["Y"] = named["default payment next month"]
    out = normalize(positional)
    assert list(out.columns) == EXPECTED_COLS
    assert out[FEATURE_COLS[0]].tolist() == named["LIMIT_BAL"].tolist()
    assert out[TARGET].tolist() == named["default payment next month"].tolist()


def test_summarize_counts_undocumented_codes():
    df = normalize(make_frame())
    df.loc[0, "EDUCATION"] = 6
    df.loc[1, "MARRIAGE"] = 0
    stats = summarize(df)
    assert stats["lignes"] == 50
    assert stats["clients_uniques"] == 50
    assert stats["education_hors_doc"] >= 1
    assert stats["marriage_hors_doc"] >= 1
    assert 0.0 <= stats["taux_defaut"] <= 1.0
