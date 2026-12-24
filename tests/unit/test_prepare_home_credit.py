import pandas as pd
import pytest

from src.config import DATA_CONTRACT
from src.data.prepare_home_credit import load_yaml, prepare_home_credit


def write_raw(root, base=None, second_partition=None):
    train = root / "parquet_files" / "train"
    train.mkdir(parents=True)
    if base is None:
        base = pd.DataFrame(
            {
                "case_id": [0, 1, 2, 3],
                "date_decision": ["2019-01-01", "2019-02-01", "2019-03-01", "2019-04-01"],
                "target": [0, 1, 0, 0],
            }
        )
    base.to_parquet(train / "train_base.parquet")
    pd.DataFrame(
        {"case_id": [0, 1], "annuity_780A": [10.0, 11.0], "credamount_770A": [1.0, 2.0], "cat": ["b", "c"]}
    ).to_parquet(train / "train_static_0_0.parquet")
    if second_partition is None:
        second_partition = pd.DataFrame(
            {
                "case_id": [2, 3],
                "annuity_780A": [12.0, None],
                "credamount_770A": [3.0, 4.0],
                "cat": ["a", "b"],
            }
        )
    second_partition.to_parquet(train / "train_static_0_1.parquet")
    return root


def run(tmp_path, raw):
    stats = prepare_home_credit(
        raw,
        tmp_path / "out.parquet",
        spec_path=tmp_path / "spec.yaml",
        quarantine_path=tmp_path / "rejected.parquet",
    )
    return stats, pd.read_parquet(tmp_path / "out.parquet").set_index("client_id")


def test_partitions_are_stacked_and_nan_kept(tmp_path):
    stats, df = run(tmp_path, write_raw(tmp_path / "raw"))
    assert stats == {"rows": 4, "rejected": 0, "features": 3}
    assert not [c for c in df if c.endswith(("_x", "_y"))]
    assert df["annuity_780A"].tolist()[:3] == [10.0, 11.0, 12.0]
    assert pd.isna(df.loc[3, "annuity_780A"])


def test_category_code_is_the_same_in_every_partition(tmp_path):
    _, df = run(tmp_path, write_raw(tmp_path / "raw"))
    # "b" apparait dans les deux partitions (clients 0 et 3).
    assert df["cat"].tolist() == [1.0, 2.0, 0.0, 1.0]


def many_rows(n=100):
    base = pd.DataFrame({"case_id": range(n), "date_decision": "2019-01-01", "target": 0})
    static = pd.DataFrame({"case_id": range(2, n), "annuity_780A": 1.0, "credamount_770A": 1.0, "cat": "a"})
    return base, static


def test_invalid_rows_are_quarantined_with_reason(tmp_path):
    base, static = many_rows()
    base.loc[5, "date_decision"] = "pas une date"
    base.loc[6, "target"] = 7
    static.loc[static.case_id == 7, "annuity_780A"] = -1.0
    stats, df = run(tmp_path, write_raw(tmp_path / "raw", base, static))
    assert stats["rejected"] == 3 and len(df) == 97
    rejected = pd.read_parquet(tmp_path / "rejected.parquet").set_index("case_id")["motif"]
    assert rejected.to_dict() == {5: "date_invalide", 6: "cible_invalide", 7: "annuity_780A_negatif"}


def test_too_many_rejects_fail_the_ingestion(tmp_path):
    base, static = many_rows()
    base.loc[:9, "target"] = 7
    with pytest.raises(ValueError, match="lignes rejetees"):
        run(tmp_path, write_raw(tmp_path / "raw", base, static))
    assert not (tmp_path / "out.parquet").exists()


def test_missing_column_is_rejected(tmp_path):
    _, static = many_rows()
    raw = write_raw(tmp_path / "raw", second_partition=static.drop(columns="annuity_780A"))
    with pytest.raises(ValueError, match="annuity_780A"):
        run(tmp_path, raw)


def test_project_contract_accepts_client_zero():
    assert load_yaml(DATA_CONTRACT)["quality_rules"]["key_min"] == 0
