import pandas as pd
import pytest

from src.data.home_credit_tables import (
    all_feature_names,
    candidate_tables,
    check_tables_schema,
    keep_features,
    load_tables,
)

DECISION = pd.Series({1: 100, 2: 200, 3: 300}).rename_axis("case_id")  # jours depuis 1970


@pytest.fixture
def train_dir(tmp_path):
    pd.DataFrame(
        {
            "case_id": [1, 1, 2],
            "num_group1": [0, 1, 0],
            "birth_259D": ["1970-01-11", "1970-01-21", None],
            "income_1A": [10.0, 30.0, 5.0],
            "sex_1L": ["F", "M", "M"],
        }
    ).to_parquet(tmp_path / "train_person_1.parquet")
    return tmp_path


def spec_for(train_dir):
    return {"version": 2, "numeric": ["n"], "categorical": {}, **candidate_tables(train_dir)}


def test_aggregation_by_case(train_dir):
    spec = spec_for(train_dir)
    df = pd.concat(load_tables(train_dir, spec, DECISION), axis=1)
    assert ["n", *df.columns] == all_feature_names(spec)
    assert df.loc[1, "person_income_1A_max"] == 30
    assert df.loc[1, "person_income_1A_mean"] == 20
    assert df.loc[1, "person_rows_count"] == 2
    # Dates : jours par rapport a la decision (jour 10 - jour 100).
    assert df.loc[1, "person_birth_259D_min"] == -90
    assert pd.isna(df.loc[2, "person_birth_259D_min"])
    # Categorie : seule la ligne principale compte (F = 0, M = 1).
    assert df["person_sex_1L_cat"].tolist()[:2] == [0, 1]
    assert df.loc[3].isna().all()


def test_reduced_spec_gives_the_same_values(train_dir):
    spec = spec_for(train_dir)
    full = pd.concat(load_tables(train_dir, spec, DECISION), axis=1)
    names = ["person_birth_259D_max", "person_sex_1L_cat"]
    reduced = keep_features(spec, set(names))
    assert all_feature_names(reduced) == names
    pd.testing.assert_frame_equal(pd.concat(load_tables(train_dir, reduced, DECISION), axis=1), full[names])


def test_missing_table_or_column_is_rejected(train_dir):
    spec = spec_for(train_dir)
    path = train_dir / "train_person_1.parquet"
    pd.read_parquet(path).drop(columns="income_1A").to_parquet(path)
    with pytest.raises(ValueError, match="income_1A"):
        check_tables_schema(train_dir, spec)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        check_tables_schema(train_dir, spec)
