import duckdb
import pandas as pd
import pytest

from aspects import store
from aspects.schema import ASPECTS


def _reviews(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review_id": list(range(1, n + 1)),
            "listing_id": [100 + i for i in range(n)],
            "date": pd.to_datetime([f"2024-01-{i + 1:02d}" for i in range(n)]),
            "text_clean": [f"review number {i}" for i in range(n)],
            "lang": ["en", "es", "und"][:n] + ["en"] * max(0, n - 3),
            "route": ["en", "es", "unknown"][:n] + ["en"] * max(0, n - 3),
            "emoji_count": [0, 2, 1][:n] + [0] * max(0, n - 3),
        }
    )


def _labels(**overrides: object) -> pd.DataFrame:
    base = {
        "review_id": [1, 1, 2],
        "source": ["teacher", "gold", "teacher"],
        "aspect": ["noise", "noise", "wifi"],
        "label": ["negative", "mixed", "positive"],
        "model_version": ["t-v1", "gold-v1", "t-v1"],
    }
    base.update(overrides)  # type: ignore[arg-type]
    return pd.DataFrame(base)


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    c = store.init_db()
    store.upsert_reviews(c, _reviews())
    return c


def test_init_db_creates_tables_with_expected_columns() -> None:
    c = store.init_db()
    cols = store.query(c, "SELECT table_name, column_name FROM information_schema.columns")
    by_table = cols.groupby("table_name")["column_name"].apply(list).to_dict()
    assert by_table["reviews"] == store.REVIEW_COLUMNS
    assert by_table["aspect_labels"] == store.LABEL_COLUMNS


def test_init_db_on_a_file_is_idempotent_and_keeps_rows(tmp_path) -> None:
    path = tmp_path / "sub" / "airbnb.duckdb"  # parent folder is created
    c = store.init_db(path)
    store.upsert_reviews(c, _reviews())
    c.close()
    c2 = store.init_db(path)
    assert store.query(c2, "SELECT count(*) AS n FROM reviews")["n"][0] == 3


def test_upsert_reviews_inserts_then_replaces_by_review_id(con) -> None:
    changed = _reviews(2)
    changed["text_clean"] = ["new text", "other new text"]
    assert store.upsert_reviews(con, changed) == 2
    out = store.query(con, "SELECT review_id, text_clean FROM reviews ORDER BY review_id")
    assert len(out) == 3  # nothing duplicated, nothing lost
    assert out["text_clean"].tolist() == ["new text", "other new text", "review number 2"]


def test_reviews_round_trip_types(con) -> None:
    row = store.query(con, "SELECT * FROM reviews WHERE review_id = 2").iloc[0]
    assert row["listing_id"] == 101
    assert str(row["date"].date()) == "2024-01-02"
    assert (row["lang"], row["route"], row["emoji_count"]) == ("es", "es", 2)


def test_upsert_reviews_rejects_bad_input(con) -> None:
    with pytest.raises(ValueError, match="missing columns"):
        store.upsert_reviews(con, _reviews().drop(columns=["route"]))
    dup = pd.concat([_reviews(1), _reviews(1)])
    with pytest.raises(ValueError, match="duplicate"):
        store.upsert_reviews(con, dup)
    bad = _reviews(1)
    bad["route"] = ["klingon"]
    with pytest.raises(duckdb.Error):
        store.upsert_reviews(con, bad)
    assert store.upsert_reviews(con, _reviews(0)) == 0


def test_upsert_labels_round_trip_and_sources_coexist(con) -> None:
    assert store.upsert_labels(con, _labels()) == 3
    out = store.query(
        con,
        "SELECT source, label FROM aspect_labels WHERE review_id = ? AND aspect = ? "
        "ORDER BY source",
        [1, "noise"],
    )
    assert out.to_dict("list") == {"source": ["gold", "teacher"], "label": ["mixed", "negative"]}


def test_upsert_labels_replaces_same_key_but_keeps_other_versions(con) -> None:
    store.upsert_labels(con, _labels())
    store.upsert_labels(
        con,
        _labels(
            review_id=[1, 1],
            source=["teacher", "teacher"],
            aspect=["noise", "noise"],
            label=["positive", "absent"],
            model_version=["t-v1", "t-v2"],
        ),
    )
    out = store.query(
        con,
        "SELECT model_version, label FROM aspect_labels "
        "WHERE review_id = 1 AND source = 'teacher' ORDER BY model_version",
    )
    assert out.to_dict("list") == {
        "model_version": ["t-v1", "t-v2"],
        "label": ["positive", "absent"],
    }
    assert store.query(con, "SELECT count(*) AS n FROM aspect_labels")["n"][0] == 4


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("source", "human", "unknown source"),
        ("aspect", "parking", "unknown aspect"),
        ("label", "neutral", "unknown label"),
    ],
)
def test_upsert_labels_rejects_values_outside_the_schema(con, column, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        store.upsert_labels(con, _labels(**{column: [value, value, value]}))


def test_upsert_labels_rejects_other_bad_input(con) -> None:
    with pytest.raises(ValueError, match="not in reviews"):
        store.upsert_labels(con, _labels(review_id=[1, 1, 999]))
    with pytest.raises(ValueError, match="model_version is required"):
        store.upsert_labels(con, _labels(model_version=["t-v1", None, "t-v1"]))
    with pytest.raises(ValueError, match="model_version is required"):
        store.upsert_labels(con, _labels(model_version=["t-v1", "", "t-v1"]))
    with pytest.raises(ValueError, match="duplicate"):
        store.upsert_labels(
            con,
            _labels(
                review_id=[1, 1, 1],
                source=["gold"] * 3,
                aspect=["noise"] * 3,
                model_version=["g"] * 3,
            ),
        )
    with pytest.raises(ValueError, match="missing columns"):
        store.upsert_labels(con, _labels().drop(columns=["label"]))
    assert store.upsert_labels(con, _labels().iloc[0:0]) == 0
    assert store.query(con, "SELECT count(*) AS n FROM aspect_labels")["n"][0] == 0  # none written


def test_every_schema_aspect_can_be_stored(con) -> None:
    n = len(ASPECTS)
    labels = pd.DataFrame(
        {
            "review_id": [1] * n,
            "source": ["gold"] * n,
            "aspect": list(ASPECTS),
            "label": ["absent"] * n,
            "model_version": ["gold-v1"] * n,
        }
    )
    assert store.upsert_labels(con, labels) == n


def test_query_returns_a_dataframe_with_and_without_params(con) -> None:
    all_rows = store.query(con, "SELECT * FROM reviews")
    assert isinstance(all_rows, pd.DataFrame) and len(all_rows) == 3
    one = store.query(con, "SELECT review_id FROM reviews WHERE route = ?", ["es"])
    assert one["review_id"].tolist() == [2]
