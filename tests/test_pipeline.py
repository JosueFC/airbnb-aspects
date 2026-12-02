from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml

from aspects import language, pipeline, preprocess, store
from aspects.ingest import CityConfig, load_config, load_reviews

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "tests" / "fixtures" / "raw"

SPANISH_WORDS = {"el", "muy", "todo", "buena", "lugar", "estaba", "aunque", "excelente"}


def fake_detector(text: str) -> tuple[str, float]:
    """Spanish if it has a Spanish word, otherwise English; always confident."""
    words = set(text.lower().replace(",", " ").split())
    return ("es", 0.9) if words & SPANISH_WORDS else ("en", 0.9)


def _config(tmp_path: Path) -> CityConfig:
    return CityConfig(city="fixture_city", raw_dir=RAW, processed_dir=tmp_path, seed=42)


def stub_clean(config: CityConfig):
    """Stands in for aspects.preprocess: drops empty comments, adds emoji_count."""

    def clean() -> None:
        df = load_reviews(config)
        df = df[df["comments"].fillna("") != ""].copy()
        df["emoji_count"] = 0
        language._write_parquet(df, Path(config.processed_dir) / language.INPUT_FILE)

    return clean


def _db(config: CityConfig) -> duckdb.DuckDBPyConnection:
    return store.init_db(pipeline.db_path(config))


def test_pipeline_runs_end_to_end_on_fixtures(tmp_path: Path) -> None:
    config = _config(tmp_path)
    path = pipeline.run(
        config, cleaner=stub_clean(config), detector=fake_detector, show_progress=False
    )
    assert path == tmp_path / "airbnb.duckdb" and path.is_file()

    con = _db(config)
    reviews = store.query(con, "SELECT * FROM reviews ORDER BY review_id")
    assert len(reviews) == 18  # 20 fixture rows, 2 with empty comments
    assert list(reviews.columns) == store.REVIEW_COLUMNS
    assert set(reviews["route"]) == {"en", "es"}
    assert reviews["text_clean"].str.len().min() > 0
    spanish = reviews[reviews["text_clean"].str.contains("ruidoso")].iloc[0]
    assert (spanish["lang"], spanish["route"]) == ("es", "es")
    assert str(spanish["date"].date()) == "2024-05-14"
    assert store.query(con, "SELECT count(*) AS n FROM aspect_labels")["n"][0] == 0
    text = pipeline.summarize(con)
    assert "18 reviews in the database" in text and "none yet" in text


def test_rerun_is_idempotent_and_keeps_labels(tmp_path: Path) -> None:
    config = _config(tmp_path)
    kwargs = {"cleaner": stub_clean(config), "detector": fake_detector, "show_progress": False}
    pipeline.run(config, **kwargs)
    con = _db(config)
    ids = store.query(con, "SELECT review_id FROM reviews ORDER BY review_id")["review_id"]
    labels = pd.DataFrame(
        {
            "review_id": [ids[0]],
            "source": ["gold"],
            "aspect": ["noise"],
            "label": ["negative"],
            "model_version": ["gold-v1"],
        }
    )
    store.upsert_labels(con, labels)
    con.close()

    pipeline.run(config, **kwargs)
    con = _db(config)
    assert store.query(con, "SELECT count(*) AS n FROM reviews")["n"][0] == 18
    assert store.query(con, "SELECT count(*) AS n FROM aspect_labels")["n"][0] == 1


def test_stale_reviews_are_kept_and_warned_about(tmp_path: Path, caplog) -> None:
    config = _config(tmp_path)
    kwargs = {"cleaner": stub_clean(config), "detector": fake_detector, "show_progress": False}
    pipeline.run(config, **kwargs)

    clean_path = tmp_path / language.INPUT_FILE
    df = duckdb.connect().execute("SELECT * FROM read_parquet(?)", [clean_path.as_posix()]).df()
    language._write_parquet(df.iloc[:15], clean_path)  # next run sees fewer reviews
    with caplog.at_level("WARNING"):
        pipeline.run(
            config,
            steps=["language", "store"],
            **{k: v for k, v in kwargs.items() if k != "cleaner"},
        )
    assert "3 reviews in the database are not in the cleaned file" in caplog.text
    con = _db(config)
    assert store.query(con, "SELECT count(*) AS n FROM reviews")["n"][0] == 18


def test_steps_run_in_pipeline_order_and_validate_names(tmp_path: Path) -> None:
    config = _config(tmp_path)
    calls: list[str] = []

    def cleaner() -> None:
        calls.append("clean")
        stub_clean(config)()

    pipeline.run(
        config,
        steps=["store", "language", "clean"],  # given out of order
        cleaner=cleaner,
        detector=fake_detector,
        show_progress=False,
    )
    assert calls == ["clean"]
    assert (tmp_path / "airbnb.duckdb").is_file()  # store ran after the other two
    with pytest.raises(ValueError, match="unknown steps"):
        pipeline.run(config, steps=["clean", "deploy"])
    with pytest.raises(ValueError, match="needs config_path"):
        pipeline.run(config, steps=["clean"])


def test_store_step_without_earlier_outputs_says_what_to_run(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(FileNotFoundError, match="'clean' step"):
        pipeline.run(config, steps=["store"])
    stub_clean(config)()
    with pytest.raises(FileNotFoundError, match="'language' step"):
        pipeline.run(config, steps=["store"])


def test_store_step_detects_a_language_file_that_is_out_of_date(tmp_path: Path) -> None:
    config = _config(tmp_path)
    pipeline.run(config, cleaner=stub_clean(config), detector=fake_detector, show_progress=False)
    lang_path = tmp_path / language.OUTPUT_FILE
    df = duckdb.connect().execute("SELECT * FROM read_parquet(?)", [lang_path.as_posix()]).df()
    language._write_parquet(df.iloc[:10], lang_path)
    with pytest.raises(ValueError, match="8 cleaned reviews have no language row"):
        pipeline.run(config, steps=["store"])


def test_cli_store_step_prints_a_summary(tmp_path: Path, capsys) -> None:
    config_path = tmp_path / "city.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "city": "fixture_city",
                "raw_dir": RAW.as_posix(),
                "processed_dir": (tmp_path / "out").as_posix(),
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    Path(config.processed_dir).mkdir(parents=True)
    stub_clean(config)()
    language.run(config, detector=fake_detector, show_progress=False)

    assert pipeline.main(["--config", str(config_path), "--steps", "store"]) == 0
    out = capsys.readouterr().out
    assert "18 reviews in the database" in out and "Routes:" in out and "airbnb.duckdb" in out


@pytest.mark.skipif(not hasattr(preprocess, "main"), reason="aspects.preprocess is not merged")
def test_pipeline_with_the_real_preprocess_step(tmp_path: Path) -> None:
    config_path = tmp_path / "city.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "city": "fixture_city",
                "raw_dir": RAW.as_posix(),
                "processed_dir": (tmp_path / "out").as_posix(),
                "preprocess": {"min_words": 3},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    path = pipeline.run(
        config, config_path=config_path, detector=fake_detector, show_progress=False
    )
    con = store.init_db(path)
    reviews = store.query(con, "SELECT * FROM reviews")
    assert 0 < len(reviews) <= 20
    assert reviews["emoji_count"].ge(0).all() and reviews["route"].isin(store.ROUTES).all()


def test_default_cleaner_calls_the_preprocess_cli(tmp_path: Path, monkeypatch) -> None:
    config = _config(tmp_path)
    seen: list[list[str]] = []

    def fake_main(argv: list[str]) -> int:
        seen.append(argv)
        stub_clean(config)()
        return 0

    monkeypatch.setattr(preprocess, "main", fake_main, raising=False)
    cfg = tmp_path / "c.yaml"
    pipeline.run(
        config,
        steps=["clean"],
        config_path=cfg,
    )
    assert seen == [["--config", str(cfg)]]
    assert (tmp_path / language.INPUT_FILE).is_file()

    monkeypatch.setattr(preprocess, "main", lambda argv: 2, raising=False)
    with pytest.raises(RuntimeError, match="exited with code 2"):
        pipeline.run(config, steps=["clean"], config_path=cfg)
