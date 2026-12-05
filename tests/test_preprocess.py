import logging
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from aspects import preprocess as pp
from aspects.ingest import CityConfig, load_reviews
from aspects.preprocess import PreprocessSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_RAW = REPO_ROOT / "tests" / "fixtures" / "raw_preprocess"  # 20 reviews
FIXTURE_CONFIG = REPO_ROOT / "tests" / "fixtures" / "preprocess_config.yaml"


@pytest.fixture
def config(tmp_path: Path) -> CityConfig:
    return CityConfig(
        city="pp_fixture",
        raw_dir=FIXTURE_RAW,
        processed_dir=tmp_path / "processed",
        seed=42,
        preprocess={"min_words": 3},
    )


@pytest.fixture
def raw(config: CityConfig) -> pd.DataFrame:
    return load_reviews(config)


# ---- normalize_text -------------------------------------------------------------------


def test_strips_html_tags_but_keeps_angle_heart() -> None:
    assert pp.normalize_text("Great<br/>stay<br />here <b>really</b> <3") == (
        "Great stay here really <3"
    )


def test_unescapes_entities_after_stripping_tags() -> None:
    # &lt;br&gt; must not become a tag that then gets stripped
    assert pp.normalize_text("Fish &amp; chips &lt;br&gt;") == "Fish & chips <br>"


def test_nfkc_and_whitespace() -> None:
    assert pp.normalize_text("ＷＩＦＩ　works \n fine ") == "WIFI works fine"
    assert pp.normalize_text("  a \t\n b  ") == "a b"


def test_limits_repeated_characters_to_three() -> None:
    assert pp.normalize_text("Soooooo niceeeee!!!!!!!") == "Sooo niceee!!!"
    assert pp.normalize_text("aaa bbbb") == "aaa bbb"  # 3 kept, 4 cut to 3
    assert pp.normalize_text("😍😍😍😍😍") == "😍😍😍"
    assert pp.normalize_text("❤️❤️❤️❤️❤️") == "❤️❤️❤️"


def test_repeated_digits_are_kept() -> None:
    assert pp.normalize_text("100000 puntos") == "100000 puntos"


def test_normalize_is_idempotent_and_keeps_emoji() -> None:
    raw = "Muy  bonito<br/> 😍😍😍😍 y cómodooooo!!!!!"
    once = pp.normalize_text(raw)
    assert "😍" in once
    assert pp.normalize_text(once) == once


# ---- count_emojis ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("no emoji here", 0),
        ("😍😍", 2),
        ("❤️", 1),  # heart + variation selector counts once
        ("👍🏽", 1),  # skin-tone modifier is not a separate emoji
        ("🇲🇽", 1),  # a flag is one emoji
        ("love it 🏠 and ❤️", 2),
        ("Café señor ñ", 0),
    ],
)
def test_count_emojis(text: str, expected: int) -> None:
    assert pp.count_emojis(text) == expected


# ---- DataFrame steps ------------------------------------------------------------------


def test_filter_auto_generated_removes_cancellations(raw: pd.DataFrame) -> None:
    out = pp.filter_auto_generated(raw)
    assert len(raw) - len(out) == 2
    assert not out["comments"].fillna("").str.contains("automated posting|automática").any()


def test_filter_auto_generated_accepts_custom_patterns(raw: pd.DataFrame) -> None:
    out = pp.filter_auto_generated(raw, [r"(?i)^todo bien$"])
    assert len(raw) - len(out) == 1


def test_drop_too_short_counts_words_and_nulls() -> None:
    df = pd.DataFrame({"comments": [".", "Todo bien", "one two three", None, "a b c d"]})
    out = pp.drop_too_short(df, min_words=3)
    assert out["comments"].tolist() == ["one two three", "a b c d"]


def test_drop_duplicates_per_listing_keeps_earliest_and_other_listings() -> None:
    df = pd.DataFrame(
        {
            "listing_id": [1, 1, 2, 1],
            "review_id": [10, 11, 12, 13],
            "date": pd.to_datetime(["2023-05-01", "2023-01-01", "2023-03-01", "2023-06-01"]),
            "comments": ["same text", "same text", "same text", "other"],
        }
    )
    out = pp.drop_duplicates_per_listing(df)
    # earliest of the listing-1 pair (id 11), the same text in listing 2, and the other review,
    # in their original row order
    assert out["review_id"].tolist() == [11, 12, 13]


def test_add_emoji_count_keeps_text(raw: pd.DataFrame) -> None:
    df = pd.DataFrame({"comments": ["I ❤️ it 😍", "plain"]})
    out = pp.add_emoji_count(df)
    assert out["emoji_count"].tolist() == [2, 0]
    assert out["comments"].tolist() == df["comments"].tolist()


# ---- pipeline on the 20-review fixture ------------------------------------------------


def test_pipeline_counts_on_fixture(raw: pd.DataFrame) -> None:
    assert len(raw) == 20
    out, steps = pp.preprocess(raw, PreprocessSettings(min_words=3))
    assert [(s.step, s.before, s.removed, s.after) for s in steps] == [
        ("filter_auto_generated", 20, 2, 18),
        ("drop_too_short", 18, 3, 15),
        ("drop_duplicates_per_listing", 15, 2, 13),
    ]
    assert len(out) == 13


def test_pipeline_output_content(raw: pd.DataFrame) -> None:
    out, _ = pp.preprocess(raw, PreprocessSettings(min_words=3))
    by_id = out.set_index("review_id")
    assert by_id.loc[8000, "comments"] == "Great stay! Loved the place and the host."  # HTML
    assert by_id.loc[8001, "comments"] == "Sooo clean and niceee!!! Would stay again."  # repeats
    assert by_id.loc[8002, "comments"] == "Muy bonito 😍😍😍 y cómodo, volveremos"  # emoji kept
    assert by_id.loc[8002, "emoji_count"] == 3
    assert by_id.loc[8003, "emoji_count"] == 2
    assert by_id.loc[8011, "comments"] == "Lots of whitespace here friends"
    assert by_id.loc[8012, "comments"] == "WIFI works fine here, really good"
    assert by_id.loc[8013, "comments"] == "Fish & chips were nearby, <3 this area"
    assert by_id.loc[8018, "comments"].endswith("100000 puntos")
    # cancellations, "." , "Todo bien" and the empty review are gone
    assert not {8004, 8005, 8006, 8007, 8014} & set(out["review_id"])
    # duplicate within listing 1 removed (kept earliest), same text in listing 2 kept
    assert 8008 in set(out["review_id"]) and 8009 not in set(out["review_id"])
    assert 8010 in set(out["review_id"])
    # duplicate that only appears after normalization is removed (earliest kept)
    assert 8015 in set(out["review_id"]) and 8016 not in set(out["review_id"])


def test_min_words_comes_from_settings(raw: pd.DataFrame) -> None:
    out, steps = pp.preprocess(raw, PreprocessSettings(min_words=1))
    removed_short = next(s for s in steps if s.step == "drop_too_short").removed
    assert removed_short == 1  # only the empty review; "." and "Todo bien" now pass


def test_pure_and_deterministic(raw: pd.DataFrame) -> None:
    before = raw.copy(deep=True)
    a, _ = pp.preprocess(raw)
    b, _ = pp.preprocess(raw)
    pd.testing.assert_frame_equal(raw, before)  # input untouched
    pd.testing.assert_frame_equal(a, b)
    shuffled = raw.sample(frac=1.0, random_state=1)
    c, _ = pp.preprocess(shuffled)
    assert sorted(c["review_id"]) == sorted(a["review_id"])
    assert c.sort_values("review_id").reset_index(drop=True)["comments"].tolist() == (
        a.sort_values("review_id").reset_index(drop=True)["comments"].tolist()
    )


def test_each_step_logs_removed_rows(raw: pd.DataFrame, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="aspects.preprocess"):
        pp.preprocess(raw)
    text = caplog.text
    assert "filter_auto_generated: removed 2 of 20 rows" in text
    assert "drop_too_short(min_words=3): removed 3 of 18 rows" in text
    assert "drop_duplicates_per_listing: removed 2 of 15 rows" in text


# ---- CLI ------------------------------------------------------------------------------


def test_cli_prints_counts_and_writes_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"city: cli_city\nraw_dir: '{FIXTURE_RAW.as_posix()}'\n"
        f"processed_dir: '{(tmp_path / 'out').as_posix()}'\nseed: 42\n"
        "preprocess:\n  min_words: 3\n",
        encoding="utf-8",
    )
    assert pp.main(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "filter_auto_generated" in out and "drop_too_short" in out
    assert "drop_duplicates_per_listing" in out
    parquet = tmp_path / "out" / "reviews_clean.parquet"
    df = duckdb.connect().execute("SELECT * FROM read_parquet(?)", [parquet.as_posix()]).df()
    assert list(df.columns) == ["listing_id", "review_id", "date", "comments", "emoji_count"]
    assert len(df) == 13
    assert "Fixture Name" not in df.to_string()


def test_cli_no_write_on_fixture_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    assert pp.main(["--config", str(FIXTURE_CONFIG), "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "20" in out and "13" in out
    assert not (REPO_ROOT / "tests" / "fixtures" / "processed_preprocess").exists()
