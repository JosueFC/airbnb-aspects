from pathlib import Path

import duckdb
import pandas as pd
import pytest

from aspects import language as lg
from aspects.ingest import CityConfig
from aspects.language import LanguageSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = pd.read_csv(REPO_ROOT / "tests" / "fixtures" / "language_samples.csv")  # 20 rows


class CountingDetector:
    """Fake detector: 'hola' -> es, 'hello' -> en, anything else -> fr. Records calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, text: str) -> tuple[str, float]:
        self.calls += 1
        if "hola" in text:
            return "es", 0.9
        if "hello" in text:
            return "en", 0.3  # low confidence
        return "fr", 0.8


def _read(path: Path) -> pd.DataFrame:
    return duckdb.connect().execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()


def _config(tmp_path: Path, **language: object) -> CityConfig:
    return CityConfig(
        city="lang_fixture",
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        seed=42,
        language=language or None,
    )


def _write_clean(config: CityConfig, texts: list[str]) -> None:
    df = pd.DataFrame({"review_id": range(100, 100 + len(texts)), "comments": texts})
    lg._write_parquet(df, Path(config.processed_dir) / lg.INPUT_FILE)


# ---- real detector on the 20-sample fixture -------------------------------------------


def test_detector_matches_expected_language_on_fixture() -> None:
    assert len(SAMPLES) == 20
    got = [lg.detect_language(t)[0] for t in SAMPLES["text"]]
    assert got == SAMPLES["expected_language"].tolist()


def test_detector_is_deterministic() -> None:
    text = SAMPLES["text"][0]
    assert lg.detect_language(text) == lg.detect_language(text)


def test_no_letters_is_undetermined() -> None:
    assert lg.detect_language("😍 😍 😍 !!!") == ("und", 0.0)
    assert lg.detect_language("12345 6789") == ("und", 0.0)
    assert lg.detect_language("ab") == ("und", 0.0)  # below min_letters


def test_emoji_and_digits_do_not_change_the_language() -> None:
    plain = lg.detect_language("Great location and very clean rooms")[0]
    noisy = lg.detect_language("Great 😍😍 location 123 and very clean ❤️ rooms!!!")[0]
    assert plain == noisy == "en"


def test_letters_only() -> None:
    assert lg.letters_only("Hola!! 😍 100% bien_ok") == "Hola bien ok"


# ---- routing --------------------------------------------------------------------------


def test_route_for() -> None:
    assert lg.route_for("es", ["es", "en"]) == "es"
    assert lg.route_for("da", ["es", "en"]) == "other"
    assert lg.route_for("und", ["es", "en"]) == "other"
    assert lg.route_for("es", ["en"]) == "other"  # a different city config


def test_route_aliases_route_close_relatives_but_keep_the_detected_language() -> None:
    assert lg.route_for("gl", ["es", "en"]) == "other"  # no alias by default
    assert lg.route_for("gl", ["es", "en"], {"gl": "es", "an": "es"}) == "es"
    assert lg.route_for("an", ["es", "en"], {"gl": "es", "an": "es"}) == "es"
    assert lg.route_for("fr", ["es", "en"], {"gl": "es"}) == "other"
    # an alias to a language without its own route still goes to other
    assert lg.route_for("gl", ["en"], {"gl": "es"}) == "other"

    df = pd.DataFrame({"comments": ["gl text", "plain"]})

    def detector(text: str) -> tuple[str, float]:
        return ("gl", 0.3) if text.startswith("gl") else ("fr", 0.9)

    out = lg.add_language(df, LanguageSettings(route_aliases={"gl": "es"}), detector)
    assert out["language"].tolist() == ["gl", "fr"]
    assert out["route"].tolist() == ["es", "other"]


def test_add_language_columns_and_low_confidence_flag() -> None:
    df = pd.DataFrame(
        {"review_id": [1, 2, 3], "comments": ["hola amigos", "hello there", "bonjour"]}
    )
    snapshot = df.copy(deep=True)
    out = lg.add_language(df, LanguageSettings(min_confidence=0.5), CountingDetector())
    pd.testing.assert_frame_equal(df, snapshot)  # input untouched
    assert out["language"].tolist() == ["es", "en", "fr"]
    assert out["route"].tolist() == ["es", "en", "other"]
    # low confidence never changes the route, it only sets the flag
    assert out["low_confidence"].tolist() == [False, True, False]


def test_add_language_handles_null_comments() -> None:
    df = pd.DataFrame({"review_id": [1], "comments": [None]})
    out = lg.add_language(df)
    assert out["language"].tolist() == ["und"] and out["route"].tolist() == ["other"]


def test_settings_from_config(tmp_path: Path) -> None:
    assert lg.settings_from_config(_config(tmp_path)) == LanguageSettings()
    s = lg.settings_from_config(_config(tmp_path, primary=["en"], chunk_size=5))
    assert s.primary == ["en"] and s.chunk_size == 5
    s = lg.settings_from_config(_config(tmp_path, route_aliases={"gl": "es"}))
    assert s.route_aliases == {"gl": "es"}


def test_summarize() -> None:
    df = lg.add_language(
        pd.DataFrame({"comments": ["hola a", "hola b", "hello c", "x"]}),
        detector=CountingDetector(),
    )
    text = lg.summarize(df)
    assert "4 reviews" in text and "es" in text and "other" in text
    assert "Low confidence: 1 (25.00%)" in text


# ---- run: files, resume ---------------------------------------------------------------


def test_run_writes_expected_columns_without_text(tmp_path: Path) -> None:
    config = _config(tmp_path, chunk_size=4)
    _write_clean(config, [f"hola numero {i}" for i in range(10)])
    result = lg.run(config, detector=CountingDetector(), show_progress=False)
    out = _read(Path(config.processed_dir) / lg.OUTPUT_FILE)
    assert list(out.columns) == [
        "review_id",
        "language",
        "lang_confidence",
        "low_confidence",
        "route",
    ]
    assert len(out) == len(result) == 10
    assert out["review_id"].tolist() == list(range(100, 110))  # original order kept
    assert "numero" not in out.to_string()  # no review text is copied


def test_run_without_preprocess_output_explains(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="preprocess"):
        lg.run(_config(tmp_path), show_progress=False)


def test_rerun_skips_finished_chunks_and_resumes_missing_one(tmp_path: Path) -> None:
    config = _config(tmp_path, chunk_size=4)
    _write_clean(config, [f"hola numero {i}" for i in range(10)])  # chunks of 4, 4, 2
    first = lg.run(config, detector=CountingDetector(), show_progress=False)

    again = CountingDetector()
    lg.run(config, detector=again, show_progress=False)
    assert again.calls == 0

    parts = sorted((Path(config.processed_dir) / lg.PARTS_DIR).glob("part_*.parquet"))
    assert len(parts) == 3
    parts[1].unlink()  # simulate an interrupted run
    resumed = CountingDetector()
    second = lg.run(config, detector=resumed, show_progress=False)
    assert resumed.calls == 4
    pd.testing.assert_frame_equal(first, second)


def test_changed_input_invalidates_parts(tmp_path: Path) -> None:
    config = _config(tmp_path, chunk_size=4)
    _write_clean(config, [f"hola {i}" for i in range(8)])
    lg.run(config, detector=CountingDetector(), show_progress=False)
    _write_clean(config, [f"hola {i}" for i in range(5)])  # fewer reviews, one stale part
    det = CountingDetector()
    out = lg.run(config, detector=det, show_progress=False)
    assert len(out) == 5
    assert len(list((Path(config.processed_dir) / lg.PARTS_DIR).glob("part_*"))) == 2


def test_cli_with_real_detector(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _config(tmp_path)
    _write_clean(config, SAMPLES["text"].tolist())
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"city: cli_city\nraw_dir: '{(tmp_path / 'raw').as_posix()}'\n"
        f"processed_dir: '{Path(config.processed_dir).as_posix()}'\nseed: 42\n",
        encoding="utf-8",
    )
    assert lg.main(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "20 reviews" in out and "Top languages" in out and "Routes" in out
    df = _read(Path(config.processed_dir) / lg.OUTPUT_FILE)
    assert df["route"].value_counts().to_dict() == {"en": 7, "es": 5, "other": 8}
