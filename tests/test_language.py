from pathlib import Path

import duckdb
import pandas as pd
import pytest
from pydantic import ValidationError

from aspects import language as lg
from aspects.ingest import CityConfig
from aspects.language import LanguageSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = pd.read_csv(REPO_ROOT / "tests" / "fixtures" / "language_samples.csv")  # 20 rows
S = LanguageSettings()  # en, es, fr, pt, de, it; min_confidence 0.6; min_words 2


class CountingDetector:
    """Fake detector: hola -> es, hello -> en, bonjour -> fr, anything else -> und."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, text: str) -> tuple[str, float]:
        self.calls += 1
        if "hola" in text:
            return "es", 0.9
        if "hello" in text:
            return "en", 0.9
        if "bonjour" in text:
            return "fr", 0.9
        return "und", 0.1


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


# ---- mixed-language fixture with the real detector ------------------------------------


def test_fixture_routes_match_expected() -> None:
    assert len(SAMPLES) == 20
    got = []
    for text in SAMPLES["text"]:
        language, confidence = lg.detect(text)
        got.append(lg.route(language, confidence, lg.count_words(text), S))
    assert got == SAMPLES["expected_route"].tolist()


def test_fixture_covers_every_route_including_emoji_and_one_word() -> None:
    assert set(SAMPLES["expected_route"]) == set(lg.ROUTES)
    assert "Excelente" in SAMPLES["text"].tolist() and "😍 😍 😍 !!!" in SAMPLES["text"].tolist()


def test_detect_languages_on_clear_sentences() -> None:
    assert lg.detect("Great location, the apartment was very clean and the host helpful")[0] == "en"
    assert lg.detect("Excelente ubicación, el departamento estaba muy limpio y cómodo")[0] == "es"
    assert lg.detect("Die Wohnung war sauber und die Lage ist perfekt")[0] == "de"


def test_detect_is_deterministic() -> None:
    text = SAMPLES["text"][0]
    assert lg.detect(text) == lg.detect(text)


def test_emoji_digits_and_punctuation_do_not_change_the_language() -> None:
    plain = lg.detect("Great location and very clean rooms")[0]
    noisy = lg.detect("Great 😍😍 location 123 and very clean ❤️ rooms!!!")[0]
    assert plain == noisy == "en"


def test_no_letters_is_undetermined() -> None:
    assert lg.detect("😍 😍 😍 !!!") == ("und", 0.0)
    assert lg.detect("12345 6789") == ("und", 0.0)


def test_language_outside_the_list_has_no_opinion() -> None:
    language, confidence = lg.detect("Отличная квартира, чистая и в хорошем районе")
    assert language == "und" and confidence < lg.NOISE_FLOOR


def test_configurable_language_list() -> None:
    # Restricting to en and es removes the other candidates, so French can no longer win.
    french = "Très bel appartement, bien situé et propre, l'hôte était très accueillant."
    assert lg.detect(french)[0] == "fr"
    assert lg.detect(french, ["en", "es"])[0] != "fr"


def test_letters_only_and_count_words() -> None:
    assert lg.letters_only("Hola!! 😍 100% bien_ok") == "Hola bien ok"
    assert lg.count_words("Todo muy bien") == 3
    assert lg.count_words("😍 😍 😍") == 0
    assert lg.count_words("Muy 😍 bien 10") == 2


# ---- route rules ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lang", "confidence", "n_words", "expected"),
    [
        ("en", 0.95, 10, "en"),
        ("es", 0.95, 10, "es"),
        ("fr", 0.95, 10, "other_supported"),
        ("de", 0.7, 5, "other_supported"),
        ("es", 0.59, 10, "unknown"),  # low confidence
        ("es", 0.6, 10, "es"),  # exactly at the threshold is enough
        ("en", 0.99, 1, "unknown"),  # very short
        ("en", 0.99, 2, "en"),
        ("und", 0.0, 0, "unknown"),  # emoji-only or no letters
        ("und", 0.9, 10, "unknown"),
        ("da", 0.99, 10, "unknown"),  # not in the configured list
    ],
)
def test_route_rules(lang: str, confidence: float, n_words: int, expected: str) -> None:
    assert lg.route(lang, confidence, n_words, S) == expected


def test_route_respects_a_different_config() -> None:
    english_only = LanguageSettings(languages=["en", "fr"], min_confidence=0.8, min_words=3)
    assert lg.route("es", 0.99, 10, english_only) == "unknown"  # es not configured
    assert lg.route("fr", 0.99, 10, english_only) == "other_supported"
    assert lg.route("en", 0.7, 10, english_only) == "unknown"
    assert lg.route("en", 0.99, 2, english_only) == "unknown"


def test_per_language_threshold() -> None:
    s = LanguageSettings(min_confidence=0.6, min_confidence_by_language={"ES": 0.4, "en": 0.4})
    assert lg.route("es", 0.45, 3, s) == "es"
    assert lg.route("en", 0.45, 3, s) == "en"
    assert lg.route("pt", 0.45, 3, s) == "unknown"  # still needs 0.6
    assert lg.route("pt", 0.65, 3, s) == "other_supported"
    assert lg.route("es", 0.3, 3, s) == "unknown"
    with pytest.raises(ValidationError):
        LanguageSettings(min_confidence_by_language={"es": 1.5})


def test_settings_validation_and_config(tmp_path: Path) -> None:
    assert LanguageSettings(languages=["EN", "Es"]).languages == ["en", "es"]
    with pytest.raises(ValidationError):
        LanguageSettings(languages=["en"])
    with pytest.raises(ValidationError):
        LanguageSettings(languages=["english", "es"])
    assert lg.settings_from_config(_config(tmp_path)) == LanguageSettings()
    s = lg.settings_from_config(_config(tmp_path, languages=["en", "es"], min_words=3))
    assert s.languages == ["en", "es"] and s.min_words == 3


def test_add_language_columns_and_purity() -> None:
    df = pd.DataFrame(
        {"review_id": [1, 2, 3, 4], "comments": ["hola amigos", "hello there", "😍", None]}
    )
    snapshot = df.copy(deep=True)
    out = lg.add_language(df, S, CountingDetector())
    pd.testing.assert_frame_equal(df, snapshot)  # input untouched
    assert out["language"].tolist() == ["es", "en", "und", "und"]
    assert out["n_words"].tolist() == [2, 2, 0, 0]
    assert out["route"].tolist() == ["es", "en", "unknown", "unknown"]


# ---- run: files, resume, retuning -----------------------------------------------------


def test_run_writes_expected_columns_without_text(tmp_path: Path) -> None:
    config = _config(tmp_path, chunk_size=4)
    _write_clean(config, [f"hola numero {i}" for i in range(10)])
    result = lg.run(config, detector=CountingDetector(), show_progress=False)
    out = _read(Path(config.processed_dir) / lg.OUTPUT_FILE)
    assert list(out.columns) == ["review_id", "language", "lang_confidence", "n_words", "route"]
    assert len(out) == len(result) == 10
    assert out["review_id"].tolist() == list(range(100, 110))  # original order kept
    assert set(out["route"]) == {"es"}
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


def test_changing_thresholds_reroutes_without_redetecting(tmp_path: Path) -> None:
    config = _config(tmp_path, chunk_size=4)
    _write_clean(config, [f"hola numero {i}" for i in range(6)])
    lg.run(config, detector=CountingDetector(), show_progress=False)
    strict = LanguageSettings(min_confidence=0.95, chunk_size=4)  # fake detector gives 0.9
    det = CountingDetector()
    out = lg.run(config, strict, det, show_progress=False)
    assert det.calls == 0
    assert set(out["route"]) == {"unknown"}


def test_changing_the_language_list_redetects(tmp_path: Path) -> None:
    config = _config(tmp_path, chunk_size=4)
    _write_clean(config, [f"hola numero {i}" for i in range(6)])
    lg.run(config, detector=CountingDetector(), show_progress=False)
    changed = LanguageSettings(languages=["en", "es", "da"], chunk_size=4)
    det = CountingDetector()
    lg.run(config, changed, det, show_progress=False)
    assert det.calls == 6


def test_changed_input_invalidates_parts(tmp_path: Path) -> None:
    config = _config(tmp_path, chunk_size=4)
    _write_clean(config, [f"hola {i}" for i in range(8)])
    lg.run(config, detector=CountingDetector(), show_progress=False)
    _write_clean(config, [f"hola {i}" for i in range(5)])  # fewer reviews, one stale part
    out = lg.run(config, detector=CountingDetector(), show_progress=False)
    assert len(out) == 5
    assert len(list((Path(config.processed_dir) / lg.PARTS_DIR).glob("part_*.parquet"))) == 2


def test_cli_prints_route_counts_with_real_detector(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
    assert "20 reviews" in out and "Routes:" in out
    for route in lg.ROUTES:
        assert route in out
    df = _read(Path(config.processed_dir) / lg.OUTPUT_FILE)
    assert (
        df["route"].value_counts().to_dict() == SAMPLES["expected_route"].value_counts().to_dict()
    )
