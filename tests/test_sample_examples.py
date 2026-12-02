import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import yaml

from aspects.schema import ASPECTS

REPO_ROOT = Path(__file__).resolve().parents[1]
KEYWORDS = REPO_ROOT / "configs" / "aspect_keywords.yaml"
GUIDE = REPO_ROOT / "docs" / "labeling_guide.md"
DECISION = REPO_ROOT / "docs" / "decisions" / "001-taxonomy.md"
FIXTURE_CONFIG = REPO_ROOT / "tests" / "fixtures" / "config.yaml"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sample_examples_script", REPO_ROOT / "scripts" / "sample_examples.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["sample_examples_script"] = module
    spec.loader.exec_module(module)
    return module


se = _load_script()


# ---- keywords file --------------------------------------------------------------------


def test_keywords_cover_exactly_the_schema_aspects() -> None:
    raw = yaml.safe_load(KEYWORDS.read_text(encoding="utf-8"))
    assert list(raw) == list(ASPECTS)
    for aspect in ASPECTS:
        assert raw[aspect]["en"] and raw[aspect]["es"], aspect


def test_load_keywords_rejects_unknown_or_missing(tmp_path: Path) -> None:
    raw = yaml.safe_load(KEYWORDS.read_text(encoding="utf-8"))
    bad = tmp_path / "bad.yaml"
    del raw["wifi"]
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        se.load_keywords(bad)

    raw["wifi"] = {"en": ["wifi"], "es": []}
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="'es'"):
        se.load_keywords(bad)


def test_every_keyword_pattern_compiles() -> None:
    kw = se.load_keywords(KEYWORDS)
    for aspect in ASPECTS:
        assert isinstance(se.compile_pattern(kw[aspect]), re.Pattern)


# ---- matching -------------------------------------------------------------------------


def test_normalize_strips_accents_and_case() -> None:
    assert se.normalize("Anfitrión LIMPIO señal") == "anfitrion limpio senal"


def test_pattern_whole_word_and_wildcard() -> None:
    pat = se.compile_pattern(["limpi*", "ac", "a/c", "check in"])
    assert pat.findall("todo limpio y la limpieza") == ["limpio", "limpieza"]
    assert pat.findall("the ac works") == ["ac"]
    assert pat.findall("pack of cards") == []  # 'ac' inside a word does not match
    assert pat.findall("easy check in and a/c") == ["check in", "a/c"]


def test_keywords_find_expected_aspects() -> None:
    kw = se.load_keywords(KEYWORDS)
    patterns = {a: se.compile_pattern(w) for a, w in kw.items()}

    def hits(text: str) -> set[str]:
        norm = se.normalize(text)
        return {a for a, p in patterns.items() if p.search(norm)}

    assert "wifi" in hits("El wifi no funcionaba nada")
    assert "cleanliness" in hits("Todo estaba muy limpio")
    assert "host_responsiveness" in hits("La anfitriona respondió rápido")  # accents
    assert "noise" in hits("Muy ruidoso por la noche")
    assert "value" in hits("Buena relación calidad-precio")
    assert "location" in hits("Excelente ubicación cerca del metro")
    assert "climate_comfort" in hits("The AC was broken and it was too hot")
    assert "listing_accuracy" in hits("Not as described, the photos were misleading")
    assert "check_in" in hits("Hard to find the key at check-in")
    assert hits("Gracias por todo") == set()


# ---- sampling and output --------------------------------------------------------------


def _reviews() -> pd.DataFrame:
    texts = [f"the wifi was slow and the room number {i} was fine" for i in range(30)]
    texts += [f"muy limpio todo en la habitacion {i} de verdad" for i in range(30)]
    texts += ["short wifi", None, "nothing to see in this long unrelated sentence here"]
    return pd.DataFrame({"review_id": range(len(texts)), "comments": texts})


def test_find_examples_is_deterministic_and_respects_n_and_min_words() -> None:
    kw = se.load_keywords(KEYWORDS)
    patterns = {a: se.compile_pattern(kw[a]) for a in ("wifi", "cleanliness", "value")}
    a, scanned = se.find_examples(_reviews(), patterns, n=5, seed=42, chunk_size=10)
    b, _ = se.find_examples(_reviews(), patterns, n=5, seed=42, chunk_size=10)
    assert a == b
    assert len(a["wifi"]) == 5 and len(a["cleanliness"]) == 5
    assert a["value"] == []  # nothing mentions price
    assert all(len(text.split()) >= 5 for _, text, _ in a["wifi"])  # "short wifi" excluded
    assert all("wifi" in hints for _, _, hints in a["wifi"])
    assert scanned > 0


def test_render_lists_every_requested_aspect_in_schema_order() -> None:
    found = {a: [] for a in ASPECTS}
    found["wifi"] = [(7, "the wifi was slow", ["wifi"])]
    text = se.render(found, n=10, scanned=100)
    positions = [text.index(f"## {a}") for a in ASPECTS]
    assert positions == sorted(positions)
    assert "[review_id=7]" in text and "(no matches in scanned reviews)" in text


def test_cli_runs_on_fixture_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    rc = se.main(["--config", str(FIXTURE_CONFIG), "--min-words", "1", "-n", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    for aspect in ASPECTS:
        assert f"## {aspect}" in out
    assert "Test Person" not in out  # reviewer names are never loaded
    assert "wifi" in out.lower()


def test_cli_single_aspect_and_parquet_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import duckdb

    parquet = tmp_path / "reviews.parquet"
    con = duckdb.connect()
    con.register("df", _reviews().dropna())
    con.execute(f"COPY df TO '{parquet.as_posix()}' (FORMAT PARQUET)")
    monkeypatch.chdir(REPO_ROOT)
    rc = se.main(
        ["--config", str(FIXTURE_CONFIG), "--input", str(parquet), "--aspect", "wifi", "-n", "2"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "## wifi" in out and "## noise" not in out
    assert out.count("[review_id=") == 2


# ---- docs -----------------------------------------------------------------------------


def test_guide_lists_every_aspect_with_rules_and_three_slots() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    for aspect in ASPECTS:
        assert f"\n## {aspect}\n" in text, aspect
        section = text.split(f"\n## {aspect}\n", 1)[1].split("\n## ", 1)[0]
        for label in ("positive", "negative", "mixed", "absent"):
            assert f"- {label}:" in section, (aspect, label)
        assert section.count("review_id: _____") == 3, aspect


def test_decision_template_has_required_sections() -> None:
    text = DECISION.read_text(encoding="utf-8")
    for heading in ("## Context", "## Options", "## Choice", "## Reason"):
        assert heading in text


def test_keywords_avoid_known_false_positives() -> None:
    kw = se.load_keywords(KEYWORDS)
    patterns = {a: se.compile_pattern(w) for a, w in kw.items()}

    def hits(text: str) -> set[str]:
        norm = se.normalize(text)
        return {a for a, p in patterns.items() if p.search(norm)}

    assert "value" not in hits("El departamento es precioso y la terraza preciosa")
    assert "value" not in hits("las persianas en los costados permiten ver")
    assert "noise" not in hits("a lovely neighborhood with parks")
    assert "climate_comfort" not in hits("a warm and inviting space")
    assert "check_in" not in hits("I never waited long for an Uber to arrive")
    assert "wifi" not in hits("la calidad de señal de T.V.")
    assert "value" in hits("excelentes precios") and "noise" in hits("noisy neighbors")
