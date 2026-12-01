import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from aspects import patterns

REPO_ROOT = Path(__file__).resolve().parents[1]
EDA_CONFIG = REPO_ROOT / "tests" / "fixtures" / "eda_config.yaml"


def _load_eda() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eda_script", REPO_ROOT / "scripts" / "eda.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eda_script"] = module
    spec.loader.exec_module(module)
    return module


eda = _load_eda()


def test_length_stats() -> None:
    s = pd.Series(["one", "one two", "one two three", None, ""])
    assert eda.length_stats(s) == {"min": 1.0, "median": 2.0, "p95": pytest.approx(2.9)}


def test_duplicate_stats() -> None:
    s = pd.Series(["a", "a", "a", "b", "b", "c", None])
    d = eda.duplicate_stats(s)
    assert d["non_empty"] == 6
    assert d["rows_in_duplicate_groups"] == 5
    assert d["share"] == pytest.approx(5 / 6)
    assert d["distinct_duplicated_strings"] == 2


def test_char_stats_emoji_and_non_ascii() -> None:
    s = pd.Series(["abc", "é😍", "❤️"])  # 3 + 2 + 2 characters
    c = eda.char_stats(s)
    assert c["chars"] == 7
    assert c["non_ascii_char_share"] == pytest.approx(4 / 7)  # é, 😍, ❤, VS16
    assert c["emoji_char_share"] == pytest.approx(2 / 7)  # 😍, ❤ (VS16 not counted)
    assert c["reviews_with_non_ascii"] == pytest.approx(2 / 3)
    assert c["reviews_with_emoji"] == pytest.approx(2 / 3)


def test_listing_stats() -> None:
    reviews = pd.DataFrame({"listing_id": [1] * 10 + [2] * 3 + [3]})
    summary, buckets = eda.listing_stats(reviews)
    assert summary["listings"] == 3
    assert summary["max"] == 10
    assert summary["median"] == 3
    got = dict(zip(buckets["reviews_per_listing"], buckets["listings"], strict=True))
    assert got == {"1": 1, "2-5": 1, "6-20": 1, "21-100": 0, ">100": 0}


def test_top_strings_min_count_and_coverage() -> None:
    s = pd.Series(["x"] * 5 + ["y"] * 3 + ["z"])
    table, coverage = eda.top_strings(s, n=30, min_count=3)
    assert list(table["comment"]) == ["x", "y"]
    assert coverage == pytest.approx(8 / 9)
    assert table["cumulative_share"].iloc[-1] == pytest.approx(8 / 9)


def test_cell_escapes_markdown() -> None:
    cell = eda._cell("a | b\n<br/> " + "x" * 200)
    assert "\n" not in cell
    assert "\\|" in cell and "&lt;br/&gt;" in cell
    assert len(cell) <= 100 + 20  # truncated, plus escape overhead


def test_report_written_for_fixture_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    rc = eda.main(["--config", str(EDA_CONFIG), "--out-dir", str(tmp_path), "--min-count", "2"])
    assert rc == 0
    out = tmp_path / "eda_eda_fixture.md"
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    for heading in [
        "## Overview",
        "## Review length (words)",
        "## Reviews per listing",
        "## Exact duplicate comments",
        "## Non-ASCII and emoji",
        "## Top 30 most frequent exact comments",
    ]:
        assert heading in text
    assert "| reviews | 20 |" in text
    assert "| null or empty comments | 2 |" in text
    assert "| first review date | 2023-01-01 |" in text
    assert "Great stay!" in text
    assert "Fixture Name" not in text  # reviewer names never reach the report


def test_default_min_count_hides_rare_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    eda.main(["--config", str(EDA_CONFIG), "--out-dir", str(tmp_path)])
    text = (tmp_path / "eda_eda_fixture.md").read_text(encoding="utf-8")
    assert "Great stay!" not in text
    assert "No comment string reaches the minimum count." in text


def test_patterns_compile_and_match() -> None:
    compiled = patterns.compile_patterns()
    assert all(isinstance(p, re.Pattern) for p in compiled)
    assert patterns.is_cancellation(
        "The host canceled this reservation 5 days before arrival. This is an automated posting."
    )
    assert patterns.is_cancellation(
        "El anfitrión canceló esta reservación 3 días antes de la llegada. "
        "Esta es una publicación automática."
    )
    assert not patterns.is_cancellation("Lovely flat, very clean and quiet.")
    assert not patterns.is_cancellation("Muy buena ubicación y el anfitrión fue amable.")
