import json

import pytest
from pydantic import ValidationError

from aspects.schema import (
    ASPECTS,
    EVIDENCE_MAX_CHARS,
    LABELS,
    Aspect,
    Label,
    ReviewAspects,
    json_schema,
)


def _aspects(**overrides: str) -> dict[str, str]:
    base = {a: "absent" for a in ASPECTS}
    base.update(overrides)
    return base


def test_constants() -> None:
    assert ASPECTS == (
        "cleanliness",
        "check_in",
        "noise",
        "wifi",
        "listing_accuracy",
        "host_responsiveness",
        "climate_comfort",
        "location",
        "value",
    )
    assert LABELS == ("absent", "positive", "negative", "mixed")
    assert [a.value for a in Aspect] == list(ASPECTS)
    assert [lab.value for lab in Label] == list(LABELS)


# ---- three valid examples -------------------------------------------------------------


def test_valid_all_absent() -> None:
    r = ReviewAspects(aspects=_aspects())
    assert r.evidence is None
    assert set(r.aspects.values()) == {Label.absent}


def test_valid_polite_negative_with_evidence() -> None:
    r = ReviewAspects(
        aspects=_aspects(location="positive", wifi="negative", value="mixed"),
        evidence={"wifi": "the wifi kept dropping", "location": "perfect location"},
    )
    assert r.aspects[Aspect.wifi] == Label.negative
    assert r.aspects["location"] == "positive"  # StrEnum keys match plain strings
    assert r.evidence is not None and r.evidence[Aspect.wifi] == "the wifi kept dropping"


def test_valid_from_json_string() -> None:
    payload = json.dumps({"aspects": _aspects(noise="negative", cleanliness="positive")})
    r = ReviewAspects.model_validate_json(payload)
    assert r.aspects[Aspect.noise] is Label.negative


# ---- three invalid examples -----------------------------------------------------------


def test_invalid_missing_aspect() -> None:
    aspects = _aspects()
    del aspects["wifi"]
    with pytest.raises(ValidationError, match="missing aspects"):
        ReviewAspects(aspects=aspects)


def test_invalid_unknown_label() -> None:
    with pytest.raises(ValidationError):
        ReviewAspects(aspects=_aspects(noise="terrible"))


def test_invalid_evidence_too_long() -> None:
    too_long = "x" * (EVIDENCE_MAX_CHARS + 1)
    with pytest.raises(ValidationError):
        ReviewAspects(aspects=_aspects(), evidence={"noise": too_long})
    # exactly at the limit is fine
    ReviewAspects(aspects=_aspects(), evidence={"noise": "x" * EVIDENCE_MAX_CHARS})


# ---- extra strictness -----------------------------------------------------------------


def test_invalid_unknown_aspect_and_extra_field() -> None:
    with pytest.raises(ValidationError):
        ReviewAspects(aspects={**_aspects(), "parking": "positive"})
    with pytest.raises(ValidationError):
        ReviewAspects.model_validate({"aspects": _aspects(), "overall": "positive"})


# ---- helpers --------------------------------------------------------------------------


def test_vector_order_and_round_trip() -> None:
    r = ReviewAspects(aspects=_aspects(cleanliness="positive", noise="negative", value="mixed"))
    vec = r.to_vector()
    assert vec == [1, 0, 2, 0, 0, 0, 0, 0, 3]
    assert ReviewAspects.from_vector(vec) == r


def test_from_vector_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="expected 9"):
        ReviewAspects.from_vector([0, 1])
    with pytest.raises(ValueError, match="label ids"):
        ReviewAspects.from_vector([0] * 8 + [4])


def test_json_schema_structure() -> None:
    schema = json_schema()
    aspects = schema["properties"]["aspects"]
    assert aspects["required"] == list(ASPECTS)
    assert list(aspects["properties"]) == list(ASPECTS)
    assert all(p["enum"] == list(LABELS) for p in aspects["properties"].values())
    evidence = schema["properties"]["evidence"]
    assert all(p["maxLength"] == EVIDENCE_MAX_CHARS for p in evidence["properties"].values())
    assert schema["required"] == ["aspects"]
    json.dumps(schema)  # serialisable for use in a prompt


def test_example_matching_schema_validates() -> None:
    example = {"aspects": {a: LABELS[i % len(LABELS)] for i, a in enumerate(ASPECTS)}}
    assert set(example["aspects"]) == set(json_schema()["properties"]["aspects"]["required"])
    ReviewAspects.model_validate(example)
