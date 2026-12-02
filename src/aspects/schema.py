"""Single source of truth for aspects and labels, and the per-review data contract.

``ASPECTS`` is the only place the aspect list is written down. Everything else (the
``Aspect`` enum, the JSON schema used for prompting, the vector order used for training)
is derived from it, so adding or reordering an aspect happens here and nowhere else.
Vector order follows ``ASPECTS`` and ``LABELS``; changing either changes saved vectors.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

ASPECTS: tuple[str, ...] = (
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

LABELS: tuple[str, ...] = ("absent", "positive", "negative", "mixed")

EVIDENCE_MAX_CHARS = 200

# Built from the constants above so the names cannot drift apart.
Aspect = StrEnum("Aspect", {name: name for name in ASPECTS})
Label = StrEnum("Label", {name: name for name in LABELS})

LABEL_TO_ID: dict[str, int] = {name: i for i, name in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = dict(enumerate(LABELS))

Evidence = Annotated[str, StringConstraints(max_length=EVIDENCE_MAX_CHARS)]


class ReviewAspects(BaseModel):
    """One label per aspect for a single review, with optional evidence snippets."""

    model_config = ConfigDict(extra="forbid")

    aspects: dict[Aspect, Label]  # type: ignore[valid-type]
    evidence: dict[Aspect, Evidence] | None = None  # type: ignore[valid-type]

    @model_validator(mode="after")
    def _all_aspects_present(self) -> ReviewAspects:
        missing = [a for a in ASPECTS if a not in self.aspects]
        if missing:
            raise ValueError(f"missing aspects: {missing}")
        return self

    def to_vector(self) -> list[int]:
        """Label ids in ``ASPECTS`` order (absent=0, positive=1, negative=2, mixed=3)."""
        return [LABEL_TO_ID[str(self.aspects[a])] for a in ASPECTS]  # type: ignore[index]

    @classmethod
    def from_vector(cls, vector: list[int] | tuple[int, ...]) -> ReviewAspects:
        """Inverse of ``to_vector``. Evidence is not part of the vector."""
        if len(vector) != len(ASPECTS):
            raise ValueError(f"expected {len(ASPECTS)} values, got {len(vector)}")
        bad = [v for v in vector if v not in ID_TO_LABEL]
        if bad:
            raise ValueError(f"label ids must be in {sorted(ID_TO_LABEL)}, got {bad}")
        return cls.model_validate(
            {"aspects": {a: ID_TO_LABEL[v] for a, v in zip(ASPECTS, vector, strict=True)}}
        )


def json_schema() -> dict[str, Any]:
    """JSON schema of a ``ReviewAspects`` object, written out for use in prompts.

    Every aspect is a required property with an enum of labels; evidence is optional with
    a length limit. This is flatter and clearer for an LLM than Pydantic's own schema.
    """
    return {
        "type": "object",
        "properties": {
            "aspects": {
                "type": "object",
                "properties": {a: {"type": "string", "enum": list(LABELS)} for a in ASPECTS},
                "required": list(ASPECTS),
                "additionalProperties": False,
            },
            "evidence": {
                "type": "object",
                "properties": {
                    a: {"type": "string", "maxLength": EVIDENCE_MAX_CHARS} for a in ASPECTS
                },
                "additionalProperties": False,
            },
        },
        "required": ["aspects"],
        "additionalProperties": False,
    }
