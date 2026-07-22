"""Domain-specific structured extraction via Claude's structured outputs.

Unlike phase 2's citations (which can't be combined with structured
outputs in one call), this asks the model to quote its own supporting
evidence, then verifies that quote actually appears in the source chunk --
a manual stand-in for citation-style grounding. See Phase 3 Lesson 3.
"""

from pydantic import BaseModel, Field

import anthropic

import esg_rag.config  # noqa: F401 -- ensures .env is loaded before the client below reads ANTHROPIC_API_KEY

MODEL = "claude-sonnet-5"

_client = anthropic.Anthropic()


class ExtractedEntities(BaseModel):
    certification_body: str | None = Field(
        None, description="Organization that certifies/accredits compliance, if mentioned"
    )
    emissions_threshold_value: float | None = Field(
        None,
        description="A numeric compliance/reporting limit (e.g. an emissions cap) -- "
        "NOT a time period or duration",
    )
    emissions_threshold_unit: str | None = Field(
        None, description="Unit for the threshold value, e.g. 'tonnes CO2 equivalent per year'"
    )
    methodology: str | None
    region: str | None
    evidence: str | None  # verbatim quote from the chunk supporting the above


def extract_entities(chunk_text: str) -> tuple[ExtractedEntities, bool]:
    """Returns (extracted entities, evidence_verified).

    evidence_verified is False if the model's quoted evidence isn't
    actually a substring of chunk_text -- a signal the extraction may be
    fabricated rather than grounded.
    """
    response = _client.messages.parse(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    "Extract the following fields from this text if present; "
                    "leave a field null if it is not explicitly stated. Quote "
                    "the exact sentence(s) supporting your extraction in the "
                    "evidence field -- but if no field could be extracted, "
                    "leave evidence null too.\n\n"
                    f"TEXT:\n{chunk_text}"
                ),
            }
        ],
        output_format=ExtractedEntities,
    )

    entities = response.parsed_output

    # Enforce in code rather than trust the prompt: if nothing was actually
    # extracted, the evidence quote isn't supporting anything -- drop it.
    other_fields = (
        entities.certification_body,
        entities.emissions_threshold_value,
        entities.emissions_threshold_unit,
        entities.methodology,
        entities.region,
    )
    if all(f is None for f in other_fields):
        entities.evidence = None

    evidence_verified = bool(entities.evidence) and _normalize(entities.evidence) in _normalize(
        chunk_text
    )
    return entities, evidence_verified


def _normalize(s: str) -> str:
    return " ".join(s.split())
