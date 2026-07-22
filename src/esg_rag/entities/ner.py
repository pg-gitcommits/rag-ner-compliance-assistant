"""Baseline generic NER via spaCy -- free, local, fixed category set
(ORG, GPE, DATE, CARDINAL, ...). See Phase 3 Lesson 1/2 for why this is
paired with, not a replacement for, LLM structured extraction."""

from dataclasses import dataclass
from functools import lru_cache

import spacy

MODEL_NAME = "en_core_web_lg"


@dataclass
class Entity:
    text: str
    label: str  # spaCy's category, e.g. "ORG", "GPE", "DATE"


@lru_cache(maxsize=1)
def _nlp():
    return spacy.load(MODEL_NAME)


def extract_generic_entities(text: str) -> list[Entity]:
    doc = _nlp()(text)
    return [Entity(text=ent.text, label=ent.label_) for ent in doc.ents]
