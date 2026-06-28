"""Assemble the semantic (text) view of a market record.

Concatenates the configured natural-language fields into a single string that a
text encoder (e.g. a HF transformer) embeds. Tokenization is left to the model
side so the Dataset stays framework-light, but a helper is provided.
"""
from __future__ import annotations

from typing import Sequence
import re

from .schema import MarketRecord

DEFAULT_FIELDS = ("question", "description", "category", "tags")
_WS = re.compile(r"\s+")


def _clean(s: str) -> str:
    return _WS.sub(" ", (s or "").strip())


def build_text(
    record: MarketRecord,
    fields: Sequence[str] = DEFAULT_FIELDS,
    max_chars: int = 2000,
) -> str:
    """Render a record's semantic fields into one prompt-like string.

    Example:
        "Question: Will X happen by 2026? Category: Politics.
         Tags: election, us-politics. Description: <resolution criteria...>"
    """
    parts: list[str] = []
    for f in fields:
        if f == "tags":
            if record.tags:
                parts.append("Tags: " + ", ".join(_clean(t) for t in record.tags if t))
        elif f == "question":
            if record.question:
                parts.append("Question: " + _clean(record.question))
        elif f == "category":
            if record.category:
                parts.append("Category: " + _clean(record.category))
        elif f == "description":
            if record.description:
                parts.append("Description: " + _clean(record.description))
        else:
            val = getattr(record, f, "")
            if val:
                parts.append(f"{f.capitalize()}: " + _clean(str(val)))
    text = " ".join(parts)
    return text[:max_chars]


def make_tokenizer(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Lazily build a HF tokenizer. Imported here so torch/transformers stay optional."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)
