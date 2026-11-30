"""The gold file an extraction run is scored against.

One item per (document, column) cell::

    {
      "name": "my benchmark",
      "items": [{
        "id": "q1",
        "document_id": "doc-1",
        "column_id": "col-rent",
        "question": "What is the Base Rent for the third Lease Year?",
        "answer": 431250.0,
        "answer_type": "number",        # number | bool | string | span | list | null
        "tolerance": 0.0005,            # relative, numbers only
        "aliases": ["$431,250"],        # other accepted strings
        "evidence": [{"start": 812, "end": 931, "text": "...", "role": "definition"}],
        "steps": [{"question": "...", "output_type": "float", "answer": 34.5}]
      }]
    }

``evidence`` spans are character offsets into the document text the bundle
serves. ``answer: null`` with ``answer_type: "null"`` marks a question whose
answer is not in the document, so the right outcome is ``not_found``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

AnswerType = Literal["number", "bool", "string", "span", "list", "null"]


class GoldEvidence(BaseModel):
    """A passage that supports the answer: ``text[start:end]``."""

    model_config = ConfigDict(extra="forbid")

    start: int
    end: int
    text: str = ""
    role: str | None = None


class GoldStep(BaseModel):
    """The expected value of one declared hop."""

    model_config = ConfigDict(extra="forbid")

    question: str = ""
    output_type: str = "str"
    answer: Any = None


class GoldItem(BaseModel):
    """The expected outcome of one (document, column) cell."""

    model_config = ConfigDict(extra="forbid")

    id: str
    document_id: str
    column_id: str
    question: str = ""
    answer: Any = None
    answer_type: AnswerType = "string"
    #: Relative tolerance for ``number`` answers.
    tolerance: float | None = None
    aliases: list[str] = Field(default_factory=list)
    evidence: list[GoldEvidence] = Field(default_factory=list)
    steps: list[GoldStep] = Field(default_factory=list)

    @property
    def expects_answer(self) -> bool:
        """False when the right outcome is "not in this document"."""
        return self.answer_type != "null" and self.answer is not None


class GoldFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = ""
    description: str = ""
    items: list[GoldItem] = Field(default_factory=list)

    @classmethod
    def from_path(cls, path: str | Path) -> GoldFile:
        """Load a gold file.

        Raises:
            ValueError: the file cannot be read or is not a gold file.
        """
        try:
            raw: Any = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls.model_validate(raw)
        except (OSError, ValueError, ValidationError) as exc:
            raise ValueError(f"Cannot load gold file {path}: {exc}") from exc
