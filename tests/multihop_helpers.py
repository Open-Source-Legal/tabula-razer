"""Shared pieces for the multi-hop tests.

The documents are the checked-in multi-hop benchmark contracts, so the tests
exercise definitions, cross-references and schedules as real contracts write
them. ``Script`` is a scripted model that plays one tool call per turn and
keeps every request it saw, including the retry prompts ``ScriptedLLM``
does not expose.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from oc_extract.engine import DocumentContext, EngineConfig, extract_column
from oc_extract.index import DocumentIndex
from oc_extract.models import Annotation, Column, Document, ExtractionRecord

REPO = Path(__file__).resolve().parent.parent
MULTIHOP_DIR = REPO / "benchmarks" / "multihop"
MULTIHOP_BUNDLE = MULTIHOP_DIR / "bundle.json"
MULTIHOP_STEPS_BUNDLE = MULTIHOP_DIR / "bundle_steps.json"
MULTIHOP_GOLD = MULTIHOP_DIR / "gold.json"

LEASE = "doc-office-lease"
CREDIT = "doc-credit-agreement"
SERVICES = "doc-services-agreement"

#: Passages of the lease, quoted exactly.
BASE_RENT_DEFINITION = (
    '"Base Rent" means, for any Lease Year, the annual amount obtained by '
    "multiplying the Rentable Area of the Premises by the Annual Rate for that "
    "Lease Year."
)
PREMISES_AREA = "1.3 Rentable Area of the Premises. 12,500 rentable square feet."
RATE_YEAR_THREE = "3 | $34.50"
RENT_TABLE = "lease-060"
RENT_SCHEDULE_HEADING = "lease-059"
DEFINITIONS_HEADING = "lease-012"

BASE_RENT = Column(
    id="col-rent",
    name="Base Rent, year 3",
    query="What is the Base Rent, in dollars, for the third Lease Year?",
    output_type="float",
)

Turn = Union[tuple[str, dict[str, Any]], Callable[[list[ModelMessage]], tuple[str, dict[str, Any]]]]


def stored_document(document_id: str) -> dict[str, Any]:
    bundle = json.loads(MULTIHOP_BUNDLE.read_text(encoding="utf-8"))
    return next(d for d in bundle["documents"] if d["id"] == document_id)


def load_index(
    document_id: str = LEASE, *, annotations: bool = True, **kwargs: Any
) -> DocumentIndex:
    """An index over one benchmark contract, with or without its annotations."""
    stored = stored_document(document_id)
    return DocumentIndex(
        Document(id=stored["id"], title=stored["title"], file_type=stored["file_type"]),
        [Annotation.model_validate(a) for a in stored["annotations"]] if annotations else [],
        stored["text"],
        **kwargs,
    )


def final(
    response: Any,
    evidence: Any = None,
    reasoning: Any = None,
    steps: Any = None,
) -> tuple[str, dict[str, Any]]:
    """A ``final_result`` call under the multi-hop protocol."""
    args: dict[str, Any] = {"response": response}
    if evidence is not None:
        args["evidence"] = evidence
    if reasoning is not None:
        args["reasoning"] = reasoning
    if steps is not None:
        args["steps"] = steps
    return "final_result", args


@dataclass
class Script:
    """Plays ``turns`` in order (the last one repeats) and records requests."""

    turns: list[Turn]
    requests: list[tuple[list[ModelMessage], AgentInfo]] = field(default_factory=list)
    #: What the scripted model claims to support (e.g. thinking).
    profile: ModelProfile | None = None

    def model(self) -> FunctionModel:
        return FunctionModel(self._respond, model_name="scripted", profile=self.profile)

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append((list(messages), info))
        turn = self.turns[min(len(self.requests), len(self.turns)) - 1]
        if callable(turn):
            turn = turn(messages)
        tool, args = turn
        return ModelResponse(parts=[ToolCallPart(tool, args)])

    @property
    def info(self) -> AgentInfo:
        return self.requests[0][1]

    def user_content(self) -> list[Any]:
        """The content of every user prompt part of the first request, in order."""
        return [
            part.content
            for message in self.requests[0][0]
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ]

    def retry_prompts(self) -> list[str]:
        """Every retry message the model was sent, oldest first."""
        prompts = []
        for message in self.requests[-1][0]:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, RetryPromptPart):
                        prompts.append(part.model_response())
                    elif isinstance(part, ToolReturnPart) and part.outcome == "retried":
                        prompts.append(part.model_response_str())
        return prompts

    def tool_results(self) -> list[tuple[str, Any]]:
        return tool_results(self.requests[-1][0])


def tool_results(messages: list[ModelMessage]) -> list[tuple[str, Any]]:
    return [
        (part.tool_name, part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


async def extract(
    index: DocumentIndex,
    column: Column,
    turns: list[Turn],
    *,
    semantic: Any = None,
    profile: ModelProfile | None = None,
    **config: Any,
) -> tuple[ExtractionRecord, Script]:
    script = Script(turns, profile=profile)
    record = await extract_column(
        DocumentContext(document=index.document, index=index, semantic_search=semantic),
        column,
        fieldset_id="fs-multihop",
        config=EngineConfig(model=script.model(), **config),
    )
    return record, script


async def call_tool(
    index: DocumentIndex,
    tool: str,
    args: dict[str, Any],
    *,
    column: Column = BASE_RENT,
    **config: Any,
) -> tuple[Any, ExtractionRecord, Script]:
    """Run one tool call through a multi-hop cell and return its result."""
    record, script = await extract(index, column, [(tool, args), final(None)], **config)
    results = [content for name, content in script.tool_results() if name == tool]
    return results[0], record, script
