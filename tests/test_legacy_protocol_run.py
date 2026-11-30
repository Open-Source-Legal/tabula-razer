"""The 0.1.0b2 tools still behave as they did when the legacy protocol is on,
and the runner orders cells so they share one cached copy of a document."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from multihop_helpers import MULTIHOP_BUNDLE, extract, load_index, tool_results
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from oc_extract import BundleSource, EngineConfig, run_extraction
from oc_extract.constants import MAX_SEARCH_LIMIT, PROTOCOL_LEGACY
from oc_extract.index import DocumentIndex
from oc_extract.models import Annotation, Column, Document, ExtractionStatus
from oc_extract.sources import SourceError

QUESTION = Column(id="c", name="Law", query="Which law governs?", output_type="str")


async def legacy_tool(index, tool: str, args: dict[str, Any], **kwargs: Any) -> tuple[Any, Any]:
    record, script = await extract(
        index,
        QUESTION,
        [(tool, args), ("final_result", {"response": None})],
        protocol=PROTOCOL_LEGACY,
        **kwargs,
    )
    results = script.tool_results()
    return (results[0][1] if results else None), record


async def test_legacy_similarity_search_maps_hits_and_reports_failures(nda_index):
    async def semantic(query: str, limit: int):
        assert limit == 3
        return [("a-s3-1", 0.91), ("missing", 0.5), ("a-preamble", 0.4)]

    hits, record = await legacy_tool(
        nda_index, "similarity_search", {"query": "governing law", "k": 3}, semantic=semantic
    )
    assert [(hit["annotation_id"], hit["score"]) for hit in hits] == [("a-s3-1", 0.91), ("a-preamble", 0.4)]
    assert record.sources == ["a-s3-1", "a-preamble"]

    async def failing(query: str, limit: int):
        raise SourceError("embedding service down")

    result, _ = await legacy_tool(nda_index, "similarity_search", {"query": "law"}, semantic=failing)
    assert result == {"error": "similarity_search failed (embedding service down); use search_annotations."}

    async def denied(query: str, limit: int):
        raise PermissionError("forbidden")

    _, record = await legacy_tool(nda_index, "similarity_search", {"query": "law"}, semantic=denied)
    assert record.status is ExtractionStatus.FAILED and "PermissionError" in record.error


async def test_legacy_reads_are_unpaged_and_unscoped(nda_index):
    result, record = await legacy_tool(nda_index, "get_subtree_text", {"annotation_id": "a-s3"})
    assert result == {
        "annotation_id": "a-s3",
        "text": "3. Governing Law\n3.1 This Agreement shall be governed by the laws of the "
        "State of Delaware, without regard to its conflict of laws principles.",
        "truncated": False,
    }
    assert record.sources == ["a-s3"]
    result, _ = await legacy_tool(nda_index, "get_subtree_text", {"annotation_id": "nope"})
    assert "No annotation with id 'nope'" in result["error"]

    children = [
        Annotation(id=f"k{n:02d}", raw_text=f"Clause {n}.", structural=True, parent_id="root")
        for n in range(MAX_SEARCH_LIMIT + 4)
    ]
    root = Annotation(id="root", raw_text="Agreement", structural=True, long_description="The whole agreement.")
    index = DocumentIndex(Document(id="d", title="Big"), [root, *children], "Agreement text.")
    result, _ = await legacy_tool(index, "get_annotation", {"annotation_id": "root"})
    assert len(result["children"]) == MAX_SEARCH_LIMIT and result["more_children"] == 4
    assert result["long_description"] == "The whole agreement."


class FakeClaude(FunctionModel):
    """A scripted model that presents itself as one on the Anthropic API."""

    @property
    def system(self) -> str:
        return "anthropic"


async def test_cells_of_one_result_type_wait_for_the_first_to_cache_the_document(tmp_path):
    events: list[tuple[str, str]] = []
    source = BundleSource.from_path(MULTIHOP_BUNDLE)
    fieldset = await source.get_fieldset("fs-lease")
    types = {column.query: column.output_type for column in fieldset.columns}
    first_of_type: dict[str, str] = {}
    for column in fieldset.columns:
        first_of_type.setdefault(column.output_type, column.query)

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        question = next(
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        )
        events.append(("start", question))
        if first_of_type[types[question]] == question:
            # Long enough for every other cell to start, were it allowed to.
            await asyncio.sleep(0.05)
        events.append(("end", question))
        return ModelResponse(parts=[ToolCallPart("final_result", {"response": None})])

    model = FakeClaude(respond, model_name="claude-scripted")
    result = await run_extraction(
        source, extract_id="ex-lease", output_dir=tmp_path, config=EngineConfig(model=model)
    )
    assert result.failed_count == 0 and len(events) == 16
    for output_type, opener in first_of_type.items():
        others = [q for q, t in types.items() if t == output_type and q != opener]
        opened = events.index(("end", opener))
        assert all(events.index(("start", other)) > opened for other in others)
    # Cells of different result types do not wait for each other.
    starts = [question for kind, question in events[:3] if kind == "start"]
    assert len({types[question] for question in starts}) == 3
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["protocol"] == "multi_hop" and manifest["config"]["prompt_cache"] is True

    # Without a shared cached document the cells all start at once.
    events.clear()
    await run_extraction(
        source,
        extract_id="ex-lease",
        output_dir=tmp_path / "uncached",
        config=EngineConfig(model=model, prompt_cache=False),
        concurrency=8,
    )
    opener = first_of_type["float"]
    others = [q for q, t in types.items() if t == "float" and q != opener]
    assert any(events.index(("start", q)) < events.index(("end", opener)) for q in others)


async def test_the_scripted_helpers_expose_tool_results():
    record, script = await extract(
        load_index(), QUESTION, [("list_annotation_labels", {}), ("final_result", {"response": None})]
    )
    [(name, labels)] = tool_results(script.requests[-1][0])
    assert name == "list_annotation_labels" and labels["Table"] == 2
    assert record.status is ExtractionStatus.NOT_FOUND
