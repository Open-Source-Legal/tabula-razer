"""Relationships: structure from relationship JSON, and links the agent follows."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from fake_opencontracts import RELAY_MAX_LIMIT, TOKEN, FakeOpenContracts
from oc_export_fixture import CORPUS_ID, export_data, write_fieldsets, write_zip
from pydantic import ValidationError
from scripted_llm import Answer, Call, ScriptedLLM

from oc_extract.cli import EXIT_OK, main
from oc_extract.engine import DocumentContext, EngineConfig, extract_column
from oc_extract.index import DocumentIndex
from oc_extract.models import Annotation, Column, Document, Relationship
from oc_extract.prompts import build_system_prompt
from oc_extract.sources import (
    BundleSource,
    DocumentSelection,
    OpenContractsGraphQLSource,
    SourceError,
)
from oc_extract.sources.bundle import (
    Bundle,
    BundleAnnotation,
    BundleDocument,
    BundleRelationship,
)
from oc_extract.sources.oc_export import OpenContractsExportSource
from oc_extract.tools import ExtractionDeps, build_tools

TEXT = Document(id="d", title="MSA", file_type="text/plain")


async def run_tool(index: DocumentIndex, tool: str, args: dict[str, Any]) -> tuple[Any, ExtractionDeps]:
    """Run one tool through a real agent loop, relationships tool included."""
    from typing import Optional

    from pydantic_ai import Agent, ToolOutput

    captured: list[Any] = []

    def record(results: Any) -> None:
        captured.append(results.last(tool))

    llm = ScriptedLLM({"": [Call(tool, args), Answer(record)]})
    deps = ExtractionDeps(index=index)
    agent = Agent(
        llm.model(),
        output_type=ToolOutput(Optional[str], name="final_result"),
        deps_type=ExtractionDeps,
        tools=build_tools(semantic_search=False, relationships=index.has_relationships),
    )
    await agent.run("extract", deps=deps)
    return captured[0], deps
BODY = "1. Definitions Term means the thing. 2. Use The Term applies."


def ann(id: str, text: str, **kwargs: Any) -> Annotation:
    return Annotation(id=id, raw_text=text, **kwargs)


def rel(id: str, label: str, sources: list[str], targets: list[str]) -> Relationship:
    return Relationship(
        id=id,
        label=label,
        source_annotation_ids=tuple(sources),
        target_annotation_ids=tuple(targets),
    )


SECTIONS = [
    ann("h1", "1. Definitions", structural=True),
    ann("p1", "Term means the thing.", structural=True),
    ann("h2", "2. Use", structural=True),
    ann("p2", "The Term applies.", structural=True),
]


# ----------------------------------------------------------------------
# Hierarchy
# ----------------------------------------------------------------------


def test_parent_child_relationships_build_the_tree_without_parent_ids():
    relationships = [
        rel("r1", "OC_PARENT_CHILD", ["h1"], ["p1"]),
        rel("r2", "OC_PARENT_CHILD", ["h2"], ["p2"]),
    ]
    index = DocumentIndex(TEXT, SECTIONS, BODY, relationships=relationships)
    assert index.parent("p1").id == "h1"
    assert [c.id for c in index.children("h2")] == ["p2"]
    assert [(d, a.id) for d, a in index.outline()] == [
        (0, "h1"), (1, "p1"), (0, "h2"), (1, "p2")
    ]
    assert index.subtree_text("h1") == ("1. Definitions\nTerm means the thing.", False)
    # Without the relationships the same annotations are flat.
    flat = DocumentIndex(TEXT, SECTIONS, BODY)
    assert flat.parent("p1") is None


def test_parent_id_wins_then_the_first_relationship_listed():
    annotations = [
        ann("a", "a"), ann("b", "b"), ann("c", "c"), ann("p", "p", parent_id="a"),
        ann("q", "q"),
    ]
    relationships = [
        rel("r1", "OC_PARENT_CHILD", ["b"], ["p", "q"]),
        rel("r2", "OC_PARENT_CHILD", ["c"], ["q"]),
    ]
    index = DocumentIndex(TEXT, annotations, "a b c p q", relationships=relationships)
    assert index.parent("p").id == "a"  # parent_id beats a relationship
    assert index.parent("q").id == "b"  # the first relationship listed wins
    # The losing candidates stay visible as relationships.
    assert [(r.id, role) for r, role in index.relationships_of("q")] == [
        ("r1", "target"),
        ("r2", "target"),
    ]


def test_other_labels_shape_the_tree_only_when_named():
    relationships = [rel("r1", "CONTAINS", ["h1"], ["p1"])]
    assert DocumentIndex(TEXT, SECTIONS, BODY, relationships=relationships).parent("p1") is None
    named = DocumentIndex(
        TEXT,
        SECTIONS,
        BODY,
        relationships=relationships,
        hierarchy_labels=("OC_PARENT_CHILD", "CONTAINS"),
    )
    assert named.parent("p1").id == "h1"


def test_subtree_groups_are_a_last_resort():
    tree = [ann("s", "s"), ann("a", "a"), ann("b", "b"), ann("c", "c")]
    groups = [
        rel("g-s", "OC_SUBTREE_GROUP", ["s"], ["a", "b", "c"]),
        rel("g-a", "OC_SUBTREE_GROUP", ["a"], ["b"]),
    ]
    index = DocumentIndex(TEXT, tree, "s a b c", relationships=groups)
    # The smallest group holding a node names its parent.
    assert index.parent("b").id == "a"
    assert index.parent("a").id == "s" and index.parent("c").id == "s"
    # Derived rows are structure, not links for the agent.
    assert index.relationships_of("b") == []
    assert not index.has_relationships
    # Any real hierarchy makes the groups irrelevant.
    with_parent = [*tree[:3], ann("c", "c", parent_id="b")]
    index = DocumentIndex(TEXT, with_parent, "s a b c", relationships=groups)
    assert index.parent("b") is None and index.parent("c").id == "b"


def test_a_truncated_subtree_group_never_names_a_non_ancestor():
    # Real tree: s -> a -> c. The server caps groups at 500 descendants;
    # here a's group lost c, so c can only attach to its other ancestor.
    tree = [ann("s", "s"), ann("a", "a"), ann("c", "c"), ann("x", "x")]
    groups = [
        rel("g-s", "OC_SUBTREE_GROUP", ["s"], ["a", "c"]),
        rel("g-a", "OC_SUBTREE_GROUP", ["a"], []),
    ]
    index = DocumentIndex(TEXT, tree, "s a c x", relationships=groups)
    assert index.parent("c").id == "s"  # skips a level, still an ancestor
    assert index.parent("x") is None


def test_cyclic_relationships_are_broken():
    relationships = [
        rel("r1", "OC_PARENT_CHILD", ["a"], ["b"]),
        rel("r2", "OC_PARENT_CHILD", ["b"], ["a"]),
    ]
    index = DocumentIndex(TEXT, [ann("a", "a"), ann("b", "b")], "a b", relationships=relationships)
    assert len(index.annotations) == 2  # traversal terminates
    assert sum(index.parent(i) is None for i in ("a", "b")) == 1


def test_relationships_are_scoped_to_the_document_and_deduplicated():
    relationships = [
        rel("r1", "REFERENCES", ["p2"], ["p1"]),
        rel("r1", "REFERENCES", ["p2"], ["p1"]),
        rel("r2", "REFERENCES", ["elsewhere"], ["also-elsewhere"]),
        rel("r3", "REFERENCES", ["p1", "p1"], ["outside"]),
    ]
    index = DocumentIndex(TEXT, SECTIONS, BODY, relationships=relationships)
    assert [r.id for r in index.relationships] == ["r1", "r3"]
    assert [(r.id, role) for r, role in index.relationships_of("p1")] == [
        ("r1", "target"),
        ("r3", "source"),
    ]
    assert index.has_relationships


# ----------------------------------------------------------------------
# The agent
# ----------------------------------------------------------------------


@pytest.fixture
def linked_index() -> DocumentIndex:
    relationships = [
        rel("r-def", "DEFINES", ["p1"], ["p2", "other-doc-annotation"]),
        rel("r-ref", "REFERENCES", ["h2"], ["p1"]),
    ]
    return DocumentIndex(TEXT, SECTIONS, BODY, relationships=relationships)


async def test_related_annotations_follow_links_both_ways_and_cite(linked_index):
    result, deps = await run_tool(
        linked_index, "get_related_annotations", {"annotation_id": "p1"}
    )
    assert [(r["relationship_id"], r["label"], r["role"]) for r in result["relationships"]] == [
        ("r-def", "DEFINES", "source"),
        ("r-ref", "REFERENCES", "target"),
    ]
    defines, references = result["relationships"]
    assert defines["related"][0]["annotation_id"] == "p2"
    assert defines["related"][0]["text"] == "The Term applies."
    assert defines["related"][1] == {
        "annotation_id": "other-doc-annotation",
        "in_document": False,
    }
    assert references["related"][0]["annotation_id"] == "h2"
    assert deps.cited_annotation_ids == ["p2", "h2"]

    filtered, _ = await run_tool(
        linked_index, "get_related_annotations", {"annotation_id": "p1", "label": "ref"}
    )
    assert [r["relationship_id"] for r in filtered["relationships"]] == ["r-ref"]
    unknown, _ = await run_tool(
        linked_index, "get_related_annotations", {"annotation_id": "nope"}
    )
    assert "error" in unknown


async def test_summaries_count_relationships(linked_index):
    p1, _ = await run_tool(linked_index, "get_annotation", {"annotation_id": "p1"})
    assert p1["relationship_count"] == 2
    h1, _ = await run_tool(linked_index, "get_annotation", {"annotation_id": "h1"})
    assert "relationship_count" not in h1


async def test_many_related_annotations_are_capped(linked_index):
    from oc_extract.constants import MAX_SEARCH_LIMIT

    targets = [f"t{i}" for i in range(MAX_SEARCH_LIMIT + 3)]
    index = DocumentIndex(
        TEXT, SECTIONS, BODY, relationships=[rel("r", "LISTS", ["p1"], targets)]
    )
    result, _ = await run_tool(index, "get_related_annotations", {"annotation_id": "p1"})
    [entry] = result["relationships"]
    assert len(entry["related"]) == MAX_SEARCH_LIMIT
    assert entry["more_related"] == 3


def test_the_tool_and_prompt_appear_only_with_relationships():
    names = lambda tools: [t.name for t in tools]  # noqa: E731
    assert "get_related_annotations" not in names(build_tools(semantic_search=False))
    assert "get_related_annotations" in names(
        build_tools(semantic_search=False, relationships=True)
    )
    plain = build_system_prompt(TEXT, semantic_search=False)
    linked = build_system_prompt(TEXT, semantic_search=False, relationships=True)
    assert "get_related_annotations" not in plain
    assert "get_related_annotations" in linked
    assert linked.replace(linked[linked.index("   RELATIONSHIPS"):linked.index("3. RESOLVE")], "") == plain


async def test_a_run_cites_what_it_followed(linked_index):
    llm = ScriptedLLM(
        {
            "": [
                Call("get_related_annotations", {"annotation_id": "p1"}),
                Answer("The Term applies."),
            ]
        }
    )
    record = await extract_column(
        DocumentContext(TEXT, linked_index),
        Column(id="c", name="Use", query="Where is the Term used?"),
        fieldset_id="f",
        config=EngineConfig(model=llm.model()),
    )
    assert record.sources == ["p2", "h2"]
    assert record.grounding[0].annotation_ids[0] == "p2"
    tools = [t.name for t in llm.calls[0][1].function_tools]
    assert "get_related_annotations" in tools


# ----------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------


def _bundle(*relationships: BundleRelationship, extra: int = 0) -> Bundle:
    return Bundle(
        documents=[
            BundleDocument(
                id="msa",
                text=BODY,
                file_type="text/plain",
                corpus_ids=["c"],
                annotations=[
                    BundleAnnotation(**a.model_dump(exclude_none=True)) for a in SECTIONS
                ]
                + [BundleAnnotation(id=f"t{i}", raw_text="x") for i in range(extra)],
                relationships=list(relationships),
            )
        ]
    )


async def test_bundle_relationships_are_scoped_by_corpus():
    source = BundleSource(
        _bundle(
            BundleRelationship(id="r1", label="OC_PARENT_CHILD", source_annotation_ids=("h1",), target_annotation_ids=("p1",)),
            BundleRelationship(id="r2", label="REFERENCES", source_annotation_ids=("p2",), target_annotation_ids=("p1",), corpus_id="other"),
        )
    )
    in_c = await source.get_relationships(Document(id="msa"), "c")
    assert [r.id for r in in_c] == ["r1"] and isinstance(in_c[0], Relationship)
    assert [r.id for r in await source.get_relationships(Document(id="msa"), "other")] == ["r1", "r2"]
    context = await DocumentContext.load(source, Document(id="msa", file_type="text/plain"), "c")
    assert context.index.parent("p1").id == "h1"


@pytest.mark.parametrize(
    "document",
    [
        {"id": "d", "annotations": [{"id": "a", "rawText": "camelCase is not a bundle key"}]},
        {"id": "d", "relationships": [{"id": "r", "relationshipLabel": "X"}]},
    ],
)
def test_bundles_reject_unknown_annotation_and_relationship_keys(document):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Bundle.model_validate({"documents": [document]})


def test_bundles_reject_unknown_column_keys():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Bundle.model_validate(
            {"fieldsets": [{"id": "f", "name": "F", "columns": [{"id": "c", "name": "C", "outputType": "int"}]}]}
        )


async def test_export_relationships_from_document_set_and_corpus(tmp_path):
    source = OpenContractsExportSource.from_paths(write_zip(tmp_path), write_fieldsets(tmp_path))
    [nda] = await source.list_documents(DocumentSelection(document_ids=("nda.pdf",)))
    relationships = {r.id: r for r in await source.get_relationships(nda, CORPUS_ID)}
    assert sorted(relationships) == ["r-corpus", "r-ref", "sg-3"]
    assert relationships["r-ref"] == Relationship(
        id="r-ref",
        label="REFERENCES",
        source_annotation_ids=("102",),
        target_annotation_ids=("101", "999"),
    )
    assert relationships["sg-3"].label == "OC_SUBTREE_GROUP" and relationships["sg-3"].structural
    # The corpus-level link from nda.pdf to notes.txt reaches both documents.
    [notes] = await source.list_documents(DocumentSelection(document_ids=("notes.txt",)))
    assert [r.id for r in await source.get_relationships(notes, CORPUS_ID)] == ["r-corpus"]
    index = (await DocumentContext.load(source, nda, CORPUS_ID)).index
    assert [(r.id, role) for r, role in index.relationships_of("101")] == [("r-ref", "target")]


async def test_export_hierarchy_from_parent_child_rows_when_parent_ids_are_absent():
    data = export_data()
    structural_set = data["structural_annotation_sets"]["sha-nda"]
    for annotation in structural_set["structural_annotations"]:
        annotation["parent_id"] = None
    structural_set["structural_relationships"] = [
        {"id": "pc-1", "relationshipLabel": "OC_PARENT_CHILD", "source_annotation_ids": ["s-1"], "target_annotation_ids": ["s-1-p"]},
        {"id": "pc-2", "relationshipLabel": "OC_PARENT_CHILD", "source_annotation_ids": ["s-2"], "target_annotation_ids": ["s-2-p"]},
        {"source_annotation_ids": ["s-3"], "target_annotation_ids": ["s-3-p"], "label": "OC_PARENT_CHILD"},
    ]
    source = OpenContractsExportSource(data, [])
    [nda] = await source.list_documents(DocumentSelection(document_ids=("nda.pdf",)))
    index = (await DocumentContext.load(source, nda, None)).index
    assert {a.id: index.parent(a.id).id for a in index.annotations if index.parent(a.id)} == {
        "s-1-p": "s-1",
        "s-2-p": "s-2",
        "s-3-p": "s-3",
        "102": "s-3",  # labelled_text keeps its own parent_id
    }
    relationships = await source.get_relationships(nda, None)
    assert "set:sha-nda#relationship-2" in [r.id for r in relationships]


def _graphql(server: FakeOpenContracts) -> OpenContractsGraphQLSource:
    return OpenContractsGraphQLSource(
        "http://contracts.test",
        token=TOKEN,
        http_client=server.client(),
        media_transport=server.transport(),
        retry_backoff=0,
    )


async def test_graphql_pages_every_endpoint_and_skips_subtree_groups():
    targets = [f"t{i}" for i in range(2 * RELAY_MAX_LIMIT + 37)]
    server = FakeOpenContracts(
        _bundle(
            BundleRelationship(id="r-many", label="LISTS", source_annotation_ids=("p1",), target_annotation_ids=tuple(targets)),
            BundleRelationship(id="g", label="OC_SUBTREE_GROUP", source_annotation_ids=("h1",), target_annotation_ids=tuple(targets)),
            BundleRelationship(id="r-pc", label="OC_PARENT_CHILD", source_annotation_ids=("h1",), target_annotation_ids=("p1",), structural=True),
            extra=len(targets),
        )
    )
    async with _graphql(server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        relationships = await source.get_relationships(document, None)
    gid = lambda kind, i: server.gid(kind, i)  # noqa: E731
    by_id = {r.id: r for r in relationships}
    assert sorted(by_id) == sorted([gid("RelationshipType", "r-many"), gid("RelationshipType", "r-pc")])
    many = by_id[gid("RelationshipType", "r-many")]
    assert many.target_annotation_ids == tuple(gid("AnnotationType", t) for t in targets)
    assert many.source_annotation_ids == (gid("AnnotationType", "p1"),)
    assert by_id[gid("RelationshipType", "r-pc")].structural
    pages = [n for n, _ in server.operations if n == "OcExtractRelationshipEndpoints"]
    assert len(pages) == 2  # 237 targets: one first page plus two more


async def test_graphql_relationships_reach_the_index_and_failures_degrade(caplog):
    server = FakeOpenContracts(
        _bundle(BundleRelationship(id="r-pc", label="OC_PARENT_CHILD", source_annotation_ids=("h1",), target_annotation_ids=("p1",)))
    )
    async with _graphql(server) as source:
        [document] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        index = (await DocumentContext.load(source, document, None)).index
        assert index.parent(server.gid("AnnotationType", "p1")).id == server.gid("AnnotationType", "h1")

        async def broken(*_: Any, **__: Any) -> Any:
            raise SourceError("relationship service unavailable")

        source.get_relationships = broken  # type: ignore[method-assign]
        with caplog.at_level(logging.WARNING):
            index = (await DocumentContext.load(source, document, None)).index
    assert "No relationships for document" in caplog.text
    assert len(index) == len(SECTIONS) and index.relationships == []


async def test_graphql_paging_that_does_not_advance_is_an_error():
    source = OpenContractsGraphQLSource("http://contracts.test", token=TOKEN)
    stuck = {"edges": [], "pageInfo": {"hasNextPage": True, "endCursor": None}}
    with pytest.raises(SourceError, match="did not advance"):
        await source._endpoints("r", "targetAnnotations", stuck)
    await source.aclose()


def test_cli_hierarchy_labels_are_recorded(tmp_path, capsys):
    args = [
        "run", "--oc-export", str(write_zip(tmp_path)),
        "--fieldsets", str(write_fieldsets(tmp_path)), "--fieldset", "fs-nda",
        "--corpus", CORPUS_ID, "--model", "test", "--output-dir", str(tmp_path / "out"),
        "--hierarchy-label", "CONTAINS", "--hierarchy-label", "OC_PARENT_CHILD",
    ]
    assert main(args) == EXIT_OK
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["hierarchy_labels"] == ["OC_PARENT_CHILD", "CONTAINS"]


# ----------------------------------------------------------------------
# Document relationships (document → document, with ``data`` JSON)
# ----------------------------------------------------------------------

from oc_extract.constants import MAX_RELATIONSHIP_DATA_CHARS  # noqa: E402
from oc_extract.models import DocumentRelationship  # noqa: E402
from oc_extract.sources.bundle import BundleDocumentRelationship  # noqa: E402

PAYLOAD = {
    "effective": "2025-03-03",
    "sections": ["2.1", "§ 4"],
    "nested": {"amount": 1.5, "approved": True, "note": None},
}


def _linked_bundle(**extra: Any) -> Bundle:
    return Bundle(
        documents=[
            BundleDocument(id="msa", title="MSA", text=BODY, file_type="text/plain", corpus_ids=["c", "other"]),
            BundleDocument(id="amendment", title="Amendment 1", text="Amends the MSA.", corpus_ids=["c"]),
        ],
        document_relationships=[
            BundleDocumentRelationship(
                id="dr-1",
                label="AMENDS",
                source_document_id="amendment",
                target_document_id="msa",
                data=PAYLOAD,
            ),
            BundleDocumentRelationship(
                id="dr-2",
                relationship_type="NOTES",
                source_document_id="msa",
                target_document_id="amendment",
                data="Check clause 4 against the amendment.",
                corpus_id="other",
            ),
        ],
        **extra,
    )


async def test_bundle_document_relationships_keep_data_verbatim():
    source = BundleSource(_linked_bundle())
    [link] = await source.get_document_relationships(Document(id="msa"), "c")
    assert link == DocumentRelationship(
        id="dr-1",
        label="AMENDS",
        source_document_id="amendment",
        target_document_id="msa",
        source_document_title="Amendment 1",
        target_document_title="MSA",
        data=PAYLOAD,
    )
    in_other = await source.get_document_relationships(Document(id="msa"), "other")
    assert [l.id for l in in_other] == ["dr-1", "dr-2"]
    assert in_other[1].relationship_type == "NOTES"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Bundle.model_validate(
            {"document_relationships": [{"id": "x", "source_document_id": "a", "target_document_id": "b", "notes": ""}]}
        )


async def test_graphql_document_relationships_keep_data_verbatim():
    bundle = _linked_bundle()
    server = FakeOpenContracts(bundle)
    async with _graphql(server) as source:
        [msa] = await source.list_documents(DocumentSelection(document_ids=("1",)))
        links = await source.get_document_relationships(msa, None)
        scoped = await source.get_document_relationships(
            msa, server.gid("CorpusType", "other")
        )
    assert [l.label for l in links] == ["AMENDS"]
    [link] = links
    assert link.data == PAYLOAD  # GenericScalar JSON, untouched
    assert link.source_document_id == server.gid("DocumentType", "amendment")
    assert link.target_document_id == server.gid("DocumentType", "msa")
    assert (link.source_document_title, link.target_document_title) == ("Amendment 1", "MSA")
    assert [l.relationship_type for l in scoped] == ["RELATIONSHIP", "NOTES"]
    assert scoped[1].data == "Check clause 4 against the amendment."


async def test_the_agent_reads_document_relationships():
    source = BundleSource(_linked_bundle())
    context = await DocumentContext.load(source, Document(id="msa", title="MSA", file_type="text/plain"), "other")
    index = context.index
    assert len(index.document_relationships) == 2
    result, deps = await run_document_tool(index)
    outgoing = {r["relationship_id"]: r for r in result["relationships"]}
    assert outgoing["dr-1"] == {
        "relationship_id": "dr-1",
        "type": "RELATIONSHIP",
        "label": "AMENDS",
        "direction": "incoming",
        "other_document_id": "amendment",
        "other_document_title": "Amendment 1",
        "data": PAYLOAD,
    }
    assert outgoing["dr-2"]["direction"] == "outgoing"
    assert outgoing["dr-2"]["data"] == "Check clause 4 against the amendment."
    assert deps.cited_annotation_ids == []  # documents, not annotations


async def test_large_relationship_data_is_cut_short_for_the_agent():
    big = {"text": "x" * (MAX_RELATIONSHIP_DATA_CHARS * 2)}
    index = DocumentIndex(
        TEXT,
        SECTIONS,
        BODY,
        document_relationships=[
            DocumentRelationship(id="dr", source_document_id="d", target_document_id="e", data=big)
        ],
    )
    result, _ = await run_document_tool(index)
    [entry] = result["relationships"]
    assert entry["data_truncated"] is True
    assert len(entry["data"]) == MAX_RELATIONSHIP_DATA_CHARS
    assert index.document_relationships[0].data == big  # the model keeps it all


def test_document_relationship_tool_and_prompt_appear_only_with_links():
    names = [t.name for t in build_tools(semantic_search=False, document_relationships=True)]
    assert "get_document_relationships" in names
    assert "get_document_relationships" not in [t.name for t in build_tools(semantic_search=False)]
    assert "get_document_relationships" in build_system_prompt(
        TEXT, semantic_search=False, document_relationships=True
    )


async def test_unreadable_document_relationships_degrade(caplog):
    source = BundleSource(_linked_bundle())

    async def broken(*_: Any, **__: Any) -> Any:
        raise SourceError("document relationships unavailable")

    source.get_document_relationships = broken  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        context = await DocumentContext.load(source, Document(id="msa"), "c")
    assert "No document relationships for document msa" in caplog.text
    assert context.index.document_relationships == []


async def test_exports_carry_no_document_relationships(tmp_path):
    source = OpenContractsExportSource.from_paths(write_zip(tmp_path), write_fieldsets(tmp_path))
    [nda] = await source.list_documents(DocumentSelection(document_ids=("nda.pdf",)))
    assert await source.get_document_relationships(nda, CORPUS_ID) == []


async def run_document_tool(index: DocumentIndex) -> tuple[Any, ExtractionDeps]:
    from typing import Optional

    from pydantic_ai import Agent, ToolOutput

    captured: list[Any] = []
    llm = ScriptedLLM(
        {"": [Call("get_document_relationships", {}), Answer(lambda r: captured.append(r.last()))]}
    )
    deps = ExtractionDeps(index=index)
    agent = Agent(
        llm.model(),
        output_type=ToolOutput(Optional[str], name="final_result"),
        deps_type=ExtractionDeps,
        tools=build_tools(semantic_search=False, document_relationships=True),
    )
    await agent.run("extract", deps=deps)
    return captured[0], deps
