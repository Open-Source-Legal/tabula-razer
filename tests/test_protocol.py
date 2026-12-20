"""The multi-hop protocol, the legacy switch, declared hops, prompt layout and
model settings, with a scripted model."""

from __future__ import annotations

import hashlib
import inspect
import json

import pytest
from multihop_helpers import (
    BASE_RENT,
    MULTIHOP_STEPS_BUNDLE,
    PREMISES_AREA,
    RATE_YEAR_THREE,
    extract,
    final,
    load_index,
)
from pydantic import ValidationError
from pydantic_ai.messages import CachePoint
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.anthropic import AnthropicProvider

from oc_extract import tools as tools_module
from oc_extract.constants import (
    EXTRACT_DEFAULT_TEMPERATURE,
    FAILURE_MODE_INVALID_COLUMN,
    PROTOCOL_LEGACY,
    PROTOCOL_MULTI_HOP,
)
from oc_extract.engine import DocumentContext, EngineConfig, _model_settings
from oc_extract.index import DocumentIndex
from oc_extract.llm import (
    is_anthropic_api_model,
    prepare_model,
    reasoning_settings,
    rejects_sampling_settings,
)
from oc_extract.models import Annotation, Column, ColumnStep, Document, ExtractionStatus
from oc_extract.prompts import (
    UNTRUSTED_CONTENT_NOTICE,
    build_extraction_prompt,
    build_prompt_parts,
    build_system_prompt,
)
from oc_extract.runner import cache_groups, shares_cached_document
from oc_extract.sources.bundle import BundleSource
from oc_extract.sources.oc_export import load_fieldsets
from oc_extract.tools import build_tools

NDA = Document(id="doc-1", title="Mutual NDA")
#: sha256 of what 0.1.0b2 produced for the same arguments.
LEGACY_SYSTEM_PLAIN = "80702ed99e650a427cc868e46df5020f0cb391120b29fa5146d19ea9113018f5"
LEGACY_SYSTEM_FULL = "186ae4c5f11551d75baae228d21ccc6ddac55779634220cf17442ab7d918d828"
LEGACY_USER = "37f1e3ac74f6c94aa309c0c2051dca823ff35b73bf399309388d0fa3e22b8a8b"
LEGACY_TOOLS = "91f1d3dd84eeec82c961c5491afd2e88eb1366210d5b67a73243050707124b15"
LEGACY_TOOL_NAMES = [
    "similarity_search",
    "search_annotations",
    "get_document_outline",
    "get_annotation",
    "get_subtree_text",
    "get_related_annotations",
    "get_document_relationships",
    "list_annotation_labels",
    "load_document_text",
]
MULTI_HOP_TOOL_NAMES = [
    "similarity_search",
    "search_annotations",
    "find_definition",
    "resolve_reference",
    "search_text",
    "get_document_outline",
    "get_annotation",
    "get_subtree_text",
    "read_table",
    "get_related_annotations",
    "get_document_relationships",
    "list_annotation_labels",
    "load_document_text",
    "calculate",
]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def claude(name: str = "claude-sonnet-5-5") -> AnthropicModel:
    return AnthropicModel(name, provider=AnthropicProvider(api_key="test-key"))


# ----------------------------------------------------------------------
# Protocol (system prompt and toolset)
# ----------------------------------------------------------------------


def test_the_default_system_prompt_resolves_terms_and_references_before_committing():
    prompt = build_system_prompt(NDA, semantic_search=False)
    assert prompt == build_system_prompt(NDA, semantic_search=False, protocol=PROTOCOL_MULTI_HOP)
    assert prompt.startswith(UNTRUSTED_CONTENT_NOTICE)
    resolve = prompt.index("RESOLVE BEFORE YOU COMMIT")
    commit = prompt.index("6. COMMIT")
    assert resolve < commit
    for needed in ("DEFINED TERMS", "`find_definition`", "CROSS-REFERENCES", "`resolve_reference`", "`read_table`"):
        assert resolve < prompt.index(needed) < commit
    for tool in ("search_text", "calculate", "get_subtree_text", "next_offset", "final_result"):
        assert tool in prompt
    for field in ("`evidence`", "`reasoning`", "`response`", "`definition`", "`schedule`"):
        assert field in prompt[commit:]
    assert "similarity_search" not in prompt
    assert "similarity_search" in build_system_prompt(NDA, semantic_search=True)
    assert "did not provide full document text" in build_system_prompt(
        NDA, semantic_search=False, text_is_synthetic=True
    )
    linked = build_system_prompt(
        NDA, semantic_search=False, relationships=True, document_relationships=True
    )
    assert "get_related_annotations" in linked and "get_document_relationships" in linked


def test_the_legacy_protocol_is_the_0_1_0b2_prompt_word_for_word():
    assert sha(build_system_prompt(NDA, semantic_search=False, protocol=PROTOCOL_LEGACY)) == LEGACY_SYSTEM_PLAIN
    assert (
        sha(
            build_system_prompt(
                NDA,
                semantic_search=True,
                text_is_synthetic=True,
                relationships=True,
                document_relationships=True,
                protocol=PROTOCOL_LEGACY,
            )
        )
        == LEGACY_SYSTEM_FULL
    )
    column = Column(
        id="c",
        name="n",
        query="Which law?",
        match_text="a|||b",
        instructions="i",
        must_contain_text="m",
        limit_to_label="l",
    )
    assert sha(build_extraction_prompt(column, "short text").text) == LEGACY_USER


def test_the_legacy_toolset_is_the_0_1_0b2_toolset():
    legacy = build_tools(
        semantic_search=True,
        relationships=True,
        document_relationships=True,
        protocol=PROTOCOL_LEGACY,
    )
    assert [t.name for t in legacy] == LEGACY_TOOL_NAMES
    payload = [(t.name, str(inspect.signature(t.function)), inspect.getdoc(t.function)) for t in legacy]
    assert sha(json.dumps(payload)) == LEGACY_TOOLS
    assert [t.function for t in legacy] == [getattr(tools_module, name) for name in LEGACY_TOOL_NAMES]
    assert [t.name for t in build_tools(semantic_search=False, protocol=PROTOCOL_LEGACY)] == [
        "search_annotations",
        "get_document_outline",
        "get_annotation",
        "get_subtree_text",
        "list_annotation_labels",
        "load_document_text",
    ]


def test_the_default_toolset_adds_the_multi_hop_tools():
    full = build_tools(semantic_search=True, relationships=True, document_relationships=True)
    assert [t.name for t in full] == MULTI_HOP_TOOL_NAMES
    plain = [t.name for t in build_tools(semantic_search=False)]
    assert plain == [
        name
        for name in MULTI_HOP_TOOL_NAMES
        if name not in {"similarity_search", "get_related_annotations", "get_document_relationships"}
    ]
    paged = next(t for t in full if t.name == "get_subtree_text")
    assert "offset" in paged.function_schema.json_schema["properties"]


async def test_an_engine_option_restores_the_legacy_protocol_exactly(nda_index):
    column = Column(
        id="col-law",
        name="Governing Law",
        query="Which jurisdiction's law governs this agreement?",
        output_type="str",
        limit_to_label="Governing Law Clause",
    )
    record, script = await extract(
        nda_index,
        column,
        [
            ("search_annotations", {"query": "confidential information"}),
            ("final_result", {"response": "the State of Delaware"}),
        ],
        protocol=PROTOCOL_LEGACY,
    )
    assert record.status is ExtractionStatus.COMPLETED and record.data == "the State of Delaware"
    assert (record.evidence, record.reasoning, record.steps) == ([], [], [])
    info = script.info
    assert info.instructions == build_system_prompt(
        nda_index.document, semantic_search=False, protocol=PROTOCOL_LEGACY
    )
    assert [t.name for t in info.function_tools] == [
        "search_annotations",
        "get_document_outline",
        "get_annotation",
        "get_subtree_text",
        "list_annotation_labels",
        "load_document_text",
    ]
    # The result tool takes the bare value, as it did.
    assert list(info.output_tools[0].parameters_json_schema["properties"]) == ["response"]
    # One user message: the question, then the document.
    [prompt] = script.user_content()
    assert prompt == build_extraction_prompt(column, nda_index.text).text
    assert prompt.startswith(column.query) and '<user_content label="document text">' in prompt
    assert info.model_settings == {"temperature": EXTRACT_DEFAULT_TEMPERATURE}
    # The label constraint is only stated, not enforced: unlabelled hits come back.
    [(_, hits)] = script.tool_results()
    assert "a-s1-1" in [hit["annotation_id"] for hit in hits]


async def test_the_default_protocol_is_multi_hop(nda_index):
    column = Column(id="c", name="Law", query="Which law governs?", output_type="str")
    record, script = await extract(nda_index, column, [final("the State of Delaware")])
    assert EngineConfig().protocol == PROTOCOL_MULTI_HOP
    assert script.info.instructions == build_system_prompt(nda_index.document, semantic_search=False)
    assert "RESOLVE BEFORE YOU COMMIT" in script.info.instructions
    assert {"find_definition", "resolve_reference", "search_text", "read_table", "calculate"} <= {
        t.name for t in script.info.function_tools
    }
    assert record.data == "the State of Delaware"


def test_unknown_settings_are_rejected():
    with pytest.raises(ValueError, match="Unknown protocol 'fast'"):
        EngineConfig(protocol="fast")
    with pytest.raises(ValueError, match="Unknown reasoning effort 'huge'"):
        EngineConfig(reasoning_effort="huge")
    with pytest.raises(ValueError, match="cannot be negative"):
        EngineConfig(evidence_retries=-1)


# ----------------------------------------------------------------------
# Prompt layout and cache point
# ----------------------------------------------------------------------


async def test_the_document_precedes_the_question_with_a_cache_point():
    index = load_index()
    record, script = await extract(index, BASE_RENT, [final(431250.0)])
    document, question = script.user_content()
    text, cache_point = document
    assert isinstance(cache_point, CachePoint)
    assert text.startswith(UNTRUSTED_CONTENT_NOTICE)
    assert text.endswith("</user_content>") and index.text.strip() in text
    assert "COMPLETE document" in text
    assert question == BASE_RENT.query
    # The document message is the same for every column of the document.
    other = Column(id="c2", name="Deposit", query="What is the Security Deposit?", output_type="float")
    _, other_script = await extract(index, other, [final(100000.0)])
    assert other_script.user_content()[0][0] == text
    assert other_script.info.instructions == script.info.instructions
    assert record.usage.cache_read_tokens == 0 and record.usage.cache_write_tokens == 0


async def test_the_cache_point_and_the_inline_document_can_be_left_out():
    index = load_index()
    _, script = await extract(index, BASE_RENT, [final(431250.0)], prompt_cache=False)
    document, question = script.user_content()
    assert len(document) == 1 and isinstance(document[0], str)

    # A document over the inline budget is read through the tools.
    _, script = await extract(index, BASE_RENT, [final(431250.0)], full_text_char_limit=100)
    assert script.user_content() == [BASE_RENT.query]

    # Text rebuilt from annotations is never presented as the document.
    synthetic = DocumentIndex(
        Document(id="s", title="Excerpts"),
        [Annotation(id="a1", raw_text="The Term is five years.", structural=True)],
    )
    column = Column(id="c", name="Term", query="How long is the Term?", output_type="str")
    record, script = await extract(synthetic, column, [final("five years", [{"quote": "The Term is five years."}])])
    assert script.user_content() == [column.query]
    assert "did not provide full document text" in script.info.instructions
    [entry] = record.evidence
    # Verified against the excerpts, but a rebuilt text has no native location.
    assert entry.verified and entry.annotation_ids == ["a1"] and entry.annotation_json is None


def test_prompt_parts_keep_the_question_column_specific():
    column = Column(
        id="c",
        name="Governing Law",
        query="Which law?",
        match_text="New York ||| England and Wales",
        instructions="Prefer the operative clause.",
        must_contain_text="governed by",
        limit_to_label="Governing Law Clause",
        steps=[{"question": "Which clause governs?", "type": "str"}],
    )
    parts = build_prompt_parts(column, "short document text")
    assert parts.full_text_injected and parts.constraint_count == 3
    assert parts.few_shot_examples == ("New York", "England and Wales")
    assert parts.question.startswith("Which law?\n\nHere are example values")
    assert "1. Which clause governs? (type: str)" in parts.question
    assert parts.question.count(UNTRUSTED_CONTENT_NOTICE) == 1
    for label in ("column instructions", "must contain text", "limit to label"):
        assert f'<user_content label="{label}">' in parts.question
    assert "short document text" not in parts.question
    assert parts.document.count(UNTRUSTED_CONTENT_NOTICE) == 1

    plain = build_prompt_parts(Column(id="c", name="n", match_text="the governing law"), "x" * 11, full_text_char_limit=10)
    assert (plain.question, plain.document, plain.full_text_injected) == ("the governing law", None, False)
    with pytest.raises(ValueError, match="query or match_text"):
        build_prompt_parts(Column(id="c", name="n"))


# ----------------------------------------------------------------------
# Reasoning effort and model compatibility
# ----------------------------------------------------------------------


async def test_reasoning_effort_reaches_the_model():
    thinks = ModelProfile(supports_thinking=True)
    _, script = await extract(
        load_index(), BASE_RENT, [final(431250.0)], reasoning_effort="low", profile=thinks
    )
    assert script.info.model_request_parameters.thinking == "low"
    _, script = await extract(load_index(), BASE_RENT, [final(431250.0)], profile=thinks)
    assert script.info.model_request_parameters.thinking is None
    assert EngineConfig().reasoning_effort is None


def test_reasoning_effort_is_translated_per_provider(caplog):
    assert reasoning_settings("openai:gpt-4o", None) == {}
    assert reasoning_settings("openai:gpt-4o", "high") == {"thinking": "high"}
    assert reasoning_settings("openai:gpt-4o", "max") == {"thinking": "xhigh"}
    assert reasoning_settings(TestModel(), "minimal") == {"thinking": "minimal"}
    # The Anthropic API takes effort directly; thinking settings would rule
    # out the result tool.
    assert reasoning_settings("anthropic:claude-opus-4-8", "xhigh") == {"anthropic_effort": "xhigh"}
    assert reasoning_settings("anthropic:claude-sonnet-4-6", "xhigh") == {"anthropic_effort": "max"}
    assert reasoning_settings("anthropic:claude-sonnet-4-6", "minimal") == {"anthropic_effort": "low"}
    assert reasoning_settings(prepare_model(claude()), "medium") == {"anthropic_effort": "medium"}
    assert reasoning_settings("anthropic:claude-haiku-4-5", "high") == {}
    assert "does not take a reasoning effort" in caplog.text
    # Claude on another provider: pydantic-ai would refuse thinking next to
    # the result tool, so the setting is left out rather than failing cells.
    assert reasoning_settings("bedrock:us.anthropic.claude-sonnet-5-5", "high") == {}
    assert "Reasoning effort is not supported for bedrock:" in caplog.text


def assert_claude_5_profile(model):
    profile = model.profile if isinstance(model.profile, dict) else vars(model.profile)
    assert profile.get(
        "supports_forced_tool_choice", profile.get("anthropic_supports_forced_tool_choice")
    ) is False
    assert profile["anthropic_disallows_sampling_settings"]
    assert profile["anthropic_disallows_budget_thinking"]
    assert profile["anthropic_supports_adaptive_thinking"] and profile["anthropic_supports_effort"]


def test_claude_5_models_get_a_profile_the_api_accepts():
    model = claude()
    prepared = prepare_model(model)
    assert prepared.model_name == "claude-sonnet-5-5"
    assert prepared.client is model.client
    assert_claude_5_profile(prepared)
    assert rejects_sampling_settings(prepared)
    assert prepare_model(prepared) is prepared

    older = claude("claude-sonnet-4-6")
    assert prepare_model(older) is older
    fable = claude("claude-fable-5-2")  # already known to pydantic-ai
    assert prepare_model(fable) is fable
    test_model = TestModel()
    assert prepare_model(test_model) is test_model
    assert prepare_model("openai:gpt-4o") == "openai:gpt-4o"
    assert prepare_model("anthropic:claude-sonnet-4-6") == "anthropic:claude-sonnet-4-6"
    assert not rejects_sampling_settings("anthropic:claude-sonnet-5-5")
    assert is_anthropic_api_model("anthropic:claude-x") and is_anthropic_api_model(model)
    assert not is_anthropic_api_model("bedrock:us.anthropic.claude-x")
    assert not is_anthropic_api_model(test_model) and not is_anthropic_api_model(None)


def test_claude_5_profile_fallback_preserves_the_original_model():
    # Simulate a version of Pydantic AI that only knows the older model.
    class CustomModel(AnthropicModel):
        pass

    model = CustomModel(
        "claude-sonnet-5-5",
        provider=AnthropicProvider(api_key="test-key"),
        profile=claude("claude-sonnet-4-6").profile,
        settings={"max_tokens": 1000},
    )
    prepared = prepare_model(model)
    assert isinstance(prepared, CustomModel) and prepared is not model
    assert prepared.client is model.client
    assert prepared.settings == model.settings
    assert_claude_5_profile(prepared)
    assert rejects_sampling_settings(prepared) and not rejects_sampling_settings(model)
    assert prepare_model(prepared) is prepared


def test_a_claude_5_spec_is_built_with_the_profile(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    prepared = prepare_model("anthropic:claude-opus-5-5")
    assert isinstance(prepared, AnthropicModel)
    assert_claude_5_profile(prepared)


def test_model_settings_follow_the_model_and_the_protocol():
    prepared = prepare_model(claude())
    assert _model_settings(prepared, EngineConfig(reasoning_effort="high", max_tokens=900)) == {
        "max_tokens": 900,
        "anthropic_effort": "high",
        "anthropic_cache": True,
    }
    # An explicit temperature is passed on; no caching without the option
    # or under the legacy protocol.
    assert _model_settings(prepared, EngineConfig(temperature=1.0, prompt_cache=False)) == {
        "temperature": 1.0
    }
    assert _model_settings(prepared, EngineConfig(protocol=PROTOCOL_LEGACY)) == {}
    assert _model_settings(claude("claude-sonnet-4-6"), EngineConfig()) == {
        "temperature": 0.0,
        "anthropic_cache": True,
    }
    assert _model_settings("openai:gpt-4o", EngineConfig()) == {
        "temperature": EXTRACT_DEFAULT_TEMPERATURE
    }


def test_cells_that_share_a_cached_document_are_grouped():
    index = load_index()
    context = DocumentContext(document=index.document, index=index)
    prepared = prepare_model(claude())
    assert shares_cached_document(context, EngineConfig(model=prepared))
    assert not shares_cached_document(context, EngineConfig(model=prepared, prompt_cache=False))
    assert not shares_cached_document(context, EngineConfig(model=prepared, protocol=PROTOCOL_LEGACY))
    assert not shares_cached_document(context, EngineConfig(model=prepared, full_text_char_limit=100))
    assert not shares_cached_document(context, EngineConfig(model=TestModel()))

    def column(column_id: str, **fields) -> Column:
        return Column(id=column_id, name=column_id, query="q", **fields)

    stepped = column("e", output_type="float", steps=[{"question": "s"}])
    columns = [
        column("a", output_type="float"),
        column("b", output_type="str"),
        column("c", output_type=" float "),
        column("d", output_type="float", extract_is_list=True),
        stepped,
    ]
    assert [[c.id for c in group] for group in cache_groups(columns)] == [["a", "c"], ["b"], ["d"], ["e"]]


# ----------------------------------------------------------------------
# Declared hops
# ----------------------------------------------------------------------

STEPPED = Column(
    id="col-rent",
    name="Base Rent, year 3",
    query="What is the Base Rent, in dollars, for the third Lease Year?",
    output_type="float",
    steps=[
        {"question": "What is the Annual Rate for the third Lease Year?", "type": "float"},
        {"question": "What is the Rentable Area of the Premises?", "output_type": "int"},
        {"question": "Which Schedule sets the Annual Rate?", "output_type": "str"},
    ],
)
EVIDENCE = [
    {"id": "rate", "quote": RATE_YEAR_THREE},
    {"id": "area", "quote": PREMISES_AREA},
]


async def test_each_declared_step_reports_its_value_and_evidence():
    record, script = await extract(
        load_index(),
        STEPPED,
        [
            final(
                431250.0,
                EVIDENCE,
                steps={
                    "step_1": {"value": 34.5, "evidence": ["rate", "nope"]},
                    "step_2": {"value": 12500, "evidence": "area"},
                    "step_3": {"value": None},
                },
            )
        ],
    )
    assert record.status is ExtractionStatus.COMPLETED and record.data == 431250.0
    assert [step.model_dump() for step in record.steps] == [
        {
            "index": 1,
            "question": "What is the Annual Rate for the third Lease Year?",
            "output_type": "float",
            "value": 34.5,
            "evidence_ids": ["rate"],
        },
        {
            "index": 2,
            "question": "What is the Rentable Area of the Premises?",
            "output_type": "int",
            "value": 12500,
            "evidence_ids": ["area"],
        },
        {
            "index": 3,
            "question": "Which Schedule sets the Annual Rate?",
            "output_type": "str",
            "value": None,
            "evidence_ids": [],
        },
    ]
    assert {e.id: e.verified for e in record.evidence} == {"rate": True, "area": True}
    # The sub-questions are part of the question, in order, with their types.
    question = script.user_content()[-1]
    assert "1. What is the Annual Rate for the third Lease Year? (type: float)" in question
    assert question.index("2. What is the Rentable Area") < question.index("3. Which Schedule")
    schema = script.info.output_tools[0].parameters_json_schema
    assert list(schema["properties"]) == ["evidence", "reasoning", "steps", "response"]
    assert sorted(schema["required"]) == ["response", "steps"]


async def test_steps_that_cannot_be_read_are_asked_for_again_once():
    record, script = await extract(
        load_index(),
        STEPPED,
        [
            final(431250.0, EVIDENCE),  # no steps at all
            final(431250.0, EVIDENCE, steps={"step_1": {"value": 34.5}, "step_2": {"value": 12500}, "step_3": {"value": "Schedule 1"}}),
        ],
    )
    assert record.status is ExtractionStatus.COMPLETED and record.usage.requests == 2
    assert [step.value for step in record.steps] == [34.5, 12500, "Schedule 1"]
    [prompt] = script.retry_prompts()
    assert "These declared steps could not be read" in prompt
    assert "- step_1: no answer was given" in prompt and "- step_3:" in prompt


@pytest.mark.parametrize(
    "steps, values, requests",
    [
        # Never corrected: the value stands and the unread steps are null.
        (None, [None, None, None], 2),
        ({"step_1": {"value": "about 34"}, "step_2": {"value": 12500}}, [None, 12500, None], 2),
        ("see reasoning", [None, None, None], 2),
        # Other shapes that say the same thing are read without a retry.
        ([34.5, {"value": 12500, "evidence": ["area"]}, "Schedule 1"], [34.5, 12500, "Schedule 1"], 1),
        ({"step_1": 34.5, "step_2": "12500", "step_3": None, "step_9": 1}, [34.5, 12500, None], 1),
    ],
)
async def test_declared_steps_never_cost_a_cell_its_answer(steps, values, requests):
    record, script = await extract(load_index(), STEPPED, [final(431250.0, EVIDENCE, steps=steps)])
    assert record.status is ExtractionStatus.COMPLETED and record.data == 431250.0
    assert record.failure_mode is None and record.usage.requests == requests
    assert [step.value for step in record.steps] == values
    assert [step.index for step in record.steps] == [1, 2, 3]
    # With no retries left to spend, the first answer is taken as it is.
    record, _ = await extract(
        load_index(), STEPPED, [final(431250.0, EVIDENCE, steps=steps)], output_retries=0
    )
    assert record.status is ExtractionStatus.COMPLETED and record.usage.requests == 1


async def test_an_unusable_step_type_is_an_invalid_column():
    record, _ = await extract(
        load_index(), STEPPED.model_copy(update={"steps": (ColumnStep(question="q", output_type="Decimal"),)}), [final(1.0)]
    )
    assert record.status is ExtractionStatus.FAILED
    assert record.failure_mode == FAILURE_MODE_INVALID_COLUMN
    assert "Unsupported step type 'Decimal'" in record.error


async def test_steps_are_ignored_under_the_legacy_protocol():
    record, script = await extract(
        load_index(), STEPPED, [("final_result", {"response": 431250.0})], protocol=PROTOCOL_LEGACY
    )
    assert record.data == 431250.0 and record.steps == []
    assert "sub-questions" not in script.user_content()[0]


async def test_steps_load_from_bundles_and_fieldsets_json(tmp_path):
    source = BundleSource.from_path(MULTIHOP_STEPS_BUNDLE)
    fieldset = await source.get_fieldset("fs-lease")
    rent = next(c for c in fieldset.columns if c.id == "lease-base-rent-year-three")
    assert [(s.question, s.output_type) for s in rent.steps] == [
        ("What is the Annual Rate, in dollars per rentable square foot, for the third Lease Year?", "float"),
        ("What is the Rentable Area of the Premises, in rentable square feet?", "float"),
    ]
    parking = next(c for c in fieldset.columns if c.id == "lease-parking-charge")
    assert parking.steps == ()

    path = tmp_path / "fieldsets.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "fs-1",
                    "name": "Lease",
                    "columns": [
                        {
                            "id": "c1",
                            "name": "Rent",
                            "query": "What is the Base Rent?",
                            "output_type": "float",
                            "steps": [
                                {"question": "What is the Annual Rate?", "type": "float"},
                                {"question": "Which Schedule?"},
                            ],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    [loaded] = load_fieldsets(path)
    assert loaded.columns[0].steps == (
        ColumnStep(question="What is the Annual Rate?", output_type="float"),
        ColumnStep(question="Which Schedule?", output_type="str"),
    )
    with pytest.raises(ValidationError):
        ColumnStep.model_validate({"question": "q", "kind": "lookup"})
    with pytest.raises(ValidationError):
        ColumnStep.model_validate({"type": "float"})
