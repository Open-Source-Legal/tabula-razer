"""Every tunable number and vocabulary string used by ``oc_extract``.

Values that mirror the OpenContracts server are noted with the server symbol
they were ported from, so a change on either side is easy to reconcile.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Model / agent behaviour
# ---------------------------------------------------------------------------

#: Default pydantic-ai model spec (server: ``constants/extraction.py::DEFAULT_EXTRACT_MODEL``).
DEFAULT_EXTRACT_MODEL = "openai:gpt-4o-mini"

#: Temperature for non-Anthropic models (server: ``constants/llm.py::EXTRACT_DEFAULT_TEMPERATURE``).
EXTRACT_DEFAULT_TEMPERATURE = 0.3

#: Temperature forced for Anthropic models, which otherwise keep narrating
#: instead of committing a structured answer (server issue #1381).
ANTHROPIC_EXTRACT_TEMPERATURE = 0.0

#: Model-request budget per cell (server: ``constants/llm.py::EXTRACT_AGENT_REQUEST_LIMIT``).
EXTRACT_AGENT_REQUEST_LIMIT = 20

#: Retries pydantic-ai grants the structured output tool
#: (server: ``constants/llm.py::STRUCTURED_OUTPUT_RETRIES``).
STRUCTURED_OUTPUT_RETRIES = 3

#: Same-call repetitions treated as a tool loop. Must stay above
#: ``STRUCTURED_OUTPUT_RETRIES`` (server: ``constants/llm.py::TOOL_LOOP_THRESHOLD``).
TOOL_LOOP_THRESHOLD = 4

#: Name of the synthetic tool the agent calls to commit its answer.
OUTPUT_TOOL_NAME = "final_result"

#: OpenAI model families that reject function tools on ``/v1/chat/completions``
#: whenever ``reasoning_effort`` is set ("Function tools with reasoning_effort
#: are not supported ... use /v1/responses"). Every extraction agent carries
#: function tools, and switching reasoning off would discard what these models
#: are chosen for, so the endpoint moves instead. Shared with the server's
#: ``llms/model_factory.py::requires_responses_api``.
OPENAI_RESPONSES_ONLY_PREFIXES: tuple[str, ...] = ("gpt-5.6",)

# ---------------------------------------------------------------------------
# Failure-mode vocabulary (server: ``constants/llm.py::NONE_RESULT_*``).
# Operators grep these strings; do not rename them.
# ---------------------------------------------------------------------------

NONE_RESULT_AGENT_COMMITTED = "agent_committed_none"
NONE_RESULT_NO_FINAL = "no_final_response"
NONE_RESULT_TOOL_LOOP = "tool_loop_no_output"
NONE_RESULT_USAGE_LIMIT = "usage_limit_exceeded"
NONE_RESULT_UNKNOWN = "unknown"

#: Additional modes this package records (not written by the server):
#: the agent kept calling the result tool with values that failed validation
#: against the column's output type until its retries ran out.
NONE_RESULT_INVALID_OUTPUT = "invalid_output"
#: An exception outside the agent's own loop (provider outage, auth, ...).
FAILURE_MODE_EXCEPTION = "exception"
#: The column's ``output_type`` / prompt fields cannot be used.
FAILURE_MODE_INVALID_COLUMN = "invalid_column"
#: The document's text or annotations could not be fetched.
FAILURE_MODE_DOCUMENT_LOAD = "document_load_failed"
#: An explicit null found nothing in excerpts, so absence is unverified.
FAILURE_MODE_INSUFFICIENT_TEXT = "insufficient_document_text"

# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

#: Documents at or below this many characters get their full text injected
#: into the prompt (server: ``constants/extraction.py::EXTRACT_FULL_TEXT_CHAR_LIMIT``).
EXTRACT_FULL_TEXT_CHAR_LIMIT = 24_000

#: Separator for few-shot example values inside ``Column.match_text``.
FEW_SHOT_SEPARATOR = "|||"

#: Default task name of extraction columns. Columns naming any other task run
#: custom server-side Celery code that this package cannot reproduce.
DEFAULT_EXTRACT_TASK_NAME = (
    "opencontractserver.tasks.data_extract_tasks.doc_extract_query_task"
)

# ---------------------------------------------------------------------------
# Grounding (server: ``constants/extraction.py``)
# ---------------------------------------------------------------------------

MIN_GROUNDABLE_LENGTH = 5
MAX_GROUNDABLE_STRINGS = 50
MAX_DOC_LENGTH_FOR_FUZZY = 200_000
MAX_QUERY_LENGTH_FOR_FUZZY = 2_000
FUZZY_PER_QUERY_TIMEOUT_SECONDS = 2.0
FUZZY_ANCHOR_MIN_NGRAM_WORDS = 4
DEFAULT_FUZZY_THRESHOLD = 0.75
MIN_ALIGNMENT_QUERY_LENGTH = 4
#: Fuzzy windows span this fraction of the query length on either side.
FUZZY_WINDOW_MIN_RATIO = 0.8
FUZZY_WINDOW_MAX_RATIO = 1.2
#: Number of window-size steps tried between the min and max ratios.
FUZZY_WINDOW_SIZE_STEPS = 3
#: Coarse scan step, as a divisor of the query length.
FUZZY_STEP_DIVISOR = 4
NON_GROUNDABLE_LITERALS = frozenset(
    {"true", "false", "yes", "no", "none", "null", "n/a"}
)

# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------

DEFAULT_SIMILARITY_TOP_K = 10
DEFAULT_SEARCH_LIMIT = 10
MAX_SEARCH_LIMIT = 25
#: Characters of annotation text shown in search hits / outline entries.
TOOL_SNIPPET_CHARS = 400
#: Ceiling on a single ``load_document_text`` slice.
MAX_TEXT_SLICE_CHARS = 20_000
#: Ceiling on the text ``get_annotation`` returns for one annotation.
MAX_ANNOTATION_TEXT_CHARS = 8_000
#: Ceiling on the concatenated text ``get_subtree_text`` returns.
MAX_SUBTREE_TEXT_CHARS = 12_000
DEFAULT_OUTLINE_DEPTH = 2
MAX_OUTLINE_NODES = 200
#: Bonus applied when the whole query appears verbatim in an annotation.
SEARCH_PHRASE_BONUS = 2.0
#: Bonus applied to structural annotations (headings, sections) when tied.
SEARCH_STRUCTURAL_BONUS = 0.1
#: Words ignored by keyword search: too common to discriminate passages.
SEARCH_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from",
        "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
        "this", "to", "was", "what", "when", "where", "which", "who", "will",
        "with",
    }
)  # fmt: skip
#: Suffixes keyword search strips (first match wins) and their replacements.
SEARCH_STEM_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ies", "y"),
    ("ing", ""),
    ("ed", ""),
    ("es", ""),
    ("s", ""),
)
#: A stem must keep at least this many characters.
SEARCH_MIN_STEM_CHARS = 3
#: Most-specific annotations reported per grounded span.
MAX_GROUNDING_ANNOTATIONS = 3
#: Characters of each ancestor shown in a hit's ``section_path``.
SECTION_PATH_SNIPPET_CHARS = 80
#: Separator between annotation texts when the source has no text extract
#: and the index reconstructs the document from structural annotations.
SYNTHETIC_TEXT_SEPARATOR = "\n\n"

# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

GRAPHQL_PATH = "/graphql/"
GRAPHQL_PAGE_SIZE = 100
HTTP_TIMEOUT_SECONDS = 60.0
HTTP_MAX_RETRIES = 3
HTTP_MAX_REDIRECTS = 20
HTTP_RETRY_BACKOFF_SECONDS = 1.0
#: Status codes worth retrying (rate limiting + transient upstream failures).
HTTP_RETRY_STATUS_CODES = frozenset({429, 502, 503, 504})
#: Server-side ceiling on ``semanticSearch(limit:)``.
SEMANTIC_SEARCH_MAX_LIMIT = 200
DEFAULT_AUTH_SCHEME = "Bearer"
#: Auth schemes OpenContracts accepts on the ``Authorization`` header:
#: JWT (``Bearer``) and API keys (``KEY``).
AUTH_SCHEMES: tuple[str, ...] = ("Bearer", "KEY")

# ---------------------------------------------------------------------------
# OpenContracts native layers (PAWLS tokens, annotation JSON, exports)
# ---------------------------------------------------------------------------

#: Version marker of the compact PAWLS and annotation JSON formats
#: (server: ``constants/pawls.py::COMPACT_PAWLS_VERSION``).
COMPACT_LAYER_VERSION = 2
#: Widest ``a-b`` range accepted in compact token refs
#: (server: ``constants/annotations.py::COMPACT_JSON_MAX_RANGE_SPAN``).
COMPACT_JSON_MAX_RANGE_SPAN = 10_000
#: Most token indices decoded from one compact range string
#: (server: ``constants/annotations.py::COMPACT_JSON_MAX_TOTAL_TOKENS``).
COMPACT_JSON_MAX_TOTAL_TOKENS = 50_000
#: Box margins for projected token annotations, as PlasmaPDF's
#: ``convert_doc_span_to_opencontract_annotation_json`` defaults: each side
#: widens by ``padding x size / 2``, capped per axis (PDF points).
PLASMAPDF_BBOX_PADDING = 0.1
PLASMAPDF_MAX_VERTICAL_MARGIN = 1.0
PLASMAPDF_MAX_HORIZONTAL_MARGIN = 5.0
#: ``annotation_type`` of token-positioned (PDF) and character-offset
#: annotations (server: ``annotations/models.py::TOKEN_LABEL`` / ``SPAN_LABEL``).
TOKEN_LABEL = "TOKEN_LABEL"
SPAN_LABEL = "SPAN_LABEL"
#: Relationship label of an explicit parent → child edge
#: (server: ``constants/annotations.py::OC_PARENT_CHILD_LABEL_NAME``).
OC_PARENT_CHILD_LABEL = "OC_PARENT_CHILD"
#: Relationship label of the server's materialised ancestor → descendants
#: rows, derived from parent links and ``OC_PARENT_CHILD`` and capped at
#: 500 descendants (server: ``OC_SUBTREE_GROUP_LABEL_NAME``).
OC_SUBTREE_GROUP_LABEL = "OC_SUBTREE_GROUP"
#: Relationship labels read as parent (source) → child (target) edges when
#: an annotation has no ``parent_id``.
DEFAULT_HIERARCHY_LABELS: tuple[str, ...] = (OC_PARENT_CHILD_LABEL,)
#: Roles an annotation plays in a relationship.
RELATIONSHIP_SOURCE = "source"
RELATIONSHIP_TARGET = "target"
#: Serialized characters of a document relationship's ``data`` shown to the
#: agent before it is cut short.
MAX_RELATIONSHIP_DATA_CHARS = 4_000
#: Page size for relationship endpoints over GraphQL
#: (server: ``config/graphql/core/relay.py::RELAY_CONNECTION_MAX_LIMIT``).
RELATIONSHIP_ENDPOINT_PAGE_SIZE = 100
#: ``file_type`` values of a PDF, whose text layer OpenContracts derives from
#: its PAWLS tokens: the MIME type and the server's ``FileTypeEnum.PDF``
#: (``pipeline/base/file_types.py``); its parser checks both.
PDF_FILE_TYPES = frozenset({"application/pdf", "pdf"})
#: The corpus export member holding documents, labels and annotations.
EXPORT_DATA_FILENAME = "data.json"
#: Title of the corpus description article a V3 export ships as a document
#: (server: ``constants/document_processing.py::CAML_ARTICLE_TITLE``).
CAML_ARTICLE_TITLE = "Readme.CAML"

# ---------------------------------------------------------------------------
# Runner / output
# ---------------------------------------------------------------------------

DEFAULT_CONCURRENCY = 4
TOOL_NAME = "tabula-razer"
JSONL_SUFFIX = ".jsonl"
MANIFEST_FILENAME = "manifest.json"
#: Bumped whenever the JSONL record shape changes incompatibly.
RECORD_SCHEMA_VERSION = 1
#: Maximum length of the slug used for a column's JSONL file name.
MAX_FILENAME_SLUG_CHARS = 80
#: Device names Windows reserves regardless of extension (``con.jsonl`` fails).
WINDOWS_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{n}" for n in range(1, 10)}
    | {f"lpt{n}" for n in range(1, 10)}
)
#: Appended to a slug that collides with a reserved device name.
RESERVED_NAME_SUFFIX = "-field"
