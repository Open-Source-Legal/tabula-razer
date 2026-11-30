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
#: ``require_evidence`` is set and the answer's evidence could not be
#: verified against the document. Never recorded otherwise.
FAILURE_MODE_EVIDENCE_UNVERIFIED = "evidence_unverified"

# ---------------------------------------------------------------------------
# Extraction protocol
# ---------------------------------------------------------------------------

#: Resolve defined terms and cross-references before committing, and report
#: evidence and reasoning with the answer. The default.
PROTOCOL_MULTI_HOP = "multi_hop"
#: The protocol, toolset, prompt layout and result schema of 0.1.0b2.
PROTOCOL_LEGACY = "legacy"
PROTOCOLS: tuple[str, ...] = (PROTOCOL_MULTI_HOP, PROTOCOL_LEGACY)

#: Times the agent is asked to fix evidence that could not be verified
#: before the answer is accepted with that evidence marked unverified.
DEFAULT_EVIDENCE_RETRIES = 1
#: A quote located only by the fuzzy tier counts as verified at or above
#: this similarity; below it the wording is not the document's.
EVIDENCE_FUZZY_THRESHOLD = 0.9
#: Quotes per answer that may fall through to the fuzzy tier, which scans the
#: document for up to ``FUZZY_PER_QUERY_TIMEOUT_SECONDS`` each. Further
#: quotes are checked exactly and whitespace/case-normalised only.
MAX_EVIDENCE_FUZZY_LOOKUPS = 8
#: Seconds one answer's quotes may take to check. Past it, the remaining
#: quotes are checked exactly and normalised only.
EVIDENCE_VERIFY_BUDGET_SECONDS = 10.0
#: Annotation segments searched fuzzily for one quote before the whole text.
MAX_EVIDENCE_FUZZY_SEGMENTS = 3
#: Unverifiable quotes echoed back to the agent in one retry message.
MAX_EVIDENCE_RETRY_QUOTES = 5
#: Characters of a quote echoed back to the agent.
EVIDENCE_RETRY_QUOTE_CHARS = 200
#: What a piece of evidence does for the answer. Free text is accepted; these
#: are the roles the prompt names.
EVIDENCE_ROLES: tuple[str, ...] = (
    "value",
    "definition",
    "reference",
    "schedule",
    "condition",
    "other",
)
DEFAULT_EVIDENCE_ROLE = "value"
#: Kinds of reasoning step the prompt names.
REASONING_KINDS: tuple[str, ...] = (
    "lookup",
    "definition",
    "reference",
    "computation",
    "inference",
)
DEFAULT_REASONING_KIND = "lookup"
REASONING_KIND_COMPUTATION = "computation"
#: Reasoning/thinking effort levels accepted by ``EngineConfig``.
REASONING_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max")
#: Anthropic model-name prefixes whose request rules the installed
#: pydantic-ai profile table predates: no forced tool choice, no sampling
#: settings, adaptive thinking steered by ``effort``.
ANTHROPIC_ADAPTIVE_ONLY_PREFIXES: tuple[str, ...] = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
)
#: Of those, the ones that accept the ``xhigh`` effort level.
ANTHROPIC_XHIGH_EFFORT_PREFIXES: tuple[str, ...] = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
)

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
# Multi-hop tools
# ---------------------------------------------------------------------------

#: Bonus for an annotation that holds the definition of a term in the query.
SEARCH_DEFINITION_BONUS = 1.5
#: Longest defined term recognised (characters between the quotation marks).
MAX_DEFINED_TERM_CHARS = 80
#: Characters of a definition returned by ``find_definition``.
MAX_DEFINITION_CHARS = 1_500
#: Definitions returned for one term.
MAX_DEFINITION_HITS = 5
#: Targets returned for one cross-reference.
MAX_REFERENCE_HITS = 3
#: Characters of a cross-reference target returned in one call.
MAX_REFERENCE_TEXT_CHARS = 6_000
#: Longest line still read as a heading when resolving a cross-reference.
MAX_HEADING_LINE_CHARS = 160
#: Ceilings of ``search_text``.
MAX_REGEX_PATTERN_CHARS = 300
DEFAULT_TEXT_SEARCH_LIMIT = 10
MAX_TEXT_SEARCH_LIMIT = 50
#: Characters of context shown on each side of a ``search_text`` match.
TEXT_SEARCH_CONTEXT_CHARS = 150
#: Characters of a match itself shown by ``search_text``.
MAX_TEXT_SEARCH_MATCH_CHARS = 300
#: Seconds one ``search_text`` call may spend matching. The pattern comes
#: from the model, which reads untrusted text, so its cost is not trusted.
TEXT_SEARCH_TIMEOUT_SECONDS = 2.0
#: Matches one ``search_text`` call examines before it stops and gives a
#: place to resume, however many of them fall outside the column's scope.
MAX_TEXT_SEARCH_SCANNED = 2_000
#: Ceilings of ``read_table``.
MAX_TABLE_ROWS = 200
MAX_TABLE_CHARS = 12_000
#: Tokens whose vertical centres differ by less than this share of the
#: taller token's height sit on one table row.
TABLE_ROW_OVERLAP_RATIO = 0.6
#: A horizontal gap wider than this multiple of the row's median token
#: height starts a new table cell.
TABLE_CELL_GAP_RATIO = 1.0
#: Labels (lowercase substrings) of annotations that are tables.
TABLE_LABEL_HINTS: tuple[str, ...] = ("table",)
#: Ceilings of ``calculate``.
MAX_EXPRESSION_CHARS = 500
MAX_EXPRESSION_NODES = 200
MAX_CALCULATION_EXPONENT = 1_000
#: Largest magnitude a calculation may reach, also in an intermediate step.
MAX_CALCULATION_MAGNITUDE = 1e30
#: Largest number of decimal places ``round`` accepts, either side of zero.
MAX_ROUND_DIGITS = 12
#: Decimal places a calculation result is rounded to (float noise only).
CALCULATION_PRECISION = 10
#: Relative difference within which a claimed result equals a computed one.
CALCULATION_TOLERANCE = 1e-6

# ---------------------------------------------------------------------------
# Paragraph-chunk fallback (documents without annotations)
# ---------------------------------------------------------------------------

#: Id prefix of the paragraph annotations the index makes for a document
#: that has text but no annotations. They are not server annotations, so
#: they never appear in a record's ``sources``.
CHUNK_ID_PREFIX = "tr-chunk-"
#: A paragraph longer than this is split at sentence ends.
MAX_CHUNK_CHARS = 1_800
#: Paragraphs shorter than this join the next one.
MIN_CHUNK_CHARS = 200
CHUNK_LABEL = "Paragraph"
CHUNK_HEADING_LABEL = "Section Header"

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
