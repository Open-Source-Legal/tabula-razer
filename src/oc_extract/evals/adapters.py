"""Convert public benchmark files into a bundle plus a gold file.

Both adapters read files already on disk (this package downloads nothing)
and return ``(bundle, gold)`` as plain JSON-ready dicts: the bundle loads
with :class:`~oc_extract.sources.bundle.BundleSource`, the gold with
:class:`~oc_extract.evals.gold.GoldFile`. Every question becomes a column of
a fieldset that belongs to the one document it is asked of, with an extract
per document, so a run asks each question only of its own document
(``tabula-razer run --all-extracts``).

* **LegalBench-RAG** (https://github.com/zeroentropy-ai/legalbenchrag): a
  data directory holding ``benchmarks/<name>.json`` and ``corpus/``. Each
  test has a ``query`` and gold ``snippets`` (``file_path`` plus a character
  ``span``). The snippets are the gold evidence, and their text is the gold
  answer, scored as a ``span``.
* **DocMath-Eval** (https://github.com/yale-nlp/DocMath-Eval): a JSON or
  JSONL file of items with ``question``, ``paragraphs`` (text and tables),
  the indices of the evidence paragraphs and a numeric ``ground_truth``.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

#: Corpus id prefix of converted LegalBench-RAG bundles.
LEGALBENCH_CORPUS_PREFIX = "legalbench-rag"
DOCMATH_CORPUS_ID = "docmath-eval"

#: How a LegalBench-RAG question is to be answered, so the value can be
#: compared with the gold snippet text.
LEGALBENCH_INSTRUCTIONS = (
    "Answer by quoting, word for word, the passage or passages of the "
    "contract that answer the question. Return null if the contract has no "
    "such provision."
)
DOCMATH_INSTRUCTIONS = "Answer with the number only, without units or symbols."

#: Relative tolerance for DocMath-Eval answers.
DOCMATH_TOLERANCE = 0.002
#: Characters of a question kept in a column name.
_COLUMN_NAME_CHARS = 60


class AdapterError(ValueError):
    """The benchmark files are missing or not in the expected format."""


def _digest(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]


def _sample(count: int, sample: int | None, seed: int) -> list[int]:
    """``sample`` indices of ``range(count)``, in ascending order."""
    indices = list(range(count))
    if sample is None or sample >= count:
        return indices
    if sample < 1:
        raise AdapterError("sample must be at least 1")
    return sorted(random.Random(seed).sample(indices, sample))


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AdapterError(f"Cannot read {path}: {exc}") from exc


def _empty_bundle() -> dict[str, Any]:
    return {"fieldsets": [], "extracts": [], "documents": []}


def _add_document(
    bundle: dict[str, Any],
    document: dict[str, Any],
    columns: list[dict[str, Any]],
    corpus_id: str,
) -> None:
    document_id = document["id"]
    bundle["documents"].append({**document, "corpus_ids": [corpus_id]})
    bundle["fieldsets"].append(
        {
            "id": f"fs-{document_id}",
            "name": f"Questions for {document.get('title') or document_id}",
            "columns": columns,
        }
    )
    bundle["extracts"].append(
        {
            "id": f"ex-{document_id}",
            "name": document.get("title") or document_id,
            "fieldset_id": f"fs-{document_id}",
            "corpus_id": corpus_id,
            "document_ids": [document_id],
        }
    )


def convert_legalbench_rag(
    data_dir: str | Path,
    *,
    benchmark: str = "cuad",
    sample: int | None = None,
    seed: int = 0,
    max_document_chars: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert one LegalBench-RAG benchmark file into a bundle and gold.

    Tests whose document cannot be read, whose snippets span several files
    or fall outside the document, or whose document is longer than
    ``max_document_chars`` are left out before sampling. ``sample`` then
    draws that many tests with ``random.Random(seed)``, so the same
    arguments always select the same questions.

    Raises:
        AdapterError: the benchmark file is missing or malformed.
    """
    root = Path(data_dir)
    raw = _load_json(root / "benchmarks" / f"{benchmark}.json")
    tests = raw.get("tests") if isinstance(raw, dict) else None
    if not isinstance(tests, list):
        raise AdapterError(f"{benchmark}.json has no 'tests' list")

    texts: dict[str, str | None] = {}

    def text_of(file_path: str) -> str | None:
        if file_path not in texts:
            try:
                texts[file_path] = (root / "corpus" / file_path).read_text(
                    encoding="utf-8"
                )
            except (OSError, UnicodeDecodeError):
                texts[file_path] = None
        return texts[file_path]

    eligible: list[tuple[int, str, list[tuple[int, int]]]] = []
    for index, test in enumerate(tests):
        try:
            query = test["query"]
            snippets = test["snippets"]
            files = {snippet["file_path"] for snippet in snippets}
            spans = sorted((int(s["span"][0]), int(s["span"][1])) for s in snippets)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise AdapterError(f"Test {index} of {benchmark}.json is malformed: {exc}") from exc
        if not isinstance(query, str) or len(files) != 1:
            continue
        text = text_of(next(iter(files)))
        if text is None:
            continue
        if max_document_chars is not None and len(text) > max_document_chars:
            continue
        if any(not 0 <= start < end <= len(text) for start, end in spans):
            continue
        eligible.append((index, next(iter(files)), spans))

    corpus_id = f"{LEGALBENCH_CORPUS_PREFIX}-{benchmark}"
    by_file: dict[str, list[tuple[int, list[tuple[int, int]]]]] = {}
    for position in _sample(len(eligible), sample, seed):
        index, file_path, spans = eligible[position]
        by_file.setdefault(file_path, []).append((index, spans))

    bundle = _empty_bundle()
    items: list[dict[str, Any]] = []
    for file_path, selected in by_file.items():
        text = texts[file_path]
        assert text is not None
        document_id = f"lbr-{benchmark}-{_digest(file_path)}"
        columns: list[dict[str, Any]] = []
        for index, spans in selected:
            query = tests[index]["query"]
            column_id = f"lbr-{benchmark}-{index:05d}"
            question = query.rsplit(";", 1)[-1].strip() or query
            columns.append(
                {
                    "id": column_id,
                    "name": f"{index:05d} {question[:_COLUMN_NAME_CHARS]}",
                    "query": query,
                    "output_type": "str",
                    "instructions": LEGALBENCH_INSTRUCTIONS,
                }
            )
            items.append(
                {
                    "id": column_id,
                    "document_id": document_id,
                    "column_id": column_id,
                    "question": query,
                    "answer": [text[start:end] for start, end in spans],
                    "answer_type": "span",
                    "evidence": [
                        {"start": start, "end": end, "text": text[start:end]}
                        for start, end in spans
                    ],
                }
            )
        _add_document(
            bundle,
            {
                "id": document_id,
                "title": Path(file_path).stem,
                "file_type": "text/plain",
                "text": text,
            },
            columns,
            corpus_id,
        )
    gold = {
        "name": f"LegalBench-RAG {benchmark}",
        "description": (
            f"{len(items)} of {len(eligible)} eligible tests "
            f"(of {len(tests)}) from benchmarks/{benchmark}.json; "
            f"sample={sample}, seed={seed}, max_document_chars={max_document_chars}."
        ),
        "items": items,
    }
    return bundle, gold


def _looks_like_table(paragraph: str) -> bool:
    lines = [line for line in paragraph.splitlines() if line.strip()]
    return len(lines) > 1 and all("|" in line for line in lines)


def _docmath_items(path: Path) -> list[Any]:
    if path.suffix == ".jsonl":
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            return [json.loads(line) for line in lines if line.strip()]
        except (OSError, ValueError) as exc:
            raise AdapterError(f"Cannot read {path}: {exc}") from exc
    raw = _load_json(path)
    if not isinstance(raw, list):
        raise AdapterError(f"{path} is not a list of DocMath-Eval items")
    return raw


def convert_docmath(
    path: str | Path, *, sample: int | None = None, seed: int = 0
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a DocMath-Eval file (e.g. ``complong_testmini.json``).

    Each item becomes its own document: the paragraphs joined by blank
    lines, with one structural annotation per paragraph (``Table`` for the
    markdown tables). Gold evidence is the paragraphs listed in
    ``paragraph_evidence`` and ``table_evidence``. Items without a numeric
    ``ground_truth`` are left out before sampling.

    Raises:
        AdapterError: the file is missing or malformed.
    """
    raw_items = _docmath_items(Path(path))
    eligible: list[dict[str, Any]] = []
    for position, item in enumerate(raw_items):
        try:
            truth = item["ground_truth"]
            paragraphs = item["paragraphs"]
            question_id = str(item["question_id"])
            question = item["question"]
        except (KeyError, TypeError) as exc:
            raise AdapterError(f"Item {position} of {path} is malformed: {exc}") from exc
        if isinstance(truth, bool) or not isinstance(truth, (int, float)):
            continue
        if not isinstance(paragraphs, list) or not isinstance(question, str):
            raise AdapterError(f"Item {position} of {path} is malformed")
        eligible.append(
            {
                "question_id": question_id,
                "question": question,
                "paragraphs": [str(paragraph) for paragraph in paragraphs],
                "truth": float(truth),
                "evidence": sorted(
                    {
                        int(i)
                        for key in ("paragraph_evidence", "table_evidence")
                        for i in item.get(key) or ()
                    }
                ),
            }
        )

    bundle = _empty_bundle()
    items: list[dict[str, Any]] = []
    for position in _sample(len(eligible), sample, seed):
        item = eligible[position]
        document_id = f"docmath-{item['question_id']}"
        annotations: list[dict[str, Any]] = []
        spans: list[tuple[int, int]] = []
        pieces: list[str] = []
        cursor = 0
        for number, paragraph in enumerate(item["paragraphs"]):
            if pieces:
                cursor += 2
            spans.append((cursor, cursor + len(paragraph)))
            pieces.append(paragraph)
            if paragraph.strip():
                annotations.append(
                    {
                        "id": f"{document_id}-p{number:04d}",
                        "raw_text": paragraph,
                        "structural": True,
                        "label": "Table" if _looks_like_table(paragraph) else "Paragraph",
                        "char_start": cursor,
                        "char_end": cursor + len(paragraph),
                    }
                )
            cursor += len(paragraph)
        text = "\n\n".join(pieces)
        column_id = f"docmath-{item['question_id']}"
        _add_document(
            bundle,
            {
                "id": document_id,
                "title": f"DocMath-Eval {item['question_id']}",
                "file_type": "text/plain",
                "text": text,
                "annotations": annotations,
            },
            [
                {
                    "id": column_id,
                    "name": item["question_id"],
                    "query": item["question"],
                    "output_type": "float",
                    "instructions": DOCMATH_INSTRUCTIONS,
                }
            ],
            DOCMATH_CORPUS_ID,
        )
        items.append(
            {
                "id": column_id,
                "document_id": document_id,
                "column_id": column_id,
                "question": item["question"],
                "answer": item["truth"],
                "answer_type": "number",
                "tolerance": DOCMATH_TOLERANCE,
                "evidence": [
                    {"start": spans[i][0], "end": spans[i][1], "text": text[spans[i][0] : spans[i][1]]}
                    for i in item["evidence"]
                    if 0 <= i < len(spans) and spans[i][0] < spans[i][1]
                ],
            }
        )
    gold = {
        "name": "DocMath-Eval",
        "description": (
            f"{len(items)} of {len(eligible)} items with a numeric ground truth "
            f"from {Path(path).name}; sample={sample}, seed={seed}."
        ),
        "items": items,
    }
    return bundle, gold


def write_conversion(
    bundle: dict[str, Any], gold: dict[str, Any], bundle_path: str | Path, gold_path: str | Path
) -> None:
    """Write a converted bundle and gold file as UTF-8 JSON."""
    for path, payload in ((Path(bundle_path), bundle), (Path(gold_path), gold)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
