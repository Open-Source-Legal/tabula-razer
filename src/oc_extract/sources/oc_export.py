""":class:`DocumentSource` over a native OpenContracts corpus export.

Reads the ``data.json`` of an OpenContracts corpus export (V1, V2 or V3),
from the export ZIP, its extracted directory, or the file itself, without
converting it:

* documents come from ``annotated_docs``, keyed by file name, which becomes
  the document id. ``pawls_file_content`` is the PDF token layer and
  ``content`` the text layer, falling back to the document's structural set
  for either. A PDF with a token layer takes the text derived from it, as
  the server's importer does (``pipeline/base/parser.py``): V1 exports can
  carry placeholder ``content``;
* annotations are ``labelled_text`` plus, for V2 and V3, the parser's
  structural annotations in ``structural_annotation_sets``, found through
  the document's ``structural_set_hash``. Each keeps its native
  ``annotation_json`` (v1 tokens, compact v2 or a character span),
  ``parent_id`` (which may point from one group into the other),
  ``long_description``, ``content_modalities`` and ``link_url``;
* ``annotationLabel`` is resolved through ``text_labels``. The server keys
  that map by label primary key and writes the key on ``labelled_text`` but
  the label name on structural annotations, so both resolve;
* relationships come from the document's ``relationships``, its structural
  set's ``structural_relationships`` and the corpus-level ``relationships``
  that touch its annotations, with ``relationshipLabel`` (a label name) and
  their source and target annotation ids.

An export holds one corpus; its ``corpus.id`` (or ``"corpus"`` when absent)
selects every document except the V3 ``Readme.CAML`` description article.
Exports carry no extraction columns, only manual-entry metadata columns,
so fieldsets come from a separate JSON file in the bundle's ``fieldsets``
shape. The PDFs in the ZIP are not read.

:meth:`OpenContractsExportSource.from_paths` parses the file one document
at a time (:func:`stream_export`) and keeps token layers as minified JSON
text, about a tenth of their parsed size, parsed again only when their
document loads.
"""

from __future__ import annotations

import json
import mimetypes
import re
import zipfile
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from oc_extract.constants import CAML_ARTICLE_TITLE, EXPORT_DATA_FILENAME
from oc_extract.layout import LayoutIndex, RawPawls, is_pdf_file_type
from oc_extract.models import (
    Annotation,
    Document,
    ExtractTarget,
    Fieldset,
    Relationship,
)
from oc_extract.sources.base import (
    DocumentSelection,
    DocumentSource,
    NotFoundError,
    SourceError,
)
from oc_extract.sources.bundle import BundleFieldset

_FIELDSETS = TypeAdapter(list[BundleFieldset])
#: Corpus id used when an export's ``corpus`` block has none.
DEFAULT_EXPORT_CORPUS_ID = "corpus"


def read_export_data(path: str | Path) -> bytes:
    """The ``data.json`` bytes of an export ZIP, directory or file."""
    path = Path(path)
    try:
        if path.is_dir():
            path = path / EXPORT_DATA_FILENAME
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                try:
                    return archive.read(EXPORT_DATA_FILENAME)
                except KeyError:
                    raise SourceError(
                        f"{path} has no {EXPORT_DATA_FILENAME}; is it an "
                        "OpenContracts corpus export?"
                    ) from None
        return path.read_bytes()
    except (OSError, zipfile.BadZipFile) as exc:
        raise SourceError(f"Cannot read export {path}: {exc}") from exc


def load_fieldsets(path: str | Path) -> list[BundleFieldset]:
    """Fieldsets from ``{"fieldsets": [...]}``, a list, or one fieldset."""
    path = Path(path)
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "fieldsets" in raw:
            raw = raw["fieldsets"]
        return _FIELDSETS.validate_python(raw if isinstance(raw, list) else [raw])
    except (OSError, ValueError, ValidationError) as exc:
        raise SourceError(f"Cannot load fieldsets {path}: {exc}") from exc


class _Labels:
    """Resolve ``annotationLabel`` values to ``(name, label_type)``."""

    def __init__(self, text_labels: Any) -> None:
        self._by_key: dict[str, Mapping[str, Any]] = {}
        self._by_id: dict[str, Mapping[str, Any]] = {}
        self._by_name: dict[str, Mapping[str, Any]] = {}
        for key, entry in (text_labels or {}).items():
            if not isinstance(entry, dict):
                continue
            self._by_key[str(key)] = entry
            if entry.get("id") is not None:
                self._by_id.setdefault(str(entry["id"]), entry)
            if entry.get("text"):
                self._by_name.setdefault(str(entry["text"]), entry)

    def resolve(self, value: Any, *, by_name: bool) -> tuple[str | None, str | None]:
        if value is None or value == "":
            return None, None
        key = str(value)
        lookups = (
            (self._by_name, self._by_key, self._by_id)
            if by_name
            else (self._by_key, self._by_id, self._by_name)
        )
        for lookup in lookups:
            entry = lookup.get(key)
            if entry is not None:
                label_type = entry.get("label_type")
                return str(entry.get("text") or key), (
                    str(label_type) if label_type else None
                )
        return key, None


def _optional_str(value: Any) -> str | None:
    return None if value is None or value == "" else str(value)


def _pack(record: Mapping[str, Any], layer_key: str) -> tuple[dict[str, Any], str | None]:
    """``record`` without its token layer, and that layer as minified JSON."""
    layer = record.get(layer_key)
    packed = (
        json.dumps(layer, ensure_ascii=False, separators=(",", ":"))
        if isinstance(layer, (list, dict)) and layer
        else None
    )
    return {k: v for k, v in record.items() if k != layer_key}, packed


def _annotation(
    raw: Any, labels: _Labels, *, fallback_id: str, structural: bool
) -> Annotation | None:
    if not isinstance(raw, dict):
        return None
    label, label_type = labels.resolve(raw.get("annotationLabel"), by_name=structural)
    native = raw.get("annotation_json")
    modalities = raw.get("content_modalities")
    page = raw.get("page")
    return Annotation(
        id=_optional_str(raw.get("id")) or fallback_id,
        raw_text=str(raw.get("rawText") or ""),
        page=page if type(page) is int and page >= 0 else 0,
        structural=bool(raw.get("structural", structural)),
        label=label,
        label_type=label_type,
        annotation_type=_optional_str(raw.get("annotation_type")),
        parent_id=_optional_str(raw.get("parent_id")),
        long_description=raw.get("long_description"),
        annotation_json=native if isinstance(native, dict) and native else None,
        content_modalities=tuple(
            m for m in modalities if isinstance(m, str)
        ) if isinstance(modalities, list) else (),
        link_url=_optional_str(raw.get("link_url")),
    )


def _relationship(raw: Any, labels: _Labels, *, fallback_id: str) -> Relationship | None:
    if not isinstance(raw, dict):
        return None
    # Exports name relationship labels by text (``label`` in bulk sidecars).
    label, _ = labels.resolve(
        raw.get("relationshipLabel") or raw.get("label"), by_name=True
    )

    def ids(key: str) -> tuple[str, ...]:
        values = raw.get(key)
        if not isinstance(values, list):
            return ()
        return tuple(str(v) for v in values if v is not None and v != "")

    return Relationship(
        id=_optional_str(raw.get("id")) or fallback_id,
        label=label,
        source_annotation_ids=ids("source_annotation_ids"),
        target_annotation_ids=ids("target_annotation_ids"),
        structural=bool(raw.get("structural", False)),
    )


class _NotAnObject(ValueError):
    pass


_JSON_WHITESPACE = re.compile(r"[ \t\n\r]*")
#: Members read one entry at a time, so loading holds one document's parsed
#: tree (with its token layer) at a time rather than the whole export's.
STREAMED_MEMBERS = ("annotated_docs", "structural_annotation_sets")


def stream_export(
    raw: bytes, on_entry: Callable[[str, str, Any], None]
) -> tuple[dict[str, Any], set[str]]:
    """Parse ``data.json`` as ``json.loads`` would, entry by entry.

    Each entry of a :data:`STREAMED_MEMBERS` object goes to
    ``on_entry(member, key, value)`` as soon as it is parsed, instead of
    into the result. Returns the other top-level members, and which
    streamed members were objects. A repeated entry key reaches
    ``on_entry`` again (the last wins, as in ``json.loads``); a repeated
    streamed member is an error rather than a silent merge. Raises
    ``ValueError`` for invalid JSON, and its subclass ``_NotAnObject`` for
    valid JSON that is not an object.
    """
    text = raw.decode(json.detect_encoding(raw), "surrogatepass")
    decoder = json.JSONDecoder()

    def skip(i: int) -> int:
        match = _JSON_WHITESPACE.match(text, i)
        assert match is not None  # the pattern matches the empty string
        return match.end()

    def walk(i: int, member: Callable[[str, int], int]) -> int:
        i = skip(i)
        if text[i : i + 1] != "{":
            raise ValueError(f"Expecting '{{' at char {i}")
        i = skip(i + 1)
        if text[i : i + 1] == "}":
            return i + 1
        while True:
            if text[i : i + 1] != '"':
                raise ValueError(f"Expecting property name at char {i}")
            key, i = decoder.raw_decode(text, i)
            i = skip(i)
            if text[i : i + 1] != ":":
                raise ValueError(f"Expecting ':' at char {i}")
            i = skip(member(key, skip(i + 1)))
            delimiter = text[i : i + 1]
            if delimiter == "}":
                return i + 1
            if delimiter != ",":
                raise ValueError(f"Expecting ',' or '}}' at char {i}")
            i = skip(i + 1)

    rest: dict[str, Any] = {}
    streamed: set[str] = set()

    def top(key: str, i: int) -> int:
        if key in STREAMED_MEMBERS and text[i : i + 1] == "{":
            if key in streamed:
                raise ValueError(f"Duplicate {key} member")
            streamed.add(key)
            rest.pop(key, None)

            def entry(name: str, j: int) -> int:
                value, end = decoder.raw_decode(text, j)
                on_entry(key, name, value)
                return end

            return walk(i, entry)
        value, end = decoder.raw_decode(text, i)
        rest[key] = value
        streamed.discard(key)
        return end

    start = skip(0)
    if text[start : start + 1] != "{":
        json.loads(text)  # invalid JSON raises here
        raise _NotAnObject("not a JSON object")
    end = skip(walk(start, top))
    if end != len(text):
        raise ValueError(f"Extra data at char {end}")
    return rest, streamed


class OpenContractsExportSource(DocumentSource):
    """Serve an OpenContracts corpus export's ``data.json`` from memory."""

    def __init__(
        self,
        data: Mapping[str, Any],
        fieldsets: Sequence[BundleFieldset],
        *,
        identity: str | None = None,
    ) -> None:
        self._start(fieldsets, identity)
        docs = data.get("annotated_docs")
        if not isinstance(docs, dict):
            raise SourceError("Export data.json has no annotated_docs object.")
        sets = data.get("structural_annotation_sets")
        for member, entries in (("annotated_docs", docs), ("structural_annotation_sets", sets)):
            for key, value in (entries.items() if isinstance(entries, dict) else ()):
                self._add(member, key, value)
        self._finish(data)

    @classmethod
    def from_paths(
        cls, export_path: str | Path, fieldsets_path: str | Path
    ) -> OpenContractsExportSource:
        """Load an export, holding one document's parsed tree at a time."""
        raw = read_export_data(export_path)
        source = cls.__new__(cls)
        source._start(
            load_fieldsets(fieldsets_path),
            f"oc-export:{sha256(raw).hexdigest()}",
        )
        try:
            rest, streamed = stream_export(raw, source._add)
        except _NotAnObject:
            raise SourceError(f"Export {export_path} is not a JSON object.") from None
        except ValueError as exc:
            raise SourceError(f"Export {export_path} is not valid JSON: {exc}") from exc
        if "annotated_docs" not in streamed:
            raise SourceError("Export data.json has no annotated_docs object.")
        source._finish(rest)
        return source

    def _start(self, fieldsets: Sequence[BundleFieldset], identity: str | None) -> None:
        self._docs: dict[str, Mapping[str, Any]] = {}
        self._sets: dict[str, Mapping[str, Any]] = {}
        self._layers: dict[tuple[str, str], str] = {}
        self._fieldsets = {f.id: f for f in fieldsets}
        self._identity = identity

    def _add(self, member: str, key: str, value: Any) -> None:
        """Keep one export entry, its token layer packed as JSON text."""
        if not isinstance(value, dict):
            return
        record, layer = _pack(value, "pawls_file_content")
        kind = "doc" if member == "annotated_docs" else "set"
        (self._docs if kind == "doc" else self._sets)[str(key)] = record
        if layer:
            self._layers[(kind, str(key))] = layer
        else:
            self._layers.pop((kind, str(key)), None)

    def _finish(self, data: Mapping[str, Any]) -> None:
        self._labels = _Labels(data.get("text_labels"))
        corpus = data.get("corpus")
        corpus_id = corpus.get("id") if isinstance(corpus, dict) else None
        self.corpus_id = _optional_str(corpus_id) or DEFAULT_EXPORT_CORPUS_ID
        corpus_relationships = data.get("relationships")
        self._corpus_relationships: list[Any] = (
            corpus_relationships if isinstance(corpus_relationships, list) else []
        )
        self._corpus_relationships_by_annotation: dict[str, list[int]] | None = None

    def checkpoint_identity(self) -> str | None:
        return self._identity

    def _require(self, document_id: str) -> Mapping[str, Any]:
        try:
            return self._docs[document_id]
        except KeyError:
            raise NotFoundError(f"Document {document_id} not found") from None

    def _structural_set(self, doc: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._sets.get(self._set_key(doc), {})

    @staticmethod
    def _set_key(doc: Mapping[str, Any]) -> str:
        return str(doc.get("structural_set_hash") or "")

    def _layer(self, document_id: str) -> RawPawls | None:
        doc = self._require(document_id)
        packed = self._layers.get(("doc", document_id)) or self._layers.get(
            ("set", self._set_key(doc))
        )
        if packed is None:
            return None
        layer: RawPawls = json.loads(packed)
        return layer

    def _public(self, name: str) -> Document:
        doc = self._docs[name]
        page_count = doc.get("page_count")
        return Document(
            id=name,
            title=_optional_str(doc.get("title")) or name,
            file_type=_optional_str(doc.get("file_type")) or mimetypes.guess_type(name)[0],
            page_count=page_count if type(page_count) is int else None,
        )

    async def get_fieldset(self, fieldset_id: str) -> Fieldset:
        try:
            fieldset = self._fieldsets[fieldset_id]
        except KeyError:
            raise NotFoundError(f"Fieldset {fieldset_id} not found") from None
        return Fieldset(
            id=fieldset.id,
            name=fieldset.name,
            description=fieldset.description,
            columns=tuple(fieldset.columns),
        )

    async def get_extract(self, extract_id: str) -> ExtractTarget:
        raise NotFoundError(
            f"Extract {extract_id} not found: corpus exports carry no extracts. "
            "Select documents with --corpus or --document."
        )

    async def list_documents(self, selection: DocumentSelection) -> list[Document]:
        if selection.corpus_id and selection.corpus_id != self.corpus_id:
            raise NotFoundError(
                f"Corpus {selection.corpus_id} not found; this export holds "
                f"corpus {self.corpus_id!r}."
            )
        if selection.document_ids:
            for document_id in selection.document_ids:
                self._require(document_id)
            return [self._public(i) for i in selection.document_ids]
        return [
            self._public(name)
            for name, doc in self._docs.items()
            if doc.get("title") != CAML_ARTICLE_TITLE
        ]

    async def get_document_text(self, document: Document) -> str:
        doc = self._require(document.id)
        if is_pdf_file_type(self._public(document.id).file_type):
            layout = LayoutIndex.from_pawls(self._layer(document.id))
            if layout is not None and layout.text:
                return layout.text
        text = doc.get("content") or self._structural_set(doc).get("txt_content")
        return text if isinstance(text, str) else ""

    async def get_pawls_pages(self, document: Document) -> RawPawls | None:
        return self._layer(document.id)

    def _raw_annotation_groups(
        self, doc: Mapping[str, Any]
    ) -> tuple[tuple[Any, bool], tuple[Any, bool]]:
        return (
            (doc.get("labelled_text"), False),
            (self._structural_set(doc).get("structural_annotations"), True),
        )

    async def get_relationships(
        self, document: Document, corpus_id: str | None
    ) -> list[Relationship]:
        """The document's, its structural set's, and the corpus's relationships
        with an endpoint among its annotations."""
        doc = self._require(document.id)
        relationships: list[Relationship] = []
        set_key = self._set_key(doc)
        groups: list[tuple[Any, str]] = [
            (doc.get("relationships"), f"{document.id}#relationship"),
            (
                self._structural_set(doc).get("structural_relationships"),
                f"set:{set_key}#relationship",
            ),
        ]
        for raw_relationships, prefix in groups:
            for position, raw in enumerate(
                raw_relationships if isinstance(raw_relationships, list) else ()
            ):
                relationship = _relationship(
                    raw, self._labels, fallback_id=f"{prefix}-{position}"
                )
                if relationship is not None:
                    relationships.append(relationship)
        if self._corpus_relationships:
            ids = {
                str(raw["id"])
                for raw_annotations, _ in self._raw_annotation_groups(doc)
                if isinstance(raw_annotations, list)
                for raw in raw_annotations
                if isinstance(raw, dict) and raw.get("id") not in (None, "")
            }
            by_annotation = self._corpus_index()
            for position in sorted({p for i in ids for p in by_annotation.get(i, ())}):
                relationship = _relationship(
                    self._corpus_relationships[position],
                    self._labels,
                    fallback_id=f"corpus#relationship-{position}",
                )
                if relationship is not None:
                    relationships.append(relationship)
        return relationships

    def _corpus_index(self) -> dict[str, list[int]]:
        """Corpus-level relationship positions per endpoint annotation id."""
        if self._corpus_relationships_by_annotation is None:
            index: dict[str, list[int]] = {}
            for position, raw in enumerate(self._corpus_relationships):
                if not isinstance(raw, dict):
                    continue
                for key in ("source_annotation_ids", "target_annotation_ids"):
                    for value in raw.get(key) or ():
                        index.setdefault(str(value), []).append(position)
            self._corpus_relationships_by_annotation = index
        return self._corpus_relationships_by_annotation

    async def get_annotations(
        self, document: Document, corpus_id: str | None
    ) -> list[Annotation]:
        doc = self._require(document.id)
        annotations: list[Annotation] = []
        groups = self._raw_annotation_groups(doc)
        for raw_annotations, structural in groups:
            if not isinstance(raw_annotations, list):
                continue
            prefix = "structural" if structural else "labelled"
            for position, raw in enumerate(raw_annotations):
                annotation = _annotation(
                    raw,
                    self._labels,
                    fallback_id=f"{document.id}#{prefix}-{position}",
                    structural=structural,
                )
                if annotation is not None:
                    annotations.append(annotation)
        return annotations
