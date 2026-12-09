"""A small OpenContracts V2 corpus export, shaped like the server writes it.

``nda.pdf`` is a two-page PDF whose confidentiality sentence appears on both
pages, with an image token mid-page and a ``´`` the server's text layer
turns into ``'``. Its parser output lives in a structural annotation set
(label names, compact v2 and v1 token JSON); its user annotations live in
``labelled_text`` (label primary keys resolved through ``text_labels``):

* ``101`` marks the *second* occurrence of the repeated sentence and has no
  parent, so a text search would place it on page 0;
* the structural paragraphs keep the parser's ``´`` in ``rawText``, which the
  text layer no longer contains, so a text search cannot find them;
* ``102`` is a compact-JSON clause carrying ``link_url``;
* ``103`` has OCR-mangled ``rawText`` that no text search can find.

Relationships come in all three places an export keeps them: the
document's own (``REFERENCES``, one endpoint in another document), the
structural set's (an ``OC_SUBTREE_GROUP`` row) and the corpus level
(``DEFINES``, from ``nda.pdf`` to ``notes.txt``).

``notes.txt`` is a text document with a character-span annotation, and
``Readme.CAML`` is the V3-style corpus article that corpus runs skip.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

IMAGE = None  # an image token: empty text, image metadata

PAGE_WORDS = [
    ["MUTUAL", "NON-DISCLOSURE", "AGREEMENT", IMAGE, "1.", "Confidentiality",
     "Each", "party", "shall", "keep", "it´s", "information", "confidential."],
    ["2.", "Confidentiality", "Each", "party", "shall", "keep", "it´s",
     "information", "confidential.", "3.", "Governing", "Law", "This",
     "Agreement", "is", "governed", "by", "the", "laws", "of", "the", "State",
     "of", "Delaware."],
]
SENTENCE_RAW = "Each party shall keep it´s information confidential."
SENTENCE = "Each party shall keep it's information confidential."
NOTES = "Reviewer notes: the Effective Date is March 3, 2025. Signed by Jane Roe."
CORPUS_ID = "7"


def token(page: int, index: int, word: str | None) -> dict[str, Any]:
    box = {
        "x": 50.5 + (index % 6) * 81.25,
        "y": 100.25 + (index // 6) * 14.75 + page * 3,
        "width": 6.1 * max(len(word or ""), 4),
        "height": 11.3,
    }
    if word is None:
        return {**box, "text": "", "is_image": True, "image_path": "img/p0.png"}
    return {**box, "text": word}


PAWLS = [
    {
        "page": {"width": 612.0, "height": 792.0, "index": page},
        "tokens": [token(page, i, word) for i, word in enumerate(words)],
    }
    for page, words in enumerate(PAGE_WORDS)
]
# The text layer the server saves for a PDF: every token, one space apart,
# with ´ consolidated to '.
CONTENT = " ".join(
    (t["text"] or "") for page in PAWLS for t in page["tokens"]
).replace("´", "'")


def bounds(page: int, indices: range) -> dict[str, float]:
    tokens = [PAWLS[page]["tokens"][i] for i in indices]
    return {
        "top": min(t["y"] for t in tokens),
        "bottom": max(t["y"] + t["height"] for t in tokens),
        "left": min(t["x"] for t in tokens),
        "right": max(t["x"] + t["width"] for t in tokens),
    }


def compact(page: int, indices: range) -> dict[str, Any]:
    b = bounds(page, indices)
    return {
        "v": 2,
        "p": {
            str(page): {
                "b": [b["top"], b["left"], b["right"], b["bottom"]],
                "t": f"{indices.start}-{indices.stop - 1}",
            }
        },
    }


def verbose(page: int, indices: range, raw_text: str) -> dict[str, Any]:
    return {
        str(page): {
            "bounds": bounds(page, indices),
            "tokensJsons": [{"pageIndex": page, "tokenIndex": i} for i in indices],
            "rawText": raw_text,
        }
    }


def words(page: int, indices: range) -> str:
    return " ".join(PAWLS[page]["tokens"][i]["text"] for i in indices)


def structural(
    id: str, label: str, page: int, indices: range, parent: str | None, json_: Any
) -> dict[str, Any]:
    return {
        "id": id,
        "annotationLabel": label,
        "rawText": words(page, indices),
        "page": page,
        "annotation_json": json_,
        "parent_id": parent,
        "annotation_type": "TOKEN_LABEL",
        "structural": True,
    }


STRUCTURAL = [
    structural("s-title", "Title", 0, range(0, 3), None, compact(0, range(0, 3))),
    structural("s-1", "Section Header", 0, range(4, 6), None, compact(0, range(4, 6))),
    structural("s-1-p", "Paragraph", 0, range(6, 13), "s-1", compact(0, range(6, 13))),
    structural("s-2", "Section Header", 1, range(0, 2), None, compact(1, range(0, 2))),
    structural("s-2-p", "Paragraph", 1, range(2, 9), "s-2", compact(1, range(2, 9))),
    structural("s-3", "Section Header", 1, range(9, 12), None, compact(1, range(9, 12))),
    structural(
        "s-3-p", "Paragraph", 1, range(12, 24), "s-3",
        verbose(1, range(12, 24), words(1, range(12, 24))),
    ),
]

LABELLED = [
    {
        "id": "101",
        "annotationLabel": "70",
        "rawText": SENTENCE,
        "page": 1,
        "annotation_json": verbose(1, range(2, 9), SENTENCE),
        "parent_id": None,
        "annotation_type": "TOKEN_LABEL",
        "structural": False,
        "content_modalities": ["TEXT"],
        "long_description": "Survives **termination**.",
    },
    {
        "id": "102",
        "annotationLabel": "80",
        "rawText": words(1, range(12, 24)),
        "page": 1,
        "annotation_json": compact(1, range(12, 24)),
        "parent_id": "s-3",
        "annotation_type": "TOKEN_LABEL",
        "structural": False,
        "link_url": "https://example.com/delaware",
    },
    {
        "id": "103",
        "annotationLabel": "70",
        "rawText": "Each party sha11 keep its inforrnation confidentiaI",
        "page": 0,
        "annotation_json": compact(0, range(6, 13)),
        "parent_id": None,
        "annotation_type": "TOKEN_LABEL",
        "structural": False,
    },
]

NOTES_SPAN = (NOTES.index("Jane Roe"), NOTES.index("Jane Roe") + len("Jane Roe"))


def label(pk: str, text: str, label_type: str) -> dict[str, Any]:
    return {
        "id": pk,
        "text": text,
        "label_type": label_type,
        "color": "#000000",
        "description": "",
        "icon": "tag",
    }


def export_data() -> dict[str, Any]:
    return {
        "version": "2.0",
        "annotated_docs": {
            "nda.pdf": {
                "title": "Mutual NDA",
                "content": CONTENT,
                "description": None,
                "page_count": 2,
                "pawls_file_content": PAWLS,
                "doc_labels": [],
                "labelled_text": LABELLED,
                "relationships": [
                    {
                        "id": "r-ref",
                        "relationshipLabel": "REFERENCES",
                        "source_annotation_ids": ["102"],
                        "target_annotation_ids": ["101", "999"],
                        "structural": False,
                    }
                ],
                "file_type": "application/pdf",
                "structural_set_hash": "sha-nda",
            },
            "notes.txt": {
                "title": "Reviewer notes",
                "content": NOTES,
                "description": None,
                "page_count": 1,
                "pawls_file_content": [],
                "doc_labels": [],
                "labelled_text": [
                    {
                        "id": "201",
                        "annotationLabel": "90",
                        "rawText": "Jane Roe",
                        "page": 1,
                        "annotation_json": {
                            "start": NOTES_SPAN[0],
                            "end": NOTES_SPAN[1],
                            "text": "Jane Roe",
                        },
                        "parent_id": None,
                        "annotation_type": "SPAN_LABEL",
                        "structural": False,
                    }
                ],
                "file_type": "text/plain",
                "structural_set_hash": None,
            },
            "Readme.CAML": {
                "title": "Readme.CAML",
                "content": "# NDA corpus",
                "description": None,
                "page_count": 1,
                "pawls_file_content": [],
                "doc_labels": [],
                "labelled_text": [],
                "file_type": "text/markdown",
            },
        },
        "doc_labels": {},
        "text_labels": {
            "70": label("70", "Confidentiality Clause", "TOKEN_LABEL"),
            "80": label("80", "Governing Law Clause", "TOKEN_LABEL"),
            "90": label("90", "Party", "SPAN_LABEL"),
            "71": label("71", "REFERENCES", "RELATIONSHIP_LABEL"),
            "72": label("72", "DEFINES", "RELATIONSHIP_LABEL"),
        },
        "corpus": {
            "id": int(CORPUS_ID),
            "title": "NDAs",
            "description": "Mutual non-disclosure agreements",
            "icon_data": None,
            "icon_name": "icon.png",
            "creator": "reviewer@example.com",
            "label_set": "ls-1",
        },
        "label_set": {
            "id": "ls-1",
            "title": "NDA labels",
            "description": "",
            "icon_data": None,
            "icon_name": "icon.png",
            "creator": "reviewer@example.com",
        },
        "structural_annotation_sets": {
            "sha-nda": {
                "content_hash": "sha-nda",
                "parser_name": "docling",
                "parser_version": "1",
                "page_count": 2,
                "token_count": sum(len(p["tokens"]) for p in PAWLS),
                "pawls_file_content": PAWLS,
                "txt_content": CONTENT,
                "structural_annotations": STRUCTURAL,
                "structural_relationships": [
                    {
                        "id": "sg-3",
                        "relationshipLabel": "OC_SUBTREE_GROUP",
                        "source_annotation_ids": ["s-3"],
                        "target_annotation_ids": ["s-3-p"],
                        "structural": True,
                    }
                ],
            }
        },
        "folders": [],
        "document_paths": [],
        "relationships": [
            {
                "id": "r-corpus",
                "relationshipLabel": "DEFINES",
                "source_annotation_ids": ["103"],
                "target_annotation_ids": ["201"],
                "structural": False,
            },
            {
                "id": "r-elsewhere",
                "relationshipLabel": "DEFINES",
                "source_annotation_ids": ["x-1"],
                "target_annotation_ids": ["x-2"],
                "structural": False,
            },
        ],
        "agent_config": {
            "corpus_agent_instructions": None,
            "document_agent_instructions": None,
        },
        "md_description": None,
        "md_description_revisions": [],
        "post_processors": [],
    }


FIELDSETS = {
    "fieldsets": [
        {
            "id": "fs-nda",
            "name": "NDA terms",
            "columns": [
                {
                    "id": "col-law",
                    "name": "Governing Law",
                    "query": "Which jurisdiction's law governs?",
                }
            ],
        }
    ]
}


def write_zip(directory: Path, data: dict[str, Any] | None = None) -> Path:
    path = directory / "corpus_export.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.json", json.dumps(data or export_data()))
        archive.writestr("nda.pdf", b"%PDF-1.4 not read")
    return path


def write_fieldsets(directory: Path, fieldsets: Any = FIELDSETS) -> Path:
    path = directory / "fieldsets.json"
    path.write_text(json.dumps(fieldsets), encoding="utf-8")
    return path
