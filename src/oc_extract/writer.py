"""One JSONL file per column, written as cells complete.

Each line is an :class:`~oc_extract.models.ExtractionRecord`. Files are
flushed after every line. ``resume=True`` recovers settled lines
(``completed`` / ``not_found``) and drops failed or torn lines.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO

from oc_extract.constants import (
    JSONL_SUFFIX,
    MAX_FILENAME_SLUG_CHARS,
    RESERVED_NAME_SUFFIX,
    WINDOWS_RESERVED_NAMES,
)
from oc_extract.models import (
    SETTLED_STATUSES,
    Column,
    ExtractionRecord,
    ExtractionStatus,
)

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    """Lowercase ASCII slug safe as a file name on Linux, macOS and Windows."""
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    slug = slug[:MAX_FILENAME_SLUG_CHARS].rstrip("-")
    if slug in WINDOWS_RESERVED_NAMES:
        slug += RESERVED_NAME_SUFFIX
    return slug


def column_filenames(columns: Sequence[Column]) -> dict[str, str]:
    """Unique ``column_id -> file name``, derived from the column names."""
    names: dict[str, str] = {}
    taken: set[str] = set()
    for position, column in enumerate(columns, start=1):
        base = slugify(column.name) or f"column-{position}"
        candidate, suffix = base, 2
        while candidate in taken:
            candidate, suffix = f"{base}-{suffix}", suffix + 1
        taken.add(candidate)
        names[column.id] = candidate + JSONL_SUFFIX
    return names


@contextmanager
def atomic_text_writer(path: Path) -> Iterator[IO[str]]:
    """Replace a file only after its new contents are fully written."""
    temporary = NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(temporary.name)
    try:
        with temporary:
            yield temporary
            temporary.flush()
            os.fsync(temporary.fileno())
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


class JsonlWriters:
    """Append-only JSONL writers keyed by column id."""

    def __init__(
        self, output_dir: Path, columns: Sequence[Column], *, resume: bool = False
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.paths = {
            column_id: output_dir / name
            for column_id, name in column_filenames(columns).items()
        }
        self.counts: dict[str, Counter[str]] = {c.id: Counter() for c in columns}
        self._settled: set[tuple[str, str]] = set()
        self._handles: dict[str, IO[str]] = {}
        try:
            for column in columns:
                path = self.paths[column.id]
                if resume and path.exists():
                    with atomic_text_writer(path) as replacement:
                        replacement.writelines(self._settled_lines(path, column.id))
                # ``newline="\n"`` keeps LF line endings on Windows too.
                self._handles[column.id] = path.open(
                    "a" if resume else "w", encoding="utf-8", newline="\n"
                )
        except BaseException:
            self.close()
            raise

    def _settled_lines(self, path: Path, column_id: str) -> Iterator[str]:
        # Binary iteration splits on LF only. Decode records independently so
        # a torn multibyte character cannot prevent recovery of earlier rows.
        with path.open("rb") as checkpoint:
            for line_no, raw in enumerate(checkpoint, start=1):
                if not raw.strip():
                    continue
                try:
                    line = raw.decode("utf-8")
                    record = json.loads(line)
                    status = ExtractionStatus(record["status"])
                    document_id = record["document_id"]
                    if not isinstance(document_id, str):
                        raise ValueError("invalid document ID")
                except (ValueError, KeyError, TypeError):
                    logger.warning("Dropping unreadable line %d of %s", line_no, path)
                    continue
                if (
                    record.get("column_id") != column_id
                    or status not in SETTLED_STATUSES
                ):
                    continue
                key = (column_id, document_id)
                if key in self._settled:
                    continue
                self._settled.add(key)
                self.counts[column_id][status.value] += 1
                yield line.rstrip("\r\n") + "\n"

    def is_settled(self, column_id: str, document_id: str) -> bool:
        return (column_id, document_id) in self._settled

    def write(self, record: ExtractionRecord) -> None:
        handle = self._handles[record.column_id]
        handle.write(record.model_dump_json() + "\n")
        handle.flush()
        self.counts[record.column_id][record.status.value] += 1
        if record.status in SETTLED_STATUSES:
            self._settled.add((record.column_id, record.document_id))

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
