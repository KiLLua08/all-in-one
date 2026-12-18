"""Loading and validation of processed chunk JSONL files.

The processor writes one JSON object per line to
``data/processed/kubernetes/{version}/chunks.jsonl``.  This module reads those
files back for indexing, validating every record against the 15-field chunk
schema produced by :mod:`all_in_one.ingestion.chunker`.

Validation is strict: a malformed line, a missing field, a wrong type, or a
duplicate ``chunk_id`` raises :class:`ChunkValidationError` with the file path
and line number — malformed records are never silently skipped.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# The 15 fields emitted by ``Chunk.to_dict()`` in ingestion.chunker.
CHUNK_FIELDS = (
    "chunk_id",
    "doc_id",
    "version",
    "source_rel_path",
    "url",
    "citation_url",
    "title",
    "section_path",
    "heading_path",
    "anchor",
    "content_type",
    "chunk_index",
    "text",
    "char_count",
    "content_hash",
)

_STRING_FIELDS = frozenset(CHUNK_FIELDS) - {"chunk_index", "char_count"}
_INT_FIELDS = frozenset({"chunk_index", "char_count"})


class ChunkValidationError(ValueError):
    """Raised when a chunk record fails schema validation.

    The message always includes the source file path and line number (when the
    error originates from a specific line).
    """


def _validate_record(record: Any, *, source: str, line_no: int) -> dict[str, Any]:
    """Validate one decoded JSON value against the chunk schema."""
    if not isinstance(record, dict):
        raise ChunkValidationError(
            f"{source}:{line_no}: expected a JSON object, got {type(record).__name__}"
        )
    missing = [f for f in CHUNK_FIELDS if f not in record]
    if missing:
        raise ChunkValidationError(
            f"{source}:{line_no}: missing required field(s): {', '.join(missing)}"
        )
    for field in _STRING_FIELDS:
        value = record[field]
        if not isinstance(value, str):
            raise ChunkValidationError(
                f"{source}:{line_no}: field {field!r} must be str, "
                f"got {type(value).__name__}"
            )
    for field in _INT_FIELDS:
        value = record[field]
        # bool is a subclass of int; reject it explicitly.
        if not isinstance(value, int) or isinstance(value, bool):
            raise ChunkValidationError(
                f"{source}:{line_no}: field {field!r} must be int, "
                f"got {type(value).__name__}"
            )
    return record


def iter_chunk_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield validated chunk records from a JSONL file, one per line.

    Blank lines are skipped.  Every other line must contain a JSON object that
    satisfies the chunk schema; any violation raises
    :class:`ChunkValidationError` with path and line number.  Duplicate
    ``chunk_id`` values within the file also raise.

    Raises:
        FileNotFoundError: if *path* does not exist.
        ChunkValidationError: on malformed JSON, schema violations, or
            duplicate chunk IDs.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"chunk file not found: {path}")

    seen_ids: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ChunkValidationError(
                    f"{path}:{line_no}: malformed JSON: {exc.msg}"
                ) from exc
            record = _validate_record(record, source=str(path), line_no=line_no)
            chunk_id = record["chunk_id"]
            if chunk_id in seen_ids:
                raise ChunkValidationError(
                    f"{path}:{line_no}: duplicate chunk_id {chunk_id!r} "
                    f"(first seen on line {seen_ids[chunk_id]})"
                )
            seen_ids[chunk_id] = line_no
            yield record


def load_chunks(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate all chunk records from a JSONL file.

    Returns an empty list for an empty (or whitespace-only) file.  See
    :func:`iter_chunk_records` for the full validation contract.
    """
    return list(iter_chunk_records(path))
