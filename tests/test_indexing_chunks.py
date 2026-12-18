"""Tests for chunk JSONL loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from all_in_one.indexing.chunks import (
    CHUNK_FIELDS,
    ChunkValidationError,
    iter_chunk_records,
    load_chunks,
)


def _record(**overrides) -> dict:
    """Build a minimal valid chunk record with optional overrides."""
    record = {
        "chunk_id": "chk-abc123",
        "doc_id": "doc-def456",
        "version": "v1.29",
        "source_rel_path": "concepts/pods.md",
        "url": "https://kubernetes.io/docs/concepts/pods",
        "citation_url": "https://kubernetes.io/docs/concepts/pods#pods",
        "title": "Pods",
        "section_path": "Concepts > Workloads",
        "heading_path": "Pods",
        "anchor": "pods",
        "content_type": "concept",
        "chunk_index": 0,
        "text": "Pod content here.",
        "char_count": 17,
        "content_hash": "a" * 64,
    }
    record.update(overrides)
    return record


def _write_jsonl(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestValidRecords:
    def test_single_valid_record(self, tmp_path):
        f = _write_jsonl(tmp_path / "chunks.jsonl", [json.dumps(_record())])
        chunks = load_chunks(f)
        assert len(chunks) == 1
        assert chunks[0]["chunk_id"] == "chk-abc123"
        assert chunks[0]["version"] == "v1.29"

    def test_multiple_records(self, tmp_path):
        records = [
            _record(chunk_id="chk-1", chunk_index=0),
            _record(chunk_id="chk-2", chunk_index=1, anchor=""),
            _record(chunk_id="chk-3", chunk_index=2, version="v1.30"),
        ]
        f = _write_jsonl(tmp_path / "chunks.jsonl", [json.dumps(r) for r in records])
        chunks = load_chunks(f)
        assert [c["chunk_id"] for c in chunks] == ["chk-1", "chk-2", "chk-3"]

    def test_schema_covers_all_chunk_fields(self):
        assert set(CHUNK_FIELDS) == set(_record().keys())

    def test_blank_lines_skipped(self, tmp_path):
        f = tmp_path / "chunks.jsonl"
        f.write_text(
            "\n" + json.dumps(_record()) + "\n\n   \n" + json.dumps(_record(chunk_id="chk-2")) + "\n",
            encoding="utf-8",
        )
        assert len(load_chunks(f)) == 2

    def test_iter_chunk_records_is_lazy(self, tmp_path):
        f = _write_jsonl(tmp_path / "chunks.jsonl", [json.dumps(_record())])
        gen = iter_chunk_records(f)
        assert next(gen)["chunk_id"] == "chk-abc123"
        with pytest.raises(StopIteration):
            next(gen)


class TestInvalidRecords:
    def test_missing_required_field(self, tmp_path):
        bad = _record()
        del bad["text"]
        f = _write_jsonl(tmp_path / "chunks.jsonl", [json.dumps(bad)])
        with pytest.raises(ChunkValidationError, match=r"chunks\.jsonl:1.*text"):
            load_chunks(f)

    @pytest.mark.parametrize(
        "field,bad_value",
        [
            ("chunk_id", 123),
            ("version", None),
            ("chunk_index", "0"),
            ("chunk_index", True),  # bool is not a valid int
            ("char_count", 1.5),
            ("text", ["not", "a", "string"]),
        ],
    )
    def test_incorrect_field_types(self, tmp_path, field, bad_value):
        f = _write_jsonl(
            tmp_path / "chunks.jsonl", [json.dumps(_record(**{field: bad_value}))]
        )
        with pytest.raises(ChunkValidationError, match=field):
            load_chunks(f)

    def test_malformed_json_reports_line_number(self, tmp_path):
        good = json.dumps(_record())
        bad = '{"chunk_id": "chk-x",'
        f = _write_jsonl(tmp_path / "chunks.jsonl", [good, bad, json.dumps(_record(chunk_id="chk-2"))])
        with pytest.raises(ChunkValidationError, match=r"chunks\.jsonl:2"):
            load_chunks(f)

    def test_non_object_json_rejected(self, tmp_path):
        f = _write_jsonl(tmp_path / "chunks.jsonl", ["[1, 2, 3]"])
        with pytest.raises(ChunkValidationError, match="expected a JSON object"):
            load_chunks(f)

    def test_duplicate_chunk_ids_rejected(self, tmp_path):
        lines = [
            json.dumps(_record(chunk_id="chk-dup")),
            json.dumps(_record(chunk_id="chk-other")),
            json.dumps(_record(chunk_id="chk-dup", chunk_index=1)),
        ]
        f = _write_jsonl(tmp_path / "chunks.jsonl", lines)
        with pytest.raises(ChunkValidationError, match=r"duplicate chunk_id.*line 1"):
            load_chunks(f)

    def test_error_is_value_error_subclass(self, tmp_path):
        f = _write_jsonl(tmp_path / "chunks.jsonl", ["not json"])
        with pytest.raises(ValueError):
            load_chunks(f)


class TestFileHandling:
    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="chunk file not found"):
            load_chunks(tmp_path / "does-not-exist.jsonl")

    def test_directory_path_rejected(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_chunks(tmp_path)

    def test_empty_file_returns_empty_list(self, tmp_path):
        f = tmp_path / "empty.jsonl"
        f.write_text("", encoding="utf-8")
        assert load_chunks(f) == []

    def test_whitespace_only_file_returns_empty_list(self, tmp_path):
        f = tmp_path / "blank.jsonl"
        f.write_text("\n\n   \n", encoding="utf-8")
        assert load_chunks(f) == []
