"""Tests for all_in_one.ingestion.chunker.

All tests use synthetic :class:`ParsedDocument` objects — no filesystem or
network access required.

Coverage targets
----------------
- Heading hierarchy → ``heading_path`` / ``anchor`` / ``citation_url``
- Explicit ``{#anchor}`` suffixes and duplicate-heading dedup
- Documents with no headings
- Oversized sections split at paragraph boundaries with overlap
- Fenced code blocks kept atomic (never split mid-block)
- Oversized single blocks emitted whole
- Tiny-section merging
- Deterministic ``chunk_id`` / ``doc_id`` / ``content_hash``
- ``content_hash`` identical for identical text across versions
- Metadata completeness and ``chunk_index`` sequencing
- Invalid ``chunk_size`` / ``overlap`` parameters
"""

from __future__ import annotations

import pytest

from all_in_one.ingestion.chunker import (
    _Heading,
    _merge_tiny,
    _RawChunk,
    chunk_document,
)
from all_in_one.ingestion.parser import ParsedDocument

_DOC_URL = "https://kubernetes.io/docs/concepts/workloads/pods"


def _doc(
    body: str,
    *,
    version: str = "v1.29",
    source_rel_path: str = "concepts/workloads/pods.md",
    title: str = "Pods",
    content_type: str | None = "concept",
) -> ParsedDocument:
    front_matter = {"content_type": content_type} if content_type else {}
    return ParsedDocument(
        version=version,
        doc_path=f"data/raw/kubernetes/{version}/{source_rel_path}",
        source_rel_path=source_rel_path,
        url=_DOC_URL,
        title=title,
        front_matter=front_matter,
        body=body,
    )


# ---------------------------------------------------------------------------
# Heading hierarchy, anchors, citation URLs
# ---------------------------------------------------------------------------


class TestHeadingChunking:
    def test_heading_path_anchor_and_citation_url(self):
        body = "## Alpha\n\n" + "a" * 400 + "\n\n### Beta\n\n" + "b" * 400
        chunks = chunk_document(_doc(body), chunk_size=1000, overlap=100)
        assert len(chunks) == 2
        first, second = chunks
        assert first.heading_path == "Alpha"
        assert first.anchor == "alpha"
        assert first.citation_url == f"{_DOC_URL}#alpha"
        assert second.heading_path == "Alpha > Beta"
        assert second.anchor == "beta"
        assert second.citation_url == f"{_DOC_URL}#beta"

    def test_h4_extends_heading_path(self):
        body = (
            "## A\n\n" + "a" * 300 + "\n\n### B\n\n" + "b" * 300
            + "\n\n#### C\n\n" + "c" * 300
        )
        chunks = chunk_document(_doc(body), chunk_size=700, overlap=50)
        paths = {c.heading_path for c in chunks}
        assert "A > B > C" in paths

    def test_explicit_anchor_suffix_used(self):
        body = "## Custom Section {#my-anchor}\n\n" + "x" * 300
        chunks = chunk_document(_doc(body), chunk_size=1000, overlap=100)
        assert len(chunks) == 1
        assert chunks[0].anchor == "my-anchor"
        assert chunks[0].heading_path == "Custom Section"
        assert chunks[0].citation_url == f"{_DOC_URL}#my-anchor"

    def test_heading_slug_strips_punctuation(self):
        body = "## What's new in v1.29?\n\n" + "x" * 300
        chunks = chunk_document(_doc(body), chunk_size=1000, overlap=100)
        assert chunks[0].anchor == "whats-new-in-v129"

    def test_duplicate_heading_anchors_deduped(self):
        body = (
            "## Repeat\n\n" + "a" * 300 + "\n\n"
            "## Repeat\n\n" + "b" * 300
        )
        chunks = chunk_document(_doc(body), chunk_size=1000, overlap=100)
        assert len(chunks) == 2
        assert chunks[0].anchor == "repeat"
        assert chunks[1].anchor == "repeat-1"

    def test_no_heading_document_has_empty_heading_metadata(self):
        body = "First paragraph.\n\nSecond paragraph."
        chunks = chunk_document(_doc(body), chunk_size=1000, overlap=100)
        assert len(chunks) == 1
        assert chunks[0].heading_path == ""
        assert chunks[0].anchor == ""
        assert chunks[0].citation_url == _DOC_URL


# ---------------------------------------------------------------------------
# Large-section splitting, overlap, code fences
# ---------------------------------------------------------------------------


class TestLargeSectionSplitting:
    def test_splits_at_paragraph_boundaries_with_overlap(self):
        paras = [chr(ord("A") + i) * 80 for i in range(8)]  # A..H, 80 chars each
        body = "## Big\n\n" + "\n\n".join(paras)
        chunks = chunk_document(_doc(body), chunk_size=500, overlap=100)
        assert len(chunks) == 2
        # Chunk 0 ends with paragraph F; chunk 1 begins with it again (overlap).
        assert paras[5] in chunks[0].text
        assert chunks[1].text.startswith(paras[5])
        # Every paragraph survives whole — no mid-paragraph splits.
        for para in paras:
            assert para in "\n".join(c.text for c in chunks)
        assert chunks[0].char_count <= 500
        assert chunks[1].char_count <= 500

    def test_code_fence_never_split(self):
        code = "```yaml\n" + "x" * 700 + "\n```"
        body = "## Sec\n\nintro text\n\n" + code + "\n\ntail text"
        chunks = chunk_document(_doc(body), chunk_size=500, overlap=100)
        fence_chunks = [c for c in chunks if "```yaml" in c.text]
        assert len(fence_chunks) == 1
        assert "x" * 700 in fence_chunks[0].text
        assert fence_chunks[0].text.count("```") == 2

    def test_oversized_atomic_block_emitted_whole(self):
        big = "y" * 600
        body = "## S\n\n" + big
        chunks = chunk_document(_doc(body), chunk_size=500, overlap=100)
        assert chunks[-1].text == big
        assert chunks[-1].char_count == 600

    def test_oversized_table_split_at_line_boundaries(self):
        rows = "\n".join(f"| row{i} | value{i} |" for i in range(200))
        body = "## Table\n\n" + rows
        chunks = chunk_document(_doc(body), chunk_size=800, overlap=100)
        assert len(chunks) > 1
        for i in (0, 100, 199):
            row = f"| row{i} | value{i} |"
            assert any(row in c.text for c in chunks)


# ---------------------------------------------------------------------------
# Tiny-section merging
# ---------------------------------------------------------------------------


class TestTinySectionMerge:
    def test_different_heading_sections_do_not_merge(self):
        """Tiny chunks from different headings must keep separate citations."""
        body = "## A\n\nshort a\n\n## B\n\nshort b"
        chunks = chunk_document(_doc(body), chunk_size=1000, overlap=100)
        assert len(chunks) == 2
        assert chunks[0].heading_path == "A"
        assert chunks[0].anchor == "a"
        assert chunks[0].citation_url == f"{_DOC_URL}#a"
        assert "## A" in chunks[0].text
        assert "## B" not in chunks[0].text
        assert chunks[1].heading_path == "B"
        assert chunks[1].anchor == "b"
        assert chunks[1].citation_url == f"{_DOC_URL}#b"
        assert "## B" in chunks[1].text

    def test_substantial_sections_do_not_merge(self):
        body = "## A\n\n" + "a" * 400 + "\n\n## B\n\n" + "b" * 400
        chunks = chunk_document(_doc(body), chunk_size=1000, overlap=100)
        assert len(chunks) == 2
        assert chunks[0].heading_path == "A"
        assert chunks[1].heading_path == "B"


class TestMergeTiny:
    """Unit tests for ``_merge_tiny`` heading-metadata guard."""

    @staticmethod
    def _raw(text: str, heading_path, anchor: str) -> _RawChunk:
        return _RawChunk(text=text, heading_path=heading_path, anchor=anchor)

    def test_identical_metadata_tiny_chunks_merge(self):
        path = (_Heading(level=2, text="Alpha", anchor="alpha"),)
        chunks = [
            self._raw("a" * 10, path, "alpha"),
            self._raw("b" * 10, path, "alpha"),
        ]
        merged = _merge_tiny(chunks, chunk_size=1000)
        assert len(merged) == 1
        assert merged[0].text == "a" * 10 + "\n\n" + "b" * 10
        assert merged[0].heading_path == path
        assert merged[0].anchor == "alpha"

    def test_different_heading_path_not_merged(self):
        path_a = (_Heading(level=2, text="Alpha", anchor="alpha"),)
        path_b = (_Heading(level=2, text="Beta", anchor="beta"),)
        chunks = [
            self._raw("a" * 10, path_a, "alpha"),
            self._raw("b" * 10, path_b, "beta"),
        ]
        merged = _merge_tiny(chunks, chunk_size=1000)
        assert len(merged) == 2
        assert merged[0].heading_path == path_a
        assert merged[1].heading_path == path_b

    def test_different_anchor_not_merged(self):
        # Same heading_path object but different anchor (e.g. dedup suffix).
        path = (_Heading(level=2, text="Repeat", anchor="repeat"),)
        chunks = [
            self._raw("a" * 10, path, "repeat"),
            self._raw("b" * 10, path, "repeat-1"),
        ]
        merged = _merge_tiny(chunks, chunk_size=1000)
        assert len(merged) == 2
        assert merged[0].anchor == "repeat"
        assert merged[1].anchor == "repeat-1"

    def test_headingless_chunks_with_same_empty_metadata_merge(self):
        chunks = [
            self._raw("a" * 10, (), ""),
            self._raw("b" * 10, (), ""),
        ]
        merged = _merge_tiny(chunks, chunk_size=1000)
        assert len(merged) == 1


# ---------------------------------------------------------------------------
# Determinism, hashing, metadata
# ---------------------------------------------------------------------------


_EXPECTED_FIELDS = {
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
}


class TestDeterminismAndMetadata:
    def test_chunk_ids_stable_across_runs(self):
        doc = _doc("## T\n\n" + "x" * 300)
        first = chunk_document(doc, chunk_size=1000, overlap=100)
        second = chunk_document(doc, chunk_size=1000, overlap=100)
        assert [c.to_dict() for c in first] == [c.to_dict() for c in second]

    def test_content_hash_identical_across_versions(self):
        body = "## Same\n\nidentical content block.\n\n" * 10
        chunks_29 = chunk_document(_doc(body, version="v1.29"), chunk_size=4000, overlap=100)
        chunks_30 = chunk_document(_doc(body, version="v1.30"), chunk_size=4000, overlap=100)
        assert len(chunks_29) == len(chunks_30)
        for a, b in zip(chunks_29, chunks_30, strict=True):
            assert a.content_hash == b.content_hash
            assert a.doc_id == b.doc_id
            # chunk_id mixes in the version, so it differs across versions.
            assert a.chunk_id != b.chunk_id

    def test_metadata_fields_complete(self):
        chunks = chunk_document(_doc("## T\n\nsome body"), chunk_size=1000, overlap=100)
        assert chunks
        for chunk in chunks:
            assert set(chunk.to_dict()) == _EXPECTED_FIELDS
            assert chunk.char_count == len(chunk.text)
            assert chunk.version == "v1.29"
            assert chunk.source_rel_path == "concepts/workloads/pods.md"
            assert chunk.title == "Pods"
            assert chunk.content_type == "concept"
            assert chunk.section_path == "Concepts > Workloads > Pods"

    def test_content_type_defaults_to_document(self):
        chunks = chunk_document(_doc("body", content_type=None), chunk_size=1000, overlap=100)
        assert chunks[0].content_type == "document"

    def test_chunk_index_sequential(self):
        paras = ["p" * 80] * 8
        body = "## Big\n\n" + "\n\n".join(paras)
        chunks = chunk_document(_doc(body), chunk_size=500, overlap=100)
        assert len(chunks) >= 2
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_chunk_and_doc_id_formats(self):
        chunks = chunk_document(_doc("## T\n\nbody"), chunk_size=1000, overlap=100)
        assert chunks[0].doc_id.startswith("doc-")
        assert chunks[0].chunk_id.startswith("chk-")

    def test_invalid_parameters_rejected(self):
        doc = _doc("body")
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_document(doc, chunk_size=0)
        with pytest.raises(ValueError, match="overlap"):
            chunk_document(doc, chunk_size=100, overlap=100)
        with pytest.raises(ValueError, match="overlap"):
            chunk_document(doc, chunk_size=100, overlap=-1)
