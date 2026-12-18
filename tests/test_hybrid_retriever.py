"""Offline tests for hybrid (dense + BM25) retrieval via RRF.

Fake retrievers return the real ``RetrievalResult`` /
``BM25RetrievalResult`` dataclasses — no models, no Qdrant, no corpus.
"""

from __future__ import annotations

import pytest

from all_in_one.retrieval.bm25_retriever import BM25RetrievalResult
from all_in_one.retrieval.hybrid_retriever import (
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    HybridRetrievalError,
    HybridRetriever,
)
from all_in_one.retrieval.retriever import RetrievalResult

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _result(chunk_id: str, score: float, version: str = "v1.29", **over):
    """Build both result types' shared metadata for one chunk."""
    fields = {
        "chunk_id": chunk_id,
        "text": f"text of {chunk_id}",
        "version": version,
        "title": f"Title {chunk_id}",
        "source_rel_path": f"docs/{chunk_id}.md",
        "url": f"https://kubernetes.io/docs/{chunk_id}",
        "citation_url": f"https://kubernetes.io/docs/{chunk_id}#sec",
        "section_path": "Concepts",
        "heading_path": "Section",
        "anchor": "sec",
        "content_type": "concept",
    }
    fields.update(over)
    return fields


def _dense(chunk_id: str, score: float, version: str = "v1.29", **over):
    f = _result(chunk_id, score, version, **over)
    return RetrievalResult(**f, score=score)


def _bm25(chunk_id: str, score: float, version: str = "v1.29", **over):
    f = _result(chunk_id, score, version, **over)
    return BM25RetrievalResult(**f, score=score)


class FakeRetriever:
    """Records calls and returns a preset result list."""

    def __init__(self, results=None, exc: Exception | None = None):
        self._results = list(results or [])
        self._exc = exc
        self.calls: list[dict] = []

    def search(self, query, *, version=None, top_k=DEFAULT_TOP_K):
        self.calls.append(
            {"query": query, "version": version, "top_k": top_k}
        )
        if self._exc is not None:
            raise self._exc
        return list(self._results)


def _hybrid(dense_results, bm25_results, **kwargs) -> HybridRetriever:
    dense = FakeRetriever(dense_results)
    bm25 = FakeRetriever(bm25_results)
    return HybridRetriever(dense_retriever=dense, bm25_retriever=bm25, **kwargs), dense, bm25


# ---------------------------------------------------------------------------
# RRF formula and ranking
# ---------------------------------------------------------------------------


class TestRRFFormula:
    def test_document_in_both_lists_gets_both_contributions(self):
        """rrf_k=60: rank1 dense + rank2 bm25 -> 1/61 + 1/62."""
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9), _dense("chk-b", 0.8)],
            [_bm25("chk-b", 5.0), _bm25("chk-a", 4.0)],
            rrf_k=60,
        )
        results = {x.chunk_id: x for x in r.search("q")}
        a = results["chk-a"]
        # dense rank 1, bm25 rank 2
        assert a.rrf_score == pytest.approx(1 / 61 + 1 / 62)
        b = results["chk-b"]
        # dense rank 2, bm25 rank 1
        assert b.rrf_score == pytest.approx(1 / 62 + 1 / 61)
        assert a.rrf_score == pytest.approx(b.rrf_score)

    def test_document_in_one_list_gets_single_contribution(self):
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9)],
            [_bm25("chk-b", 5.0)],
            rrf_k=60,
        )
        results = {x.chunk_id: x for x in r.search("q")}
        assert results["chk-a"].rrf_score == pytest.approx(1 / 61)
        assert results["chk-b"].rrf_score == pytest.approx(1 / 61)

    def test_top_ranked_in_both_outranks_single_list(self):
        """chk-a: dense#1 + bm25#1 beats chk-b: dense#1 only."""
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9), _dense("chk-b", 0.8)],
            [_bm25("chk-a", 5.0)],
        )
        ids = [x.chunk_id for x in r.search("q")]
        assert ids[0] == "chk-a"
        a, b = r.search("q")
        assert a.rrf_score > b.rrf_score
        expected = 2 / 61  # 1/(60+1) twice
        assert a.rrf_score == pytest.approx(expected)
        assert b.rrf_score == pytest.approx(1 / 62)  # dense rank 2 only

    def test_descending_rrf_ordering(self):
        # chk-c only bm25#1; chk-b dense#2 + bm25#2; chk-a dense#1 only
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9), _dense("chk-b", 0.8)],
            [_bm25("chk-b", 5.0), _bm25("chk-c", 4.0)],
        )
        ids = [x.chunk_id for x in r.search("q")]
        scores = [x.rrf_score for x in r.search("q")]
        assert scores == sorted(scores, reverse=True)
        # chk-b has two contributions -> should outrank singles
        assert ids[0] == "chk-b"


# ---------------------------------------------------------------------------
# Ranks, scores, metadata
# ---------------------------------------------------------------------------


class TestExplainability:
    def test_one_based_ranks_and_preserved_scores(self):
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.91), _dense("chk-b", 0.77)],
            [_bm25("chk-c", 9.5), _bm25("chk-a", 3.25)],
        )
        results = {x.chunk_id: x for x in r.search("q")}
        a = results["chk-a"]
        assert a.dense_rank == 1 and a.dense_score == 0.91
        assert a.bm25_rank == 2 and a.bm25_score == 3.25
        c = results["chk-c"]
        assert c.dense_rank is None and c.dense_score is None
        assert c.bm25_rank == 1 and c.bm25_score == 9.5

    def test_missing_component_fields_are_none(self):
        r, _, _ = _hybrid([_dense("chk-a", 0.9)], [_bm25("chk-b", 5.0)])
        results = {x.chunk_id: x for x in r.search("q")}
        assert results["chk-a"].bm25_rank is None
        assert results["chk-a"].bm25_score is None
        assert results["chk-b"].dense_rank is None
        assert results["chk-b"].dense_score is None

    def test_metadata_preserved_for_both_and_single(self):
        r, _, _ = _hybrid(
            [_dense("chk-both", 0.9, title="Dense Title")],
            [_bm25("chk-both", 5.0, title="Dense Title"),
             _bm25("chk-bm25", 4.0, title="BM25 Only")],
        )
        results = {x.chunk_id: x for x in r.search("q")}
        both = results["chk-both"]
        assert both.title == "Dense Title"
        assert both.citation_url.endswith("#sec")
        assert both.version == "v1.29"
        only = results["chk-bm25"]
        assert only.title == "BM25 Only"
        assert only.dense_rank is None

    def test_summary_format(self):
        r, _, _ = _hybrid([_dense("chk-a", 0.9)], [])
        result = r.search("q")[0]
        s = result.summary()
        assert "kubernetes.io/docs/chk-a#sec" in s
        assert "Title chk-a" in s
        assert "dense=1" in s and "bm25=None" in s


# ---------------------------------------------------------------------------
# Deduplication and conflicts
# ---------------------------------------------------------------------------


class TestDeduplication:
    def test_same_chunk_in_both_lists_deduplicated(self):
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9), _dense("chk-b", 0.8)],
            [_bm25("chk-a", 5.0), _bm25("chk-b", 4.0), _bm25("chk-c", 3.0)],
        )
        results = r.search("q")
        ids = [x.chunk_id for x in results]
        assert ids.count("chk-a") == 1
        assert len(results) == 3

    def test_duplicate_chunk_id_within_dense_raises(self):
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9), _dense("chk-a", 0.8)],
            [],
        )
        with pytest.raises(HybridRetrievalError, match="dense retriever") as ei:
            r.search("q")
        assert "chk-a" in str(ei.value)

    def test_duplicate_chunk_id_within_bm25_raises(self):
        r, _, _ = _hybrid(
            [],
            [_bm25("chk-a", 5.0), _bm25("chk-a", 4.0)],
        )
        with pytest.raises(HybridRetrievalError, match="BM25 retriever") as ei:
            r.search("q")
        assert "chk-a" in str(ei.value)

    def test_conflicting_metadata_raises(self):
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9, title="Dense Title")],
            [_bm25("chk-a", 5.0, title="Different Title")],
        )
        with pytest.raises(HybridRetrievalError, match="conflicting metadata"):
            r.search("q")

    def test_conflicting_url_raises(self):
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9)],
            [_bm25("chk-a", 5.0, url="https://example.com/other")],
        )
        with pytest.raises(HybridRetrievalError, match="conflicting metadata"):
            r.search("q")


# ---------------------------------------------------------------------------
# Ordering determinism and top_k
# ---------------------------------------------------------------------------


class TestOrdering:
    def test_ties_break_on_chunk_id_ascending(self):
        """Two chunks each appearing once at rank 1 tie on RRF; the
        lexicographically smaller chunk_id must come first."""
        r, _, _ = _hybrid(
            [_dense("chk-z", 0.9)],
            [_bm25("chk-a", 5.0)],
        )
        # chk-z: 1/61 via dense; chk-a: 1/61 via bm25 -> tie
        ids = [x.chunk_id for x in r.search("q")]
        assert ids == ["chk-a", "chk-z"]

    def test_tie_break_is_stable_across_calls(self):
        r, _, _ = _hybrid([_dense("chk-b", 0.9)], [_bm25("chk-a", 5.0)])
        first = [x.chunk_id for x in r.search("q")]
        second = [x.chunk_id for x in r.search("q")]
        assert first == second == ["chk-a", "chk-b"]

    def test_top_k_truncates_after_fusion(self):
        r, _, _ = _hybrid(
            [_dense(f"chk-d{i}", 1.0 - i * 0.01) for i in range(5)],
            [_bm25(f"chk-b{i}", 5.0 - i) for i in range(5)],
        )
        assert len(r.search("q", top_k=3)) == 3
        assert len(r.search("q", top_k=10)) == 10
        assert len(r.search("q")) == DEFAULT_TOP_K


# ---------------------------------------------------------------------------
# Query/version/top_k forwarding
# ---------------------------------------------------------------------------


class TestForwarding:
    def test_both_retrievers_receive_same_args(self):
        r, dense, bm25 = _hybrid([_dense("chk-a", 0.9)], [_bm25("chk-a", 5.0)])
        r.search("how do pods work", version="v1.29", top_k=7)
        for retriever in (dense, bm25):
            assert retriever.calls == [
                {"query": "how do pods work", "version": "v1.29", "top_k": 7}
            ]

    def test_mixed_versions_preserved_when_unfiltered(self):
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9, version="v1.29")],
            [_bm25("chk-b", 5.0, version="v1.30")],
        )
        results = r.search("q")  # no version requested
        assert {x.version for x in results} == {"v1.29", "v1.30"}

    def test_wrong_version_result_rejected(self):
        """A retriever returning a result whose version differs from the
        requested filter must fail loudly."""
        r, _, _ = _hybrid(
            [_dense("chk-a", 0.9, version="v1.30")],  # wrong version!
            [],
        )
        with pytest.raises(HybridRetrievalError, match="expected 'v1.29'"):
            r.search("q", version="v1.29")


# ---------------------------------------------------------------------------
# Empty-result combinations
# ---------------------------------------------------------------------------


class TestEmptyResults:
    def test_empty_dense_nonempty_bm25(self):
        r, _, _ = _hybrid([], [_bm25("chk-a", 5.0)])
        results = r.search("q")
        assert [x.chunk_id for x in results] == ["chk-a"]
        assert results[0].dense_rank is None
        assert results[0].bm25_rank == 1

    def test_nonempty_dense_empty_bm25(self):
        r, _, _ = _hybrid([_dense("chk-a", 0.9)], [])
        results = r.search("q")
        assert [x.chunk_id for x in results] == ["chk-a"]
        assert results[0].bm25_rank is None

    def test_both_empty_returns_empty(self):
        r, _, _ = _hybrid([], [])
        assert r.search("q") == []


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize("query", ["", "   ", None, 42])
    def test_invalid_query_rejected(self, query):
        r, _, _ = _hybrid([], [])
        with pytest.raises(ValueError, match="query"):
            r.search(query)

    def test_invalid_version_rejected(self):
        r, _, _ = _hybrid([], [])
        with pytest.raises(ValueError, match="invalid version label"):
            r.search("q", version="latest")

    @pytest.mark.parametrize("bad_k", [0, -1, True, False, "5", 2.5, None])
    def test_invalid_top_k_rejected(self, bad_k):
        r, _, _ = _hybrid([], [])
        with pytest.raises(ValueError, match="top_k"):
            r.search("q", top_k=bad_k)

    @pytest.mark.parametrize("bad_k", [0, -1, True, False, "60", 2.5, None])
    def test_invalid_rrf_k_rejected(self, bad_k):
        dense = FakeRetriever([])
        bm25 = FakeRetriever([])
        with pytest.raises(ValueError, match="rrf_k"):
            HybridRetriever(
                dense_retriever=dense, bm25_retriever=bm25, rrf_k=bad_k
            )

    def test_default_rrf_k_and_top_k(self):
        r, _, _ = _hybrid([_dense("chk-a", 0.9)], [])
        assert r.search("q")[0].rrf_score == pytest.approx(1 / (DEFAULT_RRF_K + 1))


# ---------------------------------------------------------------------------
# Error wrapping
# ---------------------------------------------------------------------------


class TestErrorWrapping:
    def test_dense_failure_wrapped_with_cause(self):
        cause = RuntimeError("qdrant down")
        dense = FakeRetriever(exc=cause)
        bm25 = FakeRetriever([_bm25("chk-a", 5.0)])
        r = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)
        with pytest.raises(HybridRetrievalError, match="dense retrieval failed") as ei:
            r.search("q")
        assert ei.value.__cause__ is cause

    def test_bm25_failure_wrapped_with_cause(self):
        cause = ValueError("bad corpus")
        dense = FakeRetriever([_dense("chk-a", 0.9)])
        bm25 = FakeRetriever(exc=cause)
        r = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)
        with pytest.raises(HybridRetrievalError, match="BM25 retrieval failed") as ei:
            r.search("q")
        assert ei.value.__cause__ is cause

    def test_failure_returns_no_partial_results(self):
        """If BM25 fails, dense results must not leak through."""
        dense = FakeRetriever([_dense("chk-a", 0.9)])
        bm25 = FakeRetriever(exc=RuntimeError("boom"))
        r = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)
        with pytest.raises(HybridRetrievalError):
            r.search("q")
