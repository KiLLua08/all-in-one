"""Offline tests for BM25 keyword retrieval.

Uses small temporary JSONL fixtures — no models, no network, no real
corpus data.
"""

from __future__ import annotations

import json

import pytest

from all_in_one.indexing.chunks import ChunkValidationError
from all_in_one.retrieval.bm25_retriever import (
    DEFAULT_TOP_K,
    BM25RetrievalError,
    BM25Retriever,
    main,
    tokenize,
)

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _chunk(chunk_id: str, version: str = "v1.29", text: str = "", **over) -> dict:
    record = {
        "chunk_id": chunk_id,
        "doc_id": f"doc-{chunk_id}",
        "version": version,
        "source_rel_path": f"docs/{chunk_id}.md",
        "url": f"https://kubernetes.io/docs/{chunk_id}",
        "citation_url": f"https://kubernetes.io/docs/{chunk_id}#sec",
        "title": f"Title {chunk_id}",
        "section_path": "Concepts",
        "heading_path": "Section",
        "anchor": "sec",
        "content_type": "concept",
        "chunk_index": 0,
        "text": text or f"text of {chunk_id}",
        "char_count": 10,
        "content_hash": "a" * 64,
    }
    record.update(over)
    return record


def _write_version(root, version: str, records: list[dict]) -> None:
    vdir = root / version
    vdir.mkdir(parents=True, exist_ok=True)
    with (vdir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


@pytest.fixture
def corpus(tmp_path):
    """Two versions with a few keyword-distinct chunks each."""
    _write_version(
        tmp_path,
        "v1.29",
        [
            _chunk(
                "chk-nodeport",
                "v1.29",
                text="Expose a service externally using NodePort. "
                "NodePort opens a static port on every node.",
            ),
            _chunk(
                "chk-pod",
                "v1.29",
                text="Pods are the smallest deployable units in Kubernetes.",
            ),
        ],
    )
    _write_version(
        tmp_path,
        "v1.30",
        [
            _chunk(
                "chk-etcd",
                "v1.30",
                text="etcd is a consistent and highly-available key-value store "
                "used by the Kubernetes control plane for all data storage.",
            ),
            _chunk(
                "chk-nodeport-30",
                "v1.30",
                text="NodePort service type exposes the application on a "
                "static port across cluster nodes.",
            ),
        ],
    )
    return tmp_path


def _retriever(root, **kwargs) -> BM25Retriever:
    return BM25Retriever(root, **kwargs)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


class TestTokenizer:
    def test_lowercases_and_splits(self):
        assert tokenize("NodePort Service!") == ["nodeport", "service"]

    def test_hyphen_and_underscore_split(self):
        assert tokenize("kube-apiserver_kubelet") == [
            "kube",
            "apiserver",
            "kubelet",
        ]

    def test_digits_kept(self):
        assert tokenize("v1.29") == ["v1", "29"]

    def test_empty_and_punctuation_only(self):
        assert tokenize("") == []
        assert tokenize("!!! ---") == []


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


class TestRanking:
    def test_relevant_chunk_ranks_first(self, corpus):
        r = _retriever(corpus)
        results = r.search("how do I expose an app using NodePort")
        assert results
        assert results[0].chunk_id == "chk-nodeport"
        assert "nodeport" in results[0].text.lower()

    def test_exact_technical_term(self, corpus):
        r = _retriever(corpus)
        results = r.search("etcd key-value store")
        assert results[0].chunk_id == "chk-etcd"

    def test_chunk_without_shared_terms_excluded(self, corpus):
        """chk-pod shares no tokens with 'nodeport' -> not a candidate."""
        r = _retriever(corpus)
        ids = [x.chunk_id for x in r.search("nodeport", top_k=10)]
        assert "chk-pod" not in ids
        assert "chk-nodeport" in ids

    def test_no_shared_terms_returns_empty(self, corpus):
        r = _retriever(corpus)
        # "zzzqqq" shares no tokens with any document.
        assert r.search("zzzqqq") == []

    def test_scores_descend(self, corpus):
        r = _retriever(corpus)
        results = r.search("nodeport service", top_k=10)
        scores = [x.score for x in results]
        assert scores == sorted(scores, reverse=True)

    def test_result_metadata_preserved(self, corpus):
        r = _retriever(corpus)
        result = r.search("nodeport")[0]
        assert result.version == "v1.29"
        assert result.title == "Title chk-nodeport"
        assert result.source_rel_path == "docs/chk-nodeport.md"
        assert result.url == "https://kubernetes.io/docs/chk-nodeport"
        assert result.citation_url.endswith("#sec")
        assert result.section_path == "Concepts"
        assert result.heading_path == "Section"
        assert result.anchor == "sec"
        assert result.content_type == "concept"
        assert result.text.startswith("Expose a service")


# ---------------------------------------------------------------------------
# Zero-score genuine matches
# ---------------------------------------------------------------------------


class TestZeroScoreMatch:
    def test_genuine_match_with_zero_bm25_score_returned(self, tmp_path):
        """In a 2-doc corpus, a term in exactly one doc has idf == 0, so
        BM25Okapi scores the match 0.0.  Token-overlap candidacy must
        still return it — score sign is not a match signal."""
        _write_version(
            tmp_path,
            "v1.29",
            [
                _chunk("chk-a", "v1.29", text="shared alpha"),
                _chunk("chk-b", "v1.29", text="beta"),
            ],
        )
        r = BM25Retriever(tmp_path)
        results = r.search("shared", top_k=10)
        assert [x.chunk_id for x in results] == ["chk-a"]
        assert results[0].score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Version filtering
# ---------------------------------------------------------------------------


class TestVersionFiltering:
    def test_version_filter_returns_only_that_version(self, corpus):
        r = _retriever(corpus)
        results = r.search("nodeport", version="v1.30")
        assert [x.chunk_id for x in results] == ["chk-nodeport-30"]
        assert all(x.version == "v1.30" for x in results)

    def test_no_version_filter_searches_all(self, corpus):
        r = _retriever(corpus)
        results = r.search("nodeport")
        assert {x.version for x in results} == {"v1.29", "v1.30"}

    def test_version_with_no_corpus_match_returns_empty(self, corpus):
        r = _retriever(corpus, versions=["v1.29"])
        # v1.30 exists on disk but was not loaded -> empty, not leakage.
        assert r.search("nodeport", version="v1.30") == []

    def test_invalid_version_rejected(self, corpus):
        r = _retriever(corpus)
        with pytest.raises(ValueError, match="invalid version label"):
            r.search("q", version="latest")

    def test_versions_subset_loads_only_those(self, corpus):
        r = BM25Retriever(corpus, versions=["v1.29"])
        assert r.versions == ("v1.29",)
        assert r.num_chunks == 2


# ---------------------------------------------------------------------------
# Validation and edge cases
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize("query", ["", "   ", None, 42])
    def test_invalid_query_rejected(self, corpus, query):
        r = _retriever(corpus)
        with pytest.raises(ValueError, match="query"):
            r.search(query)

    @pytest.mark.parametrize("query", ["!!!", "--- ..."])
    def test_query_with_no_tokens_rejected(self, corpus, query):
        r = _retriever(corpus)
        with pytest.raises(BM25RetrievalError, match="no searchable terms"):
            r.search(query)

    @pytest.mark.parametrize("bad_k", [0, -1, True, False, "5", 2.5, None])
    def test_invalid_top_k_rejected(self, corpus, bad_k):
        r = _retriever(corpus)
        with pytest.raises(ValueError, match="top_k"):
            r.search("nodeport", top_k=bad_k)

    def test_missing_corpus_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            BM25Retriever(tmp_path, versions=["v1.29"])

    def test_missing_input_root(self, tmp_path):
        with pytest.raises(BM25RetrievalError, match="input root"):
            BM25Retriever(tmp_path / "nope")

    def test_malformed_json_rejected(self, tmp_path):
        vdir = tmp_path / "v1.29"
        vdir.mkdir(parents=True)
        (vdir / "chunks.jsonl").write_text("{not json\n", encoding="utf-8")
        with pytest.raises(ChunkValidationError, match="malformed JSON"):
            BM25Retriever(tmp_path)

    def test_invalid_chunk_record_rejected(self, tmp_path):
        vdir = tmp_path / "v1.29"
        vdir.mkdir(parents=True)
        record = _chunk("chk-1", "v1.29")
        del record["citation_url"]
        (vdir / "chunks.jsonl").write_text(
            json.dumps(record) + "\n", encoding="utf-8"
        )
        with pytest.raises(ChunkValidationError, match="missing required"):
            BM25Retriever(tmp_path)

    def test_version_mismatch_in_file_rejected(self, tmp_path):
        # File under v1.29/ contains a record claiming v1.30.
        _write_version(tmp_path, "v1.29", [_chunk("chk-x", "v1.30")])
        with pytest.raises(BM25RetrievalError, match="version"):
            BM25Retriever(tmp_path, versions=["v1.29"])

    def test_empty_corpus_rejected(self, tmp_path):
        _write_version(tmp_path, "v1.29", [])
        with pytest.raises(BM25RetrievalError, match="empty"):
            BM25Retriever(tmp_path)


# ---------------------------------------------------------------------------
# Top-k
# ---------------------------------------------------------------------------


class TestTopK:
    def test_top_k_limits_results(self, corpus):
        r = _retriever(corpus)
        assert len(r.search("nodeport service port nodes", top_k=1)) == 1

    def test_default_top_k(self, tmp_path):
        records = [
            _chunk(f"chk-{i}", "v1.29", text=f"nodeport service cluster node {i}")
            for i in range(DEFAULT_TOP_K + 2)
        ]
        _write_version(tmp_path, "v1.29", records)
        r = BM25Retriever(tmp_path)
        assert len(r.search("nodeport service cluster node")) == DEFAULT_TOP_K


# ---------------------------------------------------------------------------
# Citation metadata integrity
# ---------------------------------------------------------------------------


class TestCitationIntegrity:
    def test_empty_citation_url_rejected(self, tmp_path):
        _write_version(
            tmp_path,
            "v1.29",
            [_chunk("chk-bad", "v1.29", citation_url="")],
        )
        r = BM25Retriever(tmp_path)
        # The chunk's own text must share a term with the query to surface.
        with pytest.raises(BM25RetrievalError, match="citation_url"):
            r.search("text")

    def test_malformed_citation_url_rejected(self, tmp_path):
        _write_version(
            tmp_path,
            "v1.29",
            [_chunk("chk-bad", "v1.29", citation_url="notaurl")],
        )
        r = BM25Retriever(tmp_path)
        with pytest.raises(BM25RetrievalError, match="citation_url"):
            r.search("text")

    def test_empty_title_allowed(self, tmp_path):
        """title may legitimately be "" — only identity/citation fields
        and URLs are strictly checked."""
        _write_version(
            tmp_path,
            "v1.29",
            [_chunk("chk-t", "v1.29", title="", text="alpha beta gamma")],
        )
        r = BM25Retriever(tmp_path)
        result = r.search("alpha beta")[0]
        assert result.title == ""
        assert result.chunk_id == "chk-t"


# ---------------------------------------------------------------------------
# Empty-token corpora
# ---------------------------------------------------------------------------


class TestEmptyTokenCorpus:
    def test_all_punctuation_corpus_rejected(self, tmp_path):
        """Every doc tokenizing to [] would give avgdl=0 and crash
        BM25Okapi's idf average — must fail clearly at build time."""
        _write_version(
            tmp_path,
            "v1.29",
            [
                _chunk("chk-p1", "v1.29", text="!!! --- ???"),
                _chunk("chk-p2", "v1.29", text="..."),
            ],
        )
        with pytest.raises(BM25RetrievalError, match="no searchable terms"):
            BM25Retriever(tmp_path)

    def test_mixed_empty_and_searchable_docs(self, tmp_path):
        """A punctuation-only doc alongside searchable docs is harmless."""
        _write_version(
            tmp_path,
            "v1.29",
            [
                _chunk("chk-empty", "v1.29", text="!!! ---"),
                _chunk("chk-real", "v1.29", text="nodeport service exposure"),
            ],
        )
        r = BM25Retriever(tmp_path)
        results = r.search("nodeport")
        assert [x.chunk_id for x in results] == ["chk-real"]

    def test_mixed_corpus_search_emits_no_warnings(self, tmp_path):
        import warnings

        _write_version(
            tmp_path,
            "v1.29",
            [
                _chunk("chk-empty", "v1.29", text="!!! ---"),
                _chunk("chk-real", "v1.29", text="etcd consensus store"),
            ],
        )
        r = BM25Retriever(tmp_path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = r.search("etcd")
            r.search("unmatched query terms")
        assert results
        runtime_warnings = [
            w for w in caught if issubclass(w.category, RuntimeWarning)
        ]
        assert runtime_warnings == []


# ---------------------------------------------------------------------------
# Index reuse
# ---------------------------------------------------------------------------


class TestIndexReuse:
    def test_corpus_loaded_once(self, corpus, monkeypatch):
        import all_in_one.retrieval.bm25_retriever as mod

        calls = []
        real_iter = mod.iter_chunk_records

        def spy(path):
            calls.append(str(path))
            return real_iter(path)

        monkeypatch.setattr(mod, "iter_chunk_records", spy)
        r = BM25Retriever(corpus)
        assert len(calls) == 2  # one per version dir
        r.search("nodeport")
        r.search("etcd")
        r.search("pods")
        assert len(calls) == 2  # searches never reload the corpus

    def test_repeated_queries_consistent(self, corpus):
        r = BM25Retriever(corpus)
        first = [x.chunk_id for x in r.search("nodeport", top_k=5)]
        second = [x.chunk_id for x in r.search("nodeport", top_k=5)]
        assert first == second


# ---------------------------------------------------------------------------
# Cross-version leakage
# ---------------------------------------------------------------------------


class TestNoCrossVersionLeakage:
    def test_filter_excludes_other_versions(self, corpus):
        r = BM25Retriever(corpus)
        for version in ("v1.29", "v1.30"):
            results = r.search("nodeport service", version=version, top_k=10)
            assert results
            assert all(x.version == version for x in results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_cli_success(self, corpus, monkeypatch, capsys):
        rc = main(
            [
                "--query",
                "nodeport service",
                "--version",
                "v1.29",
                "--input-root",
                str(corpus),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "chk-nodeport" in out
        assert "v1.29" in out or "kubernetes.io" in out

    def test_cli_failure_bad_query(self, corpus, monkeypatch):
        rc = main(
            ["--query", "", "--input-root", str(corpus)]
        )
        assert rc == 1

    def test_cli_failure_missing_corpus(self, tmp_path, monkeypatch):
        rc = main(
            [
                "--query",
                "nodeport",
                "--input-root",
                str(tmp_path / "missing"),
            ]
        )
        assert rc == 1

    def test_cli_no_results(self, corpus, monkeypatch, capsys):
        rc = main(
            [
                "--query",
                "zzzqqq unmatched terms",
                "--input-root",
                str(corpus),
            ]
        )
        assert rc == 0
        assert "no results" in capsys.readouterr().out
