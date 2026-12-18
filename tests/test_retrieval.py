"""Offline tests for dense retrieval (``all_in_one.retrieval.retriever``).

Uses fake embedders and real embedded (local-mode) Qdrant instances in
``tmp_path`` — no model download, no network.
"""

from __future__ import annotations

import json

import pytest
from qdrant_client.http.models import PointStruct

from all_in_one.indexing.config import IndexConfig
from all_in_one.indexing.store import (
    CollectionCompatibilityError,
    QdrantStore,
    point_id_for_chunk,
)
from all_in_one.retrieval.retriever import (
    BGE_QUERY_PREFIX,
    DEFAULT_TOP_K,
    RetrievalError,
    Retriever,
    main,
)

DIMS = 8


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Returns a fixed query vector; records every call."""

    def __init__(
        self,
        vector: list[float] | None = None,
        *,
        dim: int = DIMS,
        fail: bool = False,
    ) -> None:
        self.vector = vector if vector is not None else [1.0] + [0.0] * (dim - 1)
        self.dim = dim
        self.fail = fail
        self.calls: list[list[str]] = []
        self.device = "cpu"

    @property
    def dimensions(self) -> int:
        return self.dim

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embedder exploded")
        return [list(self.vector) for _ in texts]


def _one_hot(index: int, dim: int = DIMS) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _chunk(chunk_id: str, version: str = "v1.29", **over) -> dict:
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
        "text": f"text of {chunk_id}",
        "char_count": 10,
        "content_hash": "a" * 64,
    }
    record.update(over)
    return record


def _config(tmp_path, **over) -> IndexConfig:
    kwargs = {
        "embedding_dimensions": DIMS,
        "qdrant_path": tmp_path / "qdrant",
        "collection_name": "test_docs",
        "embedding_model": "BAAI/bge-small-en-v1.5",
    }
    kwargs.update(over)
    return IndexConfig(**kwargs)


@pytest.fixture
def store(tmp_path):
    cfg = _config(tmp_path)
    s = QdrantStore(cfg)
    s.ensure_collection()
    yield s, cfg
    s.close()


def _retriever(store, cfg, embedder) -> Retriever:
    return Retriever(cfg, embedder=embedder, store=store)


def _add_point(store: QdrantStore, chunk_id: str, vector: list[float], version="v1.29"):
    point = store.build_point(_chunk(chunk_id, version), vector)
    store.upsert_points([point])
    return point


# ---------------------------------------------------------------------------
# Successful retrieval
# ---------------------------------------------------------------------------


class TestSuccessfulRetrieval:
    def test_returns_scored_results_with_metadata(self, store):
        s, cfg = store
        _add_point(s, "chk-a", _one_hot(0))
        _add_point(s, "chk-b", _one_hot(1))
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        results = retriever.search("how do I use NodePort?")
        assert len(results) == 2
        top = results[0]
        assert top.chunk_id == "chk-a"
        assert top.score == pytest.approx(1.0, abs=1e-4)
        assert top.version == "v1.29"
        assert top.citation_url.endswith("#sec")
        assert top.text == "text of chk-a"
        assert top.title == "Title chk-a"
        # Results are sorted by descending score.
        assert results[0].score >= results[1].score

    def test_empty_results_when_no_match(self, store):
        s, cfg = store
        retriever = _retriever(s, cfg, FakeEmbedder())
        assert retriever.search("anything", version="v1.31") == []

    def test_score_ordering(self, store):
        s, cfg = store
        # Query vector idx0; points at idx0, idx2, idx1 -> order a > c > b.
        _add_point(s, "chk-a", _one_hot(0))
        _add_point(s, "chk-b", _one_hot(1))
        _add_point(s, "chk-c", _one_hot(2))
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        ids = [r.chunk_id for r in retriever.search("q", top_k=3)]
        assert ids[0] == "chk-a"
        assert ids[-1] == "chk-b"  # orthogonal -> lowest score

    def test_top_k_limits_results(self, store):
        s, cfg = store
        for i in range(4):
            _add_point(s, f"chk-{i}", _one_hot(i))
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        assert len(retriever.search("q", top_k=2)) == 2

    def test_default_top_k_limits_results(self, store):
        """Without an explicit top_k, exactly DEFAULT_TOP_K results return."""
        s, cfg = store
        for i in range(DEFAULT_TOP_K + 2):
            _add_point(s, f"chk-{i}", _one_hot(i % DIMS))
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        results = retriever.search("q")
        assert len(results) == DEFAULT_TOP_K


# ---------------------------------------------------------------------------
# Query embedding / BGE prefix
# ---------------------------------------------------------------------------


class TestQueryEmbedding:
    def test_bge_query_prefix_applied(self, store):
        s, cfg = store
        embedder = FakeEmbedder()
        _retriever(s, cfg, embedder).search("explain pods")
        assert embedder.calls == [[BGE_QUERY_PREFIX + "explain pods"]]

    def test_prefix_not_applied_for_non_bge_model(self, tmp_path):
        cfg = _config(tmp_path, embedding_model="sentence-transformers/all-MiniLM-L6-v2")
        s = QdrantStore(cfg)
        s.ensure_collection()
        try:
            embedder = FakeEmbedder()
            _retriever(s, cfg, embedder).search("explain pods")
            assert embedder.calls == [["explain pods"]]
        finally:
            s.close()

    def test_query_is_stripped_before_embedding(self, store):
        s, cfg = store
        embedder = FakeEmbedder()
        _retriever(s, cfg, embedder).search("  explain pods  ")
        assert embedder.calls == [[BGE_QUERY_PREFIX + "explain pods"]]

    def test_document_side_never_prefixed(self, store):
        """Only the query is embedded by the retriever — documents were
        embedded prefix-free at index time (indexer behavior)."""
        s, cfg = store
        embedder = FakeEmbedder()
        _retriever(s, cfg, embedder).search("q")
        assert len(embedder.calls) == 1  # single query embedding only


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize("query", ["", "   ", None, 42])
    def test_invalid_query_rejected(self, store, query):
        s, cfg = store
        retriever = _retriever(s, cfg, FakeEmbedder())
        with pytest.raises(ValueError, match="query"):
            retriever.search(query)

    @pytest.mark.parametrize(
        "bad_version",
        ["", "../escape", "latest", "v1.29/../../x", "v١.٢٩"],
    )
    def test_invalid_version_rejected_before_embed(self, store, bad_version):
        s, cfg = store
        embedder = FakeEmbedder()
        retriever = _retriever(s, cfg, embedder)
        with pytest.raises(ValueError, match="invalid version label"):
            retriever.search("q", version=bad_version)
        assert embedder.calls == []

    @pytest.mark.parametrize("bad_k", [0, -1, True, False, "5", 2.5, None])
    def test_invalid_top_k_rejected(self, store, bad_k):
        s, cfg = store
        retriever = _retriever(s, cfg, FakeEmbedder())
        with pytest.raises(ValueError, match="top_k"):
            retriever.search("q", top_k=bad_k)


# ---------------------------------------------------------------------------
# Version filtering
# ---------------------------------------------------------------------------


class TestVersionFiltering:
    def test_version_filter_returns_only_that_version(self, store):
        s, cfg = store
        _add_point(s, "chk-old", _one_hot(0), version="v1.29")
        _add_point(s, "chk-new", _one_hot(0), version="v1.30")
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        results = retriever.search("q", version="v1.30")
        assert [r.chunk_id for r in results] == ["chk-new"]
        assert all(r.version == "v1.30" for r in results)

    def test_no_version_filter_searches_all_versions(self, store):
        s, cfg = store
        _add_point(s, "chk-old", _one_hot(0), version="v1.29")
        _add_point(s, "chk-new", _one_hot(0), version="v1.30")
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        results = retriever.search("q")
        assert {r.chunk_id for r in results} == {"chk-old", "chk-new"}


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


class TestFailures:
    def test_missing_collection_error(self, tmp_path):
        cfg = _config(tmp_path)
        s = QdrantStore(cfg)  # no ensure_collection -> collection absent
        try:
            retriever = _retriever(s, cfg, FakeEmbedder())
            with pytest.raises(RetrievalError, match="does not exist"):
                retriever.search("q")
        finally:
            s.close()

    def test_incompatible_manifest_fails_before_embedding(self, store):
        """A manifest for a different model must stop retrieval before the
        query is ever embedded."""
        s, cfg = store
        manifest_path = s.manifest_path
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["embedding_model"] = "other/model"
        manifest_path.write_text(json.dumps(data), encoding="utf-8")
        embedder = FakeEmbedder()
        retriever = _retriever(s, cfg, embedder)
        with pytest.raises(RetrievalError, match="compatibility"):
            retriever.search("q")
        assert embedder.calls == []

    def test_wrong_vector_dimensions_rejected(self, store):
        s, cfg = store
        embedder = FakeEmbedder([0.1] * 4)  # dim 4 vs config 8
        retriever = _retriever(s, cfg, embedder)
        with pytest.raises(RetrievalError, match="dimensions"):
            retriever.search("q")

    def test_embedding_failure_wrapped(self, store):
        s, cfg = store
        retriever = _retriever(s, cfg, FakeEmbedder(fail=True))
        with pytest.raises(RetrievalError, match="query embedding failed") as exc_info:
            retriever.search("q")
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    def test_search_failure_wrapped(self, store):
        s, cfg = store

        def boom(*args, **kwargs):
            raise RuntimeError("qdrant exploded")

        s.search = boom  # type: ignore[method-assign]
        retriever = _retriever(s, cfg, FakeEmbedder())
        with pytest.raises(RetrievalError, match="vector search failed"):
            retriever.search("q")

    @pytest.mark.parametrize(
        "field",
        [
            "chunk_id",
            "text",
            "citation_url",
            "version",
            "title",
            "source_rel_path",
            "url",
            "section_path",
            "heading_path",
            "anchor",
            "content_type",
        ],
    )
    def test_missing_payload_field_raises(self, store, field):
        s, cfg = store
        chunk = _chunk("chk-sparse")
        del chunk[field]
        point = PointStruct(
            id=point_id_for_chunk("chk-sparse"),
            vector=_one_hot(0),
            payload=chunk,
        )
        s.upsert_points([point])
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        with pytest.raises(RetrievalError, match=field):
            retriever.search("q")

    def test_multiple_missing_fields_all_reported(self, store):
        s, cfg = store
        chunk = _chunk("chk-sparse")
        del chunk["citation_url"]
        del chunk["text"]
        point = PointStruct(
            id=point_id_for_chunk("chk-sparse"),
            vector=_one_hot(0),
            payload=chunk,
        )
        s.upsert_points([point])
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        with pytest.raises(RetrievalError) as exc_info:
            retriever.search("q")
        message = str(exc_info.value)
        assert "citation_url" in message
        assert "text" in message

    @pytest.mark.parametrize(
        "bad_value",
        [123, 4.5, ["a"], {"k": "v"}, None, True],
    )
    def test_non_string_payload_field_raises(self, store, bad_value):
        s, cfg = store
        chunk = _chunk("chk-bad")
        chunk["citation_url"] = bad_value
        point = PointStruct(
            id=point_id_for_chunk("chk-bad"),
            vector=_one_hot(0),
            payload=chunk,
        )
        s.upsert_points([point])
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        with pytest.raises(RetrievalError, match="citation_url"):
            retriever.search("q")

    @pytest.mark.parametrize("field", ["citation_url", "url", "chunk_id", "text"])
    def test_empty_required_field_raises(self, store, field):
        """Empty identity/citation fields must fail, not pass silently."""
        s, cfg = store
        chunk = _chunk("chk-empty")
        chunk[field] = ""
        point = PointStruct(
            id=point_id_for_chunk("chk-empty"),
            vector=_one_hot(0),
            payload=chunk,
        )
        s.upsert_points([point])
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        with pytest.raises(RetrievalError, match=field):
            retriever.search("q")

    @pytest.mark.parametrize("field", ["title", "heading_path", "anchor"])
    def test_empty_optional_metadata_allowed(self, store, field):
        """title/heading_path/anchor are legitimately "" in real data."""
        s, cfg = store
        chunk = _chunk("chk-meta")
        chunk[field] = ""
        point = PointStruct(
            id=point_id_for_chunk("chk-meta"),
            vector=_one_hot(0),
            payload=chunk,
        )
        s.upsert_points([point])
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        results = retriever.search("q")
        assert results[0].chunk_id == "chk-meta"

    @pytest.mark.parametrize(
        "field,bad_url",
        [
            ("url", "notaurl"),
            ("url", "ftp://example.com/x"),
            ("url", "//example.com/x"),  # scheme-relative, not absolute
            ("url", "https://"),  # missing hostname
            ("citation_url", "notaurl"),
            ("citation_url", "http:///path-only"),
            ("citation_url", "kubernetes.io/docs/x"),  # missing scheme
        ],
    )
    def test_malformed_url_raises(self, store, field, bad_url):
        s, cfg = store
        chunk = _chunk("chk-badurl")
        chunk[field] = bad_url
        point = PointStruct(
            id=point_id_for_chunk("chk-badurl"),
            vector=_one_hot(0),
            payload=chunk,
        )
        s.upsert_points([point])
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        with pytest.raises(RetrievalError, match=field):
            retriever.search("q")

    @pytest.mark.parametrize(
        "good_url",
        [
            "https://kubernetes.io/docs/concepts/services-networking/service/",
            "https://kubernetes.io/docs/tasks/access-application-cluster/service-access-application-cluster/#restricting-access",
        ],
    )
    def test_valid_urls_accepted(self, store, good_url):
        """Real Kubernetes citation formats — incl. fragments — pass."""
        s, cfg = store
        chunk = _chunk("chk-goodurl")
        chunk["url"] = good_url
        chunk["citation_url"] = good_url
        point = PointStruct(
            id=point_id_for_chunk("chk-goodurl"),
            vector=_one_hot(0),
            payload=chunk,
        )
        s.upsert_points([point])
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        results = retriever.search("q")
        assert results[0].citation_url == good_url

    def test_complete_payload_returns_result(self, store):
        s, cfg = store
        _add_point(s, "chk-full", _one_hot(0))
        retriever = _retriever(s, cfg, FakeEmbedder(_one_hot(0)))
        results = retriever.search("q")
        assert results[0].citation_url.endswith("#sec")
        assert results[0].chunk_id == "chk-full"


# ---------------------------------------------------------------------------
# Read-only index compatibility validation
# ---------------------------------------------------------------------------


class TestCompatibilityValidation:
    def test_compatible_index_passes(self, store):
        s, _cfg = store
        _add_point(s, "chk-a", _one_hot(0))
        s.validate_collection_compatibility()  # no raise

    def test_missing_collection_raises(self, tmp_path):
        cfg = _config(tmp_path)
        s = QdrantStore(cfg)
        try:
            with pytest.raises(CollectionCompatibilityError, match="does not exist"):
                s.validate_collection_compatibility()
            # Read-only: still no collection afterwards.
            assert not s.collection_exists()
            assert not s.manifest_path.exists()
        finally:
            s.close()

    def test_missing_manifest_raises(self, store):
        s, _cfg = store
        s.manifest_path.unlink()
        with pytest.raises(CollectionCompatibilityError, match="manifest"):
            s.validate_collection_compatibility()
        # Collection itself is untouched.
        assert s.collection_exists()

    def test_corrupt_manifest_raises(self, store):
        s, _cfg = store
        s.manifest_path.write_text("{not json", encoding="utf-8")
        with pytest.raises(CollectionCompatibilityError, match="unreadable"):
            s.validate_collection_compatibility()

    def test_non_object_manifest_raises(self, store):
        s, _cfg = store
        s.manifest_path.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(CollectionCompatibilityError, match="JSON object"):
            s.validate_collection_compatibility()

    @pytest.mark.parametrize(
        "field,bad_value",
        [
            ("embedding_model", "other/model"),
            ("embedding_dimensions", DIMS + 1),
            ("distance", "Euclid"),
            ("collection_name", "other_collection"),
        ],
    )
    def test_manifest_mismatch_raises(self, store, field, bad_value):
        s, _cfg = store
        data = json.loads(s.manifest_path.read_text(encoding="utf-8"))
        data[field] = bad_value
        s.manifest_path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(CollectionCompatibilityError, match="incompatible"):
            s.validate_collection_compatibility()

    def test_validation_is_read_only(self, store):
        """Manifest bytes and point count are identical before/after."""
        s, _cfg = store
        _add_point(s, "chk-a", _one_hot(0))
        before_bytes = s.manifest_path.read_bytes()
        before_count = s.count()
        s.validate_collection_compatibility()
        assert s.manifest_path.read_bytes() == before_bytes
        assert s.count() == before_count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class _ClosableEmbedder(FakeEmbedder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.closed = False

    def close(self):
        self.closed = True


class TestCLI:
    def test_main_returns_1_on_empty_query(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INDEX_QDRANT_PATH", str(tmp_path / "qdrant"))
        monkeypatch.setenv("INDEX_COLLECTION_NAME", "cli_test")
        rc = main(["--query", "", "--version", "v1.29"])
        assert rc == 1

    def test_main_closes_embedder_and_store_on_failure(
        self, tmp_path, monkeypatch
    ):
        """Both resources are released even when retrieval fails."""
        import all_in_one.retrieval.retriever as retriever_mod

        embedder = _ClosableEmbedder()
        monkeypatch.setattr(
            retriever_mod, "SentenceTransformerEmbedder", lambda config: embedder
        )

        store_closed = []
        real_store_cls = retriever_mod.QdrantStore

        class _SpyStore:
            """Delegates to a real QdrantStore and records close()."""

            def __init__(self, config):
                self._inner = real_store_cls(config)

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def close(self):
                store_closed.append(True)
                self._inner.close()

        monkeypatch.setattr(retriever_mod, "QdrantStore", _SpyStore)
        monkeypatch.setenv("INDEX_QDRANT_PATH", str(tmp_path / "qdrant"))
        monkeypatch.setenv("INDEX_COLLECTION_NAME", "cli_test")
        # No collection was ever created -> RetrievalError -> rc 1.
        rc = main(["--query", "how do pods work?"])
        assert rc == 1
        assert embedder.closed
        assert store_closed == [True]
