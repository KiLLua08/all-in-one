"""Offline tests for the indexing pipeline (``all_in_one.indexing.indexer``).

Uses a fake embedder and real embedded (local-mode) Qdrant instances in
``tmp_path`` — no model download, no network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from all_in_one.indexing.chunks import ChunkValidationError
from all_in_one.indexing.config import IndexConfig
from all_in_one.indexing.indexer import IndexingError, index_version, main
from all_in_one.indexing.store import QdrantStore

DIMS = 8


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Deterministic offline embedder.

    Returns one-hot unit vectors: index ``(len(text) - 1) % dim`` is 1.0.
    One-hot vectors are already L2-normalized, so they survive Qdrant local
    mode's storage-time normalization unchanged and still identify the
    source text for pairing checks.
    """

    def __init__(
        self,
        *,
        dim: int = DIMS,
        fail: bool = False,
        wrong_count: bool = False,
    ) -> None:
        self.dim = dim
        self.fail = fail
        self.wrong_count = wrong_count
        self.calls: list[list[str]] = []
        self.device = "cpu"

    @property
    def dimensions(self) -> int:
        return self.dim

    @staticmethod
    def _vector_for(text: str, dim: int) -> list[float]:
        vec = [0.0] * dim
        vec[(len(text) - 1) % dim] = 1.0
        return vec

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embedder exploded")
        n = len(texts) - 1 if self.wrong_count else len(texts)
        return [self._vector_for(t, self.dim) for t in texts[:n]]


def _chunk(chunk_id: str, version: str = "v1.29", text: str | None = None, **over) -> dict:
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
        "text": text if text is not None else f"text of {chunk_id}",
        "char_count": 10,
        "content_hash": "a" * 64,
    }
    record.update(over)
    return record


def _write_chunks(root: Path, version: str, records: list[dict] | list[str]) -> Path:
    path = root / version / "chunks.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


@pytest.fixture
def input_root(tmp_path) -> Path:
    return tmp_path / "processed"


@pytest.fixture
def make_store(tmp_path):
    """Factory yielding (store, config) pairs; all closed at teardown."""
    stores: list[QdrantStore] = []

    def _make(**config_over) -> tuple[QdrantStore, IndexConfig]:
        cfg = IndexConfig(
            embedding_dimensions=DIMS,
            qdrant_path=tmp_path / "qdrant",
            collection_name="test_docs",
            **config_over,
        )
        store = QdrantStore(cfg)
        store.ensure_collection()
        stores.append(store)
        return store, cfg

    yield _make
    for store in stores:
        store.close()


def _index(
    version: str,
    records: list[dict] | list[str],
    *,
    input_root: Path,
    store: QdrantStore,
    config: IndexConfig,
    embedder: FakeEmbedder | None = None,
    allow_empty: bool = False,
):
    _write_chunks(input_root, version, records)
    return index_version(
        version,
        input_root=input_root,
        config=config,
        embedder=embedder or FakeEmbedder(),
        store=store,
        allow_empty=allow_empty,
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestSuccessfulIndexing:
    def test_multiple_batches_indexed(self, input_root, make_store):
        store, cfg = make_store(batch_size=2)
        embedder = FakeEmbedder()
        records = [_chunk(f"chk-{i}") for i in range(5)]
        result = _index(
            "v1.29", records, input_root=input_root, store=store,
            config=cfg, embedder=embedder,
        )
        assert result.chunks_indexed == 5
        assert result.stale_deleted == 0
        assert result.final_count == 5
        assert result.version == "v1.29"
        assert result.embedding_model == "BAAI/bge-small-en-v1.5"
        # 5 texts @ batch_size 2 -> embed calls of 2, 2, 1.
        assert [len(c) for c in embedder.calls] == [2, 2, 1]
        assert store.count_version("v1.29") == 5

    def test_chunk_vector_pairing(self, input_root, make_store):
        """Each stored vector must correspond to its own chunk text."""
        store, cfg = make_store(batch_size=2)
        # Unique text lengths 1..5 so vector[0] identifies the source text.
        records = [_chunk(f"chk-{i}", text="x" * (i + 1)) for i in range(5)]
        _index("v1.29", records, input_root=input_root, store=store, config=cfg)
        records_out, _ = store._client.scroll(
            collection_name="test_docs",
            scroll_filter=store._version_filter("v1.29"),
            limit=10,
            with_payload=["text"],
            with_vectors=True,
        )
        assert len(records_out) == 5
        for rec in records_out:
            vector = rec.vector
            # Unnamed single-vector collections may return a bare list or a
            # {"": [...]} mapping depending on client version.
            values = vector if isinstance(vector, list) else vector[""]
            expected_idx = (len(rec.payload["text"]) - 1) % DIMS
            assert values[expected_idx] == pytest.approx(1.0)
            assert sum(values) == pytest.approx(1.0)  # one-hot, unit norm

    def test_version_isolation_across_runs(self, input_root, make_store):
        store, cfg = make_store(batch_size=10)
        _index("v1.29", [_chunk("chk-a1"), _chunk("chk-a2")],
               input_root=input_root, store=store, config=cfg)
        _index("v1.30", [_chunk("chk-b1", "v1.30"), _chunk("chk-b2", "v1.30"),
                         _chunk("chk-b3", "v1.30")],
               input_root=input_root, store=store, config=cfg)
        assert store.count_version("v1.29") == 2
        assert store.count_version("v1.30") == 3
        assert sorted(store.iter_version_chunk_ids("v1.29")) == ["chk-a1", "chk-a2"]

    def test_stale_cleanup_only_after_full_success(self, input_root, make_store):
        store, cfg = make_store(batch_size=10)
        # First run: old chunk set.
        _index("v1.29", [_chunk("chk-a1"), _chunk("chk-a2")],
               input_root=input_root, store=store, config=cfg)
        # Second run: chk-a2 removed upstream -> stale cleanup removes it.
        result = _index("v1.29", [_chunk("chk-a1"), _chunk("chk-a3")],
                        input_root=input_root, store=store, config=cfg)
        assert result.stale_deleted == 1
        assert result.final_count == 2
        assert sorted(store.iter_version_chunk_ids("v1.29")) == ["chk-a1", "chk-a3"]


# ---------------------------------------------------------------------------
# Failure safety
# ---------------------------------------------------------------------------


class TestFailureSafety:
    def _preseed(self, store: QdrantStore) -> None:
        point = store.build_point(_chunk("chk-old", "v1.29"), [0.1] * DIMS)
        store.upsert_points([point])

    def test_empty_input_refused_and_points_kept(self, input_root, make_store):
        store, cfg = make_store()
        self._preseed(store)
        with pytest.raises(IndexingError, match="no chunks"):
            _index("v1.29", [], input_root=input_root, store=store, config=cfg)
        assert store.count_version("v1.29") == 1  # untouched

    def test_allow_empty_clears_only_that_version(self, input_root, make_store):
        store, cfg = make_store()
        self._preseed(store)  # v1.29 point
        other = store.build_point(_chunk("chk-b1", "v1.30"), [0.2] * DIMS)
        store.upsert_points([other])

        result = _index("v1.29", [], input_root=input_root, store=store,
                        config=cfg, allow_empty=True)
        assert result.stale_deleted == 1
        assert result.final_count == 0
        assert store.count_version("v1.29") == 0
        assert store.count_version("v1.30") == 1  # other version intact

    def test_wrong_chunk_version_fails_before_embed(self, input_root, make_store):
        store, cfg = make_store(batch_size=2)
        self._preseed(store)
        embedder = FakeEmbedder()
        bad = [_chunk("chk-1"), _chunk("chk-2", version="v1.30")]
        with pytest.raises(ValueError, match="version"):
            _index("v1.29", bad, input_root=input_root, store=store,
                   config=cfg, embedder=embedder)
        assert embedder.calls == []  # nothing embedded
        assert store.count_version("v1.29") == 1  # nothing deleted

    def test_malformed_jsonl_never_cleans_stale(self, input_root, make_store):
        store, cfg = make_store()
        self._preseed(store)
        with pytest.raises(ChunkValidationError):
            _index("v1.29", ['{"chunk_id": "broken",'],
                   input_root=input_root, store=store, config=cfg)
        assert store.count_version("v1.29") == 1

    def test_duplicate_chunk_ids_never_clean_stale(self, input_root, make_store):
        store, cfg = make_store(batch_size=10)
        self._preseed(store)
        dup = [_chunk("chk-dup"), _chunk("chk-dup", chunk_index=1)]
        with pytest.raises(ChunkValidationError, match="duplicate"):
            _index("v1.29", dup, input_root=input_root, store=store, config=cfg)
        assert store.count_version("v1.29") == 1

    def test_embedder_exception_never_cleans_stale(self, input_root, make_store):
        store, cfg = make_store()
        self._preseed(store)
        with pytest.raises(IndexingError, match="embedding failed") as exc_info:
            _index("v1.29", [_chunk("chk-1")], input_root=input_root,
                   store=store, config=cfg, embedder=FakeEmbedder(fail=True))
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert store.count_version("v1.29") == 1

    def test_wrong_vector_count_never_cleans_stale(self, input_root, make_store):
        store, cfg = make_store()
        self._preseed(store)
        with pytest.raises(IndexingError, match="vectors for"):
            _index("v1.29", [_chunk("chk-1"), _chunk("chk-2")],
                   input_root=input_root, store=store, config=cfg,
                   embedder=FakeEmbedder(wrong_count=True))
        assert store.count_version("v1.29") == 1

    def test_upsert_failure_never_cleans_stale(self, input_root, make_store):
        store, cfg = make_store()
        self._preseed(store)

        def boom(points, **kwargs):
            raise RuntimeError("qdrant exploded")

        store.upsert_points = boom  # type: ignore[method-assign]
        with pytest.raises(IndexingError, match="upsert failed"):
            _index("v1.29", [_chunk("chk-1")], input_root=input_root,
                   store=store, config=cfg)
        assert store.count_version("v1.29") == 1

    def test_missing_file_raises_filenotfound(self, input_root, make_store):
        store, cfg = make_store()
        with pytest.raises(FileNotFoundError):
            index_version(
                "v9.99", input_root=input_root, config=cfg,
                embedder=FakeEmbedder(), store=store,
            )

    @pytest.mark.parametrize(
        "bad_version",
        [
            "",
            "../escape",
            "..\\escape",
            "v1.29/../../escape",
            "v1.29\\..\\escape",
            "latest",
            "v1",
            "1.29",
            "v1.29.0",
            "v1.29 ",
            "/abs/path",
            "v١.٢٩",  # Arabic-Indic digits — \d would match, [0-9] must not
        ],
    )
    def test_invalid_version_label_rejected_before_any_work(
        self, input_root, make_store, bad_version
    ):
        """Bad labels fail before embedding or any store mutation."""
        store, cfg = make_store()
        point = store.build_point(_chunk("chk-old", "v1.29"), [0.1] * DIMS)
        store.upsert_points([point])
        embedder = FakeEmbedder()
        with pytest.raises(ValueError, match="invalid version label"):
            index_version(
                bad_version, input_root=input_root, config=cfg,
                embedder=embedder, store=store,
            )
        assert embedder.calls == []
        assert store.count_version("v1.29") == 1  # untouched

    @pytest.mark.parametrize("good_version", ["v1.29", "v1.30", "v2.0"])
    def test_valid_version_labels_accepted(self, input_root, make_store, good_version):
        store, cfg = make_store()
        _write_chunks(input_root, good_version, [_chunk("chk-1", good_version)])
        result = index_version(
            good_version, input_root=input_root, config=cfg,
            embedder=FakeEmbedder(), store=store,
        )
        assert result.chunks_indexed == 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_main_returns_1_on_missing_version(self, tmp_path, monkeypatch):
        # Point the index at a temp dir; the requested version has no file.
        monkeypatch.setenv("INDEX_QDRANT_PATH", str(tmp_path / "qdrant"))
        monkeypatch.setenv("INDEX_COLLECTION_NAME", "cli_test")
        rc = main(["--versions", "v9.99", "--input-root", str(tmp_path / "none")])
        assert rc == 1
