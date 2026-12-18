"""Offline tests for the Qdrant vector store.

Every test uses a real embedded (local-mode) Qdrant instance inside
``tmp_path`` — no server, no network, no embedding model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from all_in_one.indexing.config import IndexConfig
from all_in_one.indexing.store import (
    CollectionCompatibilityError,
    QdrantStore,
    StoreError,
    point_id_for_chunk,
)

DIMS = 8


def _config(tmp_path: Path, **overrides) -> IndexConfig:
    kwargs = {
        "embedding_dimensions": DIMS,
        "qdrant_path": tmp_path / "qdrant",
        "collection_name": "test_docs",
        "batch_size": 4,
    }
    kwargs.update(overrides)
    return IndexConfig(**kwargs)


def _chunk(chunk_id: str, version: str = "v1.29", **overrides) -> dict:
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
    record.update(overrides)
    return record


def _vector(seed: float = 0.1) -> list[float]:
    return [seed] * DIMS


def _store(tmp_path: Path, **config_overrides) -> QdrantStore:
    store = QdrantStore(_config(tmp_path, **config_overrides))
    store.ensure_collection()
    return store


def _points(store: QdrantStore, chunks: list[dict]) -> list:
    return [store.build_point(c, _vector(0.1 + i * 0.01)) for i, c in enumerate(chunks)]


class _FlakyUpsertClient:
    """Proxy around a real QdrantClient that fails on a chosen upsert call."""

    def __init__(self, inner: QdrantClient, *, fail_on_upsert: int) -> None:
        self._inner = inner
        self._fail_on = fail_on_upsert
        self.upsert_calls = 0

    def upsert(self, **kwargs):
        self.upsert_calls += 1
        if self.upsert_calls == self._fail_on:
            raise RuntimeError("injected upsert failure")
        return self._inner.upsert(**kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# Collection lifecycle and manifest
# ---------------------------------------------------------------------------


class TestCollectionLifecycle:
    def test_collection_created(self, tmp_path):
        with _store(tmp_path) as store:
            assert store._client.collection_exists("test_docs")
            info = store._client.get_collection("test_docs")
            assert info.config.params.vectors.size == DIMS
            assert info.config.params.vectors.distance == Distance.COSINE
            # NOTE: embedded local Qdrant ignores payload indexes, so
            # payload_schema stays empty; version filtering still works.
            assert store.count() == 0

    def test_manifest_written_next_to_qdrant_dir(self, tmp_path):
        with _store(tmp_path):
            pass
        manifest = tmp_path / "index_manifest.json"
        assert manifest.is_file()
        data = json.loads(manifest.read_text())
        assert data["embedding_model"] == "BAAI/bge-small-en-v1.5"
        assert data["embedding_dimensions"] == DIMS
        assert data["distance"] == "Cosine"
        assert data["collection_name"] == "test_docs"
        # Manifest is a sibling of the qdrant dir, not inside it.
        assert not (tmp_path / "qdrant" / "index_manifest.json").exists()

    def test_compatible_collection_reused(self, tmp_path):
        with _store(tmp_path) as store:
            store.upsert_points(_points(store, [_chunk("chk-1")]))
        with _store(tmp_path) as store:
            assert store.count() == 1  # same collection, no error

    def test_dimension_mismatch_rejected(self, tmp_path):
        with _store(tmp_path):
            pass
        bad = QdrantStore(_config(tmp_path, embedding_dimensions=16))
        with pytest.raises(CollectionCompatibilityError, match="manifest"):
            bad.ensure_collection()

    def test_distance_mismatch_rejected(self, tmp_path):
        with _store(tmp_path):
            pass
        bad = QdrantStore(_config(tmp_path, distance="Dot"))
        with pytest.raises(CollectionCompatibilityError):
            bad.ensure_collection()

    def test_model_mismatch_rejected(self, tmp_path):
        with _store(tmp_path):
            pass
        bad = QdrantStore(_config(tmp_path, embedding_model="other/model"))
        with pytest.raises(CollectionCompatibilityError, match="embedding_model"):
            bad.ensure_collection()

    def test_collection_without_manifest_rejected(self, tmp_path):
        # Raw collection created outside the store — no manifest exists.
        client = QdrantClient(path=str(tmp_path / "qdrant"))
        client.create_collection(
            collection_name="test_docs",
            vectors_config=VectorParams(size=DIMS, distance=Distance.COSINE),
        )
        client.close()
        store = QdrantStore(_config(tmp_path))
        with pytest.raises(CollectionCompatibilityError, match="manifest"):
            store.ensure_collection()

    def test_collection_params_mismatch_rejected(self, tmp_path):
        # Collection + hand-written manifest agree with each other but the
        # live collection was created with the wrong distance.
        client = QdrantClient(path=str(tmp_path / "qdrant"))
        client.create_collection(
            collection_name="test_docs",
            vectors_config=VectorParams(size=DIMS, distance=Distance.EUCLID),
        )
        client.close()
        manifest = {
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "embedding_dimensions": DIMS,
            "distance": "Dot",
            "collection_name": "test_docs",
        }
        (tmp_path / "index_manifest.json").write_text(json.dumps(manifest))
        store = QdrantStore(_config(tmp_path, distance="Dot"))
        with pytest.raises(CollectionCompatibilityError, match="distance"):
            store.ensure_collection()

    def test_corrupt_manifest_rejected(self, tmp_path):
        with _store(tmp_path):
            pass
        (tmp_path / "index_manifest.json").write_text("{not json")
        store = QdrantStore(_config(tmp_path))
        with pytest.raises(CollectionCompatibilityError, match="unreadable"):
            store.ensure_collection()


# ---------------------------------------------------------------------------
# Points, payloads, idempotency
# ---------------------------------------------------------------------------


class TestPoints:
    def test_deterministic_point_ids(self, tmp_path):
        with _store(tmp_path) as store:
            c = _chunk("chk-same")
            p1 = store.build_point(c, _vector())
            p2 = store.build_point(c, _vector())
            assert p1.id == p2.id == point_id_for_chunk("chk-same")
            assert p1.id != store.build_point(_chunk("chk-other"), _vector()).id

    def test_all_15_payload_fields_preserved(self, tmp_path):
        with _store(tmp_path) as store:
            chunk = _chunk("chk-payload")
            store.upsert_points([store.build_point(chunk, _vector())])
            records, _ = store._client.scroll(
                collection_name="test_docs", limit=10, with_payload=True
            )
            payload = records[0].payload
            for field in (
                "chunk_id", "doc_id", "version", "source_rel_path", "url",
                "citation_url", "title", "section_path", "heading_path",
                "anchor", "content_type", "chunk_index", "text",
                "char_count", "content_hash",
            ):
                assert payload[field] == chunk[field]

    @pytest.mark.parametrize(
        "vector",
        [
            [0.1] * (DIMS - 1),          # too short
            [0.1] * (DIMS + 1),          # too long
            [0.1] * (DIMS - 1) + [float("nan")],  # non-finite
            [0.1] * (DIMS - 1) + [float("inf")],
            "not-a-vector",
        ],
    )
    def test_invalid_vectors_rejected(self, tmp_path, vector):
        with _store(tmp_path) as store:
            with pytest.raises(StoreError):
                store.build_point(_chunk("chk-bad"), vector)
            assert store.count() == 0

    def test_missing_chunk_field_rejected(self, tmp_path):
        with _store(tmp_path) as store:
            bad = _chunk("chk-x")
            del bad["text"]
            with pytest.raises(StoreError, match="text"):
                store.build_point(bad, _vector())

    def test_upsert_idempotent(self, tmp_path):
        with _store(tmp_path) as store:
            points = _points(store, [_chunk("chk-1"), _chunk("chk-2")])
            assert store.upsert_points(points) == 2
            assert store.upsert_points(points) == 2
            assert store.count() == 2
            # Payload still intact after re-upsert.
            records, _ = store._client.scroll(
                collection_name="test_docs", limit=10, with_payload=["text"]
            )
            texts = {r.payload["text"] for r in records}
            assert texts == {"text of chk-1", "text of chk-2"}

    def test_upsert_rejects_non_pointstruct(self, tmp_path):
        with _store(tmp_path) as store, pytest.raises(StoreError, match="PointStruct"):
            store.upsert_points([{"id": "x"}])

    @pytest.mark.parametrize("bad_size", [0, -1, -256, True, False, 2.5, "4", None])
    def test_invalid_batch_size_rejected(self, tmp_path, bad_size):
        with _store(tmp_path) as store:
            point = store.build_point(_chunk("chk-1"), _vector())
            with pytest.raises(ValueError, match="batch_size"):
                store.upsert_points([point], batch_size=bad_size)
            # Rejection happens before any write.
            assert store.count() == 0

    @pytest.mark.parametrize("good_size", [1, 2, 256])
    def test_valid_batch_sizes_accepted(self, tmp_path, good_size):
        with _store(tmp_path) as store:
            points = _points(store, [_chunk("chk-1"), _chunk("chk-2")])
            assert store.upsert_points(points, batch_size=good_size) == 2
            assert store.count() == 2


# ---------------------------------------------------------------------------
# Version filtering and counts
# ---------------------------------------------------------------------------


class TestVersionFiltering:
    def test_counts_and_iteration_per_version(self, tmp_path):
        with _store(tmp_path) as store:
            chunks = (
                [_chunk("chk-a1", "v1.29"), _chunk("chk-a2", "v1.29")]
                + [_chunk("chk-b1", "v1.30"), _chunk("chk-b2", "v1.30"), _chunk("chk-b3", "v1.30")]
            )
            store.upsert_points(_points(store, chunks))
            assert store.count() == 5
            assert store.count_version("v1.29") == 2
            assert store.count_version("v1.30") == 3
            assert store.count_version("v1.31") == 0
            assert sorted(store.iter_version_chunk_ids("v1.29")) == ["chk-a1", "chk-a2"]
            assert sorted(store.iter_version_chunk_ids("v1.30")) == [
                "chk-b1", "chk-b2", "chk-b3"
            ]


# ---------------------------------------------------------------------------
# Stale-point deletion
# ---------------------------------------------------------------------------


class TestDeleteStale:
    def test_deletes_only_stale_points_of_requested_version(self, tmp_path):
        with _store(tmp_path) as store:
            chunks = (
                [_chunk("chk-a1", "v1.29"), _chunk("chk-a2", "v1.29"), _chunk("chk-a3", "v1.29")]
                + [_chunk("chk-b1", "v1.30")]
            )
            store.upsert_points(_points(store, chunks))
            # Simulate re-index of v1.29 where chk-a2 was removed upstream.
            deleted = store.delete_stale("v1.29", {"chk-a1", "chk-a3"})
            assert deleted == 1
            assert store.count_version("v1.29") == 2
            assert store.count_version("v1.30") == 1
            assert sorted(store.iter_version_chunk_ids("v1.29")) == ["chk-a1", "chk-a3"]

    def test_empty_keep_set_refused_by_default(self, tmp_path):
        with _store(tmp_path) as store:
            store.upsert_points(_points(store, [_chunk("chk-a1", "v1.29")]))
            with pytest.raises(StoreError, match="allow_empty"):
                store.delete_stale("v1.29", set())
            assert store.count_version("v1.29") == 1  # nothing deleted

    def test_empty_keep_set_with_allow_empty(self, tmp_path):
        with _store(tmp_path) as store:
            chunks = [_chunk("chk-a1", "v1.29"), _chunk("chk-a2", "v1.29"), _chunk("chk-b1", "v1.30")]
            store.upsert_points(_points(store, chunks))
            deleted = store.delete_stale("v1.29", set(), allow_empty=True)
            assert deleted == 2
            assert store.count_version("v1.29") == 0
            assert store.count_version("v1.30") == 1  # other version untouched

    def test_nothing_stale_returns_zero(self, tmp_path):
        with _store(tmp_path) as store:
            store.upsert_points(_points(store, [_chunk("chk-a1", "v1.29")]))
            assert store.delete_stale("v1.29", {"chk-a1"}) == 0
            assert store.count() == 1

    def test_pagination_during_stale_cleanup(self, tmp_path):
        # More points than the internal scroll batch size (256).
        with _store(tmp_path) as store:
            n = 300
            chunks = [_chunk(f"chk-p{i:03d}", "v1.29") for i in range(n)]
            store.upsert_points(_points(store, chunks), batch_size=100)
            assert store.count_version("v1.29") == n
            keep = {f"chk-p{i:03d}" for i in range(0, n, 2)}  # keep half
            deleted = store.delete_stale("v1.29", keep)
            assert deleted == n // 2
            assert store.count_version("v1.29") == n // 2

    def test_upsert_does_not_trigger_stale_cleanup(self, tmp_path):
        """Upserts never delete points, even when a batch is rejected."""
        with _store(tmp_path) as store:
            store.upsert_points(_points(store, [_chunk("chk-old", "v1.29")]))
            # New chunk set arrives but run 'fails' — no delete_stale call.
            store.upsert_points(_points(store, [_chunk("chk-new", "v1.29")]))
            assert sorted(store.iter_version_chunk_ids("v1.29")) == [
                "chk-new", "chk-old"
            ]
            # Even a failing upsert leaves old points in place.
            bad = store.build_point(_chunk("chk-bad"), _vector())
            object.__setattr__(bad, "vector", [0.1] * (DIMS + 1))
            with pytest.raises(StoreError):
                store.upsert_points([bad])
            assert store.count_version("v1.29") == 2

    def test_failure_after_successful_batch_keeps_partial_state(self, tmp_path):
        """A mid-run failure keeps successful batches; nothing is deleted.

        This is the honest guarantee: earlier batches persist, the failed
        batch is not reported as written, and pre-existing points survive.
        Retrying upserts writes the complete new chunk set but leaves
        old/stale points in place — reconciliation requires an explicit
        ``delete_stale()`` call after all upserts succeed.
        """
        inner = QdrantClient(path=str(tmp_path / "qdrant"))
        flaky = _FlakyUpsertClient(inner, fail_on_upsert=3)
        store = QdrantStore(_config(tmp_path), client=flaky)
        store.ensure_collection()

        # Pre-existing point that is absent from the new chunk set.
        store.upsert_points(_points(store, [_chunk("chk-old", "v1.29")]))

        new_points = _points(
            store,
            [_chunk("chk-n1", "v1.29"), _chunk("chk-n2", "v1.29"), _chunk("chk-n3", "v1.29")],
        )
        # upsert call #2 writes chk-n1; call #3 fails on chk-n2; chk-n3 never runs.
        with pytest.raises(RuntimeError, match="injected upsert failure"):
            store.upsert_points(new_points, batch_size=1)

        ids = sorted(store.iter_version_chunk_ids("v1.29"))
        assert ids == ["chk-n1", "chk-old"]  # partial state, old point kept
        assert store.count_version("v1.29") == 2
        assert flaky.upsert_calls == 3  # two real upserts + one injected failure

        # A retry upserts the full set — but upserts alone do not remove
        # stale points, so chk-old is still present.
        store.upsert_points(new_points, batch_size=1)
        assert sorted(store.iter_version_chunk_ids("v1.29")) == [
            "chk-n1", "chk-n2", "chk-n3", "chk-old",
        ]

        # Only after all upserts succeed does explicit stale cleanup remove
        # the obsolete point — the complete recovery sequence.
        store.delete_stale("v1.29", {"chk-n1", "chk-n2", "chk-n3"})
        assert sorted(store.iter_version_chunk_ids("v1.29")) == [
            "chk-n1", "chk-n2", "chk-n3",
        ]
        assert store.count_version("v1.29") == 3
        store.close()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_points_survive_close_and_reopen(self, tmp_path):
        cfg = _config(tmp_path)
        with QdrantStore(cfg) as store:
            store.ensure_collection()
            store.upsert_points(_points(store, [_chunk("chk-persist", "v1.29")]))
        # Reopen a brand-new client on the same path.
        with QdrantStore(cfg) as store:
            assert store.count() == 1
            assert store.count_version("v1.29") == 1
            assert list(store.iter_version_chunk_ids("v1.29")) == ["chk-persist"]
