"""Persistent local Qdrant vector storage for indexed chunks.

:class:`QdrantStore` wraps ``qdrant-client`` in embedded local mode
(``QdrantClient(path=...)``), so the vector database lives entirely under
``data/index/qdrant`` — no server, no Docker, and nothing tracked by Git.

Design notes
------------
- **Deterministic point IDs**: ``uuid5(NAMESPACE_URL, chunk_id)`` means
  re-upserting the same chunk replaces its point in place — indexing is
  idempotent by construction.
- **Payload**: all 15 chunk fields are stored verbatim, so retrieval never
  needs to re-read ``chunks.jsonl``.
- **Model identity**: Qdrant collections record vector size and distance but
  not the embedding model.  A sidecar ``index_manifest.json`` (written next to
  — not inside — the Qdrant directory) records model name, dimensions,
  distance, and collection name.  ``ensure_collection()`` validates the live
  collection *and* the manifest on every call, and refuses to adopt a
  collection whose manifest is missing or incompatible.
- **Stale cleanup is explicit**: ``delete_stale()`` is a separate operation the
  indexer calls only after every upsert batch succeeds.  It never runs inside
  ``upsert_points``, only touches points whose ``payload.version`` matches,
  and refuses an empty keep-set unless ``allow_empty=True``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import uuid
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import Any, Self

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

from all_in_one.indexing.chunks import CHUNK_FIELDS
from all_in_one.indexing.config import IndexConfig

log = logging.getLogger(__name__)

_MANIFEST_NAME = "index_manifest.json"
_POINT_ID_NAMESPACE = uuid.NAMESPACE_URL
# Scroll/delete batch sizes for stale-point cleanup.
_SCROLL_BATCH = 256
_DELETE_BATCH = 256

_DISTANCE_MAP = {
    "Cosine": Distance.COSINE,
    "Euclid": Distance.EUCLID,
    "Dot": Distance.DOT,
    "Manhattan": Distance.MANHATTAN,
}


class StoreError(RuntimeError):
    """Raised when a vector store operation fails."""


class CollectionCompatibilityError(StoreError):
    """Raised when an existing collection/manifest is incompatible with config."""


def point_id_for_chunk(chunk_id: str) -> str:
    """Return the deterministic Qdrant point ID for a chunk ID."""
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))


class QdrantStore:
    """Persistent local Qdrant store for chunk vectors and payloads.

    Parameters
    ----------
    config:
        :class:`IndexConfig` — supplies collection name, embedding
        dimensions, distance metric, and the local Qdrant storage path.
    client:
        Optional pre-built ``QdrantClient``.  Defaults to embedded local mode
        at ``config.qdrant_path``.  The store takes ownership and closes the
        client on :meth:`close`.
    """

    def __init__(
        self, config: IndexConfig, *, client: QdrantClient | None = None
    ) -> None:
        self._config = config
        self._client = client or QdrantClient(path=str(config.qdrant_path))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying Qdrant client."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    @property
    def manifest_path(self) -> Path:
        """Path of the sidecar manifest, next to the Qdrant directory."""
        return Path(self._config.qdrant_path).parent / _MANIFEST_NAME

    def _manifest_dict(self) -> dict[str, Any]:
        return {
            "embedding_model": self._config.embedding_model,
            "embedding_dimensions": self._config.embedding_dimensions,
            "distance": self._config.distance,
            "collection_name": self._config.collection_name,
        }

    def _read_manifest(self) -> dict[str, Any] | None:
        path = self.manifest_path
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CollectionCompatibilityError(
                f"index manifest at {path} is unreadable: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise CollectionCompatibilityError(
                f"index manifest at {path} is not a JSON object"
            )
        return data

    def _write_manifest(self) -> None:
        """Write the manifest atomically via a temp file + replace."""
        path = self.manifest_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(self._manifest_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)

    def _check_manifest_compatible(self, manifest: dict[str, Any]) -> None:
        expected = self._manifest_dict()
        mismatches = {
            k: (manifest.get(k), v) for k, v in expected.items() if manifest.get(k) != v
        }
        if mismatches:
            detail = "; ".join(
                f"{k}: manifest={old!r} config={new!r}"
                for k, (old, new) in mismatches.items()
            )
            raise CollectionCompatibilityError(
                f"index manifest at {self.manifest_path} is incompatible: {detail}"
            )

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def _create_collection(self) -> None:
        Path(self._config.qdrant_path).mkdir(parents=True, exist_ok=True)
        self._client.create_collection(
            collection_name=self._config.collection_name,
            vectors_config=VectorParams(
                size=self._config.embedding_dimensions,
                distance=_DISTANCE_MAP[self._config.distance],
            ),
        )
        # Index the version field so per-version counts/filters stay fast on
        # server-mode Qdrant.  (Embedded local mode accepts but ignores
        # payload indexes — filtering still works, just without an index.)
        self._client.create_payload_index(
            collection_name=self._config.collection_name,
            field_name="version",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        log.info(
            "created collection %r (dim=%d, distance=%s)",
            self._config.collection_name,
            self._config.embedding_dimensions,
            self._config.distance,
        )

    def _validate_existing_collection(self) -> None:
        info = self._client.get_collection(self._config.collection_name)
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        distance = getattr(vectors, "distance", None)
        if size != self._config.embedding_dimensions:
            raise CollectionCompatibilityError(
                f"collection {self._config.collection_name!r} has vector size "
                f"{size}, config expects {self._config.embedding_dimensions}"
            )
        expected_distance = _DISTANCE_MAP[self._config.distance]
        if distance != expected_distance:
            raise CollectionCompatibilityError(
                f"collection {self._config.collection_name!r} uses distance "
                f"{distance}, config expects {self._config.distance}"
            )

    def ensure_collection(self) -> None:
        """Create the collection+manifest, or validate an existing pair.

        Raises:
            CollectionCompatibilityError: when the collection exists without
                a manifest, or when manifest/collection parameters disagree
                with :class:`IndexConfig`.
        """
        name = self._config.collection_name
        exists = self._client.collection_exists(name)
        manifest = self._read_manifest()

        if manifest is not None:
            self._check_manifest_compatible(manifest)

        if exists:
            self._validate_existing_collection()
            if manifest is None:
                raise CollectionCompatibilityError(
                    f"collection {name!r} exists but no index manifest was "
                    f"found at {self.manifest_path}; refusing to adopt an "
                    "unverified collection"
                )
            return

        # Collection missing: a compatible manifest (if any) already describes
        # the intended configuration; recreate the collection to match it.
        self._create_collection()
        if manifest is None:
            self._write_manifest()
        log.info("index manifest written to %s", self.manifest_path)

    # ------------------------------------------------------------------
    # Points
    # ------------------------------------------------------------------

    def _validate_vector(self, vector: Any, *, context: str) -> list[float]:
        if not isinstance(vector, (list, tuple)):
            raise StoreError(f"{context}: vector must be a list of floats")
        values = [float(x) for x in vector]
        if len(values) != self._config.embedding_dimensions:
            raise StoreError(
                f"{context}: vector has {len(values)} dimensions, expected "
                f"{self._config.embedding_dimensions}"
            )
        if not all(math.isfinite(x) for x in values):
            raise StoreError(f"{context}: vector contains non-finite values")
        return values

    def build_point(self, chunk: dict[str, Any], vector: list[float]) -> PointStruct:
        """Build a :class:`PointStruct` from a validated chunk dict + vector.

        The point ID is deterministic (``uuid5`` of ``chunk_id``) and the
        payload preserves all 15 chunk fields.
        """
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise StoreError("chunk is missing a valid 'chunk_id'")
        values = self._validate_vector(vector, context=f"chunk {chunk_id!r}")
        try:
            payload = {field: chunk[field] for field in CHUNK_FIELDS}
        except KeyError as exc:
            raise StoreError(
                f"chunk {chunk_id!r} is missing required field {exc}"
            ) from exc
        return PointStruct(
            id=point_id_for_chunk(chunk_id),
            vector=values,
            payload=payload,
        )

    def upsert_points(
        self, points: Iterable[PointStruct], *, batch_size: int = 256
    ) -> int:
        """Upsert points in batches.  Returns the number of points written.

        Idempotent: points with the same deterministic ID replace existing
        ones.  This method never performs stale cleanup — that is the
        caller's explicit responsibility via :meth:`delete_stale`.

        Failure guarantee: if a later batch fails, earlier batches remain in
        the collection — the index may be partially updated.  Existing points
        are never deleted automatically, and re-running ``upsert_points``
        alone does not remove stale points; a complete indexing run followed
        by an explicit :meth:`delete_stale` call reconciles the index.
        """
        # bool is a subclass of int; reject it explicitly.
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(
                f"batch_size must be a positive int, got {batch_size!r}"
            )
        points = list(points)
        for point in points:
            # Re-validate dense vectors so hand-built PointStructs can't slip
            # through with wrong dimensions or non-finite values.
            if isinstance(point, PointStruct):
                self._validate_vector(point.vector, context="upsert_points")
            else:
                raise StoreError(
                    f"upsert_points expects PointStruct items, got {type(point).__name__}"
                )
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self._client.upsert(
                collection_name=self._config.collection_name,
                points=batch,
                wait=True,
            )
        return len(points)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Total number of points in the collection (exact count)."""
        return int(
            self._client.count(
                collection_name=self._config.collection_name, exact=True
            ).count
        )

    def _version_filter(self, version: str) -> Filter:
        return Filter(
            must=[FieldCondition(key="version", match=MatchValue(value=version))]
        )

    def count_version(self, version: str) -> int:
        """Exact number of points whose payload ``version`` matches."""
        return int(
            self._client.count(
                collection_name=self._config.collection_name,
                count_filter=self._version_filter(version),
                exact=True,
            ).count
        )

    def validate_collection_compatibility(self) -> None:
        """Read-only check that the index matches :class:`IndexConfig`.

        Verifies, without creating, writing, or modifying anything:

        - the configured collection exists;
        - the sidecar manifest exists, is readable JSON, and its
          ``embedding_model`` / ``embedding_dimensions`` / ``distance`` /
          ``collection_name`` all match the current config;
        - the live collection's vector size and distance match the config.

        Raises:
            CollectionCompatibilityError: on a missing collection, missing
                or unreadable manifest, or any config/manifest/collection
                mismatch.
        """
        name = self._config.collection_name
        if not self._client.collection_exists(name):
            raise CollectionCompatibilityError(
                f"collection {name!r} does not exist"
            )
        manifest = self._read_manifest()
        if manifest is None:
            raise CollectionCompatibilityError(
                f"collection {name!r} exists but no index manifest was "
                f"found at {self.manifest_path}; refusing to query an "
                "unverified collection"
            )
        self._check_manifest_compatible(manifest)
        self._validate_existing_collection()

    def collection_exists(self) -> bool:
        """Return ``True`` when the configured collection exists."""
        return bool(
            self._client.collection_exists(self._config.collection_name)
        )

    def search(
        self,
        vector: list[float],
        *,
        version: str | None = None,
        limit: int = 10,
    ) -> list[ScoredPoint]:
        """Run a dense vector search, optionally filtered by payload version.

        The version filter is applied inside Qdrant's query — results from
        other versions are never retrieved.  *vector* is validated for
        dimensionality and finiteness before searching.  Returns scored
        points ordered by descending similarity (empty list when nothing
        matches).
        """
        values = self._validate_vector(vector, context="search")
        query_filter = (
            self._version_filter(version) if version is not None else None
        )
        response = self._client.query_points(
            collection_name=self._config.collection_name,
            query=values,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return list(response.points)

    def iter_version_chunk_ids(self, version: str) -> Iterator[str]:
        """Yield ``chunk_id`` payloads for all points of *version*."""
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=self._config.collection_name,
                scroll_filter=self._version_filter(version),
                limit=_SCROLL_BATCH,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False,
            )
            for record in records:
                yield record.payload["chunk_id"]
            if offset is None:
                break

    # ------------------------------------------------------------------
    # Stale-point cleanup
    # ------------------------------------------------------------------

    def delete_stale(
        self,
        version: str,
        keep_chunk_ids: Collection[str],
        *,
        allow_empty: bool = False,
    ) -> int:
        """Delete points of *version* whose ``chunk_id`` is not in keep set.

        Only points with ``payload.version == version`` are ever touched.
        Deletion is paginated via scroll offsets and executed in batches.

        Raises:
            StoreError: when ``keep_chunk_ids`` is empty and
                ``allow_empty`` is ``False`` — protects against accidentally
                wiping a whole version after an incomplete indexing run.

        Returns the number of points deleted.
        """
        keep = set(keep_chunk_ids)
        if not keep and not allow_empty:
            raise StoreError(
                "keep_chunk_ids is empty; pass allow_empty=True to delete "
                f"all points for version {version!r}"
            )

        stale_ids: list[Any] = []
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=self._config.collection_name,
                scroll_filter=self._version_filter(version),
                limit=_SCROLL_BATCH,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False,
            )
            for record in records:
                if record.payload.get("chunk_id") not in keep:
                    stale_ids.append(record.id)
            if offset is None:
                break

        for start in range(0, len(stale_ids), _DELETE_BATCH):
            self._client.delete(
                collection_name=self._config.collection_name,
                points_selector=stale_ids[start : start + _DELETE_BATCH],
                wait=True,
            )
        if stale_ids:
            log.info(
                "deleted %d stale point(s) for version %s", len(stale_ids), version
            )
        return len(stale_ids)
