"""Streaming indexer: chunk JSONL -> embeddings -> Qdrant.

:func:`index_version` reads one version's ``chunks.jsonl`` in
:class:`IndexConfig.batch_size` batches, embeds each batch, builds Qdrant
points, and upserts them — holding only one batch of texts/vectors/points in
memory at a time (plus the set of chunk IDs needed for stale cleanup).

Failure safety
--------------
``store.delete_stale()`` is called **only** after the entire input has been
consumed and every batch upserted successfully.  Any validation, embedding,
point-construction, or upsert failure propagates as :class:`IndexingError`
(or the original exception) and stale cleanup never runs — a partial or
failed run leaves existing points untouched.  Only a run that processes the
entire input *and* completes explicit stale cleanup reconciles the index;
a failed retry does not.  Empty input is refused unless ``allow_empty=True``
is passed explicitly, so an empty file can never silently wipe a version.

CLI usage
---------
::

    python -m all_in_one.indexing.indexer --versions v1.29 v1.30
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from all_in_one.indexing.chunks import iter_chunk_records
from all_in_one.indexing.config import IndexConfig
from all_in_one.indexing.embedder import Embedder, SentenceTransformerEmbedder
from all_in_one.indexing.store import QdrantStore

_DEFAULT_INPUT_ROOT = Path("data") / "processed" / "kubernetes"

# Kubernetes doc version labels look like "v1.29" — strictly ``v`` + major +
# "." + minor.  The fullmatch rejects empty strings, path separators,
# traversal segments, absolute paths, and non-version labels in one check.
_VERSION_LABEL_RE = re.compile(r"v[0-9]+\.[0-9]+")

log = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    """Raised when a version cannot be indexed safely."""


@dataclass(frozen=True)
class IndexResult:
    """Summary of a completed (or partially completed) indexing run."""

    version: str
    chunks_indexed: int
    stale_deleted: int
    final_count: int
    input_path: str
    embedding_model: str
    collection_name: str
    device: str | None

    def summary(self) -> str:
        """One-line human-readable summary for CLI output."""
        device = self.device or "unloaded"
        return (
            f"{self.version}: indexed={self.chunks_indexed} "
            f"stale_deleted={self.stale_deleted} "
            f"stored={self.final_count} "
            f"model={self.embedding_model} device={device}"
        )


def _chunks_path(input_root: Path, version: str) -> Path:
    return Path(input_root) / version / "chunks.jsonl"


def _index_batch(
    batch: list[dict[str, Any]],
    *,
    version: str,
    batch_num: int,
    embedder: Embedder,
    store: QdrantStore,
) -> list[str]:
    """Embed, build, and upsert one batch; return its chunk IDs.

    Raises :class:`IndexingError` with version/batch context on any failure;
    the original exception is preserved as ``__cause__``.
    """
    texts = [record["text"] for record in batch]
    try:
        vectors = embedder.embed(texts)
    except IndexingError:
        raise
    except Exception as exc:
        raise IndexingError(
            f"embedding failed for {version} batch {batch_num}: {exc}"
        ) from exc

    if len(vectors) != len(batch):
        raise IndexingError(
            f"{version} batch {batch_num}: embedder returned "
            f"{len(vectors)} vectors for {len(batch)} chunks"
        )

    try:
        points = [
            store.build_point(record, vector)
            for record, vector in zip(batch, vectors, strict=True)
        ]
    except Exception as exc:
        raise IndexingError(
            f"point construction failed for {version} batch {batch_num}: {exc}"
        ) from exc

    try:
        store.upsert_points(points)
    except Exception as exc:
        raise IndexingError(
            f"upsert failed for {version} batch {batch_num}: {exc}"
        ) from exc

    return [record["chunk_id"] for record in batch]


def index_version(
    version: str,
    *,
    input_root: str | Path = _DEFAULT_INPUT_ROOT,
    config: IndexConfig,
    embedder: Embedder,
    store: QdrantStore,
    allow_empty: bool = False,
) -> IndexResult:
    """Index one Kubernetes doc version into Qdrant.

    Parameters
    ----------
    version:
        Version label (e.g. ``"v1.29"``); must match every chunk record's
        ``version`` field and is used as the payload filter for stale
        cleanup.
    input_root:
        Root containing ``{version}/chunks.jsonl`` directories.
    config:
        :class:`IndexConfig` — supplies ``batch_size`` for embedding batches.
    embedder:
        An :class:`~all_in_one.indexing.embedder.Embedder` (e.g.
        ``SentenceTransformerEmbedder`` or a test fake).
    store:
        A :class:`~all_in_one.indexing.store.QdrantStore`.
    allow_empty:
        When ``True``, an empty input file clears the version's existing
        points via ``delete_stale(version, set(), allow_empty=True)``.
        Default ``False`` refuses empty input and leaves points untouched.

    Returns:
        :class:`IndexResult` with counts and metadata.

    Raises:
        IndexingError: on empty input (without ``allow_empty``) and on
            embedding/vector-count/point/upsert failures.
        ValueError: on chunk version mismatch or an invalid version label.
        ChunkValidationError: on malformed JSONL (propagated unchanged).
        FileNotFoundError: if the version's ``chunks.jsonl`` is missing.
    """
    if not isinstance(version, str) or not _VERSION_LABEL_RE.fullmatch(version):
        raise ValueError(
            f"invalid version label {version!r}; expected format 'vMAJOR.MINOR' "
            "(e.g. 'v1.29')"
        )

    path = _chunks_path(Path(input_root), version)
    batch_size = config.batch_size
    expected_ids: set[str] = set()
    indexed = 0
    batch: list[dict[str, Any]] = []
    batch_num = 0

    for record in iter_chunk_records(path):
        record_version = record["version"]
        if record_version != version:
            raise ValueError(
                f"{path}: chunk {record['chunk_id']!r} has version "
                f"{record_version!r}, expected {version!r}"
            )
        batch.append(record)
        if len(batch) >= batch_size:
            batch_num += 1
            expected_ids.update(
                _index_batch(
                    batch,
                    version=version,
                    batch_num=batch_num,
                    embedder=embedder,
                    store=store,
                )
            )
            indexed += len(batch)
            batch = []

    if batch:
        batch_num += 1
        expected_ids.update(
            _index_batch(
                batch,
                version=version,
                batch_num=batch_num,
                embedder=embedder,
                store=store,
            )
        )
        indexed += len(batch)

    if indexed == 0 and not allow_empty:
        raise IndexingError(
            f"{path}: no chunks found for {version!r}; refusing to touch the "
            "existing index (pass allow_empty=True to clear the version)"
        )

    # Only reached when every record validated, embedded, and upserted.
    stale_deleted = store.delete_stale(
        version, expected_ids, allow_empty=allow_empty
    )
    final_count = store.count_version(version)

    return IndexResult(
        version=version,
        chunks_indexed=indexed,
        stale_deleted=stale_deleted,
        final_count=final_count,
        input_path=str(path),
        embedding_model=config.embedding_model,
        collection_name=config.collection_name,
        device=getattr(embedder, "device", None),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m all_in_one.indexing.indexer",
        description=(
            "Embed processed chunk JSONL and upsert vectors into the local "
            "Qdrant index under data/index/."
        ),
    )
    p.add_argument(
        "--versions",
        nargs="+",
        required=True,
        metavar="VERSION",
        help="One or more version labels to index, e.g. v1.29 v1.30",
    )
    p.add_argument(
        "--input-root",
        type=Path,
        default=_DEFAULT_INPUT_ROOT,
        metavar="DIR",
        help=f"Processed chunks root (default: {_DEFAULT_INPUT_ROOT})",
    )
    p.add_argument(
        "--allow-empty",
        action="store_true",
        help=(
            "Permit clearing a version's points when its chunks.jsonl is "
            "empty (default: refuse and leave existing points untouched)"
        ),
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI.

    Returns ``0`` only when every requested version indexed successfully.
    """
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = IndexConfig.from_env()
    # One embedder + one store are shared across all versions so the model
    # is loaded at most once per run.
    embedder = SentenceTransformerEmbedder(config)
    store = QdrantStore(config)
    try:
        store.ensure_collection()
        for version in args.versions:
            try:
                result = index_version(
                    version,
                    input_root=args.input_root,
                    config=config,
                    embedder=embedder,
                    store=store,
                    allow_empty=args.allow_empty,
                )
                print(result.summary())
            except Exception as exc:  # noqa: BLE001 - report and fail the run
                log.error("failed to index %s: %s", version, exc)
                return 1
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
