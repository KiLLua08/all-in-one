"""Dense retrieval over the indexed Kubernetes documentation.

:class:`Retriever` turns a natural-language question into an embedded query
vector and searches the existing Qdrant collection, optionally restricted to
one Kubernetes version.

BGE query/document asymmetry
----------------------------
``BAAI/bge-small-en-v1.5`` was trained with different text prefixes for the
two sides of a retrieval pair: documents are embedded as plain text (which
is what the indexer stored), while queries should be prefixed with
``"Represent this sentence for searching relevant passages: "``.  The
prefix is applied **only** to the query text here — never to document text —
and only when the configured model is a BGE model.

Version filtering happens inside the Qdrant query (``query_filter``), so
non-matching versions are never retrieved or scored.

CLI usage
---------
::

    python -m all_in_one.retrieval.retriever --query "How do I use NodePort?" --version v1.29 --top-k 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from all_in_one.indexing.config import IndexConfig
from all_in_one.indexing.embedder import Embedder, SentenceTransformerEmbedder
from all_in_one.indexing.store import QdrantStore
from all_in_one.ingestion.version_map import validate_version_label

log = logging.getLogger(__name__)

DEFAULT_TOP_K = 5

# BGE models expect this instruction prefix on the *query* side only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Payload fields surfaced on each RetrievalResult (all 15 chunk fields are
# stored; these are the citation-relevant subset plus identifiers).  Every
# field is required — a missing citation URL must fail loudly rather than
# silently degrade the answer's provenance.
_RESULT_FIELDS = (
    "chunk_id",
    "version",
    "title",
    "source_rel_path",
    "url",
    "citation_url",
    "section_path",
    "heading_path",
    "anchor",
    "content_type",
    "text",
)

# Fields that must additionally be non-empty: identity and citation
# provenance.  ``title``, ``section_path``, ``heading_path`` and ``anchor``
# legitimately appear as "" in the real index, so only their type is checked.
_NONEMPTY_FIELDS = (
    "chunk_id",
    "version",
    "source_rel_path",
    "url",
    "citation_url",
    "content_type",
    "text",
)

# Fields that must be absolute http(s) URLs with a hostname.  Fragments
# (``#section``) are preserved — citation URLs rely on them.
_URL_FIELDS = ("url", "citation_url")


def _is_valid_url(value: str) -> bool:
    """Return True for absolute http(s) URLs with a non-empty hostname."""
    try:
        parts = urlsplit(value)
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


class RetrievalError(RuntimeError):
    """Raised when a retrieval query cannot be executed safely."""


@dataclass(frozen=True)
class RetrievalResult:
    """One scored chunk returned by dense retrieval."""

    chunk_id: str
    text: str
    score: float
    version: str
    title: str
    source_rel_path: str
    url: str
    citation_url: str
    section_path: str
    heading_path: str
    anchor: str
    content_type: str

    def summary(self) -> str:
        """One-line citation-ready summary for CLI output."""
        return f"[{self.score:.4f}] {self.citation_url} — {self.title}"


def _query_text(query: str, model_name: str) -> str:
    """Apply the BGE query instruction prefix when the model is BGE."""
    if "bge" in model_name.lower():
        return BGE_QUERY_PREFIX + query
    return query


def _validate_top_k(top_k: int) -> None:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive int, got {top_k!r}")


def _validate_version(version: str) -> None:
    validate_version_label(version)


def _result_from_payload(payload: dict[str, Any], score: float) -> RetrievalResult:
    """Map a Qdrant payload to a RetrievalResult.

    Raises:
        RetrievalError: when any required payload field is missing, is
            not a string, is an empty string where content is required
            (identity and citation fields), or is a malformed URL in
            ``url``/``citation_url``.  Fields are never silently
            defaulted — a result without citation metadata is worse than
            no result.
    """
    missing = [f for f in _RESULT_FIELDS if f not in payload]
    invalid = [
        f
        for f in _RESULT_FIELDS
        if f in payload and not isinstance(payload[f], str)
    ]
    empty = [
        f
        for f in _NONEMPTY_FIELDS
        if f in payload
        and isinstance(payload[f], str)
        and not payload[f]
    ]
    bad_urls = [
        f
        for f in _URL_FIELDS
        if f in payload
        and isinstance(payload[f], str)
        and payload[f]
        and not _is_valid_url(payload[f])
    ]
    if missing or invalid or empty or bad_urls:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if invalid:
            details.append(f"non-string fields: {', '.join(invalid)}")
        if empty:
            details.append(f"empty fields: {', '.join(empty)}")
        if bad_urls:
            details.append(f"invalid URL fields: {', '.join(bad_urls)}")
        raise RetrievalError(
            f"retrieved point has invalid payload ({'; '.join(details)})"
        )
    return RetrievalResult(
        chunk_id=payload["chunk_id"],
        text=payload["text"],
        score=float(score),
        version=payload["version"],
        title=payload["title"],
        source_rel_path=payload["source_rel_path"],
        url=payload["url"],
        citation_url=payload["citation_url"],
        section_path=payload["section_path"],
        heading_path=payload["heading_path"],
        anchor=payload["anchor"],
        content_type=payload["content_type"],
    )


class Retriever:
    """Dense retriever over the Qdrant-indexed documentation.

    Parameters
    ----------
    config:
        :class:`IndexConfig` shared with the indexing pipeline (model,
        dimensions, collection, Qdrant path).
    embedder:
        An :class:`~all_in_one.indexing.embedder.Embedder`.  The same model
        must have been used for indexing — there is no fallback.
    store:
        A :class:`~all_in_one.indexing.store.QdrantStore` pointing at the
        existing collection.  The retriever never creates or modifies the
        index.
    """

    def __init__(
        self,
        config: IndexConfig,
        *,
        embedder: Embedder,
        store: QdrantStore,
    ) -> None:
        self._config = config
        self._embedder = embedder
        self._store = store

    def search(
        self,
        query: str,
        *,
        version: str | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievalResult]:
        """Return the top-``top_k`` chunks most similar to *query*.

        Parameters
        ----------
        query:
            Non-empty natural-language question.
        version:
            Optional ``vMAJOR.MINOR`` label; filtering happens inside the
            Qdrant query.
        top_k:
            Positive integer result limit.

        Returns an empty list when nothing matches.  Raises
        :class:`RetrievalError` on missing collection, embedding failure,
        dimension mismatch, or Qdrant search failure; ``ValueError`` on
        invalid query/version/top_k.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if version is not None:
            _validate_version(version)
        _validate_top_k(top_k)

        try:
            self._store.validate_collection_compatibility()
        except Exception as exc:
            raise RetrievalError(
                f"index compatibility check failed: {exc}"
            ) from exc

        prefixed = _query_text(query.strip(), self._config.embedding_model)
        try:
            vectors = self._embedder.embed([prefixed])
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError(f"query embedding failed: {exc}") from exc

        if len(vectors) != 1:
            raise RetrievalError(
                f"embedder returned {len(vectors)} vectors for 1 query"
            )
        vector = vectors[0]
        if (
            not isinstance(vector, (list, tuple))
            or len(vector) != self._config.embedding_dimensions
        ):
            raise RetrievalError(
                f"query vector has wrong dimensions; expected "
                f"{self._config.embedding_dimensions}"
            )

        try:
            points = self._store.search(
                list(vector), version=version, limit=top_k
            )
        except Exception as exc:
            raise RetrievalError(f"vector search failed: {exc}") from exc

        return [
            _result_from_payload(point.payload or {}, point.score)
            for point in points
        ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m all_in_one.retrieval.retriever",
        description=(
            "Run a dense retrieval query against the local Qdrant index."
        ),
    )
    p.add_argument("--query", required=True, help="Natural-language question")
    p.add_argument(
        "--version",
        default=None,
        metavar="VERSION",
        help="Optional version filter, e.g. v1.29",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"Number of results (default: {DEFAULT_TOP_K})",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI smoke test.

    Returns ``0`` on success, ``1`` on any failure.
    """
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    config = IndexConfig.from_env()
    embedder = SentenceTransformerEmbedder(config)
    try:
        store = QdrantStore(config)
        try:
            retriever = Retriever(config, embedder=embedder, store=store)
            results = retriever.search(
                args.query, version=args.version, top_k=args.top_k
            )
            for result in results:
                print(result.summary())
            if not results:
                print("no results")
            return 0
        finally:
            store.close()
    except (ValueError, RetrievalError) as exc:
        log.error("retrieval failed: %s", exc)
        return 1
    finally:
        embedder.close()


if __name__ == "__main__":
    sys.exit(main())
