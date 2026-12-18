"""Hybrid retrieval fusing dense and BM25 results via Reciprocal Rank Fusion.

:class:`HybridRetriever` combines the semantic reach of
:class:`~all_in_one.retrieval.retriever.Retriever` with the exact-term
matching of :class:`~all_in_one.retrieval.bm25_retriever.BM25Retriever`.

Why RRF
-------
Dense scores are cosine similarities in ``[-1, 1]`` and BM25 scores are
unbounded, corpus-dependent term weights — their raw scales are
incomparable, so adding them directly is meaningless.  Reciprocal Rank
Fusion instead fuses the *rankings*: each retriever contributes
``1 / (rrf_k + rank)`` for every chunk it returned, and the contributions
are summed.  A chunk found by both retrievers accumulates two terms; a
chunk found by only one keeps a single, smaller contribution.  No score
normalization is needed and no retriever dominates merely because its
score scale is larger.

Both underlying retrievers are injected, so tests can substitute fakes
without models, Qdrant, or a real corpus.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from all_in_one.ingestion.version_map import validate_version_label

log = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60

# Metadata fields that must agree when the same chunk_id appears in both
# retrievers' lists.  Scores and ranks legitimately differ.
_METADATA_FIELDS = (
    "version",
    "text",
    "title",
    "source_rel_path",
    "url",
    "citation_url",
    "section_path",
    "heading_path",
    "anchor",
    "content_type",
)


class HybridRetrievalError(RuntimeError):
    """Raised when a hybrid retrieval query cannot be executed safely."""


@dataclass(frozen=True)
class HybridRetrievalResult:
    """One fused chunk returned by hybrid retrieval.

    Metadata comes from the underlying result (identical across both
    retrievers for a given chunk).  ``dense_rank``/``bm25_rank`` are
    1-based positions in each retriever's returned list, or ``None`` when
    the chunk was absent; ``dense_score``/``bm25_score`` preserve the
    original unmodified scores for explainability.  ``rrf_score`` is the
    fused ranking score.
    """

    chunk_id: str
    version: str
    text: str
    title: str
    source_rel_path: str
    url: str
    citation_url: str
    section_path: str
    heading_path: str
    anchor: str
    content_type: str
    dense_rank: int | None
    bm25_rank: int | None
    dense_score: float | None
    bm25_score: float | None
    rrf_score: float

    def summary(self) -> str:
        """One-line citation-ready summary for display."""
        return (
            f"[{self.rrf_score:.4f}] {self.citation_url} — {self.title} "
            f"(dense={self.dense_rank}, bm25={self.bm25_rank})"
        )


def _validate_top_k(top_k: int) -> None:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive int, got {top_k!r}")


def _validate_rrf_k(rrf_k: int) -> None:
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
        raise ValueError(f"rrf_k must be a positive int, got {rrf_k!r}")


def _metadata_of(result: Any) -> tuple:
    return tuple(getattr(result, f) for f in _METADATA_FIELDS)


def _check_version(result: Any, version: str) -> None:
    """Defensively reject a result whose version differs from the request."""
    if result.version != version:
        raise HybridRetrievalError(
            f"{type(result).__name__} returned chunk {result.chunk_id!r} "
            f"with version {result.version!r}, expected {version!r}"
        )


class HybridRetriever:
    """Fuse dense and BM25 retrieval via Reciprocal Rank Fusion.

    Parameters
    ----------
    dense_retriever:
        A retriever with ``search(query, *, version=None, top_k=...)``
        returning :class:`~all_in_one.retrieval.retriever.RetrievalResult`
        objects (ranked best-first).
    bm25_retriever:
        A retriever with the same signature returning
        :class:`~all_in_one.retrieval.bm25_retriever.BM25RetrievalResult`
        objects.
    rrf_k:
        RRF constant (default 60).  Larger values flatten the contribution
        difference between ranks; smaller values reward top ranks more.
    """

    def __init__(
        self,
        *,
        dense_retriever: Any,
        bm25_retriever: Any,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        _validate_rrf_k(rrf_k)
        self._dense = dense_retriever
        self._bm25 = bm25_retriever
        self._rrf_k = rrf_k

    def search(
        self,
        query: str,
        *,
        version: str | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[HybridRetrievalResult]:
        """Return up to ``top_k`` chunks fused from both retrievers.

        The same *query*, *version* and *top_k* are passed to both
        underlying retrievers.  Results are ranked by descending RRF
        score; ties break deterministically on ``chunk_id`` ascending.

        Raises:
            ValueError: on empty query, invalid version label, or
                invalid ``top_k``.
            HybridRetrievalError: when either component fails, when the
                same ``chunk_id`` carries conflicting metadata, or when a
                returned result violates the requested version filter.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if version is not None:
            validate_version_label(version)
        _validate_top_k(top_k)

        try:
            dense_results = self._dense.search(
                query, version=version, top_k=top_k
            )
        except Exception as exc:
            raise HybridRetrievalError(
                f"dense retrieval failed: {exc}"
            ) from exc
        try:
            bm25_results = self._bm25.search(
                query, version=version, top_k=top_k
            )
        except Exception as exc:
            raise HybridRetrievalError(
                f"BM25 retrieval failed: {exc}"
            ) from exc

        # chunk_id -> [representative result, dense_rank, dense_score,
        #               bm25_rank, bm25_score]
        fused: dict[str, list[Any]] = {}
        dense_seen: set[str] = set()
        for rank, result in enumerate(dense_results, start=1):
            if version is not None:
                _check_version(result, version)
            if result.chunk_id in dense_seen:
                raise HybridRetrievalError(
                    f"dense retriever returned duplicate chunk_id "
                    f"{result.chunk_id!r}"
                )
            dense_seen.add(result.chunk_id)
            entry = fused.get(result.chunk_id)
            if entry is None:
                fused[result.chunk_id] = [result, rank, result.score, None, None]
            else:
                if _metadata_of(entry[0]) != _metadata_of(result):
                    raise HybridRetrievalError(
                        f"chunk {result.chunk_id!r} has conflicting "
                        "metadata between dense and BM25 results"
                    )
                entry[1], entry[2] = rank, result.score
        bm25_seen: set[str] = set()
        for rank, result in enumerate(bm25_results, start=1):
            if version is not None:
                _check_version(result, version)
            if result.chunk_id in bm25_seen:
                raise HybridRetrievalError(
                    f"BM25 retriever returned duplicate chunk_id "
                    f"{result.chunk_id!r}"
                )
            bm25_seen.add(result.chunk_id)
            entry = fused.get(result.chunk_id)
            if entry is None:
                fused[result.chunk_id] = [result, None, None, rank, result.score]
            else:
                if _metadata_of(entry[0]) != _metadata_of(result):
                    raise HybridRetrievalError(
                        f"chunk {result.chunk_id!r} has conflicting "
                        "metadata between dense and BM25 results"
                    )
                entry[3], entry[4] = rank, result.score

        ranked = []
        for rep, dr, ds, br, bs in fused.values():
            rrf = 0.0
            if dr is not None:
                rrf += 1.0 / (self._rrf_k + dr)
            if br is not None:
                rrf += 1.0 / (self._rrf_k + br)
            ranked.append(
                HybridRetrievalResult(
                    chunk_id=rep.chunk_id,
                    version=rep.version,
                    text=rep.text,
                    title=rep.title,
                    source_rel_path=rep.source_rel_path,
                    url=rep.url,
                    citation_url=rep.citation_url,
                    section_path=rep.section_path,
                    heading_path=rep.heading_path,
                    anchor=rep.anchor,
                    content_type=rep.content_type,
                    dense_rank=dr,
                    bm25_rank=br,
                    dense_score=ds,
                    bm25_score=bs,
                    rrf_score=rrf,
                )
            )

        # Descending RRF; deterministic tie-break on chunk_id ascending.
        ranked.sort(key=lambda r: (-r.rrf_score, r.chunk_id))
        return ranked[:top_k]
