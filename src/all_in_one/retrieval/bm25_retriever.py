"""BM25 keyword retrieval over the processed chunk JSONL files.

:class:`BM25Retriever` is the lexical counterpart to the dense
:class:`~all_in_one.retrieval.retriever.Retriever`: instead of embedding the
query into a vector space, it ranks chunks by **term overlap** using the
Okapi BM25 algorithm (``rank_bm25.BM25Okapi``).

How it works
------------
- The corpus is the same ``{input_root}/{version}/chunks.jsonl`` files the
  indexer consumed, re-validated by
  :func:`~all_in_one.indexing.chunks.iter_chunk_records` — no schema
  duplication.
- Tokenization is deliberately simple and deterministic: lowercase, then
  ``[a-z0-9]+`` runs.  No stemming, no stopword removal, no language
  detection — Kubernetes docs are English and the vocabulary is technical,
  so raw term matching is predictable and explainable.
- ``BM25Okapi`` is built **once** over every loaded document; repeated
  queries reuse the in-memory index.  Version filtering is a post-score
  mask over the per-document version array — other versions are never
  returned, though their scores are computed (cheap at ~10k docs).
- Only documents sharing at least one query token are candidates, so a
  query that shares no terms yields an empty list rather than misleading
  results.  This rule is needed because a BM25 score's sign/magnitude is
  not a match signal: ``BM25Okapi`` floors *negative* idf values at
  ``epsilon * average_idf``, but a term's idf can still be exactly zero
  (e.g. a term in half the corpus), letting a genuine match score 0.0.

CLI usage
---------
::

    python -m all_in_one.retrieval.bm25_retriever --query "How do I configure a NodePort service?" --version v1.29 --top-k 5
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from rank_bm25 import BM25Okapi

from all_in_one.indexing.chunks import ChunkValidationError, iter_chunk_records
from all_in_one.ingestion.version_map import validate_version_label

log = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
_DEFAULT_INPUT_ROOT = Path("data") / "processed" / "kubernetes"

# Payload fields surfaced on each result — the same citation-relevant
# subset the dense retriever returns.  Every field is required.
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

# Identity/citation fields that must be non-empty (title, section_path,
# heading_path and anchor legitimately appear as "" in the real corpus).
_NONEMPTY_FIELDS = (
    "chunk_id",
    "version",
    "source_rel_path",
    "url",
    "citation_url",
    "content_type",
    "text",
)

_URL_FIELDS = ("url", "citation_url")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase *text* and split it into ``[a-z0-9]+`` tokens.

    Deterministic and dependency-free: punctuation and underscores are
    separators, so ``kube-apiserver`` becomes ``kube`` + ``apiserver``.
    """
    return _TOKEN_RE.findall(text.lower())


def _is_valid_url(value: str) -> bool:
    """Return True for absolute http(s) URLs with a non-empty hostname."""
    try:
        parts = urlsplit(value)
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


class BM25RetrievalError(RuntimeError):
    """Raised when a BM25 retrieval query cannot be executed safely."""


@dataclass(frozen=True)
class BM25RetrievalResult:
    """One chunk returned by BM25 keyword retrieval."""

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


def _validate_top_k(top_k: int) -> None:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive int, got {top_k!r}")


def _validate_query(query: str) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")


def _result_from_record(record: dict[str, Any], score: float) -> BM25RetrievalResult:
    """Map a validated chunk record to a result.

    The chunk schema guarantees presence and string types; this adds the
    same provenance checks the dense retriever applies — missing/empty
    identity or citation fields and malformed URLs raise
    :class:`BM25RetrievalError` rather than silently degrading.
    """
    missing = [f for f in _RESULT_FIELDS if f not in record]
    empty = [
        f
        for f in _NONEMPTY_FIELDS
        if f in record and isinstance(record[f], str) and not record[f]
    ]
    bad_urls = [
        f
        for f in _URL_FIELDS
        if f in record
        and isinstance(record[f], str)
        and record[f]
        and not _is_valid_url(record[f])
    ]
    if missing or empty or bad_urls:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if empty:
            details.append(f"empty fields: {', '.join(empty)}")
        if bad_urls:
            details.append(f"invalid URL fields: {', '.join(bad_urls)}")
        raise BM25RetrievalError(
            f"chunk {record.get('chunk_id')!r} has invalid citation metadata "
            f"({'; '.join(details)})"
        )
    return BM25RetrievalResult(
        chunk_id=record["chunk_id"],
        text=record["text"],
        score=float(score),
        version=record["version"],
        title=record["title"],
        source_rel_path=record["source_rel_path"],
        url=record["url"],
        citation_url=record["citation_url"],
        section_path=record["section_path"],
        heading_path=record["heading_path"],
        anchor=record["anchor"],
        content_type=record["content_type"],
    )


class BM25Retriever:
    """BM25 keyword retriever over processed chunk JSONL files.

    Parameters
    ----------
    input_root:
        Root containing ``{version}/chunks.jsonl`` directories
        (default ``data/processed/kubernetes``).
    versions:
        Version labels to load into the corpus.  ``None`` discovers every
        immediate subdirectory of *input_root* that contains a
        ``chunks.jsonl``.  Each label is validated with the shared strict
        ``vMAJOR.MINOR`` check.

    The index is built once at construction and reused for every
    :meth:`search` call.
    """

    def __init__(
        self,
        input_root: str | Path = _DEFAULT_INPUT_ROOT,
        *,
        versions: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        root = Path(input_root)
        if versions is None:
            if not root.is_dir():
                raise BM25RetrievalError(
                    f"input root not found: {root}"
                )
            versions = sorted(
                p.name
                for p in root.iterdir()
                if p.is_dir() and (p / "chunks.jsonl").is_file()
            )
        self._versions = tuple(validate_version_label(v) for v in versions)

        records: list[dict[str, Any]] = []
        tokenized: list[list[str]] = []
        for version in self._versions:
            path = root / version / "chunks.jsonl"
            for record in iter_chunk_records(path):
                if record["version"] != version:
                    raise BM25RetrievalError(
                        f"{path}: chunk {record['chunk_id']!r} has version "
                        f"{record['version']!r}, expected {version!r}"
                    )
                records.append(record)
                tokenized.append(tokenize(record["text"]))

        if not records:
            raise BM25RetrievalError(
                f"no chunks found under {root} for versions "
                f"{', '.join(self._versions) or '(none)'}; corpus is empty"
            )
        if not any(tokenized):
            # Every document tokenized to [] — avgdl would be 0.0 and
            # BM25Okapi._calc_idf would divide by len(idf)==0.  Fail
            # clearly instead of constructing a broken index.
            raise BM25RetrievalError(
                f"corpus under {root} has no searchable terms; every "
                "document tokenized to an empty list"
            )

        self._records = records
        self._doc_versions = [r["version"] for r in records]
        self._doc_token_sets = [set(tokens) for tokens in tokenized]
        self._version_mask = {
            v: np.fromiter(
                (dv == v for dv in self._doc_versions),
                dtype=bool,
                count=len(self._doc_versions),
            )
            for v in set(self._doc_versions)
        }
        self._bm25 = BM25Okapi(tokenized)
        log.info(
            "BM25 index built: %d chunks across versions %s",
            len(records),
            ", ".join(self._versions),
        )

    @property
    def versions(self) -> tuple[str, ...]:
        """Version labels loaded into the corpus."""
        return self._versions

    @property
    def num_chunks(self) -> int:
        """Total number of chunks in the corpus."""
        return len(self._records)

    def search(
        self,
        query: str,
        *,
        version: str | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[BM25RetrievalResult]:
        """Return up to ``top_k`` chunks ranked by BM25 score.

        A chunk is a candidate only when it shares at least one query
        token; candidates are ordered by descending BM25 score.  A query
        sharing no terms with the corpus yields an empty list.

        Raises:
            ValueError: on empty query, invalid version label, or invalid
                ``top_k``.
            BM25RetrievalError: when the query tokenizes to nothing.
        """
        _validate_query(query)
        if version is not None:
            validate_version_label(version)
        _validate_top_k(top_k)

        query_tokens = tokenize(query)
        if not query_tokens:
            raise BM25RetrievalError(
                "query contains no searchable terms (letters or digits)"
            )
        query_token_set = frozenset(query_tokens)

        scores = np.asarray(self._bm25.get_scores(query_tokens), dtype=float)
        candidates = np.fromiter(
            (
                not doc_set.isdisjoint(query_token_set)
                for doc_set in self._doc_token_sets
            ),
            dtype=bool,
            count=len(self._doc_token_sets),
        )
        if version is not None:
            mask = self._version_mask.get(version)
            if mask is None:
                return []
            candidates &= mask

        masked = np.where(candidates, scores, -np.inf)
        order = np.argsort(-masked, kind="stable")
        results: list[BM25RetrievalResult] = []
        for idx in order:
            if len(results) >= top_k:
                break
            if not candidates[int(idx)]:
                continue
            results.append(
                _result_from_record(self._records[int(idx)], float(masked[idx]))
            )
        return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m all_in_one.retrieval.bm25_retriever",
        description=(
            "Run a BM25 keyword query against the processed chunk JSONL "
            "corpus."
        ),
    )
    p.add_argument("--query", required=True, help="Search query")
    p.add_argument(
        "--version",
        default=None,
        metavar="VERSION",
        help="Optional version filter for results, e.g. v1.29",
    )
    p.add_argument(
        "--versions",
        nargs="+",
        default=None,
        metavar="VERSION",
        help="Corpus versions to load (default: all found under --input-root)",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"Number of results (default: {DEFAULT_TOP_K})",
    )
    p.add_argument(
        "--input-root",
        type=Path,
        default=_DEFAULT_INPUT_ROOT,
        metavar="DIR",
        help=f"Processed chunks root (default: {_DEFAULT_INPUT_ROOT})",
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

    Returns ``0`` on success, ``1`` on any failure.
    """
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        retriever = BM25Retriever(
            input_root=args.input_root, versions=args.versions
        )
        results = retriever.search(
            args.query, version=args.version, top_k=args.top_k
        )
        for result in results:
            print(result.summary())
        if not results:
            print("no results")
        return 0
    except (ValueError, BM25RetrievalError, FileNotFoundError, ChunkValidationError) as exc:
        log.error("BM25 retrieval failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
