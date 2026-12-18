"""Versioned document processing and chunking for Kubernetes documentation.

Pipeline
--------
For each requested version the processor:

1. Walks ``{input_root}/{version}/`` for ``*.md`` files in sorted order so the
   output is deterministic.
2. Applies the explicit exclusion rules in :func:`is_excluded`.
3. Validates that the version encoded in each file's path agrees with the
   requested version — mismatches raise :exc:`ValueError` and are never
   silently reassigned.
4. Parses each document with :func:`parse_markdown_file` and chunks it with
   :func:`chunk_document`.
5. Writes ``{output_root}/{version}/chunks.jsonl`` (one JSON object per line,
   keys sorted) and ``{output_root}/{version}/manifest.json``.

Exclusions
----------
The rules are deliberately narrow and documented:

- ``test.md`` — the upstream smoke-test page, excluded only at the dataset
  root (exact relative path ``test.md``).
- ``contribute/`` — documentation-contribution guides, not user docs.
- ``doc-contributor-tools/`` — contributor tooling docs.
- ``home/`` — the website home page content.

Everything else — including the entire ``reference/`` tree (generated
feature-gate tables, kubectl command reference, API reference) — is kept.

Version isolation
-----------------
The requested version comes only from ``--versions``; it is never defaulted.
For every file the processor decomposes the path with ``_decompose_path`` and
requires the embedded version (e.g. ``v1.29`` in
``data/raw/kubernetes/v1.29/…``) to equal the requested version.  The parsed
document's ``version`` is checked again after parsing.

DVC provenance
--------------
When ``{input_root}.dvc`` exists (e.g. ``data/raw/kubernetes.dvc``), its
``.dir`` md5 is copied into the manifest as ``dvc_dir_md5``.  The field is
``null`` when no sidecar file is present.

CLI usage
---------
::

    python -m all_in_one.ingestion.processor --versions v1.29 v1.30
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from all_in_one.ingestion.chunker import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    chunk_document,
)
from all_in_one.ingestion.parser import _decompose_path, parse_markdown_file

_DEFAULT_INPUT_ROOT = Path("data") / "raw" / "kubernetes"
_DEFAULT_OUTPUT_ROOT = Path("data") / "processed" / "kubernetes"

# Top-level directories excluded from processing (relative to the version dir).
_EXCLUDED_TOP_LEVEL_DIRS = frozenset({"contribute", "doc-contributor-tools", "home"})
# Exact root-level files excluded from processing.
_EXCLUDED_FILES = frozenset({"test.md"})

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exclusion rules
# ---------------------------------------------------------------------------


def is_excluded(rel_path: str) -> bool:
    """Return ``True`` when *rel_path* matches an exclusion rule.

    *rel_path* is the path of a ``.md`` file relative to the version
    directory, in either POSIX or OS-native form.  Rules:

    - ``test.md`` exactly at the root is excluded.
    - Any file under top-level ``contribute/``, ``doc-contributor-tools/``,
      or ``home/`` is excluded.
    - Everything else (including all of ``reference/``) is kept.
    """
    rel = rel_path.replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not parts:
        return False
    if parts == ["test.md"]:
        return True
    return parts[0] in _EXCLUDED_TOP_LEVEL_DIRS


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class ProcessResult:
    """Outcome of :func:`process_version`."""

    version: str
    raw_document_count: int
    excluded_document_count: int
    processed_document_count: int
    chunk_count: int
    chunks_path: Path
    manifest_path: Path

    def summary(self) -> str:
        """Return a one-line human-readable summary."""
        return (
            f"[{self.version}] processed: {self.processed_document_count} docs "
            f"({self.excluded_document_count} excluded of "
            f"{self.raw_document_count} raw), {self.chunk_count} chunks"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _iter_markdown_files(version_dir: Path) -> list[Path]:
    """Return all ``*.md`` files under *version_dir* in deterministic order."""
    return sorted(
        version_dir.rglob("*.md"),
        key=lambda p: p.relative_to(version_dir).as_posix(),
    )


def _read_dvc_dir_md5(input_root: Path) -> str | None:
    """Read the ``.dir`` md5 from ``{input_root}.dvc`` when present."""
    dvc_file = input_root.parent / f"{input_root.name}.dvc"
    if not dvc_file.is_file():
        return None
    try:
        text = dvc_file.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"md5:\s*([0-9a-fA-F]+\.dir)", text)
    return match.group(1) if match else None


def _validate_doc_version(path: Path, requested_version: str) -> str:
    """Return the effective version for *path*, rejecting mismatches.

    The version embedded in the path (``data/raw/kubernetes/{version}/…``)
    takes precedence; when the path layout carries no version the requested
    version is used.  A path-encoded version that disagrees with
    *requested_version* raises :exc:`ValueError`.
    """
    _rel, path_version = _decompose_path(str(path))
    if path_version is not None and path_version != requested_version:
        raise ValueError(
            f"Version mismatch for {path}: path encodes {path_version!r} "
            f"but requested version is {requested_version!r}"
        )
    return path_version or requested_version


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def process_version(
    version: str,
    *,
    input_root: Path = _DEFAULT_INPUT_ROOT,
    output_root: Path = _DEFAULT_OUTPUT_ROOT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> ProcessResult:
    """Process all Markdown documents for one Kubernetes doc version.

    Args:
        version: Version label such as ``"v1.29"``.  Must match the version
            directory under *input_root* and the version encoded in each
            file's path.
        input_root: Root containing ``{version}/`` directories of raw ``.md``
            files (default ``data/raw/kubernetes``).
        output_root: Root for processed output; files are written to
            ``{output_root}/{version}/`` (default ``data/processed/kubernetes``).
        chunk_size: Target chunk size in characters.
        overlap: Target overlap in characters.

    Returns:
        A :class:`ProcessResult` with counts and output paths.

    Raises:
        FileNotFoundError: If ``{input_root}/{version}`` does not exist.
        ValueError: On version mismatch or invalid chunking parameters.
        OSError: On unreadable files (e.g. invalid UTF-8).
    """
    version_dir = input_root / version
    if not version_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {version_dir}")

    files = _iter_markdown_files(version_dir)
    raw_count = len(files)
    excluded_count = 0
    processed_count = 0
    all_chunks = []

    for path in files:
        rel = path.relative_to(version_dir).as_posix()
        if is_excluded(rel):
            excluded_count += 1
            continue

        effective_version = _validate_doc_version(path, version)
        doc = parse_markdown_file(str(path), effective_version)
        if doc.version != version:
            raise ValueError(
                f"Parsed document version {doc.version!r} for {path} "
                f"does not match requested version {version!r}"
            )
        all_chunks.extend(
            chunk_document(doc, chunk_size=chunk_size, overlap=overlap)
        )
        processed_count += 1

    out_dir = output_root / version
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = out_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8", newline="\n") as fh:
        for chunk in all_chunks:
            fh.write(
                json.dumps(chunk.to_dict(), sort_keys=True, ensure_ascii=False)
                + "\n"
            )

    manifest = {
        "version": version,
        "raw_document_count": raw_count,
        "excluded_document_count": excluded_count,
        "processed_document_count": processed_count,
        "chunk_count": len(all_chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "dvc_dir_md5": _read_dvc_dir_md5(input_root),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    log.info(
        "[%s] %d docs processed (%d excluded), %d chunks -> %s",
        version,
        processed_count,
        excluded_count,
        len(all_chunks),
        chunks_path,
    )
    return ProcessResult(
        version=version,
        raw_document_count=raw_count,
        excluded_document_count=excluded_count,
        processed_document_count=processed_count,
        chunk_count=len(all_chunks),
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m all_in_one.ingestion.processor",
        description=(
            "Chunk parsed Kubernetes documentation into versioned JSONL "
            "output under data/processed/kubernetes/{version}/."
        ),
    )
    p.add_argument(
        "--versions",
        nargs="+",
        required=True,
        metavar="VERSION",
        help="One or more version labels to process, e.g. v1.29 v1.30",
    )
    p.add_argument(
        "--input-root",
        type=Path,
        default=_DEFAULT_INPUT_ROOT,
        metavar="DIR",
        help=f"Raw docs root (default: {_DEFAULT_INPUT_ROOT})",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        metavar="DIR",
        help=f"Processed output root (default: {_DEFAULT_OUTPUT_ROOT})",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        metavar="N",
        help=f"Target chunk size in characters (default: {DEFAULT_CHUNK_SIZE})",
    )
    p.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        metavar="N",
        help=f"Chunk overlap in characters (default: {DEFAULT_OVERLAP})",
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

    Returns ``0`` when every requested version processed successfully, ``1``
    otherwise.
    """
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    any_failure = False
    for version in args.versions:
        try:
            result = process_version(
                version,
                input_root=args.input_root,
                output_root=args.output_root,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
            )
            print(result.summary())
        except Exception as exc:  # noqa: BLE001 - report and continue per version
            log.error("%s", exc)
            any_failure = True

    return 1 if any_failure else 0


if __name__ == "__main__":
    sys.exit(main())
