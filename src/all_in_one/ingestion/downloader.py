"""Kubernetes documentation downloader.

Retrieves Markdown files from the official kubernetes/website repository for
one or more documentation versions and writes them to a local directory tree
under ``data/raw/kubernetes/{version}/``.

Architecture
------------
Instead of cloning the entire repository (which exceeds 1 GB), the downloader
uses the GitHub Git Trees API and raw content URLs:

1. **Git Trees API (non-recursive, 3×)** – traverses the branch root tree
   to locate the ``content/en/docs/`` subtree SHA by walking
   ``branch → content → en → docs``.

2. **Git Trees API (recursive, 1×)** – fetches the complete file listing
   for ``content/en/docs/`` in a single request.  If GitHub returns a
   truncated response the download is **aborted** immediately rather than
   silently accepting an incomplete file list.

3. **raw.githubusercontent.com** – each ``.md`` file is downloaded
   individually.  Non-Markdown assets are skipped.

This approach requires no Git tooling and works identically on Windows and
Linux.

Failure handling
----------------
Every file download is attempted independently.  Transient errors (HTTP 429,
503, network timeouts) are retried up to :data:`_MAX_RETRIES` times with
exponential back-off.  Non-retryable errors (e.g. HTTP 404) are recorded as
failures.

:func:`download_version` returns a :class:`DownloadResult` that distinguishes
three outcomes for each file:

- **downloaded** – newly written to disk.
- **skipped** – already present and ``force=False``.
- **failed** – could not be fetched after all retries.

If any file fails the download is marked incomplete; the CLI exits with
code ``1``.  Partial results are still written so that a subsequent run with
``--force=False`` only retries the failed files.

Atomic writes
-------------
Files are written to a ``.tmp`` sibling first and renamed into place only
after a successful download.  This prevents a corrupt half-written file from
being mistaken for a valid cached file on a subsequent run.

Version mapping
---------------
See :mod:`all_in_one.ingestion.version_map` for the verified branch mapping.
Kubernetes release tags (``v1.29.0``, etc.) are **not** used because they
correspond to website build/deployment snapshots rather than documentation
content versions.

CLI usage
---------
::

    # Download v1.29 and v1.30
    python -m all_in_one.ingestion.downloader --versions v1.29 v1.30

    # Specify a custom output root
    python -m all_in_one.ingestion.downloader --versions v1.29 --output data/raw/kubernetes

    # Force redownload even if files already exist
    python -m all_in_one.ingestion.downloader --versions v1.29 --force
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from all_in_one.ingestion.version_map import resolve_branch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GITHUB_API = "https://api.github.com"
_GITHUB_RAW = "https://raw.githubusercontent.com"
_REPO = "kubernetes/website"
_DOCS_PREFIX = "content/en/docs/"

_HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "all-in-one-k8s-downloader/1.0",
}

_DEFAULT_OUTPUT = Path("data") / "raw" / "kubernetes"

_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 2.0  # seconds; delay = base ** attempt

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class DownloadResult:
    """Structured outcome of a :func:`download_version` call.

    Attributes:
        version: The version label that was downloaded (e.g. ``"v1.29"``).
        downloaded: Number of files newly written to disk.
        skipped: Number of files that already existed and were not overwritten.
        failed: Number of files that could not be fetched after all retries.
        failed_paths: Relative paths of every file that failed, paired with a
            short error description.
        complete: ``True`` when ``failed == 0``.  A ``False`` value means the
            local dataset is incomplete and the CLI will return exit code 1.
    """

    version: str
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    failed_paths: list[tuple[str, str]] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """Return ``True`` only when no files failed."""
        return self.failed == 0

    def record_failure(self, rel_path: str, reason: str) -> None:
        """Increment the failure counter and record *rel_path* with *reason*."""
        self.failed += 1
        self.failed_paths.append((rel_path, reason))

    def summary(self) -> str:
        """Return a one-line human-readable summary."""
        status = "complete" if self.complete else "INCOMPLETE"
        return (
            f"[{self.version}] {status}: "
            f"{self.downloaded} downloaded, {self.skipped} skipped, "
            f"{self.failed} failed"
        )


# ---------------------------------------------------------------------------
# Low-level HTTP helpers
# ---------------------------------------------------------------------------


def _get_json(url: str, timeout: int = 30) -> object:
    """Fetch *url* and parse the response body as JSON.

    Args:
        url: The URL to fetch.
        timeout: Socket timeout in seconds.

    Returns:
        The parsed JSON value (usually a ``dict`` or ``list``).

    Raises:
        HTTPError: On a non-2xx HTTP response.
        URLError: On a network-level failure.
        ValueError: If the response body is not valid JSON.
    """
    req = Request(url, headers=_HEADERS)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_bytes_with_retry(
    url: str,
    max_retries: int = _MAX_RETRIES,
    backoff_base: float = _RETRY_BACKOFF_BASE,
    timeout: int = 30,
) -> bytes:
    """Fetch *url* and return the raw response bytes, retrying on transient errors.

    Retryable conditions: HTTP 429 (Too Many Requests), HTTP 503 (Service
    Unavailable), and ``URLError`` (network-level failure).  All other HTTP
    errors are raised immediately without retry.

    Args:
        url: The URL to fetch.
        max_retries: Maximum retry attempts after the first failure.
        backoff_base: Base for exponential back-off delay
            (``backoff_base ** attempt`` seconds).
        timeout: Socket timeout in seconds.

    Returns:
        The raw response body.

    Raises:
        URLError: If all attempts fail with a network-level error.
        HTTPError: On a non-retryable HTTP error or after retries are
            exhausted for a retryable status.
    """
    req = Request(url, headers=_HEADERS)
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except HTTPError as exc:
            if exc.code in {429, 503} and attempt < max_retries:
                delay = backoff_base**attempt
                log.warning("HTTP %d for %s – retrying in %.1fs", exc.code, url, delay)
                time.sleep(delay)
                last_exc = exc
                continue
            raise
        except URLError as exc:
            if attempt < max_retries:
                delay = backoff_base**attempt
                log.warning("Network error for %s – retrying in %.1fs: %s", url, delay, exc)
                time.sleep(delay)
                last_exc = exc
                continue
            raise
    # Unreachable in normal flow; satisfies type checker.
    raise last_exc or URLError(f"Failed to fetch {url}")  # pragma: no cover


# ---------------------------------------------------------------------------
# GitHub API helpers
# ---------------------------------------------------------------------------


def _get_docs_tree_sha(branch: str) -> str:
    """Return the Git tree SHA for ``content/en/docs/`` on *branch*.

    Traverses the branch root tree in three non-recursive steps:
    ``branch-root → content → en → docs``.

    Args:
        branch: A kubernetes/website branch name (e.g. ``"dev-1.29"``).

    Returns:
        The hex SHA of the ``content/en/docs/`` tree object.

    Raises:
        ValueError: If any directory in the path is missing from the branch.
    """
    top_url = f"{_GITHUB_API}/repos/{_REPO}/git/trees/{branch}?recursive=0"
    top = _get_json(top_url)
    assert isinstance(top, dict)
    for entry in top.get("tree", []):
        if entry.get("path") == "content":
            content_sha = entry["sha"]
            break
    else:
        raise ValueError(f"'content' directory not found in branch {branch!r}")

    content_tree = _get_json(
        f"{_GITHUB_API}/repos/{_REPO}/git/trees/{content_sha}?recursive=0"
    )
    assert isinstance(content_tree, dict)
    for entry in content_tree.get("tree", []):
        if entry.get("path") == "en":
            en_sha = entry["sha"]
            break
    else:
        raise ValueError(f"'content/en' directory not found in branch {branch!r}")

    en_tree = _get_json(f"{_GITHUB_API}/repos/{_REPO}/git/trees/{en_sha}?recursive=0")
    assert isinstance(en_tree, dict)
    for entry in en_tree.get("tree", []):
        if entry.get("path") == "docs":
            return entry["sha"]

    raise ValueError(f"'content/en/docs' directory not found in branch {branch!r}")


def _list_markdown_files(docs_tree_sha: str) -> Generator[str, None, None]:
    """Yield relative paths of all Markdown files under ``content/en/docs/``.

    Uses the GitHub Git Trees API with ``recursive=1`` to retrieve the full
    listing in a single request.

    **Truncation is a hard error.** If GitHub returns ``"truncated": true``
    the function raises :exc:`ValueError` immediately.  Silently accepting an
    incomplete file list would mean downloading only part of the documentation
    without any warning to the user.

    Args:
        docs_tree_sha: SHA of the ``content/en/docs/`` Git tree object.

    Yields:
        Relative paths such as ``"concepts/architecture/nodes.md"``.

    Raises:
        ValueError: If the GitHub API returns a truncated tree response.
    """
    url = f"{_GITHUB_API}/repos/{_REPO}/git/trees/{docs_tree_sha}?recursive=1"
    log.debug("Fetching recursive tree from %s", url)
    data = _get_json(url)
    assert isinstance(data, dict)
    if data.get("truncated"):
        raise ValueError(
            f"GitHub returned a truncated tree for SHA {docs_tree_sha!r}. "
            "The documentation file listing is incomplete. "
            "To resolve this, fetch the affected sub-trees individually by "
            "removing the recursive=1 parameter and iterating over directory "
            "entries, or use a Git sparse-checkout instead."
        )
    for entry in data.get("tree", []):
        if entry.get("type") == "blob" and entry.get("path", "").endswith(".md"):
            yield entry["path"]


# ---------------------------------------------------------------------------
# File download
# ---------------------------------------------------------------------------


def _raw_url(branch: str, rel_path: str) -> str:
    """Build the raw.githubusercontent.com URL for a file.

    Args:
        branch: kubernetes/website branch name.
        rel_path: Path relative to ``content/en/docs/``, e.g.
            ``"concepts/architecture/nodes.md"``.

    Returns:
        The full raw content URL.
    """
    return f"{_GITHUB_RAW}/{_REPO}/{branch}/{_DOCS_PREFIX}{rel_path}"


def _download_file(
    branch: str,
    rel_path: str,
    dest: Path,
    force: bool = False,
) -> bool:
    """Download a single Markdown file to *dest* using an atomic write.

    The file is first written to ``{dest}.tmp``; on success it is renamed to
    *dest*.  If the download fails the ``.tmp`` file is removed, leaving any
    previously cached version of *dest* intact.

    Args:
        branch: Source branch name.
        rel_path: Path relative to ``content/en/docs/``.
        dest: Absolute destination file path.
        force: When ``True``, overwrite existing files.

    Returns:
        ``True`` if the file was downloaded, ``False`` if it was skipped
        because it already existed and *force* is ``False``.

    Raises:
        HTTPError: On a non-retryable HTTP error.
        URLError: After all retries are exhausted.
    """
    if dest.exists() and not force:
        log.debug("Skipping existing file: %s", dest)
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = _raw_url(branch, rel_path)
    log.debug("Downloading %s -> %s", url, dest)

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        content = _get_bytes_with_retry(url)
        tmp.write_bytes(content)
        tmp.replace(dest)  # atomic on POSIX; best-effort on Windows
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise

    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def download_version(
    version: str,
    output_root: Path = _DEFAULT_OUTPUT,
    force: bool = False,
) -> DownloadResult:
    """Download all Markdown documentation for *version*.

    Files are written to ``{output_root}/{version}/`` preserving the directory
    structure relative to ``content/en/docs/``.  Failed individual file
    downloads are recorded in the returned :class:`DownloadResult` rather than
    raising an exception so that partial progress is preserved.

    Args:
        version: Kubernetes documentation version label, e.g. ``"v1.29"``.
        output_root: Root directory under which versioned subdirectories are
            created.  Defaults to ``data/raw/kubernetes``.
        force: When ``True``, redownload files that already exist locally.

    Returns:
        A :class:`DownloadResult` with download, skip, and failure counts.
        ``result.complete`` is ``False`` when any file failed; the CLI will
        return exit code ``1`` in that case.

    Raises:
        ValueError: If *version* is not in the version map, or if the GitHub
            API returns a truncated file listing (incomplete tree).
        HTTPError / URLError: On unrecoverable network failures during tree
            resolution (individual file failures are captured in the result).
    """
    result = DownloadResult(version=version)
    branch = resolve_branch(version)
    version_dir = output_root / version
    version_dir.mkdir(parents=True, exist_ok=True)

    log.info("Resolving content/en/docs/ tree SHA for %s (branch %s)…", version, branch)
    docs_tree_sha = _get_docs_tree_sha(branch)
    log.info("Tree SHA: %s", docs_tree_sha)

    # _list_markdown_files raises ValueError on truncated response.
    md_paths = list(_list_markdown_files(docs_tree_sha))
    total = len(md_paths)
    log.info("Found %d Markdown files in content/en/docs/ for %s", total, version)

    for i, rel_path in enumerate(md_paths, 1):
        dest = version_dir / rel_path
        try:
            fetched = _download_file(branch, rel_path, dest, force=force)
        except (HTTPError, URLError) as exc:
            reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else str(exc)
            log.error("Failed to download %s: %s", rel_path, reason)
            result.record_failure(rel_path, reason)
            continue

        if fetched:
            result.downloaded += 1
            if result.downloaded % 50 == 0 or i == total:
                log.info(
                    "  Progress: %d/%d files downloaded (%d skipped, %d failed)",
                    result.downloaded,
                    total,
                    result.skipped,
                    result.failed,
                )
        else:
            result.skipped += 1

    if result.complete:
        log.info(result.summary())
    else:
        log.warning(result.summary())
        for rel_path, reason in result.failed_paths:
            log.warning("  FAILED: %s (%s)", rel_path, reason)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m all_in_one.ingestion.downloader",
        description=(
            "Download Kubernetes documentation Markdown files from "
            "https://github.com/kubernetes/website into data/raw/kubernetes/{version}/."
        ),
    )
    p.add_argument(
        "--versions",
        nargs="+",
        required=True,
        metavar="VERSION",
        help="One or more version labels to download, e.g. v1.29 v1.30",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        metavar="DIR",
        help=f"Root output directory (default: {_DEFAULT_OUTPUT})",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Redownload files that already exist locally.",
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

    Returns exit code ``0`` only when every requested version downloaded
    completely (zero failed files).  Returns ``1`` if any version had failures,
    was not recognised, or encountered a network error that prevented tree
    resolution.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        ``0`` on full success, ``1`` on any failure or incompleteness.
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
            result = download_version(
                version,
                output_root=args.output,
                force=args.force,
            )
            print(result.summary())
            if not result.complete:
                any_failure = True
        except ValueError as exc:
            log.error("%s", exc)
            any_failure = True
        except (HTTPError, URLError) as exc:
            log.error("Network failure for version %s: %s", version, exc)
            any_failure = True

    return 1 if any_failure else 0


if __name__ == "__main__":
    sys.exit(main())
