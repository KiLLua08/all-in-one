"""Kubernetes documentation downloader.

Retrieves Markdown files from the official kubernetes/website repository for
one or more documentation versions and writes them to a local directory tree
under ``data/raw/kubernetes/{version}/``.

Architecture
------------
Instead of cloning the entire repository (which exceeds 1 GB), the downloader
uses two GitHub API endpoints:

1. **Contents API** – ``GET /repos/kubernetes/website/contents/content/en/docs?ref={branch}``
   Returns the top-level directory listing and, crucially, the **Git tree SHA**
   for ``content/en/docs/``.

2. **Git Trees API** – ``GET /repos/kubernetes/website/git/trees/{sha}?recursive=1``
   Returns the complete recursive file listing for that subtree in a single
   request.  For the ``content/en/docs/`` tree this response is never truncated
   (verified on ``dev-1.29`` and ``dev-1.30``).

3. **Raw content** – ``https://raw.githubusercontent.com/kubernetes/website/{branch}/content/en/docs/{path}``
   Each ``.md`` file is fetched individually.  Only Markdown files are
   downloaded; images and other binary assets are skipped.

This approach is network-efficient (one tree request + N file requests),
requires no Git tooling, and works identically on Windows and Linux.

Version mapping
---------------
See :mod:`all_in_one.ingestion.version_map` for the verified branch mapping.
Kubernetes release tags (``v1.29.0``, etc.) are **not** used because they
correspond to website deployments rather than documentation content snapshots.

CLI usage
---------
::

    # Download v1.29 and v1.30 into the default data directory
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

# Respect GitHub's recommendation of a User-Agent header.
_HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "all-in-one-k8s-downloader/1.0",
}

_DEFAULT_OUTPUT = Path("data") / "raw" / "kubernetes"

# Retry configuration for transient network errors.
_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 2.0  # seconds; delay = base ** attempt

log = logging.getLogger(__name__)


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

    Args:
        url: The URL to fetch.
        max_retries: Maximum number of retry attempts (not counting the first
            attempt).
        backoff_base: Base for exponential back-off: ``backoff_base ** attempt``
            seconds between retries.
        timeout: Socket timeout in seconds.

    Returns:
        The raw response body.

    Raises:
        URLError: If all attempts fail with a network-level error.
        HTTPError: If the server returns a non-retryable HTTP error (4xx other
            than 429 / 503).
    """
    req = Request(url, headers=_HEADERS)
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except HTTPError as exc:
            # 429 Too Many Requests and 503 Service Unavailable are transient.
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
    # Should not be reached, but satisfies type checkers.
    raise last_exc or URLError(f"Failed to fetch {url}")  # pragma: no cover


# ---------------------------------------------------------------------------
# GitHub API helpers
# ---------------------------------------------------------------------------


def _get_docs_tree_sha(branch: str) -> str:
    """Return the Git tree SHA for ``content/en/docs/`` on *branch*.

    Args:
        branch: A kubernetes/website branch name, e.g. ``"dev-1.29"``.

    Returns:
        The hex SHA of the ``content/en/docs/`` tree object.

    Raises:
        ValueError: If the ``content/en/docs/`` directory is not found on the
            branch (indicates an unsupported or malformed branch).
    """
    # Traverse the Git tree hierarchy: branch root → content → en → docs.
    # The GitHub Contents API for a directory returns the _listing_ of that
    # directory, not the directory's own tree SHA.  We therefore use the
    # Git Trees API exclusively, walking three levels deep.
    top_url = f"{_GITHUB_API}/repos/{_REPO}/git/trees/{branch}?recursive=0"
    top = _get_json(top_url)
    assert isinstance(top, dict)
    for entry in top.get("tree", []):
        if entry.get("path") == "content":
            content_sha = entry["sha"]
            break
    else:
        raise ValueError(f"'content' directory not found in branch {branch!r}")

    content_tree = _get_json(f"{_GITHUB_API}/repos/{_REPO}/git/trees/{content_sha}?recursive=0")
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
    """Yield relative paths of all Markdown files under the ``content/en/docs/`` tree.

    Uses the GitHub Git Trees API with ``recursive=1`` to retrieve the full
    listing in a single request.

    Args:
        docs_tree_sha: SHA of the ``content/en/docs/`` Git tree object.

    Yields:
        Relative paths such as ``"concepts/architecture/nodes.md"``.
    """
    url = f"{_GITHUB_API}/repos/{_REPO}/git/trees/{docs_tree_sha}?recursive=1"
    log.debug("Fetching recursive tree from %s", url)
    data = _get_json(url)
    assert isinstance(data, dict)
    if data.get("truncated"):
        log.warning(
            "GitHub returned a truncated tree for SHA %s. "
            "Some files may be missing.  Consider fetching sub-trees individually.",
            docs_tree_sha,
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
    """Download a single Markdown file to *dest*.

    Args:
        branch: Source branch name.
        rel_path: Path relative to ``content/en/docs/``.
        dest: Absolute destination file path.
        force: When ``True``, overwrite existing files.

    Returns:
        ``True`` if the file was downloaded, ``False`` if it was skipped
        because it already existed and *force* is ``False``.
    """
    if dest.exists() and not force:
        log.debug("Skipping existing file: %s", dest)
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = _raw_url(branch, rel_path)
    log.debug("Downloading %s -> %s", url, dest)
    content = _get_bytes_with_retry(url)
    dest.write_bytes(content)
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def download_version(
    version: str,
    output_root: Path = _DEFAULT_OUTPUT,
    force: bool = False,
) -> tuple[int, int]:
    """Download all Markdown documentation for *version*.

    Files are written to ``{output_root}/{version}/`` preserving the directory
    structure relative to ``content/en/docs/``.

    Args:
        version: Kubernetes documentation version label, e.g. ``"v1.29"``.
            Must be a key in :data:`~all_in_one.ingestion.version_map.VERSION_BRANCH_MAP`.
        output_root: Root directory under which versioned subdirectories are
            created.  Defaults to ``data/raw/kubernetes``.
        force: When ``True``, redownload files that already exist locally.

    Returns:
        A ``(downloaded, skipped)`` tuple with the counts of files that were
        fetched vs. already present.

    Raises:
        ValueError: If *version* is not supported or the branch is malformed.
        URLError / HTTPError: On unrecoverable network failures.
    """
    branch = resolve_branch(version)
    version_dir = output_root / version
    version_dir.mkdir(parents=True, exist_ok=True)

    log.info("Resolving content/en/docs/ tree SHA for %s (branch %s)…", version, branch)
    docs_tree_sha = _get_docs_tree_sha(branch)
    log.info("Tree SHA: %s", docs_tree_sha)

    md_paths = list(_list_markdown_files(docs_tree_sha))
    total = len(md_paths)
    log.info("Found %d Markdown files in content/en/docs/ for %s", total, version)

    downloaded = 0
    skipped = 0
    for i, rel_path in enumerate(md_paths, 1):
        dest = version_dir / rel_path
        try:
            fetched = _download_file(branch, rel_path, dest, force=force)
        except (HTTPError, URLError) as exc:
            log.error("Failed to download %s: %s", rel_path, exc)
            continue
        if fetched:
            downloaded += 1
            if downloaded % 50 == 0 or i == total:
                log.info("  Progress: %d/%d files downloaded (%d skipped)", downloaded, total, skipped)
        else:
            skipped += 1

    log.info(
        "Version %s complete: %d downloaded, %d skipped, %d total",
        version,
        downloaded,
        skipped,
        total,
    )
    return downloaded, skipped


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

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code: ``0`` on success, ``1`` if any version failed.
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
            downloaded, skipped = download_version(
                version,
                output_root=args.output,
                force=args.force,
            )
            print(f"[{version}] {downloaded} downloaded, {skipped} skipped.")
        except ValueError as exc:
            log.error("%s", exc)
            any_failure = True
        except (HTTPError, URLError) as exc:
            log.error("Network failure for version %s: %s", version, exc)
            any_failure = True

    return 1 if any_failure else 0


if __name__ == "__main__":
    sys.exit(main())
