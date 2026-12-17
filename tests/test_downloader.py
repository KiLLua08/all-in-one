"""Tests for all_in_one.ingestion.downloader and version_map.

All network calls are intercepted with unittest.mock.patch so the test suite
runs offline and completes in milliseconds.

Coverage targets
----------------
version_map
  - resolve_branch returns the correct branch for a known version
  - resolve_branch raises ValueError for an unknown version
  - SUPPORTED_VERSIONS contains the expected labels

DownloadResult
  - complete is True when failed == 0
  - complete is False when failed > 0
  - record_failure increments counter and appends path/reason
  - summary() reflects correct status and counts

downloader._get_docs_tree_sha
  - happy path: traverses top → content → en → docs
  - raises ValueError when 'content' is absent from the top-level tree
  - raises ValueError when 'content/en/docs' is absent

downloader._list_markdown_files
  - yields only .md files
  - raises ValueError (not just warns) when the tree is truncated

downloader._raw_url
  - produces the expected raw.githubusercontent.com URL

downloader._download_file
  - downloads and writes the file when it does not exist
  - skips existing file when force=False
  - overwrites existing file when force=True
  - uses a .tmp file for atomic write; .tmp is removed on failure
  - propagates HTTPError after retries

downloader._get_bytes_with_retry
  - retries on HTTP 503, then succeeds
  - retries on URLError, then succeeds
  - raises after max retries exhausted
  - 404 raises immediately without retry

downloader.download_version
  - returns DownloadResult, not a plain tuple
  - creates the correct version directory
  - writes each Markdown file at the expected path
  - preserves nested directory structure
  - skips existing files (force=False) → result.skipped incremented
  - force=True redownloads existing files
  - failed file is recorded in result.failed_paths
  - failed download does not set result.complete
  - result.complete is True when all files succeed
  - partial failure: some downloaded, some failed
  - raises ValueError for an unknown version
  - raises ValueError for a truncated tree response

downloader.main (CLI)
  - --versions parses correctly
  - --output sets the output directory
  - --force is forwarded
  - returns 0 when every version is complete
  - returns 1 on ValueError (bad version)
  - returns 1 on network failure during tree resolution
  - returns 1 when any version has failed files (incomplete result)
  - returns 1 when one version fails and another succeeds (partial)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from all_in_one.ingestion import downloader as dl
from all_in_one.ingestion.downloader import DownloadResult
from all_in_one.ingestion.version_map import (
    SUPPORTED_VERSIONS,
    VERSION_BRANCH_MAP,
    resolve_branch,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_tree_response(entries: list[dict]) -> bytes:
    return json.dumps({"tree": entries, "truncated": False}).encode()


def _make_truncated_tree_response(entries: list[dict]) -> bytes:
    return json.dumps({"tree": entries, "truncated": True}).encode()


def _make_top_tree_response() -> bytes:
    return json.dumps(
        {"tree": [{"path": "content", "type": "tree", "sha": "sha-content"}], "truncated": False}
    ).encode()


def _make_content_tree_response() -> bytes:
    return json.dumps(
        {"tree": [{"path": "en", "type": "tree", "sha": "sha-en"}], "truncated": False}
    ).encode()


def _make_en_tree_response() -> bytes:
    return json.dumps(
        {"tree": [{"path": "docs", "type": "tree", "sha": "sha-docs"}], "truncated": False}
    ).encode()


def _mock_urlopen_response(body: bytes, status: int = 200):
    resp = MagicMock()
    resp.read.return_value = body
    resp.status = status
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


# ---------------------------------------------------------------------------
# version_map
# ---------------------------------------------------------------------------


class TestVersionMap:
    def test_resolve_known_version(self):
        assert resolve_branch("v1.29") == "dev-1.29"

    def test_resolve_all_supported_versions(self):
        for version in SUPPORTED_VERSIONS:
            branch = resolve_branch(version)
            assert branch.startswith("dev-")

    def test_resolve_unknown_version_raises(self):
        with pytest.raises(ValueError, match="Unknown version"):
            resolve_branch("v9.99")

    def test_error_message_lists_supported_versions(self):
        with pytest.raises(ValueError) as exc_info:
            resolve_branch("v9.99")
        msg = str(exc_info.value)
        for v in SUPPORTED_VERSIONS:
            assert v in msg

    def test_supported_versions_non_empty(self):
        assert len(SUPPORTED_VERSIONS) >= 2

    def test_version_branch_map_keys_format(self):
        for key in VERSION_BRANCH_MAP:
            assert key.startswith("v"), f"{key!r} should start with 'v'"

    def test_version_branch_map_values_format(self):
        for value in VERSION_BRANCH_MAP.values():
            assert value.startswith("dev-"), f"{value!r} should start with 'dev-'"

    def test_all_three_verified_versions_present(self):
        for v in ("v1.29", "v1.30", "v1.31"):
            assert v in VERSION_BRANCH_MAP, f"{v} missing from VERSION_BRANCH_MAP"


# ---------------------------------------------------------------------------
# DownloadResult
# ---------------------------------------------------------------------------


class TestDownloadResult:
    def test_complete_when_no_failures(self):
        r = DownloadResult(version="v1.29", downloaded=5, skipped=2, failed=0)
        assert r.complete is True

    def test_incomplete_when_failures(self):
        r = DownloadResult(version="v1.29", downloaded=5, skipped=0, failed=1)
        assert r.complete is False

    def test_record_failure_increments_counter(self):
        r = DownloadResult(version="v1.29")
        r.record_failure("concepts/pods.md", "HTTP 404")
        assert r.failed == 1

    def test_record_failure_appends_path(self):
        r = DownloadResult(version="v1.29")
        r.record_failure("concepts/pods.md", "HTTP 404")
        assert ("concepts/pods.md", "HTTP 404") in r.failed_paths

    def test_record_multiple_failures(self):
        r = DownloadResult(version="v1.29")
        r.record_failure("a.md", "err1")
        r.record_failure("b.md", "err2")
        assert r.failed == 2
        assert len(r.failed_paths) == 2

    def test_summary_complete(self):
        r = DownloadResult(version="v1.29", downloaded=10, skipped=5, failed=0)
        s = r.summary()
        assert "complete" in s.lower()
        assert "v1.29" in s

    def test_summary_incomplete(self):
        r = DownloadResult(version="v1.29", downloaded=8, skipped=0, failed=2)
        s = r.summary()
        assert "incomplete" in s.upper() or "INCOMPLETE" in s
        assert "2" in s


# ---------------------------------------------------------------------------
# _get_docs_tree_sha
# ---------------------------------------------------------------------------


class TestGetDocsTreeSha:
    def _make_side_effects(self) -> list:
        return [
            _mock_urlopen_response(_make_top_tree_response()),
            _mock_urlopen_response(_make_content_tree_response()),
            _mock_urlopen_response(_make_en_tree_response()),
        ]

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_happy_path_returns_docs_sha(self, mock_urlopen):
        mock_urlopen.side_effect = self._make_side_effects()
        sha = dl._get_docs_tree_sha("dev-1.29")
        assert sha == "sha-docs"

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_missing_content_dir_raises(self, mock_urlopen):
        empty_top = json.dumps({"tree": [], "truncated": False}).encode()
        mock_urlopen.return_value = _mock_urlopen_response(empty_top)
        with pytest.raises(ValueError, match="'content' directory not found"):
            dl._get_docs_tree_sha("dev-1.29")

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_missing_docs_dir_raises(self, mock_urlopen):
        no_docs_en = json.dumps(
            {"tree": [{"path": "other", "type": "tree", "sha": "sha-x"}], "truncated": False}
        ).encode()
        mock_urlopen.side_effect = [
            _mock_urlopen_response(_make_top_tree_response()),
            _mock_urlopen_response(_make_content_tree_response()),
            _mock_urlopen_response(no_docs_en),
        ]
        with pytest.raises(ValueError, match="'content/en/docs' directory not found"):
            dl._get_docs_tree_sha("dev-1.29")


# ---------------------------------------------------------------------------
# _list_markdown_files
# ---------------------------------------------------------------------------


class TestListMarkdownFiles:
    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_yields_only_md_files(self, mock_urlopen):
        tree_entries = [
            {"path": "concepts/pods.md", "type": "blob", "sha": "aaa"},
            {"path": "concepts/services.md", "type": "blob", "sha": "bbb"},
            {"path": "concepts/image.png", "type": "blob", "sha": "ccc"},
            {"path": "concepts", "type": "tree", "sha": "ddd"},
        ]
        mock_urlopen.return_value = _mock_urlopen_response(_make_tree_response(tree_entries))
        result = list(dl._list_markdown_files("sha-docs"))
        assert result == ["concepts/pods.md", "concepts/services.md"]

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_empty_tree_yields_nothing(self, mock_urlopen):
        mock_urlopen.return_value = _mock_urlopen_response(_make_tree_response([]))
        result = list(dl._list_markdown_files("sha-docs"))
        assert result == []

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_truncated_tree_raises_value_error(self, mock_urlopen):
        """A truncated response must raise, not silently accept an incomplete list."""
        tree_entries = [{"path": "concepts/pods.md", "type": "blob", "sha": "aaa"}]
        mock_urlopen.return_value = _mock_urlopen_response(
            _make_truncated_tree_response(tree_entries)
        )
        with pytest.raises(ValueError, match="truncated"):
            list(dl._list_markdown_files("sha-docs"))

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_truncated_error_message_is_actionable(self, mock_urlopen):
        """The error message should guide the user toward a resolution."""
        mock_urlopen.return_value = _mock_urlopen_response(
            _make_truncated_tree_response([])
        )
        with pytest.raises(ValueError) as exc_info:
            list(dl._list_markdown_files("sha-docs"))
        msg = str(exc_info.value)
        assert "truncated" in msg.lower()
        # Should mention the SHA so the user knows which tree failed.
        assert "sha-docs" in msg


# ---------------------------------------------------------------------------
# _raw_url
# ---------------------------------------------------------------------------


class TestRawUrl:
    def test_url_format(self):
        url = dl._raw_url("dev-1.29", "concepts/pods.md")
        assert url == (
            "https://raw.githubusercontent.com/kubernetes/website"
            "/dev-1.29/content/en/docs/concepts/pods.md"
        )

    def test_nested_path(self):
        url = dl._raw_url("dev-1.30", "concepts/architecture/nodes.md")
        assert "concepts/architecture/nodes.md" in url
        assert url.startswith("https://raw.githubusercontent.com")


# ---------------------------------------------------------------------------
# _download_file
# ---------------------------------------------------------------------------


class TestDownloadFile:
    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_downloads_new_file(self, mock_urlopen, tmp_path):
        mock_urlopen.return_value = _mock_urlopen_response(b"# Pods\ncontent")
        dest = tmp_path / "concepts" / "pods.md"
        result = dl._download_file("dev-1.29", "concepts/pods.md", dest, force=False)
        assert result is True
        assert dest.exists()
        assert dest.read_bytes() == b"# Pods\ncontent"

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_skips_existing_file_when_no_force(self, mock_urlopen, tmp_path):
        dest = tmp_path / "pods.md"
        dest.write_bytes(b"existing")
        result = dl._download_file("dev-1.29", "pods.md", dest, force=False)
        assert result is False
        mock_urlopen.assert_not_called()
        assert dest.read_bytes() == b"existing"

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_overwrites_existing_file_when_force(self, mock_urlopen, tmp_path):
        dest = tmp_path / "pods.md"
        dest.write_bytes(b"old content")
        mock_urlopen.return_value = _mock_urlopen_response(b"new content")
        result = dl._download_file("dev-1.29", "pods.md", dest, force=True)
        assert result is True
        assert dest.read_bytes() == b"new content"

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_creates_parent_directories(self, mock_urlopen, tmp_path):
        mock_urlopen.return_value = _mock_urlopen_response(b"content")
        dest = tmp_path / "a" / "b" / "c" / "file.md"
        dl._download_file("dev-1.29", "a/b/c/file.md", dest, force=False)
        assert dest.exists()

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_non_retryable_http_error_propagates(self, mock_urlopen, tmp_path):
        mock_urlopen.side_effect = HTTPError(
            url="http://x", code=404, msg="Not Found", hdrs=None, fp=None
        )
        dest = tmp_path / "missing.md"
        with pytest.raises(HTTPError):
            dl._download_file("dev-1.29", "missing.md", dest, force=False)

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_tmp_file_removed_on_failure(self, mock_urlopen, tmp_path):
        """If the download raises, the .tmp sibling must not remain on disk."""
        mock_urlopen.side_effect = URLError("network gone")
        dest = tmp_path / "pods.md"
        with pytest.raises(URLError):
            dl._download_file("dev-1.29", "pods.md", dest, force=False)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        assert not tmp.exists()

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_existing_file_untouched_when_download_fails(self, mock_urlopen, tmp_path):
        """A cached file must survive a failed force-redownload attempt."""
        dest = tmp_path / "pods.md"
        dest.write_bytes(b"good cached content")
        mock_urlopen.side_effect = URLError("network gone")
        with pytest.raises(URLError):
            dl._download_file("dev-1.29", "pods.md", dest, force=True)
        # The original file must be intact.
        assert dest.read_bytes() == b"good cached content"


# ---------------------------------------------------------------------------
# _get_bytes_with_retry
# ---------------------------------------------------------------------------


class TestGetBytesWithRetry:
    @patch("all_in_one.ingestion.downloader.urlopen")
    @patch("all_in_one.ingestion.downloader.time.sleep")
    def test_retries_on_503_then_succeeds(self, mock_sleep, mock_urlopen):
        err = HTTPError(url="http://x", code=503, msg="Unavailable", hdrs=None, fp=None)
        ok = _mock_urlopen_response(b"data")
        mock_urlopen.side_effect = [err, ok]
        result = dl._get_bytes_with_retry("http://x", max_retries=2, backoff_base=1.0)
        assert result == b"data"
        mock_sleep.assert_called_once()

    @patch("all_in_one.ingestion.downloader.urlopen")
    @patch("all_in_one.ingestion.downloader.time.sleep")
    def test_retries_on_url_error_then_succeeds(self, mock_sleep, mock_urlopen):
        err = URLError("connection refused")
        ok = _mock_urlopen_response(b"ok")
        mock_urlopen.side_effect = [err, ok]
        result = dl._get_bytes_with_retry("http://x", max_retries=2, backoff_base=1.0)
        assert result == b"ok"
        assert mock_sleep.call_count == 1

    @patch("all_in_one.ingestion.downloader.urlopen")
    @patch("all_in_one.ingestion.downloader.time.sleep")
    def test_raises_after_max_retries_exhausted(self, mock_sleep, mock_urlopen):
        err = URLError("persistent error")
        mock_urlopen.side_effect = [err, err, err]
        with pytest.raises(URLError):
            dl._get_bytes_with_retry("http://x", max_retries=2, backoff_base=1.0)
        assert mock_sleep.call_count == 2

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_non_retryable_404_raises_immediately(self, mock_urlopen):
        err = HTTPError(url="http://x", code=404, msg="Not Found", hdrs=None, fp=None)
        mock_urlopen.side_effect = [err]
        with pytest.raises(HTTPError) as exc_info:
            dl._get_bytes_with_retry("http://x", max_retries=3, backoff_base=1.0)
        assert exc_info.value.code == 404


# ---------------------------------------------------------------------------
# download_version
# ---------------------------------------------------------------------------


class TestDownloadVersion:
    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", return_value=True)
    def test_returns_download_result(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert isinstance(result, DownloadResult)

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", return_value=True)
    def test_creates_version_directory(self, mock_dl, mock_list, mock_sha, tmp_path):
        dl.download_version("v1.29", output_root=tmp_path)
        assert (tmp_path / "v1.29").is_dir()

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", return_value=True)
    def test_download_file_called_with_correct_path(self, mock_dl, mock_list, mock_sha, tmp_path):
        dl.download_version("v1.29", output_root=tmp_path)
        expected_dest = tmp_path / "v1.29" / "concepts" / "pods.md"
        mock_dl.assert_called_once_with("dev-1.29", "concepts/pods.md", expected_dest, force=False)

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl,
        "_list_markdown_files",
        return_value=iter(["concepts/pods.md", "concepts/architecture/nodes.md", "tasks/foo.md"]),
    )
    @patch.object(dl, "_download_file", return_value=True)
    def test_nested_directories_handled(self, mock_dl, mock_list, mock_sha, tmp_path):
        dl.download_version("v1.29", output_root=tmp_path)
        paths_called = [c.args[1] for c in mock_dl.call_args_list]
        assert "concepts/architecture/nodes.md" in paths_called

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", return_value=False)
    def test_skipped_files_counted(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert result.downloaded == 0
        assert result.skipped == 1

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl, "_list_markdown_files", return_value=iter(["concepts/pods.md", "tasks/bar.md"])
    )
    @patch.object(dl, "_download_file", return_value=True)
    def test_downloaded_files_counted(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert result.downloaded == 2
        assert result.skipped == 0

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl, "_list_markdown_files", return_value=iter(["concepts/pods.md", "tasks/bar.md"])
    )
    @patch.object(dl, "_download_file", return_value=True)
    def test_force_flag_forwarded(self, mock_dl, mock_list, mock_sha, tmp_path):
        dl.download_version("v1.29", output_root=tmp_path, force=True)
        for c in mock_dl.call_args_list:
            assert c.kwargs.get("force") is True or c.args[3] is True

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", side_effect=URLError("network error"))
    def test_single_file_failure_recorded(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert result.failed == 1
        assert len(result.failed_paths) == 1
        assert result.failed_paths[0][0] == "concepts/pods.md"

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", side_effect=URLError("network error"))
    def test_single_file_failure_marks_incomplete(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert result.complete is False

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl, "_list_markdown_files", return_value=iter(["concepts/pods.md", "tasks/bar.md"])
    )
    @patch.object(dl, "_download_file", side_effect=[True, URLError("fail")])
    def test_partial_failure_counts_correctly(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert result.downloaded == 1
        assert result.failed == 1
        assert result.complete is False

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl, "_list_markdown_files", return_value=iter(["concepts/pods.md", "tasks/bar.md"])
    )
    @patch.object(dl, "_download_file", return_value=True)
    def test_all_files_complete_marks_complete(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert result.complete is True

    def test_unknown_version_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown version"):
            dl.download_version("v9.99", output_root=tmp_path)

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_download_file", return_value=True)
    def test_truncated_tree_raises_value_error(self, mock_dl, mock_sha, tmp_path):
        """A truncated tree must propagate as ValueError, not produce partial results."""
        with (
            patch.object(dl, "_list_markdown_files", side_effect=ValueError("truncated")),
            pytest.raises(ValueError, match="truncated"),
        ):
            dl.download_version("v1.29", output_root=tmp_path)

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", return_value=True)
    def test_does_not_mix_versions(self, mock_dl, mock_list, mock_sha, tmp_path):
        dl.download_version("v1.29", output_root=tmp_path)
        for c in mock_dl.call_args_list:
            dest: Path = c.args[2]
            assert "v1.29" in dest.parts

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl,
        "_list_markdown_files",
        return_value=iter(["concepts/pods.md"]),
    )
    @patch.object(dl, "_download_file", side_effect=HTTPError(
        url="http://x", code=404, msg="Not Found", hdrs=None, fp=None
    ))
    def test_http_error_reason_recorded(self, mock_dl, mock_list, mock_sha, tmp_path):
        result = dl.download_version("v1.29", output_root=tmp_path)
        assert result.failed == 1
        _path, reason = result.failed_paths[0]
        assert "404" in reason


# ---------------------------------------------------------------------------
# Integration: parser compatibility
# ---------------------------------------------------------------------------


class TestParserIntegration:
    """Confirm that a file written by the downloader can be parsed by parser.py."""

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl,
        "_list_markdown_files",
        return_value=iter(["concepts/workloads/pods.md"]),
    )
    def test_downloaded_file_parseable(self, mock_list, mock_sha, tmp_path):
        from all_in_one.ingestion.parser import parse_markdown_file

        md_content = (
            b"---\ntitle: Pods\nweight: 10\n---\n"
            b"A *Pod* is the smallest deployable unit.\n"
            b"See [Services](/docs/concepts/services.md).\n"
        )

        dest = tmp_path / "v1.29" / "concepts" / "workloads" / "pods.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(md_content)

        doc = parse_markdown_file(str(dest), "v1.29")
        assert doc.version == "v1.29"
        assert doc.title == "Pods"
        assert "kubernetes.io" in doc.body
        assert ".md" not in doc.body
        assert doc.front_matter["weight"] == 10

    def test_downloaded_file_url_correct(self, tmp_path):
        """URL from a downloaded-layout path must match the source-layout URL."""
        from all_in_one.ingestion.parser import parse_markdown_file

        md_content = b"---\ntitle: Nodes\n---\nContent."

        # Simulate the path the downloader actually writes.
        dest = tmp_path / "data" / "raw" / "kubernetes" / "v1.29" / "concepts" / "architecture" / "nodes.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(md_content)

        doc = parse_markdown_file(str(dest), "v1.29")
        assert doc.url == "https://kubernetes.io/docs/concepts/architecture/nodes"
        assert "data" not in doc.url
        assert "v1.29" not in doc.url

    def test_downloaded_file_section_path_correct(self, tmp_path):
        """Section breadcrumb must not include data/raw/kubernetes or version."""
        from all_in_one.ingestion.parser import parse_markdown_file

        md_content = b"---\ntitle: Nodes\n---\nContent."
        dest = tmp_path / "data" / "raw" / "kubernetes" / "v1.30" / "concepts" / "architecture" / "nodes.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(md_content)

        doc = parse_markdown_file(str(dest), "v1.30")
        assert "Concepts" in doc.section_path
        assert "Nodes" in doc.section_path
        assert "data" not in doc.section_path.lower()
        assert "v1.30" not in doc.section_path


# ---------------------------------------------------------------------------
# CLI – main()
# ---------------------------------------------------------------------------


class TestCLI:
    def _complete_result(self, version: str = "v1.29") -> DownloadResult:
        return DownloadResult(version=version, downloaded=10, skipped=2, failed=0)

    def _incomplete_result(self, version: str = "v1.29") -> DownloadResult:
        r = DownloadResult(version=version, downloaded=8, skipped=0, failed=2)
        r.record_failure("concepts/pods.md", "HTTP 404")
        r.record_failure("tasks/run.md", "URLError")
        return r

    @patch.object(dl, "download_version")
    def test_single_version_success(self, mock_dv, tmp_path, capsys):
        mock_dv.return_value = self._complete_result()
        rc = dl.main(["--versions", "v1.29", "--output", str(tmp_path)])
        assert rc == 0
        mock_dv.assert_called_once_with("v1.29", output_root=tmp_path, force=False)

    @patch.object(dl, "download_version")
    def test_multiple_versions_all_complete(self, mock_dv, tmp_path):
        mock_dv.side_effect = [
            self._complete_result("v1.29"),
            self._complete_result("v1.30"),
        ]
        rc = dl.main(["--versions", "v1.29", "v1.30", "--output", str(tmp_path)])
        assert rc == 0
        assert mock_dv.call_count == 2

    @patch.object(dl, "download_version")
    def test_force_flag_forwarded(self, mock_dv, tmp_path):
        mock_dv.return_value = self._complete_result()
        dl.main(["--versions", "v1.29", "--output", str(tmp_path), "--force"])
        _, kwargs = mock_dv.call_args
        assert kwargs["force"] is True

    @patch.object(dl, "download_version", side_effect=ValueError("Unknown version 'v9.99'"))
    def test_unknown_version_returns_exit_code_1(self, mock_dv, tmp_path):
        rc = dl.main(["--versions", "v9.99", "--output", str(tmp_path)])
        assert rc == 1

    @patch.object(dl, "download_version", side_effect=URLError("network down"))
    def test_network_failure_returns_exit_code_1(self, mock_dv, tmp_path):
        rc = dl.main(["--versions", "v1.29", "--output", str(tmp_path)])
        assert rc == 1

    @patch.object(dl, "download_version")
    def test_incomplete_result_returns_exit_code_1(self, mock_dv, tmp_path):
        """A result with failed files must cause exit code 1."""
        mock_dv.return_value = self._incomplete_result()
        rc = dl.main(["--versions", "v1.29", "--output", str(tmp_path)])
        assert rc == 1

    @patch.object(dl, "download_version")
    def test_partial_failure_returns_exit_code_1(self, mock_dv, tmp_path):
        """One complete version + one incomplete version → exit code 1."""
        mock_dv.side_effect = [
            self._complete_result("v1.29"),
            self._incomplete_result("v1.30"),
        ]
        rc = dl.main(["--versions", "v1.29", "v1.30", "--output", str(tmp_path)])
        assert rc == 1

    @patch.object(dl, "download_version")
    def test_one_bad_version_one_good_returns_exit_code_1(self, mock_dv, tmp_path):
        """ValueError for one version + success for another → exit code 1."""
        mock_dv.side_effect = [ValueError("bad"), self._complete_result("v1.30")]
        rc = dl.main(["--versions", "v9.99", "v1.30", "--output", str(tmp_path)])
        assert rc == 1

    def test_missing_versions_arg_exits(self):
        with pytest.raises(SystemExit) as exc_info:
            dl.main([])
        assert exc_info.value.code != 0

    @patch.object(dl, "download_version")
    def test_summary_printed_to_stdout(self, mock_dv, tmp_path, capsys):
        mock_dv.return_value = self._complete_result()
        dl.main(["--versions", "v1.29", "--output", str(tmp_path)])
        out = capsys.readouterr().out
        assert "v1.29" in out

    @patch.object(dl, "download_version")
    def test_incomplete_summary_printed(self, mock_dv, tmp_path, capsys):
        mock_dv.return_value = self._incomplete_result()
        dl.main(["--versions", "v1.29", "--output", str(tmp_path)])
        out = capsys.readouterr().out
        assert "INCOMPLETE" in out or "incomplete" in out.lower()
