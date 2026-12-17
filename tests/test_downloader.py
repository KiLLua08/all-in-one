"""Tests for all_in_one.ingestion.downloader and version_map.

All network calls are intercepted with unittest.mock.patch so the test suite
runs offline and completes in milliseconds.

Coverage targets
----------------
version_map
  - resolve_branch returns the correct branch for a known version
  - resolve_branch raises ValueError for an unknown version
  - SUPPORTED_VERSIONS contains the expected labels

downloader._get_docs_tree_sha
  - happy path: traverses top → content → en → docs
  - raises ValueError when 'content' is absent from the top-level tree
  - raises ValueError when 'content/en/docs' is absent

downloader._list_markdown_files
  - yields only .md files
  - logs a warning when the tree is truncated

downloader._raw_url
  - produces the expected raw.githubusercontent.com URL

downloader._download_file
  - downloads and writes the file when it does not exist
  - skips existing file when force=False
  - overwrites existing file when force=True
  - propagates HTTPError after retries

downloader.download_version
  - creates the correct version directory
  - writes each Markdown file at the expected path
  - preserves nested directory structure
  - skips existing files (force=False)
  - force=True redownloads existing files
  - logs an error and continues when a single file download fails
  - raises ValueError for an unknown version

downloader.main (CLI)
  - --versions parses correctly
  - --output sets the output directory
  - --force is forwarded
  - returns 1 on ValueError (bad version)
  - returns 0 on success
  - returns 1 on network failure
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from all_in_one.ingestion import downloader as dl
from all_in_one.ingestion.version_map import (
    SUPPORTED_VERSIONS,
    VERSION_BRANCH_MAP,
    resolve_branch,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_tree_response(entries: list[dict]) -> bytes:
    """Serialise a minimal GitHub Git Trees API response."""
    return json.dumps({"tree": entries, "truncated": False}).encode()


def _make_truncated_tree_response(entries: list[dict]) -> bytes:
    return json.dumps({"tree": entries, "truncated": True}).encode()


def _make_top_tree_response() -> bytes:
    """Minimal top-level tree with a 'content' entry."""
    return json.dumps(
        {
            "tree": [{"path": "content", "type": "tree", "sha": "sha-content"}],
            "truncated": False,
        }
    ).encode()


def _make_content_tree_response() -> bytes:
    return json.dumps(
        {
            "tree": [{"path": "en", "type": "tree", "sha": "sha-en"}],
            "truncated": False,
        }
    ).encode()


def _make_en_tree_response() -> bytes:
    return json.dumps(
        {
            "tree": [{"path": "docs", "type": "tree", "sha": "sha-docs"}],
            "truncated": False,
        }
    ).encode()


def _mock_urlopen_response(body: bytes, status: int = 200):
    """Return a context-manager mock whose .read() returns *body*."""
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


# ---------------------------------------------------------------------------
# _get_docs_tree_sha
# ---------------------------------------------------------------------------


class TestGetDocsTreeSha:
    def _make_side_effects(self) -> list:
        """Return urlopen side-effects for the three-step tree traversal."""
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
        # Top-level tree has no 'content' entry
        empty_top = json.dumps({"tree": [], "truncated": False}).encode()
        mock_urlopen.return_value = _mock_urlopen_response(empty_top)
        with pytest.raises(ValueError, match="'content' directory not found"):
            dl._get_docs_tree_sha("dev-1.29")

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_missing_docs_dir_raises(self, mock_urlopen):
        # en tree exists but has no 'docs' entry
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
        mock_urlopen.return_value = _mock_urlopen_response(
            _make_tree_response(tree_entries)
        )
        result = list(dl._list_markdown_files("sha-docs"))
        assert result == ["concepts/pods.md", "concepts/services.md"]

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_empty_tree_yields_nothing(self, mock_urlopen):
        mock_urlopen.return_value = _mock_urlopen_response(_make_tree_response([]))
        result = list(dl._list_markdown_files("sha-docs"))
        assert result == []

    @patch("all_in_one.ingestion.downloader.urlopen")
    def test_truncated_tree_emits_warning(self, mock_urlopen, caplog):
        tree_entries = [{"path": "concepts/pods.md", "type": "blob", "sha": "aaa"}]
        mock_urlopen.return_value = _mock_urlopen_response(
            _make_truncated_tree_response(tree_entries)
        )
        with caplog.at_level(logging.WARNING, logger="all_in_one.ingestion.downloader"):
            list(dl._list_markdown_files("sha-docs"))
        assert any("truncated" in r.message.lower() for r in caplog.records)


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


def _patch_downloader(
    md_files: list[str],
    file_content: bytes = b"# Doc\ncontent",
    tree_sha: str = "sha-docs",
):
    """Return a context manager that patches the three I/O helpers used by download_version."""

    def _inner(func):
        import functools

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with (
                patch.object(dl, "_get_docs_tree_sha", return_value=tree_sha),
                patch.object(dl, "_list_markdown_files", return_value=iter(md_files)),
                patch.object(dl, "_download_file", return_value=True) as mock_dl,
            ):
                kwargs["mock_dl"] = mock_dl
                return func(*args, **kwargs)

        return wrapper

    return _inner


class TestDownloadVersion:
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
        return_value=iter(
            ["concepts/pods.md", "concepts/architecture/nodes.md", "tasks/foo.md"]
        ),
    )
    @patch.object(dl, "_download_file", return_value=True)
    def test_nested_directories_handled(self, mock_dl, mock_list, mock_sha, tmp_path):
        dl.download_version("v1.29", output_root=tmp_path)
        calls = mock_dl.call_args_list
        paths_called = [c.args[1] for c in calls]
        assert "concepts/architecture/nodes.md" in paths_called

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", return_value=False)  # skipped
    def test_skipped_files_counted(self, mock_dl, mock_list, mock_sha, tmp_path):
        downloaded, skipped = dl.download_version("v1.29", output_root=tmp_path)
        assert downloaded == 0
        assert skipped == 1

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(
        dl, "_list_markdown_files", return_value=iter(["concepts/pods.md", "tasks/bar.md"])
    )
    @patch.object(dl, "_download_file", return_value=True)
    def test_downloaded_files_counted(self, mock_dl, mock_list, mock_sha, tmp_path):
        downloaded, skipped = dl.download_version("v1.29", output_root=tmp_path)
        assert downloaded == 2
        assert skipped == 0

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
    @patch.object(
        dl,
        "_download_file",
        side_effect=URLError("network error"),
    )
    def test_single_file_failure_continues(self, mock_dl, mock_list, mock_sha, tmp_path, caplog):
        with caplog.at_level(logging.ERROR, logger="all_in_one.ingestion.downloader"):
            downloaded, _skipped = dl.download_version("v1.29", output_root=tmp_path)
        assert downloaded == 0
        assert any("Failed" in r.message for r in caplog.records)

    def test_unknown_version_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown version"):
            dl.download_version("v9.99", output_root=tmp_path)

    @patch.object(dl, "_get_docs_tree_sha", return_value="sha-docs")
    @patch.object(dl, "_list_markdown_files", return_value=iter(["concepts/pods.md"]))
    @patch.object(dl, "_download_file", return_value=True)
    def test_does_not_mix_versions(self, mock_dl, mock_list, mock_sha, tmp_path):
        """Files for v1.29 must land under v1.29/, not v1.30/."""
        dl.download_version("v1.29", output_root=tmp_path)
        for c in mock_dl.call_args_list:
            dest: Path = c.args[2]
            assert "v1.29" in dest.parts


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

        # Simulate what _download_file actually does: write content to disk.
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


# ---------------------------------------------------------------------------
# CLI – main()
# ---------------------------------------------------------------------------


class TestCLI:
    @patch.object(dl, "download_version", return_value=(10, 2))
    def test_single_version_success(self, mock_dv, tmp_path, capsys):
        rc = dl.main(["--versions", "v1.29", "--output", str(tmp_path)])
        assert rc == 0
        mock_dv.assert_called_once_with("v1.29", output_root=tmp_path, force=False)

    @patch.object(dl, "download_version", return_value=(5, 0))
    def test_multiple_versions(self, mock_dv, tmp_path):
        rc = dl.main(["--versions", "v1.29", "v1.30", "--output", str(tmp_path)])
        assert rc == 0
        assert mock_dv.call_count == 2

    @patch.object(dl, "download_version", return_value=(3, 1))
    def test_force_flag_forwarded(self, mock_dv, tmp_path):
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

    @patch.object(dl, "download_version", side_effect=[ValueError("bad"), (5, 0)])
    def test_partial_failure_returns_exit_code_1(self, mock_dv, tmp_path):
        """One bad version + one good version → non-zero exit."""
        rc = dl.main(["--versions", "v9.99", "v1.30", "--output", str(tmp_path)])
        assert rc == 1

    def test_missing_versions_arg_exits(self):
        with pytest.raises(SystemExit) as exc_info:
            dl.main([])
        assert exc_info.value.code != 0

    @patch.object(dl, "download_version", return_value=(0, 10))
    def test_output_printed(self, mock_dv, tmp_path, capsys):
        dl.main(["--versions", "v1.29", "--output", str(tmp_path)])
        out = capsys.readouterr().out
        assert "v1.29" in out
