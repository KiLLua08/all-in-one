"""Markdown parser for Kubernetes documentation.

Design decisions:
- Uses ``python-frontmatter`` so YAML front matter is separated from the body.
- Hugo shortcodes (``{{< ... >}}`` and ``{{% ... %}}``) are stripped because
  they are Hugo site-generator constructs with no value for an LLM consumer.
- HTML comments (``<!-- ... -->``) are dropped; they are editorial notes, not
  content.
- Internal Markdown links are rewritten to absolute kubernetes.io URLs so
  chunks can be consumed without the Hugo build context.
- ``version`` is accepted by the public API but is not embedded in URLs
  because the canonical kubernetes.io URL scheme does not encode the version
  in the path (versioned content is served via the same path with a different
  domain/subdomain by the Kubernetes website tooling). The parameter is kept
  for caller compatibility and stored on ``ParsedDocument`` for downstream use.

Limitations:
- Rewritten links always target ``https://kubernetes.io``. Versioned sub-
  domains (e.g. ``v1-29.docs.kubernetes.io``) are intentionally not generated
  here; that mapping is left to the retrieval layer which has version context.
- Only links whose path starts with ``/docs/`` are rewritten. Other internal
  paths (``/blog/``, ``/releases/``, etc.) are left as-is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import frontmatter

# Hugo shortcodes: {{< ... >}} and {{% ... %}}
_SHORTCODE_RE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
# HTML comments
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
# Internal Markdown links whose path starts with /docs/
# Captures everything inside the parentheses up to the closing ).
_MD_LINK_RE = re.compile(r"\]\((/docs/[^)]*)\)")

_CONTENT_EN_DOCS_PREFIX = "content/en/docs/"
_K8S_BASE = "https://kubernetes.io"


def strip_hugo_shortcodes(text: str) -> str:
    """Remove Hugo shortcodes from *text*.

    Handles both ``{{< ... >}}`` and ``{{% ... %}}`` forms, including
    multi-line shortcodes.
    """
    return _SHORTCODE_RE.sub("", text)


def strip_html_comments(text: str) -> str:
    """Remove HTML comments from *text*, including multi-line ones."""
    return _COMMENT_RE.sub("", text)


def rewrite_internal_links(text: str) -> str:
    """Rewrite internal ``/docs/`` Markdown links to absolute kubernetes.io URLs.

    Rules applied to each matched link path:

    1. A ``#fragment`` suffix is preserved as-is (it remains valid on the
       rewritten URL).
    2. The ``.md`` extension is removed **only** when it appears at the end of
       the path component, before any ``#fragment``. This avoids mangling
       substrings like ``kubectl`` or ``cmd.md`` that happen to contain the
       letters "md".

    Examples::

        [Pods](/docs/concepts/overview.md) -> [Pods](https://kubernetes.io/docs/concepts/overview)
        [Pods](/docs/concepts/overview.md#pods) -> [Pods](https://kubernetes.io/docs/concepts/overview#pods)
        [Pods](/docs/concepts/overview/) -> [Pods](https://kubernetes.io/docs/concepts/overview/)
    """

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(1)  # e.g. /docs/concepts/overview.md#pods
        # Split path from fragment
        if "#" in raw:
            path, fragment = raw.split("#", 1)
            fragment_part = f"#{fragment}"
        else:
            path, fragment_part = raw, ""
        # Remove .md suffix from the path component only
        path = path.removesuffix(".md")
        return f"]({_K8S_BASE}{path}{fragment_part})"

    return _MD_LINK_RE.sub(_replace, text)


def clean_body(text: str) -> str:
    """Apply all body-cleaning transformations in order.

    Steps:
    1. Strip Hugo shortcodes.
    2. Strip HTML comments.
    3. Rewrite internal ``/docs/`` links to absolute URLs.
    4. Collapse three-or-more consecutive blank lines to two.
    5. Strip leading and trailing whitespace.
    """
    text = strip_hugo_shortcodes(text)
    text = strip_html_comments(text)
    text = rewrite_internal_links(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _build_url(doc_path: str) -> str:
    """Build the canonical kubernetes.io URL for *doc_path*.

    *doc_path* may be an absolute OS path or a relative path.  The function
    locates the ``content/en/docs/`` segment, extracts everything after it,
    normalises path separators to forward slashes, and strips the ``.md``
    suffix to produce a clean URL.

    If the ``content/en/docs/`` segment is not found, the raw path (with
    separators normalised and ``.md`` stripped) is used as a fallback, with a
    best-effort URL.  This is documented as a limitation in the module
    docstring.
    """
    # Normalise Windows backslashes to forward slashes
    normalised = Path(doc_path).as_posix()

    if _CONTENT_EN_DOCS_PREFIX in normalised:
        rel = normalised.split(_CONTENT_EN_DOCS_PREFIX, 1)[1]
    else:
        rel = normalised  # fallback: use full path

    # Strip .md suffix only when it is the filename suffix
    rel = rel.removesuffix(".md")

    return f"{_K8S_BASE}/docs/{rel}"


def _build_section_path(doc_path: str, title: str) -> str:
    """Derive the logical section breadcrumb from *doc_path* and *title*.

    Removes the ``content/en/docs/`` prefix, drops the filename, maps the
    top-level directory to a friendly label, and appends *title* as the final
    crumb when it is non-empty.

    Example::

        content/en/docs/concepts/architecture/cgroups.md + "About cgroup v2"
        -> "Concepts > Architecture > About cgroup v2"
    """
    normalised = Path(doc_path).as_posix()
    rel = normalised.removeprefix(_CONTENT_EN_DOCS_PREFIX)

    parts = rel.split("/")
    # Drop the filename (last segment)
    directory_parts = parts[:-1] if len(parts) > 1 else []

    _FRIENDLY: dict[str, str] = {
        "concepts": "Concepts",
        "tasks": "Tasks",
        "tutorials": "Tutorials",
        "troubleshoot": "Troubleshooting",
    }
    named = [_FRIENDLY.get(p, p.replace("-", " ").title()) for p in directory_parts]

    if title:
        named.append(title)

    return " > ".join(named)


@dataclass
class ParsedDocument:
    """A single parsed Kubernetes documentation page."""

    version: str
    doc_path: str
    url: str
    title: str
    front_matter: dict = field(default_factory=dict)
    body: str = ""

    @property
    def section_path(self) -> str:
        """Logical section breadcrumb derived from :attr:`doc_path` and :attr:`title`.

        Example::

            "Concepts > Architecture > About cgroup v2"
        """
        return _build_section_path(self.doc_path, self.title)


def parse_markdown_file(path: str, version: str) -> ParsedDocument:
    """Parse a single Markdown file into a :class:`ParsedDocument`.

    Args:
        path: Filesystem path to the ``.md`` file.  May be absolute or
            relative; both OS path separators are handled.
        version: Kubernetes documentation version string (e.g. ``"v1.29"``).
            Stored on the returned document for downstream version-aware
            retrieval; not embedded in the URL (see module-level note).

    Returns:
        A fully populated :class:`ParsedDocument`.
    """
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()

    post = frontmatter.loads(raw)
    metadata: dict = dict(post.metadata)
    title: str = metadata.get("title", "") or ""

    body = clean_body(post.content)
    url = _build_url(path)

    return ParsedDocument(
        version=version,
        doc_path=path,
        url=url,
        title=title,
        front_matter=metadata,
        body=body,
    )
