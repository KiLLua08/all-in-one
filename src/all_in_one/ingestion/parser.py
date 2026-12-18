"""Markdown parser for Kubernetes documentation.

Design decisions
----------------
- Uses ``python-frontmatter`` so YAML front matter is separated from the body.
- Hugo shortcodes are handled selectively: ``glossary_tooltip`` text,
  ``heading`` identifiers, and ``code``/``code_sample``/``codenew`` file
  references are preserved (code examples are inlined when the referenced
  file is available locally); all other shortcodes are stripped because they
  are Hugo site-generator constructs with no value for an LLM consumer.
- HTML comments (``<!-- ... -->``) are dropped; they are editorial notes, not
  content.
- Internal Markdown links are rewritten to absolute kubernetes.io URLs so
  chunks can be consumed without the Hugo build context.
- ``version`` is accepted by the public API but is not embedded in URLs
  because the canonical kubernetes.io URL scheme does not encode the version
  in the path (versioned content is served via the same path with a different
  domain/subdomain by the Kubernetes website tooling).  The parameter is kept
  for caller compatibility and stored on ``ParsedDocument`` for downstream use.

Path recognition
----------------
Two path layouts are recognised and produce correct URLs:

1. **Source-tree layout** (paths from kubernetes/website checkout)::

       content/en/docs/concepts/workloads/pods.md
       → https://kubernetes.io/docs/concepts/workloads/pods

2. **Downloaded-dataset layout** (paths written by the downloader)::

       data/raw/kubernetes/v1.29/concepts/workloads/pods.md
       → https://kubernetes.io/docs/concepts/workloads/pods

   The version segment (e.g. ``v1.29``) is stripped from the path before
   building the URL and section breadcrumb.  It is exposed as
   ``ParsedDocument.source_rel_path`` (the doc-relative path without any
   dataset prefix) so that callers can reconstruct provenance.

Limitations
-----------
- Rewritten links always target ``https://kubernetes.io``.  Versioned sub-
  domains (e.g. ``v1-29.docs.kubernetes.io``) are intentionally not generated
  here; that mapping is left to the retrieval layer which has version context.
- Only links whose path starts with ``/docs/`` are rewritten.  Other internal
  paths (``/blog/``, ``/releases/``, etc.) are left as-is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import frontmatter

# Hugo shortcodes: {{< ... >}} and {{% ... %}} (matching delimiter pairs)
_SHORTCODE_RE = re.compile(
    r"\{\{<(?P<angle>.*?)>\}\}|\{\{%(?P<percent>.*?)%\}\}",
    re.DOTALL,
)
# Attribute pattern inside a shortcode: key="value" or key='value'
_SHORTCODE_ATTR_RE = re.compile(r"(\w[\w-]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")
_SHORTCODE_DQ_RE = re.compile(r'"([^"]*)"')
_SHORTCODE_SQ_RE = re.compile(r"'([^']*)'")
# HTML comments
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
# Internal Markdown links whose path starts with /docs/
_MD_LINK_RE = re.compile(r"\]\((/docs/[^)]*)\)")

# Recognised path prefixes (forward-slash normalised).
_CONTENT_EN_DOCS_PREFIX = "content/en/docs/"
_DATA_RAW_K8S_PREFIX = "data/raw/kubernetes/"
_K8S_BASE = "https://kubernetes.io"

# Hugo ``heading`` shortcode identifiers → readable heading text.
_HEADING_ID_MAP = {
    "whatsnext": "What's next",
    "objectives": "Objectives",
    "prerequisites": "Prerequisites",
    "cleanup": "Cleanup",
    "seealso": "See also",
    "synopsis": "Synopsis",
    "options": "Options",
    "envvars": "Environment variables",
}

# Shortcodes that embed a reference to a sample file.
_CODE_SHORT_NAMES = {"code", "code_sample", "codenew"}

# Fallback language hint by file extension for embedded code samples.
_EXT_LANG = {
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".py": "python",
    ".sh": "shell",
    ".bash": "shell",
    ".go": "go",
    ".ts": "typescript",
    ".js": "javascript",
    ".xml": "xml",
    ".toml": "toml",
    ".ini": "ini",
    ".html": "html",
    ".css": "css",
}


# ---------------------------------------------------------------------------
# Body-cleaning helpers
# ---------------------------------------------------------------------------


def _parse_shortcode(inner: str) -> tuple[str, dict[str, str], list[str]]:
    """Parse the inner text of a Hugo shortcode.

    Returns ``(name, attrs, positional_args)``.  Closing tags are returned with
    a leading ``/`` in *name* (e.g. ``"/note"``).  Hugo comment bodies
    (``/* ... */``) and unparseable input return an empty name.
    """
    inner = inner.strip()
    if not inner or inner.startswith("/*"):
        return "", {}, []

    closing = inner.startswith("/")
    if closing:
        inner = inner[1:].lstrip()

    name_match = re.match(r"[A-Za-z_][\w-]*", inner)
    if name_match is None:
        return "", {}, []

    name = name_match.group(0)
    if closing:
        name = f"/{name}"

    rest = inner[name_match.end() :]
    attrs: dict[str, str] = {}

    def _attr_sub(match: re.Match[str]) -> str:
        value = match.group(2) if match.group(2) is not None else match.group(3)
        attrs[match.group(1)] = value
        return " "

    rest_without_attrs = _SHORTCODE_ATTR_RE.sub(_attr_sub, rest)
    args = _SHORTCODE_DQ_RE.findall(rest_without_attrs)
    args += _SHORTCODE_SQ_RE.findall(rest_without_attrs)
    return name, attrs, args


def _fallback_heading_title(heading_id: str) -> str:
    """Convert an unknown ``heading`` shortcode id to readable text."""
    return re.sub(r"[-_]+", " ", heading_id).strip().title()


def _code_language(file_attr: str, attrs: dict[str, str]) -> str:
    """Return the fenced-code language for a code shortcode."""
    lang = attrs.get("language") or attrs.get("lang") or ""
    if lang:
        return lang
    return _EXT_LANG.get(Path(file_attr).suffix.lower(), "")


def _resolve_code_file(doc_path: str | None, file_attr: str) -> Path | None:
    """Locate the sample file referenced by a code shortcode.

    Candidate locations, in order:

    1. Relative to the Markdown file's directory.
    2. ``examples/`` beside the Markdown file.
    3. ``content/en/examples/<file>`` for source-tree paths.
    4. ``<version_root>/examples/<file>`` and ``<dataset>/examples/<file>``
       for downloaded-dataset paths.
    """
    rel = file_attr.strip().lstrip("/").replace("\\", "/")
    if not rel or doc_path is None:
        return None

    doc_file = Path(doc_path)
    candidates: list[Path] = []
    doc_dir = doc_file.parent
    candidates.append(doc_dir / rel)
    candidates.append(doc_dir / "examples" / rel)

    posix = doc_file.as_posix()
    src_marker = "content/en/docs/"
    if src_marker in posix:
        prefix = posix.split(src_marker, 1)[0]
        candidates.append(Path(prefix + "content/en/examples") / rel)

    dl_marker = "data/raw/kubernetes/"
    if dl_marker in posix:
        prefix, after = posix.split(dl_marker, 1)
        version_seg = after.split("/", 1)[0]
        base = Path(prefix + "data/raw/kubernetes")
        candidates.append(base / version_seg / "examples" / rel)
        candidates.append(base / "examples" / rel)

    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _render_code_shortcode(
    file_attr: str, attrs: dict[str, str], doc_path: str | None
) -> str:
    """Render a code shortcode as Markdown, preserving the file reference."""
    rel = file_attr.strip()
    if not rel:
        return "**Code sample:** (no file specified)"

    resolved = _resolve_code_file(doc_path, rel)
    if resolved is not None:
        try:
            content = resolved.read_text(encoding="utf-8").strip("\n")
        except (OSError, UnicodeDecodeError):
            content = ""
        if content:
            lang = _code_language(rel, attrs)
            fence = f"```{lang}\n{content}\n```" if lang else f"```\n{content}\n```"
            return f"**Code sample:** `{rel}`\n\n{fence}"
    return f"**Code sample:** `{rel}` (source file not available locally)"


def _replace_shortcode(match: re.Match[str], doc_path: str | None) -> str:
    """Return the Markdown replacement for a single Hugo shortcode match."""
    inner = match.group("angle")
    if inner is None:
        inner = match.group("percent")
    name, attrs, args = _parse_shortcode(inner or "")
    if not name or name.startswith("/"):
        return ""
    if name == "glossary_tooltip":
        return attrs.get("text") or attrs.get("term_id") or ""
    if name == "heading":
        if not args:
            return ""
        heading_id = args[0]
        return _HEADING_ID_MAP.get(heading_id) or _fallback_heading_title(heading_id)
    if name in _CODE_SHORT_NAMES:
        return _render_code_shortcode(attrs.get("file", ""), attrs, doc_path)
    return ""


def strip_hugo_shortcodes(text: str, doc_path: str | None = None) -> str:
    """Replace Hugo shortcodes with Markdown-preserving equivalents.

    ``glossary_tooltip`` keeps its visible text, ``heading`` identifiers become
    readable headings, and code shortcodes keep their file reference (inlining
    the example when *doc_path* allows local resolution).  All other
    shortcodes — including closing tags and Hugo comments — are removed.

    Handles both ``{{< ... >}}`` and ``{{% ... %}}`` forms, including
    multi-line shortcodes.
    """
    return _SHORTCODE_RE.sub(lambda m: _replace_shortcode(m, doc_path), text)


def strip_html_comments(text: str) -> str:
    """Remove HTML comments from *text*, including multi-line ones."""
    return _COMMENT_RE.sub("", text)


def rewrite_internal_links(text: str) -> str:
    """Rewrite internal ``/docs/`` Markdown links to absolute kubernetes.io URLs.

    Rules applied to each matched link path:

    1. A ``#fragment`` suffix is preserved as-is (it remains valid on the
       rewritten URL).
    2. The ``.md`` extension is removed **only** when it appears at the end of
       the path component, before any ``#fragment``.  This avoids mangling
       substrings like ``kubectl`` that happen to contain "md".

    Examples::

        [Pods](/docs/concepts/overview.md)
            → [Pods](https://kubernetes.io/docs/concepts/overview)
        [Pods](/docs/concepts/overview.md#pods)
            → [Pods](https://kubernetes.io/docs/concepts/overview#pods)
        [Pods](/docs/concepts/overview/)
            → [Pods](https://kubernetes.io/docs/concepts/overview/)
    """

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(1)  # e.g. /docs/concepts/overview.md#pods
        if "#" in raw:
            path, fragment = raw.split("#", 1)
            fragment_part = f"#{fragment}"
        else:
            path, fragment_part = raw, ""
        path = path.removesuffix(".md")
        return f"]({_K8S_BASE}{path}{fragment_part})"

    return _MD_LINK_RE.sub(_replace, text)


def clean_body(text: str, doc_path: str | None = None) -> str:
    """Apply all body-cleaning transformations in order.

    Steps:

    1. Replace Hugo shortcodes (see :func:`strip_hugo_shortcodes`).
    2. Strip HTML comments.
    3. Rewrite internal ``/docs/`` links to absolute URLs.
    4. Collapse three-or-more consecutive blank lines to two.
    5. Strip leading and trailing whitespace.

    Args:
        text: Raw Markdown body.
        doc_path: Optional path of the source file, used to resolve code
            shortcode file references relative to the document.
    """
    text = strip_hugo_shortcodes(text, doc_path=doc_path)
    text = strip_html_comments(text)
    text = rewrite_internal_links(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Path-decomposition helpers
# ---------------------------------------------------------------------------


def _decompose_path(doc_path: str) -> tuple[str, str | None]:
    """Decompose *doc_path* into a ``(doc_rel_path, version)`` pair.

    *doc_rel_path* is the path relative to ``content/en/docs/``, e.g.
    ``"concepts/workloads/pods.md"``.  *version* is the version label
    extracted from a downloaded-dataset path (``"v1.29"``), or ``None`` when
    the path originates from a source-tree layout.

    Recognised layouts (forward-slash normalised):

    1. Source-tree::

           content/en/docs/concepts/workloads/pods.md
           → ("concepts/workloads/pods.md", None)

    2. Downloaded-dataset::

           data/raw/kubernetes/v1.29/concepts/workloads/pods.md
           → ("concepts/workloads/pods.md", "v1.29")

    If neither prefix is found the full normalised path is returned as the
    *doc_rel_path* and *version* is ``None``.  Callers that supply an explicit
    version via :func:`parse_markdown_file` are unaffected.
    """
    normalised = doc_path.replace("\\", "/")

    if _CONTENT_EN_DOCS_PREFIX in normalised:
        rel = normalised.split(_CONTENT_EN_DOCS_PREFIX, 1)[1]
        return rel, None

    if _DATA_RAW_K8S_PREFIX in normalised:
        after_prefix = normalised.split(_DATA_RAW_K8S_PREFIX, 1)[1]
        # First segment is the version label (e.g. "v1.29"), rest is the doc path.
        parts = after_prefix.split("/", 1)
        if len(parts) == 2:
            version_seg, rel = parts
            return rel, version_seg
        # Edge case: only the version segment, no further path.
        return after_prefix, None

    # Fallback: use the full path as-is.
    return normalised, None


def _build_url(doc_path: str) -> str:
    """Build the canonical kubernetes.io URL for *doc_path*.

    Recognises both the source-tree layout (``content/en/docs/``) and the
    downloaded-dataset layout (``data/raw/kubernetes/{version}/``).  The
    ``.md`` suffix is stripped only when it is the filename suffix.

    Args:
        doc_path: Filesystem path to the ``.md`` file (absolute or relative,
            any OS path separator).

    Returns:
        A URL of the form ``https://kubernetes.io/docs/{rel_path}``.
    """
    rel, _version = _decompose_path(doc_path)
    rel = rel.removesuffix(".md")
    return f"{_K8S_BASE}/docs/{rel}"


def _build_section_path(doc_path: str, title: str) -> str:
    """Derive the logical section breadcrumb from *doc_path* and *title*.

    Removes dataset-specific prefixes (both source-tree and downloaded-dataset
    layouts), drops the filename segment, maps the top-level directory to a
    friendly label, and appends *title* as the final crumb when non-empty.

    Section breadcrumbs never contain ``data``, ``raw``, ``kubernetes``, or a
    version segment such as ``v1.29``.

    Example::

        data/raw/kubernetes/v1.29/concepts/architecture/cgroups.md + "About cgroup v2"
        → "Concepts > Architecture > About cgroup v2"
    """
    rel, _version = _decompose_path(doc_path)

    parts = rel.split("/")
    # Drop the filename (last segment).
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


# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------


@dataclass
class ParsedDocument:
    """A single parsed Kubernetes documentation page.

    Attributes:
        version: Kubernetes documentation version label (e.g. ``"v1.29"``).
        doc_path: Original filesystem path supplied to the parser.  Preserved
            for provenance; not used for URL or breadcrumb generation.
        source_rel_path: Documentation path relative to ``content/en/docs/``,
            e.g. ``"concepts/workloads/pods.md"``.  This is the canonical
            identifier for the document independent of storage layout.
        url: Canonical ``https://kubernetes.io/docs/…`` URL (no ``.md``
            suffix, no version segment).
        title: Document title from YAML front matter, or ``""`` if absent.
        front_matter: Full YAML front matter as a dict.
        body: Cleaned Markdown body text.
    """

    version: str
    doc_path: str
    source_rel_path: str
    url: str
    title: str
    front_matter: dict = field(default_factory=dict)
    body: str = ""

    @property
    def section_path(self) -> str:
        """Logical section breadcrumb derived from :attr:`doc_path` and :attr:`title`.

        Never contains ``data``, ``raw``, ``kubernetes``, or a version label.

        Example::

            "Concepts > Architecture > About cgroup v2"
        """
        return _build_section_path(self.doc_path, self.title)


# ---------------------------------------------------------------------------
# Public parsing functions
# ---------------------------------------------------------------------------


def parse_markdown_file(path: str, version: str) -> ParsedDocument:
    """Parse a single Markdown file into a :class:`ParsedDocument`.

    Accepts files from both the source-tree layout
    (``content/en/docs/…``) and the downloaded-dataset layout
    (``data/raw/kubernetes/{version}/…``).  URL and section breadcrumb
    generation is correct for both.

    Args:
        path: Filesystem path to the ``.md`` file.  May be absolute or
            relative; both OS path separators are handled.
        version: Kubernetes documentation version string (e.g. ``"v1.29"``).
            Stored on the returned document for downstream version-aware
            retrieval.  When *path* uses the downloaded-dataset layout the
            version embedded in the path is extracted, but the caller-supplied
            *version* takes precedence (they should agree; a mismatch is a
            caller error).

    Returns:
        A fully populated :class:`ParsedDocument`.
    """
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()

    post = frontmatter.loads(raw)
    metadata: dict = dict(post.metadata)
    title: str = metadata.get("title", "") or ""

    body = clean_body(post.content, doc_path=path)
    url = _build_url(path)
    source_rel, _path_version = _decompose_path(path)

    return ParsedDocument(
        version=version,
        doc_path=path,
        source_rel_path=source_rel,
        url=url,
        title=title,
        front_matter=metadata,
        body=body,
    )


def parse_downloaded_file(path: str) -> ParsedDocument:
    """Parse a file stored under ``data/raw/kubernetes/{version}/``.

    Equivalent to :func:`parse_markdown_file` but extracts the version label
    from the path automatically.  Raises :exc:`ValueError` when the path does
    not match the downloaded-dataset layout.

    Args:
        path: Path to a ``.md`` file under ``data/raw/kubernetes/{version}/``.

    Returns:
        A fully populated :class:`ParsedDocument` with ``version`` derived
        from the path.

    Raises:
        ValueError: If *path* does not contain the ``data/raw/kubernetes/``
            prefix with a recognisable version segment.
    """
    _rel, version = _decompose_path(path)
    if version is None:
        raise ValueError(
            f"Cannot extract version from path {path!r}. "
            "Expected a path under data/raw/kubernetes/{{version}}/."
        )
    return parse_markdown_file(path, version)
