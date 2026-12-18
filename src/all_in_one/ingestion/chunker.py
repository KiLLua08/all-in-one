"""Deterministic Markdown chunking for parsed Kubernetes documentation.

Design decisions
----------------
- Chunking is a pure function of :class:`ParsedDocument` plus the
  ``chunk_size``/``overlap`` parameters — no filesystem or network access —
  so it is fully unit-testable with synthetic documents.
- The body is split into *sections* at H2–H4 headings.  Each section knows its
  heading hierarchy (``heading_path``) and the anchor of its deepest heading,
  which is used to build ``citation_url``.
- Sections are then packed into chunks at *block* granularity.  Blocks are
  blank-line separated paragraphs; fenced code blocks (```` ``` ```` and
  ```` ~~~ ````) are always kept atomic so code is never split mid-block.
- Oversized non-code blocks (e.g. long tables) are further split at line
  boundaries; a single atomic block larger than ``chunk_size`` becomes its own
  chunk even though it exceeds the target.
- After per-section chunking, adjacent chunks are merged only when their
  combined length fits ``chunk_size``, at least one is small, **and** their
  heading metadata (``heading_path`` + ``anchor``) is identical — so citation
  metadata is never attributed to the wrong heading.
- ``chunk_id``/``doc_id``/``content_hash`` are SHA-256 based and deterministic.
  ``content_hash`` covers only the chunk text, so identical content produces
  the same hash across Kubernetes versions.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

from all_in_one.ingestion.parser import ParsedDocument

DEFAULT_CHUNK_SIZE = 2500
DEFAULT_OVERLAP = 300

# Heading levels treated as structural section boundaries.
_STRUCTURAL_LEVELS = {2, 3, 4}

_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_EXPLICIT_ANCHOR_RE = re.compile(r"\{#([^}\s]+)\}\s*$")
_TRAILING_HASHES_RE = re.compile(r"\s+#+\s*$")
_NON_WORD_RE = re.compile(r"[^\w\s-]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A single retrievable chunk of documentation.

    ``content_hash`` is a SHA-256 of ``text`` only, so identical content hashes
    identically across Kubernetes versions.  ``chunk_id`` additionally mixes in
    the version, ``doc_id``, and ``chunk_index``.
    """

    chunk_id: str
    doc_id: str
    version: str
    source_rel_path: str
    url: str
    citation_url: str
    title: str
    section_path: str
    heading_path: str
    anchor: str
    content_type: str
    chunk_index: int
    text: str
    char_count: int
    content_hash: str

    def to_dict(self) -> dict:
        """Return the chunk as a plain dict for JSON serialisation."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Internal block/section model
# ---------------------------------------------------------------------------


@dataclass
class _Heading:
    level: int
    text: str
    anchor: str


@dataclass
class _Section:
    heading_path: tuple[_Heading, ...]
    blocks: list[str]

    @property
    def anchor(self) -> str:
        """Anchor of the deepest heading in the path, or ``""``."""
        return self.heading_path[-1].anchor if self.heading_path else ""

    @property
    def text(self) -> str:
        return "\n\n".join(self.blocks)


@dataclass
class _RawChunk:
    text: str
    heading_path: tuple[_Heading, ...]
    anchor: str


# ---------------------------------------------------------------------------
# Markdown decomposition
# ---------------------------------------------------------------------------


def _slugify(text: str) -> str:
    """Convert heading text to a Hugo/GitHub-style anchor slug."""
    slug = _NON_WORD_RE.sub("", text.strip().lower())
    return _WHITESPACE_RE.sub("-", slug).strip("-")


def _parse_heading(line: str) -> tuple[int, str, str | None] | None:
    """Parse a Markdown heading line.

    Returns ``(level, text, explicit_anchor)`` where *explicit_anchor* is the
    ``{#custom-anchor}`` suffix when present, else ``None``.  Returns ``None``
    for non-heading lines.
    """
    match = _HEADING_LINE_RE.match(line.strip())
    if match is None:
        return None
    level = len(match.group(1))
    text = match.group(2)
    anchor: str | None = None
    anchor_match = _EXPLICIT_ANCHOR_RE.search(text)
    if anchor_match is not None:
        anchor = anchor_match.group(1)
        text = text[: anchor_match.start()].rstrip()
    text = _TRAILING_HASHES_RE.sub("", text).rstrip()
    return level, text, anchor


def _split_blocks(text: str) -> list[str]:
    """Split *text* into blocks separated by blank lines.

    Fenced code blocks (```` ``` ```` / ```` ~~~ ````) are always kept atomic,
    even when they contain blank lines.
    """
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in text.split("\n"):
        stripped = line.strip()
        if in_fence:
            buf.append(line)
            if stripped.startswith(fence_marker):
                blocks.append("\n".join(buf).strip("\n"))
                buf = []
                in_fence = False
            continue
        if stripped.startswith(("```", "~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            buf.append(line)
            continue
        if stripped == "":
            if buf:
                blocks.append("\n".join(buf).strip("\n"))
                buf = []
        else:
            buf.append(line)

    if buf:
        blocks.append("\n".join(buf).strip("\n"))
    return [b for b in blocks if b]


def _is_fence_block(block: str) -> bool:
    """Return ``True`` when *block* begins with a code fence."""
    first = block.lstrip().split("\n", 1)[0].strip()
    return first.startswith(("```", "~~~"))


def _sections(body: str) -> list[_Section]:
    """Split *body* into heading-delimited sections.

    H2–H4 headings open a new section; the heading stack produces the
    ``heading_path`` for each section.  Content before the first structural
    heading becomes a heading-less preamble section.
    """
    sections: list[_Section] = []
    stack: list[_Heading] = []
    cur_blocks: list[str] = []
    slug_counts: dict[str, int] = {}

    def _flush() -> None:
        nonlocal cur_blocks
        if cur_blocks:
            sections.append(_Section(heading_path=tuple(stack), blocks=cur_blocks))
            cur_blocks = []

    for block in _split_blocks(body):
        lines = block.split("\n")
        heading = _parse_heading(lines[0])
        if heading is not None and heading[0] in _STRUCTURAL_LEVELS:
            _flush()
            level, text, explicit = heading
            while stack and stack[-1].level >= level:
                stack.pop()
            if explicit:
                anchor = explicit
            else:
                base = _slugify(text)
                count = slug_counts.get(base, 0)
                slug_counts[base] = count + 1
                anchor = base if count == 0 else f"{base}-{count}"
            stack.append(_Heading(level=level, text=text, anchor=anchor))
            cur_blocks = [lines[0]]
            remainder = "\n".join(lines[1:]).strip("\n")
            if remainder:
                cur_blocks.append(remainder)
        else:
            cur_blocks.append(block)

    _flush()
    return sections


# ---------------------------------------------------------------------------
# Chunk packing
# ---------------------------------------------------------------------------


def _joined_len(parts: list[str]) -> int:
    """Length of *parts* joined with ``\\n\\n``."""
    return sum(len(p) for p in parts) + 2 * max(0, len(parts) - 1)


def _overlap_seed(blocks: list[str], overlap: int) -> list[str]:
    """Return the longest suffix of *blocks* whose joined length ≤ *overlap*."""
    seed: list[str] = []
    total = 0
    for block in reversed(blocks):
        cost = len(block) + (2 if seed else 0)
        if total + cost > overlap:
            break
        seed.insert(0, block)
        total += cost
    return seed


def _expand_oversized(blocks: list[str], chunk_size: int) -> list[str]:
    """Split oversized non-code blocks at line boundaries.

    Fenced code blocks are never split.  Other blocks larger than
    *chunk_size* (e.g. long tables) are regrouped into sub-blocks that each
    fit the target while preserving single-newline structure inside each
    group, so tables and lists are not corrupted by inserted blank lines.
    """
    expanded: list[str] = []
    for block in blocks:
        if len(block) <= chunk_size or _is_fence_block(block):
            expanded.append(block)
            continue
        group: list[str] = []
        group_len = 0
        for line in block.split("\n"):
            if not line.strip():
                continue
            cost = len(line) + (1 if group else 0)
            if group and group_len + cost > chunk_size:
                expanded.append("\n".join(group))
                group, group_len = [], 0
                cost = len(line)
            group.append(line)
            group_len += cost
        if group:
            expanded.append("\n".join(group))
    return expanded


def _pack_blocks(blocks: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack *blocks* into chunks of ~*chunk_size* characters.

    Splits only at block boundaries.  After each flush the next chunk is
    seeded with the trailing blocks of the previous chunk totalling ≤
    *overlap* characters, providing paragraph-boundary overlap.  A single
    block larger than *chunk_size* is emitted as its own chunk.
    """
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for block in _expand_oversized(blocks, chunk_size):
        blen = len(block)
        if blen > chunk_size:
            if cur:
                chunks.append("\n\n".join(cur))
                cur = _overlap_seed(cur, overlap)
                cur_len = _joined_len(cur)
            chunks.append(block)
            cur, cur_len = [], 0
            continue
        if cur and cur_len + blen + 2 > chunk_size:
            chunks.append("\n\n".join(cur))
            cur = _overlap_seed(cur, overlap)
            cur_len = _joined_len(cur)
            if cur and cur_len + blen + 2 > chunk_size:
                cur, cur_len = [], 0
        if cur:
            cur.append(block)
            cur_len += blen + 2
        else:
            cur = [block]
            cur_len = blen

    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def _merge_tiny(chunks: list[_RawChunk], chunk_size: int) -> list[_RawChunk]:
    """Merge adjacent chunks when their combined length fits *chunk_size*.

    A merge happens only when all of the following hold:

    - at least one side is small (``< chunk_size // 4``), which collapses tiny
      pieces without gluing together two substantial chunks;
    - ``heading_path`` and ``anchor`` are identical, so citation metadata is
      never attributed to the wrong heading.

    The earlier chunk's heading metadata is preserved (it is identical to the
    merged chunk's anyway).
    """
    if not chunks:
        return []
    merged = [chunks[0]]
    threshold = chunk_size // 4
    for chunk in chunks[1:]:
        prev = merged[-1]
        combined = len(prev.text) + 2 + len(chunk.text)
        same_heading = (
            prev.heading_path == chunk.heading_path and prev.anchor == chunk.anchor
        )
        if (
            same_heading
            and combined <= chunk_size
            and (len(prev.text) < threshold or len(chunk.text) < threshold)
        ):
            prev.text = f"{prev.text}\n\n{chunk.text}"
        else:
            merged.append(chunk)
    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _doc_id(source_rel_path: str) -> str:
    """Deterministic document id, stable across versions for the same path."""
    digest = hashlib.sha256(source_rel_path.encode("utf-8")).hexdigest()
    return f"doc-{digest[:16]}"


def _content_hash(text: str) -> str:
    """SHA-256 of the chunk text; identical content hashes identically."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_document(
    doc: ParsedDocument,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Split a parsed document into deterministically identified chunks.

    Args:
        doc: The parsed document to chunk.
        chunk_size: Target chunk size in characters (default 2500).
        overlap: Target overlap in characters between consecutive chunks
            produced from the same oversized section (default 300).  Must be
            non-negative and smaller than *chunk_size*.

    Returns:
        A list of :class:`Chunk` objects ordered by ``chunk_index``.

    Raises:
        ValueError: If *chunk_size* or *overlap* are invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    raw: list[_RawChunk] = []
    for section in _sections(doc.body):
        for text in _pack_blocks(section.blocks, chunk_size, overlap):
            raw.append(
                _RawChunk(
                    text=text,
                    heading_path=section.heading_path,
                    anchor=section.anchor,
                )
            )

    doc_id = _doc_id(doc.source_rel_path)
    chunks: list[Chunk] = []
    for index, rc in enumerate(_merge_tiny(raw, chunk_size)):
        content_hash = _content_hash(rc.text)
        chunk_id = "chk-" + hashlib.sha256(
            f"{doc.version}|{doc_id}|{index}|{content_hash}".encode()
        ).hexdigest()[:16]
        heading_path = " > ".join(h.text for h in rc.heading_path)
        citation_url = doc.url + (f"#{rc.anchor}" if rc.anchor else "")
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                version=doc.version,
                source_rel_path=doc.source_rel_path,
                url=doc.url,
                citation_url=citation_url,
                title=doc.title,
                section_path=doc.section_path,
                heading_path=heading_path,
                anchor=rc.anchor,
                content_type=str(doc.front_matter.get("content_type") or "document"),
                chunk_index=index,
                text=rc.text,
                char_count=len(rc.text),
                content_hash=content_hash,
            )
        )
    return chunks
