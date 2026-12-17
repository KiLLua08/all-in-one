"""Verified mapping from Kubernetes documentation version labels to source branches.

Source
------
Repository : https://github.com/kubernetes/website

The kubernetes/website branch scheme uses the prefix ``dev-{major}.{minor}``,
**not** the Kubernetes release tag (e.g. ``v1.29.0``).  Release tags on the
kubernetes/website repository correspond to website build/deployment snapshots,
not to documentation content versions, so they are not used here.

Verification method
-------------------
Each branch was verified by calling the GitHub Contents API and confirming:

1. The branch exists (HTTP 200 response, not 404).
2. ``content/en/docs/`` is present and returns a directory listing.
3. The listing contains the expected top-level subdirectories:
   ``concepts``, ``tasks``, ``tutorials``, ``reference``, ``setup``.
4. At least one ``.md`` file is present directly under ``content/en/docs/``
   (the ``test.md`` and ``_index.md`` files serve as witnesses).

Verification command::

    GET https://api.github.com/repos/kubernetes/website/contents/content/en/docs?ref={branch}

Verification date : 2025-07-20

Results
-------

v1.29  →  dev-1.29
  Branch SHA : 568279084afc23f35b3b71782817f0980b0b177a
  Confirmed subdirs : concepts, tasks, tutorials, reference, setup
  Confirmed .md files : _index.md (90 bytes), test.md (10728 bytes)

v1.30  →  dev-1.30
  Branch SHA : 344254b07fa26a582df0f24acaa8bb27011ae205
  Confirmed subdirs : concepts, tasks, tutorials, reference, setup
  Confirmed .md files : _index.md (90 bytes), test.md (10728 bytes)

v1.31  →  dev-1.31
  Branch SHA : b1972bd5a3c38c9b5d9aa230c6aa604d6e9d0484
  Confirmed subdirs : concepts, tasks, tutorials, reference, setup
  Confirmed .md files : _index.md (90 bytes), test.md (10917 bytes)

Adding a new version
--------------------
1. Confirm the branch ``dev-{major}.{minor}`` exists on
   https://github.com/kubernetes/website/branches.
2. Run the verification command above and confirm the expected subdirs and
   at least one ``.md`` file are present.
3. Record the branch SHA, subdirs, and witness files in this docstring.
4. Add the entry to :data:`VERSION_BRANCH_MAP` below.
"""

from __future__ import annotations

# Maps the caller-facing version label (e.g. "v1.29") to the
# kubernetes/website branch that contains that version's documentation.
VERSION_BRANCH_MAP: dict[str, str] = {
    "v1.29": "dev-1.29",
    "v1.30": "dev-1.30",
    "v1.31": "dev-1.31",
}

SUPPORTED_VERSIONS: tuple[str, ...] = tuple(VERSION_BRANCH_MAP.keys())


def resolve_branch(version: str) -> str:
    """Return the kubernetes/website branch for *version*.

    Args:
        version: A version label such as ``"v1.29"``.

    Returns:
        The corresponding branch name, e.g. ``"dev-1.29"``.

    Raises:
        ValueError: If *version* is not in :data:`VERSION_BRANCH_MAP`.
    """
    try:
        return VERSION_BRANCH_MAP[version]
    except KeyError:
        supported = ", ".join(sorted(VERSION_BRANCH_MAP))
        raise ValueError(
            f"Unknown version {version!r}. Supported versions: {supported}"
        ) from None
