"""Verified mapping from Kubernetes documentation version labels to source branches.

Source
------
Repository : https://github.com/kubernetes/website
Verification date : 2025-07-20

Each branch was confirmed to contain ``content/en/docs/`` with the expected
top-level subdirectories (concepts, tasks, tutorials, reference, setup) via
the GitHub Contents API::

    GET /repos/kubernetes/website/contents/content/en/docs?ref={branch}

The kubernetes/website branch scheme uses the prefix ``dev-{major}.{minor}``,
**not** the Kubernetes release tag (e.g. ``v1.29.0``).  Release tags on the
kubernetes/website repository correspond to website deployments, not to
documentation content snapshots, so they are not used here.

Adding a new version
--------------------
1. Confirm the branch ``dev-{major}.{minor}`` exists on
   https://github.com/kubernetes/website/branches.
2. Confirm ``content/en/docs/`` is present on that branch.
3. Add the entry below.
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
