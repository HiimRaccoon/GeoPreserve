"""Independent seed streams derived from scientific keys."""

from collections.abc import Sequence
import hashlib

from .artifacts import canonical_bytes


def child_seed(root: int, stream: str, keys: Sequence[str | int]) -> int:
    payload = canonical_bytes([root, stream, *keys])
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)
