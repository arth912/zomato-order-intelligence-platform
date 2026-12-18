"""Serving-image packaging limits (spec E v3, REQ-E-27)."""
from __future__ import annotations

MAX_IMAGE_MIB = 1024          # serving image limit (spec E v3, REQ-E-27)


def image_size_ok(size_bytes: int) -> bool:
    """True when a Docker image of `size_bytes` is under the 1,024 MiB serving-image limit (REQ-E-27)."""
    return size_bytes < MAX_IMAGE_MIB * 2**20
