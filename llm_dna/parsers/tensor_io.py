"""Seek + read tensor byte ranges without mmap page-in of entire multi-GB files."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import BinaryIO

_READ_CHUNK = 4 * 1024 * 1024
_FINGERPRINT_SLICE = 64 * 1024


def read_span(fh: BinaryIO, start: int, length: int) -> bytes:
    fh.seek(start)
    return fh.read(length)


def blake2b_streaming(
    fh: BinaryIO,
    start: int,
    end: int,
    *,
    cancel: Callable[[], bool] | None = None,
    on_chunk: Callable[[int], None] | None = None,
) -> str | None:
    """Hash ``[start, end)`` in 4MiB reads. ``cancel`` True returns None.

    ``on_chunk`` receives the byte length of each read, including a short read.
    A callback that raises (for example ``InterruptedError``) aborts immediately.
    """
    if start < 0 or end < start:
        return None
    hasher = hashlib.blake2b(digest_size=16)
    pos = start
    while pos < end:
        if cancel and cancel():
            return None
        nxt = min(pos + _READ_CHUNK, end)
        fh.seek(pos)
        chunk = fh.read(nxt - pos)
        # 読んだ長さを進捗コールバックへ渡す。
        if on_chunk:
            on_chunk(len(chunk))
        if len(chunk) != nxt - pos:
            return None
        hasher.update(chunk)
        pos = nxt
    return hasher.hexdigest()


def fingerprint_3point(fh: BinaryIO, start: int, end: int) -> str | None:
    """Hash head/mid/tail 64KiB plus span length — Stage 1 compare fingerprint.

    A zero-length span (0-element tensor) still gets a digest so two identical
    empty tensors compare equal instead of being reported as modified.
    """
    span = end - start
    if span < 0:
        return None
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(span.to_bytes(8, "little", signed=False))

    def slice_at(off: int) -> bytes:
        off = max(start, min(off, end))
        take = min(_FINGERPRINT_SLICE, end - off)
        return read_span(fh, off, take)

    hasher.update(slice_at(start))
    if span > _FINGERPRINT_SLICE * 2:
        hasher.update(slice_at(start + span // 2))
    hasher.update(slice_at(max(start, end - _FINGERPRINT_SLICE)))
    return hasher.hexdigest()