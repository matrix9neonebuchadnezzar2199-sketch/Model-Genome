from __future__ import annotations

import hashlib
import os
import stat
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path


CHUNK = 1 << 20
# これ以下は従来の全ファイル SHA-256。超えた GGUF を毎回読み切ると 24GB を往復する。
FULL_HASH_LIMIT = 64 * 1024 * 1024
_SAMPLE_HEAD_BYTES = 16 * 1024 * 1024
_SAMPLE_MID_BYTES = 8 * 1024 * 1024
_SAMPLE_TAIL_BYTES = 16 * 1024 * 1024


@dataclass
class FileSnapshot:
    path: Path
    size: int
    mtime_ns: int
    sha256: str
    sha256_head: str
    sha256_tail: str


def _sha256_full(path: Path, size: int) -> tuple[str, str, str]:
    """64MiB 以下は 0.5.0 と同じ読み方で SHA-256 する。"""
    h = hashlib.sha256()
    h_head = hashlib.sha256()
    h_tail = hashlib.sha256()
    with path.open("rb") as f:
        if size <= CHUNK * 2:
            data = f.read()
            h.update(data)
            h_head.update(data)
            h_tail.update(data)
        else:
            head = f.read(CHUNK)
            h_head.update(head)
            h.update(head)
            f.seek(size - CHUNK)
            tail = f.read(CHUNK)
            h_tail.update(tail)
            f.seek(0)
            while True:
                block = f.read(CHUNK)
                if not block:
                    break
                h.update(block)
    return h.hexdigest(), h_head.hexdigest(), h_tail.hexdigest()


def _feed(handle, start: int, length: int, *hashers) -> None:
    handle.seek(start)
    remaining = length
    while remaining > 0:
        block = handle.read(min(CHUNK, remaining))
        if not block:
            break
        for hasher in hashers:
            hasher.update(block)
        remaining -= len(block)


def _sha256_sampled(path: Path, size: int) -> tuple[str, str, str]:
    """Boundary digest: head 16MiB + centered 8MiB + tail 16MiB + exact size.

    64MiB 超では先頭・中央・末尾は重ならない。サイズを 8 バイト LE で足すので、
    同じ境界バイト列でも長さが違えばダイジェストが変わる。
    """
    digest = hashlib.sha256()
    head = hashlib.sha256()
    tail = hashlib.sha256()
    mid_at = (size // 2) - (_SAMPLE_MID_BYTES // 2)
    with path.open("rb") as handle:
        _feed(handle, 0, _SAMPLE_HEAD_BYTES, digest, head)
        _feed(handle, mid_at, _SAMPLE_MID_BYTES, digest)
        _feed(handle, size - _SAMPLE_TAIL_BYTES, _SAMPLE_TAIL_BYTES, digest, tail)
    digest.update(struct.pack("<Q", size))
    return digest.hexdigest(), head.hexdigest(), tail.hexdigest()


def _sha256_file(path: Path) -> tuple[str, str, str, str]:
    size = path.stat().st_size
    if size > FULL_HASH_LIMIT:
        sha, head, tail = _sha256_sampled(path, size)
        return sha, head, tail, "sampled_40mb"
    sha, head, tail = _sha256_full(path, size)
    return sha, head, tail, "full"


def assert_safe_path(path: Path) -> None:
    p = path.resolve()
    if not p.is_file():
        raise ValueError("path must be a regular file")
    st = p.stat()
    if stat.S_ISLNK(path.lstat().st_mode):
        raise ValueError("symlinks not allowed")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not a regular file")


@dataclass
class GuardedHandle:
    file_id: str
    path: Path
    fd: int
    before: FileSnapshot

    @classmethod
    def open(cls, path: str | Path) -> GuardedHandle:
        p = Path(path)
        assert_safe_path(p)
        sha, head, tail, _mode = _sha256_file(p)
        st = p.stat()
        before = FileSnapshot(
            path=p,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            sha256=sha,
            sha256_head=head,
            sha256_tail=tail,
        )
        fd = os.open(str(p), os.O_RDONLY)
        return cls(file_id=str(uuid.uuid4()), path=p, fd=fd, before=before)

    def verify_unchanged(self) -> dict:
        """Re-hash the file and report whether size, mtime, and digest still match.

        Returns:
            ``unchanged``, ``before_sha256``, ``after_sha256``, ``size``, and
            ``hash_mode`` (``full`` or ``sampled_40mb`` for the after digest).
        """
        st = self.path.stat()
        sha, head, tail, mode = _sha256_file(self.path)
        after = FileSnapshot(
            path=self.path,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            sha256=sha,
            sha256_head=head,
            sha256_tail=tail,
        )
        ok = (
            after.size == self.before.size
            and after.mtime_ns == self.before.mtime_ns
            and after.sha256 == self.before.sha256
        )
        return {
            "unchanged": ok,
            "before_sha256": self.before.sha256,
            "after_sha256": after.sha256,
            "size": after.size,
            "hash_mode": mode,
        }

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def mmap(self):
        import mmap

        return mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)