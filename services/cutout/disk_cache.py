"""A directory of cached files that the server's worker processes share.

Entries are written atomically (temporary file + rename), so a reader never sees
a partial file and two workers writing the same entry is harmless. Reading an
entry touches its mtime; beyond ``max_bytes`` the least recently used entries
are deleted down to 90% of the budget. Each process keeps its own estimate of
the directory's size and re-reads the real size from disk every
``RESCAN_EVERY`` writes (and before evicting), so the estimate follows what the
other workers write.
"""

from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path


class DiskCache:
    RESCAN_EVERY = 32
    KEEP = 0.9                      # evict down to this fraction of max_bytes

    def __init__(self, root: Path, max_bytes: int, suffix: str):
        self.dir = Path(root)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes, self.suffix = max_bytes, suffix
        self.lock = threading.Lock()
        self.writes = 0
        self.evicted = 0
        self.bytes = self._total()

    def path(self, rel: str) -> Path:
        return self.dir / f"{rel}{self.suffix}"

    def has(self, rel: str) -> bool:
        return self.path(rel).exists()

    def get(self, rel: str) -> bytes | None:
        p = self.path(rel)
        try:
            body = p.read_bytes()
        except FileNotFoundError:
            return None
        with contextlib.suppress(FileNotFoundError):   # another worker evicted it meanwhile
            os.utime(p)                                # recently used: evicted last
        return body

    def put(self, rel: str, body: bytes) -> int:
        """Store ``body`` under ``rel``; returns how many entries were evicted."""
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.parent / f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_bytes(body)
        os.replace(tmp, p)
        with self.lock:
            self.bytes += len(body)
            self.writes += 1
            if self.bytes > self.max_bytes or self.writes % self.RESCAN_EVERY == 0:
                self.bytes = self._total()
            return self._evict() if self.bytes > self.max_bytes else 0

    def _entries(self) -> list[tuple[float, int, Path]]:
        out = []
        for p in self.dir.rglob(f"*{self.suffix}"):
            try:
                st = p.stat()
            except FileNotFoundError:                  # evicted by another worker
                continue
            out.append((st.st_mtime, st.st_size, p))
        return out

    def _total(self) -> int:
        return sum(size for _, size, _ in self._entries())

    def _evict(self) -> int:
        entries = sorted(self._entries())
        self.bytes = sum(size for _, size, _ in entries)
        n = 0
        for _, size, p in entries:
            if self.bytes <= self.KEEP * self.max_bytes:
                break
            try:
                p.unlink()
                n += 1
            except FileNotFoundError:
                pass
            self.bytes -= size
        self.evicted += n
        return n
