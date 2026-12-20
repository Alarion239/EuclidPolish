"""A cache bounded by the bytes it holds."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator


class LRUByteCache[Value]:
    """Keeps the most recently used values, up to ``max_bytes`` in total.

    A value larger than the whole cache is not stored.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.nbytes = 0
        self._entries: OrderedDict[tuple, tuple[Value, int]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[tuple]:
        return iter(self._entries)

    def get(self, key: tuple) -> Value | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key: tuple, value: Value, nbytes: int) -> list[tuple]:
        """Store a value whose key is not in the cache; returns the keys that made room for it."""
        evicted: list[tuple] = []
        if nbytes > self.max_bytes:
            return evicted
        while self._entries and self.nbytes + nbytes > self.max_bytes:
            oldest = next(iter(self._entries))
            self.discard(oldest)
            evicted.append(oldest)
        self._entries[key] = (value, int(nbytes))
        self.nbytes += int(nbytes)
        return evicted

    def discard(self, key: tuple) -> None:
        self.nbytes -= self._entries.pop(key)[1]

    def clear(self) -> None:
        self._entries.clear()
        self.nbytes = 0
