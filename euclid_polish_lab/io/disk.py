"""Free-space checks for jobs that write large products."""
from __future__ import annotations

import shutil
from pathlib import Path

#: Free space a job must leave on the data disk after its outputs.
MIN_FREE_BYTES = 5 * 1024 ** 3


class DiskSpaceError(ValueError):
    """A job's outputs would not fit on the data disk.

    Parameters
    ----------
    message : str
        What was refused and why, for the user.
    needed : int, bytes
        Size of the refused outputs.
    free : int, bytes
        Free space when the job was refused.
    """

    def __init__(self, message: str, *, needed: int, free: int) -> None:
        super().__init__(message)
        self.needed = int(needed)
        self.free = int(free)


def free_bytes(path: Path | str) -> int:
    """Free bytes on the file system holding ``path``.

    A path that does not exist yet is measured at its nearest existing ancestor.
    """
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


__all__ = ["MIN_FREE_BYTES", "DiskSpaceError", "free_bytes"]
