"""Stage TFRecord files onto node-local scratch for fast, contention-free reads.

The shared ``/n/netscratch`` of FASRC is fast in total but contended. Under load the training pipeline waits
for its reads, and the GPU waits for the pipeline. FASRC recommends the node-local ``/scratch`` for such jobs.
Copying the few training records there at the start of a job avoids the shared reads of every epoch.

Without enough local space, :func:`stage_records` says so and returns the original folder, so training runs
from the shared file system. A copy belongs to one run: :func:`exit_on_sigterm` lets a run that the scheduler
stops remove it.
"""
from __future__ import annotations

import errno
import os
import shutil
import signal
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from types import FrameType

#: Space in bytes that a copy leaves free. TensorFlow writes small files to the same disk, and the other jobs
#: of the node use it too.
SPARE_BYTES = 10 * 10 ** 9
#: Bytes copied between two looks at the free space.
_BLOCK_BYTES = 256 * 2 ** 20


@contextmanager
def exit_on_sigterm() -> Iterator[None]:
    """Turn SIGTERM into ``SystemExit(143)`` inside the block, so that ``finally`` clauses run.

    SLURM sends SIGTERM at the time limit, on a cancellation and before a requeue. Python would otherwise end
    at once and leave the copied records on the node.
    """
    def leave(signum: int, frame: FrameType | None) -> None:
        raise SystemExit(128 + signum)

    before = signal.signal(signal.SIGTERM, leave)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def local_scratch_base() -> str:
    """Best node-local scratch base.

    Prefer ``$TMPDIR`` (SLURM points it at a per-job local dir on FASRC), then
    ``/scratch`` (the documented node-local store), then the system temp dir so
    this is harmless off-cluster.
    """
    for base in (os.environ.get("TMPDIR"), "/scratch"):
        if base and os.path.isdir(base) and os.access(base, os.W_OK):
            return base
    return tempfile.gettempdir()


def _copy(source: str, target: str) -> None:
    """Copy a file, and stop with an :class:`OSError` when less than :data:`SPARE_BYTES` stay free.

    Runs that start together on a node each find it empty, so a look before the copy is not enough.
    """
    with open(source, "rb") as original, open(target, "wb") as copy:
        while block := original.read(_BLOCK_BYTES):
            if shutil.disk_usage(os.path.dirname(target)).free < SPARE_BYTES + len(block):
                raise OSError(errno.ENOSPC, "other runs have filled the disk meanwhile")
            copy.write(block)
    shutil.copystat(source, target)


def stage_records(
    records_dir: str,
    names: Sequence[str],
    *,
    on_log: Callable[[str], None] = print,
) -> str:
    """Copy ``<records_dir>/<name>.tfrecord`` for each name to node-local scratch, all or none.

    Parameters
    ----------
    records_dir : str
    names : sequence of str
        The records that training will read.
    on_log : callable
        Gets one line: what was copied, or why nothing was.

    Returns
    -------
    str
        The folder that training should read from: a new local one, which the caller deletes when training
        ends, or ``records_dir`` if the copy would leave less than :data:`SPARE_BYTES` free, or fails.

    Raises
    ------
    FileNotFoundError
        If a record file does not exist.
    """
    sources = [os.path.join(records_dir, f"{name}.tfrecord") for name in names]
    missing = [path for path in sources if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"no record file {', '.join(missing)}: generate the records first, or name "
                                "the folder that holds them")

    base = local_scratch_base()
    needed, free = sum(os.path.getsize(path) for path in sources), shutil.disk_usage(base).free
    if free < needed + SPARE_BYTES:
        on_log(f"⚠ could not stage records to {base} ({needed / 1e9:.1f} GB needed, "
               f"{free / 1e9:.1f} GB free); reading from {records_dir}")
        return records_dir
    try:
        local_dir = tempfile.mkdtemp(prefix="euclid_records_", dir=base)
    except OSError as e:
        on_log(f"⚠ node-local scratch unavailable ({e}); "
               f"reading records from {records_dir}")
        return records_dir

    total_bytes = 0
    try:
        for src in sources:
            dst = os.path.join(local_dir, os.path.basename(src))
            _copy(src, dst)
            total_bytes += os.path.getsize(dst)
    except OSError as e:                            # e.g. no space left on device
        shutil.rmtree(local_dir, ignore_errors=True)
        on_log(f"⚠ could not stage records to {base} ({e}); "
               f"reading from {records_dir}")
        return records_dir
    except BaseException:                           # stopped in the middle of a copy
        shutil.rmtree(local_dir, ignore_errors=True)
        raise

    on_log(f"  ✓ staged {len(sources)} record file(s) "
           f"({total_bytes / 1e9:.2f} GB) → {local_dir}")
    return local_dir
