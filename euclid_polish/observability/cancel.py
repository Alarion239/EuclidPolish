"""How a long computation is told to stop."""
from __future__ import annotations


class JobCancelled(BaseException):  # noqa: N818 - public contract name
    """Raised inside a job's thread at its next progress tick after a cancel.

    Derives from :class:`BaseException` (like ``KeyboardInterrupt``) so the
    ``except Exception`` blocks common in job targets cannot swallow it.
    """


__all__ = ["JobCancelled"]
