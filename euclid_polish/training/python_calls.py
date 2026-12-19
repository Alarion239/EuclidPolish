"""Python functions inside endless ``tf.data`` pipelines.

A pipeline fills its buffers in threads of TensorFlow. Every Python function that they run goes through
:data:`PYTHON_CALLS`, so that a script can end while it still holds an iterator.
"""

from __future__ import annotations

import atexit
import math
import threading
import time


class _PythonCalls:
    """Counts the Python functions that ``tf.data`` threads are running, and ends them before Python exits.

    A thread that enters Python while the interpreter is being torn down never comes back, and destroying its
    iterator waits for it. Without this, a script that still holds an endless iterator would hang at its end.
    """

    #: Seconds without a call after which the pipelines count as idle.
    _QUIET = 0.2

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = 0
        self._last_call = -math.inf
        self._closing = False
        atexit.register(self._close)

    def __enter__(self) -> None:
        with self._lock:
            self._last_call = time.monotonic()
            if self._closing:
                raise RuntimeError("Python is shutting down")
            self._running += 1

    def __exit__(self, *_exception: object) -> None:
        with self._lock:
            self._last_call = time.monotonic()
            self._running -= 1

    def _close(self) -> None:
        # The pipelines now see an error instead of data. They stop asking once their buffers hold errors.
        with self._lock:
            self._closing = True
        while self._running or time.monotonic() - self._last_call < self._QUIET:
            time.sleep(0.01)


#: ``with PYTHON_CALLS:`` goes around the body of every Python function in a pipeline.
PYTHON_CALLS = _PythonCalls()
