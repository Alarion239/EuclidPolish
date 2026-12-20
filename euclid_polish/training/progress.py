"""What a training run tells while it goes: the progress bar and the callbacks of its caller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tqdm import tqdm


@dataclass(frozen=True, kw_only=True)
class RunCallbacks:
    """The functions that a run calls.

    Parameters
    ----------
    step : callable, optional
        Called as ``step(step, steps)`` every ``step_every`` steps.
    step_every : int
    validation : callable, optional
        Called after every validation with its row of the log, plus ``total`` and ``saved``.
    warn : callable, optional
        Called with a message when a guard acts or a run resumes.
    """

    step: Callable[[int, int], object] | None = None
    step_every: int = 50
    validation: Callable[[dict[str, Any]], object] | None = None
    warn: Callable[[str], object] | None = None

    def announce(self, message: str) -> None:
        """Print what a guard did, and warn the caller."""
        tqdm.write("  " + message)
        if self.warn is not None:
            self.warn(message)


class Progress:
    """The progress bar of a run, and its step callback.

    A rollback takes the step back, and the steps it undoes are trained again, so the bar can move backwards.

    Parameters
    ----------
    callbacks : RunCallbacks
    start_step, steps : int
        Step at which the run starts, and its last step.
    """

    def __init__(self, callbacks: RunCallbacks, start_step: int, steps: int) -> None:
        self._callbacks = callbacks
        self._start_step = start_step
        self._steps = steps
        self._bar = tqdm(total=steps, initial=start_step, desc="Training", unit="step", ncols=120)

    @property
    def callback_every(self) -> int:
        """Steps between two calls of the step callback, 0 without one."""
        return 0 if self._callbacks.step is None else self._callbacks.step_every

    def advance(self, n: int, step: int) -> None:
        """Move the bar by ``n`` steps to ``step``, and call back if that is due.

        The first step always reports, to show that training has started.
        """
        self._bar.update(n)
        if self._callbacks.step is not None and (
                step == self._start_step + 1 or step % self._callbacks.step_every == 0):
            self._callbacks.step(step, self._steps)

    def move_to(self, step: int) -> None:
        """Set the bar to ``step``, wherever it stands."""
        self._bar.n = max(0, step)
        self._bar.refresh()

    def go_back(self, step: int) -> None:
        """Set the bar to the step of a restored checkpoint, and call back with it."""
        self.move_to(step)
        if self._callbacks.step is not None:
            self._callbacks.step(step, self._steps)

    def show(self, **values: str) -> None:
        """Show these values next to the bar."""
        self._bar.set_postfix(values)

    def close(self) -> None:
        """Leave the bar as it is."""
        self._bar.close()
