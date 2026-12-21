"""What the menu and its actions share: menus, common questions, and how an action ends early."""

from __future__ import annotations

import contextlib
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from questionary import select

from euclid_polish.config import Config
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish_lab.cli.utils import print_cancelled, print_error


class StopAction(Exception):
    """The answers do not allow the action to go on; the message says why."""


@dataclass(frozen=True)
class MenuItem:
    """One line of a menu. ``key`` is what a selection returns."""

    key: str
    label: str
    action: Callable[[], None]


# --- menus and actions -------------------------------------------------------------------------------------

def run_menu(question: str, items: Callable[[], Sequence[MenuItem]],
             leave: tuple[str, str] = ("back", "🔙 Back to main menu")) -> None:
    """Show the ``items`` until the user takes ``leave`` (key and label) or presses Escape.

    The items are asked for before every showing, as they can depend on what the last action did.
    """
    while True:
        shown = {item.key: item for item in items()}
        choices = [{"name": item.label, "value": item.key} for item in shown.values()]
        choice = select(question, choices=[*choices, {"name": leave[1], "value": leave[0]}]).ask()
        if choice is None or choice == leave[0]:
            return
        run_action(shown[choice].action)


def run_action(action: Callable[[], None]) -> None:
    """Run one action and say why it stopped, if it did."""
    try:
        action()
    except (StopAction, DamagedFileError) as stop:
        print_error(str(stop))


@contextlib.contextmanager
def report_failure(what: str) -> Iterator[None]:
    """Print an error of the library instead of ending the program; ``what`` is the failed task.

    A damaged file ends the whole action: its message already says what to do.
    """
    try:
        yield
    except (StopAction, DamagedFileError):
        raise
    except Exception as error:
        print_error(f"{what} failed: {error}")
        traceback.print_exc()


# --- answers -----------------------------------------------------------------------------------------------

def ask(prompt: str, default: object) -> str:
    """The answer, or ``default`` for an empty one; ``{}`` in the prompt shows the default."""
    return input(prompt.format(default)).strip() or str(default)


def parsed[Number: (int, float)](convert: Callable[[str], Number], answer: str,
                                 problem: str) -> Number:
    """``answer`` as a number; ``problem`` tells the user what is wrong when it is none."""
    try:
        return convert(answer)
    except ValueError:
        raise StopAction(problem) from None


def require(check: Literal[True] | str) -> None:
    """Stop the action unless a validator of :mod:`euclid_polish_lab.cli.utils` accepted the answer."""
    if check is not True:
        raise StopAction(check)


# --- common questions --------------------------------------------------------------------------------------

def ask_folder(question: str, default: str, label: str = "default") -> str | None:
    """The default folder or a typed one; ``None`` when the user pressed Escape."""
    folder = select(question, choices=[
        {"name": f"{default} ({label})", "value": default},
        {"name": "Custom path...", "value": "custom"},
    ]).ask()
    return input("Enter path: ").strip() if folder == "custom" else folder


def ask_star_folder(question: str = "Select output directory:") -> str:
    """The folder of the star catalog and its cutouts."""
    folder = ask_folder(question, Config.DEFAULT_OUTPUT_DIR)
    if folder is None:
        raise StopAction("Cancelled")
    return folder


def ask_band() -> str | None:
    """The name of a band; ``None``, after a message, when the user pressed Escape."""
    band = select("Select band:", choices=[{"name": b.name, "value": b.name} for b in Config.BANDS]).ask()
    if band is None:
        print_cancelled()
    return band


def ask_vmax() -> float | None:
    """The upper color limit of linear plots; ``None`` scales every image on its own.

    The pixels are electrons, so one limit rarely fits both faint and bright fields.
    """
    answer = input("Upper colour-scale limit for linear plots (default auto): ").strip()
    if not answer:
        return None
    try:
        vmax = float(answer)
    except ValueError:
        vmax = 0.0
    if vmax > 0:
        return vmax
    print("  ⚠️  Invalid value, using default (auto)")
    return None


__all__ = [
    "MenuItem", "StopAction", "ask", "ask_band", "ask_folder", "ask_star_folder", "ask_vmax", "parsed",
    "report_failure", "require", "run_action", "run_menu",
]
