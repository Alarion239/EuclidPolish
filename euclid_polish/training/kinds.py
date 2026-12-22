"""The two networks of the library, and the settings of those it had before.

POLISH reads and returns its images in one stretch. EuclidPOLISH reads the image stretched at several knees
and returns electrons, through an output knee that it learns for every band.
:class:`~euclid_polish.training.settings.NetworkSettings` says which one a set of settings describes.

This module needs only the standard library.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

POLISH = "POLISH"
EUCLID_POLISH = "EuclidPOLISH"

#: The losses each kind can train with, its default first. That of EuclidPOLISH is taken of every band at
#: every knee, and the results are combined with equal weight.
LOSSES = {POLISH: ("l1", "l2"), EUCLID_POLISH: ("l2",)}

#: The value of ``scored_knees`` for which the loss scores, in every band, one of the knees below the floor.
ONE_BELOW_FLOOR = "one_below_floor"

#: The last commit with the networks and settings that are gone.
LAST_COMMIT = "e9d992d4"

#: Setting that is gone -> the one value it has for both networks. Command lines, ``--member-spec`` entries
#: and ``origin.json`` files may still hold that value.
RETIRED: dict[str, Any] = {
    "knee_loss": "balanced",
    "loss_knees": None,
    "knee_tilt": 0.0,
    "loss_knee_weights": None,
    "lupton_loss": False,
    "isotropy_per_batch": False,
    "brightness_consistency": False,
    "noise_aug": 0.0,
    "bootstrap": None,
    "starless": False,
}
#: The ``knee_loss`` of every network that older versions did not tell otherwise. With one knee it does
#: nothing, so their recipes of POLISH hold it.
PLAIN_KNEE_LOSS = "plain"
#: Values of ``loss`` that are gone.
RETIRED_LOSSES = ("l3", "mse", "berhu")


class RetiredError(ValueError):
    """A network, a loss or a setting that this version no longer has."""

    def __init__(self, what: str) -> None:
        super().__init__(f"{what} is no longer supported; commit {LAST_COMMIT} is the last version that can "
                         "use it")


def network_kind(n_knees: int, *, learned_output_knee: bool) -> str:
    """Return ``POLISH`` or ``EUCLID_POLISH``.

    Parameters
    ----------
    n_knees : int
        Knees the input is stretched at.
    learned_output_knee : bool
        Whether the network returns electrons through learned output knees.

    Raises
    ------
    RetiredError
        For several input knees without learned output knees.
    ValueError
        For learned output knees with one input knee.
    """
    if learned_output_knee and n_knees < 2:
        raise ValueError("a learned output knee (learn_output_knee) needs several input knees (asinh_knees)")
    if n_knees > 1 and not learned_output_knee:
        raise RetiredError("a network with several input knees (asinh_knees) and no learned output knee "
                           "(learn_output_knee)")
    return EUCLID_POLISH if learned_output_knee else POLISH


def loss_for(kind: str, loss: str | None) -> str:
    """Return the loss that a network of ``kind`` trains with if ``loss`` is asked for; None: its default.

    Raises
    ------
    RetiredError
        For a loss that the kind no longer has.
    ValueError
        For a name that is no loss.
    """
    names = LOSSES[kind]
    if loss is None:
        return names[0]
    if loss in RETIRED_LOSSES:
        raise RetiredError(f"loss={loss!r}")
    if loss not in LOSSES[POLISH]:
        raise ValueError(f"loss must be one of {names}, got {loss!r}")
    if loss not in names:
        raise RetiredError(f"loss={loss!r} for {kind}, which trains with {names[0]!r},")
    return loss


def check_retired(name: str, value: Any, *, knees: Collection[float] | None = None) -> None:
    """Raise a :class:`RetiredError` if the retired setting ``name`` has another value than its last one.

    ``knees`` are the ``asinh_knees`` of the network. :data:`PLAIN_KNEE_LOSS` is refused for several only: how
    the knees are combined says nothing about a network with one.
    """
    if name == "knee_loss" and value == PLAIN_KNEE_LOSS and len(knees or ()) <= 1:
        return
    off = not RETIRED[name]
    if value != RETIRED[name] and not (off and (value is None or value in (0, "", [], ()))):
        raise RetiredError(f"{name}={value!r}")


def without_retired(settings: Mapping[str, Any], *, knees: Collection[float] | None) -> dict[str, Any]:
    """Return ``settings`` without those that are gone, after checking them.

    Parameters
    ----------
    settings : mapping
    knees : collection of float or None
        ``asinh_knees`` of the network, for :func:`check_retired`.

    Raises
    ------
    RetiredError
        If one of them has another value than :data:`RETIRED` allows.
    """
    settings = dict(settings)
    for name in RETIRED.keys() & settings.keys():
        check_retired(name, settings[name], knees=knees)
    return {name: value for name, value in settings.items() if name not in RETIRED}
