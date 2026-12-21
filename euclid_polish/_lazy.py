"""Lazy package namespaces.

A package ``__init__`` lists what it exports and which submodule defines it. The submodule is imported when
one of its names is first used, so importing a package costs nothing and never pulls in a dependency the
caller does not need.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from types import ModuleType
from typing import Any

#: Optional top-level module -> the extra of ``euclid-polish`` that installs it.
EXTRA_FOR_MODULE: Mapping[str, str] = {
    "tensorflow": "tensorflow",
    "tensorflow_probability": "tensorflow",
    "tf_keras": "tensorflow",
    "cv2": "simulate",
    "lenstronomy": "simulate",
    "matplotlib": "plot",
}


def install_hint(extra: str) -> str:
    """The command that installs ``extra``; in a checkout, pip takes the library from its folder."""
    return f"pip install 'euclid-polish[{extra}]' (from a checkout: pip install '.[{extra}]')"


def attach(
    module_name: str, exports: Mapping[str, Sequence[str]]
) -> tuple[Callable[[str], Any], Callable[[], list[str]], list[str]]:
    """Build the ``__getattr__``, ``__dir__`` and ``__all__`` of a lazy package.

    Parameters
    ----------
    module_name : str
        ``__name__`` of the package.
    exports : mapping of str to sequence of str
        Submodule, relative to the package, to the names taken from it. As in a relative import, one leading
        dot climbs to the parent package. A name may also be a submodule of the submodule.

    Returns
    -------
    getattr_ : callable
        Resolves an exported name and stores it on the package, so later lookups are plain attribute reads.
    dir_ : callable
        Lists the exported names next to the ones already loaded.
    all_ : list of str
        The exported names, in the order given.

    Raises
    ------
    ValueError
        If two submodules export the same name.

    Examples
    --------
    >>> __getattr__, __dir__, __all__ = attach(__name__, {"core": ["Image"]})  # doctest: +SKIP
    """
    source: dict[str, str] = {}
    for submodule, names in exports.items():
        for name in names:
            if name in source:
                raise ValueError(f"{module_name} exports {name!r} from {source[name]!r} and {submodule!r}")
            source[name] = submodule

    def getattr_(name: str) -> Any:
        if name not in source:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        try:
            value = _import_name(import_module(f".{source[name]}", module_name), name)
        except ModuleNotFoundError as exc:
            extra = EXTRA_FOR_MODULE.get((exc.name or "").partition(".")[0])
            if extra is None:
                raise
            message = f"{module_name}.{name} needs {exc.name!r}: {install_hint(extra)}"
            raise ModuleNotFoundError(message, name=exc.name) from exc
        setattr(sys.modules[module_name], name, value)
        return value

    def dir_() -> list[str]:
        return sorted({*vars(sys.modules[module_name]), *source})

    return getattr_, dir_, list(source)


def _import_name(module: ModuleType, name: str) -> Any:
    """Return what ``from module import name`` would bind: an attribute, else a submodule."""
    if hasattr(module, name):
        return getattr(module, name)
    return import_module(f".{name}", module.__name__)
