"""Machine settings: where the data, checkpoints and notebooks are, and a few switches of this machine.

Science settings, the ones that change pixels or weights, are not here: they are arguments of the functions
and classes that use them, and runs save them. Two of them, the TNG switches of
``euclid_polish.tng.settings.TNGSettings``, still have variables, which :func:`read_flag` reads.

A setting comes from the first of these that gives it:

1. an explicit argument: :func:`settings_context`, or a write to the compatible ``Config`` class;
2. its ``EUCLID_POLISH_*`` environment variable (:data:`VARIABLES`), read at every call;
3. the default of its field in :class:`Settings`.

A data path that was not given explicitly is computed from its root when it is asked for, so a new
``data_dir`` moves every such path.

>>> from euclid_polish import get_settings, settings_context
>>> with settings_context(data_dir="/scratch/data"):
...     get_settings().path("euclid_psf_dir")
'/scratch/data/euclid_psf'

:func:`settings_context` holds for the current thread or asyncio task, and for the tasks that the library
hands to its own worker threads (:class:`ContextThreadPool`). Writes to ``Config`` hold for the whole process,
as class attributes did; they are the only other state of this module.
"""

from __future__ import annotations

import contextvars
import os
import threading
from collections.abc import Callable, Collection, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, TypedDict, Unpack, get_args, get_origin, get_type_hints

from euclid_polish.io.tolerant import as_flag, truthy

#: A release of the Euclid archive that the population calibration can use.
Release = Literal["q1", "dr1"]

#: The data paths: folders and files under the data folder.
DataPath = Literal[
    "cosmos_population_prior_path", "joint_galaxy_population_fit_path", "euclid_population_catalog_path",
    "euclid_population_meta_path", "euclid_phz_pdf_path", "cosmos2025_catalog_path", "default_output_dir",
    "euclid_psf_dir", "vis_dir", "vis_cutouts_dir", "vis_psf_dir", "vis_clean_dir", "vis_dirty_dir",
    "vis_star_positions", "records_dir", "vis_reconstruction_dir", "euclid_inference_dir", "eval_catalog_dir",
    "eval_results_dir", "records_dir_v2", "prov_dir", "star_cutouts_root", "euclid_sky_dir",
    "euclid_archive_fields_dir", "tng_skirt_dir", "fasrc_cache_dir",
]

#: Where each data path is when it is not given: the parts joined onto the data folder.
DATA_PATHS: Mapping[DataPath, tuple[str, ...]] = MappingProxyType({
    "cosmos_population_prior_path": ("population_comparison", "cosmos2025",
                                     "cosmos2025_population_prior.npz"),
    "joint_galaxy_population_fit_path": ("population_comparison", "cosmos2025", "joint_population_fit.json"),
    "euclid_population_catalog_path": ("population_comparison", "euclid_population.csv"),
    "euclid_population_meta_path": ("population_comparison", "euclid_population_meta.json"),
    "euclid_phz_pdf_path": ("population_comparison", "euclid_population_phz_pdf.npz"),
    "cosmos2025_catalog_path": ("COSMOS2025/cosmos2025.fits",),
    "default_output_dir": ("euclid_stars",),
    "euclid_psf_dir": ("euclid_psf",),
    "vis_dir": ("vis",),
    "vis_cutouts_dir": ("vis/cutouts",),
    "vis_psf_dir": ("vis/psf",),
    "vis_clean_dir": ("vis/clean",),
    "vis_dirty_dir": ("vis/dirty",),
    "vis_star_positions": ("vis/star_positions.png",),
    "records_dir": ("images/records",),
    "vis_reconstruction_dir": ("vis/reconstruction",),
    "euclid_inference_dir": ("euclid_inference",),
    "eval_catalog_dir": ("eval_catalogs",),
    "eval_results_dir": ("eval_results",),
    "records_dir_v2": ("images/records_v2",),
    "prov_dir": ("_prov",),
    "star_cutouts_root": ("euclid_stars/cutouts",),
    "euclid_sky_dir": ("euclid_sky",),
    "euclid_archive_fields_dir": ("euclid_sky", "archive_fields"),
    "tng_skirt_dir": ("tng_skirt",),
    "fasrc_cache_dir": ("_fasrc_cache",),
})


class _Paths(Mapping[DataPath, str]):
    """The data paths given explicitly: a mapping that cannot change, so that :class:`Settings` can be hashed,
    copied and pickled."""

    def __init__(self, paths: Mapping[DataPath, str]) -> None:
        self._paths = dict(paths)

    def __getitem__(self, name: DataPath) -> str:
        return self._paths[name]

    def __iter__(self) -> Iterator[DataPath]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __hash__(self) -> int:
        return hash(frozenset(self._paths.items()))

    def __repr__(self) -> str:
        return repr(self._paths)


@dataclass(frozen=True)
class Settings:
    """The machine settings, resolved. Get them with :func:`get_settings`.

    Parameters
    ----------
    data_dir : str
        Root of every data folder: cutouts, PSFs, TFRecords, figures, calibrations.
    checkpoint_dir : str
        Anchor of the checkpoint tree. Its parent folder holds ``ensemble/`` (one folder per network) and
        ``ensemble_registry.json``; nothing is loaded from this folder itself.
    tracking_dir : str
        The lab notebook.
    timetravel_dir : str
        Sandboxes in which old commits run.
    tng_store_dir : str
        Permanent compressed copy of the TNG atlas from which missing files are restored; ``""``: none.
    results_dir : str or None
        Results saved from the image viewers; ``None`` or ``""``: ``viewer_results`` in the data folder.
    nexus_plates_dir : str or None
        NEXUS comparison plates; ``None`` or ``""``: ``output/nexus_comparisons`` in the repository.
    events_path : str or None
        File that a running cluster job writes its progress to; ``None`` or ``""``: none.
    calibration_release : {"q1", "dr1"}
        Release on which the population is calibrated, with outputs in a folder of their own.
    allow_psf_fallback : bool
        Allow a Gaussian PSF for a band without a measured one, and training without rotation pools.
    disable_auto_ssh : bool
        The console does not connect to the cluster when it starts. The tests set it.
    paths : mapping of str to str
        Data paths given explicitly, by name (:data:`DataPath`). The others follow the data folder.

    Examples
    --------
    >>> Settings(data_dir="/data").path("records_dir_v2")
    '/data/images/records_v2'
    >>> Settings(data_dir="/data", paths={"vis_dir": "/tmp/vis"}).path("vis_dir")
    '/tmp/vis'
    """

    data_dir: str = "./data"
    checkpoint_dir: str = "./ckpt/wdsr"
    tracking_dir: str = "./tracking"
    timetravel_dir: str = "./.timetravel"
    tng_store_dir: str = ""
    results_dir: str | None = None
    nexus_plates_dir: str | None = None
    events_path: str | None = None
    calibration_release: Release = "q1"
    allow_psf_fallback: bool = False
    disable_auto_ssh: bool = False
    paths: Mapping[DataPath, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in _FIELD_TYPES:
            _check(name, getattr(self, name))
        for name, value in self.paths.items():
            if name not in DATA_PATHS:
                raise TypeError(f"unknown data path {name!r}; known: {', '.join(DATA_PATHS)}")
            if not isinstance(value, str):
                raise TypeError(f"data path {name} must be a str, got {value!r}")
        object.__setattr__(self, "paths", _Paths(self.paths))

    def path(self, name: DataPath) -> str:
        """The data path ``name``: given explicitly, else under the data folder.

        Examples
        --------
        >>> Settings(data_dir="/d").path("euclid_archive_fields_dir")
        '/d/euclid_sky/archive_fields'
        """
        if name in self.paths:
            return self.paths[name]
        return os.path.join(self.data_dir, *DATA_PATHS[name])


#: The type of each field of :class:`Settings` but ``paths``.
_FIELD_TYPES = {name: kind for name, kind in get_type_hints(Settings).items() if name != "paths"}

#: A folder or file: text, or a :class:`os.PathLike` that is stored as text.
PathValue = str | os.PathLike[str]


class SettingValues(TypedDict, total=False):
    """The values that :func:`settings_context` takes, by name: the fields of :class:`Settings` and the data
    paths (:data:`DataPath`)."""

    data_dir: PathValue
    checkpoint_dir: PathValue
    tracking_dir: PathValue
    timetravel_dir: PathValue
    tng_store_dir: PathValue
    results_dir: PathValue | None
    nexus_plates_dir: PathValue | None
    events_path: PathValue | None
    calibration_release: Release
    allow_psf_fallback: bool
    disable_auto_ssh: bool
    cosmos_population_prior_path: PathValue
    joint_galaxy_population_fit_path: PathValue
    euclid_population_catalog_path: PathValue
    euclid_population_meta_path: PathValue
    euclid_phz_pdf_path: PathValue
    cosmos2025_catalog_path: PathValue
    default_output_dir: PathValue
    euclid_psf_dir: PathValue
    vis_dir: PathValue
    vis_cutouts_dir: PathValue
    vis_psf_dir: PathValue
    vis_clean_dir: PathValue
    vis_dirty_dir: PathValue
    vis_star_positions: PathValue
    records_dir: PathValue
    vis_reconstruction_dir: PathValue
    euclid_inference_dir: PathValue
    eval_catalog_dir: PathValue
    eval_results_dir: PathValue
    records_dir_v2: PathValue
    prov_dir: PathValue
    star_cutouts_root: PathValue
    euclid_sky_dir: PathValue
    euclid_archive_fields_dir: PathValue
    tng_skirt_dir: PathValue
    fasrc_cache_dir: PathValue


#: Every name that :func:`settings_context` and ``Config`` can set: the fields and the data paths.
SETTING_NAMES: tuple[str, ...] = (*_FIELD_TYPES, *DATA_PATHS)


def _check(name: str, value: object) -> None:
    """Raise unless ``value`` is of the type of field ``name``."""
    kind = _FIELD_TYPES[name]
    if get_origin(kind) is Literal:
        if value not in get_args(kind):
            raise ValueError(f"setting {name} must be one of {', '.join(get_args(kind))}, got {value!r}")
    elif not isinstance(value, kind):
        raise TypeError(f"setting {name} must be {_type_name(kind)}, got {value!r}")


def _type_name(kind: object) -> str:
    """``str``, ``bool``, or ``str or None`` for a union."""
    return " or ".join("None" if part is type(None) else getattr(part, "__name__", str(part))
                       for part in (get_args(kind) or (kind,)))


@dataclass(frozen=True)
class Variable:
    """An ``EUCLID_POLISH_*`` environment variable.

    Its value is read as the type of its setting: a text as it is, also when empty; a flag from ``1``,
    ``true``, ``yes``, ``on``, ``1.0`` (or ``0``, ``false``, ``no``, ``off``, empty), in any case; a release
    from ``q1`` or ``dr1`` in any case, empty for the default. Another word is an error that names the
    variable.
    """

    #: Name in the environment.
    name: str
    #: Field of :class:`Settings` it sets; ``None`` for a science switch or a variable that only the
    #: cluster's shell scripts read.
    setting: str | None
    #: What it does, in one line.
    meaning: str
    #: The field of a science setting that it gives the default of, as ``Class.field``, for a switch that
    #: :func:`read_flag` reads where that class is made; ``None`` for the others.
    science: str | None = None


#: Every ``EUCLID_POLISH_*`` variable.
VARIABLES: tuple[Variable, ...] = (
    Variable("EUCLID_POLISH_DATA_DIR", "data_dir", "Root of every data folder"),
    Variable("EUCLID_POLISH_CKPT_DIR", "checkpoint_dir",
             "Its parent holds `ensemble/` and `ensemble_registry.json`"),
    Variable("EUCLID_POLISH_TRACKING_DIR", "tracking_dir", "The lab notebook"),
    Variable("EUCLID_POLISH_TIMETRAVEL_DIR", "timetravel_dir", "Sandboxes of old commits"),
    Variable("EUCLID_POLISH_TNG_STORE_DIR", "tng_store_dir",
             "Permanent compressed copy of the TNG atlas, from which missing files are restored"),
    Variable("EUCLID_POLISH_RESULTS_DIR", "results_dir", "Results saved from the image viewers"),
    Variable("EUCLID_POLISH_NEXUS_PLATES_DIR", "nexus_plates_dir", "NEXUS comparison plates"),
    Variable("EUCLID_POLISH_EVENTS_PATH", "events_path", "File that a running job writes its progress to"),
    Variable("EUCLID_POLISH_CALIBRATION_RELEASE", "calibration_release",
             "`dr1`: fit the population on DR1, with outputs in a folder of their own"),
    Variable("EUCLID_POLISH_ALLOW_PSF_FALLBACK", "allow_psf_fallback",
             "Train and simulate without rotation pools or measured PSFs"),
    Variable("EUCLID_POLISH_DISABLE_AUTO_SSH", "disable_auto_ssh",
             "The console does not connect to the cluster at startup; the tests set it"),
    Variable("EUCLID_POLISH_TNG_REQUIRE_DUST_FREE", None,
             "A TNG galaxy counts only with its dust-free images", science="TNGSettings.require_dust_free"),
    Variable("EUCLID_POLISH_TNG_STAR_MASK", None,
             "Keep dusty TNG light only where there are stars", science="TNGSettings.star_mask"),
    Variable("EUCLID_POLISH_REPO_PATH", None,
             "Checkout on the cluster for `scripts/fasrc_extract_cosmos_population.sbatch`"),
    Variable("EUCLID_POLISH_PYTHON", None,
             "Python on the cluster for `scripts/fasrc_extract_cosmos_population.sbatch`"),
)

#: Explicit values of :func:`settings_context`, for the current thread or task.
_CONTEXT: ContextVar[Mapping[str, object]] = ContextVar("euclid_polish_settings",
                                                       default=MappingProxyType({}))
#: Explicit values written through ``Config``, for the whole process. Replaced, never changed in place.
_process_values: Mapping[str, object] = MappingProxyType({})
_process_lock = threading.Lock()


def get_settings() -> Settings:
    """The machine settings now: explicit values, else the environment, else the defaults.

    Returns
    -------
    Settings
        A new frozen object at every call; changing the environment or a :func:`settings_context` later does
        not change it.

    Raises
    ------
    ValueError
        If any variable holds a word that its setting cannot take; the message names the variable.

    Examples
    --------
    In a shell with ``export EUCLID_POLISH_DATA_DIR=/n/scratch/data``:

    >>> settings = get_settings()
    >>> settings.data_dir, settings.path("euclid_psf_dir")  # doctest: +SKIP
    ('/n/scratch/data', '/n/scratch/data/euclid_psf')
    """
    given = _explicit_values()
    return _settings({**_environment(skip=given), **given})


def _settings_for(setting: str, *, explicit: bool = True) -> Settings:
    """Settings that are right for ``setting``: they read only its variable (and, for a data path, the data
    folder's), so a bad word in another variable does not matter. The ``Config`` facade reads through it.

    With ``explicit=False`` the explicit values are left out: the environment, else the default.
    """
    given = _explicit_values() if explicit else {}
    needed = {"data_dir" if setting in DATA_PATHS else setting}
    return _settings({**_environment(skip=given, only=needed), **given})


def _explicit_values() -> dict[str, object]:
    """The values of the Config writes, overridden by those of the active :func:`settings_context`."""
    return {**_process_values, **_CONTEXT.get()}


@contextmanager
def settings_context(**values: Unpack[SettingValues]) -> Iterator[Settings]:
    """Set some settings until the block ends, in this thread or asyncio task. Blocks nest.

    The worker threads of the library see it, because each task runs in a copy of the context of the thread
    that hands it over (:class:`ContextThreadPool`). A thread that you start yourself, a spawned process and
    the threads of ``tf.data`` do not: there the settings are the environment and the ``Config`` writes. Set
    a variable, or pass the settings on, for such work.

    Parameters
    ----------
    **values
        Fields of :class:`Settings` and data paths (:data:`DataPath`) by name (:class:`SettingValues`). A
        path may be a :class:`os.PathLike`.

    Yields
    ------
    Settings
        The settings inside the block.

    Raises
    ------
    TypeError
        If a name is not a setting, or a value has the wrong type.
    ValueError
        If ``calibration_release`` is not a known release, or a variable holds a bad word (as
        :func:`get_settings`).

    Examples
    --------
    >>> with settings_context(data_dir="/data", vis_dir="/tmp/vis") as settings:
    ...     settings.path("vis_dir"), settings.path("vis_psf_dir")
    ('/tmp/vis', '/data/vis/psf')
    """
    given = {name: _validated(name, value) for name, value in values.items()}
    token = _CONTEXT.set(MappingProxyType({**_CONTEXT.get(), **given}))
    try:
        yield get_settings()
    finally:
        _CONTEXT.reset(token)


class ContextThreadPool(ThreadPoolExecutor):
    """A thread pool that runs each task in a copy of the context of the thread that submits it, so a
    :func:`settings_context` around the submit reaches the task.

    The copy is taken at each submit, not when the pool is made, so a long-lived pool follows its callers;
    :meth:`map` submits through :meth:`submit`. Each task has a copy of its own: what it sets stays there.

    Examples
    --------
    >>> with ContextThreadPool(max_workers=1) as pool, settings_context(data_dir="/scratch/data"):
    ...     pool.submit(lambda: get_settings().data_dir).result()
    '/scratch/data'
    """

    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)


def _validated(name: str, value: object) -> object:
    """``value`` as setting ``name`` stores it: a path as text. Raises if the setting cannot take it."""
    if name not in SETTING_NAMES:
        raise TypeError(f"unknown setting {name!r}; known: {', '.join(SETTING_NAMES)}")
    value = os.fspath(value) if isinstance(value, os.PathLike) else value
    _settings({name: value})
    return value


def variable_of(setting: str) -> str:
    """The name of the environment variable of a setting."""
    for variable in VARIABLES:
        if variable.setting == setting:
            return variable.name
    raise KeyError(f"setting {setting!r} has no environment variable")


def _set_process_value(name: str, value: object) -> object:
    """Set a setting for the whole process, as ``Config`` writes do; returns the value as stored.

    Only the ``Config`` facade uses it: new code sets values with :func:`settings_context`.
    """
    global _process_values
    value = _validated(name, value)
    with _process_lock:
        _process_values = MappingProxyType({**_process_values, name: value})
    return value


def _clear_process_value(name: str) -> None:
    """Forget the value that :func:`_set_process_value` gave a setting. Only the ``Config`` facade uses it."""
    global _process_values
    with _process_lock:
        _process_values = MappingProxyType({key: value for key, value in _process_values.items()
                                            if key != name})


def _settings(values: Mapping[str, object]) -> Settings:
    """Settings with ``values`` by name, fields and data paths mixed; the rest are the defaults."""
    paths = {name: value for name, value in values.items() if name in DATA_PATHS}
    return replace(Settings(), **{name: value for name, value in values.items() if name not in DATA_PATHS},
                   paths=paths)


def _environment(skip: Mapping[str, object], only: Collection[str] | None = None) -> dict[str, object]:
    """The values of the variables that are set, by setting, but for the settings in ``skip``; with
    ``only``, just the settings in it."""
    values: dict[str, object] = {}
    for variable in VARIABLES:
        setting = variable.setting
        if (setting and setting not in skip and (only is None or setting in only)
                and variable.name in os.environ):
            values[setting] = _read(variable.name, setting)
    return values


def read_flag(name: str) -> bool:
    """The switch in the variable ``name`` now: off when it is not set.

    Parameters
    ----------
    name : str
        A variable of :data:`VARIABLES` that holds a flag, such as the TNG switches.

    Raises
    ------
    KeyError
        If ``name`` is not declared in :data:`VARIABLES`.
    ValueError
        If the variable holds a word that is not a flag; the message names the variable.

    Examples
    --------
    In a shell with ``export EUCLID_POLISH_TNG_STAR_MASK=1``:

    >>> read_flag("EUCLID_POLISH_TNG_STAR_MASK")  # doctest: +SKIP
    True
    """
    if not any(variable.name == name for variable in VARIABLES):
        raise KeyError(f"{name} is not an EUCLID_POLISH_* variable of euclid_polish.settings")
    return name in os.environ and _flag(name, os.environ[name])


def _flag(name: str, raw: str) -> bool:
    """The word ``raw`` of the variable ``name`` as a flag."""
    if as_flag(raw) is None and raw.strip() not in ("", "1.0"):
        raise ValueError(f"{name}={raw!r} is not a flag: use 1, true, yes, on (or 1.0) or 0, false, no, "
                         "off or nothing")
    return truthy(raw)


def _read(name: str, setting: str) -> object:
    """The value of the set variable ``name``, as the type of its setting."""
    raw = os.environ[name]
    kind = _FIELD_TYPES[setting]
    if kind is bool:
        return _flag(name, raw)
    if get_origin(kind) is Literal:
        choice = raw.strip().lower() or Settings.__dataclass_fields__[setting].default
        if choice not in get_args(kind):
            raise ValueError(f"{name}={raw!r} is not one of {', '.join(get_args(kind))}")
        return choice
    return raw


__all__ = ["DATA_PATHS", "SETTING_NAMES", "VARIABLES", "ContextThreadPool", "DataPath", "PathValue",
           "Release", "SettingValues", "Settings", "Variable", "get_settings", "read_flag",
           "settings_context"]
