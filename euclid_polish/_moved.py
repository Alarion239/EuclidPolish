"""Old import paths of moved modules and names.

A module that moves keeps its old dotted path. :class:`MovedFinder` sits first on ``sys.meta_path`` and
answers an import of an old path with the module itself, so the old and the new name give the same object: a
monkeypatch, a private name and a pickle that names the old path all reach the moved code. A package that no
longer exports a name looks it up in :data:`MOVED_NAMES` through :func:`moved_attribute`. Each old name warns
once with a ``DeprecationWarning`` that gives the new one. The warning of an old module path names the line
of an import statement. An import through :func:`importlib.import_module`, a pickle or a patch string names
a line of importlib instead, where the default warning filters hide it. An old name whose new package is not
installed raises a ``ModuleNotFoundError`` that names the distribution to install (:data:`DISTRIBUTIONS`).

The two tables are the only place that lists moves. A move adds one row.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from collections.abc import Mapping, Sequence
from types import CodeType, ModuleType

#: Old dotted prefix -> new prefix. A prefix names a module and everything under it.
MOVED_MODULES: Mapping[str, str] = {
    # The prior models that the scene generator samples are library code; the rest of population is the lab.
    # Without the lab these old paths fail too: their old parent, euclid_polish.population, is the lab's.
    "euclid_polish.population._codec": "euclid_polish.sky.generation.priors._codec",
    "euclid_polish.population.conditional_color_sfr":
        "euclid_polish.sky.generation.priors.conditional_color_sfr",
    "euclid_polish.population.euclid_galaxy_prior": "euclid_polish.sky.generation.priors.euclid_galaxy_prior",
    "euclid_polish.population.magnitude_law": "euclid_polish.sky.generation.priors.magnitude_law",
    # The lab is its own package, euclid_polish_lab, with the same layout; the priors rows above win over the
    # population row because the longest prefix wins.
    **{f"euclid_polish.{name}": f"euclid_polish_lab.{name}" for name in (
        "web", "eval", "studies", "ensemble", "ensemble_registry", "tracking", "noise_assessment",
        "catalog", "cli.main", "cli.menu", "cli.inference_ops", "cli.utils", "population",
        "sky.observation.calibration_release", "sky.generation.cosmos_f814w_prior",
        "sky.observation.q1_fields", "sky.observation.q1_mer_tiles", "io.archive_values", "io.atomic",
        "io.disk", "io.fasrc_cache", "io.fasrc_config", "io.fits_plane", "io.fs_stamp",
        "io.settings_file", "observability.job_log", "observability.resource_advisor",
        "observability.cancel", "observability.stage_timer", "psf.psf_extractor", "psf.fast_epsf",
        "psf.star_clusters", "image.saturation_hole", "image.records", "image.wcs_keywords",
        "tng.atlas_store", "tng.box_light", "tng.properties", "tng.selection", "tng.radius_summary",
        "visualization.population_plates", "visualization.joint_population_fit",
        "visualization.cosmos_population", "visualization.imageset_plot", "visualization.methods",
        "visualization.presentation_style", "training.members", "training.setting_text",
        "training.staging", "training.log_plot", "training.grid_penalty", "provenance.cli")},
}

#: ``(module that no longer has a name, name)`` -> module that has it now.
MOVED_NAMES: Mapping[tuple[str, str], str] = {
    # The ledger of the console's cluster jobs is lab code; the package re-exported it.
    ("euclid_polish.observability", "JobLog"): "euclid_polish_lab.observability.job_log",
    ("euclid_polish.observability", "JobRecord"): "euclid_polish_lab.observability.job_log",
    # The fit settings of the color+SFR forest are lab code; scripts read the censor of the split target here.
    ("euclid_polish.sky.generation.priors.conditional_color_sfr", "COLOR_SFR_SPLIT_CENSOR_LOGSFR"):
        "euclid_polish_lab.population.conditional_color_sfr_fit",
    # The writer of the TNG parameter summary is a lab tool; scripts import it from the manifest module.
    ("euclid_polish.tng.radius_manifest", "write_parameter_summary"): "euclid_polish_lab.tng.radius_summary",
    # The drawing helpers of the interactive menu are lab code; the package re-exported them.
    **{("euclid_polish.visualization", name): "euclid_polish_lab.visualization.methods" for name in (
        "draw_clean_dirty_pair", "draw_clean_image", "draw_cutout", "draw_dirty_image", "draw_psf",
        "draw_star_positions")},
    # The prompt helpers of the interactive menu are lab code; the package re-exported them.
    **{("euclid_polish.cli", name): "euclid_polish_lab.cli.utils" for name in (
        "build_command_args", "print_cancelled", "print_error", "print_header", "print_success",
        "validate_dec", "validate_positive_number", "validate_ra")},
}

#: Top-level package of a new home -> the distribution that installs it. In a checkout, the distribution's
#: project is the folder of the same name, installed together with the library's folder.
DISTRIBUTIONS: Mapping[str, str] = {"euclid_polish_lab": "euclid-polish-lab"}


def _within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


class _AliasLoader(importlib.abc.Loader):
    """Loads an old path as the module of its new path."""

    def __init__(self, target: str) -> None:
        self.target = target
        self._target_spec: importlib.machinery.ModuleSpec | None = None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        module = importlib.import_module(self.target)
        self._target_spec = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # The import system gives the module the spec of the old path; the module keeps its own.
        module.__spec__ = self._target_spec

    def _inspect_loader(self) -> importlib.abc.InspectLoader:
        spec = importlib.util.find_spec(self.target)
        loader = spec.loader if spec is not None else None
        if not isinstance(loader, importlib.abc.InspectLoader):
            raise ImportError(f"{self.target} has no loader that can give its code")
        return loader

    def get_code(self, fullname: str) -> CodeType | None:
        """The code of the new module, so ``python -m <old path>`` runs it."""
        return self._inspect_loader().get_code(self.target)

    def is_package(self, fullname: str) -> bool:
        return self._inspect_loader().is_package(self.target)


class MovedFinder(importlib.abc.MetaPathFinder):
    """Finds an old module path and loads it as the module of its new path.

    Parameters
    ----------
    modules : mapping of str to str
        Old dotted prefix to new prefix. The longest prefix that matches a name on dotted boundaries wins.
    names : mapping of (str, str) to str
        ``(module, name)`` of a name that a module no longer has, to the module that has it now.
    distributions : mapping of str to str, optional
        Top-level package of a new home to the distribution that installs it, named when it is missing.
    """

    def __init__(self, modules: Mapping[str, str], names: Mapping[tuple[str, str], str],
                 distributions: Mapping[str, str] | None = None) -> None:
        self.modules = dict(modules)
        self.names = dict(names)
        self.distributions = dict(distributions or {})
        self._roots = {old.partition(".")[0] for old in self.modules}
        self._warned: set[str] = set()

    def new_path(self, name: str) -> str | None:
        """The new dotted path of ``name``, or None if it did not move."""
        if name.partition(".")[0] not in self._roots:
            return None
        parts = name.split(".")
        for end in range(len(parts), 0, -1):
            new = self.modules.get(".".join(parts[:end]))
            if new is not None:
                return ".".join([new, *parts[end:]])
        return None

    def find_spec(self, fullname: str, path: Sequence[str] | None,
                  target: ModuleType | None = None) -> importlib.machinery.ModuleSpec | None:
        new = self.new_path(fullname)
        if new is None:
            return None
        try:
            new_spec = importlib.util.find_spec(new)
        except ModuleNotFoundError as error:
            # find_spec imports the parents of ``new``. A missing parent is the move's business; a missing
            # dependency that a parent imports raises as itself.
            if error.name is None or not _within(new, error.name):
                raise
            raise self._not_found(fullname, new, new) from error
        if new_spec is None:
            # Raise here, so a file left at the old path is never imported in place of the moved module.
            raise self._not_found(fullname, new, new)
        # Frames: _warn_once, this method, the import system (warnings skip it), then the importing line.
        self._warn_once(fullname, f"{fullname} moved to {new}; import it from there", stacklevel=3)
        return importlib.machinery.ModuleSpec(fullname, _AliasLoader(new), origin=new_spec.origin,
                                              is_package=new_spec.submodule_search_locations is not None)

    def attribute(self, module: str, name: str) -> object:
        """The value of a name that ``module`` no longer has; AttributeError for any other name."""
        home = self.names.get((module, name))
        if home is None:
            # The same error as Python's, so hasattr() and ``from package import submodule`` keep working.
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        # Frames: this method, moved_attribute, the module's __getattr__, then the line that reads the name.
        self._warn_once(f"{module}:{name}", f"{module}.{name} moved to {home}.{name}; import it from there",
                        stacklevel=5)
        try:
            home_module = importlib.import_module(home)
        except ModuleNotFoundError as error:
            if error.name is None or not _within(home, error.name):
                raise
            raise self._not_found(f"{module}.{name}", f"{home}.{name}", home) from error
        return getattr(home_module, name)

    def _not_found(self, old: str, new: str, home: str) -> ModuleNotFoundError:
        """The error for ``old``, whose new path ``new`` is in the missing module ``home``."""
        top = home.partition(".")[0]
        distribution = self.distributions.get(top)
        if distribution is not None and importlib.util.find_spec(top) is None:
            # The checkout form names the library's folder too, so pip never takes either one from an index.
            return ModuleNotFoundError(
                f"{old} moved to {new}, which is not installed: pip install {distribution} "
                f"(from a checkout: pip install . ./{distribution})", name=home)
        return ModuleNotFoundError(f"{old} moved to {new}, which is not found", name=home)

    def _warn_once(self, key: str, message: str, stacklevel: int) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, DeprecationWarning, stacklevel=stacklevel)


FINDER = MovedFinder(MOVED_MODULES, MOVED_NAMES, DISTRIBUTIONS)


def moved_attribute(module: str, name: str) -> object:
    """The value of a name that ``module`` no longer has; a package's ``__getattr__`` returns it.

    Raises
    ------
    AttributeError
        If ``name`` is not a moved name of ``module``.
    """
    return FINDER.attribute(module, name)


def install() -> None:
    """Put :data:`FINDER` first on ``sys.meta_path``, so an old path wins over any file left on disk."""
    if FINDER not in sys.meta_path:
        sys.meta_path.insert(0, FINDER)
