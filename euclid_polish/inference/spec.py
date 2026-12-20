"""What a trained model expects and what it returns.

:class:`ModelSpec` is stored next to the weights as ``polish.json``. This
module imports without TensorFlow; recovering a spec from a TensorFlow
checkpoint that has no ``polish.json`` is the job of
:mod:`euclid_polish.inference.checkpoint`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Self

from euclid_polish.io.damaged import DamagedFileError
from euclid_polish.training.kinds import EUCLID_POLISH, RetiredError, network_kind

#: The file a model folder keeps its spec in.
SPEC_FILENAME = "polish.json"
SCHEMA_VERSION = 1
OUTPUTS = ("electrons", "stretched")
#: Keys ``polish.json`` may hold besides the spec: the weights file of an
#: exported folder and its checksum (:mod:`euclid_polish.inference.export`).
FOLDER_KEYS = ("weights",)

_TUPLE_FIELDS = ("bands_in", "bands_out", "knees_e", "learned_knee_bounds_e", "zeropoints_ab")


@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    """The inputs, outputs and network shape of one trained model.

    Parameters
    ----------
    bands_in : tuple of str
        Bands the model reads, in channel order.
    bands_out : tuple of str
        Bands the model returns, in channel order.
    num_res_blocks : int
        Residual blocks in the trunk.
    scale : int
        Output pixels per input pixel along each axis.
    num_filters : int
        Feature maps in the trunk.
    expansion : int
        Widening factor inside a residual block.
    knees_e : tuple of float
        Electrons. The input is stretched as ``asinh(x / q)`` at every knee
        ``q``, and the stretched copies are stacked on the channel axis.
        POLISH has one knee, EuclidPOLISH several.
    output : {"electrons", "stretched"}
        What the network itself returns. ``"electrons"``, for EuclidPOLISH: its
        last layer is a learned knee, so nothing is left to undo.
        ``"stretched"``, for POLISH: an image in the stretch of the input.
    output_knee_e : float or None
        Electrons. The input knee for ``"stretched"``, ``None`` for
        ``"electrons"``.
    learned_knee_bounds_e : (float, float) or None
        Electrons. Range of the learned knee; set only for
        ``output="electrons"``.
    pixel_scale_arcsec : float
        Input pixel scale, arcsec/pixel.
    zeropoints_ab : tuple of float or None
        AB magnitude, per input band, of a source that gives one electron over
        the exposure stack. The network is not linear in flux, so its input
        has to be on the electron scale it was trained on. ``None`` if unknown.
    zeropoints_assumed : bool
        ``True`` when the model did not record ``zeropoints_ab`` and the
        values are the library's current ones.
    artifact_mask : str or None
        Version of the single-band NISP artifact mask that the training input
        went through, and that inference repeats. ``None``: no mask.
    target_fwhm_arcsec : float or None
        FWHM of the Gaussian that the training targets were convolved with.
        ``None`` if unknown.
    schema_version : int
        Version of this description.

    Examples
    --------
    >>> spec = ModelSpec(bands_in=("VIS",), bands_out=("VIS",), num_res_blocks=8)
    >>> spec.margin
    10
    >>> ModelSpec.from_json(spec.to_json()) == spec
    True
    """

    bands_in: tuple[str, ...]
    bands_out: tuple[str, ...]
    num_res_blocks: int
    scale: int = 2
    num_filters: int = 32
    expansion: int = 6
    knees_e: tuple[float, ...] = (100.0,)
    output: str = "stretched"
    output_knee_e: float | None = 100.0
    learned_knee_bounds_e: tuple[float, float] | None = None
    pixel_scale_arcsec: float = 0.10
    zeropoints_ab: tuple[float, ...] | None = None
    zeropoints_assumed: bool = False
    artifact_mask: str | None = None
    target_fwhm_arcsec: float | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in _TUPLE_FIELDS:
            value = getattr(self, name)
            if isinstance(value, str):
                raise ValueError(f"{name} must be a sequence, got the string {value!r}")
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        self._check_network()
        self._check_stretch()
        if self.zeropoints_ab is not None and len(self.zeropoints_ab) != len(self.bands_in):
            raise ValueError(f"zeropoints_ab has {len(self.zeropoints_ab)} values "
                             f"for {len(self.bands_in)} input bands {self.bands_in}")

    def _check_network(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"model spec has schema_version {self.schema_version!r}; this version of "
                             f"euclid_polish reads {SCHEMA_VERSION}")
        for name in ("scale", "num_res_blocks", "num_filters", "expansion"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not (math.isfinite(self.pixel_scale_arcsec) and self.pixel_scale_arcsec > 0):
            raise ValueError(f"pixel_scale_arcsec must be positive, got {self.pixel_scale_arcsec!r}")
        for name in ("bands_in", "bands_out"):
            bands = getattr(self, name)
            if not bands or len(set(bands)) != len(bands):
                raise ValueError(f"{name} must name at least one band, each once; got {bands!r}")

    def _check_stretch(self) -> None:
        if not self.knees_e or any(not (math.isfinite(q) and q > 0) for q in self.knees_e):
            raise ValueError(f"knees_e must be positive electron counts, got {self.knees_e!r}")
        if self.output == "heads":
            raise RetiredError("output='heads', one image per knee,")
        if self.output not in OUTPUTS:
            raise ValueError(f"output must be one of {OUTPUTS}, got {self.output!r}")
        learned = self.kind == EUCLID_POLISH
        if learned != (self.learned_knee_bounds_e is not None) or learned != (self.output_knee_e is None):
            raise ValueError("output='electrons' needs learned_knee_bounds_e and no output_knee_e, the "
                             f"other outputs the reverse; got output={self.output!r}, "
                             f"output_knee_e={self.output_knee_e!r}, "
                             f"learned_knee_bounds_e={self.learned_knee_bounds_e!r}")
        if not learned and self.output_knee_e != self.knees_e[0]:
            raise ValueError(f"output_knee_e must be the input knee {self.knees_e[0]!r}, "
                             f"got {self.output_knee_e!r}")

    @property
    def kind(self) -> str:
        """str : ``"POLISH"`` or ``"EuclidPOLISH"``."""
        return network_kind(len(self.knees_e), learned_output_knee=self.output == "electrons")

    @property
    def margin(self) -> int:
        """int : Reach of the network, in input pixels.

        An output pixel depends on no input pixel further away than this: one
        pixel per residual block, one for the first convolution and one for
        the last.
        """
        return self.num_res_blocks + 2

    @property
    def output_scale_arcsec(self) -> float:
        """float : Output pixel scale, arcsec/pixel."""
        return self.pixel_scale_arcsec / self.scale

    def to_dict(self) -> dict[str, Any]:
        """Return the spec as plain JSON types, in field order."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return {name: list(v) if isinstance(v, tuple) else v for name, v in values.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Build a spec from :meth:`to_dict` output or from a ``polish.json``.

        Raises
        ------
        ValueError
            For an unknown key, a missing one, or values that do not fit
            together.
        """
        if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise ValueError(f"model spec has schema_version {data['schema_version']!r}; this version of "
                             f"euclid_polish reads {SCHEMA_VERSION}")
        known = {f.name for f in fields(cls)}
        values = {key: value for key, value in data.items() if key not in FOLDER_KEYS}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown model spec keys {unknown}; known keys are {sorted(known)}")
        missing = [name for name in ("bands_in", "bands_out", "num_res_blocks") if name not in values]
        if missing:
            raise ValueError(f"model spec lacks {missing}")
        return cls(**values)

    def to_json(self) -> str:
        """Return the spec as a JSON object."""
        return json.dumps(self.to_dict(), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Build a spec from :meth:`to_json` output or ``polish.json`` text."""
        return cls.from_dict(json.loads(text))

    def save(self, folder: str | Path) -> Path:
        """Write ``polish.json`` into a checkpoint folder and return its path.

        An exported folder, whose ``polish.json`` also describes the weights
        file, is written by ``SuperResolver.save_pretrained``.
        """
        path = Path(folder) / SPEC_FILENAME
        path.write_text(self.to_json())
        return path


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON file that holds one object; a :class:`DamagedFileError`, which is a ValueError, if it does
    not."""
    repair = "Correct the file or restore a copy of it"
    try:
        data = json.loads(path.read_text())
    except ValueError as error:
        raise DamagedFileError(f"{path} is not valid JSON: {error}. {repair}") from error
    if not isinstance(data, dict):
        raise DamagedFileError(f"{path} must hold a JSON object, got {type(data).__name__}. {repair}")
    return data
