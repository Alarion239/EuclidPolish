"""A trained model as a function: :class:`SuperResolver`, and :func:`load_model` to find one."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Self, overload

import numpy as np
from astropy.nddata import CCDData
from astropy.units import Quantity
from tf_keras.models import Model

from euclid_polish.config import Config
from euclid_polish.image import Image, Role
from euclid_polish.image.units import electron_array
from euclid_polish.inference.checkpoint import checkpoint_weights, read_model_spec
from euclid_polish.inference.export import is_portable, read_portable, write_portable
from euclid_polish.inference.network import assign_weights, build_network, named_variables
from euclid_polish.inference.preprocess import check_artifact_mask, prepare_input
from euclid_polish.inference.spec import ModelSpec
from euclid_polish.inference.tiling import apply_tiled, average_orientations, smallest_tile
from euclid_polish.training.inference import reconstruct

logger = logging.getLogger(__name__)

#: ``load_model`` name of the model that the lab's registry points to.
PRODUCTION = "production"
#: File of the lab's registry, next to the folder that holds the models.
REGISTRY_FILENAME = "ensemble_registry.json"
MEMBERS_FOLDER = "ensemble"

#: ``tile="auto"``: largest side, in input pixels, that runs in one piece (about 1.6 GB of memory).
AUTO_WHOLE_PIXELS = 1024
#: ``tile="auto"``: side of the tiles for larger images.
AUTO_TILE_PIXELS = 512

#: Relative tolerance on the input pixel scale. Scales measured from a WCS scatter by far less.
_SCALE_TOLERANCE = 0.01


class SuperResolver:
    """A trained super-resolution model.

    Use :meth:`from_pretrained` or :func:`load_model` to get one. Calling it neither writes files nor changes
    the model.

    Parameters
    ----------
    spec : ModelSpec
        What the model expects and returns.
    network : tf_keras Model
        The network that ``spec`` describes, with its trained weights.

    Examples
    --------
    >>> model = SuperResolver.from_pretrained("path/to/model")  # doctest: +SKIP
    >>> model.bands  # doctest: +SKIP
    ('VIS', 'Y_E', 'J_E', 'H_E')
    >>> sr = model(cube)  # (H, W, 4) electrons -> (2 H, 2 W, 4) electrons  # doctest: +SKIP
    """

    def __init__(self, spec: ModelSpec, network: Model) -> None:
        check_artifact_mask(spec)
        self.spec = spec
        self._network = network

    @classmethod
    def from_pretrained(cls, path: str | os.PathLike[str]) -> Self:
        """Load a model from a folder.

        Parameters
        ----------
        path : path
            A folder written by :meth:`save_pretrained`, or a TensorFlow checkpoint folder of a training
            run, including its ``loss_best``, ``final`` and ``milestones/step_*`` folders.

        Returns
        -------
        SuperResolver

        Raises
        ------
        FileNotFoundError
            If ``path`` holds no model.
        ValueError
            If the weights do not fit their description, or an older checkpoint cannot be described.
        """
        folder = Path(path)
        if is_portable(folder):
            spec, weights = read_portable(folder)
            network = build_network(spec)
        else:
            spec = read_model_spec(folder)
            network = build_network(spec)
            weights = checkpoint_weights(folder, network)
        assign_weights(network, weights, str(folder))
        model = cls(spec, network)
        logger.info("loaded %r from %s", model, folder)
        return model

    def save_pretrained(self, path: str | os.PathLike[str]) -> Path:
        """Write the model as a small portable folder.

        The folder gets ``polish.json`` (the spec and the SHA-256 checksum of the weights) and
        ``weights.npz``, without any training state.

        Parameters
        ----------
        path : path
            Folder to write; created if needed.

        Returns
        -------
        Path
            The folder.

        Raises
        ------
        FileExistsError
            If ``path`` holds a training checkpoint.
        """
        return write_portable(Path(path), self.spec, self._weights())

    def _weights(self) -> dict[str, np.ndarray]:
        return {name: variable.numpy() for name, variable in named_variables(self._network).items()}

    def __reduce__(self) -> tuple[Any, ...]:
        # A Keras network does not survive pickle and deepcopy; its named weights do.
        return _rebuild, (type(self), self.spec, self._weights())

    @property
    def bands(self) -> tuple[str, ...]:
        """tuple of str : Input bands, in the channel order of an array input."""
        return self.spec.bands_in

    @property
    def scale(self) -> int:
        """int : Output pixels per input pixel along each axis."""
        return self.spec.scale

    @property
    def num_parameters(self) -> int:
        """int : Trained numbers in the network."""
        return sum(int(np.prod(weight.shape)) for weight in self._network.trainable_weights)

    def __repr__(self) -> str:
        spec = self.spec
        outputs = "" if spec.bands_out == spec.bands_in else f" -> {','.join(spec.bands_out)}"
        return (f"SuperResolver({','.join(spec.bands_in)}{outputs}, x{spec.scale}, "
                f"{spec.pixel_scale_arcsec:g} -> {spec.output_scale_arcsec:g} arcsec/pixel, "
                f"{spec.num_res_blocks} blocks)")

    @overload
    def __call__(self, image: Image, *, tile: int | str | None = ..., tta: str | None = ...) -> Image: ...
    @overload
    def __call__(self, image: np.ndarray | Quantity | CCDData, *, tile: int | str | None = ...,
                 tta: str | None = ...) -> np.ndarray: ...

    def __call__(self, image: Image | np.ndarray | Quantity | CCDData, *, tile: int | str | None = "auto",
                 tta: str | None = None) -> Image | np.ndarray:
        """Super-resolve one observation.

        Pixels that are NaN or infinite count as missing and enter the model as 0, the value that blank
        pixels have in training.

        Parameters
        ----------
        image : Image or ndarray, shape (H, W, C)
            Electrons summed over the exposure stack. An :class:`~euclid_polish.image.Image` may hold its
            bands in any order, and may hold more than the model reads. An array must hold exactly the
            bands of :attr:`bands`, in that order; ``(H, W)`` is accepted for a model that reads one band.
            An astropy ``Quantity`` or ``CCDData`` must be convertible to electrons, and comes back as a
            plain array. Masked pixels count as missing.
        tile : {"auto"}, int or None
            Largest side, in input pixels, that runs in one piece. Tiles overlap by the reach of the
            network, so the result does not depend on this, up to rounding; it bounds the memory. ``"auto"``
            cuts images of more than 1024 pixels on a side into tiles of 512. ``None`` never cuts.
        tta : {None, "d4"}
            ``"d4"`` averages the results of the eight flips and quarter turns of the input, at eight times
            the cost.

        Returns
        -------
        Image or ndarray of float32, shape (scale * H, scale * W, C_out)
            Electrons per output pixel, of the same type as ``image``; ``(scale * H, scale * W)`` for an
            ``(H, W)`` array. An Image comes back with role ``sr``, the finer pixel scale and WCS, and the
            ``index`` and ``subset`` of the input.

        Raises
        ------
        ValueError
            If a band is missing, the pixel scale is not the one of the model, the unit is not electrons,
            or an argument has an unknown value.
        """
        self._check_tile(tile)
        if tta not in (None, "d4"):
            raise ValueError(f"tta must be None or 'd4', got {tta!r}")
        if isinstance(image, Image):
            return self._sr_image(image, self._predict(self._image_cube(image), tile, tta))
        cube = np.asarray(electron_array(image, what="image"), dtype=np.float32)
        flat = cube.ndim == 2
        result = self._predict(self._checked_cube(cube[..., np.newaxis] if flat else cube), tile, tta)
        return result[..., 0] if flat and result.shape[-1] == 1 else result

    def _check_tile(self, tile: int | str | None) -> None:
        if tile is None or tile == "auto":
            return
        if isinstance(tile, bool) or not isinstance(tile, int | np.integer):
            raise ValueError(f"tile must be 'auto', None or a number of pixels, got {tile!r}")
        smallest = smallest_tile(self.spec.margin)
        if tile < smallest:
            raise ValueError(f"tile must be at least {smallest} pixels, because this network reaches "
                             f"{self.spec.margin} pixels to every side; got {tile}")

    def _image_cube(self, image: Image) -> np.ndarray:
        """The bands of the model, by name, after checking the pixel scale."""
        missing = [band for band in self.bands if band not in image.band_names]
        if missing:
            raise ValueError(f"the model reads the bands {self.bands}; the image has {image.band_names}, "
                             f"without {', '.join(missing)}")
        expected = self.spec.pixel_scale_arcsec
        if not math.isclose(image.pixel_scale_arcsec, expected, rel_tol=_SCALE_TOLERANCE):
            raise ValueError(f"the model reads images with {expected:g} arcsec/pixel, got "
                             f"{image.pixel_scale_arcsec:g}")
        channels = [image.band_names.index(band) for band in self.bands]
        return self._checked_cube(np.asarray(image.data[..., channels], dtype=np.float32))

    def _checked_cube(self, cube: np.ndarray) -> np.ndarray:
        if cube.ndim != 3 or cube.shape[-1] != len(self.bands) or 0 in cube.shape:
            raise ValueError(f"expected an array of shape (H, W, {len(self.bands)}) with the bands "
                             f"{self.bands}, got shape {cube.shape}")
        return cube

    def _predict(self, cube: np.ndarray, tile: int | str | None, tta: str | None) -> np.ndarray:
        cube = prepare_input(cube, self.spec)
        side = max(cube.shape[:2])
        if tile is None or (tile == "auto" and side <= AUTO_WHOLE_PIXELS):
            pixels = side
        else:
            pixels = AUTO_TILE_PIXELS if tile == "auto" else int(tile)

        def predict(part: np.ndarray) -> np.ndarray:
            if side <= pixels:
                return self._forward(part)
            return apply_tiled(self._forward, part, scale=self.scale, tile=pixels, margin=self.spec.margin)

        return average_orientations(predict, cube) if tta else predict(cube)

    def _forward(self, cube: np.ndarray) -> np.ndarray:
        """Electrons in, electrons out, in one pass of the network."""
        spec = self.spec
        options: dict[str, Any]
        if spec.output == "electrons":
            options = {"knees": spec.knees_e, "output_electrons": True}
        elif spec.output == "heads":
            options = {"knees": spec.knees_e, "head_knee": spec.output_knee_e}
        elif spec.knees_e == (spec.output_knee_e,):
            options = {"knee": spec.output_knee_e}
        else:
            options = {"knees": spec.knees_e, "output_knee": spec.output_knee_e}
        _, result = reconstruct(self._network, cube, **options)
        height, width = cube.shape[:2]
        return result.reshape(height * spec.scale, width * spec.scale, len(spec.bands_out))

    def _sr_image(self, lr: Image, data: np.ndarray) -> Image:
        wcs = None if lr.fits_wcs is None else lr.fits_wcs.scaled(self.scale)
        return Image(data=data, pixel_scale_arcsec=lr.pixel_scale_arcsec / self.scale,
                     band_names=self.spec.bands_out, is_clean=True, role=Role.SR, fits_wcs=wcs,
                     index=lr.index, subset=lr.subset)


def load_model(source: str | os.PathLike[str] = PRODUCTION, *,
               root: str | os.PathLike[str] | None = None) -> SuperResolver:
    """Load a trained model by folder or by name. Nothing is written.

    Parameters
    ----------
    source : path or str
        A model folder (see :meth:`SuperResolver.from_pretrained`), the name of a model under ``root``, or
        ``"production"`` for the model that the registry of ``root`` points to.
    root : path, optional
        Folder that holds ``ensemble/<name>/`` and ``ensemble_registry.json``. Default: the parent of
        ``Config.DEFAULT_CHECKPOINT_DIR``.

    Returns
    -------
    SuperResolver

    Raises
    ------
    FileNotFoundError
        If there is no such model, or no registry.

    Examples
    --------
    >>> model = load_model("path/to/model")  # doctest: +SKIP
    >>> model = load_model("production", root="/shared/ckpt")  # doctest: +SKIP
    """
    return SuperResolver.from_pretrained(find_model(source, root=root))


def find_model(source: str | os.PathLike[str] = PRODUCTION, *,
               root: str | os.PathLike[str] | None = None) -> Path:
    """Return the folder that :func:`load_model` reads for the same arguments.

    Raises
    ------
    FileNotFoundError
        If there is no such folder, or no registry. Whether the folder holds a model is not checked.
    """
    base = Path(Config.DEFAULT_CHECKPOINT_DIR).parent if root is None else Path(root)
    if source == PRODUCTION:
        return base / MEMBERS_FOLDER / _production_name(base)
    member = base / MEMBERS_FOLDER / source
    for folder in (Path(source), member):
        if folder.is_dir():
            return folder
    raise FileNotFoundError(f"no model {os.fspath(source)!r}: neither {Path(source).absolute()} nor "
                            f"{member.absolute()} is a folder")


def _production_name(root: Path) -> str:
    """Read the name of the production model, without the bookkeeping that the registry does on load."""
    path = root / REGISTRY_FILENAME
    advice = "pass a model folder instead: load_model('path/to/model')"
    if not path.is_file():
        raise FileNotFoundError(f"there is no model registry at {path.absolute()}; {advice}")
    try:
        name = json.loads(path.read_text())["production"]["name"]
    except (ValueError, KeyError, TypeError):
        name = None
    if not isinstance(name, str) or not name:
        raise FileNotFoundError(f"the model registry {path.absolute()} names no production model; {advice}")
    return name


def _rebuild(cls: type[SuperResolver], spec: ModelSpec, weights: dict[str, np.ndarray]) -> SuperResolver:
    """Undo :meth:`SuperResolver.__reduce__`."""
    network = build_network(spec)
    assign_weights(network, weights, "the pickled model")
    return cls(spec, network)
