"""Run an image through a network in overlapping tiles, and average over orientations.

Both functions take any ``(H, W, C) -> (scale * H, scale * W, C')`` callable, and need only NumPy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

ImageFunction = Callable[[np.ndarray], np.ndarray]

#: Number of flips and quarter turns of a square.
D4_ORDER = 8

#: Tiles start at multiples of this many pixels. The vector units of a CPU work on 4 to 16 pixels at a time
#: and round the few left over at the end of an image differently. With aligned tiles only the last tile has
#: such a rest, and it is the same one as in the whole image. This makes tiled results bit-identical with the
#: ARM build of TensorFlow; the x86 build also rounds by the size of the image.
ALIGNMENT = 16


def smallest_tile(margin: int, align: int = ALIGNMENT) -> int:
    """Return the smallest ``tile`` that :func:`apply_tiled` accepts for ``margin``."""
    return 2 * _round_up(margin, align) + align


def apply_tiled(function: ImageFunction, image: np.ndarray, *, scale: int, tile: int, margin: int,
                align: int = ALIGNMENT) -> np.ndarray:
    """Apply ``function`` tile by tile and join the centers of the results.

    Tiles are cut at the image border instead of being padded, so the border is treated as in a run on the
    whole image. If ``margin`` is at least the reach of ``function``, the result is the same as that run, up
    to the rounding of ``function`` on images of another size.

    Parameters
    ----------
    function : callable
        Maps ``(h, w, C)`` to ``(scale * h, scale * w, C')``.
    image : ndarray, shape (H, W, C)
    scale : int
        Output pixels per input pixel along each axis.
    tile : int
        Largest side of the pieces given to ``function``, margins included, in input pixels. Rounded down
        to a multiple of ``align``.
    margin : int
        Input pixels around the kept center of every tile. Rounded up to a multiple of ``align``.
    align : int, optional
        Tiles start at multiples of this many input pixels, so that the rounding errors agree where they
        depend only on the position.

    Returns
    -------
    ndarray, shape (scale * H, scale * W, C')

    Raises
    ------
    ValueError
        If ``tile`` is smaller than :func:`smallest_tile`.
    """
    if tile < smallest_tile(margin, align):
        raise ValueError(f"tile must be at least {smallest_tile(margin, align)} pixels for a margin of "
                         f"{margin}, got {tile}")
    height, width = image.shape[:2]
    if max(height, width) <= tile:
        return function(image)
    margin = _round_up(margin, align)
    step = tile // align * align - 2 * margin
    out: np.ndarray | None = None
    for y0, y1, ky0, ky1 in _windows(height, step, margin):
        for x0, x1, kx0, kx1 in _windows(width, step, margin):
            piece = function(image[y0:y1, x0:x1])
            if out is None:
                out = np.empty((scale * height, scale * width, piece.shape[-1]), dtype=piece.dtype)
            out[scale * ky0:scale * ky1, scale * kx0:scale * kx1] = piece[
                scale * (ky0 - y0):scale * (ky1 - y0), scale * (kx0 - x0):scale * (kx1 - x0)]
    if out is None:
        raise ValueError(f"image has no pixels: shape {image.shape}")
    return out


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _windows(size: int, step: int, margin: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(start, stop, keep_start, keep_stop)`` along one axis."""
    for keep_start in range(0, size, step):
        keep_stop = min(keep_start + step, size)
        yield max(keep_start - margin, 0), min(keep_stop + margin, size), keep_start, keep_stop


def orient(image: np.ndarray, code: int) -> np.ndarray:
    """Transpose and flip ``image`` by the bits of ``code`` (0 to 7; 0 changes nothing).

    Parameters
    ----------
    image : ndarray, shape (H, W, C)
    code : int
        Bit 1 transposes, bit 2 then flips the rows, bit 4 the columns.
    """
    if code & 1:
        image = image.swapaxes(0, 1)
    if code & 2:
        image = image[::-1]
    if code & 4:
        image = image[:, ::-1]
    return image


def orient_back(image: np.ndarray, code: int) -> np.ndarray:
    """Undo :func:`orient` with the same ``code``."""
    if code & 4:
        image = image[:, ::-1]
    if code & 2:
        image = image[::-1]
    if code & 1:
        image = image.swapaxes(0, 1)
    return image


def average_orientations(function: ImageFunction, image: np.ndarray) -> np.ndarray:
    """Average ``function`` over the eight flips and quarter turns of ``image``.

    Each result is turned back before averaging, so a function that commutes with flips and turns is
    unchanged up to rounding.

    Parameters
    ----------
    function : callable
        Maps ``(h, w, C)`` to ``(scale * h, scale * w, C')``.
    image : ndarray, shape (H, W, C)

    Returns
    -------
    ndarray of float32, shape (scale * H, scale * W, C')
    """
    total: np.ndarray | None = None
    for code in range(D4_ORDER):
        result = orient_back(function(np.ascontiguousarray(orient(image, code))), code)
        total = result.astype(np.float64) if total is None else np.add(total, result, out=total)
    assert total is not None
    return (total / D4_ORDER).astype(np.float32)
