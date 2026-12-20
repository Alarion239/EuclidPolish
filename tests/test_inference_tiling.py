"""Tiled inference equals the run on the whole image up to rounding, and D4 averaging undoes its own turns."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.inference import SuperResolver
from euclid_polish.inference.tiling import (
    apply_tiled,
    average_orientations,
    orient,
    orient_back,
    smallest_tile,
)
from tests._inference_fixtures import BLOCKS, field, save_member

MARGIN = BLOCKS + 2
#: The convolutions of some CPUs round differently for another image size. The network works on
#: ``asinh(electrons / knee)``, where this is below 1e-4; a margin that is too small changes it by about 1.
ROUNDING = 1e-3


def assert_same(actual, expected):
    """The same electrons up to the rounding of the network."""
    np.testing.assert_allclose(np.arcsinh(actual), np.arcsinh(expected), rtol=0, atol=ROUNDING)


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> SuperResolver:
    return SuperResolver.from_pretrained(save_member(tmp_path_factory.mktemp("tiles"), "learned output knee"))


@pytest.mark.parametrize("shape", [(96, 96), (97, 130), (63, 49), (131, 50), (20, 101), (3, 70), (7, 5)])
@pytest.mark.parametrize("tile", [48, 70])
def test_tiled_equals_whole(model, shape, tile):
    cube = field(*shape)
    assert_same(model(cube, tile=tile), model(cube, tile=None))


def test_one_pixel_less_margin_is_not_enough(model):
    """The reach is exactly ``num_res_blocks + 2``: a smaller margin must change the result."""
    cube = field(16, 64)
    whole = model(cube, tile=None)

    def tiled(margin):
        return apply_tiled(model._forward, cube, scale=2, tile=24, margin=margin, align=1)

    assert model.spec.margin == MARGIN
    assert_same(tiled(MARGIN), whole)
    assert np.abs(np.arcsinh(tiled(MARGIN - 1)) - np.arcsinh(whole)).max() > 100 * ROUNDING


def test_pieces_fit_the_tile_and_start_aligned():
    """Every piece starts at a multiple of 16 and is not larger than the tile."""
    cube = np.stack(np.meshgrid(np.arange(150), np.arange(99), indexing="ij"), axis=-1)
    pieces = []

    def double(part):
        pieces.append(part)
        return part.repeat(2, axis=0).repeat(2, axis=1)

    out = apply_tiled(double, cube, scale=2, tile=70, margin=3)
    np.testing.assert_array_equal(out, cube.repeat(2, axis=0).repeat(2, axis=1))
    assert len(pieces) > 1
    assert max(max(piece.shape[:2]) for piece in pieces) <= 70
    assert all((piece[0, 0] % 16 == 0).all() for piece in pieces)


def test_smallest_tile():
    assert smallest_tile(18) == 80
    out = apply_tiled(lambda part: part, field(90, 90), scale=1, tile=80, margin=18)
    np.testing.assert_array_equal(out, field(90, 90))
    with pytest.raises(ValueError, match="at least 80 pixels for a margin of 18, got 79"):
        apply_tiled(lambda part: part, field(90, 90), scale=1, tile=79, margin=18)


def test_orientations_are_eight_and_invert():
    image = field(5, 7)
    seen = {orient(image[:5, :5], code).tobytes() for code in range(8)}
    assert len(seen) == 8
    for code in range(8):
        np.testing.assert_array_equal(orient_back(orient(image, code), code), image)


def test_average_of_a_function_that_commutes_with_turns():
    image = field(6, 9)
    out = average_orientations(lambda part: 2 * part, image)
    np.testing.assert_allclose(out, 2 * image, rtol=1e-6)
    assert out.dtype == np.float32


def test_tta_averages_the_eight_turned_results(model):
    cube = field(12, 18)
    expected = np.mean([orient_back(model(np.ascontiguousarray(orient(cube, code))), code).astype(np.float64)
                        for code in range(8)], axis=0)
    out = model(cube, tta="d4")
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
    assert not np.array_equal(out, model(cube))


def test_tta_and_tiles_combine(model):
    cube = field(60, 30)
    assert_same(model(cube, tta="d4", tile=48), model(cube, tta="d4", tile=None))
