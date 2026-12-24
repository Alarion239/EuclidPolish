"""The penalty on rows and columns in the output on real sky (training/real_grid.py)."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from euclid_polish.training.full_loss import FullLoss, FullLossParts
from euclid_polish.training.penalties import Penalties
from euclid_polish.training.real_grid import CLASSES, PERIODS_PX, RealGrid
from euclid_polish.training.recipe import TrainingRecipe, check_crop
from euclid_polish.training.steps import GradientStep
from euclid_polish.training.validation import FULL_LOSS_COLUMNS, full_loss_columns
from euclid_polish_lab.training.setting_text import keeps_recorded
from tests.test_full_loss import KNEES, LOSS, fields, network, penalties

NOISE = 20.0


def grid(**options) -> RealGrid:
    return RealGrid(light_noise_e=NOISE, **options)


def isotropic(slope: float, count: int = 24, side: int = 256, seed: int = 0) -> np.ndarray:
    """Random fields without a preferred direction whose power falls as ``k**-slope``."""
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(side), np.fft.fftfreq(side), indexing="ij"))
    k[0, 0] = 1.0
    white = np.fft.fft2(np.random.default_rng(seed).normal(size=(count, 4, side, side)))
    field = np.fft.ifft2(white * k ** (-slope / 2)).real
    return (field / field.std()).transpose(0, 2, 3, 1).astype(np.float32)


def lines(period: float, size: float, count: int = 24, side: int = 256) -> np.ndarray:
    phase = np.random.default_rng(1).uniform(0, 2 * np.pi, (count, 1, 1, 1))
    return (size * np.sqrt(2) * np.cos(2 * np.pi * np.arange(side)[None, :, None, None] / period + phase)
            * np.ones((1, 1, side, 4))).astype(np.float32)


@pytest.mark.parametrize("slope", [0.0, 2.0, 4.0, 6.0])
def test_isotropic_images_have_no_excess_however_steep_their_spectrum(slope):
    found = grid().along_axes(tf.constant(isotropic(slope))).numpy()
    assert found.shape == (24 * 7 * 7, 4, len(PERIODS_PX))
    np.testing.assert_allclose(found.mean(axis=(0, 1)), 1.0, atol=0.05)


@pytest.mark.parametrize(("period", "where"), [(4.0, 0), (8.0, 1), (16.0, 2)])
def test_lines_show_in_the_range_of_their_period_along_rows_and_columns_alike(period, where):
    image = isotropic(2.0) + lines(period, 0.3)
    rows = grid().along_axes(tf.constant(image)).numpy().mean(axis=(0, 1))
    columns = grid().along_axes(tf.constant(image.transpose(0, 2, 1, 3))).numpy().mean(axis=(0, 1))
    assert rows.argmax() == where and rows[where] > 1.3
    np.testing.assert_allclose(rows, columns, rtol=1e-4)


def test_the_brightness_of_a_window_does_not_matter():
    image = tf.constant(isotropic(2.0, 2) + lines(4.0, 0.3, 2))
    np.testing.assert_allclose(grid().along_axes(1000.0 * image), grid().along_axes(image), rtol=1e-3)


def test_the_classes_follow_the_light_of_the_input():
    seen = np.full((5, 32, 32, 4), 1.0, np.float32)
    seen[1, :, :18] = 3 * NOISE                                     # more than half of the cells
    seen[2] = 15 * NOISE
    seen[3] = 3 * NOISE
    seen[3, :8, :8] = 40 * NOISE                                    # a bright core
    seen[4] = 3 * NOISE
    seen[4, 5, 5, 2] = 0.0                                          # a blank pixel in one band
    found = grid().classes(tf.constant(seen)).numpy()
    np.testing.assert_array_equal(found[:4].argmax(axis=1), [CLASSES.index(c) for c in
                                                            ("sky", "faint", "bright", "bright")])
    np.testing.assert_array_equal(found.sum(axis=1), 1)
    found = grid(blank_margin=1).classes(tf.constant(seen)).numpy()
    np.testing.assert_array_equal(found.sum(axis=1), [1, 1, 1, 1, 0])


def test_blank_pixels_count_only_with_a_margin_and_the_border_is_left_out():
    seen = np.ones((1, 48, 48, 4), np.float32)
    assert grid().classes(tf.constant(seen)).shape[0] == 4
    assert grid(border=4).classes(tf.constant(seen)).shape[0] == 1
    seen[0, 0, 0] = 0.0                                             # 4 pixels away from the first window
    assert grid(border=4, blank_margin=3).classes(tf.constant(seen)).numpy().sum() == 1
    assert grid(border=4, blank_margin=4).classes(tf.constant(seen)).numpy().sum() == 0
    with pytest.raises(ValueError, match="holds no window"):
        grid(border=9).classes(tf.constant(seen))


def _faint_and_sky(count: int = 24) -> np.ndarray:
    """Input crops: the first tenth has faint light, the rest is empty."""
    seen = np.ones((count, 128, 128, 4), np.float32)
    seen[:max(1, count // 10)] = 3 * NOISE
    return seen


def settled(seen: np.ndarray, **options) -> RealGrid:
    """A penalty that already knows the share of the classes in ``seen``."""
    judge = grid(memory=1.0, **options)
    judge.share.assign(tf.reduce_mean(judge.classes(tf.constant(seen)), axis=0))
    return judge


def test_lines_in_the_few_faint_windows_cost_a_third_of_lines_everywhere():
    seen, clean = _faint_and_sky(), isotropic(2.0)
    everywhere = clean + lines(4.0, 0.3)
    faint_only = np.where(seen[:, :1, :1] > 2, everywhere, clean)
    costs = []
    for output in (clean, faint_only, everywhere):
        judge = settled(seen)
        costs.append(float(judge.penalty(tf.constant(seen), tf.constant(output))))
    assert costs[0] < 0.01
    # ``everywhere`` has the lines in two of the three classes.
    assert costs[1] == pytest.approx(costs[2] / 2, rel=0.25) and costs[1] > 0.05


@pytest.mark.parametrize("jit", [False, True])
def test_the_gradient_removes_the_lines_and_leaves_the_rest(jit):
    seen, clean, pattern = _faint_and_sky(4), isotropic(2.0, 4), lines(4.0, 0.3, 4)
    judge = settled(seen)
    output = tf.Variable(clean + pattern)

    @tf.function(jit_compile=jit)
    def gradient():
        with tf.GradientTape() as tape:
            cost = judge.penalty(tf.constant(seen), output)
        return tape.gradient(cost, output)

    down = -gradient().numpy()[:, 16:-16, 16:-16]
    pattern, clean = pattern[:, 16:-16, 16:-16], clean[:, 16:-16, 16:-16]

    def alike(a, b):
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

    assert alike(down, -pattern) > 0.5
    assert abs(alike(down, clean)) < 0.2 * alike(down, -pattern)


def _pull(judge: RealGrid, seen: np.ndarray, output: np.ndarray) -> np.ndarray:
    """The sum of the absolute gradient in every image, at a fixed average."""
    judge.mean.assign(np.full(judge.mean.shape, 1.5, np.float32))
    x = tf.constant(output)
    with tf.GradientTape() as tape:
        tape.watch(x)
        cost = judge.penalty(tf.constant(seen), x)
    return np.abs(tape.gradient(cost, x).numpy()).sum(axis=(1, 2, 3))


def test_a_class_pulls_alike_however_few_batches_hold_it():
    seen, output = _faint_and_sky(8), isotropic(2.0, 8)              # one image of the eight is faint

    def judge() -> RealGrid:
        made = grid(memory=1e6)
        made.share.assign(tf.reduce_mean(made.classes(tf.constant(seen)), axis=0))
        return made

    together = _pull(judge(), seen, output)
    apart = np.array([_pull(judge(), seen[i:i + 1], output[i:i + 1])[0] for i in range(8)]) / 8
    np.testing.assert_allclose(apart, together, rtol=1e-3)
    assert together[0] == pytest.approx(together[1:].sum(), rel=0.3)


def test_the_share_of_a_class_starts_at_one_and_settles():
    judge, seen, output = grid(memory=10.0), _faint_and_sky(4), isotropic(2.0, 4)
    np.testing.assert_array_equal(judge.share.numpy(), np.ones(3))
    judge.penalty(tf.constant(seen), tf.constant(output))
    kept = (1 - 1 / 1000) ** 196                                     # 4 images of 49 windows
    np.testing.assert_allclose(judge.share.numpy(), kept + (1 - kept) * np.array([0.75, 0.25, 0.0]), rtol=1e-4)
    assert len(tf.train.Checkpoint(real_grid=judge).real_grid.variables) == 2


def test_the_average_remembers_windows_and_not_batches():
    judge = grid(memory=100.0)
    seen, output = _faint_and_sky(4), isotropic(2.0, 4) + lines(4.0, 0.3, 4)
    batch, counts = (np.asarray(v) for v in judge.sums_and_counts(tf.constant(seen), tf.constant(output)))
    np.testing.assert_array_equal(counts, [3 * 49, 49, 0])
    judge.penalty(tf.constant(seen), tf.constant(output))
    for k, n in enumerate(counts):
        expected = 1 + (1 - 0.99 ** n) * (batch[k] / max(n, 1) - 1) if n else np.ones_like(batch[k])
        np.testing.assert_allclose(judge.mean.numpy()[k], expected, rtol=1e-5)
    # The full loss judges the windows themselves and does not touch the average.
    before = judge.mean.numpy().copy()
    mean = batch[:2] / counts[:2, None, None]
    assert judge.penalty_of(batch, counts) == pytest.approx(np.maximum(mean - 1.05, 0).sum() / 36, rel=1e-5)
    np.testing.assert_array_equal(judge.mean.numpy(), before)


@pytest.mark.parametrize("wrong", [{"memory": 0.5}, {"tolerance": -1.0}, {"light_noise_e": 0.0}])
def test_wrong_options_are_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        RealGrid(**{"light_noise_e": 1.0, **wrong})


def test_an_instrument_whose_windows_do_not_hold_whole_cells_is_refused():
    for scale in (1, 2, 4):
        RealGrid(light_noise_e=1.0, scale=scale)
    with pytest.raises(ValueError, match="3 HR pixels"):
        RealGrid(light_noise_e=1.0, scale=3)
    with pytest.raises(ValueError, match="real_grid.*3 HR pixels"):
        check_crop(RECIPE.replace(real_grid=0.01).penalties, 384, 3)


# --------------------------------------------------------------------------- #
# in a run
# --------------------------------------------------------------------------- #

RECIPE = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy")
#: Crops with faint light that hold one window inside the border of ``penalties``.
CROPS = np.random.default_rng(2).gamma(3.0, 20.0, (3, 34, 34, 4)).astype(np.float32)


def _with_grid(weight: float) -> Penalties:
    old = penalties()
    return Penalties(equivariance=old.equivariance, equivariance_weight=0.3, equivariance_ramp=(0, 0),
                     real_grid=grid(border=1, memory=1.0), real_grid_weight=weight)


def _one_step(terms: Penalties) -> tuple[list[np.ndarray], object]:
    net = network()
    step = GradientStep(net, tf.keras.optimizers.SGD(1.0), LOSS, terms, None, jit_compile=False)
    _, hr = fields(1)
    lr = tf.constant(np.random.default_rng(0).normal(size=(1, 16, 16, 8)), tf.float32)
    result = step.run(lr, hr, tf.constant(CROPS), tf.constant(1), tf.constant(0.3))
    return [w.numpy() for w in net.trainable_variables], result


def test_a_step_adds_the_penalty_at_its_own_weight():
    without = Penalties(equivariance=penalties().equivariance, equivariance_weight=0.3, equivariance_ramp=(0, 0))
    plain, first = _one_step(without)
    small, second = _one_step(_with_grid(0.1))
    large, third = _one_step(_with_grid(0.2))
    assert float(first.real_grid) == 0.0 and float(second.real_grid) == float(third.real_grid) > 0.0
    assert float(first.equivariance) == float(second.equivariance)
    moved = [np.concatenate([(a - b).ravel() for a, b in zip(w, plain, strict=True)]) for w in (small, large)]
    assert np.abs(moved[0]).max() > 0
    np.testing.assert_allclose(moved[1], 2 * moved[0], rtol=0.05, atol=0.02 * np.abs(moved[0]).max())


def test_the_full_loss_has_the_term_of_the_held_out_crops():
    terms = _with_grid(0.02)
    full, (sr, hr) = FullLoss(network(), LOSS, terms, knees=KNEES, held_out=CROPS), fields()
    full.reset()
    full.add(sr, hr)
    parts = full.read()
    assert parts.real_grid is not None and parts.real_grid > 0
    assert parts.total == pytest.approx(parts.accuracy + parts.equivariance + parts.real_grid)
    assert np.all(terms.real_grid.mean.numpy() == 1.0)              # training goes on with its own average
    assert FullLossParts(accuracy=1.0).real_grid is None


def test_only_a_run_with_the_penalty_has_its_column():
    assert full_loss_columns(real_grid=False) == FULL_LOSS_COLUMNS
    assert full_loss_columns(real_grid=True) == (*FULL_LOSS_COLUMNS, "full_loss_real_grid")


def test_the_weight_needs_the_real_crops_and_the_equivariance_penalty():
    with pytest.raises(ValueError, match="real_grid.*real_equivariance"):
        TrainingRecipe.euclid_polish().replace(real_grid=0.01)
    with pytest.raises(ValueError, match="real_grid"):
        Penalties(real_grid=grid(), real_grid_weight=0.1)
    with pytest.raises(ValueError, match="real_grid"):
        RECIPE.replace(real_grid=-1.0)
    with pytest.raises(ValueError, match="real_grid.*window"):
        RECIPE.replace(real_grid=0.01, real_equivariance_mask=(50, 4))


def test_it_is_off_and_absent_unless_asked_for():
    assert RECIPE.penalties.real_grid == 0.0 and "real_grid" not in RECIPE.to_origin()
    on = RECIPE.replace(real_grid=0.01)
    assert on.to_origin()["real_grid"] == 0.01
    assert TrainingRecipe.from_origin(on.to_origin()).penalties.real_grid == 0.01


def test_a_continued_network_drops_it_with_the_equivariance_penalty():
    recorded = {"real_equivariance": 0.3, "real_grid": 0.02}
    assert keeps_recorded("real_grid", recorded, {})
    assert keeps_recorded("real_grid", recorded, {"real_equivariance": 0.1})
    assert not keeps_recorded("real_grid", recorded, {"real_equivariance": 0})
