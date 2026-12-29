"""The training settings: one field for each, with its name, type, default and facts.

The settings stand in groups by what they change: the network, the loss, the penalties next to it, the
simulated observation, the scenes, the schedule and the execution. ``TrainingRecipe`` of
:mod:`euclid_polish.training.recipe` puts the groups together and checks them against each other.

The facts of a setting (:class:`Facts`) say what is a valid value, what turns the setting on, what ``None``
stands for and how ``origin.json`` records it. The recipe, ``Model.train``, the ``--member-spec`` entries, the
flags of ``scripts/train_ensemble.py`` and the rules for a continued member all follow from them.

This module imports without TensorFlow.
"""

from __future__ import annotations

import enum
import inspect
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from functools import partial
from types import MappingProxyType, NoneType, UnionType
from typing import Any, get_args, get_origin, get_type_hints

# A default whose value Config also names is a constant of _training_defaults, which config.py, in the
# lowest layer, can import; its reason is written there. Other defaults are literals of their fields or
# constants of the code that uses them.
from euclid_polish import _training_defaults as defaults
from euclid_polish._psf_wing_names import AS_MEASURED, PSF_WINGS
from euclid_polish.forward.recipes import TRAIN_SATURATION_MASK_PROB_MAX
from euclid_polish.io.holdout import TEST_SOURCES
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases
from euclid_polish.sky.observation.defect_rates import DEFECT_RATES
from euclid_polish.sky.observation.kernel_choices import (
    LR_PIXELS,
    NEGATIVE_PIXELS,
    WARP_CENTERS,
    check_warp_center,
)
from euclid_polish.sky.observation.noise import SOURCE_NOISE
from euclid_polish.sky.observation.observation_config import (
    OBSERVATION_CORRECTIONS,
    STAR_POSITIONS,
)
from euclid_polish.training import smooth_light, target_blur
from euclid_polish.training.kinds import LOSSES, ONE_BELOW_FLOOR, POLISH, loss_for, network_kind
from euclid_polish.training.setting_checks import (
    NON_NEGATIVE,
    POSITIVE,
    PROBABILITY,
    Between,
    Check,
    Optional,
    Scales,
    Whole,
    artefact_mode,
    blank_pixel_release,
    bright_star_recipe,
    close_names,
    distinct_knees,
    flag,
    fraction_pair,
    need,
    one_of,
    period_scales,
    pixel_pair,
    step_list,
)

# What ``None`` stands for. The modules that use these values take them from here: they import TensorFlow,
# which this module must not.

#: PSF clusters a run draws from. The bound keeps it from loading the whole pool of several GB.
DEFAULT_PSF_SUBSET = 64
#: Electrons per HR pixel. Knee of the stretch in which the isotropy penalty measures the error.
DEFAULT_ISOTROPY_KNEE_E = 0.01
#: ``(window, shortest period, longest period, weight)`` in HR pixels, of the members whose ``origin.json``
#: has an isotropy penalty but no scales.
LEGACY_ISOTROPY_SCALES: Scales = ((64.0, 3.0, 21.0, 1.0),)
#: The scales of a network that names none. The 2 to 3 px band has the weight 0.003 here, because a unit of
#: anisotropy there has about 400 times the gradient of one in the longer periods. The recipes
#: (``TrainingRecipe.euclid_polish`` and ``production``) name their own scales, all of weight 1; at that
#: weight the gradient of the 2 to 3 px band is 1.6 to 3.6 times that of the loss in a trained network.
DEFAULT_ISOTROPY_SCALES: Scales = (*LEGACY_ISOTROPY_SCALES, (64.0, 2.0, 3.0, 0.003), (128.0, 21.0, 42.0, 1.0))
#: Relative excess of one direction over its ring that costs nothing. It covers the scatter of the moving
#: average and the small bias of the isotropic expectation.
DEFAULT_ISOTROPY_TOLERANCE = 0.05
#: Fractions of the run at which the weight of the equivariance penalty leaves 0 and at which it is full.
DEFAULT_EQUIVARIANCE_RAMP = (0.2, 0.4)
#: ``(border of the crop, margin around blank input pixels)`` that the equivariance penalty does not charge,
#: LR pixels. A network that recorded no mask was trained without one.
DEFAULT_EQUIVARIANCE_MASK = (4, 4)
#: Name of the present form of the equivariance penalty in ``origin.json``.
EQUIVARIANCE_FORM = "pre_head_mse"
#: What the equivariance penalty compares the results for real crops with: that for the turned crop, or that
#: of the averaged network.
EQUIVARIANCE_TARGETS = ("turned", "teacher")
#: The value of ``real_equivariance_artefacts`` that pastes artifacts into the turned copies.
PASTED = "pasted"
#: LR pixels. Shortest and longest side of the blank patches that the network, but not the teacher, sees.
TEACHER_PATCH_PX = (4, 16)
#: HR pixels. Side of the windows of the grid penalty.
REAL_GRID_WINDOW_PX = 64
#: LR pixels. Side of the cells that the light of such a window is measured in.
REAL_GRID_CELL_PX = 8
#: The value of ``optimizer`` that trains the kernels with Muon.
MUON = "muon"
#: Electrons. Bounds of a new learned output knee.
LEARNED_KNEE_BOUNDS_E = (0.01, 1.0e4)
#: Electrons. Where a new learned output knee starts. Training moves it down from larger values and has not
#: converged at the end of any run, so a start far above costs steps.
DEFAULT_OUTPUT_KNEE_E = 0.1
#: Range of the factor s ~ LogUniform(range) that ``galaxy_flux_scale_prob`` multiplies the galaxies by, so
#: that their cores saturate and blank like real bright nuclei.
TRAIN_GALAXY_FLUX_SCALE_RANGE = (10.0, 100.0)

#: The validation metrics that the plateau guard can watch.
_PLATEAU_METRICS = ("combined_loss", "psnr_stretched")

#: What can decide which checkpoint of a run is the best one.
CHECKPOINT_METRICS = ("full_loss", "psnr")

#: Values of a setting that is off.
OFF = (None, False, 0, "off")


class Recorded(enum.Enum):
    """When ``origin.json`` holds a setting."""

    ALWAYS = enum.auto()
    #: While the setting is on (:meth:`Settings.uses`).
    IF_USED = enum.auto()
    #: Under ``learned_output_knee``, as a part of the network.
    IN_OUTPUT_KNEE = enum.auto()
    #: Always. The setting holds for every member of a run of ``scripts/train_ensemble.py``; the files that
    #: runs of the script wrote before 21 December 2026 lack it, and read as its ``absent`` value: what
    #: continuing such a member used, which a later default does not change.
    RUN_WIDE = enum.auto()


@dataclass(frozen=True, kw_only=True)
class Facts:
    """What the code knows about a setting, besides its name, type and default.

    Parameters
    ----------
    check : callable
        ``check(name, value)`` returns the value in the type of the setting, or raises a ValueError.
    choices : tuple of str or None
        The words that the setting can be.
    keyword : str
        Its keyword of ``Model.train``, if that is not its name.
    origin_key : str
        Its key in ``origin.json``, if that is not its name.
    recorded : Recorded
    recorded_with : mapping
        Constants of the code that stand in ``origin.json`` next to the setting.
    switch : str
        The setting that turns this one on. Empty: the setting turns itself on. While the switch is off, the
        setting does nothing, and is neither handed on nor recorded.
    stands_for : object
        What ``None`` means, if it means the same in every run.
    absent : object
        What a network was trained with whose ``origin.json`` does not have the setting. ``None``: unknown.
        Every run-wide setting (:attr:`Recorded.RUN_WIDE`) has one, written as a literal: what continuing a
        member whose file lacks it has used, which a later change of the default must not change. That is
        not always what the member trained with, since its command line could name another value
        (docs/training.md#settings-of-the-whole-run).
    kept : bool
        A continued member keeps the recorded value, whatever the flags of the run say. False: the run
        decides. The network settings always come from the checkpoint.
    per_member : bool
        A ``--member-spec`` entry can set it. False: it holds for a whole run of the script.
    flag_takes_number : bool
        The flag of a setting that is true or false takes 1 or 0. False: it takes no value.
    """

    check: Check
    choices: tuple[str, ...] | None = None
    keyword: str = ""
    origin_key: str = ""
    recorded: Recorded = Recorded.IF_USED
    recorded_with: Mapping[str, Any] = MappingProxyType({})
    switch: str = ""
    stands_for: Any = None
    absent: Any = None
    kept: bool = True
    per_member: bool = True
    flag_takes_number: bool = False


def _setting(default: Any, check: Check, **facts: Any) -> Any:
    """The field of a setting with its default and its :class:`Facts`."""
    return field(default=default, metadata={"facts": Facts(check=check, **facts)})


def _choice(default: str, choices: Iterable[str], check: Check | None = None, **facts: Any) -> Any:
    """The field of a setting that is one of a few words; ``check`` is for one that takes other spellings."""
    choices = tuple(choices)
    return _setting(default, check or one_of(choices), choices=choices, **facts)


#: Facts of a setting that every file has and that each run decides anew.
_OF_THE_RUN: dict[str, Any] = {"recorded": Recorded.ALWAYS, "kept": False}


def _run_wide(default: Any, check: Check, *, absent: Any, **facts: Any) -> Any:
    """The field of a setting that holds for all members of a run of the script.

    ``absent`` is what continuing a member whose ``origin.json`` lacks the setting uses.
    """
    return _setting(default, check, recorded=Recorded.RUN_WIDE, kept=False, per_member=False, absent=absent,
                    **facts)


@dataclass(frozen=True)
class Settings:
    """One group of settings: runs every field's check, then the rules between its fields."""

    def __post_init__(self) -> None:
        for item in fields(self):
            object.__setattr__(self, item.name, check_setting(item.name, getattr(self, item.name)))
        self._check_together()

    def uses(self, name: str) -> bool:
        """Say whether the setting ``name`` does anything, given the one that turns it on."""
        facts = FACTS[name]
        return facts.recorded is not Recorded.IF_USED or getattr(self, facts.switch) not in OFF

    def effective(self, name: str) -> Any:
        """Return the value of the setting ``name``, or what its ``None`` stands for."""
        value = getattr(self, name)
        return FACTS[name].stands_for if value is None else value

    def record(self) -> dict[str, Any]:
        """Return what ``origin.json`` holds of this group, key to value.

        A setting that does nothing is left out, and a ``None`` that stands for a value is written as that.
        """
        record: dict[str, Any] = {}
        for item in fields(self):
            facts = FACTS[item.name]
            if facts.recorded in (Recorded.ALWAYS, Recorded.RUN_WIDE):
                record[facts.origin_key] = getattr(self, item.name)
            elif facts.recorded is Recorded.IF_USED and self.uses(item.name):
                value = self.effective(item.name)
                if value is not None:
                    record |= {facts.origin_key: value, **facts.recorded_with}
        return record

    def _check_together(self) -> None:
        """Rules between settings of this group."""


@dataclass(frozen=True)
class NetworkSettings(Settings):
    """The network and the stretch of its input and output.

    Electrons are stretched as ``asinh(x / knee)``. There are two kinds of network:

    * POLISH has one knee, ``asinh_knee``. Its input and its output are in that stretch.
    * EuclidPOLISH has several, ``asinh_knees``, and ``learn_output_knee``. It reads the image stretched at
      each of them, and learns one output knee per band, between 0.01 and 10000 e-. It returns electrons.

    Parameters
    ----------
    num_res_blocks : int
        Residual blocks in the trunk.
    asinh_knee : float or None
        Electrons. The knee of POLISH. ``None``: 100 e- in every band.
    asinh_knees : tuple of float or None
        Electrons. The input knees of EuclidPOLISH.
    output_knee : float or None
        Electrons. Where the learned output knee starts. ``None``: 0.1.
    learn_output_knee : bool
        True for EuclidPOLISH.
    icnr : bool
        Start the upsampling layer as a nearest-neighbor resize, which has no checkerboard.

    Raises
    ------
    ValueError
        If the settings describe neither kind.
    """

    num_res_blocks: int = _setting(defaults.NUM_RES_BLOCKS, Whole(1), recorded=Recorded.ALWAYS)
    asinh_knee: float | None = _setting(None, Optional(POSITIVE), recorded=Recorded.ALWAYS)
    asinh_knees: tuple[float, ...] | None = _setting(None, Optional(distinct_knees))
    output_knee: float | None = _setting(None, Optional(POSITIVE), recorded=Recorded.IN_OUTPUT_KNEE)
    learn_output_knee: bool = _setting(False, flag, recorded=Recorded.IN_OUTPUT_KNEE)
    icnr: bool = _setting(False, flag, recorded=Recorded.ALWAYS)

    def _check_together(self) -> None:
        need(not (self.asinh_knee and self.asinh_knees),
              f"set asinh_knee (one knee) or asinh_knees (several), not both; got {self.asinh_knee!r} "
              f"and {self.asinh_knees!r}")
        if self.kind == POLISH:
            need(self.output_knee is None,
                  f"output_knee={self.output_knee!r} needs asinh_knees and learn_output_knee")
            return
        if self.output_knee is None:
            object.__setattr__(self, "output_knee", DEFAULT_OUTPUT_KNEE_E)
        low, high = LEARNED_KNEE_BOUNDS_E
        need(self.output_knee is not None and low < self.output_knee < high,
              f"a learned output knee must start inside ({low:g}, {high:g}) e-, "
              f"got output_knee={self.output_knee!r}")

    @property
    def kind(self) -> str:
        """str : ``"POLISH"`` or ``"EuclidPOLISH"``."""
        return network_kind(len(self.asinh_knees or (self.asinh_knee,)),
                            learned_output_knee=self.learn_output_knee)


def _loss_name(_name: str, value: Any) -> str | None:
    """A loss that POLISH or EuclidPOLISH has."""
    return None if value is None else loss_for(POLISH, value)


@dataclass(frozen=True)
class LossSettings(Settings):
    """The reconstruction loss, on stretched images.

    Parameters
    ----------
    loss : {"l1", "l2"} or None
        Mean absolute error, or root mean square error. EuclidPOLISH always trains with ``"l2"``, taken for
        every band at every knee and combined with equal weight. ``None``: ``"l1"`` for POLISH, ``"l2"`` for
        EuclidPOLISH.
    loss_floor : float or None
        Floor inside the stretch of the loss, as a fraction of each band's noise per pixel. Detail below it
        earns nothing. ``None`` or 0: no floor. For EuclidPOLISH only.
    scored_knees : {"one_below_floor"} or None
        Knees at which the loss compares output and target. The network still reads every knee of
        ``asinh_knees``, and validation still scores every one. ``None``: all of them. ``"one_below_floor"``:
        in every band, every knee above the floor of ``loss_floor`` and the largest one below it. All knees
        below the floor have the same error image but for a factor. With ``loss_floor`` 1 and the knees 0.001,
        0.01, ..., 10000 e- there are four of them in VIS (floor 5.1 e- per HR pixel) and three in NISP (floor
        about 0.5), so the loss counts light below the noise four and three times; this setting counts it
        once.

        The loss is a geometric mean, so scoring fewer knees also lowers its gradient: to 0.25
        times in VIS and 0.30 times in NISP where a pixel holds 0.3 sigma of the noise, and to 0.6 times at
        30 sigma (a trained network on 8 test fields). The penalties on direction and rotation
        (``isotropy_penalty``, ``real_equivariance``) then weigh more against the loss, by about 3 times
        over a whole field. Their weights are not changed to make up for it. For EuclidPOLISH only.
    """

    loss: str | None = _setting(None, _loss_name, choices=LOSSES[POLISH], keyword="loss_norm",
                                origin_key="loss_norm", recorded=Recorded.ALWAYS)
    loss_floor: float | None = _setting(None, Optional(NON_NEGATIVE))
    scored_knees: str | None = _setting(None, Optional(one_of((ONE_BELOW_FLOOR,))),
                                        choices=(ONE_BELOW_FLOOR,))

    def _check_together(self) -> None:
        if self.loss_floor == 0:
            object.__setattr__(self, "loss_floor", None)


def _of_penalty(weight: str, check: Check, **facts: Any) -> Any:
    """The field of an optional setting of the penalty with this weight."""
    return _setting(None, Optional(check), switch=weight, **facts)


_of_isotropy = partial(_of_penalty, "isotropy_penalty")
_of_equivariance = partial(_of_penalty, "real_equivariance")


def check_real_grid_scale(scale: int) -> None:
    """Raise a ValueError if a window of the grid penalty does not hold whole cells.

    ``scale`` is the number of HR pixels per LR pixel.
    """
    need(REAL_GRID_WINDOW_PX % (REAL_GRID_CELL_PX * scale) == 0,
         f"real_grid cannot cut its windows of {REAL_GRID_WINDOW_PX} px into cells of {REAL_GRID_CELL_PX} LR "
         f"pixels with {scale} HR pixels per LR pixel")


@dataclass(frozen=True)
class PenaltySettings(Settings):
    """Terms added to the loss of EuclidPOLISH. Each needs training images in electrons.

    The live forward model and any :class:`~euclid_polish.training.data.TrainingData` give electrons, stored
    records do not.

    Parameters
    ----------
    isotropy_penalty : float
        Weight of the residual-isotropy penalty: on average the error must not prefer a direction, as a
        pixel-axis grid does. 0: off.
    isotropy_knee : float or None
        Electrons. Knee of the stretch the error is measured in. ``None``: 0.01.
    isotropy_scales : tuple of (window, shortest, longest, weight) or None
        Window size and range of periods to judge, high-resolution pixels, and the weight of that range.
        ``None``: ``DEFAULT_ISOTROPY_SCALES``.
    isotropy_tolerance : float or None
        Relative excess of error power in one direction that costs nothing. ``None``: 0.05.
    real_equivariance : float
        Weight of the real-sky penalty: the result for a flipped or rotated real crop must be the flipped or
        rotated result. 0: off.
    real_equivariance_tiles : str or None
        Path of a ``.npy`` file with the real crops, ``(N, S, S, C)`` float32 electrons.
    real_equivariance_batch : int or None
        Real crops per step. ``None``: ``batch_size``.
    real_equivariance_ramp : (float, float) or None
        Fractions of the run at which the weight leaves 0 and reaches its full value. ``None``: (0.2, 0.4).
    real_equivariance_mask : (int, int) or None
        Low-resolution pixels left out at the edge of a crop and around blank input pixels. ``None``: (4, 4).
    real_equivariance_every : int or None
        Compute the real-sky penalty only every so many steps, with a weight as many times larger. It doubles
        the work of a step but adds little to the noise of the gradient. ``None``: at every step.
    real_equivariance_target : {"turned", "teacher"} or None
        What the results for a real crop and for the turned crop are compared with. ``"turned"``, or ``None``:
        with each other. ``"teacher"``: with the result of a teacher, a running average of the network's own
        weights that sees the crop as it is, while the network sees it with more noise and sometimes a blank
        patch (:mod:`euclid_polish.training.teacher`).
    real_equivariance_artefacts : {"pasted"} or None
        ``"pasted"``: the turned copy of every real crop gets single-band artifacts cut from other real NISP
        images, and its result must still be that of the crop without them. ``None``: no artifacts.
    real_grid : float
        Weight of the grid penalty: on average over the real crops, the result must not have more power along
        the rows and columns of pixels than in other directions. Empty sky, faint light and bright light count
        alike. It needs ``real_equivariance``, whose crops, ramp and steps it shares. 0: off.
    """

    isotropy_penalty: float = _setting(0.0, NON_NEGATIVE)
    isotropy_knee: float | None = _of_isotropy(POSITIVE, stands_for=DEFAULT_ISOTROPY_KNEE_E)
    isotropy_scales: Scales | None = _of_isotropy(period_scales, stands_for=DEFAULT_ISOTROPY_SCALES,
                                                  absent=LEGACY_ISOTROPY_SCALES)
    isotropy_tolerance: float | None = _of_isotropy(NON_NEGATIVE, stands_for=DEFAULT_ISOTROPY_TOLERANCE)
    real_equivariance: float = _setting(0.0, NON_NEGATIVE,
                                        recorded_with={"real_equivariance_form": EQUIVARIANCE_FORM})
    real_equivariance_tiles: str | None = _of_equivariance(lambda name, value: str(value))
    real_equivariance_batch: int | None = _of_equivariance(Whole(1))
    real_equivariance_ramp: tuple[float, float] | None = _of_equivariance(
        fraction_pair, stands_for=DEFAULT_EQUIVARIANCE_RAMP)
    real_equivariance_mask: tuple[int, int] | None = _of_equivariance(
        pixel_pair, stands_for=DEFAULT_EQUIVARIANCE_MASK, absent=(0, 0))
    real_equivariance_every: int | None = _of_equivariance(Whole(1), stands_for=1, absent=1)
    real_equivariance_target: str | None = _of_equivariance(
        one_of(EQUIVARIANCE_TARGETS), stands_for="turned", absent="turned", choices=EQUIVARIANCE_TARGETS)
    real_equivariance_artefacts: str | None = _of_equivariance(one_of((PASTED,)), choices=(PASTED,))
    real_grid: float = _setting(0.0, NON_NEGATIVE)

    def _check_together(self) -> None:
        for item in fields(PenaltySettings):
            value, weight = getattr(self, item.name), FACTS[item.name].switch
            need(value is None or item.name == weight or getattr(self, weight),
                 f"{item.name}={value!r} needs a positive {weight}")
        need(not self.real_equivariance or self.real_equivariance_tiles,
              f"real_equivariance={self.real_equivariance:g} needs real_equivariance_tiles "
              "(a .npy of real LR tiles)")
        need(not self.real_grid or self.real_equivariance,
             f"real_grid={self.real_grid:g} needs a positive real_equivariance, whose crops it judges")
        need(not self.real_equivariance_artefacts or self.effective("real_equivariance_target") != "teacher",
             "real_equivariance_artefacts='pasted' does not go with real_equivariance_target='teacher', "
             "which makes the crops harder in its own way")


def _correction(choices: tuple[str, ...], *, absent: str) -> Any:
    """The field of a correction of live training; the first word is the default and corrects nothing.

    ``absent`` is the word of the records and networks that are older than the setting.
    """
    return _choice(choices[0], choices, switch="forward_onthefly", absent=absent)


@dataclass(frozen=True)
class ObservationSettings(Settings):
    """The simulated observation of a scene.

    The settings apply to the live forward model.

    Parameters
    ----------
    forward_onthefly : bool
        Observe every scene anew at each visit, instead of reading one stored observation of it.
    psf_subset : int or None
        Number of PSF clusters the run draws from, chosen by its seed. ``None``: 64.
    psf_warp_prob : float
        Share of exposures whose PSF is distorted by a smooth random field.
    psf_warp_alpha_max : float
        Largest amplitude of that field, high-resolution pixels.
    psf_warp_sigma : float
        Smoothing length of that field, high-resolution pixels.
    saturation_mask_prob : float
        Share of sources above full well that get a blank rectangular core. At most 0.5.
    noise_texture_jitter : bool
        Draw the number of dithered exposures per scene and band, so that no single noise texture is learned.
    nisp_artefacts : {"off", "mask", "real", "pasted"}
        ``"pasted"``: paste artifacts cut from real NISP images, which the target does not have. ``"real"``:
        paste them and mask them as at inference. ``"mask"``: the mask alone.
    blank_pixels : str
        Blank the pixels that no exposure measured, at the rates of this Euclid release (``"dr1_light2"``,
        ``"q1"``, ...). ``"off"``: none.
    lr_pixels : {"sum", "center"}
        How the convolved scene becomes low-resolution pixels. ``"center"`` does not apply the pixel twice.
    source_noise : {"photon", "mer_rms", "smooth_light"}
        Noise that the light of sources adds: photon noise, or that of the real mosaics, measured in two ways.
    defect_rates : {"nominal", "measured"}
        ``"measured"``: cosmic rays, hot and dead pixels as often as in DR1 mosaics.
    psf_warp_center : {"free", "core"}
        ``"core"``: the PSF warp leaves the sources in place. ``psf_warp_alpha_max`` is then at most 20.
    psf_negative_pixels : {"clip", "keep"}
        ``"keep"``: negative pixels in the wings of the PSFs stay, so that no halo appears. It needs a
        rotation pool that kept them.
    psf_wings : {"as_measured", "halo_matched"}
        ``"halo_matched"``: the flat pedestal of the measured PSFs is gone. It needs a rotation pool built so,
        and sets ``psf_negative_pixels`` to ``"keep"``.
    bright_stars : str
        Bright-star effects: ``"off"``, ``"on"`` or a comma list, see
        :func:`~euclid_polish.sky.observation.bright_star_recipe.parse_bright_star_recipe`.
    star_positions : {"nearest_pixel", "exact"}
        ``"nearest_pixel"``: a star sits on the closest high-resolution pixel, 0.019 arcsec away on average.
        ``"exact"``: it keeps its position in input and target.
    test_sources : {"shared", "held_out"}
        ``"held_out"``: never draw the tenth of the PSF clusters that only the test uses. The records must be
        made with the same value, which keeps a tenth of the TNG galaxies out of the training scenes too.
    """

    forward_onthefly: bool = _setting(False, flag, flag_takes_number=True, **_OF_THE_RUN)
    psf_subset: int | None = _setting(None, Optional(Whole(1)), stands_for=DEFAULT_PSF_SUBSET, **_OF_THE_RUN)
    psf_warp_prob: float = _setting(defaults.PSF_WARP_PROB, PROBABILITY, **_OF_THE_RUN)
    psf_warp_alpha_max: float = _setting(defaults.PSF_WARP_ALPHA_MAX, NON_NEGATIVE, absent=20.0,
                                         **_OF_THE_RUN)
    psf_warp_sigma: float = _setting(defaults.PSF_WARP_SIGMA, NON_NEGATIVE, **_OF_THE_RUN)
    saturation_mask_prob: float = _setting(defaults.SATURATION_MASK_PROB,
                                           Between(0, TRAIN_SATURATION_MASK_PROB_MAX), absent=0.2,
                                           **_OF_THE_RUN)
    noise_texture_jitter: bool = _setting(False, flag)
    nisp_artefacts: str = _choice(
        defaults.NISP_ARTEFACTS, nisp_artefacts.MODES, artefact_mode, absent="off",
        recorded_with={"nisp_artefacts_input_version": nisp_artefacts.INPUT_VERSION})
    blank_pixels: str = _choice(defaults.BLANK_PIXELS, (*blank_pixel_releases(), "off"),
                                blank_pixel_release, switch="forward_onthefly", absent="off")
    lr_pixels: str = _correction(LR_PIXELS, absent="sum")
    source_noise: str = _correction(SOURCE_NOISE, absent="photon")
    defect_rates: str = _correction(DEFECT_RATES, absent="nominal")
    psf_warp_center: str = _correction(WARP_CENTERS, absent="free")
    psf_negative_pixels: str = _correction(NEGATIVE_PIXELS, absent="clip")
    psf_wings: str = _correction(PSF_WINGS, absent="as_measured")
    bright_stars: str = _setting("off", bright_star_recipe, switch="forward_onthefly", absent="off")
    star_positions: str = _correction(STAR_POSITIONS, absent="nearest_pixel")
    test_sources: str = _correction(TEST_SOURCES, absent="shared")

    @property
    def keeps_negative_pixels(self) -> bool:
        """bool : Whether the PSFs keep negative pixels. Without the pedestal the wings are noise of both
        signs, so matched wings always do."""
        return self.psf_negative_pixels == "keep" or self.psf_wings != AS_MEASURED

    def record(self) -> dict[str, Any]:
        """Return what ``origin.json`` holds of this group; the version of the mask only if it was used."""
        record = super().record()
        if self.nisp_artefacts not in nisp_artefacts.MASKING:
            for key in FACTS["nisp_artefacts"].recorded_with:
                record.pop(key, None)
        return record

    def _check_together(self) -> None:
        for name in (*OBSERVATION_CORRECTIONS, "test_sources"):
            need(self.forward_onthefly or getattr(self, name) == FACTS[name].absent,
                 f"{name}={getattr(self, name)!r} needs the live (on-the-fly) forward model: "
                 "forward_onthefly")
        check_warp_center(self.psf_warp_center, self.psf_warp_alpha_max)
        if self.keeps_negative_pixels:
            object.__setattr__(self, "psf_negative_pixels", "keep")
        for name in ("noise_texture_jitter", "nisp_artefacts", "bright_stars"):
            value = getattr(self, name)
            need(self.forward_onthefly or value in (False, "off"),
                  f"{name}={value!r} needs the live (on-the-fly) forward model: forward_onthefly")
        need("trails" not in self.bright_stars.split(",") or self.blank_pixels != "off",
              f"bright_stars={self.bright_stars!r}: trails need blank_pixels (a release), got 'off'")


@dataclass(frozen=True)
class SceneSettings(Settings):
    """The clean scenes: the crops, the target and the changes drawn at each visit.

    Parameters
    ----------
    crops_per_field : int
        Crops cut from one observed scene (live forward model).
    hr_crop_size : int
        Side of a crop, high-resolution pixels (live forward model).
    target_psf_fwhm_arcsec : float
        Arcseconds. FWHM of the Gaussian the target is smoothed with. 0: none.
    galaxy_blur_prob : float
        Share of visits in which the galaxies, not the stars, are smoothed. 0: off.
    galaxy_blur_fwhm_max : float
        Arcseconds. The FWHM of that smoothing is uniform between 0 and this value.
    galaxy_flux_scale_prob : float
        Share of visits in which the galaxies are brightened by a random factor, so that extended cores
        saturate. 0: off.
    smooth_light_prob : float
        Share of visits that get a piece of a large smooth galaxy, in target and input. 0: off.
    """

    crops_per_field: int = _setting(8, Whole(1), **_OF_THE_RUN)
    # About half a field of 510 pixels, and a whole number of LR pixels.
    hr_crop_size: int = _setting(256, Whole(1), **_OF_THE_RUN)
    target_psf_fwhm_arcsec: float = _setting(
        defaults.TARGET_PSF_FWHM_ARCSEC,
        Between(0, target_blur.TARGET_PSF_FWHM_MAX_ARCSEC, unit=" arcsec"),
        keyword="target_fwhm_arcsec", recorded=Recorded.ALWAYS, per_member=False)
    galaxy_blur_prob: float = _setting(defaults.GALAXY_BLUR_PROB, PROBABILITY)
    galaxy_blur_fwhm_max: float = _setting(
        defaults.GALAXY_BLUR_FWHM_MAX,
        Between(0, target_blur.TARGET_PSF_FWHM_MAX_ARCSEC, above=True, unit=" arcsec"),
        switch="galaxy_blur_prob")
    galaxy_flux_scale_prob: float = _setting(
        defaults.GALAXY_FLUX_SCALE_PROB, PROBABILITY,
        recorded_with={"galaxy_flux_scale_range": TRAIN_GALAXY_FLUX_SCALE_RANGE})
    smooth_light_prob: float = _setting(
        defaults.SMOOTH_LIGHT_PROB, PROBABILITY,
        recorded_with={"smooth_light_re_arcsec": smooth_light.TRAIN_SMOOTH_LIGHT_RE_ARCSEC,
                       "smooth_light_level_sigma": smooth_light.TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA})


@dataclass(frozen=True)
class ScheduleSettings(Settings):
    """How long and how fast to train.

    The learning rate rises linearly to ``lr_peak``, then falls along a cosine to ``lr_final`` at the last
    step.

    Parameters
    ----------
    steps : int
        Optimizer steps, counted from the start of the network.
    batch_size : int
        Crops per step.
    evaluate_every : int
        Steps between two validations. Checkpoints are saved only there.
    milestones : tuple of int
        Steps whose state is kept for good; multiples of ``evaluate_every``.
    lr_peak, lr_final : float
        Learning rate after the warmup and at the last step.
    lr_warmup_steps : int
        Steps of the warmup.
    plateau_lr_enabled : bool
        Cut the learning rate when validation stalls. It acts on the ``l1`` loss only, whose plateau is a
        solution without faint sources.
    plateau_lr_factor : float
        Factor of one cut, in (0, 1].
    plateau_lr_patience, plateau_lr_cooldown : int
        Steps without progress before a cut, and steps after a cut before the next.
    plateau_lr_min_delta, plateau_lr_min_delta_rel : float
        Progress is an improvement larger than both the absolute and the relative value.
    plateau_lr_min_lr : float
        Lowest learning rate of every step, with or without cuts. An ``lr_final`` below it is not reached.
    plateau_lr_metric : {"combined_loss", "psnr_stretched"}
        The validation metric that is watched.
    plateau_rollback_min_gap : float
        dB. A stall this far below the highest PSNR restores the best checkpoint.
    plateau_lr_recovery : bool
        Undo one cut at each new best checkpoint.
    checkpoint_metric : {"full_loss", "psnr"}
        What decides which checkpoint is the best one, which every loader takes. ``"full_loss"``: the lowest
        full loss, which is the loss plus all penalties of the run at their final weights, measured on fixed
        images (:mod:`~euclid_polish.training.full_loss`). It holds a few of the real tiles out of training.
        ``"psnr"``: the highest PSNR of the validation images.
    optimizer : {"muon"} or None
        ``"muon"``: the convolution kernels take the steps of Muon (:mod:`~euclid_polish.training.muon`), at
        the same learning rate, and every array of gradients is clipped by itself. ``None``: Adam for all
        weights.
    """

    steps: int = _setting(defaults.STEPS, Whole(1), origin_key="target_steps", per_member=False,
                           **_OF_THE_RUN)
    batch_size: int = _setting(defaults.BATCH_SIZE, Whole(1), per_member=False, **_OF_THE_RUN)
    # The absent values are those that continuing an old member took before the files recorded these
    # settings; docs/training.md#settings-of-the-whole-run gives the evidence.
    evaluate_every: int = _run_wide(defaults.EVALUATE_EVERY, Whole(1), absent=1000)
    milestones: tuple[int, ...] = _run_wide((), step_list, absent=())
    lr_peak: float = _run_wide(defaults.LR_PEAK, POSITIVE, absent=5e-4)
    lr_final: float = _run_wide(defaults.LR_FINAL, NON_NEGATIVE, absent=2e-5)
    lr_warmup_steps: int = _run_wide(defaults.LR_WARMUP_STEPS, Whole(0), absent=2000)
    plateau_lr_enabled: bool = _run_wide(defaults.PLATEAU_LR_ENABLED, flag, flag_takes_number=True,
                                         absent=False)
    plateau_lr_factor: float = _run_wide(defaults.PLATEAU_LR_FACTOR, Between(0, 1, above=True), absent=0.5)
    plateau_lr_patience: int = _run_wide(defaults.PLATEAU_LR_PATIENCE, Whole(0), absent=5000)
    plateau_lr_min_delta: float = _run_wide(defaults.PLATEAU_LR_MIN_DELTA, NON_NEGATIVE, absent=0.0)
    plateau_lr_min_delta_rel: float = _run_wide(defaults.PLATEAU_LR_MIN_DELTA_REL, NON_NEGATIVE,
                                                absent=0.01)
    plateau_lr_cooldown: int = _run_wide(defaults.PLATEAU_LR_COOLDOWN, Whole(0), absent=2000)
    plateau_lr_min_lr: float = _run_wide(defaults.PLATEAU_LR_MIN_LR, NON_NEGATIVE, absent=1e-6)
    plateau_lr_metric: str = _run_wide(defaults.PLATEAU_LR_METRIC, one_of(_PLATEAU_METRICS),
                                       choices=_PLATEAU_METRICS, absent="combined_loss")
    plateau_rollback_min_gap: float = _run_wide(defaults.PLATEAU_ROLLBACK_MIN_GAP, NON_NEGATIVE,
                                                absent=0.2)
    plateau_lr_recovery: bool = _run_wide(defaults.PLATEAU_LR_RECOVERY, flag, flag_takes_number=True,
                                          absent=True)
    checkpoint_metric: str = _run_wide("full_loss", one_of(CHECKPOINT_METRICS), choices=CHECKPOINT_METRICS,
                                       absent="psnr")
    optimizer: str | None = _setting(None, Optional(one_of((MUON,))), choices=(MUON,))

    def _check_together(self) -> None:
        bad = [step for step in self.milestones if step % self.evaluate_every]
        need(not bad, f"milestones {bad} are not multiples of evaluate_every={self.evaluate_every}")


@dataclass(frozen=True)
class ExecutionSettings(Settings):
    """How the steps are computed. Only ``seed`` changes what is learned.

    Parameters
    ----------
    seed : int or None
        Seed of the initial weights, the data order and the simulated observations. ``None``: a random one.
    deterministic : bool
        Use TensorFlow's deterministic operations, which are slower.
    xla : bool
        Compile the training step with XLA.
    bf16 : bool
        Run the residual blocks in bfloat16 while training. The weights and inference stay float32.
    steps_per_call : int
        Training steps per TensorFlow call.
    device_prefetch : bool
        Copy the next batch to the GPU ahead of time.
    """

    seed: int | None = _setting(None, Optional(Whole(0)), **_OF_THE_RUN)
    deterministic: bool = _run_wide(False, flag, absent=False)
    xla: bool = _setting(False, flag, keyword="jit_compile", origin_key="jit_compile",
                         recorded=Recorded.ALWAYS)
    bf16: bool = _setting(False, flag, keyword="mixed_precision", origin_key="mixed_precision",
                          recorded=Recorded.ALWAYS)
    steps_per_call: int = _run_wide(defaults.STEPS_PER_CALL, Whole(1), absent=25)
    device_prefetch: bool = _run_wide(defaults.DEVICE_PREFETCH, flag, absent=True)


GROUPS: dict[str, type[Settings]] = {
    "network": NetworkSettings,
    "loss": LossSettings,
    "penalties": PenaltySettings,
    "observation": ObservationSettings,
    "scene": SceneSettings,
    "schedule": ScheduleSettings,
    "execution": ExecutionSettings,
}
#: Setting name -> name of its group.
GROUP_OF = {item.name: group for group, cls in GROUPS.items() for item in fields(cls)}


def _with_names(name: str, facts: Facts) -> Facts:
    """The facts with the names that a field leaves out, because they are its own."""
    return replace(facts, keyword=facts.keyword or name, origin_key=facts.origin_key or name,
                   switch=facts.switch or name)


#: Setting name -> its facts, with every name filled in.
FACTS = {item.name: _with_names(item.name, item.metadata["facts"])
         for cls in GROUPS.values() for item in fields(cls)}


def setting_default(name: str) -> Any:
    """Return the default of the setting ``name``."""
    return getattr(GROUPS[GROUP_OF[name]], name)


def setting_type(name: str) -> type:
    """Return the type of the setting ``name`` when it is set: bool, int, float, str or tuple."""
    hint = get_type_hints(GROUPS[GROUP_OF[name]])[name]
    if isinstance(hint, UnionType):
        hint = next(part for part in get_args(hint) if part is not NoneType)
    return get_origin(hint) or hint


def setting_help(name: str) -> str:
    """Return what the documentation of its group says about the setting ``name``, as one line."""
    text = inspect.getdoc(GROUPS[GROUP_OF[name]]) or ""
    found = re.search(rf"^(?:\w+, )*{name}\b.* : .*\n((?:    .*\n?)+)", text, re.MULTILINE)
    if found is None:
        raise ValueError(f"{GROUPS[GROUP_OF[name]].__name__} does not document {name}")
    return " ".join(found[1].split()).replace("``", "")


def check_setting(name: str, value: Any) -> Any:
    """Return ``value`` in the type of the setting ``name``.

    Raises
    ------
    ValueError
        If there is no such setting, or if the value is not valid for it.
    """
    if name not in FACTS:
        raise ValueError(f"{name!r} is not a training setting{close_names(name, FACTS)}")
    return FACTS[name].check(name, value)


_JSON_TYPES = {bool: "bool", int: "int", float: "float", str: "str", tuple: "list"}


def setting_limits() -> dict[str, dict[str, Any]]:
    """Return the range and the choices of every setting, ready for JSON.

    A form can check its fields with these. What a list or a path may hold, and which settings fit together,
    is not among them; the recipe checks that.

    Returns
    -------
    dict
        Setting name to a dict with ``type`` (``"bool"``, ``"int"``, ``"float"``, ``"str"`` or ``"list"``),
        ``optional`` (whether the setting may be unset), ``min`` and ``max`` (a number, None without a limit),
        ``above_min`` (whether the value must be larger than ``min``, and not equal) and ``choices`` (the
        list of words, None if any is possible or the setting is no word).

    Examples
    --------
    >>> setting_limits()["plateau_lr_factor"]
    {'type': 'float', 'optional': False, 'min': 0, 'above_min': True, 'max': 1, 'choices': None}
    """
    return {name: _limits(name, facts) for name, facts in FACTS.items()}


def _limits(name: str, facts: Facts) -> dict[str, Any]:
    """What :func:`setting_limits` says about one setting."""
    check = facts.check
    if isinstance(check, Optional):
        check = check.check
    low = check.low if isinstance(check, (Between, Whole)) else None
    high = check.high if isinstance(check, Between) and math.isfinite(check.high) else None
    return {"type": _JSON_TYPES[setting_type(name)], "optional": setting_default(name) is None, "min": low,
            "above_min": isinstance(check, Between) and check.above, "max": high,
            "choices": None if facts.choices is None else list(facts.choices)}
