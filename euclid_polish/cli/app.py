"""The ``euclid-polish`` command: the public API on files.

Every subcommand reads its files, calls :mod:`euclid_polish` and writes the result. What it made, or was asked
to show, goes to stdout; progress goes to stderr. A mistake in the input gives one line on stderr and exit
status 2.

The public names are used as ``ep.<name>``, which imports them on first use. ``euclid-polish --help`` is
therefore quick and works without TensorFlow.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import logging
import os
import platform
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import euclid_polish as ep
from euclid_polish import inference
from euclid_polish._lazy import EXTRA_FOR_MODULE
from euclid_polish.inference.spec import read_json_object

logger = logging.getLogger(__name__)

PROG = "euclid-polish"

#: Side of the demonstration scenes, HR pixels.
_SCENE_SIZE = 256
#: Validation scenes of a simulated training run.
_VALIDATION_SCENES = 8

#: Settings of a training recipe that are also settings of the Euclid forward model.
_FORWARD_SETTINGS = ("psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma", "saturation_mask_prob",
                     "blank_pixels")
#: Settings of a training recipe that the command passes to the data.
_CROP_SETTINGS = ("hr_crop_size", "crops_per_field", "target_psf_fwhm_arcsec")

#: What a wrong file, a wrong value or a missing optional package raises.
_USER_ERRORS = (ValueError, OSError, ImportError, RuntimeError)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments without the program name. Default: those of the process.

    Returns
    -------
    int
        Exit status: 0, 2 after an error of the user, or 130 after Ctrl-C.
    """
    args = build_parser().parse_args(argv)
    debug = getattr(args, "debug", False)
    if not debug:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    logging.basicConfig(stream=sys.stderr, format="%(message)s")
    logging.getLogger("euclid_polish").setLevel(logging.INFO)
    try:
        # The training loop prints its progress; stdout is for the result alone.
        with contextlib.redirect_stdout(sys.stderr):
            result = args.run(args)
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted", file=sys.stderr)
        return 130
    except _USER_ERRORS as error:
        if debug:
            raise
        message = " ".join(str(error).split()) or type(error).__name__
        print(f"{PROG} {args.command}: error: {message}", file=sys.stderr)
        return 2
    print(result)
    return 0


# ---------------------------------------------------------------------------
# Subcommands: each returns the text for stdout
# ---------------------------------------------------------------------------

def _upsample(args: argparse.Namespace) -> str:
    files = _band_files(args.files, "--files") if "=" in args.files[0] else None
    out = Path(args.out)
    if not out.parent.is_dir():
        raise FileNotFoundError(f"the folder of the output does not exist: {out.parent}")
    _keep_inputs(out, args.files if files is None else files.values())
    if files is not None:
        image = ep.read_euclid_cutouts(files)
    elif len(args.files) == 1:
        image = _read_image(args.files[0])
    else:
        raise ValueError("--files takes one multi-band FITS file or BAND=FILE for every band, got "
                         f"{' '.join(args.files)}")
    sr = ep.load_model(args.model)(image, tile=args.tile, tta=args.tta)
    logger.info("%r -> %r", image, sr)
    sr.save_fits(str(out))
    return str(out)


def _simulate(args: argparse.Namespace) -> str:
    forward = _forward(args, recipe=args.recipe)
    folder = Path(args.out_dir)
    paths = folder / "lr.fits", folder / "truth.fits"
    if args.scene is not None:
        for path in paths:
            _keep_inputs(path, [args.scene])
    # Two streams of one seed: the scene stays the same when only the telescope changes.
    scene_rng, observation_rng = np.random.default_rng(args.seed).spawn(2)
    if args.scene is None:
        scene, stars = ep.SersicScenes(size=args.size).draw_with_stars(rng=scene_rng)
    else:
        scene, stars = _read_image(args.scene), None
    observation = forward.observe(scene, stars=stars, rng=observation_rng)
    logger.info("%r; truth %r", observation.lr, observation.truth)
    folder.mkdir(parents=True, exist_ok=True)
    for path, image in zip(paths, (observation.lr, observation.truth), strict=True):
        image.save_fits(str(path))
    return "\n".join(map(str, paths))


def _train(args: argparse.Namespace) -> str:
    out = Path(args.out)
    if not args.resume and out.is_dir() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; give --resume to continue that run, or another --out")
    recipe = _training_recipe(args.recipe, args.steps, dict(args.set))
    if args.lr is not None or args.hr is not None:
        data, used = _array_pairs(args, recipe)
    else:
        data, used = _simulated_pairs(args, recipe)
    logger.info("%r", data)
    # ``train`` names the settings that the data ignores; those used above must not be among them.
    defaults = ep.TrainingRecipe().settings()
    reset = {name: defaults[name] for name in used}
    # The windows of the isotropy penalty have to fit the crop of the recipe, so it must not shrink.
    reset["hr_crop_size"] = max(reset["hr_crop_size"], recipe.scene.hr_crop_size)
    ep.train(data, args.out, recipe=recipe.replace(**reset), resume=args.resume)
    return args.out


def _info(args: argparse.Namespace) -> str:
    return _describe_installation() if args.model is None else _describe_model(args.model)


def _export(args: argparse.Namespace) -> str:
    return str(ep.load_model(args.model).save_pretrained(args.out))


# ---------------------------------------------------------------------------
# From arguments to objects of the library
# ---------------------------------------------------------------------------

def _band_files(items: Sequence[str], option: str) -> dict[str, str]:
    """``["VIS=a.fits", ...]`` as a dict."""
    files: dict[str, str] = {}
    for item in items:
        band, equals, path = item.partition("=")
        if not (band and equals and path):
            raise ValueError(f"{option}: expected BAND=FILE, got {item!r}")
        if band in files:
            raise ValueError(f"{option}: band {band} is given twice")
        files[band] = path
    return files


def _keep_inputs(out: Path, inputs: Iterable[str]) -> None:
    """Refuse an output that would replace one of the inputs."""
    if out.exists() and any(Path(item).exists() and out.samefile(item) for item in inputs):
        raise ValueError(f"{out} is an input; choose another output")


def _read_image(path: str) -> Any:
    try:
        return ep.Image.from_fits(path)
    except OSError as error:
        if error.filename is not None:
            raise
        # Astropy does not say which file is no FITS file.
        raise OSError(f"{path}: {error}") from error


def _read_array(path: str) -> np.ndarray:
    try:
        array = np.load(path)
    except (ValueError, EOFError) as error:
        raise ValueError(f"{path} is not a .npy file of numbers") from error
    if not isinstance(array, np.ndarray):
        raise ValueError(f"{path} holds several arrays; save one with numpy.save")
    if array.ndim != 4:
        raise ValueError(f"{path} must have shape (N, H, W, bands), got {array.shape}")
    return array


def _forward(args: argparse.Namespace, **settings: Any) -> Any:
    """The calibrated Euclid model with the PSF and the noise of the command line."""
    psf: dict[str, Any] | None
    if args.psf is None:
        psf = None
    elif args.psf == ["gaussian"]:
        # A dict, not a PSFModel: the recipe then warps these kernels as it warps measured ones.
        psf = {band.name: ep.PSF.gaussian(band.psf_fwhm_arcsec, ep.EUCLID.hr_scale_arcsec)
               for band in ep.EUCLID.bands}
    else:
        psf = _band_files(args.psf, "--psf")
    noise = None if args.noise_sigma is None else ep.noise.GaussianNoise(sigma_e=args.noise_sigma)
    try:
        return ep.EuclidForwardModel(psf, noise=noise, **settings)
    except FileNotFoundError as error:
        if psf is not None:
            raise
        folder = ep.get_settings().path("euclid_psf_dir")
        raise FileNotFoundError(f"the measured Euclid PSFs are not in {folder}; give "
                                "--psf BAND=FILE for every band, or --psf gaussian") from error


def _training_recipe(source: str, steps: int | None, changes: Mapping[str, Any]) -> Any:
    """The recipe named ``source`` or stored in that file, with other settings."""
    scaled = {"small": ep.TrainingRecipe.small, "polish": ep.TrainingRecipe.polish,
              "euclid-polish": ep.TrainingRecipe.euclid_polish}     # their schedule follows the steps
    if source in scaled:
        recipe = scaled[source]() if steps is None else scaled[source](steps)
        return recipe.replace(**changes)
    if source == "production":
        recipe = ep.TrainingRecipe.production()
    elif Path(source).is_file():
        try:
            recipe = ep.TrainingRecipe.from_dict(read_json_object(Path(source)))
        except (ValueError, TypeError) as error:
            raise ValueError(f"{source} is not a recipe as TrainingRecipe.to_dict() gives it: "
                             f"{error}") from error
    else:
        raise ValueError(f"--recipe must be {', '.join(scaled)}, production or a JSON file, got {source!r}")
    return recipe.replace(**{**({} if steps is None else {"steps": steps}), **changes})


def _array_pairs(args: argparse.Namespace, recipe: Any) -> tuple[Any, tuple[str, ...]]:
    """Pairs from ``--lr`` and ``--hr``, and the settings of the recipe they use."""
    if args.lr is None or args.hr is None:
        raise ValueError("--lr and --hr belong together: give both")
    clash = [option for option in ("scenes", "psf", "noise_sigma") if getattr(args, option) is not None]
    if clash:
        raise ValueError(f"--{clash[0].replace('_', '-')} simulates observations, but --lr and --hr are "
                         "finished pairs")
    pairs = ep.ArrayPairs(_read_array(args.lr), _read_array(args.hr), hr_crop=recipe.scene.hr_crop_size)
    return pairs, ("hr_crop_size",)


def _simulated_pairs(args: argparse.Namespace, recipe: Any) -> tuple[Any, tuple[str, ...]]:
    """Scenes observed while the network trains, and the settings of the recipe they use."""
    settings = recipe.settings()
    crop = recipe.scene.hr_crop_size
    if args.scenes is None:
        scenes, validation = ep.SersicScenes(size=max(_SCENE_SIZE, crop)), _VALIDATION_SCENES
    else:
        scenes = _read_array(args.scenes)
        validation = min(_VALIDATION_SCENES, max(1, len(scenes) // 10))
    forward = _forward(args, **{name: settings[name] for name in _FORWARD_SETTINGS})
    pairs = ep.SimulatedPairs(scenes, forward, validation=validation, hr_crop=crop,
                              crops_per_scene=recipe.scene.crops_per_field,
                              target_fwhm_arcsec=recipe.scene.target_psf_fwhm_arcsec)
    return pairs, (*_FORWARD_SETTINGS, *_CROP_SETTINGS)


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------

def _describe_model(name: str) -> str:
    folder = inference.find_model(name)
    model = ep.load_model(folder)
    spec = model.spec
    output = "electrons" if spec.output == "electrons" else f"stretched at {spec.output_knee_e:g} e-"
    rows = {
        "folder": str(folder),
        "network": spec.kind,
        "bands in": " ".join(spec.bands_in),
        "bands out": " ".join(spec.bands_out),
        "pixel scale": f"{spec.pixel_scale_arcsec:g} -> {spec.output_scale_arcsec:g} arcsec (x{spec.scale})",
        "input knees": " ".join(f"{knee:g}" for knee in spec.knees_e) + " e-",
        "output": output,
        "blocks": f"{spec.num_res_blocks} of {spec.num_filters} filters, reach {spec.margin} input pixels",
        "parameters": f"{model.num_parameters:,}",
        "target FWHM": ("unknown" if spec.target_fwhm_arcsec is None
                        else f"{spec.target_fwhm_arcsec:g} arcsec"),
    }
    record = inference.training_record(folder)
    if not record:
        return _table(rows | {"recipe": "not recorded"})
    try:
        recipe = ep.TrainingRecipe.from_origin(record)
    except ValueError as error:     # an old or edited record must not hide the rest
        return _table(rows | {"recipe": f"unreadable: {error}"})
    # An older record of the lab's script lacks the settings of the whole run: they read as the values of
    # its time, which the table names as such rather than as recorded ones.
    silent = [name for name in ep.TrainingRecipe.UNRECORDED if name not in record]
    if silent:
        rows["not recorded"] = ", ".join(silent)
    defaults = ep.TrainingRecipe().settings()
    changed = {name: value for name, value in recipe.settings().items() if value != defaults[name]}
    text = _table(rows | {"recipe": "the defaults of TrainingRecipe" + (", except" if changed else "")})
    text += _indented(changed)
    if "data" in record:
        text += "\ntraining data" + _indented(record["data"])
    return text


def _describe_installation() -> str:
    rows = {"version": ep.__version__, "package": str(Path(ep.__file__).parent),
            "python": platform.python_version()}
    for extra in dict.fromkeys(EXTRA_FOR_MODULE.values()):
        missing = [module for module, name in EXTRA_FOR_MODULE.items()
                   if name == extra and importlib.util.find_spec(module) is None]
        rows[extra] = (f"missing {', '.join(missing)}: pip install 'euclid-polish[{extra}]'" if missing
                       else "installed")
    return _table(rows)


def _indented(values: Mapping[str, Any]) -> str:
    lines = _table({name: json.dumps(value) for name, value in values.items()}).splitlines()
    return "".join(f"\n  {line}" for line in lines)


def _table(rows: Mapping[str, str]) -> str:
    width = max(map(len, rows), default=0)
    return "\n".join(f"{name:<{width}}  {value}" for name, value in rows.items())


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------

def _tile(text: str) -> int | str | None:
    if text == "auto":
        return text
    if text == "none":
        return None
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be auto, none or a number of pixels, got {text!r}") from None


def _setting(text: str) -> tuple[str, Any]:
    """``name=value``, the value in JSON; what is no JSON is a string."""
    name, equals, value = text.partition("=")
    if not (name and equals):
        raise argparse.ArgumentTypeError(f"must be NAME=VALUE, got {text!r}")
    try:
        return name, json.loads(value)
    except ValueError:
        return name, value


_MODEL_HELP = "model folder, or the name of a model in ckpt/ensemble"
_EXAMPLES = f"""examples:
  {PROG} upsample --model MODEL --files VIS=vis.fits Y_E=y.fits J_E=j.fits H_E=h.fits --out sr.fits
  {PROG} simulate --psf gaussian --seed 1 --out-dir demo
  {PROG} train --psf gaussian --steps 2000 --out runs/mine
  {PROG} info runs/mine
"""


def build_parser() -> argparse.ArgumentParser:
    """The parser of the command, for example to check an argument list without running it."""
    common = argparse.ArgumentParser(add_help=False)
    # Suppressed default: the option may stand before or after the subcommand.
    common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                        help="show the traceback of an error")
    parser = argparse.ArgumentParser(
        prog=PROG, parents=[common], epilog=_EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Super-resolve Euclid images, simulate observations and train networks.")
    parser.add_argument("--version", action="version", version=f"{PROG} {ep.__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, run: Any, summary: str, details: str = "") -> argparse.ArgumentParser:
        sub = commands.add_parser(name, parents=[common], help=summary,
                                  description=f"{summary[0].upper()}{summary[1:]}. {details}".strip())
        sub.set_defaults(run=run)
        return sub

    upsample = command("upsample", _upsample, "super-resolve one observation",
                       "Prints the path of the result.")
    upsample.add_argument("--model", required=True, help=_MODEL_HELP)
    upsample.add_argument("--files", required=True, nargs="+", metavar="FILE",
                          help="BAND=FILE for the archive cutout of every band, in ADU/s with MAGZERO, or "
                               "one FITS file with all bands in electrons, as simulate writes it")
    upsample.add_argument("--out", required=True, metavar="SR.fits", help="output, replaced if it exists")
    upsample.add_argument("--tile", type=_tile, default="auto", metavar="N",
                          help="largest side that runs in one piece, input pixels; auto (default) or none. "
                               "It bounds the memory and does not change the result")
    upsample.add_argument("--tta", choices=["d4"],
                          help="average over the eight flips and quarter turns, at eight times the cost")

    simulate = command("simulate", _simulate, "observe a clean scene with the Euclid forward model",
                       "Writes lr.fits (the observation) and truth.fits, and prints their paths.")
    simulate.add_argument("--scene", metavar="FILE",
                          help="clean scene: FITS file with the four bands in electrons at 0.05 arcsec per "
                               "pixel. Default: random Sersic galaxies and stars")
    simulate.add_argument("--size", type=int, default=_SCENE_SIZE, metavar="N",
                          help="side of a random scene, pixels of 0.05 arcsec (default %(default)s)")
    simulate.add_argument("--recipe", default="training",
                          help="training (default): as the lab's training data; legacy: as its oldest "
                               "records; clean: PSF and pixels only")
    _add_telescope(simulate)
    simulate.add_argument("--seed", type=int, help="the same seed gives the same files")
    simulate.add_argument("--out-dir", required=True, metavar="DIR", help="made if it does not exist")

    train = command("train", _train, "train a network",
                    "The examples are random Sersic scenes, your clean scenes (--scenes) or your finished "
                    "pairs (--lr, --hr). Arrays are .npy files in electrons with the Euclid bands last. "
                    "Prints the folder of the model.")
    train.add_argument("--out", required=True, metavar="DIR", help="folder of the run, empty or new")
    train.add_argument("--resume", action="store_true", help="continue the run in --out up to --steps")
    train.add_argument("--recipe", default="small",
                       help="small (default): a small POLISH for a laptop; polish; euclid-polish: for a GPU; "
                            "production: with the data options of the lab; or a JSON file from "
                            "TrainingRecipe.to_dict()")
    train.add_argument("--steps", type=int, metavar="N", help="optimizer steps from the start of the network")
    train.add_argument("--set", type=_setting, action="append", default=[], metavar="NAME=VALUE",
                       help="change one setting of the recipe, for example num_res_blocks=8, "
                            "hr_crop_size=64, loss=l1 or asinh_knee=10; repeatable")
    train.add_argument("--scenes", metavar="FILE.npy",
                       help="clean scenes, shape (N, H, W, 4), at 0.05 arcsec per pixel")
    train.add_argument("--lr", metavar="FILE.npy", help="observed fields, shape (N, h, w, 4)")
    train.add_argument("--hr", metavar="FILE.npy", help="their targets, shape (N, 2 h, 2 w, 4)")
    _add_telescope(train)

    info = command("info", _info, "describe a model, or this installation")
    info.add_argument("model", nargs="?", help=f"{_MODEL_HELP}. Default: describe the installation")

    export = command("export", _export, "copy a model into a small portable folder",
                     "The copy has polish.json and weights.npz, without training state. Prints its path.")
    export.add_argument("--model", required=True, help=_MODEL_HELP)
    export.add_argument("--out", required=True, metavar="DIR", help="made if it does not exist")
    return parser


def _add_telescope(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--psf", nargs="+", metavar="PSF",
                        help="BAND=FILE.fits for every band, or gaussian. Default: the measured PSFs in "
                             "data/euclid_psf")
    parser.add_argument("--noise-sigma", type=float, metavar="E",
                        help="white Gaussian noise of E electrons per observed pixel, instead of the noise "
                             "of Euclid's mosaics")
