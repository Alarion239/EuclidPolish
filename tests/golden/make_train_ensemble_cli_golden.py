"""Golden record of the command line of ``scripts/train_ensemble.py``.

Every flag with its type, default, choices and help, and what some command lines parse to. The console, the job
files on the cluster and their replays write these flags.

Rewrite the reference with ``python -m tests.golden.make_train_ensemble_cli_golden``, and only when a change is
intended.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any
from unittest import mock

from scripts import train_ensemble

REFERENCE = Path(__file__).with_name("train_ensemble_cli.json")

#: Defaults that follow the folders of the checkout.
_FOLDERS = ("records_dir",)

COMMAND_LINES = (
    "",
    "--mode add --count 3 --steps 200000",
    "--mode continue --members member_03 --extra-steps 50000",
    "--mode continue --members member_03,member_04 --target-steps 200000 --array-task",
    "--mode fork --fork-from member_02 --fork-track loss --count 2 --base-seed 7",
    "--forward-onthefly 1 --psf-subset 64 --crops-per-field 8 --hr-crop-size 256 --psf-warp-prob 0.5 "
    "--psf-warp-alpha-max 5 --psf-warp-sigma 2.5 --saturation-mask-prob 0.5 --starless 1 --star-prior-json {}",
    "--asinh-knees 0.1,10 --learn-output-knee --output-knee 10 --knee-loss balanced --loss-knees 0.1 "
    "--loss-floor 1 --knee-tilt -0.25 --loss-knee-weights 3,1 --lupton-loss --brightness-consistency",
    "--isotropy-penalty 0.5 --isotropy-knee 0.01 --isotropy-scales 64:3:21:1 --isotropy-per-batch "
    "--isotropy-tolerance 0 --real-equivariance 1 --real-equivariance-tiles t.npy --real-equivariance-batch 2 "
    "--real-equivariance-ramp 0.2,0.4 --real-equivariance-mask 4,4",
    "--noise-texture-jitter --galaxy-blur-prob 0.5 --galaxy-blur-fwhm-max 0.4 --galaxy-flux-scale-prob 0.05 "
    "--smooth-light-prob 0.2 --nisp-artefacts mask --blank-pixels q1 --bright-stars far,off_field",
    "--loss l3 --noise-aug 1 --bootstrap 0.8 --asinh-knee 10 --target-psf-fwhm-arcsec 0.1 --icnr --xla --bf16 "
    "--batch-size 2 --evaluate-every 10 --milestones 10,20 --num-res-blocks 8 --lr-peak 1e-3 --lr-final 1e-6 "
    "--lr-warmup-steps 5 --plateau-lr-enabled 1 --plateau-lr-factor 0.25 --plateau-lr-patience 7 "
    "--plateau-lr-min-delta 0.1 --plateau-lr-min-delta-rel 0.2 --plateau-lr-cooldown 3 --plateau-lr-min-lr 1e-7 "
    "--plateau-lr-metric psnr_stretched --plateau-rollback-min-gap 0.3 --plateau-lr-recovery 0",
    "--member-spec [{\"loss\":\"l2\"},{}] --base-dir ens --records-dir records --member-names member_01,member_02",
    "--loss l4",
    "--blank-pixels dr2",
    "--steps many",
    "--extra-steps 5 --target-steps 6",
)


def _parse(line: str) -> argparse.Namespace:
    with mock.patch.object(sys, "argv", ["train_ensemble.py", *line.split()]):
        return train_ensemble.parse_args()


def _parsed(line: str) -> Any:
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            values = vars(_parse(line))
    except SystemExit:
        return {"error": errors.getvalue().splitlines()[-1]}
    return {name: value for name, value in values.items() if name not in _FOLDERS}


def _flag(action: argparse.Action) -> dict[str, Any]:
    kind = action.type
    return {"flags": list(action.option_strings), "name": action.dest, "action": type(action).__name__,
            "type": getattr(kind, "__name__", None), "default": "<folder>" if action.dest in _FOLDERS else action.default,
            "choices": None if action.choices is None else list(action.choices), "help": action.help}


def describe() -> dict[str, Any]:
    """Return the flags in their order, the description, and what every command line parses to."""
    parsers: list[argparse.ArgumentParser] = []
    parse = argparse.ArgumentParser.parse_args

    def spy(parser: argparse.ArgumentParser, *args: Any, **kwargs: Any) -> argparse.Namespace:
        parsers.append(parser)
        return parse(parser, *args, **kwargs)

    with mock.patch.object(argparse.ArgumentParser, "parse_args", spy):
        _parse("")
    parser, = parsers
    seen = {"description": parser.description, "flags": [_flag(action) for action in parser._actions],
            "parsed": {line: _parsed(line) for line in COMMAND_LINES}}
    return json.loads(json.dumps(seen))


def main() -> None:
    """Write the reference file."""
    REFERENCE.write_text(json.dumps(describe(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
