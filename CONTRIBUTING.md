# Contributing

**License.** The repository has no license yet; the owners must choose one. Until then the code may not be
redistributed or reused, so please open an issue before you start on a contribution.

## Setup

```bash
conda env create -f environment.yml && conda activate EuclidPolishEnv
pip install --no-deps -e . -e ./euclid-polish-lab   # optional: import both packages from any folder
```

Without conda, install the extras you need, such as `pip install -e ".[tensorflow,simulate]" --group test`
(`--group` needs pip 25.1). The core install has no TensorFlow: it covers PSFs, noise and the forward model.
`pyproject.toml` lists the extras. The lab, `euclid_polish_lab`, is its own distribution, built from
`euclid-polish-lab/`, whose `pyproject.toml` lists its dependencies; that folder holds a link to the package
at the root. Install it together with the library, `pip install -e . -e ./euclid-polish-lab`, so that pip
takes the library from the checkout and not from an index.

## Tests

```bash
python -m pytest tests/test_public_api.py tests/test_packaging.py tests/test_image_is_leaf.py   # quick
python -m pytest tests/test_<module>.py          # what you changed
python -m pytest                                 # everything: several thousand tests, slow
ruff check .
```

Tests must pass in a clean checkout, which has neither `data/` nor `ckpt/`. Mark a test that needs them
`data`, one that takes more than a few seconds `slow`, one that needs TensorFlow `tensorflow`, and one of the
console backend `web`. Skip marked tests with `-m "not slow and not tensorflow"`.

**Golden tests** (`tests/golden/`) pin the pixels and the final random state of seeded scenes and
observations. Old seeds must replay: records resume shard by shard, and checkpoints are compared across runs.
If one fails, the change is wrong until proven intended. Rewrite a reference
(`python -m tests.golden.make_forward_golden`) only for an intended change of the physics, in its own commit,
and say why.

**Documentation.** `tests/test_examples.py` runs the examples and the Python blocks of the README and of
`docs/`, follows the links, and compares the table of settings and the production command with the code. Run it
after a change of the public interface.

### Type checking

`pyproject.toml` names no interpreter, because it differs per machine. Either pass yours:

```bash
pyright --pythonpath "$(which python)"
```

or keep a local, git-ignored `pyrightconfig.json`:

```json
{"extends": "./pyproject.toml", "venvPath": "/path/to/conda/envs", "venv": "EuclidPolishEnv"}
```

`euclid_polish/`, `euclid_polish_lab/` and `scripts/` have no errors, and CI keeps it so. CI checks with the versions in
`.github/type-check-requirements.txt`; with other versions of the dependencies pyright can report more. Silence one only for a wrong or missing stub
of a dependency, with the rule and the reason on the line: `# pyright: ignore[reportMissingImports]  (optional)`.

## Layers

```
instrument, photometry, io, provenance
image, psf
sky, population, tng, catalog
forward
training, inference
eval, studies, ensemble
cli, web, scripts
```

A module imports only from its own layer or one above it in this list. The full list is `LAYERS` in
`tests/test_layering.py`; it holds for the units of both packages. The library, `euclid_polish`, never imports
the lab, `euclid_polish_lab`. No module outside `web` imports the console, the packages never import `scripts`,
and no code in the repository imports an old path of a moved module (`euclid_polish/_moved.py`).
A package `__init__` exports names lazily through `euclid_polish._lazy.attach`; list a new name in its table
and in the `TYPE_CHECKING` block.

## Style

- Plain, short sentences. American spelling. Lines up to 110 characters.
- Public names have type annotations and a numpydoc docstring, with the array shape and the unit in the type
  line. Constructor parameters are documented on the class.
- A comment gives a reason or a constraint, in the present tense, with the source of a number. History
  (dates, member numbers, job ids, commits) goes to `CHANGELOG.md` or `docs/decisions/`.
- Images are `(H, W, C)` float32 in electrons over the exposure stack. Names carry other units: `_arcsec`,
  `_e`. Astropy quantities are accepted at the edges and converted once.
- Imports sit at the top of the file.
- Small classes with one job, composition over inheritance, frozen dataclasses for settings.
- An error names the bad value and the valid ones. Nothing falls back silently.
- Library modules log; scripts print. Exception: the training code (`training/`, `model.py`) prints its
  progress, because the console reads those lines.

## Extending

[docs/extending.md](docs/extending.md) shows how to write each part outside the package. This section is about
adding one to it.

Built-in stages keep their random draws and their order forever. A new stage draws only when it is enabled,
and from `rng.spawn(1)[0]`, which leaves the parent stream as it was.

| To add | Do this |
|---|---|
| a PSF | Often nothing: `as_psf_model` takes a `PSF`, a path, a function, or a dict of these per band. Otherwise subclass `PSFModel` (`psf/model.py`): `sample(rng)` draws what all bands share, `kernel(band, sample)` returns a unit-sum PSF on the high-resolution grid. |
| a noise model | Subclass `NoiseModel` (`forward/noise.py`): `draw` makes the per-scene state, `apply` adds noise to one band, in electrons. |
| an artifact | Subclass `Artifact` (`forward/artifacts.py`): `draw` picks positions and strengths, `apply` paints them on the low-resolution image. `apply` may change the image it gets and must return it; the arrays of `context` are read-only. |
| a training setting | Add one field to its group in `training/settings.py`, with a default that changes nothing, a check and its `Facts`: the setting that turns it on, what `None` stands for, whether a network without a record of it was trained with another value (`absent`), and what differs from the usual (`recorded`, `kept`, `per_member`). Document it in the docstring of the group, whose sentence is also the help of the flag, and add a row to `docs/training.md`. The keyword of `Model.train`, the flag of `scripts/train_ensemble.py`, the `--member-spec` key, the key in `origin.json` and the rule for continued networks follow from the field. Then use the setting where it acts, usually through `TrainSettings` in `training/run_setup.py`. |

Each of these needs a test that fails without it. For a random stage, also test that the same seed gives the
same image, and that the golden tests still pass with the stage off.
