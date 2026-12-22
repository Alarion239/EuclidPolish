# Contributing

**License.** The repository has no license yet; the owners must choose one. Until then the code may not be
redistributed or reused, so please open an issue before you start on a contribution.

This page is a map: where things live, where a new part goes, and what CI checks. The pages it links to have
the details.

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
python -m pytest tests/test_public_api.py tests/test_packaging.py tests/test_layering.py   # quick
python -m pytest tests/test_<module>.py          # what you changed
python -m pytest -m "not slow"                   # all but the training runs
python -m pytest                                 # everything: several thousand tests, slow
ruff check .
```

The suite needs the conda environment, TensorFlow included: many test modules import it. The markers select
tests within that environment: `slow` (more than a few seconds, such as a training run), `tensorflow`, `web`
(the console backend) and `data` (needs `data/` or `ckpt/`). Tests must pass in a clean checkout, which has
neither `data/` nor `ckpt/`. Set `EUCLID_POLISH_DISABLE_AUTO_SSH=1`: no test may contact the cluster or
another service.

`tests/test_examples.py` runs the examples and the Python blocks of the guides, follows their links, and
compares the tables of settings with the code. `tests/test_doc_links.py` checks the paths the guides name.
Run both after a change of the public interface or of a guide.

## Where things live

The **library**, `euclid_polish/`, is what `import euclid_polish` needs: the forward model, the scenes, the
network, training and inference, with the core dependencies and the extras `tensorflow`, `simulate` and
`plot`. The **lab**, `euclid_polish_lab/`, is this group's research code: the console, the menu, the archive
and catalog clients, PSF extraction, population calibration, evaluation, studies, the lab notebook and the
cluster tools. Code that only the lab, the console or a script uses goes to the lab. The library never
imports the lab.

```
euclid_polish/          the library (the distribution euclid-polish, built from the root)
euclid_polish_lab/      the lab, with the same layout
euclid-polish-lab/      the lab's pyproject.toml, its README and a link to euclid_polish_lab/
scripts/                command-line programs; the packages never import them
tests/                  tests; tests/golden/ and tests/fixtures/ hold the references
docs/                   the guides; docs/decisions/ holds the measurements behind the numbers
examples/               short scripts without data files
services/cutout/        the public cutout server and viewer
paper/, paper_figures/, poster/
```

[docs/repository.md](docs/repository.md) says what each folder of the two packages holds.

| To add | Put it in |
|---|---|
| a PSF, a noise model, an artifact | `euclid_polish/psf/model.py`, `euclid_polish/forward/noise.py`, `euclid_polish/forward/artifacts.py` ([Extending](#extending)) |
| a stage of the Euclid forward model | a module of `euclid_polish/sky/observation/`, called from `ObservationSimulator` |
| a kind of scene, or a prior of the scenes | `euclid_polish/sky/generation/`; a fitted population model in `euclid_polish/sky/generation/priors/`, its fit in `euclid_polish_lab/population/` |
| an instrument | an `Instrument` made of `Band`s in your own code; a built-in one next to `EUCLID` in `euclid_polish/instrument.py` |
| a setting | [Settings](#settings) |
| a console page | a route module in `euclid_polish_lab/web/routes/`, listed in `MODULES` of its `__init__.py`; a row per endpoint in `euclid_polish_lab/web/API.md`; its address in `euclid_polish_lab/web/spa_routes.json`; a workspace in `euclid_polish_lab/web/frontend/src/workspaces/`; then rebuild and commit `euclid_polish_lab/web/static/dist/` ([console](docs/console.md#change-the-frontend)) |
| a job for the cluster | a step in `euclid_polish_lab/web/steps/`, which runs a script |
| a command-line program | `scripts/<name>.py`. It may import both packages; they never import it |

## Layers

A module imports only from its own layer or a lower one. A unit is the second part of a module's name, so
`euclid_polish.training.api` and `euclid_polish_lab.training.members` are both in `training`, and the layers
hold for the units of both packages. This table is `LAYERS` in `tests/test_layering.py`, and
`tests/test_doc_links.py` keeps the two equal.

| Layer | Units | Only in the lab |
|---|---|---|
| 0 | `_lazy`, `_moved`, `_psf_wing_names`, `_training_defaults`, `settings`, `config`, `instrument`, `photometry`, `io`, `provenance`, `observability` | |
| 1 | `image`, `psf` | |
| 2 | `sky`, `population`, `tng`, `catalog`, `visualization`, `noise_assessment` | `population`, `catalog`, `noise_assessment` |
| 3 | `forward` | |
| 4 | `training`, `inference`, `model`, `tracking` | `tracking` |
| 5 | `eval`, `studies`, `ensemble`, `ensemble_registry` | all |
| 6 | `__main__`, `cli`, `web` | `web` |

The other rules of `tests/test_layering.py`: the library never imports the lab, no module of the two packages
outside the console, `euclid_polish_lab.web`, imports it (`scripts/serve.py` starts it), the packages never
import `scripts`, and no module of the packages or of `scripts/` imports an old path of a moved module; only
the tests of the aliases use old paths. A package `__init__` exports names lazily through
`euclid_polish._lazy.attach`; list a new name in its table and in the `TYPE_CHECKING` block.

## Settings

There are four kinds of setting, and each has one home.

- **A science default** of the forward model or the scenes, such as a noise level or a prior's range, is a
  field or a keyword next to the code that uses it. Its value never changes silently: pixels depend on it. If
  `Config` keeps a copy of it for the lab, `tests/test_config_homes.py` has a row that keeps the two equal.
- **A training setting** is a field of a group in `euclid_polish/training/settings.py`, made with `_setting` or
  `_choice`; see the row in [Extending](#extending). Its row in the table of
  [docs/training.md](docs/training.md#all-settings) is checked against the code. A program reads its default
  with `setting_default("<name>")`. The defaults of the depth, the observation (`psf_warp_prob`,
  `psf_warp_alpha_max`, `psf_warp_sigma`, `saturation_mask_prob`, `blank_pixels`, `nisp_artefacts`), the target
  PSF (`target_psf_fwhm_arcsec`), the scene augmentations (galaxy blur, flux scale, smooth light), the schedule
  (all but `milestones`), `steps_per_call` and `device_prefetch`, 30 in all, are constants in
  `euclid_polish/_training_defaults.py` under the setting's name in upper case: the field reads
  `defaults.<NAME>`, and `Config` computes its name from the same constant. The five observation defaults that
  generation uses too are read there by `RECIPES["training"]` of `euclid_polish/forward/recipes.py`, and the
  target PSF by `TARGET_PSF_FWHM_ARCSEC` of `euclid_polish/training/target_blur.py`. Change such a value there
  only. `tests/test_config_homes.py` checks that it is written once and that only these read the `Config`
  name: `scripts/run_pipeline.py` (its four flag defaults) and, for `TARGET_PSF_FWHM_ARCSEC`, the lab's menu,
  console helpers and evaluations, so that a write to it reaches them.
- **A setting of the whole run** of `scripts/train_ensemble.py`, which every member shares, is made with
  `_run_wide(default, check, absent=<literal>)`. `absent` is what continuing a member whose `origin.json`
  lacks the setting uses. Add the setting to the `absent` table of
  [docs/training.md](docs/training.md#settings-of-the-whole-run) and to `OLD_RUN_WIDE` in
  `tests/test_continue_old_members.py`. If its default is in `euclid_polish/_training_defaults.py`, change it
  there, as for a training setting. `absent` stays a literal of its own, because it records what continuing an
  old member used.
- **A machine setting** (a folder, a switch of this machine) is a field of `Settings` and a `Variable` in
  `VARIABLES`, both in `euclid_polish/settings.py`; a data path is also a row of `DATA_PATHS`. Add its row to
  the tables of [docs/configuration.md](docs/configuration.md); a test builds the tables from the code and
  compares.

## Moving a module

1. Move it in a commit of its own: `git mv` and the edits of import paths, nothing else. Rewrites go in
   separate commits.
2. Add a row to `MOVED_MODULES` in `euclid_polish/_moved.py` (old prefix, new prefix), or to `MOVED_NAMES`
   for a name that a package exported. If the new home is in another distribution, `DISTRIBUTIONS` names it.
   `import euclid_polish` installs the finder that answers old paths, and `import euclid_polish_lab` does
   not. For the first move of a module inside the lab, make `euclid_polish_lab/__init__.py` call
   `euclid_polish._moved.install()`, and test the old path in a fresh process that imports only the lab.
3. For a moved name, the old package answers through a hidden `__getattr__`, so that pyright still flags an
   unknown name:

   ```python
   from typing import TYPE_CHECKING

   from euclid_polish._moved import moved_attribute

   if not TYPE_CHECKING:
       def __getattr__(name: str) -> object:
           return moved_attribute(__name__, name)
   ```

4. Switch every user in the repository to the new path; `tests/test_layering.py` fails on an old one.
   `tests/test_moved.py` checks the tables.
5. Add a line to the Upgrading section of `CHANGELOG.md`.

## What CI checks

`.github/workflows/quality.yml` runs on every push and pull request.

| Job | What it checks |
|---|---|
| `focused-quality` | `compileall`, `ruff check .`, the full test suite, and a few tests without `conftest.py` |
| `types` | `pyright` with the versions of `.github/type-check-requirements.txt`: no errors in `euclid_polish/`, `euclid_polish_lab/` and `scripts/` |
| `wheel` | The library's wheel installs alone, on Python 3.12 and 3.13, without TensorFlow and without the lab, and its public names load or name the extra they need |
| `lab-wheel` | Both wheels install together, outside the checkout: the console's app serves its first page, and the `euclid-polish-lab` command is installed (the menu itself is not started) |
| `frontend` | The console's frontend type-checks, lints, passes its tests and builds to exactly the committed `euclid_polish_lab/web/static/dist/` |

Tests that hold the structure:

- `tests/test_structure.py`: no function over 150 lines, its docstring included, and no file over 1000 lines,
  in `euclid_polish/`, `euclid_polish_lab/` and `scripts/`. Aim for functions under 80 lines.
- `tests/test_layering.py`: the [layers](#layers).
- `tests/test_packaging.py`: each wheel holds its own packages and data files, every import is a declared
  dependency, and the two versions agree.
- `tests/test_moved.py`: old import paths give the moved modules.

**Guards.** These tests pin what must never change by accident: the same seed gives the same pixels, weights
and final random state, and old checkpoints, runs, script flags and import paths keep working.

- every golden test of `tests/golden/`, among them the pixels of seeded scenes and observations;
- `tests/test_train_weights_golden.py`: the weights after a few training steps;
- `tests/test_old_runs_golden.py`: old members load and continue as before;
- `tests/test_script_imports.py` with `tests/fixtures/script_imports.json`: the names that scripts outside
  the repository import;
- `tests/config_snapshot.json`: every name and value of `Config`.

Their reference files are never regenerated or edited to make a test pass. If one fails, the change is wrong
until the owners decide otherwise. An intended change adds a new golden in a commit of its own, with the
reason in its message. One edit is allowed: a golden that holds the text of an `origin.json` or of a job
script that the console writes gains a newly recorded key or flag in the commit that records it, and every
value it held stays.

Type checking: `pyproject.toml` names no interpreter, because it differs per machine. Pass yours, as in
`pyright --pythonpath "$(which python)"`, or keep a local, git-ignored `pyrightconfig.json` that extends
`pyproject.toml`. With other versions of the dependencies than CI's, pyright can report more. Silence one
error only for a wrong or missing stub of a dependency, with the rule and the reason on the line:
`# pyright: ignore[reportMissingImports]  (optional)`. Never use a bare `# type: ignore`.

## Bugs

Write a test that fails, then fix the bug in a commit of its own. If the fix would change scientific numbers
(pixels, weights, scores, fitted values or catalogs), do not fix it: open an issue that shows the test, and
the owners decide.

## Style

- Plain, short sentences. American spelling. Lines up to 110 characters.
- Public names have type annotations and a numpydoc docstring, with the array shape and the unit in the type
  line. Constructor parameters are documented on the class.
- A comment gives a reason or a constraint, in the present tense, with the source of a number. History
  (dates, member numbers, job ids, commits) goes to `CHANGELOG.md` or `docs/decisions/`.
- Images are `(H, W, C)` float32 in electrons over the exposure stack. Names carry other units: `_arcsec`,
  `_e`. Astropy quantities are accepted at the edges and converted once.
- Imports sit at the top of the file. An import inside a function is only for keeping TensorFlow or another
  heavy package lazy.
- Small classes with one job, composition over inheritance, frozen dataclasses for settings.
- An error names the bad value and the valid ones. Nothing falls back silently.
- Library modules log; scripts print. Exception: the training code (`euclid_polish/training/`,
  `euclid_polish/model.py`) prints its progress, because the console reads those lines.
- A commit message is one plain sentence that says what is better after the commit, and why if that is not
  clear. A move and a rewrite are separate commits.

## Extending

[docs/extending.md](docs/extending.md) shows how to write each part outside the package. This section is about
adding one to it.

Built-in stages keep their random draws and their order forever. A new stage draws only when it is enabled,
and from `rng.spawn(1)[0]`, which leaves the parent stream as it was.

| To add | Do this |
|---|---|
| a PSF | Often nothing: `as_psf_model` takes a `PSF`, a path, a function, or a dict of these per band. Otherwise subclass `PSFModel` (`euclid_polish/psf/model.py`): `sample(rng)` draws what all bands share, `kernel(band, sample)` returns a unit-sum PSF on the high-resolution grid. |
| a noise model | Subclass `NoiseModel` (`euclid_polish/forward/noise.py`): `draw` makes the per-scene state, `apply` adds noise to one band, in electrons. |
| an artifact | Subclass `Artifact` (`euclid_polish/forward/artifacts.py`): `draw` picks positions and strengths, `apply` paints them on the low-resolution image. `apply` may change the image it gets and must return it; the arrays of `context` are read-only. |
| a training setting | Add one field to its group in `euclid_polish/training/settings.py`, with a default that changes nothing, a check and its `Facts`: the setting that turns it on, what `None` stands for, whether a network without a record of it was trained with another value (`absent`), and what differs from the usual (`recorded`, `kept`, `per_member`). Document it in the docstring of the group, whose sentence is also the help of the flag, and add a row to `docs/training.md`. The keyword of `Model.train`, the flag of `scripts/train_ensemble.py`, the `--member-spec` key, the key in `origin.json` and the rule for continued networks follow from the field. Then use the setting where it acts, usually through `TrainSettings` in `euclid_polish/training/run_setup.py`. |

Each of these needs a test that fails without it. For a random stage, also test that the same seed gives the
same image, and that the golden tests still pass with the stage off.
