# Package split, configuration and license — design

Date: 2026-12-20. Status: approved by the owner on 2026-12-20; the license waits for the agreement of the author of polish-pub.

## Goal

A researcher installs a small, clean library (`euclid-polish`) to simulate Euclid observations, train POLISH or
EuclidPOLISH, and super-resolve images. The lab keeps its console, cluster, tracking, studies and calibration tools
in a second package (`euclid-polish-lab`) that depends on the library. Configuration becomes explicit and typed.
Nothing about the science changes: the same seed gives bit-identical pixels and weights, and old checkpoints,
origin.json files, script paths and flags, console addresses and the import paths of the lab's scripts keep
working.

## What the map found (2026-12-20)

- 650 modules, 123k lines. The library closure (public API + forward, training, inference, model, `cli.app`) is
  183 modules, 41k lines. The other 82k lines are lab code: `web`, `eval`, `studies`, `ensemble`,
  `ensemble_registry`, `tracking`, `noise_assessment`, `catalog`, the CLI menu, and 23k lines of lab modules
  inside library units (population calibration, `io.fasrc_*`, `observability.job_log`/`resource_advisor`, PSF
  extraction, Q1 field lists, TNG atlas tools, population plots).
- At unit level only `cli` (menu, inference_ops) and `population.archive -> catalog` cross from library to lab.
- `Config`: 221 names, read 936 times in the package, 212 in scripts, 809 in tests. Only one script assigns to
  it. 106 defaults are bound at import (`psf_dir=Config.EUCLID_PSF_DIR`, ...), so patching `DATA_DIR` moves none
  of the 26 derived paths. Tests monkeypatch it 217 times.
- Nothing installs the package: FASRC jobs and lab scripts import `euclid_polish` from the repository root.
- Nothing on disk stores module paths (checkpoints, origin.json, sidecars).
- Licensing: the repository began as `liamconnor/polish-pub` (no license); its WDSR came from
  `krasserm/super-resolution` (Apache-2.0). The console bundle ships Aladin Lite (GPL-3.0).
  `services/cutout/static/m291.onnx` (weights of member 291) is already public in git.

## Design

### 1. Two distributions, one repository

```
euclid_polish/          the library (wheel: euclid-polish)
euclid_polish_lab/      the lab (wheel: euclid-polish-lab, depends on euclid-polish == same version)
scripts/                unchanged paths and flags
```

- Both packages stay at the repository root, so `PYTHONPATH=$(pwd)` keeps working on FASRC and in every lab
  script. No `src/` layout.
- `euclid_polish_lab` holds: `web` (with the built frontend), `eval`, `studies`, `ensemble`, `ensemble_registry`,
  `tracking`, `noise_assessment`, `catalog`, the CLI menu (`euclid-polish-lab` command), population calibration,
  `io.fasrc_*`, `observability.job_log` and `resource_advisor`, PSF extraction, Q1 field lists, TNG atlas tools
  and the population plots.
- The library keeps the 5 population prior modules (moved to `euclid_polish.sky.generation.priors`, which also
  removes the sky<->population cycle) and a library-safe provenance store.
- Old import paths keep working through one small, tested alias module, `euclid_polish/_moved.py`: a
  `sys.meta_path` finder with an explicit table of moved prefixes (`euclid_polish.web` ->
  `euclid_polish_lab.web`, ...). The alias returns the same module object, so monkeypatching and private names
  behave as before. It warns once per name (DeprecationWarning). It is excluded from neither wheel: without the
  lab installed it raises `ModuleNotFoundError` naming `pip install euclid-polish-lab`.
- `python -m euclid_polish.web` and `scripts/serve.py` keep starting the console; timetravel tries the new entry
  point first, then the old one, so old commits still boot.
- `tests/test_layering.py` gains a LIBRARY/LAB rule: no library module imports the lab (empty allow-list).
- Library extras: base numpy, scipy, astropy, numba; `[tensorflow]` (tf, tf-keras, tfp, tqdm); `[simulate]`
  (opencv, lenstronomy, requests); `[plot]` (matplotlib). The lab carries flask, questionary, astroquery,
  photutils, sklearn, pandas, pyvo, psutil, pillow, skimage. The library wheel drops from 5.3 MB to ~1.6 MB.

### 2. Configuration in two layers

Following Astropy, scikit-learn and the Scientific Python guide:

- **Science settings** (anything that changes pixels or weights) are frozen, typed dataclasses passed as
  arguments and saved with each run: the existing training groups (`training/settings.py`), plus
  `ObservationSettings`, `SceneSettings`, artifact, lens and TNG prior settings, and PSF-extraction settings, each
  next to its consumer. Each default is written once, as a literal in its dataclass; every other place derives
  from it (today the live-training observation defaults are copied in 4 places). `EUCLID` (`instrument.py`)
  absorbs the 37 instrument names.
- **Machine settings** (data roots, cache, cluster host, console port, release) live in one `Settings` object in
  `euclid_polish/settings.py`: `get_settings()`, `settings_context(**overrides)` and one documented order —
  explicit argument > `EUCLID_POLISH_*` variable > default. Derived paths are computed from their root at call
  time, so changing `data_dir` moves all of them. Every `EUCLID_POLISH_*` variable is declared in that module, and
  a test keeps the docs table in sync.
- Defaults bound at import (`psf_dir=Config.EUCLID_PSF_DIR`, ...) become `None`, resolved at call time.
- `euclid_polish.config.Config` stays as a compatibility facade with all 221 names and values
  (`tests/config_snapshot.json` stays unchanged except for the deliberate default change). Its attributes read and
  write through to the new objects, so `monkeypatch.setattr(Config, ...)` and the nested groups keep working; new
  code does not use it. `ep.Config` warns.
- New runs record every run-wide setting (learning-rate schedule, evaluation, milestones, plateau guard) in
  origin.json, with `absent=` literals for old members, so continuing an old member never depends on today's
  code defaults. The console writes every setting into the job script instead of leaving out those equal to the
  default.

### 3. License

- `LICENSE`: BSD-3-Clause, "Copyright (c) 2026, EuclidPOLISH Developers", for both packages.
- `licenses/APACHE-2.0.txt` and a `NOTICE` for the WDSR network adapted from `krasserm/super-resolution`; the WDSR
  modules carry `SPDX-License-Identifier: Apache-2.0` and a "modified" note. Library metadata:
  `license = "BSD-3-Clause AND Apache-2.0"`, `license-files = ["LICENSE", "NOTICE", "licenses/*"]`.
- The lab's console bundle includes Aladin Lite (GPL-3.0): either declare it in the lab's license expression with
  its text, or load Aladin Lite from its CDN at run time and drop it from the bundle (recommended).
- Code from `polish-pub` (no license) needs its author's agreement before the BSD license is published.
- Weights: not in either wheel; later on Zenodo with their own license (CC-BY-4.0 is common), fetched on demand.

### 4. Order of work (each step: reviewer, all tests on Mac and Linux, then main)

1. Defaults = latest runs (1,000,000 steps, batch 4), re-recording the 21 affected goldens on purpose.
2. License files (local until the owner confirms the `polish-pub` question).
3. Guards first: weight-level "TF op-order" golden, golden tests that load member_257/279 origin.json and an old
   provenance sidecar, the user-script import check, and the LIBRARY/LAB layering rule.
4. Settings layer and `Config` facade (no file moves).
5. Science-setting dataclasses own their defaults; import-bound defaults become call-time.
6. Record run-wide settings; console renders every setting.
7. Untangle mixed units (priors, cli, observability, io, psf extraction).
8. Move lab code to `euclid_polish_lab` with the alias module; packaging, extras, CI for both wheels.
9. Docs: README for each package, a 5-minute tutorial, CONTRIBUTING map of where things live.
