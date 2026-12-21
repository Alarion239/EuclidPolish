# Lab setup

How to run the full system: the console, the data generation, training on the cluster and the evaluation.
To use the library alone, `pip install` is enough ([README](../README.md#install)).

## Environment

```bash
conda env create -f environment.yml      # EuclidPolishEnv: Python 3.12, conda-forge; lenstronomy from pip
conda activate EuclidPolishEnv
pip install --no-deps -e . -e ./euclid-polish-lab   # optional: import both packages from any folder
```

Run scripts and the console **from the repository root**: the default paths are relative to the current folder.
Most scripts add the root to `sys.path` themselves. For the others, `measure_tng_radii.py` and
`validate_tng_radius_manifest.py` among them, install the package as above or set `PYTHONPATH=.`.

The browser part of the console is built into `euclid_polish_lab/web/static/dist/`, which is committed. Node is
only needed to change it.

## Credentials and local state

| What | Where |
|---|---|
| Euclid archive login | Console: System › Connections, for the session only. Scripts: `EUCLID_USER`, `EUCLID_PASSWORD`. Cluster jobs: `~/.euclid_credentials` on the cluster, written from System › Connections |
| IllustrisTNG API token | `TNG_API_KEY`, or the file `~/.tng_api_key` |
| Cluster connection settings | `~/.euclid_polish/fasrc.json`, edited in System › Connections |
| Saved run settings (System › Config) | `~/.euclid_polish/job_config.json` |
| Jobs, ledger, queue | `~/.euclid_polish/fasrc_jobs.db`, `fasrc_job_log.csv`, `fasrc_queue.json` |

The cluster (Harvard FASRC) accepts public keys only. Install your key once with
`ssh-copy-id <user>@<login host>`, where the login host is the one in System › Connections. If it asks for a
second factor, open the shared connection yourself on the socket that the console uses, then press Connect in
the console:

```bash
ssh -M -S /tmp/euclid-polish-fasrc.sock -f -N -o ControlPersist=8h <user>@<login host>
```

## Data folders

Large data is never in git. These folders are made at run time:

| Path | Contents |
|---|---|
| `data/` | Catalogs, cutouts, PSFs, population calibrations, TFRecords (`images/records_v2/`), evaluation cubes and figures (`vis/`), provenance (`_prov/`), cluster file cache (`_fasrc_cache/`) |
| `ckpt/` | `ensemble/member_NNN/` (every trained network) and `ensemble_registry.json`. `wdsr/` is the anchor of an old layout and need not exist |
| `tracking/` | The lab notebook: campaigns and frozen studies |
| `.timetravel/` | Sandboxes of old commits |

Two folders are part of the checkout, and programs write into them; their subfolders are made at run time:

| Path | Contents |
|---|---|
| `output/` | Figures, comparison plates and battery tables that scripts write |
| `logs/` | Logs of cluster jobs (`logs/jobs/`, `logs/pipeline/`), in the cluster's checkout |

The `EUCLID_POLISH_*` environment variables move these folders and set a few switches; they are listed in
[Configuration](configuration.md#environment-variables).

On the cluster, the code and the conda environment are on the lab's permanent storage, and data and
checkpoints on the scratch storage. The scratch storage deletes old files, so keep a second copy of PSFs and
calibrations.

## Common commands

```bash
# The console, the normal way to run everything: http://127.0.0.1:8765
KMP_DUPLICATE_LIB_OK=TRUE python scripts/serve.py
EUCLID_POLISH_DISABLE_AUTO_SSH=1 python scripts/serve.py      # without the cluster

# One sky position, or files, through a trained network
python scripts/infer_euclid_cutout.py --ra 267.4229 --dec 64.8873 --vis-pixels 1024 --out-dir out
python scripts/infer_euclid_cutout.py --model ckpt/ensemble/member_NNN \
    --files VIS=vis.fits Y_E=y.fits J_E=j.fits H_E=h.fits --out-dir out

# Provenance, lab notebook, sandboxes
python scripts/prov.py show <id>
python scripts/track.py status
python scripts/timetravel.py list
```

The commands to generate data, train and evaluate are on the [data](data_preparation.md#records),
[training](production_training.md#the-production-command) and [evaluation](evaluation.md) pages.
`python main.py` opens the interactive menu of the lab, in a terminal; the `euclid-polish-lab` command of the
installed lab does the same. The [lab's README](../euclid-polish-lab/README.md) lists its commands.

## Tests and CI

```bash
EUCLID_POLISH_DISABLE_AUTO_SSH=1 NUMBA_DISABLE_JIT=1 MPLBACKEND=Agg PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    python -m pytest -q
ruff check .

cd euclid_polish_lab/web/frontend
npm ci && npm run typecheck && npm run lint && npm test && npm run build
```

- The full suite has several thousand tests and needs TensorFlow. [Contributing](../CONTRIBUTING.md#tests)
  explains which to run.
- `tests/conftest.py` replaces the cluster connection with a stub, forbids writes under the real `data/` and
  gives every test its own output folders. Tests never contact the cluster.
- A few tests skip without local data.
- CI (`.github/workflows/quality.yml`) runs on every push and pull request: compilation, `ruff`, the full
  suite, focused tests without `conftest.py`, `pyright` at the pinned versions, the library's wheel alone in
  an environment without TensorFlow, both wheels together with the console started from them, and the
  frontend. [Contributing](../CONTRIBUTING.md#what-ci-checks) lists the jobs and the rules they enforce.
- CI fails if the committed `euclid_polish_lab/web/static/dist` differs from a fresh build, so rebuild and
  commit it with every change of the frontend.
- CI has no `data/` and takes the latest conda packages. Reproduce its failures in a clean checkout.
