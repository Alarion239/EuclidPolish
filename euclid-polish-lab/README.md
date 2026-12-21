# EuclidPolish lab

The lab is this group's research code on top of the [EuclidPolish library](../README.md). It holds what the
group uses to make and judge its Euclid networks:

- the web console, which shows data, models and results and submits jobs to the cluster;
- the interactive menu;
- clients of the Euclid archive: catalogs, cutouts, fields of real sky;
- extraction of measured PSFs from archive stars;
- the fits of the galaxy and star populations that the scenes draw from;
- the evaluation: metrics on synthetic and real sky, the model test battery, studies, JWST comparisons;
- the lab notebook, provenance commands and the cluster tools.

The package is `euclid_polish_lab`, and the distribution is `euclid-polish-lab`. It has the same version as
the library and needs the library with all its extras, TensorFlow among them. The library never imports the lab.

## Install

There is no release on an index. From the root of a clone of the repository:

```bash
pip install . ./euclid-polish-lab
```

The first folder is the library and the second is the lab. Name both, so that pip takes the library from the
clone and does not look for `euclid-polish` on an index. Python 3.12 or newer. To work on the code, use the
conda environment instead ([lab setup](../docs/lab_setup.md)).

## Run

```bash
python -m euclid_polish_lab.web                                     # the console: http://127.0.0.1:8765
python -m euclid_polish_lab.web --port 9777 --debug                 # another port
EUCLID_POLISH_DISABLE_AUTO_SSH=1 python -m euclid_polish_lab.web    # without the cluster
```

The console prints its address when it is ready; open it in a browser. The first start on a machine takes
about half a minute, because Matplotlib builds its font cache; later starts take a few seconds. It listens only
on this machine. Stop it with Ctrl-C. Without the cluster, the console's cluster status says that auto-connect
is disabled by `EUCLID_POLISH_DISABLE_AUTO_SSH` and calls this test mode. Its data folders (`data/`, `ckpt/`, `tracking/`) are relative to the current folder unless the
`EUCLID_POLISH_*` variables of [Configuration](../docs/configuration.md#environment-variables) move them.
From a checkout, `python scripts/serve.py` starts the same console.

`euclid-polish-lab` opens the interactive menu, the same as `python main.py` in a checkout. It asks its
questions in the terminal, so it needs one and takes no arguments; choose Exit to leave it.

The scripts of `scripts/` are command-line programs of the lab for data, training and evaluation. They run from
the root of a checkout.

## What needs the network

The console works offline, with these exceptions:

| What | Needs |
|---|---|
| The map of Sky › Atlas | Aladin Lite from `cdn.jsdelivr.net`, and the survey images from their servers. The rest of the page works offline |
| Archive downloads: catalogs, cutouts, fields | The Euclid archive, with a login |
| The TNG50-SKIRT atlas and its properties | The IllustrisTNG API, with a key |
| Jobs on the cluster | An SSH connection to the cluster |

[Lab setup](../docs/lab_setup.md#credentials-and-local-state) says where each login and key is kept.

## Old import paths

Code outside the repository may import the lab's modules under the library's name: `euclid_polish.web`,
`euclid_polish.eval` and so on. While the lab is installed, these paths give the same module objects as
`euclid_polish_lab.web` and `euclid_polish_lab.eval`, with a `DeprecationWarning`. Without the lab they raise
an error that says what to install. `euclid_polish/_moved.py` holds the table of these paths.

## More

- [Console and cluster](../docs/console.md): the pages, the pipeline steps, the queue.
- [Lab setup](../docs/lab_setup.md): environment, credentials, data folders, tests.
- [Data preparation](../docs/data_preparation.md), [training the production model](../docs/production_training.md)
  and [evaluation](../docs/evaluation.md).
- [Repository map](../docs/repository.md): what lives where in the library and the lab.

**The repository has no license yet.** Until the owners choose one, all rights are reserved: you may read the
code, but not redistribute or reuse it without permission.
