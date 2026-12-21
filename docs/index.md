# Documentation

## Use the library

Start with the [tutorial](tutorial.md): describe a camera, simulate it, train a small network and
super-resolve an image, in five minutes on a laptop. Then read these in order. Each is one or two pages.

1. [Concepts](concepts.md): units, pixel grids, bands, image shapes, knees, what a network returns.
2. [Inference](inference.md): load a model and super-resolve images.
3. [Forward model](forward_model.md): simulate what a telescope delivers; the Euclid stages one by one.
4. [Training](training.md): train a network, every setting, resuming, what a run folder holds.
5. [Extending](extending.md): your own PSF, noise, artifact, scenes, training data or instrument.
6. [Configuration](configuration.md): where this machine keeps its data, and the environment variables.

The [examples](../examples) are short scripts that run without any data file.

## Reproduce the Euclid models

These pages are about this group's own work, the lab ([its README](../euclid-polish-lab/README.md)). They
need the full checkout, large data files and a cluster.

- [Lab setup](lab_setup.md): environment, credentials, data folders, common commands, tests.
- [Data preparation](data_preparation.md): photometry, scenes, population priors, PSFs, noise levels, records.
- [Training the production model](production_training.md): the network, the loss, the guards, the command.
- [Evaluation](evaluation.md): metrics on synthetic and real sky, the model test battery, studies, figures.
- [Console and cluster](console.md): the web console, its pages, the FASRC pipeline steps, the queue.
- [Repository map](repository.md): what lives where in the library and the lab; provenance, the lab notebook,
  time travel.

## Background

- [Population model](population_model.md) and [empirical PHZ galaxy prior](phz_empirical_galaxy_prior.md)
- [Presentation figures](presentation_figures.md)
- [Decisions](decisions/README.md): measurements and experiments behind the values in the code
- [References](references.md)
- [Contributing](../CONTRIBUTING.md), [Changelog](../CHANGELOG.md)
