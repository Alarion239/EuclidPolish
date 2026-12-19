# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions will follow
[Semantic Versioning](https://semver.org/) from the first release; before 1.0 a minor version may change the
public API.

## [Unreleased]

### Added

- Build metadata: the package installs with `pip`, with a light core and the extras `tensorflow`,
  `simulate`, `calibrate`, `eval`, `web` and `all`.
- A lazy top-level namespace: `import euclid_polish as ep` gives the public names without importing
  TensorFlow or Matplotlib. A missing optional dependency says which extra to install.
- Type information is shipped (`py.typed`).
- Pytest markers `slow`, `tensorflow`, `web` and `data`.
- A CI job that builds the wheel and imports the light modules in a clean environment without TensorFlow.
- `CONTRIBUTING.md` and `CITATION.cff`.

### Changed

- `euclid_polish.training` resolves its names on first use, so its light modules import without TensorFlow.

### Fixed

- The lint step of CI, which stopped every run before the tests.
- Provenance no longer records the commit of another project whose repository contains the installed package.
