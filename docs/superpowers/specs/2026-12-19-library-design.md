# EuclidPolish as a library: design

Date: 2026-12-19. Branch: `library-design`.

## Goal

An astronomer who has never seen this repository can

1. super-resolve FITS files or arrays in three lines;
2. simulate observations with their own PSF, noise, artifacts or instrument;
3. train a network on their own scenes or pairs, with any of those swapped;

and the lab can keep running its console, FASRC jobs, checkpoints and records without noticing.

## What must not change

| Contract | Guard |
|---|---|
| Every existing checkpoint and TFRecord loads | fixtures for each output contract; local members checked by hand |
| The production recipe gives the same numbers for the same seed | golden hashes of pixels **and** final RNG state (`tests/test_forward_golden.py`) |
| `python scripts/X.py ...` keeps its flags, `--member-spec` keys, log lines and `origin.json` keys | existing tests, plus golden argv → spec → origin comparisons |
| Console routes and caches | existing tests |
| `Config.X` names and values | snapshot test |

Rules that follow from this:

- A stage draws random numbers only when it is enabled.
- Built-in stages keep their draw order forever. Anything new draws from `rng.spawn(1)[0]`, which does
  not advance the parent.
- Field names of `ObservationSimulatorConfig` and `SkySimulatorConfig` are a disk format (provenance).
- Attribute names of `tf.train.Checkpoint` objects are a disk format.

## Approach

Three approaches were weighed:

- **Rewrite** around new abstractions. Cleanest on paper; throws away validated physics. Rejected.
- **Thin facade only.** Cheap, but leaves PSF, noise and data sealed inside `Model.train`. Not enough.
- **A composable public layer, with the existing engine opened at its seams.** Chosen. New modules hold the
  public types; the engine gains a few injection points; old entry points delegate.

The flat layout stays: FASRC runs the checkout in place, and several modules find the repository root from
`__file__`. No mass reformat, no Keras 3 port, no plugin entry points, no configuration framework.

## Public API

```python
import euclid_polish as ep      # lazy: does not import TensorFlow
```

| Name | Module | What it is |
|---|---|---|
| `load_model`, `SuperResolver` | `inference/` | trained model: image in, image out |
| `ModelSpec` | `inference/spec.py` | what a trained model expects and returns |
| `Image`, `read_euclid_cutouts` | `image/` | `(H, W, C)` electrons, named bands, pixel scale, WCS |
| `Band`, `Instrument`, `EUCLID` | `instrument.py` | bands and grids |
| `PSF`, `PSFSet`, `PSFModel` | `psf/` | one kernel, an ensemble, a per-band model that can be sampled |
| `ForwardModel`, `EuclidForwardModel`, `Observation` | `forward/` | clean scene → observation |
| `noise`, `artifacts` | `forward/` | swappable parts |
| `SersicScenes` | `sky/generation/sersic_scenes.py` | demo scenes that need no data files |
| `TrainingRecipe`, `train` | `training/` | all training settings; one call that trains |
| `ArrayPairs`, `RecordPairs`, `SimulatedPairs` | `training/data.py` | where examples come from |

### Units and shapes (everywhere)

Images are `(H, W, C)` float32 in electrons summed over the exposure stack, bands in the instrument's
order. Low resolution is 0.10″/pixel, high resolution 0.05″/pixel for Euclid. Astropy `Quantity`,
`CCDData` and `WCS` are accepted at the edges and converted once.

### Inference

```python
model = ep.load_model("path/to/model")                # TF checkpoint folder or exported folder
sr = model(ep.read_euclid_cutouts({"VIS": "vis.fits", "Y_E": "y.fits", "J_E": "j.fits", "H_E": "h.fits"}))
sr.save_fits("sr.fits")
```

```python
class SuperResolver:
    spec: ModelSpec
    @classmethod
    def from_pretrained(cls, path) -> SuperResolver        # raises FileNotFoundError; never random weights
    def __call__(self, image, *, tile="auto", tta=None)    # Image -> Image, ndarray -> ndarray
    def save_pretrained(self, path) -> Path                # polish.json + weights.npz
```

`load_model(name_or_path)` takes a folder, a member name, or `"production"` (the lab registry). It never
writes to disk. Bands are matched by name, the pixel scale is checked, the WCS is scaled. Non-finite input
becomes 0 (= no data). Tiles carry a margin of `num_res_blocks + 2` pixels, the reach of the network, so a
tiled result equals the untiled one.

`ModelSpec` is a frozen dataclass stored as `polish.json`. For older checkpoints it is recovered from
tensor shapes and `origin.json`.

### Instrument and PSF

```python
@dataclass(frozen=True)
class Instrument:
    name: str
    bands: tuple[Band, ...]
    lr_scale_arcsec: float
    hr_scale_arcsec: float
    # .band_names, .rebin (integer or ValueError), .index(name), [name]

class PSFModel(ABC):
    @abstractmethod
    def sample(self, rng) -> Any: ...                       # one draw shared by all bands
    @abstractmethod
    def kernel(self, band: str, sample) -> PSF: ...         # on the HR grid, unit sum
```

`EnsemblePSF` (clusters, roll, elastic warp) is today's behavior; `CallablePSF` wraps a function.
`as_psf_model(x, instrument)` accepts a `PSF`, `PSFSet`, path, callable, `PSFModel`, or a dict of these per
band. A missing or unknown band is an error; a Gaussian has to be asked for (`PSF.gaussian`).

### Forward model

```python
forward = ep.ForwardModel(
    psf={"VIS": ep.PSF.from_fits("my_psf.fits"), ...},
    noise=ep.noise.GaussianNoise(sigma_e=30.0),
    artifacts=[ep.artifacts.CosmicRays(rate=1e-4)],
    instrument=ep.EUCLID,
)
observation = forward.observe(scene, rng=42)     # .lr, .truth
```

Order: draw the PSF → convolve → sum-rebin → noise → artifacts (in list order).

```python
class ObservationModel(ABC):          # what training needs
    instrument: Instrument
    @abstractmethod
    def observe(self, scene: Image, *, stars=None, rng=None) -> Observation: ...

class NoiseModel(ABC):
    def draw(self, shape, instrument, rng): return None      # per-scene state, e.g. depth
    @abstractmethod
    def apply(self, signal_e, band: Band, state, rng) -> np.ndarray: ...

class Artifact(ABC):
    prob: float = 1.0
    @abstractmethod
    def draw(self, context: SceneContext, rng): ...
    @abstractmethod
    def apply(self, lr, drawn) -> np.ndarray: ...
```

`EuclidForwardModel(psf=None, *, recipe="training", noise=None, extra_artifacts=(), **overrides)` is the
calibrated Euclid model. It delegates to `ObservationSimulator`, whose physics and draw order are
untouched; a custom `noise` replaces the mosaic noise, and extra artifacts run last on a spawned stream.
Named recipes (`"training"`, `"legacy"`, `"clean"`) replace the subsets each caller used to retype.

### Training

```python
data = ep.SimulatedPairs(scenes, forward, validation=8, crops_per_scene=8, hr_crop=256)
model = ep.train(data, "runs/mine", recipe=ep.TrainingRecipe.small(steps=2_000))
```

`TrainingRecipe` is a frozen dataclass with one field per setting, grouped as `network`, `loss`,
`penalties`, `observation`, `scene`, `schedule` and `execution`. It validates itself, converts to and from
`MemberTrainSpec`, `origin.json` and plain dicts, and offers `production()` and `small()`.
`Model.train(recipe=..., data=...)` accepts it; the old keywords stay. Every training run writes
`origin.json` and `polish.json`, so any trained folder reloads.

`TrainingData` is a small protocol (`train_dataset`, `validation_dataset`) with three implementations.

### Command line

`euclid-polish upsample | simulate | train | info | export`, each a thin wrapper over the functions above.
`python main.py` and `scripts/*.py` stay.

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

A module imports only from its own layer or above it in this list. `tests/test_layering.py` scans every
import; today's violations sit in an allow-list that can only shrink. The package never imports `scripts`.

## Style

- numpydoc docstrings on public names: shape and unit in the type line, parameters on the class.
- A comment states a constraint or a reason, in the present tense, with a source for numbers. Dates, member
  numbers, job ids and commit hashes go to `docs/decisions/` or the changelog.
- Library modules log; scripts print. The log handler used by jobs prints the bare message, so the console's
  log parser sees the same lines.
- Optional dependencies fail when used, with the extra to install in the message.

## Bugs fixed on the way

1. LR baseline PSNR compares images that differ by 4 in flux per pixel (`eval/synthetic_runner.py`).
2. Ensemble disagreement maps survive next to a newer single-model SR (`eval/catalog_runner.py`).
3. Band cutouts are reused without checking position or size.
4. Angular separation is wrong across RA 0.
5. A failed archive query marks every star as failed.
6. A FITS stamp with eight or more parents cannot be read back.
7. `Image.from_fits` mislabels files it did not write; `FitsWCS` loses the PC matrix.
8. `upsample` ignores band order, scale and WCS.
9. Resampling a PSF shifts it by half a pixel (production PSFs are already on the grid).
10. Unknown or missing PSF bands silently become Gaussians.
11. `OnTheFlyForward(scale != 2)` misaligns LR and HR; non-integer rebinning mislabels the pixel scale.
12. The default `run_pipeline.py` population crashes on its first galaxy.
13. A model trained by `Model.train` alone does not reload with its knees.
14. A diverged run reports success.

## Not decided here (needs the owner)

- **License.** The repository is public without one, so nobody may legally reuse it. Co-authors decide.
- Publishing weights (Zenodo) and the package (PyPI), and tagging a release.
- Whether continuing a member should inherit its recorded data path (today it does not; it now says so).

## Deferred

Splitting `Trainer.train` and `sky_simulator.py`, moving `ensemble_viz` and `real_tiles` out of `web/`, and
N-band training on the calibrated Euclid path. Each is larger than a step and none blocks the API above.
