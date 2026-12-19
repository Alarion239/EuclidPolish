"""An ensemble of WDSR models trained on the same data with different seeds.

Each member is an ordinary :class:`~euclid_polish.model.Model` checkpoint living
in ``<base_dir>/member_NN/``, trained on the *same* train/validate data but with
a different RNG seed (different weight init + data-shuffle order → genuinely
different solutions). Every member's seed is recorded on its
``Process.training`` provenance, so the ensemble's diversity is traceable.

Why an ensemble — hallucination cross-check
-------------------------------------------
Super-resolution is ill-posed: many high-res images are consistent with one LR
image, so a single model must *invent* detail below the LR resolution. The
**ensemble mean** is the prediction; the **per-pixel spread across members** is
the epistemic disagreement:

* where members agree (low spread) the SR is constrained by the LR data and is
  trustworthy;
* where members disagree (high spread) each invented something different — that
  is a hallucination, not a measurement.

So the disagreement map localises which SR structure to believe, and aggregate
disagreement quantifies how much a run is hallucinating.
"""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from euclid_polish import ensemble_registry
from euclid_polish.config import Config
from euclid_polish.ensemble_registry import (  # re-exports
    default_ensemble_dir,
    member_is_starless,
)
from euclid_polish.eval.subsets import eval_subset
from euclid_polish.image import Image, ImageSet, Role
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.model import Model, _checkpoint_exists
from euclid_polish.training.inference import checkpoint_step
from euclid_polish.training.members import MemberTrainSpec
from euclid_polish.training.models.output_knee import learned_knee_bounds
from euclid_polish.training.origin import write_origin
from euclid_polish.training.recipe import (
    LEARNED_KNEE_BOUNDS_E,
    ExecutionSettings,
    NetworkSettings,
    TrainingRecipe,
)
from euclid_polish.training.target_blur import (
    blur_target_array,
    validate_target_fwhm_arcsec,
)

#: Per-member checkpoint sub-directory name, e.g. ``member_03``.
MEMBER_DIR_FMT = "member_{:02d}"
_MEMBER_GLOB = "member_*"


def member_dir(base_dir: str, i: int) -> str:
    """Checkpoint directory for ensemble member ``i`` under ``base_dir``."""
    return os.path.join(base_dir, MEMBER_DIR_FMT.format(int(i)))


def member_fingerprint(mdir: str) -> str | None:
    """Cheap identity of a member's PSNR-best checkpoint (no TF, no loading).

    ``<ckpt-name>:<bytes>:<index-mtime>`` of the manifest's current checkpoint.
    Any further training saves a new ``ckpt-N`` (new name); a re-pull of
    identical files keeps name/size/mtime (rsync preserves times), so the
    fingerprint changes iff the served weights change. ``None`` when the member
    has no checkpoint yet. Used to cache per-member eval results — a member is
    only re-scored when this changes.
    """
    manifest = os.path.join(mdir, "checkpoint")
    if not os.path.isfile(manifest):
        return None
    name = None
    with open(manifest) as f:
        for line in f:
            m = re.match(r'model_checkpoint_path:\s*"(.+)"', line.strip())
            if m:
                name = os.path.basename(m.group(1))
                break
    if not name:
        return None
    index = os.path.join(mdir, f"{name}.index")
    if not os.path.isfile(index):
        return None
    total = 0
    for fn in os.listdir(mdir):
        if fn == f"{name}.index" or re.fullmatch(
                re.escape(name) + r"\.data-\d+-of-\d+", fn):
            total += os.path.getsize(os.path.join(mdir, fn))
    return f"{name}:{total}:{int(os.path.getmtime(index))}"


def member_fingerprints(base_dir: str, labels: Iterable[str]) -> dict[str, str | None]:
    """``{label: member_fingerprint}`` for member labels (``"196·psnr"`` →
    ``<base_dir>/member_196``); ``None`` for a member without a checkpoint."""
    return {str(label): member_fingerprint(os.path.join(
                base_dir, "member_" + str(label).split("·")[0].removeprefix("member_")))
            for label in labels}


class TrainingDiverged(RuntimeError):
    """Members whose training stopped before its last step because the loss kept exploding.

    Parameters
    ----------
    stopped : dict of str to (int, int)
        Member name to the step it stopped at and the step it was meant to reach.

    Attributes
    ----------
    stopped : dict of str to (int, int)
    """

    def __init__(self, stopped: dict[str, tuple[int, int]]) -> None:
        self.stopped = stopped
        super().__init__("training diverged: " + ", ".join(
            f"{name} stopped at step {step:,} of {target:,}" for name, (step, target) in stopped.items()))


def _stopped_at(folder: str, target_steps: int) -> int | None:
    """The step at which a training run in ``folder`` gave up; ``None`` if it reached its target.

    The trainer gives up only when halving the learning rate no longer stops the gradient spikes. It always
    ends by saving its state in ``final/``. A run whose every window had a spike can reach the target, but
    never saved a best checkpoint, which is the network of the member.
    """
    step = checkpoint_step(os.path.join(folder, "final"))
    if step is None or (step >= target_steps and _checkpoint_exists(folder)):
        return None
    return step


def pca_field(members: np.ndarray, n_components: int = 3
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PCA of the per-member residuals about the ensemble mean.

    ``members`` is the ``(M, H, W, C)`` stack of member SR cubes. Returns
    ``(mean, components, amplitudes, var_explained)``:

    * ``mean``          — ``(H, W, C)`` ensemble mean,
    * ``components``    — ``(K, H, W, C)`` unit-norm eigen-images, K = min(
      ``n_components``, M-1),
    * ``amplitudes``    — ``(K,)`` population std of the member projections
      along each component (how far the members actually spread that way),
    * ``var_explained`` — ``(K,)`` fraction of the TOTAL residual variance
      each kept component carries (``sᵢ²/Σs²``); their sum is how much of the
      ensemble's real disagreement the movie shows.

    A smooth animation ``mean + Σ aᵢ·sin(2π fᵢ t)·componentᵢ`` then morphs
    through the ensemble's *real* (spatially-correlated) disagreement subspace —
    unlike per-pixel Gaussian draws, which would be spatial white noise.
    """
    mem = np.asarray(members, dtype=np.float32)
    m = int(mem.shape[0])
    mean = mem.mean(axis=0)
    k = int(min(n_components, max(0, m - 1)))
    if k == 0:
        return (mean, np.zeros((0, *mean.shape), np.float32),
                np.zeros((0,), np.float32), np.zeros((0,), np.float32))
    resid = (mem - mean).reshape(m, -1)                 # (M, D)
    # SVD: resid = U·diag(S)·Vt; Vt rows are unit eigen-images (principal dirs).
    _u, s, vt = np.linalg.svd(resid, full_matrices=False)
    comps = vt[:k].reshape((k, *mean.shape)).astype(np.float32)
    amps = (s[:k] / np.sqrt(m)).astype(np.float32)      # population std along comp
    s2 = s.astype(np.float64) ** 2
    total = float(s2.sum())
    var_explained = ((s2[:k] / total) if total > 0
                     else np.zeros(k)).astype(np.float32)
    return mean, comps, amps, var_explained


def _psnr(a: np.ndarray, b: np.ndarray, peak: float) -> float:
    """PSNR (dB) over the overlapping region; raw electrons, peak ``peak``."""
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    a, b = np.asarray(a)[:h, :w], np.asarray(b)[:h, :w]
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / mse))


def _select_member_dirs(dirs: Sequence[str], labels: Sequence[str], *,
                        starless: bool | None,
                        include_universal: bool = False) -> list[str]:
    """``dirs`` (registry-active member dirs, plus the universal model dirs
    when ``include_universal``) reduced to ``labels``, in the order given; a
    label that is unknown, repeated, or of the other star regime raises
    :class:`ValueError` naming it."""
    by_name = {os.path.basename(d): d for d in dirs}
    known = ("an active ensemble member or a universal model" if include_universal
             else "an active ensemble member")
    out: list[str] = []
    seen: set[str] = set()
    for raw in labels:
        name = ensemble_registry.member_name(raw)
        if name in seen:
            raise ValueError(f"{name} is listed twice")
        seen.add(name)
        d = by_name.get(name)
        if d is None:
            raise ValueError(f"{name} is not {known} with a checkpoint")
        if starless is not None and member_is_starless(d) != bool(starless):
            regime = "starless" if member_is_starless(d) else "starfull"
            raise ValueError(f"{name} is a {regime} member")
        out.append(d)
    return out


def _network_of(model: Model, spec: MemberTrainSpec) -> NetworkSettings:
    """The network that ``model`` really has: a checkpoint or the source of a fork overrides the spec."""
    asked = spec.network()
    learned = bool(getattr(model, "_learn_output_knee", False))
    return NetworkSettings(
        num_res_blocks=int(model._num_res_blocks),
        asinh_knee=getattr(model, "_asinh_knee", asked.asinh_knee),
        asinh_knees=getattr(model, "_asinh_knees", asked.asinh_knees),
        # A learned knee only has a starting value, which the model does not keep.
        output_knee=asked.output_knee if learned else getattr(model, "_output_knee", asked.output_knee),
        learn_output_knee=learned,
        icnr=asked.icnr)


class EnsembleModel:
    """A seed-diverse ensemble of WDSR checkpoints under one base directory.

    Parameters
    ----------
    base_dir : str
        Directory holding ``member_NN/`` checkpoint sub-directories.
    scale, num_res_blocks : int
        Architecture of every member (shared).
    n_members : int, optional
        Cap on how many member *directories* to load (for eval); ``None`` loads
        all found.
    include_loss_best : bool, optional
        Also load each member's ``loss_best/`` checkpoint as a separate model
        (tagged ``NN·loss``), roughly doubling the ensemble. Default ``False``:
        the PSNR-best and LOSS-best checkpoints of one seed share weight
        history, so the extra model is a correlated vote that mostly doubles
        the time of an evaluation. A fork can still start from it.
    labels : sequence of str, optional
        Load exactly these members, in this order (any spelling
        :func:`~euclid_polish.ensemble_registry.member_name` accepts:
        ``"196·psnr"``, ``"196"``, ``"member_196"``). Each must be a
        registry-active member with a checkpoint (and of the ``starless``
        regime when that is given), else :class:`ValueError`. Used to run a
        combiner variant fitted for a SUBSET of the active members, so a
        caller never has to load the whole ensemble and slice it.
    include_universal : bool, optional
        Also accept registered UNIVERSAL models
        (:func:`~euclid_polish.ensemble_registry.universal_member_dirs`) as
        ``labels`` — a standalone universal model loads as an ensemble of
        one. Needs explicit ``labels`` (else :class:`ValueError`), so the
        default ensemble (mean, Evaluate, gate fits, production) never sees
        them. Default ``False``.
    """

    def __init__(
        self,
        base_dir: str,
        *,
        scale: int = Config.DEFAULT_REBIN_FACTOR,
        num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
        n_members: int | None = None,
        include_loss_best: bool = False,
        starless: bool | None = None,
        labels: Sequence[str] | None = None,
        include_universal: bool = False,
        _models: Sequence[Model] | None = None,
    ) -> None:
        if include_universal and labels is None:
            raise ValueError("include_universal needs explicit labels")
        self.base_dir = base_dir
        self._scale = int(scale)
        self._num_res_blocks = int(num_res_blocks)
        if _models is not None:                      # test / explicit injection
            self._models: list[Model] = list(_models)
            self._member_labels: list[str] = [
                f"m{i:02d}" for i in range(len(self._models))
            ]
            return
        # Registry-active members only — an archived member's directory may
        # still sit on disk (e.g. mirrored back from FASRC) but never loads.
        dirs = [d for d in ensemble_registry.active_member_dirs(base_dir)
                if os.path.isdir(d) and _checkpoint_exists(d)]
        if include_universal:                        # explicit labels only (above)
            dirs += ensemble_registry.universal_member_dirs(base_dir)
        if labels is not None:
            dirs = _select_member_dirs(dirs, labels, starless=starless,
                                       include_universal=include_universal)
        # Star-regime filter: a starless/starfull eval mixes only members of the
        # matching regime (they score against different targets — clean vs hr).
        elif starless is not None:
            dirs = [d for d in dirs if member_is_starless(d) == bool(starless)]
        if n_members is not None:
            dirs = dirs[: int(n_members)]
        models: list[Model] = []
        loaded: list[str] = []
        for d in dirs:
            idx = os.path.basename(d).removeprefix("member_")
            models.append(
                Model(d, scale=self._scale, num_res_blocks=self._num_res_blocks))
            loaded.append(f"{idx}·psnr")
            if include_loss_best:
                lb = os.path.join(d, "loss_best")
                if os.path.isdir(lb) and _checkpoint_exists(lb):
                    models.append(Model(
                        lb, scale=self._scale,
                        num_res_blocks=self._num_res_blocks))
                    loaded.append(f"{idx}·loss")
        self._models = models
        self._member_labels = loaded

    # -- introspection -- #

    @property
    def n_members(self) -> int:
        return len(self._models)

    @property
    def members(self) -> list[Model]:
        return list(self._models)

    @property
    def member_ids(self) -> list[str | None]:
        """Each member's model :class:`ProvId` (or ``None`` for a legacy ckpt)."""
        return [str(m.id) if m.id is not None else None for m in self._models]

    @property
    def member_labels(self) -> list[str]:
        """Per-model tag aligned with :attr:`members` — e.g. ``00·psnr`` (the
        best-PSNR checkpoint) and ``00·loss`` (the best-LOSS checkpoint of the
        same seed)."""
        return list(self._member_labels)

    def _require_members(self) -> None:
        if not self._models:
            raise RuntimeError(
                f"no ensemble members loaded from {self.base_dir!r} "
                f"({_MEMBER_GLOB}/); train the ensemble or check the path.")

    # -- training -- #

    def train_members(
        self,
        lr_path: str,
        hr_path: str,
        specs: Sequence[MemberTrainSpec],
        *,
        batch_size: int = 16,
        on_member: Callable[[int, int, Model], None] | None = None,
        on_diverged: Callable[[int, int, int], None] | None = None,
        **train_kwargs: Any,
    ) -> EnsembleModel:
        """Train a list of members, one after the other.

        Every new member gets an ``origin.json`` with its settings.

        Parameters
        ----------
        lr_path, hr_path : str
            Record files of the dirty and the clean training scenes.
        specs : sequence of MemberTrainSpec
            The jobs.
        batch_size : int
            Crops per step.
        on_member : callable, optional
            Called as ``on_member(i, n, model)`` when job ``i`` of ``n``, from 1, has finished.
        on_diverged : callable, optional
            Called as ``on_diverged(i, n, step)`` instead when the job gave up at ``step``.
        **train_kwargs
            Settings for all jobs, such as ``evaluate_every`` and ``lr_peak``, and further arguments of
            :meth:`Model.train <euclid_polish.model.Model.train>`, such as callbacks.

        Returns
        -------
        EnsembleModel
            Itself, holding the trained members.

        Raises
        ------
        ValueError
            If ``specs`` is empty, or if the settings of a job do not fit its network.
        TrainingDiverged
            After all jobs, if any of them gave up.
        """
        if not specs:
            raise ValueError("no member specs to train")
        run = {name: train_kwargs.pop(name) for name in TrainingRecipe.SETTINGS if name in train_kwargs}
        run["batch_size"] = batch_size
        self._models = []
        stopped: dict[str, tuple[int, int]] = {}
        for i, spec in enumerate(specs, start=1):
            model = self._train_member(lr_path, hr_path, spec, run, train_kwargs)
            step = _stopped_at(os.path.join(self.base_dir, spec.name), spec.target_steps)
            if step is not None:
                stopped[spec.name] = (step, int(spec.target_steps))
                if on_diverged is not None:
                    on_diverged(i, len(specs), step)
                continue
            self._models.append(model)
            if on_member is not None:
                on_member(i, len(specs), model)
        if stopped:
            raise TrainingDiverged(stopped)
        return self

    def _train_member(self, lr_path: str, hr_path: str, spec: MemberTrainSpec, run: dict[str, Any],
                      extra: dict[str, Any]) -> Model:
        """Train one member; ``run`` holds the settings of the run, ``extra`` other arguments of the model."""
        folder = os.path.join(self.base_dir, spec.name)
        created = not (os.path.isdir(folder) and _checkpoint_exists(folder))
        os.makedirs(folder, exist_ok=True)
        wanted = TrainingRecipe(network=spec.network(self._num_res_blocks),
                                execution=ExecutionSettings(seed=int(spec.seed)))
        model = Model(folder, scale=self._scale, init_weights_from=spec.init_from, **wanted.model_kwargs())
        recipe = spec.recipe(_network_of(model, spec), **run)
        if created and spec.op in ("add", "fork"):
            # A fork keeps the bounds of its source's output knee.
            bounds = learned_knee_bounds(getattr(model, "_tf_model", None)) or LEARNED_KNEE_BOUNDS_E
            write_origin(folder, recipe.to_origin(op=spec.op, forked_from=spec.forked_from,
                                                  learned_knee_bounds=bounds))
        # A continued member resumes from its best checkpoint, the one that evaluation uses. The latest one
        # may come from a stretch without progress.
        model.train(lr_path, hr_path, resume_track="psnr" if spec.op == "continue" else "latest",
                    **recipe.train_kwargs(), **extra)
        return model

    # -- prediction + disagreement -- #

    def member_arrays(self, lr_array: np.ndarray,
                      indices: list[int] | None = None) -> np.ndarray:
        """``(M, H, W, C)`` stack of each member's SR array (raw electrons);
        ``indices`` runs only those members (e.g. the ones a pruned combiner
        reads), in that order."""
        self._require_members()
        models = (self._models if indices is None
                  else [self._models[int(i)] for i in indices])
        return np.stack([m.upsample_array(lr_array) for m in models], axis=0)

    def predict(self, lr_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(mean, std)``: the ensemble-mean SR and the per-pixel disagreement
        (population std across members). ``std`` is the hallucination signal —
        high where members invent different detail."""
        preds = self.member_arrays(lr_array)
        return preds.mean(axis=0), preds.std(axis=0)

    def disagreement(self, lr_array: np.ndarray) -> np.ndarray:
        """Per-pixel std across members (the raw hallucination map)."""
        return self.member_arrays(lr_array).std(axis=0)

    def upsample(self, lr: Image, *, store=None) -> Image:
        """Super-resolve ``lr`` to the ensemble-mean SR :class:`Image` (role ``sr``).

        The per-pixel disagreement is returned alongside by
        :meth:`predict_images`; this returns just the mean prediction so it drops
        into the same call sites as :meth:`Model.upsample`.
        """
        mean, _std = self.predict(lr.data)
        bands = (lr.band_names if mean.ndim == 3
                 and mean.shape[-1] == len(lr.band_names) else ("VIS",))
        return Image(data=mean.astype(np.float32),
                     pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
                     band_names=bands, is_clean=True, role=Role.SR,
                     subset=lr.subset)

    def upsample_batch(self, lr_images, *, on_progress=None, log=None):
        """Ensemble-mean SR :class:`Image` for every LR image, in order.

        Drop-in for :meth:`Model.upsample_batch` at the call sites that used
        to run the single model (e.g. the sky-SR job)."""
        self._require_members()
        lr_list = list(lr_images)
        out = []
        for i, lr in enumerate(lr_list):
            out.append(self.upsample(lr))
            if on_progress is not None:
                on_progress(i + 1, len(lr_list), f"field {lr.index}")
            if log is not None:
                log(f"field {lr.index}: ensemble mean of {self.n_members}\n")
        return out

    def predict_images(self, lr: Image) -> tuple[Image, Image]:
        """``(mean_sr, disagreement)`` as :class:`Image` on the HR grid."""
        mean, std = self.predict(lr.data)
        bands = (lr.band_names if mean.ndim == 3
                 and mean.shape[-1] == len(lr.band_names) else ("VIS",))
        common = {"pixel_scale_arcsec": Config.DEFAULT_PIXEL_SCALE,
                  "band_names": bands, "subset": lr.subset}
        mean_img = Image(data=mean.astype(np.float32), is_clean=True,
                         role=Role.SR, **common)
        std_img = Image(data=std.astype(np.float32), is_clean=True,
                        role=Role.UNKNOWN, **common)
        return mean_img, std_img

    # -- evaluation -- #

    def evaluate(
        self,
        lr_images: Iterable[Image],
        hr_images: Iterable[Image] | None = None,
        *,
        rel_floor_e: float = Config.STRETCH_SCALE_E,
        hallucination_rel_tol: float = 0.5,
        on_field: Callable[
            [int, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
             np.ndarray | None], None
        ] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> dict:
        """Evaluate the ensemble on (test) fields.

        For each LR field: each member's SR, the ensemble mean, and the per-pixel
        disagreement. When matched HR images are given (by record index), PSNR is
        computed for every member and for the ensemble mean.

        Returns a summary dict::

            {
              "n_members", "n_fields",
              "per_member_psnr": [...],          # mean over fields, raw e⁻
              "per_member_psnr_stretched": [...],# same, asinh space (the
                                                 #   training psnr_stretched)
              "per_member_labels": [...],        # NN·psnr / NN·loss, aligned
              "mean_member_psnr", "ensemble_psnr",
              "best_member_psnr", "best_member_label",
              "ensemble_vs_mean_member_db",      # ensemble − mean member
              "ensemble_vs_best_member_db",      # ensemble − best member
              "ensemble_gain_db",                # = ensemble_vs_mean_member_db
              "disagreement": {
                 "mean_std_e",                   # mean per-pixel std (electrons)
                 "mean_rel_disagreement",        # std / (|mean| + floor)
                 "frac_flux_hallucinated",       # SR flux fraction where
                                                 #   rel-disagreement > tol
              },
            }

        ``hallucination_rel_tol`` is the relative-disagreement threshold above
        which a pixel counts as hallucinated; ``rel_floor_e`` keeps the ratio
        finite in the sky floor.
        """
        self._require_members()
        return evaluate_member_stacks(
            lr_images, lambda lr: self.member_arrays(lr.data), self._member_labels,
            hr_images, rel_floor_e=rel_floor_e,
            hallucination_rel_tol=hallucination_rel_tol, on_field=on_field,
            on_progress=on_progress)


def evaluate_member_stacks(
    lr_images: Iterable[Image],
    member_stack: Callable[[Image], np.ndarray],
    member_labels: Sequence[str],
    hr_images: Iterable[Image] | None = None,
    *,
    rel_floor_e: float = Config.STRETCH_SCALE_E,
    hallucination_rel_tol: float = 0.5,
    on_field: Callable[
        [int, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
         np.ndarray | None], None
    ] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """:meth:`EnsembleModel.evaluate` over member stacks from any source:
    ``member_stack(lr)`` returns the ``(M, H, W, C)`` SR stack of the members
    ``member_labels`` names, in that order (the model's run, or cached cubes
    plus the members that still need running). Same summary dict."""
    labels = [str(v) for v in member_labels]
    n_members = len(labels)
    hr_by = {h.index: h for h in (hr_images or [])}
    peak = float(Config.PSNR_PEAK_E)
    knee = float(Config.STRETCH_SCALE_E)
    peak_str = float(Config.PSNR_PEAK_STRETCHED)

    per_member_sum = np.zeros(n_members, dtype=np.float64)
    per_member_str_sum = np.zeros(n_members, dtype=np.float64)
    ens_sum = 0.0
    n_scored = 0                       # fields with a matched HR (for PSNR)
    n_fields = 0
    std_e_sum = 0.0
    rel_sum = 0.0
    hall_flux = 0.0
    total_flux = 0.0

    lr_list = list(lr_images)
    total = len(lr_list)
    for i, lr in enumerate(lr_list):
        preds = np.asarray(member_stack(lr))           # (M,H,W,C)
        mean = preds.mean(axis=0)
        std = preds.std(axis=0)
        n_fields += 1

        # Disagreement (no HR needed) — the hallucination cross-check.
        std_e_sum += float(std.mean())
        denom = np.abs(mean) + float(rel_floor_e)
        rel = std / denom
        rel_sum += float(rel.mean())
        amean = np.abs(mean)
        total_flux += float(amean.sum())
        hall_flux += float(amean[rel > hallucination_rel_tol].sum())

        # Accuracy vs HR (when present).
        hr = hr_by.get(lr.index)
        hr_data = np.asarray(hr.data, np.float32) if hr is not None else None
        if hr_data is not None:
            hr_str = np.arcsinh(hr_data / knee)
            for k in range(n_members):
                per_member_sum[k] += _psnr(preds[k], hr_data, peak)
                # asinh space — the training metric (psnr_stretched), so
                # the per-member number is comparable to the curves.
                per_member_str_sum[k] += _psnr(
                    np.arcsinh(preds[k] / knee), hr_str, peak_str)
            ens_sum += _psnr(mean, hr_data, peak)
            n_scored += 1

        # Per-field hook: hand back LR, the full member stack, ensemble mean
        # SR, per-pixel std and HR so a caller can persist cubes + the PCA
        # disagreement basis for the client-side viewer/animation.
        if on_field is not None:
            field_index = lr.index
            if field_index is None:
                raise ValueError(
                    "The per-field ensemble callback requires indexed LR images"
                )
            on_field(field_index, np.asarray(lr.data, np.float32),
                     preds, mean, std, hr_data)

        if on_progress is not None:
            on_progress(i + 1, total, f"field {lr.index}")

    per_member = (per_member_sum / n_scored).tolist() if n_scored else []
    per_member_str = ((per_member_str_sum / n_scored).tolist()
                      if n_scored else [])
    ensemble_psnr = (ens_sum / n_scored) if n_scored else float("nan")
    mean_member = float(np.mean(per_member)) if per_member else float("nan")
    best_index = int(np.argmax(per_member)) if per_member else -1
    best_member = float(per_member[best_index]) if per_member else float("nan")
    vs_mean = (ensemble_psnr - mean_member) if n_scored else float("nan")
    vs_best = (ensemble_psnr - best_member) if n_scored else float("nan")
    return {
        "n_members": n_members,
        "n_fields": n_fields,
        "n_scored": n_scored,
        "per_member_psnr": per_member,
        "per_member_psnr_stretched": per_member_str,
        "per_member_labels": list(labels),
        "mean_member_psnr": mean_member,
        "ensemble_psnr": ensemble_psnr,
        "best_member_psnr": best_member,
        "best_member_label": (labels[best_index]
                              if 0 <= best_index < len(labels) else None),
        "ensemble_vs_mean_member_db": vs_mean,
        "ensemble_vs_best_member_db": vs_best,
        # One meaning everywhere: the gain over the MEAN member (the eval
        # summary rebuilt from cached cubes defines it the same way).
        "ensemble_gain_db": vs_mean,
        "disagreement": {
            "mean_std_e": (std_e_sum / n_fields) if n_fields else float("nan"),
            "mean_rel_disagreement": (rel_sum / n_fields) if n_fields
            else float("nan"),
            "frac_flux_hallucinated": (hall_flux / total_flux)
            if total_flux > 0 else float("nan"),
        },
    }


def ensemble_available(base_dir: str | None = None) -> bool:
    """Cheap check (no model loading) for whether a usable ensemble exists —
    at least one registry-ACTIVE member with a checkpoint. Mirrors the member
    discovery in :class:`EnsembleModel` without constructing any keras models,
    so callers can decide *whether* to run the ensemble before paying to load
    it. Archived members (dir possibly still on disk) do not count."""
    base_dir = base_dir or default_ensemble_dir()
    return any(
        os.path.isdir(d) and _checkpoint_exists(d)
        for d in ensemble_registry.active_member_dirs(base_dir))


def load_ensemble(
    base_dir: str | None = None,
    *,
    scale: int = Config.DEFAULT_REBIN_FACTOR,
    num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
    n_members: int | None = None,
    include_loss_best: bool = False,
) -> EnsembleModel:
    """Load the ensemble under ``base_dir`` (default: ``<ckpt>/ensemble``).

    ``include_loss_best`` (default ``False``) would add each member's
    ``loss_best/`` checkpoint as a second, correlated model — see
    :class:`EnsembleModel`. Evaluation uses PSNR-best only.
    """
    if base_dir is None:
        base_dir = default_ensemble_dir()
    return EnsembleModel(base_dir, scale=scale, num_res_blocks=num_res_blocks,
                         n_members=n_members, include_loss_best=include_loss_best)


def evaluate_on_records(
    base_dir: str,
    records_dir: str,
    *,
    subset: str | None = None,
    num_images: int = 200,
    scale: int = Config.DEFAULT_REBIN_FACTOR,
    num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
    include_loss_best: bool = False,
    starless: bool | None = None,
    target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
    member_stack: Callable[[Image], np.ndarray] | None = None,
    member_labels: Sequence[str] | None = None,
    on_field: Callable[
        [int, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
         np.ndarray | None], None
    ] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Convenience: evaluate the ensemble on a generated subset's TFRecords.

    Reads ``dirty_<subset>`` (LR) + the mode's HR target — ``hr_`` (STARFULL,
    reconstruct stars) or ``clean_`` (STARLESS, erase them) per ``starless`` —
    from ``records_dir``, defaulting ``subset`` to the held-out eval split, and
    runs :meth:`EnsembleModel.evaluate` over the matching-regime members only
    (``starless=None`` → all members, ``hr_`` target: the legacy behavior).
    Scores each member's PSNR-best checkpoint only; ``include_loss_best=True``
    opts the correlated ``loss_best/`` models back in — see :class:`EnsembleModel`.

    ``member_stack`` (with ``member_labels``) supplies each LR field's member
    stack instead (e.g. cached cubes plus only the members that must run):
    no model is loaded here, see :func:`evaluate_member_stacks`.
    """
    sub = subset or eval_subset(records_dir)
    if member_stack is None:
        ens = EnsembleModel(base_dir, scale=scale, num_res_blocks=num_res_blocks,
                            include_loss_best=include_loss_best, starless=starless)
        ens._require_members()
        labels = ens.member_labels

        def stacks(lr: Image) -> np.ndarray:
            return ens.member_arrays(lr.data)
    else:
        stacks = member_stack
        labels = [str(v) for v in member_labels or []]
        if not labels:
            raise RuntimeError(f"no ensemble members to evaluate under {base_dir!r}")
    target_kind = "clean" if starless else "hr"
    lr = ImageSet.read(tfrecord_path(records_dir, f"dirty_{sub}"),
                       num_images=num_images)
    target_fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)
    hr = [
        dataclasses.replace(
            image,
            data=blur_target_array(
                image.data, target_fwhm,
                pixel_scale_arcsec=image.pixel_scale_arcsec,
            ),
        )
        for image in ImageSet.read(
            tfrecord_path(records_dir, f"{target_kind}_{sub}"),
            num_images=num_images,
        )
    ]
    out = evaluate_member_stacks(list(lr), stacks, labels, list(hr),
                                 on_field=on_field, on_progress=on_progress)
    out["subset"] = sub
    out["member_labels"] = list(labels)          # aligned with the stack order
    return out


def evaluate_member_on_records(
    mdir: str,
    records_dir: str,
    *,
    subset: str | None = None,
    num_images: int = 100,
    scale: int = Config.DEFAULT_REBIN_FACTOR,
    num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
    target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """ONE member's test-set PSNR in asinh space (the training metric).

    Loads just this member (depth self-corrects from the checkpoint) and scores
    it over the subset's first ``num_images`` LR/HR pairs — so a single changed
    member can be re-scored without paying for the whole ensemble. The target
    follows the member's regime: ``clean_`` for starless members, ``hr_`` for
    starfull ones. Returns
    ``{"subset", "n_scored", "psnr_stretched"}``.
    """
    sub = subset or eval_subset(records_dir)
    m = Model(mdir, scale=scale, num_res_blocks=num_res_blocks)
    target_kind = "clean" if member_is_starless(mdir) else "hr"
    lr = list(ImageSet.read(tfrecord_path(records_dir, f"dirty_{sub}"),
                            num_images=num_images))
    target_fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)
    hr_by = {
        h.index: dataclasses.replace(
            h,
            data=blur_target_array(
                h.data, target_fwhm,
                pixel_scale_arcsec=h.pixel_scale_arcsec,
            ),
        )
        for h in ImageSet.read(
            tfrecord_path(records_dir, f"{target_kind}_{sub}"),
            num_images=num_images,
        )
    }
    knee = float(Config.STRETCH_SCALE_E)
    peak_str = float(Config.PSNR_PEAK_STRETCHED)
    vals: list[float] = []
    for i, l in enumerate(lr):
        hr = hr_by.get(l.index)
        if hr is None:
            continue
        sr = m.upsample_array(np.asarray(l.data, np.float32))
        vals.append(_psnr(np.arcsinh(sr / knee),
                          np.arcsinh(np.asarray(hr.data, np.float32) / knee),
                          peak_str))
        if on_progress is not None:
            on_progress(i + 1, len(lr), f"field {l.index}")
    return {"subset": sub, "n_scored": len(vals),
            "psnr_stretched": (float(np.mean(vals)) if vals else float("nan"))}
