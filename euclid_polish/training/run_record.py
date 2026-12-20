"""The provenance records of a training run: the run itself and the identity of its network."""

from __future__ import annotations

import os

from tqdm import tqdm

from euclid_polish.provenance.checkpoint import (
    read_checkpoint_provenance,
    write_checkpoint_provenance,
)
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.gitinfo import capture_git
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import ConfigSnapshot, Process, Stamp
from euclid_polish.provenance.store import ProvStore


class RunRecord:
    """Record a run and stamp its checkpoints. A failure is only reported, because training matters more.

    Parameters
    ----------
    checkpoint_dir : str
    store : ProvStore, optional
        Where the records go. None: the store of the lab's checkout, looked up at every use.
    fields : dict
        Settings of the run.

    Attributes
    ----------
    run_id : ProvId or None
        Identity of the run, set by :meth:`begin`.
    model_id : ProvId or None
        Identity of the network, set at the first :meth:`stamp_checkpoints`.
    """

    def __init__(self, checkpoint_dir: str, store: ProvStore | None, fields: dict[str, object]) -> None:
        self._checkpoint_dir = checkpoint_dir
        self._given_store = store
        self._fields = fields
        self.run_id: ProvId | None = None
        self.model_id: ProvId | None = None

    def _store(self) -> ProvStore:
        return default_store() if self._given_store is None else self._given_store

    def begin(self, *, seed: int, deterministic: bool, steps: int, evaluate_every: int) -> None:
        """Record the run with its seed and settings."""
        try:
            store = self._store()
            run = Process.training(
                id=store.mint(),
                git=capture_git(),
                status="running",
                seed=seed,
                config=ConfigSnapshot("Training", {
                    "steps": int(steps),
                    "evaluate_every": int(evaluate_every),
                    "deterministic": deterministic,
                    **self._fields,
                }),
            )
            store.put(run)
            self.run_id = run.id
        except Exception as exc:
            tqdm.write(f"  [provenance] training run not recorded: {exc}")

    def stamp_checkpoints(self) -> None:
        """Write the identity of the network next to its checkpoints.

        A resumed run keeps the identity that is already there. After a failure, the next save tries again.
        """
        try:
            if self.model_id is None:
                existing = read_checkpoint_provenance(self._checkpoint_dir)
                self.model_id = existing.id if existing is not None else self._store().mint()
            stamp = Stamp(id=self.model_id, produced_by=self.run_id, schema_version=3)
            write_checkpoint_provenance(self._checkpoint_dir, stamp)
            loss_dir = os.path.join(self._checkpoint_dir, "loss_best")
            if os.path.isdir(loss_dir):
                write_checkpoint_provenance(loss_dir, stamp)
        except Exception as exc:
            tqdm.write(f"  [provenance] checkpoint id not written: {exc}")
