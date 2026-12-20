"""Project-wired default :class:`ProvStore`.

Kept out of ``store.py`` so the store itself stays decoupled from project paths.
The index lives under ``Config.PROV_DIR``; sidecars and stamp files are
discovered wherever the data lives (records dir, data dir, checkpoints and the
ensemble's member checkpoints).
"""

from __future__ import annotations

import logging
import os

from euclid_polish.config import Config
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.store import ProvStore

_LOGGER = logging.getLogger(__name__)

#: The store of the folders it was made for: ``(folders, store)``.
_default_store_cache: tuple[tuple[str, ...], ProvStore] | None = None


def _configured_folders() -> tuple[str, ...]:
    """The index folder, then the folders whose sidecars and stamps the store reads, as configured now."""
    # The ensemble's members (``<ckpt parent>/ensemble``, as ``ensemble_registry.default_ensemble_dir``
    # resolves it; not imported here, because provenance sits below the tracking layer) carry the
    # checkpoint stamps that a fresh mint must avoid.
    ensemble_dir = os.path.join(os.path.dirname(Config.DEFAULT_CHECKPOINT_DIR.rstrip("/")) or ".", "ensemble")
    return (Config.PROV_DIR, Config.RECORDS_DIR_V2, Config.DATA_DIR, Config.DEFAULT_CHECKPOINT_DIR,
            ensemble_dir)


def default_store() -> ProvStore:
    """A :class:`ProvStore` rooted at the project's data and checkpoint folders.

    Repeated calls give the same instance while the folders stay the same, so ids minted in one process
    never repeat; a change of the folders gives a store of the new ones.
    """
    global _default_store_cache
    folders = _configured_folders()
    if _default_store_cache is None or _default_store_cache[0] != folders:
        index_dir, *candidates = folders
        roots = [root for root in candidates if os.path.isdir(root)]
        # Images mint ids here too, also far from the lab's checkout, where no folder may appear.
        _default_store_cache = (folders, ProvStore(index_dir, data_roots=roots or [index_dir], create=False))
    return _default_store_cache[1]


def mint_id(store: ProvStore | None = None) -> ProvId:
    """Mint a fresh :class:`ProvId`, or give the sentinel when the store cannot be read.

    Every operator (simulator, forward model, archive, trained model) mints its
    ids here. Its pixels do not depend on the id, so a store that cannot be read
    is logged and does not stop the work.
    """
    try:
        s = store if store is not None else default_store()
        return s.mint()
    except (OSError, ValueError) as exc:
        _LOGGER.warning("An artifact is written without a provenance id: %r", exc)
        return ProvId.sentinel()
