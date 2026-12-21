"""Where files pulled from the cluster are kept on this machine.

The console writes these copies (:mod:`euclid_polish_lab.web.fasrc_fetcher`) and the evaluation reads them,
so both take the paths from here.
"""
from __future__ import annotations

import os

from euclid_polish.config import Config
from euclid_polish_lab.io import fasrc_config

#: Where the synthetic generator writes its TFRecord shards and sources CSVs,
#: relative to the FASRC ``data_dir``.
RECORDS_REMOTE_SUBDIR = "images/records_v2"


def local_path_for(remote_path: str) -> str:
    """Deterministic local cache path for a given remote absolute path.

    We strip the leading ``/`` and place under ``Config.FASRC_CACHE_DIR``
    so two different remote paths can't collide and ``os.path.realpath``
    gives a predictable result. The path is also what the inspector page
    sees in its safety check (already whitelists subtrees of ``data/``).
    """
    rel = remote_path.lstrip("/")
    return os.path.realpath(os.path.join(Config.FASRC_CACHE_DIR, rel))


def records_remote_dir() -> str:
    """The remote synthetic records dir: what the records sync and the
    training-catalogue sync pull."""
    return f"{fasrc_config.load().data_dir}/{RECORDS_REMOTE_SUBDIR}"


def records_local_dir() -> str:
    """Local cache dir mirroring the remote synthetic records dir.

    The synthetic generator runs on the cluster, so the console and the evaluation
    read the synced shards — not a stale local copy. The dir is a pinned mirror
    (:func:`euclid_polish_lab.web.fasrc_fetcher.pinned_mirrors`): the fetch cache's LRU
    never evicts it and its bytes do not count against the cap.
    """
    return os.path.dirname(local_path_for(f"{records_remote_dir()}/clean_validate.tfrecord"))
