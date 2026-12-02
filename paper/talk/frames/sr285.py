"""12-02 (user): the talk's POLISHed pictures come from the model the website runs, member_285 @3M (trained from
scratch), with dihedral TTA x8. ``sr(lr)``: (H, W, 4) electrons per 0.1" pixel -> (2H, 2W, 4) per 0.05" pixel."""
import contextlib
import os
import sys

import numpy as np

REPO = "/Users/alarion239/Desktop/EuclidPolish"
sys.path.insert(0, REPO)
from euclid_polish.web.helpers import milestones  # noqa: E402

MEMBER, STEP = "member_285", 3_000_000
LABEL = f"{MEMBER}@{STEP} (TTA x8)"
_model = []


def model():
    if not _model:
        with contextlib.chdir(REPO):                    # milestone paths are relative to the repo
            _model.append(milestones.load(MEMBER, STEP))
    return _model[0]


def _fwd(a, t):
    if t & 4:
        a = np.swapaxes(a, 0, 1)
    return np.rot90(a, t & 3, axes=(0, 1))


def _inv(a, t):
    a = np.rot90(a, -(t & 3), axes=(0, 1))
    if t & 4:
        a = np.swapaxes(a, 0, 1)
    return a


def sr(lr):
    m, acc = model(), None
    lr = np.asarray(lr, np.float32)
    for t in range(8):
        y = np.asarray(m.member_arrays(np.ascontiguousarray(_fwd(lr, t)))[0], np.float64)
        acc = _inv(y, t) if acc is None else acc + _inv(y, t)
    return acc / 8
