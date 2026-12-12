"""The viewer's single-band NISP artefact mask (services/cutout/sr_cache.py
``single_band_artefacts``; static/model_worker.js ``artefactMask``): an arc in one
NISP band only is blanked in the model input, a real source is not, and the
browser and the server mask the same pixels (the server's cached SRs must equal
the browser's)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/cutout"))
import sr_cache  # noqa: E402

from euclid_polish.sky.observation import nisp_artefacts as na  # noqa: E402

N = 64


def block(seed=0):
    rng = np.random.default_rng(seed)
    sig = np.array([8.0, 0.8, 0.9, 0.9])
    e = rng.normal(0, 1, (4, N, N)) * sig[:, None, None]
    yy, xx = np.mgrid[:N, :N]
    galaxy = np.exp(-((yy - 20) ** 2 + (xx - 44) ** 2) / (2 * 3.0 ** 2))
    e += 25 * sig[:, None, None] * galaxy                       # in every band
    arc = (np.abs(np.hypot(yy - 44, xx - 20) - 4) < 0.8) & (xx > 20)
    e[3][arc] += 40 * sig[3]                                    # H only
    e[2, 50:58, 50:58] = 0                                      # a J blank patch
    return e.astype(np.float32), arc, galaxy > 0.05


def star_block(seed=0):
    """A saturated star: bright in every band, its core blank in VIS, Y and H
    (radius 9) but measured in J between radius 2 and 6 -- J's ring is bright while
    the others are blank there, so only the star rule keeps it unflagged."""
    e, _, _ = block(seed)
    sig = np.array([8.0, 0.8, 0.9, 0.9])
    yy, xx = np.mgrid[:N, :N]
    r = np.hypot(yy - 12, xx - 12)
    e += (3000 * sig[:, None, None] * np.exp(-r ** 2 / (2 * 4.0 ** 2))).astype(np.float32)
    e[:, r < 9] = 0
    ring = (r >= 2) & (r < 6)
    e[2][ring] = 3000 * sig[2]
    return e.astype(np.float32), ring


def test_arc_masked_galaxy_kept():
    e, arc, galaxy = block()
    m = sr_cache.single_band_artefacts(e)
    assert m[3][arc].all()
    assert not m[:, galaxy].any()
    assert not m[0].any()                                       # VIS is never masked
    assert not m[2, 50:58, 50:58].any()                         # a blank stays a blank
    x = sr_cache.model_input(e)
    assert np.all(x[0][arc][:, 3::4] == 0)                      # H channels of the arc → 0
    assert np.array_equal(x[0][~m.any(0)], sr_cache.features(e)[0][~m.any(0)])


def test_saturated_star_core_is_not_an_artefact(monkeypatch):
    e, ring = star_block()
    assert not sr_cache.single_band_artefacts(e)[2][ring].any()
    monkeypatch.setattr(sr_cache, "ARTEFACT_RIM_SIGMA", np.inf)   # without the star rule
    assert sr_cache.single_band_artefacts(e)[2][ring].any()


def test_too_few_pixels_masks_nothing():
    e = np.zeros((4, N, N), np.float32)
    e[3, 10, 10] = 1e4
    assert not sr_cache.single_band_artefacts(e).any()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("seed,star", [(0, False), (1, False), (0, True)])
def test_browser_mask_equals_server(tmp_path, seed, star):
    e = star_block(seed)[0] if star else block(seed)[0]
    e[1, 5, 7] = np.nan
    src = tmp_path / "e.bin"
    e.tofile(src)
    script = f"""
const fs = require("fs"), vm = require("vm");
const module = {{ exports: {{}} }};
const ctx = vm.createContext({{ self: {{}}, module, console }});
vm.runInContext(fs.readFileSync({json.dumps(str(ROOT / "services/cutout/static/model_worker.js"))}, "utf8"), ctx);
const b = fs.readFileSync({json.dumps(str(src))});
const e = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
const out = module.exports.artefactMask(e, {N});
process.stdout.write(Buffer.from(out.buffer));
"""
    r = subprocess.run(["node", "-e", script], capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode()
    js = np.frombuffer(r.stdout, np.float32).reshape(4, N, N)
    py = e.copy()
    py[sr_cache.single_band_artefacts(e)] = 0
    assert np.array_equal(np.nan_to_num(js, nan=-1), np.nan_to_num(py, nan=-1))
    assert (js[3] == 0).sum() > 10                              # the arc was masked


@pytest.mark.parametrize("make", [lambda: block(0)[0], lambda: block(1)[0], lambda: star_block(0)[0]])
def test_training_mask_is_the_viewers(make):
    e = make()
    assert np.array_equal(na.single_band_artefacts(e), sr_cache.single_band_artefacts(e))
    masked, m = na.mask_field(np.moveaxis(e, 0, -1))
    assert np.array_equal(np.moveaxis(m, -1, 0), sr_cache.single_band_artefacts(e))
    assert np.all(masked[m] == 0)
    assert na.INPUT_VERSION.encode() == sr_cache.INPUT_VERSION
    assert (na.ARTEFACT_SIGMA, na.ARTEFACT_OTHERS, na.ARTEFACT_GROW, na.ARTEFACT_STRIDE,
            na.ARTEFACT_RIM, na.ARTEFACT_RIM_SIGMA) == (
        sr_cache.ARTEFACT_SIGMA, sr_cache.ARTEFACT_OTHERS, sr_cache.ARTEFACT_GROW,
        sr_cache.ARTEFACT_STRIDE, sr_cache.ARTEFACT_RIM, sr_cache.ARTEFACT_RIM_SIGMA)
