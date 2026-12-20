"""Every switch in the environment reads the same words (:func:`euclid_polish.io.tolerant.truthy`)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from euclid_polish.psf import psf_library

_READ = "from euclid_polish.config import Config; print(Config.Tng.REQUIRE_DUST_FREE, Config.Tng.STAR_MASK)"


@pytest.mark.parametrize("word, on", [("1", True), ("True", True), (" yes ", True), ("on", True),
                                      ("", False), ("0", False), ("off", False), ("dust", False)])
def test_the_switches_read_the_same_words(monkeypatch, word, on):
    monkeypatch.setenv(psf_library.PSF_FALLBACK_ENV, word)
    assert psf_library.psf_fallback_allowed() is on
    env = {**os.environ, "EUCLID_POLISH_TNG_REQUIRE_DUST_FREE": word, "EUCLID_POLISH_TNG_STAR_MASK": word}
    read = subprocess.run([sys.executable, "-c", _READ], env=env, capture_output=True, text=True, check=True)
    assert read.stdout.split() == [str(on)] * 2
