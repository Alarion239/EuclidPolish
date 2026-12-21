"""Every switch in the environment reads the same words (:func:`euclid_polish.io.tolerant.truthy`)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from euclid_polish.psf import psf_library

_READ = "from euclid_polish.config import Config; print(Config.Tng.REQUIRE_DUST_FREE, Config.Tng.STAR_MASK)"


@pytest.mark.parametrize("word, on", [("1", True), ("True", True), (" yes ", True), ("on", True),
                                      ("", False), ("0", False), ("off", False)])
def test_the_switches_read_the_same_words(monkeypatch, word, on):
    monkeypatch.setenv(psf_library.PSF_FALLBACK_ENV, word)
    assert psf_library.psf_fallback_allowed() is on
    env = {**os.environ, "EUCLID_POLISH_TNG_REQUIRE_DUST_FREE": word, "EUCLID_POLISH_TNG_STAR_MASK": word}
    read = subprocess.run([sys.executable, "-c", _READ], env=env, capture_output=True, text=True, check=True)
    assert read.stdout.split() == [str(on)] * 2


def test_another_word_is_an_error_that_names_the_switch(monkeypatch):
    monkeypatch.setenv(psf_library.PSF_FALLBACK_ENV, "dust")
    with pytest.raises(ValueError, match="EUCLID_POLISH_ALLOW_PSF_FALLBACK='dust' is not a flag"):
        psf_library.psf_fallback_allowed()
    monkeypatch.delenv(psf_library.PSF_FALLBACK_ENV)
    env = {**os.environ, "EUCLID_POLISH_TNG_STAR_MASK": "dust"}
    read = subprocess.run([sys.executable, "-c", _READ], env=env, capture_output=True, text=True)
    assert read.returncode != 0 and "EUCLID_POLISH_TNG_STAR_MASK='dust' is not a flag" in read.stderr
