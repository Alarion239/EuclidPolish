"""
CLI framework for EuclidPolish.

This module provides a unified command-line interface for all EuclidPolish operations. The library command is
:mod:`euclid_polish.cli.app`; the interactive menu and its prompt helpers
(:mod:`euclid_polish_lab.cli.utils`) are lab code.
"""

from typing import TYPE_CHECKING

from euclid_polish._moved import moved_attribute

__all__: list[str] = []

if not TYPE_CHECKING:
    # The type checker does not see this hook, so it still flags a misspelled name and an old one.
    def __getattr__(name: str) -> object:
        return moved_attribute(__name__, name)
