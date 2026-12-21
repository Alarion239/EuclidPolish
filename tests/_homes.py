"""Comparison of a value with its home, for the tests that pin where each default lives."""

from __future__ import annotations

from typing import Any


def same(actual: Any, expected: Any) -> bool:
    """Equal in value and in type, also inside tuples, lists and dicts (keys in the same order)."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, (tuple, list)):
        return len(actual) == len(expected) and all(map(same, actual, expected))
    if isinstance(expected, dict):
        return (list(actual) == list(expected)
                and all(same(actual[key], value) for key, value in expected.items()))
    return actual == expected
