"""The checks of the answers that a user types into the menu."""

from __future__ import annotations

import pytest

from euclid_polish_lab.cli.utils import validate_dec, validate_ra


@pytest.mark.parametrize("ra, dec", [("0", "-90"), ("52.9", "-28.1"), ("61.2", "-48.4"), ("270", "66"), ("360", "90")])
def test_every_place_of_the_sky_is_accepted(ra, dec):
    assert validate_ra(ra) is True
    assert validate_dec(dec) is True


@pytest.mark.parametrize("check, name, wrong", [
    (validate_ra, "RA", ("-0.1", "360.1", "nan", "inf")), (validate_dec, "Dec", ("-90.1", "90.1", "nan", "inf"))])
def test_a_place_outside_the_sky_is_refused(check, name, wrong):
    for value in wrong:
        assert str(check(value)).startswith(f"{name} must be between")
    assert check("") == f"{name} is required"
    assert check("six") == f"{name} must be a number"
