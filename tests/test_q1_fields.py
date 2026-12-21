"""The three Euclid Q1 deep fields: one table of centers, and the name of the field at a position."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from euclid_polish_lab.catalog.sky_fields.star_support import assign_q1_fields
from euclid_polish_lab.sky.observation.q1_fields import Q1_FIELDS, q1_field_for

REPO = Path(__file__).parents[1]


def test_field_centres_are_the_q1_deep_fields():
    by_name = {field.name: field for field in Q1_FIELDS}
    assert [field.name for field in Q1_FIELDS] == ["EDF-N", "EDF-S", "EDF-F"]
    assert (by_name["EDF-N"].ra, by_name["EDF-N"].dec) == (269.733, 66.018)
    # Fornax is near the Chandra Deep Field South; EDF-S is further south.
    assert (by_name["EDF-F"].ra, by_name["EDF-F"].dec) == (52.932, -28.088)
    assert (by_name["EDF-S"].ra, by_name["EDF-S"].dec) == (61.241, -48.423)
    assert all(field.radius_deg == 6.0 for field in Q1_FIELDS)


@pytest.mark.parametrize("ra,dec,name", [
    (269.733, 66.018, "EDF-N"),
    (267.42, 64.89, "EDF-N"),
    (53.16, -27.78, "EDF-F"),        # JADES/GOODS-S lies in Fornax
    (61.0, -48.0, "EDF-S"),
    (359.9, 66.0, None),
    (150.1, 2.2, None),              # COSMOS is not a Q1 field
])
def test_field_for_a_position(ra, dec, name):
    assert q1_field_for(ra, dec) == name


def test_ra_wraps():
    assert q1_field_for(269.733 - 360.0, 66.018) == "EDF-N"


def test_stars_get_the_field_they_lie_in():
    """The sampling of the sky around stars names the fields as the table does."""
    stars = pd.DataFrame({"ra": [61.241, 52.932, 269.733], "dec": [-48.423, -28.088, 66.018]})
    assert assign_q1_fields(stars)["field"].tolist() == ["EDF-S", "EDF-F", "EDF-N"]


@pytest.mark.parametrize("module", ["star_counts.py", "galaxy_counts.py", "star_colors.py", "galaxy_sizes.py"])
def test_population_modules_use_the_shared_table(module):
    source = (REPO / "euclid_polish_lab" / "population" / "survey" / module).read_text()
    # The field centres come from q1_fields, directly or through the
    # release switch (calibration_release builds its Q1 cones from it).
    assert "q1_fields" in source or "calibration_release" in source
    assert "61.241" not in source and "52.932" not in source
