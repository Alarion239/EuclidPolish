"""Archive queries: a second try after signing in again, and reading the values of an answer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.catalog import archives
from euclid_polish.population import archive


class _Job:
    def __init__(self, rows):
        self._rows = rows

    def get_results(self):
        return self._rows


@pytest.fixture
def jobs(monkeypatch):
    """The answers the archive gives, in order; the queries it received are in ``jobs.queries``."""
    class Answers(list):
        queries: list[str] = []

    answers = Answers()
    answers.queries = []

    def launch(query):
        answers.queries.append(query)
        return answers.pop(0)

    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job_async=launch))
    return answers


def test_a_refused_query_is_tried_again_after_signing_in(jobs):
    jobs.extend([None, _Job([{"count": 1}])])
    sign_ins = []

    table = archive.query_table("SELECT 1", "test", lambda: not sign_ins.append(1))

    assert table == [{"count": 1}]
    assert jobs.queries == ["SELECT 1", "SELECT 1"]
    assert len(sign_ins) == 1


def test_an_anonymous_query_needs_no_sign_in(jobs):
    jobs.append(_Job([{"count": 1}]))

    assert archive.query_row("SELECT 1", "test") == {"count": 1}


def _failing_sign_in():
    raise OSError("no connection")


@pytest.mark.parametrize("relogin", [None, lambda: False, _failing_sign_in])
def test_a_refused_query_names_itself(jobs, relogin):
    jobs.append(None)

    with pytest.raises(RuntimeError, match="rejected the Q1 test query"):
        archive.query_table("SELECT 1", "test", relogin)
    assert jobs.queries == ["SELECT 1"]


@pytest.mark.parametrize("rows", [None, [], [{}, {}]])
def test_an_aggregate_query_must_answer_with_one_row(jobs, rows):
    jobs.append(_Job(rows))

    with pytest.raises(RuntimeError, match="returned no"):
        archive.query_row("SELECT 1", "test")


def test_absent_and_masked_values_read_as_none():
    row = {"FLUX": 2.5, "masked": np.ma.masked, "nan": float("nan"), "id": b" 12 "}

    assert archive.number(row, "flux") == 2.5
    assert archive.number(row, "masked") is None
    assert archive.number(row, "nan") is None
    assert archive.number(row, "absent") is None
    assert archive.identifier(row, "id") == "12"
    assert archive.identifier(row, "masked") == ""
