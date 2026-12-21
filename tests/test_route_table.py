"""Module-level views served through ``RouteTable``."""

from __future__ import annotations

import pytest
from flask import Flask, jsonify

from euclid_polish_lab.web.route_table import RouteTable

pytestmark = pytest.mark.web


def _table() -> RouteTable:
    table = RouteTable()

    @table.get("/a/<name>")
    def read(name: str):
        return jsonify(name=name)

    @table.post("/a")
    def write():
        return "written", 201

    @table.route("/both", methods=("GET", "POST"))
    def both():
        return "both"

    return table


def test_endpoints_are_the_function_names_and_methods_are_kept():
    app = Flask(__name__)
    _table().register(app)
    rules = {rule.endpoint: (rule.rule, rule.methods) for rule in app.url_map.iter_rules()}
    assert rules["read"] == ("/a/<name>", {"GET", "HEAD", "OPTIONS"})
    assert rules["write"] == ("/a", {"POST", "OPTIONS"})
    assert rules["both"] == ("/both", {"GET", "HEAD", "OPTIONS", "POST"})


def test_one_table_serves_several_applications():
    table = _table()
    for _ in range(2):
        app = Flask(__name__)
        table.register(app)
        client = app.test_client()
        assert client.get("/a/x").get_json() == {"name": "x"}
        assert client.post("/a").status_code == 201
        assert client.get("/a").status_code == 405


def test_the_decorator_returns_the_function():
    def view():
        return "x"

    assert RouteTable().get("/x")(view) is view
