"""The routes of one module, collected by decorators on module-level functions.

    ROUTES = RouteTable()

    @ROUTES.get("/api/jobs")
    def api_jobs(): ...

    def register(app): ROUTES.register(app)

A Flask blueprint would prefix every endpoint with its own name; here the endpoint is the function's name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flask import Flask


class RouteTable:
    """Addresses and methods of view functions, added to an application by :meth:`register`."""

    def __init__(self) -> None:
        self._routes: list[tuple[str, tuple[str, ...], Callable[..., Any]]] = []

    def route[ViewT: Callable[..., Any]](
        self, rule: str, *, methods: tuple[str, ...] = ("GET",),
    ) -> Callable[[ViewT], ViewT]:
        """Decorator: serve the function at ``rule`` for ``methods``; the function is returned as it is."""
        def add(view: ViewT) -> ViewT:
            self._routes.append((rule, methods, view))
            return view
        return add

    def get[ViewT: Callable[..., Any]](self, rule: str) -> Callable[[ViewT], ViewT]:
        return self.route(rule, methods=("GET",))

    def post[ViewT: Callable[..., Any]](self, rule: str) -> Callable[[ViewT], ViewT]:
        return self.route(rule, methods=("POST",))

    def register(self, app: Flask) -> None:
        """Add every route to ``app``, in the order of the decorators."""
        for rule, methods, view in self._routes:
            app.add_url_rule(rule, view_func=view, methods=methods)
