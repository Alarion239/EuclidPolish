"""The login at the Euclid archive, kept while the menu runs."""

from __future__ import annotations

import contextlib
import getpass

from astroquery.esa.euclid import Euclid
from questionary import select

from euclid_polish.catalog import EuclidAuthError, EuclidCatalog
from euclid_polish.cli.menu.prompts import MenuItem, StopAction
from euclid_polish.cli.utils import print_cancelled, print_success


class ArchiveSession:
    """The client of the archive, logged in or not."""

    def __init__(self) -> None:
        self._login: EuclidCatalog | None = None

    @property
    def logged_in(self) -> bool:
        return self._login is not None

    def client(self) -> EuclidCatalog:
        """The logged-in client, else one without a login.

        The latter uses the session that astroquery has, so a login outside this program counts too.
        """
        return self._login or EuclidCatalog.anonymous()

    def menu_item(self) -> MenuItem:
        """The login or the logout, whichever is possible now."""
        if self._login is not None:
            return MenuItem("logout", f"🔓 Logout ({self._login.user or 'authenticated'})", self.logout)
        return MenuItem("login", "🔐 Login to Euclid archive", self.login)

    def login(self) -> None:
        """Log in with the environment variables or with a typed name and password."""
        method = select("Login method:", choices=[
            {"name": "Environment variables (EUCLID_USER / EUCLID_PASSWORD)", "value": "env"},
            {"name": "Enter username and password now", "value": "interactive"},
            {"name": "Cancel", "value": "cancel"},
        ]).ask()
        if method in (None, "cancel"):
            print_cancelled()
            return
        try:
            if method == "env":
                self._login = EuclidCatalog()
            else:
                user = input("Euclid username: ").strip()
                self._login = EuclidCatalog(login=user, password=getpass.getpass("Euclid password: "))
        except EuclidAuthError as error:
            raise StopAction(str(error)) from error
        print_success(f"Logged in as {self._login.user or '(unknown)'}. "
                      "All subsequent Euclid queries will use this session.")

    def logout(self) -> None:
        self._login = None
        # The session ends here even when the archive cannot be told.
        with contextlib.suppress(Exception):
            Euclid.logout()
        print_success("Logged out.")


__all__ = ["ArchiveSession"]
