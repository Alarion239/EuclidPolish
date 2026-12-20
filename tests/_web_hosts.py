"""The Host header of a browser that opened the console at its IPv6 loopback address."""

from __future__ import annotations

import pytest
from werkzeug.sansio.utils import host_is_trusted

#: Werkzeug 3.1.9 cuts each trusted name at its first colon, so no IPv6 name ever matches and the console
#: answers 400 at this address. It still answers at localhost and 127.0.0.1.
IPV6_LOOPBACK = pytest.param("[::1]:9777", marks=pytest.mark.xfail(
    not host_is_trusted("[::1]:9777", ["[::1]"]), strict=True,
    reason="this Werkzeug does not match IPv6 names in TRUSTED_HOSTS"))
