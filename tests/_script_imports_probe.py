"""Checks every name of tests/fixtures/script_imports.json in this interpreter and prints one JSON line.

tests/test_script_imports.py runs it as ``python -P tests/_script_imports_probe.py <fixture>`` in a new
interpreter, because an audit hook cannot be removed. While the names import, connections, name lookups, new
processes and new threads are refused and recorded with the entry that asked for them. No entry point is run.
"""

from __future__ import annotations

import _posixsubprocess
import ast
import importlib
import importlib.util
import json
import os
import platform
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import NoReturn

KINDS = ("modules", "from_imports", "attributes", "entry_points", "script_files")

#: Audit events of a connection, a name lookup, a new process or a new thread.
REFUSED_EVENTS = frozenset({
    "socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
    "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
    "subprocess.Popen", "os.system", "os.fork", "os.forkpty", "os.posix_spawn", "os.spawn", "os.exec",
    "_thread.start_new_thread",
})


@dataclass
class Watch:
    """Refuses the events of REFUSED_EVENTS and records them with the entry being checked."""

    entry: str = "(start)"
    side_effects: list[str] = field(default_factory=list)

    def refuse(self, what: str, args: tuple[object, ...]) -> NoReturn:
        detail = [arg for arg in args if arg is not None and not isinstance(arg, socket.socket)][:2]
        self.side_effects.append(f"{self.entry}: {what} {detail}")
        raise OSError(f"{what} is refused while importing")

    def audit(self, event: str, args: tuple[object, ...]) -> None:
        if event in REFUSED_EVENTS:
            self.refuse(event, args)

    def fork_exec(self, *args: object) -> NoReturn:
        """multiprocessing starts its spawn and forkserver processes here, which raises no audit event."""
        self.refuse("_posixsubprocess.fork_exec", args)


def let_libraries_probe_the_machine() -> None:
    """Runs the one-time probes of libraries (uname -p, urllib3's IPv6 bind, the font scan) before the refusals."""
    platform.processor()
    for module in ("matplotlib.font_manager", "urllib3"):
        importlib.import_module(module)


def has(obj: object, name: str) -> bool:
    """True if ``name`` is an attribute of ``obj`` or, for a package, an importable submodule."""
    if hasattr(obj, name):
        return True
    if not isinstance(obj, ModuleType):
        return False
    try:
        importlib.import_module(f"{obj.__name__}.{name}")
    except ImportError:
        return False
    return True


def resolve(dotted: str) -> object:
    """The object that a dotted name such as ``euclid_polish.config.Config`` refers to."""
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        try:
            obj: object = importlib.import_module(".".join(parts[:end]))
        except ImportError:
            continue
        for part in parts[end:]:
            obj = getattr(obj, part)
        return obj
    raise ImportError(dotted)


def has_main_block(path: str) -> bool:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.If)
               and ast.unparse(node.test).replace("'", '"') == '__name__ == "__main__"'
               for node in tree.body)


def imports(module: str) -> bool:
    return importlib.import_module(module) is not None


def has_imported_name(entry: str) -> bool:
    module, name = entry.split(":")
    return has(importlib.import_module(module), name)


def has_attribute(entry: str) -> bool:
    base, name = entry.split(":")
    return has(resolve(base), name)


def runs_with_dash_m(module: str) -> bool:
    spec = importlib.util.find_spec(module)
    if spec is None:
        return False
    if spec.submodule_search_locations is not None:
        return importlib.util.find_spec(f"{module}.__main__") is not None
    return spec.origin is not None and has_main_block(spec.origin)


def is_runnable_script(path: str) -> bool:
    return os.path.isfile(path) and has_main_block(path)


#: For each kind, the check of one entry and what a failed check means.
CHECKS: dict[str, tuple[Callable[[str], bool], str]] = {
    "modules": (imports, "missing"),
    "from_imports": (has_imported_name, "missing"),
    "attributes": (has_attribute, "missing"),
    "entry_points": (runs_with_dash_m, "no __main__ module or main block"),
    "script_files": (is_runnable_script, "no file or no main block"),
}


def broken_entries(names: dict[str, list[str]], watch: Watch) -> dict[str, list[str]]:
    broken: dict[str, list[str]] = {kind: [] for kind in KINDS}
    for kind in KINDS:
        test, missing = CHECKS[kind]
        for entry in names[kind]:
            watch.entry = entry
            try:
                if not test(entry):
                    broken[kind].append(f"{entry}: {missing}")
            except Exception as error:
                broken[kind].append(f"{entry}: {type(error).__name__}: {error}")
    return broken


def main(argv: list[str]) -> int:
    names = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    let_libraries_probe_the_machine()
    watch = Watch()
    sys.addaudithook(watch.audit)
    _posixsubprocess.fork_exec = watch.fork_exec
    broken = broken_entries(names, watch)
    print(json.dumps({"broken": broken, "side_effects": watch.side_effects}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
